"""Step B2, the object describer: photos (+ size) -> ObjectDescription.

A Claude vision model looks at the object's photo(s) & writes down what it
is: category, brand, any printed text or model number, materials, a few
distinguishing features, & the text queries most likely to find its product
page. Step B3 (search.py) runs those queries.

Two safeguards against a bad answer slipping through quietly:

  * Structured output. The request carries a JSON schema & the API
    guarantees the reply is JSON of exactly that shape, so parsing can't
    fail on stray prose. (Docs:
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
  * Validation in `parse_description`. The schema fixes the shape, not the
    sense, so fields are still trimmed, de-duplicated, capped in length &
    the confidence clamped to 0..1. A reply that was cut off or refused
    raises DescribeError instead of returning a half-filled description.

Usage:
    from physest.search.describe import describe
    from physest.search.types import ObjectQuery
    d = describe(ObjectQuery(id="mug", image_paths=("mug.jpg",)))
"""

import base64
import json
import math
import os

from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text
from physest.search.types import ObjectDescription, ObjectQuery

# Cheapest current vision model; fine for reading labels & naming objects.
# Any model id from https://platform.claude.com/docs/en/about-claude/models/overview
# works (e.g. "claude-sonnet-5-5" for harder objects); add its price to
# ledger.PRICES first.
DEFAULT_MODEL = "claude-haiku-5-5"

# Room for the model's private reasoning plus the short JSON answer.
MAX_TOKENS = 4000

# Limits applied after the model answers, so one runaway field can't bloat
# every later prompt that includes the description.
MAX_ITEMS = 6      # materials / features kept
MAX_QUERIES = 4    # search queries kept
MAX_FIELD_CHARS = 200

# The API accepts these image formats, at up to 10 MB each once base64-encoded
# (https://platform.claude.com/docs/en/build-with-claude/vision). Base64 makes
# a file 4/3 bigger, so the file itself must stay under 7.5 MB.
MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".gif": "image/gif", ".webp": "image/webp"}
MAX_IMAGE_BYTES = int(7.5e6)

# The shape of the answer. Every field is required & no extra fields are
# allowed; "unknown" is an empty string or empty list, which
# parse_description turns into None / ().
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string",
                     "description": "What kind of object this is, 1-4 words, e.g. 'office chair'."},
        "brand": {"type": "string",
                  "description": "Brand name if printed on the object or confidently "
                                 "recognised from its design; otherwise an empty string."},
        "model_text": {"type": "string",
                       "description": "Product name, model number or other identifying text "
                                      "printed on the object, copied exactly; otherwise empty."},
        "materials": {"type": "array", "items": {"type": "string"},
                      "description": "Materials it appears to be made of, most of the object first."},
        "contact_material": {"type": "string",
                             "description": "The material of the outer surface the object "
                                            "rests on when set down normally, e.g. 'rubber' "
                                            "for rubber feet under a steel appliance."},
        "features": {"type": "array", "items": {"type": "string"},
                     "description": "Short details that tell this product apart from similar ones."},
        "search_queries": {"type": "array", "items": {"type": "string"},
                           "description": "2-4 web search queries likely to find this exact "
                                          "product's page, best first."},
        "confidence": {"type": "number",
                       "description": "0 to 1: how sure you are which exact product this is."},
    },
    "required": ["category", "brand", "model_text", "materials", "contact_material", "features",
                 "search_queries", "confidence"],
    "additionalProperties": False,
}

PROMPT = """\
You are identifying a physical object from its photo(s) so that its product \
page can be found by web search & its weight looked up.

Look at every image & report:
- category: what kind of object it is.
- brand: only if it is printed on the object or you confidently recognise the \
design. Leave empty rather than guess.
- model_text: product name or model number printed on the object, copied \
exactly. Leave empty if none is visible.
- materials: what it appears to be made of, main material first.
- contact_material: the one material of the outer surface that touches the \
table when the object is set down the way it is normally stored or used (the \
feet, the base, the underside). It decides how the object slides, & it is \
often not the main material: a steel kettle on a plastic base, a wooden chair \
with felt pads. Use a plain material name ("stainless steel", "rubber", \
"ceramic"). If you cannot see the underside, give the most likely one.
- features: short details that distinguish this exact product (colour, shape, \
count, size class, finish, pattern).
- search_queries: 2 to 4 queries a shopper would type to find this exact \
product, best first. Put the brand & model text in the first query when known; \
otherwise describe it specifically. Do not put a shop name in a query. Many \
products come in several sizes, capacities, revisions or generations that look \
alike. Name one in model_text or a query ONLY if it is printed on the object \
or follows from the measured size given below; otherwise leave it out, so the \
search is not sent to the wrong variant.
- confidence: 0 to 1, how sure you are of the exact product (not just the \
category). A generic unbranded object should score low.
{size_line}"""


class DescribeError(RuntimeError):
    """The model's reply could not be used as a description."""


def _image_block(path):
    """One photo as the content block the API expects (base64 in JSON)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in MEDIA_TYPES:
        raise ValueError(f"unsupported image type '{ext}' for {path}; "
                         f"use one of {sorted(MEDIA_TYPES)}")
    with open(path, "rb") as f:
        data = f.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{path} is {len(data) / 1e6:.1f} MB; the API limit is "
                         f"{MAX_IMAGE_BYTES / 1e6:.1f} MB per image. Shrink it first.")
    return {"type": "image",
            "source": {"type": "base64", "media_type": MEDIA_TYPES[ext],
                       "data": base64.standard_b64encode(data).decode("ascii")}}


def build_request(query: ObjectQuery, model=DEFAULT_MODEL):
    """The keyword arguments for messages.create: images first, then the ask."""
    if not query.image_paths:
        raise ValueError("ObjectQuery has no image_paths: nothing to describe")
    size_line = ""
    if query.dimensions_m is not None:
        a, b, c = (100 * float(x) for x in query.dimensions_m)
        size_line = (f"\nMeasured size of the object: {a:.1f} x {b:.1f} x {c:.1f} cm. "
                     "Use it to judge the size class (e.g. 500 ml vs 1 l).")
    content = [_image_block(p) for p in query.image_paths]
    content.append({"type": "text", "text": PROMPT.format(size_line=size_line)})
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
    }


def _clean(value):
    """One text field: must be a string; trimmed, whitespace collapsed, capped."""
    if not isinstance(value, str):
        raise DescribeError(f"expected text, got {type(value).__name__}: {value!r}")
    return " ".join(value.split())[:MAX_FIELD_CHARS]


def _clean_list(value, limit):
    """A list field: cleaned strings, empties & repeats dropped, capped."""
    if not isinstance(value, list):
        raise DescribeError(f"expected a list, got {type(value).__name__}: {value!r}")
    out = []
    for item in value:
        text = _clean(item)
        if text and text.lower() not in (x.lower() for x in out):
            out.append(text)
    return tuple(out[:limit])


def _contact_material(data):
    """The describer's contact material, or "" (absent, empty or not text)."""
    contact = data.get("contact_material")
    return _clean(contact) if isinstance(contact, str) else ""


def _materials(data):
    """The materials list, with the contact material moved to the front.

    The contact material has its own field, `ObjectDescription.contact_material`,
    & that is what the friction lookup reads. It is also kept first in this
    list so that the list still names everything the object is made of.
    """
    listed = list(_clean_list(data["materials"], MAX_ITEMS))
    contact = _contact_material(data)
    if not contact:
        return tuple(listed)
    rest = [m for m in listed if m.lower() != contact.lower()]
    return tuple([contact] + rest)[:MAX_ITEMS]


def parse_description(data) -> ObjectDescription:
    """Validate the model's JSON (already a dict) into an ObjectDescription."""
    if not isinstance(data, dict):
        raise DescribeError(f"expected a JSON object, got {type(data).__name__}")
    # `contact_material` was added later; replies saved before that lack it.
    missing = [k for k in SCHEMA["required"] if k not in data and k != "contact_material"]
    if missing:
        raise DescribeError(f"description is missing fields: {missing}")
    category = _clean(data["category"])
    if not category:
        raise DescribeError("description has an empty category")
    conf = data["confidence"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or math.isnan(conf):
        raise DescribeError(f"confidence is not a number: {conf!r}")
    return ObjectDescription(
        category=category,
        brand=_clean(data["brand"]) or None,
        model_text=_clean(data["model_text"]) or None,
        materials=_materials(data),
        contact_material=_contact_material(data),
        features=_clean_list(data["features"], MAX_ITEMS),
        search_queries=_clean_list(data["search_queries"], MAX_QUERIES),
        confidence=min(1.0, max(0.0, float(conf))),  # clamp into 0..1
    )


def describe(query: ObjectQuery, model=DEFAULT_MODEL, cache=None, client=None) -> ObjectDescription:
    """Describe one object. Cached: the same photos & model cost nothing twice."""
    cache = cache if cache is not None else Cache()
    record, _hit = call_claude("describe", build_request(query, model), cache, client)
    response = record["response"]
    # Only a reply that ended normally is guaranteed to match the schema: one
    # cut off by max_tokens or refused may be partial JSON.
    if response.get("stop_reason") != "end_turn":
        raise DescribeError(f"model stopped with '{response.get('stop_reason')}' "
                            f"for object '{query.id}'; no usable description")
    try:
        data = json.loads(final_text(response))
    except json.JSONDecodeError as e:
        raise DescribeError(f"reply for object '{query.id}' is not JSON: {e}") from e
    return parse_description(data)
