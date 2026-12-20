"""Two second-look steps that compare our photo(s) with what the pages say.

Why they exist. The first live run (tracker item B13) failed in one way more
than any other: the describer names a product from the photo alone, & nothing
after it ever looks at the photo again. So a Raspberry Pi 3 Model B read as a
"B+" was matched "exactly" to the B+ page (same footprint, the wrong model
named on both sides), & a 1.5 quart bottle read as "1.0 L" was only ever
searched for as 1.0 L.

1. `check_photo` (the photo check). One cheap model call per top candidate.
   The model sees the photo(s), our measured size, & that candidate's title,
   variant labels & stated size, & answers: is the object this model
   ("same"), a sibling variant ("sibling"), another product ("different"), or
   can the photo not tell ("unclear")? It must say what visible evidence it
   used. The model only answers: `match.check_match(photo_check=...)` decides
   what the answer does (it can lower a verdict, never raise one).

2. `revise_description` (the second reading). Used when no page ends up an
   exact match. The model sees the photo(s) again, this time next to the
   pages that were read: their titles, stated sizes, variants & photo-check
   answers. Those often name the product line's other sizes & revisions,
   which the first reading had no way to know. It returns a corrected product
   name & one new search query, or says it has nothing better.

Both go through the shared cached & costed API path (llm.py).
"""

import json
from dataclasses import dataclass

from physest.search.cache import Cache
from physest.search.describe import _image_block
from physest.search.llm import call_claude, final_text
from physest.search.match import PHOTO_CHECKS
from physest.search.types import ObjectDescription, ObjectQuery, ProductSpecs

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2000
CHECK_STEP = "verify"   # cache & ledger step names
REVISE_STEP = "revise"
MAX_TEXT_CHARS = 300    # cap on each free-text field kept from a reply


class VerifyError(RuntimeError):
    """The model's reply could not be used."""


@dataclass(frozen=True)
class PhotoCheck:
    """The photo check's answer for one candidate page."""

    relation: str        # one of match.PHOTO_CHECKS
    evidence: str = ""   # what the model says it saw (free text, for the trace)


@dataclass(frozen=True)
class Revision:
    """The second reading's answer."""

    changed: bool                  # False: nothing better than the first reading
    brand: str | None = None
    model_text: str | None = None  # corrected product name / model / variant
    query: str = ""                # one new search query
    reason: str = ""               # what evidence led to the change
    support_page: int = 0          # number (from 1) of the page whose stated size backs it
    rejected: str = ""             # set by the pipeline when it refuses the correction


# ---- shared helpers ------------------------------------------------------------------
def _size_text(dims):
    return " x ".join(f"{100 * d:.1f}" for d in dims) + " cm" if dims else "not known"


def page_summary(title, url, specs: ProductSpecs):
    """The few facts about a page that the model is shown: title, address,
    stated size, capacity & the variants it lists. Not the page text: these
    calls are about the photo, & a short prompt keeps them cheap."""
    lines = [f"title: {title or '(none)'}", f"address: {url}",
             f"stated size: {_size_text(specs.dimensions_m)}"]
    if specs.capacity is not None:
        lines.append(f"stated capacity: {specs.capacity.value * 1000:.3g} litres")
    if specs.item_weight_options:
        labels = ", ".join(o.note or "(no label)" for o in specs.item_weight_options)
        lines.append(f"variants the page lists weights for: {labels}")
    return "\n".join(lines)


def _ask(step, query, text, schema, model, cache, client):
    """Photos + one text block -> the model's JSON answer, as a dict."""
    content = [_image_block(p) for p in query.image_paths]
    content.append({"type": "text", "text": text})
    request = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": "low",
                          "format": {"type": "json_schema", "schema": schema}},
    }
    record, _hit = call_claude(step, request, cache if cache is not None else Cache(), client)
    response = record["response"]
    if response.get("stop_reason") != "end_turn":
        raise VerifyError(f"model stopped early ({response.get('stop_reason')})")
    try:
        answer = json.loads(final_text(response))
    except json.JSONDecodeError as e:
        raise VerifyError(f"reply is not JSON: {e}") from e
    if not isinstance(answer, dict):
        raise VerifyError("reply is not a JSON object")
    return answer


def _text(value):
    return " ".join(value.split())[:MAX_TEXT_CHARS] if isinstance(value, str) else ""


# ---- 1. the photo check ----------------------------------------------------------------
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "visible_evidence": {
            "type": "string",
            "description": "What you can actually see in the photo(s) that bears on which "
                           "exact model or variant this is: printed text, labels, part "
                           "layout, proportions. Say so if nothing does."},
        "relation": {"type": "string", "enum": list(PHOTO_CHECKS)},
    },
    "required": ["visible_evidence", "relation"],
    "additionalProperties": False,
}

CHECK_PROMPT = """\
The photo(s) show one physical object. Below is a web page that may be the \
product page for it. Decide whether the object in the photo is the product on \
that page.

Our object
- measured size: {our_size}
- first reading from the photo: {first_reading}

The page
{page}

Many products are sold in sibling variants that look alike: sizes, capacities, \
revisions, generations, with or without an accessory. A different model name \
from the same maker counts as a sibling even at the same size: compare the \
shape details (spout, handle, lid, ports, buttons, layout) with what you know \
of each model. Work only from what is visible in the photo & from the measured size. First write visible_evidence, \
then choose relation:
- "same": something visible (printed model text, a feature only this variant \
has) or the measured size positively supports THIS model & variant, & nothing \
visible contradicts it.
- "sibling": it is this product line, but the visible evidence or the measured \
size fits a different size, revision or variant than the page's.
- "different": it is not this product or product line.
- "unclear": it could be this one or a sibling, & the photo & size cannot tell \
which. If the product line has no sibling that could be confused with it, that \
is "same", not "unclear".
Do not rely on the first reading being right: it was made from the photo alone \
& may have named the wrong variant."""


def check_photo(query: ObjectQuery, description: ObjectDescription, title, url,
                specs: ProductSpecs, model=DEFAULT_MODEL, cache=None, client=None) -> PhotoCheck:
    """Ask whether the photographed object is the product on one page."""
    first = " ".join(p for p in (description.brand, description.model_text,
                                 description.category) if p)
    text = CHECK_PROMPT.format(our_size=_size_text(query.dimensions_m), first_reading=first,
                               page=page_summary(title, url, specs))
    answer = _ask(CHECK_STEP, query, text, CHECK_SCHEMA, model, cache, client)
    relation = answer.get("relation")
    if relation not in PHOTO_CHECKS:
        raise VerifyError(f"unknown relation {relation!r}")
    return PhotoCheck(relation=relation, evidence=_text(answer.get("visible_evidence")))


# ---- 2. the second reading ----------------------------------------------------------------
REVISE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string",
                   "description": "Which evidence (measured size against the pages' stated "
                                  "sizes, text visible in the photo) shows what the object is."},
        "changed": {"type": "boolean",
                    "description": "true if you can name the product more correctly or more "
                                   "specifically than the first reading; false otherwise."},
        "brand": {"type": "string"},
        "model_text": {"type": "string",
                       "description": "Corrected product name with model, size or variant."},
        "query": {"type": "string",
                  "description": "One web search query for that exact product's page."},
        "supporting_page": {"type": "integer",
                            "description": "The number of the page above whose stated size "
                                           "fits the measured size & so supports a changed "
                                           "size or variant; 0 if there is none."},
    },
    "required": ["reason", "changed", "brand", "model_text", "query", "supporting_page"],
    "additionalProperties": False,
}

REVISE_PROMPT = """\
The photo(s) show one physical object. A first reading of the photo named it, \
a web search was run on that name, & none of the pages found was confirmed as \
this exact product. Use the pages to work out what the object really is.

Our object
- measured size: {our_size}
- first reading: brand "{brand}", product "{model_text}", kind "{category}"

Pages read so far (with the result of comparing each to the photo)
{pages}

The first reading may have guessed the wrong size, capacity, revision or \
model within a product line. Compare the measured size with the sizes the \
pages state, & look at the photo again for printed text. If the evidence points \
to a specific sibling (for example the measured size fits the next size up, \
not the one searched for), set changed to true & give the corrected brand, \
model_text & one search query that would find that exact product. If you \
cannot do better than the first reading, set changed to false & leave the \
other fields empty. Do not put a shop name in the query.

Two limits. Text printed on the object is a fact: keep any size, capacity or \
model number the first reading read off the object. And name a different size, \
capacity or variant only when a page's stated size fits the measured size: \
give that page's number as supporting_page. A size that merely lies between \
two listed ones is not evidence; in that case leave the size out or set \
changed to false."""


def revise_description(query: ObjectQuery, description: ObjectDescription, pages,
                       model=DEFAULT_MODEL, cache=None, client=None) -> Revision:
    """Re-read the photo in the light of the pages found.

    pages  a list of (title, url, specs, relation or None) for the pages read
    """
    blocks = []
    for n, (title, url, specs, relation) in enumerate(pages, 1):
        block = f"[{n}] " + page_summary(title, url, specs).replace("\n", "\n    ")
        if relation:
            block += f"\n    compared to the photo: {relation}"
        blocks.append(block)
    text = REVISE_PROMPT.format(
        our_size=_size_text(query.dimensions_m), brand=description.brand or "",
        model_text=description.model_text or "", category=description.category,
        pages="\n".join(blocks) or "(none)")
    answer = _ask(REVISE_STEP, query, text, REVISE_SCHEMA, model, cache, client)
    new_query = _text(answer.get("query"))
    if answer.get("changed") is not True or not new_query:
        return Revision(changed=False, reason=_text(answer.get("reason")))
    support = answer.get("supporting_page")
    support = support if isinstance(support, int) and not isinstance(support, bool) else 0
    return Revision(changed=True, brand=_text(answer.get("brand")) or description.brand,
                    model_text=_text(answer.get("model_text")) or description.model_text,
                    query=new_query, reason=_text(answer.get("reason")),
                    support_page=support if 1 <= support <= len(pages) else 0)
