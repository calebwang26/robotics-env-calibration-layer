"""Joint extractor (B11, first slice): product name -> ProductJoints.

Steps, for one product:

  1. find_sources  reuse the search layer (physest/search/search.py) to find
                   product pages & return their readable text. Links to PDF
                   assembly manuals are picked out of that text.
  2. read text     one Claude call: the page texts go in, a list of proposed
                   joints comes out as JSON, each fact with a quote.
  3. read manual   optional, one Claude call per PDF manual (the API turns
                   each page into an image, so wordless picture manuals can
                   be read). Facts from pictures have no quote.
  4. check         `build_joint` below, in plain code: the quote must be in
                   the page; numbers & units are parsed from the quote by
                   parse.py; a range needs words about movement; anything
                   that fails is dropped & listed in ProductJoints.dropped.

Every API call goes through physest.search.llm.call_claude, so it is cached
on disk & written to the usage ledger exactly like the search layer's calls.

What this can't give is listed in types.INTERACTION_ONLY.
"""

import json
import re
import urllib.request

import anthropic

from physest.articulation import parse
from physest.articulation.types import (AXES, JOINT_TYPES, MAX_CONFIDENCE, JointRecord,
                                        ProductJoints, Sourced)
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text
from physest.search.search import search
from physest.search.types import ObjectDescription

DEFAULT_MODEL = "claude-haiku-5-5"  # must have a price in physest/search/ledger.py
MAX_TOKENS = 6000

MAX_SOURCES = 3            # page texts given to the model
MAX_SOURCE_CHARS = 20000   # per page (the search layer already caps near this)
MAX_MANUAL_BYTES = 12_000_000   # skip PDFs bigger than this: each page is billed as an image
MAX_PART_CHARS = 60

# Sanity limits on a range. Outside these the claim is dropped, not clipped.
MAX_ANGLE_RAD = 2 * 3.141592653589793   # a full turn
MAX_TRAVEL_M = 3.0

# ---- what the model must return -----------------------------------------------
# One schema for both calls. `*_ref` is a source number [S1], [S2].. for page
# text, or a PDF page number for a manual. Empty quote / 0 / "unknown" mean
# "not found"; the checks turn those into None.
SCHEMA = {
    "type": "object",
    "properties": {
        "joints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "moving_part": {"type": "string",
                                    "description": "The part that moves, singular: drawer, door, lid."},
                    "count": {"type": "integer",
                              "description": "How many identical such parts the product has."},
                    "joint_type": {"type": "string", "enum": ["revolute", "prismatic", "fixed", "unknown"]},
                    "type_ref": {"type": "integer"},
                    "type_quote": {"type": "string",
                                   "description": "Exact words showing this part exists & how it moves."},
                    "axis": {"type": "string", "enum": ["x", "y", "z", "unknown"]},
                    "axis_basis": {"type": "string", "enum": ["stated", "inferred", "unknown"]},
                    "axis_description": {"type": "string"},
                    "axis_ref": {"type": "integer"},
                    "axis_quote": {"type": "string"},
                    "range_value": {"type": "number",
                                    "description": "Opening angle or travel as written; 0 if not stated."},
                    "range_unit": {"type": "string",
                                   "enum": ["deg", "rad", "mm", "cm", "m", "in", "ft", "none"]},
                    "range_ref": {"type": "integer"},
                    "range_quote": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["moving_part", "count", "joint_type", "type_ref", "type_quote",
                             "axis", "axis_basis", "axis_description", "axis_ref", "axis_quote",
                             "range_value", "range_unit", "range_ref", "range_quote", "confidence"],
                "additionalProperties": False,
            },
        },
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"feature": {"type": "string"}, "ref": {"type": "integer"},
                               "quote": {"type": "string"}},
                "required": ["feature", "ref", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["joints", "notes"],
    "additionalProperties": False,
}

FRAME = """\
Object frame (stand in front of the product, looking at its front): \
x = left to right, y = front to back, z = up. A drawer that pulls out toward \
you moves along y. A door on a vertical hinge turns about z. A lid hinged \
along its back edge turns about x."""

RULES = """\
Rules:
- List each kind of moving part once, with `count` for identical ones. \
Include only parts that move relative to the body in normal use (drawers, \
doors, lids, flaps, pull-out shelves, wheels are not needed). If nothing \
moves, return an empty list.
- joint_type: prismatic = slides in a straight line, revolute = turns about \
a hinge or pivot.
- range: ONLY an opening angle or travel distance that the documentation \
itself gives for this part (for example "opens 110 degrees", "drawer \
pull-out 27 cm"). Report the number & unit exactly as written. The depth, \
width or size of a part is NOT its travel. If no range is given, use \
range_value 0, range_unit "none" & an empty quote. Never estimate one.
- notes: mechanism features the documentation mentions that affect how the \
part feels, such as soft-closing, push-to-open, pull-out stop, dampers, \
self-closing hinges. One entry each, with a quote.
- confidence: 0 to 1 for the joint as a whole."""

TEXT_PROMPT = """\
Below is text from web pages about this product: {product}

Extract the product's joints (moving parts) for a physics simulator, using \
ONLY what these texts say.

{frame}

{rules}
- Every `*_quote` must be copied character for character from one source \
(a short span, at most about 20 words) & `*_ref` is that source's number. \
Quotes are checked by a program; a quote that is not in the text is thrown away.
- axis_basis: "stated" if the text itself gives the direction (then quote \
it); "inferred" if you derive it from what the part is (a drawer, a door); \
"unknown" otherwise.
- Ignore text about other products (accessories, "goes well with", other sizes).

{sources}"""

MANUAL_PROMPT = """\
The attached PDF is an assembly manual, mostly pictures, for this product: \
{product}

Extract the product's joints (moving parts) for a physics simulator, using \
ONLY what the manual shows.

{frame}

{rules}
- This manual has little or no text, so leave every `*_quote` empty unless \
the words are printed in the manual. Every `*_ref` is the PDF page number \
(first page = 1) that best shows the fact.
- axis_basis: "stated" if a picture shows the direction of motion or the \
hinge position; "inferred" if you derive it only from what the part is.
- A printed number counts as a range only if the picture marks it as an \
opening angle or travel."""


class JointExtractError(RuntimeError):
    """The model's reply could not be used at all."""


# ---- step 1: sources ------------------------------------------------------------

def find_sources(product, queries=None, max_sources=MAX_SOURCES, blocked_domains=(),
                 model=DEFAULT_MODEL, cache=None, client=None):
    """Pages about `product` that have readable text: [(url, text), ...].

    Uses the search layer's `search`, which runs each query through Claude's
    web search tool & fetches the most promising result pages.
    """
    if queries is None:
        queries = (f"{product} product page measurements",
                   f"{product} assembly instructions manual pdf")
    description = ObjectDescription(category="furniture or appliance with moving parts",
                                    model_text=product, search_queries=tuple(queries))
    candidates = search(description, blocked_domains=blocked_domains,
                        max_queries=len(queries), model=model, cache=cache, client=client)
    pages = [(c.url, c.page_text[:MAX_SOURCE_CHARS]) for c in candidates if c.page_text.strip()]
    return pages[:max_sources]


_PDF_LINK = re.compile(r"https?://[^\s)\]\"'<>]+\.pdf", re.IGNORECASE)


def manual_links(sources):
    """PDF links found in the page texts that look like manuals, in order."""
    out = []
    for _url, text in sources:
        for link in _PDF_LINK.findall(text):
            if re.search(r"assembly|instruction|manual", link, re.IGNORECASE) and link not in out:
                out.append(link)
    return out


def remote_size(url):
    """Size in bytes of a file on the web, from a HEAD request; None if unknown."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            return int(r.headers.get("Content-Length") or 0) or None
    except (OSError, ValueError):
        return None


# ---- steps 2 & 3: requests --------------------------------------------------------

def build_text_request(product, sources, model=DEFAULT_MODEL):
    """Arguments for messages.create: the page texts & the extraction task."""
    blocks = "\n\n".join(f"[S{i}] {url}\n<<<\n{text}\n>>>"
                         for i, (url, text) in enumerate(sources, 1))
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": TEXT_PROMPT.format(
            product=product, frame=FRAME, rules=RULES, sources=blocks)}],
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
    }


def build_manual_request(product, pdf_url, model=DEFAULT_MODEL):
    """Arguments for messages.create with the PDF given by URL.

    The API downloads the PDF itself & shows the model each page as an image
    plus any text on it (docs:
    https://platform.claude.com/docs/en/build-with-claude/pdf-support).
    Cost is roughly 1,500 to 3,000 tokens a page.
    """
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": [
            {"type": "document", "source": {"type": "url", "url": pdf_url}},
            {"type": "text", "text": MANUAL_PROMPT.format(product=product, frame=FRAME, rules=RULES)},
        ]}],
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
    }


def _reply_json(response, what):
    if response.get("stop_reason") != "end_turn":
        raise JointExtractError(f"model stopped with '{response.get('stop_reason')}' reading {what}")
    try:
        data = json.loads(final_text(response))
    except json.JSONDecodeError as e:
        raise JointExtractError(f"reply for {what} is not JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("joints"), list):
        raise JointExtractError(f"reply for {what} has no 'joints' list")
    return data


# ---- step 4: the checks -------------------------------------------------------------

def _confidence(raw, basis):
    """Model confidence clamped to 0..1 & then to the ceiling for its basis."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.0
    if value != value:  # NaN
        value = 0.0
    return min(max(value, 0.0), MAX_CONFIDENCE[basis])


def _source(sources, ref):
    """(url, text) for a 1-based source number, or None if out of range."""
    if isinstance(ref, bool) or not isinstance(ref, int) or not 1 <= ref <= len(sources):
        return None
    return sources[ref - 1]


def _stated(value, quote, ref, sources, conf):
    """A Sourced 'stated' fact if the quote is really in source `ref`, else None."""
    src = _source(sources, ref)
    if src is None or not parse.quote_in_text(quote, src[1]):
        return None
    return Sourced(value=value, basis="stated", quote=" ".join(quote.split()), url=src[0],
                   verified=True, confidence=_confidence(conf, "stated"))


def _figure(value, page, pdf_url, conf):
    """A Sourced fact read from a manual picture: never verified, low confidence."""
    page = page if isinstance(page, int) and not isinstance(page, bool) and page >= 1 else None
    return Sourced(value=value, basis="figure", url=pdf_url, page=page,
                   verified=False, confidence=_confidence(conf, "figure"))


def _claimed_range(raw, joint_type):
    """(kind, SI value the model claims) or (None, None) if it claims nothing usable."""
    unit, value = raw.get("range_unit"), raw.get("range_value")
    if unit not in parse.UNIT_TO_SI or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, None
    if value != value or value <= 0:
        return None, None
    kind = "angle" if unit in parse.ANGLE_UNITS else "length"
    # The unit must suit the joint: an angle for a hinge, a length for a slide.
    if (joint_type == "revolute") != (kind == "angle"):
        return None, None
    return kind, value * parse.UNIT_TO_SI[unit]


def _in_bounds(kind, value):
    return 0 < value <= (MAX_ANGLE_RAD if kind == "angle" else MAX_TRAVEL_M)


def build_joint(raw, sources=(), pdf_url=None):
    """Check one proposed joint. Returns (JointRecord or None, [reasons dropped]).

    Exactly one of `sources` (page texts) or `pdf_url` (a manual) is given.
    """
    dropped = []
    part = " ".join(str(raw.get("moving_part") or "").split())[:MAX_PART_CHARS].lower()
    label = part or "(unnamed part)"
    jtype = raw.get("joint_type")
    conf = raw.get("confidence")
    if not part or jtype not in JOINT_TYPES:
        return None, [f"{label}: no usable part name or joint type ({jtype!r})"]
    count = raw.get("count")
    count = count if isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= 100 else 1

    # -- type: without checked evidence that the part exists, drop the joint.
    if pdf_url is None:
        type_fact = _stated(jtype, raw.get("type_quote") or "", raw.get("type_ref"), sources, conf)
        if type_fact is None:
            return None, [f"{label}: type quote not found in the source text: "
                          f"{raw.get('type_quote')!r}"]
    else:
        type_fact = _figure(jtype, raw.get("type_ref"), pdf_url, conf)

    # -- axis
    axis_fact, axis = None, raw.get("axis")
    basis = raw.get("axis_basis")
    if axis in AXES and basis in ("stated", "inferred"):
        if pdf_url is not None:
            axis_fact = _figure(axis, raw.get("axis_ref"), pdf_url, conf)
        elif basis == "stated":
            axis_fact = _stated(axis, raw.get("axis_quote") or "", raw.get("axis_ref"), sources, conf)
            if axis_fact is None:
                dropped.append(f"{label}: 'stated' axis quote not found; kept as inferred")
        if axis_fact is None and pdf_url is None:
            # Inferred from what the part is; its evidence is the type quote.
            axis_fact = Sourced(value=axis, basis="inferred", quote=type_fact.quote,
                                url=type_fact.url, verified=False,
                                confidence=_confidence(conf, "inferred"))

    # -- range: the strictest check. Unknown stays unknown.
    range_fact, units = None, ""
    kind, claimed = _claimed_range(raw, jtype)
    quote = raw.get("range_quote") or ""
    if kind is not None and jtype != "fixed":
        if pdf_url is not None:
            # From a picture: nothing to check the number against.
            if _in_bounds(kind, claimed):
                range_fact = _figure(claimed, raw.get("range_ref"), pdf_url, conf)
            else:
                dropped.append(f"{label}: range from figure out of bounds ({claimed:.3g})")
        else:
            found = parse.find_angles(quote) if kind == "angle" else parse.find_distances(quote)
            value = parse.pick_matching(found, claimed)
            if kind == "angle":
                about_motion = parse.mentions_swing(quote)
            else:  # the travel number itself, not another length in the quote
                travel = parse.pick_matching(parse.find_travel_distances(quote), claimed)
                about_motion = travel is not None
                value = travel if about_motion else value
            if value is None:
                dropped.append(f"{label}: range {raw.get('range_value')} {raw.get('range_unit')} "
                               f"is not a number in its own quote {quote!r}")
            elif not about_motion:
                dropped.append(f"{label}: range quote is not about movement: {quote!r}")
            elif not _in_bounds(kind, value):
                dropped.append(f"{label}: range out of bounds ({value:.3g})")
            else:
                range_fact = _stated(value, quote, raw.get("range_ref"), sources, conf)
                if range_fact is None:
                    dropped.append(f"{label}: range quote not found in the source text: {quote!r}")
        if range_fact is not None:
            units = "rad" if kind == "angle" else "m"
    elif raw.get("range_unit") not in (None, "none") or raw.get("range_value"):
        dropped.append(f"{label}: range {raw.get('range_value')} {raw.get('range_unit')} "
                       f"does not suit a {jtype} joint")

    return JointRecord(moving_part=part, count=count, joint_type=type_fact, axis=axis_fact,
                       axis_description=" ".join(str(raw.get("axis_description") or "").split())[:200],
                       range_max=range_fact, range_units=units), dropped


def build_notes(raw_notes, sources):
    """Mechanism-feature notes whose quotes check out (page text only)."""
    out = []
    for n in raw_notes if isinstance(raw_notes, list) else []:
        if not isinstance(n, dict):
            continue
        feature = " ".join(str(n.get("feature") or "").split())[:80]
        fact = _stated(feature, n.get("quote") or "", n.get("ref"), sources, 1.0) if feature else None
        if fact is not None and fact.quote not in [x.quote for x in out]:
            out.append(fact)
    return out


def _key(joint):
    """Joints from different documents are the same if part & type agree."""
    part = joint.moving_part
    part = part[:-1] if part.endswith("s") and not part.endswith("ss") else part
    return part, joint.joint_type.value


def _merge_axis(text_axis, manual_axis):
    """A checked quote wins. Otherwise, if the manual's picture agrees with
    what was inferred from the text, keep the inferred fact; if it differs,
    the picture is the better evidence (a guess from the part's name can't
    know, say, that a door is a top-hinged flap)."""
    if text_axis is None or manual_axis is None:
        return text_axis or manual_axis
    if text_axis.basis == "stated" or text_axis.value == manual_axis.value:
        return text_axis
    return manual_axis


def merge(text_joints, manual_joints):
    """Join the two lists. Checked text wins; a manual only fills gaps or adds parts."""
    out = list(text_joints)
    for m in manual_joints:
        for i, t in enumerate(out):
            if _key(t) == _key(m):
                out[i] = JointRecord(
                    moving_part=t.moving_part, count=max(t.count, m.count), joint_type=t.joint_type,
                    axis=_merge_axis(t.axis, m.axis),
                    axis_description=t.axis_description or m.axis_description,
                    range_max=t.range_max or m.range_max,
                    range_units=t.range_units or m.range_units)
                break
        else:
            out.append(m)
    return out


# ---- the whole thing -------------------------------------------------------------------

def joints_from_text(product, sources, model=DEFAULT_MODEL, cache=None, client=None):
    """Read page texts. Returns (joints, notes, dropped)."""
    cache = cache if cache is not None else Cache()
    record, _ = call_claude("joints_text", build_text_request(product, sources, model), cache, client)
    data = _reply_json(record["response"], f"page text for '{product}'")
    joints, dropped = [], []
    for raw in data["joints"]:
        joint, reasons = build_joint(raw if isinstance(raw, dict) else {}, sources=sources)
        dropped.extend(reasons)
        if joint is not None:
            joints.append(joint)
    return joints, build_notes(data.get("notes"), sources), dropped


def joints_from_manual(product, pdf_url, model=DEFAULT_MODEL, cache=None, client=None):
    """Read one PDF manual. Returns (joints, dropped)."""
    cache = cache if cache is not None else Cache()
    record, _ = call_claude("joints_manual", build_manual_request(product, pdf_url, model),
                            cache, client)
    data = _reply_json(record["response"], f"manual {pdf_url}")
    joints, dropped = [], []
    for raw in data["joints"]:
        joint, reasons = build_joint(raw if isinstance(raw, dict) else {}, pdf_url=pdf_url)
        dropped.extend(reasons)
        if joint is not None:
            joints.append(joint)
    return joints, dropped


def extract_joints(product, sources=None, manual_urls=None, read_manual=True, queries=None,
                   model=DEFAULT_MODEL, cache=None, client=None, size_of=remote_size):
    """Everything for one product. See the module docstring for the steps.

    sources      [(url, text)] to read instead of searching (tests, reruns).
    manual_urls  PDF links to read instead of the ones found in the pages.
    read_manual  False skips PDF manuals (the dearest step).
    size_of      function giving a PDF's size in bytes; replaced in tests.
    """
    cache = cache if cache is not None else Cache()
    if sources is None:
        sources = find_sources(product, queries=queries, model=model, cache=cache, client=client)
    joints, notes, dropped = [], [], []
    if sources:
        joints, notes, dropped = joints_from_text(product, sources, model, cache, client)
    read = [url for url, _ in sources]

    if read_manual:
        links = list(manual_urls) if manual_urls is not None else manual_links(sources)
        for link in links[:1]:  # one manual: a second rarely adds a joint & doubles the cost
            size = size_of(link)
            if size is None or size > MAX_MANUAL_BYTES:
                dropped.append(f"manual skipped (size {size} bytes, limit {MAX_MANUAL_BYTES}): {link}")
                continue
            try:
                manual_joints, manual_dropped = joints_from_manual(product, link, model, cache, client)
            except (JointExtractError, anthropic.BadRequestError) as e:
                # BadRequestError: the API could not fetch or open the PDF
                # (blocked download, too many pages, not a real PDF).
                dropped.append(f"manual unreadable ({link}): {str(e)[:200]}")
                continue
            joints = merge(joints, manual_joints)
            dropped.extend(manual_dropped)
            read.append(link)
    return ProductJoints(product=product, joints=tuple(joints), notes=tuple(notes),
                         sources=tuple(read), dropped=tuple(dropped))


def field_status(joint):
    """For reports: how each field of a joint is supported.

    {"type": ..., "axis": ..., "range": ...} with values "stated", "inferred",
    "figure" or "absent".
    """
    return {"type": joint.joint_type.basis,
            "axis": joint.axis.basis if joint.axis else "absent",
            "range": joint.range_max.basis if joint.range_max else "absent"}
