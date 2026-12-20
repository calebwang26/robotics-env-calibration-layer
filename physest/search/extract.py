"""Step B5, the spec extractor: product page text -> ProductSpecs.

Given the readable text of one product page (a `Candidate` from the search
step), pull out the item weight, the shipping weight, the product's
dimensions, its materials & its capacity, each with the exact words on the
page it was read from.

The classic trap is weight. A page often shows two: the weight of the product
itself ("item weight", "net weight") & the weight of the boxed parcel
("shipping weight", "package weight"). They can differ by 5% or by 3x. Using
the boxed weight as the object's mass would quietly make every simulated
object too heavy, so the two are kept in separate fields from start to finish.

How the work is split, & why:

    the language model   FINDS the sentence & says which field it belongs to.
                         It is good at reading messy pages.
    this file's code     CHECKS the model's answer & does all arithmetic.

A model can "hallucinate": return a plausible number that is not on the page.
So for every number the model must also return the exact quote it read it
from, & `verify` below then checks, in plain code:

    1. the quote really appears in the page text (ignoring spacing & case);
    2. the number & unit the model reported can be read out of that quote by
       our own parser (physest/search/units.py);

& drops the value if either check fails. The value that is finally stored is
the one OUR parser read from the quote, converted to SI by a lookup table.
The model never does unit conversion.

There is also `extract_specs_regex`, which uses no model at all: it looks for
labels such as "Item Weight" followed by a quantity. It is weaker on messy
pages, but it is free, it works without an API key, & it serves as an
independent second opinion on the model's item weight (the agreement or
disagreement is written into the value's `note`).

The model call is one injected function, `complete(prompt, schema) -> dict`,
so tests pass a fake & the shared on-disk cache can wrap the real one later.
"""

import json
import re
import warnings

from physest.search import units
from physest.search.types import Candidate, ProductSpecs, SpecValue

# ---- settings -------------------------------------------------------------------
# The cheapest current Claude model. Extraction is "find the sentence & label
# it", which does not need a bigger model; the code checks do the rest.
DEFAULT_MODEL = "claude-haiku-5-5"

# The model reports "2.27 kg" & our parser reads "5 lb" from the same quote
# ("5 lb (2.27 kg)"): both are right & differ only by the page's rounding. A
# claimed value passes if it is within this fraction of a quantity in the quote.
# 2% covers rounding to two significant figures at the low end ("0.5 lb" vs
# "227 g" is 0.1%; "1.1 lb" vs "0.5 kg" is 0.2%) while still rejecting a
# different number.
VALUE_MATCH_TOL = 0.02

# Longest page text sent to the model, in characters (roughly 4 characters per
# token, so about 75k tokens). Claude Haiku 5.5 costs 5x more per token once a
# prompt passes 100k tokens, & a product page's spec table is rarely that deep.
# Longer pages are cut here, with a warning; the quote check still runs against
# the FULL text.
MAX_PAGE_CHARS = 300_000

# The regex & the model's item weight "agree" if within this fraction.
CROSS_CHECK_TOL = 0.05

# Words that mark a weight or size as belonging to the parcel, not the product.
_PACKAGE_WORDS = ("shipping", "package", "packaged", "packaging", "gross", "boxed",
                  "carton", "shipment", "parcel", "in box", "with box")
# Words that mark it as the product itself.
_ITEM_WORDS = ("item", "product", "net", "unit", "assembled", "without packaging",
               "unpackaged")

# Notes written into SpecValue.note. Kept as constants because the estimate
# builder (to_estimate.py) checks for UNLABELLED_NOTE to widen its uncertainty.
UNLABELLED_NOTE = "page says only 'weight': unclear whether packaging is included"
SHIPPING_NOTE = "shipping weight, not item weight"


# ---- quote verification -----------------------------------------------------------
def quote_in_text(quote, page_text):
    """True if `quote` appears in `page_text`, ignoring case, runs of whitespace
    & typographic look-alikes (curly quotes, the multiplication sign).

    This is check 1 against hallucination: a quote the model made up, or
    "tidied", is not on the page & fails here.
    """
    q = units.normalize(quote)
    # A quote of one or two characters would match almost any page.
    return len(q) >= 3 and q in units.normalize(page_text)


def verify(claim, page_text, kind):
    """Check one model-reported value. Returns (si_value, None) if it passes,
    else (None, reason).

    claim      {"value": number, "unit": text, "quote": text} from the model
    page_text  the text the quote must come from
    kind       "weight", "length" or "volume": which units are acceptable

    The returned value is the quantity OUR parser read from the quote, not the
    model's number, so the stored figure never depends on the model's digits.
    """
    if not isinstance(claim, dict):
        return None, "not an object"
    quote, value, unit = claim.get("quote"), claim.get("value"), claim.get("unit")
    if not isinstance(quote, str) or not quote_in_text(quote, page_text):
        return None, "quote not found in the page text"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None, "value is not a positive number"
    try:
        claimed_si = units.convert(value, unit if isinstance(unit, str) else "", kind)
    except KeyError:
        return None, f"unit {unit!r} is not a known {kind} unit"
    # Check 2: the same quantity must be readable from the quote itself.
    # If the quote holds several ("5 lb (2.27 kg)"), take the closest one.
    found = units.quantities_in(quote, kind)
    if found:
        si = min(found, key=lambda q: abs(q - claimed_si))
        if abs(si - claimed_si) <= VALUE_MATCH_TOL * max(si, claimed_si):
            return si, None
    # A mixed quantity ("7 lb 14 oz") can't be written as one number & one
    # unit. If the claim is its leading part (7 lb), the number & unit are in
    # the quote as required, & we store the whole quantity our parser read.
    for total, first_part in units.mixed_quantities_in(quote, kind):
        if abs(first_part - claimed_si) <= VALUE_MATCH_TOL * max(first_part, claimed_si):
            return total, None
    return None, f"{value:g} {unit} does not appear in the quote"


def _has_word(text, words):
    text = units.normalize(text)
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _weight_note(quote):
    """Note for an item weight whose quote never says item / net / product."""
    return "" if _has_word(quote, _ITEM_WORDS) else UNLABELLED_NOTE


# ---- the model call ---------------------------------------------------------------
def _claim_schema(what):
    """JSON schema for one {value, unit, quote} answer, or null if absent."""
    return {
        "anyOf": [
            {"type": "null"},
            {
                "type": "object",
                "properties": {
                    "value": {"type": "number",
                              "description": f"{what}: the number exactly as printed on the page"},
                    "unit": {"type": "string",
                             "description": "the unit exactly as printed next to that number"},
                    "quote": {"type": "string",
                              "description": "verbatim text copied from the page that contains "
                                             "the label, the number & the unit"},
                },
                "required": ["value", "unit", "quote"],
                "additionalProperties": False,
            },
        ]
    }


# The shape the model must answer in. The API enforces it ("structured
# outputs"), so the reply is always valid JSON with exactly these fields.
SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "item_weight": _claim_schema("weight of the product itself, without packaging"),
        "shipping_weight": _claim_schema("weight of the boxed parcel (shipping / package / gross)"),
        "dimensions": {
            "type": "array",
            "description": "the product's own three dimensions (not the package's): exactly "
                           "three entries, or an empty list if the page does not give all three",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["value", "unit", "quote"],
                "additionalProperties": False,
            },
        },
        "materials": {
            "type": "array",
            "description": "what the product is made of, main material first",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "e.g. 'stainless steel'"},
                    "quote": {"type": "string", "description": "verbatim text from the page"},
                },
                "required": ["name", "quote"],
                "additionalProperties": False,
            },
        },
        "capacity": _claim_schema("how much the product holds, as a volume"),
        "max_load": _claim_schema("the heaviest load the product is rated to carry"),
    },
    "required": ["item_weight", "shipping_weight", "dimensions", "materials",
                 "capacity", "max_load"],
    "additionalProperties": False,
}

_PROMPT = """\
You are reading the text of one product page to pull out physical specifications.

Rules:
- Report only what is printed on the page. If something is not there, answer null (or an empty list). Never estimate.
- For every number, copy the number & its unit exactly as printed, & give a verbatim quote from the page that contains the label, the number & the unit. Copy the quote character for character; do not tidy, shorten the middle of, or reword it. A quote of one line or one table row is ideal.
- Do not convert units. If the page prints the same quantity in two units, report either one as printed. For a mixed quantity such as "5 lb 3 oz", report the first number & unit (5, lb) & include the whole "5 lb 3 oz" in the quote; the rest is read from the quote.
- The unit is the unit alone ("in", "cm", "lb"), without an axis letter such as L, W or H.
- item_weight is the product itself with no packaging: labels like "item weight", "product weight", "net weight", or a plain "weight" in the product's specifications.
- shipping_weight is the boxed parcel: labels like "shipping weight", "package weight", "packaged weight", "gross weight". Never put a shipping or package weight in item_weight. If the page gives only a shipping weight, leave item_weight null.
- dimensions are the product's own size (assembled, in use), not the package's. Give exactly three entries, one per side, each with a quote that contains that number; the three may share one quote such as "12 x 8.5 x 3 inches". If the page lists several sizes or variants & it is unclear which one this page is for, answer an empty list.
- If the page lists several variants with different weights, use the one the page title names; if that is unclear, answer null.
- capacity is a volume the product holds (a bottle's 750 ml). max_load is a weight it can carry (a shelf rated for 50 lb). Neither is the product's own weight.
- materials: each with a verbatim quote.

Page URL: {url}
Page title: {title}

Page text:
<page>
{page}
</page>
"""


class AnthropicCompleter:
    """The default `complete` function: one Claude API call per page.

    Calling the object sends `prompt` & returns the model's JSON answer as a
    dict that follows `schema`. It also adds up the tokens used across calls
    (`input_tokens`, `output_tokens`), so a run can report what it cost.

    The `anthropic` package is imported only when the first call is made, so
    importing this module (& running the tests) needs neither the package nor
    an API key. The key is read from the environment by the SDK; this code
    never touches it.
    """

    def __init__(self, model=DEFAULT_MODEL, max_tokens=4000):
        self.model = model
        self.max_tokens = max_tokens
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self._client = None

    def __call__(self, prompt, schema):
        if self._client is None:
            import anthropic  # lazy: see the class docstring
            self._client = anthropic.Anthropic()
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            # "low" effort: little hidden reasoning, which is where output
            # tokens (the expensive kind) go. Copying fields off a page does
            # not need more.
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[{"role": "user", "content": prompt}],
        )
        self.calls += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        # "end_turn" is the only stop reason that guarantees a complete answer:
        # "max_tokens" means the JSON was cut off, "refusal" that there is none.
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"model stopped early ({response.stop_reason}); no usable answer")
        text = next(block.text for block in response.content if block.type == "text")
        return json.loads(text)


def build_prompt(candidate):
    """The full prompt for one page. Split out so the cache can key on it."""
    page = candidate.page_text
    if len(page) > MAX_PAGE_CHARS:
        warnings.warn(
            f"page text for {candidate.url} is {len(page)} characters; only the first "
            f"{MAX_PAGE_CHARS} are sent to the model (see MAX_PAGE_CHARS)", stacklevel=3)
        page = page[:MAX_PAGE_CHARS]
    return _PROMPT.format(url=candidate.url, title=candidate.title, page=page)


# ---- model answer -> checked ProductSpecs -------------------------------------------
def _source_text(candidate):
    """Everything a quote is allowed to come from."""
    return "\n".join([candidate.title, candidate.snippet, candidate.page_text])


def specs_from_answer(answer, candidate):
    """Check a model's raw answer against the page & build the ProductSpecs.

    Returns (specs, dropped), where `dropped` lists "field: reason" for every
    value that failed a check, so a caller can log what was thrown away.
    """
    text = _source_text(candidate)
    dropped = []

    def checked(field, kind):
        claim = answer.get(field)
        if claim is None:
            return None, ""
        si, reason = verify(claim, text, kind)
        if si is None:
            dropped.append(f"{field}: {reason}")
            return None, ""
        return si, claim["quote"]

    item_kg, item_quote = checked("item_weight", "weight")
    ship_kg, ship_quote = checked("shipping_weight", "weight")
    item = SpecValue(item_kg, "kg", item_quote, _weight_note(item_quote)) if item_kg else None
    shipping = SpecValue(ship_kg, "kg", ship_quote, SHIPPING_NOTE) if ship_kg else None

    # A last guard on the classic trap, in code: if the quote the model filed
    # under item weight itself says "shipping" or "package" (& never "item" or
    # "net"), it is a shipping weight whatever the model called it.
    if item and _has_word(item.quote, _PACKAGE_WORDS) and not _has_word(item.quote, _ITEM_WORDS):
        dropped.append("item_weight: quote is labelled as a shipping/package weight; moved")
        if shipping is None:
            shipping = SpecValue(item.value, "kg", item.quote, SHIPPING_NOTE)
        item = None

    # Dimensions: all three sides must pass, or there is no usable size.
    dims = None
    claims = answer.get("dimensions") or []
    if len(claims) == 3:
        sides = [verify(c, text, "length") for c in claims]
        if all(si is not None for si, _ in sides):
            quotes = " ".join(c["quote"] for c in claims)
            if _has_word(quotes, _PACKAGE_WORDS) and not _has_word(quotes, _ITEM_WORDS):
                dropped.append("dimensions: quote is labelled as package dimensions")
            else:
                dims = tuple(si for si, _ in sides)
        else:
            dropped.extend(f"dimensions[{i}]: {reason}"
                           for i, (si, reason) in enumerate(sides) if si is None)
    elif claims:
        dropped.append(f"dimensions: expected 3 sides, got {len(claims)}")

    # Materials carry no number, so the only check is that the quote is real.
    materials = []
    for m in answer.get("materials") or []:
        name = str(m.get("name", "")).strip().lower() if isinstance(m, dict) else ""
        if name and quote_in_text(m.get("quote", ""), text):
            if name not in materials:
                materials.append(name)
        else:
            dropped.append(f"materials: quote for {name or '?'} not found in the page text")

    cap_m3, cap_quote = checked("capacity", "volume")
    load_kg, load_quote = checked("max_load", "weight")
    other = {}
    if load_kg:
        other["max_load"] = SpecValue(load_kg, "kg", load_quote, "rated load, not the item's weight")

    specs = ProductSpecs(
        url=candidate.url, item_weight=item, shipping_weight=shipping, dimensions_m=dims,
        materials=tuple(materials),
        capacity=SpecValue(cap_m3, "m^3", cap_quote) if cap_m3 else None,
        other=other,
    )
    return specs, dropped


# ---- the regex-only extractor -------------------------------------------------------
# After a label, a page puts the value after a colon, a dash, a line break or a
# few filler characters. Allow that much, then the quantity must start.
_AFTER_LABEL = r"[\s:\-()a-z]{0,25}?"
_VALUE_WINDOW = 70  # characters after a label in which the value must END

# "... weight", with up to two words before it to tell which weight it is.
_WEIGHT_LABEL_RE = re.compile(r"((?:[a-z]+[ \-]){0,2})weight\b")
_NOT_A_WEIGHT_OF_THE_ITEM = ("capacity", "limit", "max", "maximum", "load", "rating",
                             "supported", "supports", "user", "recommended")
_DIMENSION_LABEL_RE = re.compile(
    r"((?:[a-z]+[ \-]){0,2})(dimensions?|measurements?|size)\b")
_SIDE_LABEL_RE = re.compile(r"\b(length|width|height|depth)\b")
_SIDES_SPAN = 200  # three labelled sides must start within this many characters
_CAPACITY_LABEL_RE = re.compile(r"\b(capacity|volume)\b")
_MATERIAL_LABEL_RE = re.compile(r"(?im)^[ \t]*materials?[ \t]*[:\-]?[ \t]*\n?[ \t]*([^\n]{2,80})$")


def _value_after(text, pos, kind):
    """A quantity of `kind` that starts right after position `pos` (allowing a
    colon, dash or short filler). Returns (si_value, end_position) or None."""
    window = text[pos:pos + _VALUE_WINDOW]
    for start, end, si, _ in units.scan(window, kind):
        if re.fullmatch(_AFTER_LABEL, window[:start]):
            return si, pos + end
        break  # only the first quantity counts: a later one belongs to another label
    return None


def extract_specs_regex(candidate: Candidate) -> ProductSpecs:
    """Pull specs with label-matching patterns only: no model, no network.

    Finds "<label> <quantity>" pairs, where the words just before "weight" say
    which weight it is. It only trusts a number that directly follows a label,
    so it misses values in free-running prose, & it reads tables only when the
    label & value come out next to each other in the page text. Use it as a
    fallback & as a second opinion, not as the main extractor.
    """
    text = units.normalize(_source_text(candidate))
    item = shipping = bare = None
    other = {}

    for m in _WEIGHT_LABEL_RE.finditer(text):
        before = m.group(1)
        after = text[m.end():m.end() + 12]
        found = _value_after(text, m.end(), "weight")
        if found is None:
            continue
        kg, end = found
        quote = text[m.start():end].strip()
        if _has_word(before, _NOT_A_WEIGHT_OF_THE_ITEM) or _has_word(after, ("capacity", "limit")):
            other.setdefault("max_load", SpecValue(kg, "kg", quote,
                                                   "rated load, not the item's weight"))
        elif _has_word(before, _PACKAGE_WORDS):
            shipping = shipping or SpecValue(kg, "kg", quote, SHIPPING_NOTE)
        elif _has_word(before, _ITEM_WORDS):
            item = item or SpecValue(kg, "kg", quote, "")
        else:
            bare = bare or SpecValue(kg, "kg", quote, UNLABELLED_NOTE)
    # A weight with no qualifier is used only if no explicit item weight exists.
    item = item or bare

    # Dimensions, first choice: a label followed by "A x B x C".
    dims = None
    for m in _DIMENSION_LABEL_RE.finditer(text):
        if _has_word(m.group(1), _PACKAGE_WORDS):
            continue  # package dimensions are not the object's size
        window = text[m.end():m.end() + _VALUE_WINDOW + 30]
        triples = units.scan_triples(window)
        if triples and triples[0][0] <= 40:
            dims = triples[0][2]
            break
    # Second choice: three separately labelled sides ("Width: 12 in" ...). They
    # must sit close together, as in a spec table; three labels scattered over
    # a page ("height" here, "depth" in a paragraph far below) are not one size.
    if dims is None:
        found_sides = []  # (position, label, meters), in reading order
        for m in _SIDE_LABEL_RE.finditer(text):
            if _has_word(text[max(0, m.start() - 20):m.start()], _PACKAGE_WORDS):
                continue
            found = _value_after(text, m.end(), "length")
            if found:
                found_sides.append((m.start(), m.group(1), found[0]))
        for i, (start, _, _) in enumerate(found_sides):
            group = {}
            for pos, label, meters in found_sides[i:]:
                if pos - start > _SIDES_SPAN:
                    break
                group.setdefault(label, meters)
            if len(group) == 3:
                dims = tuple(group.values())
                break

    capacity = None
    for m in _CAPACITY_LABEL_RE.finditer(text):
        found = _value_after(text, m.end(), "volume")
        if found:
            capacity = SpecValue(found[0], "m^3", text[m.start():found[1]].strip())
            break

    # Materials are read from the un-normalized text, because the pattern needs
    # the line breaks that normalize() removes.
    materials = []
    for m in _MATERIAL_LABEL_RE.finditer(_source_text(candidate)):
        for part in re.split(r",|/|;|\band\b|&", m.group(1)):
            name = part.strip().lower().rstrip(".")
            if name and name not in materials:
                materials.append(name)

    return ProductSpecs(url=candidate.url, item_weight=item, shipping_weight=shipping,
                        dimensions_m=dims, materials=tuple(materials), capacity=capacity,
                        other=other)


# ---- the public entry point ---------------------------------------------------------
def _with_note(value, note):
    joined = f"{value.note}; {note}" if value.note else note
    return SpecValue(value.value, value.units, value.quote, joined)


def cross_check(specs, regex_specs):
    """Compare the model's item weight with the regex extractor's & record the
    outcome in the value's note. Nothing is changed or dropped: a disagreement
    is a flag for a human or a later step, since either side can be the wrong one.
    """
    a, b = specs.item_weight, regex_specs.item_weight
    if a is None or b is None:
        return specs
    if abs(a.value - b.value) <= CROSS_CHECK_TOL * max(a.value, b.value):
        note = "regex cross-check agrees"
    else:
        note = f"regex cross-check DISAGREES: it read {b.value:.4g} kg from '{b.quote}'"
    return ProductSpecs(url=specs.url, item_weight=_with_note(a, note),
                        shipping_weight=specs.shipping_weight, dimensions_m=specs.dimensions_m,
                        materials=specs.materials, capacity=specs.capacity, other=specs.other)


def extract_specs(candidate: Candidate, complete=None) -> ProductSpecs:
    """Step B5: one product page -> its checked specifications, in SI units.

    candidate  the page (its `page_text` is what gets read)
    complete   the model call, `complete(prompt, schema) -> dict`. Leave it out
               to use Claude through the `anthropic` package. Tests pass a fake;
               the shared cache can wrap the real one.

    Every number in the result passed the two quote checks described at the top
    of this file. A value the model reported but that failed a check is simply
    absent: a missing value is safe (a later step estimates it), a wrong one is
    not.

    If the page has no text, an empty ProductSpecs is returned & no call is
    made. If no `complete` is given & the `anthropic` package is not installed,
    the regex-only extractor is used instead, with a warning.
    """
    if not _source_text(candidate).strip():
        return ProductSpecs(url=candidate.url)
    regex_specs = extract_specs_regex(candidate)
    if complete is None:
        try:
            import anthropic  # noqa: F401  (only to see whether it is installed)
        except ImportError:
            warnings.warn("the 'anthropic' package is not installed; "
                          "using the regex-only extractor", stacklevel=2)
            return regex_specs
        complete = AnthropicCompleter()
    answer = complete(build_prompt(candidate), SPEC_SCHEMA)
    specs, _dropped = specs_from_answer(answer, candidate)
    return cross_check(specs, regex_specs)
