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

Several item weights on one page. A page may list more than one weight for
"the product": two sizes ("15: 171 g, 15 Plus: 201 g"), or one camera with &
without its battery. The model is asked for ALL of them, each with the page's
own words for which variant it is, & `choose_item_weight` below then picks
one by a fixed rule (never the model's preference), keeps every option in
`ProductSpecs.item_weight_options`, & records how far apart they are when it cannot tell
which applies, so the estimate builder can widen its uncertainty to match.

The model call is one injected function, `complete(prompt, schema) -> dict`.
Tests pass a fake. The real one, from `make_complete`, goes through the search
layer's single API path (llm.py), so every call is saved in the on-disk cache
(cache.py) & costed in the usage ledger (ledger.py).
"""

import dataclasses
import json
import re
import warnings

from physest.search import units
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text
from physest.search.types import Candidate, ProductSpecs, SpecValue

# ---- settings -------------------------------------------------------------------
# The cheapest current Claude model. Extraction is "find the sentence & label
# it", which does not need a bigger model; the code checks do the rest.
DEFAULT_MODEL = "claude-haiku-5-5"
# Room for the model's short private reasoning plus the JSON answer.
MAX_TOKENS = 4000
# The cache & ledger file extraction calls under this step name.
STEP = "extract"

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
# "without packaging" says the opposite of "packaging": read as "unpackaged".
_NOT_PACKAGED_RE = re.compile(
    r"\b(?:without|excluding|excl\.?|not including|w/o|no)\s+(?:the\s+|any\s+)?"
    r"(?:packaging|package|packing|box|carton)\b")

# Notes written into SpecValue.note. Kept as constants because the estimate
# builder (to_estimate.py) checks for UNLABELLED_NOTE to widen its uncertainty.
UNLABELLED_NOTE = "page says only 'weight': unclear whether packaging is included"
NET_NOTE = "net weight of the contents only: the can, box or bottle is not included"
SHIPPING_NOTE = "shipping weight, not item weight"

# ---- settings for the several-item-weights rule (see choose_item_weight) ----
# Two listed weights within this fraction are the same weight printed twice
# ("171 g" in a table & "6.02 oz" in the text), not two variants.
VARIANT_SAME_TOL = 0.02
# When nothing says which variant is ours & the heaviest option is more than
# this many times the lightest, no item weight is reported at all: the page
# is listing different products (a console & its controller), & a midpoint
# between them would describe neither. Below it, the options are close enough
# (sizes of one product, with & without a battery) that "somewhere in this
# range" is a useful statement. 2x is a first guess.
VARIANT_MAX_RATIO = 2.0
# Words in a variant label that carry no identity.
_STOPWORDS = {"a", "an", "and", "the", "of", "for", "with", "without", "in", "to",
              "approx", "approximately", "weight", "model", "version", "size"}


# ---- listings for several units -------------------------------------------------
# A listing for 12 markers gives the weight of 12 markers. These patterns find
# the count where it is stated outright. Deliberately NOT matched: "12 count"
# or "100 ct" (tea bags & cotton buds are counted inside one pack) & a bare
# "case" or "box" (a phone case, a box of crackers).
# A number followed by a unit is a size, not a count ("box of 12 L", "8 L x 20 cm").
# "in" is absent on purpose: "set of 4 in a gift box" is a count.
_NOT_A_SIZE = (r"(?![.,]\d)(?!\s*(?:fl\.?\s*oz|oz|ml|cl|l|litres?|liters?|g|kg|lbs?|qt|gal|"
               r"mm|cm|m|inch(?:es)?|ft)\b)")
_PACK_EXPLICIT = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(?:pack|packs|pkg\.?|pkgs\.?|package|case|cases|box|set|lot|bundle|carton)\s+of\s+"
    r"(\d{1,3})\b" + _NOT_A_SIZE,
    r"\b(?:set|pack|pk|pkg|case|cs|box|carton)\s*/\s*(\d{1,3})\b" + _NOT_A_SIZE,
    r"\b(\d{1,3})\s*[- ]?\s*(?:pack|packs|pk|pc\s+set|piece\s+set)\b",
    r"\b(\d{1,3})\s*(?:/|per)\s*(?:case|pack|box|carton|pk|cs)\b",
    # "6 x 330 ml" & "330 ml x 6", but not two sides of "30 x 20 x 8 L" or
    # "8 L x 20 W" (there L is a length).
    r"(?<![x\u00d7.,])(?<![x\u00d7]\s)\b(\d{1,3})\s*[x\u00d7]\s*\d+(?:\.\d+)?\s*"
    r"(?:fl\.?\s*oz|oz|ml|g|kg|lb|l)\b(?!\s*[x\u00d7])",
    r"\b\d+(?:\.\d+)?\s*(?:fl\.?\s*oz|oz|ml|g|kg|lb|l)\s*[x\u00d7]\s*(\d{1,3})\b"
    + _NOT_A_SIZE + r"(?!\s*(?:[x\u00d7\"]|(?:in|[wdh])\b))",
    r"\(\s*(\d{1,3})\s*(?:count|ct)\s*\)\s*$",
)]
# "24X Spring Clamps": a count only at the very start & before a plural noun.
_PACK_LEADING_X = re.compile(r"^\s*(\d{1,3})\s*[x\u00d7]\s+((?:[a-z][\w\-]*[ ,]*){1,4})", re.IGNORECASE)
_MAGNIFIES = re.compile(r"\b(?:zoom|optical|magnif\w*|loupes?|lens(?:es)?|binoculars?|"
                        r"(?:micro|tele)?scopes?|concentrat\w*|strength|faster|stronger)\b",
                        re.IGNORECASE)
# "10pcs": a count of things sold together, except for the parts of a puzzle or kit.
_PACK_PCS = re.compile(r"\b(\d{1,3})\s*-?\s*pcs\b", re.IGNORECASE)
_MADE_OF_PIECES = re.compile(r"\b(?:puzzles?|jigsaws?|lego|building|bricks?|blocks)\b", re.IGNORECASE)
_PACK_DOZEN = re.compile(r"\b(?:a|one|1|per|by the)?\s*dozen\b", re.IGNORECASE)
# Words that say "several units" without saying how many.
_PACK_VAGUE = re.compile(r"\b(?:multi-?pack|case\s+pack|by\s+the\s+case|per\s+case|full\s+case|"
                         r"bulk\s+(?:case|pack|lot)|wholesale\s+(?:case|lot)|pallet)\b",
                         re.IGNORECASE)
# On OUR side (the describer's words) a count of any kind means the object
# itself is that pack, so the looser "24 count" is accepted too.
_COUNT_LOOSE = re.compile(r"\b(\d{1,3})\s*[- ]?\s*(?:count|ct|pack|pk|pieces|pcs)\b", re.IGNORECASE)


def _loose_pack(text):
    """The match for "24X Spring Clamps" or "10pcs", or None."""
    m = _PACK_LEADING_X.search(text)
    if m and not _MAGNIFIES.search(m.group(2)) and re.search(r"[a-z]{2}(?<!s)s\b", m.group(2), re.I):
        return m
    return None if _MADE_OF_PIECES.search(text) else _PACK_PCS.search(text)


def pack_count(*texts):
    """How many units a listing is for, read from its title & weight quotes.

    Returns (count, phrase):
      (1, "")          nothing says it is more than one unit
      (n, "pack of 12")  an explicit count, with the words that state it
      (None, "multipack") it is several units but the count is not stated
    """
    for text in texts:
        for pattern in _PACK_EXPLICIT:
            m = pattern.search(text or "")
            if m and int(m.group(1)) > 1:
                return int(m.group(1)), " ".join(m.group(0).split())
        m = _loose_pack(text or "")
        if m and int(m.group(1)) > 1:
            return int(m.group(1)), " ".join(m.group(0).split())
        m = _PACK_DOZEN.search(text or "")
        if m:
            return 12, " ".join(m.group(0).split())
    for text in texts:
        m = _PACK_VAGUE.search(text or "")
        if m:
            return None, " ".join(m.group(0).split())
    return 1, ""


def object_counts(*texts):
    """Counts the describer mentioned for OUR object ("24 count", "12 pack")."""
    found = set()
    for text in texts:
        for pattern in (*_PACK_EXPLICIT, _COUNT_LOOSE):
            found.update(int(m.group(1)) for m in pattern.finditer(text or ""))
        m = _loose_pack(text or "")
        if m:
            found.add(int(m.group(1)))
        if _PACK_DOZEN.search(text or ""):
            found.add(12)
    return found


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


def _same(a, b):
    return abs(a - b) <= VALUE_MATCH_TOL * max(a, b)


# "0.2 lbs shipping weight": a label right after the number, with nothing
# following it. "0.2 lbs package width 3.88 in" is not one: that is the next field.
_BARE_LABEL_AFTER_RE = re.compile(
    r"\s*,?\s*(?:(?:including|incl\.?|with|in)\s+)?(?:"
    + "|".join(sorted(_PACKAGE_WORDS + _ITEM_WORDS, key=len, reverse=True))
    + r")(?:\s+weight)?\s*(?=$|[.,;)|])")


def _attached_label(text, end, values, kind="weight"):
    """The words attached directly after a quantity that ends at `end`, e.g.
    "(package weight)" in "0.2 lbs (package weight)", else "". A bracket holding
    another one ("1.9 lb (3 lb packaged)") describes that one, not ours: `values`
    are ours in SI (one weight, or the three sides of a size)."""
    label = ""
    while m := re.match(r"\s*\(([^()]*)\)", text[end:]):
        others = units.quantities_in(m.group(1), kind)
        if all(any(_same(o, v) for v in values) for o in others):
            label += " " + m.group(1)
        end += m.end()
    m = _BARE_LABEL_AFTER_RE.match(text[end:])
    return label + (m.group(0) if m else "")


def _spans(text):
    """Every quantity in normalized text as (start, end, kind, SI value), in
    reading order. An "A x B x C" size is one span, with its three sides."""
    spans = [(s, e, kind, si) for kind in ("weight", "length", "volume")
             for s, e, si, _ in units.scan(text, kind)]
    spans += [(s, e, "length", sides) for s, e, sides in units.scan_triples(text)]
    return sorted(spans, key=lambda q: q[:2])


def _words_before(text, spans, pos):
    """The words that lead up to the quantity at `pos` (see _own_label)."""
    before = ""
    while earlier := [q for q in spans if q[1] <= pos]:
        start, stop, kind, _ = max(earlier, key=lambda q: (q[1], -q[0]))
        gap = text[stop:pos]
        before = gap + before
        same_clause = kind != "weight" and re.match(r"\s*(?:[,;&]|and\b)", gap)
        if re.search(r"[a-z]", gap) and not same_clause:
            return before
        pos = start
    return text[:pos] + before


def _own_label(quote, kg):
    """The part of a quote that labels the weight `kg`: (before, after).

    A quote often runs over several fields of a spec table, as in "Weight 0.2
    lbs Package Width 3.88 in", & only this weight's own words may decide what
    it is. `before` reaches back to the previous quantity, & past it when
    there are no words in between ("Package Weight 5 lb (2.27 kg)", "Package
    Dimensions: 10 x 5 x 3 in; 1.2 lb") or when the same clause goes on
    ("Package size 10 x 5 x 3 in, weight 2 lb"). `after` is what
    _attached_label finds.
    """
    # Line breaks separate fields, so keep them visible as "|"; if that splits
    # the weight itself ("1 lb\n3 oz"), read the quote as one line.
    for raw in (re.sub(r"\s*\n\s*", " | ", quote.strip()), quote):
        text = _NOT_PACKAGED_RE.sub("unpackaged", units.normalize(raw))
        spans = _spans(text)
        ours = [(s, e) for s, e, kind, si in spans if kind == "weight" and _same(si, kg)]
        if ours:
            pos, end = ours[0]
            return _words_before(text, spans, pos), _attached_label(text, end, (kg,))
    return _NOT_PACKAGED_RE.sub("unpackaged", units.normalize(quote)), ""


def _is_package_label(before, after=""):
    """True if a weight's own label says it is the parcel's weight.

    The words next to "weight" decide first, & there shipping / package / gross
    beat item / product: "Item Package Weight" is a package weight. ("Net" is
    kept: a net package weight is without the package.) Only when they are
    silent do the words further away count, as in a "Packaging" heading, &
    there an item word wins.
    """
    near = list(_WEIGHT_LABEL_RE.finditer(before))
    own = (near[-1].group(1) + before[near[-1].end():] if near else before) + " " + after
    if _has_word(own, _PACKAGE_WORDS):
        return not _has_word(own, ("net",)) or _has_word(own, ("gross", "shipping"))
    return _has_word(before, _PACKAGE_WORDS) and not _has_word(before + " " + after, _ITEM_WORDS)


def _is_package_side(quote, side, sides):
    """True if the length `side` is labelled in its quote as the package's.

    The same idea as for weights: the nearest label that says package or item
    decides, & in one label package beats item, so "Item Package Dimensions" is
    the package. `sides` are all three sides: a size written "A x B x C" must
    match all of them, if any in the quote does. If the quote gives the same
    number for the item as well, it is not the package's.
    """
    text = _NOT_PACKAGED_RE.sub("unpackaged", units.normalize(
        re.sub(r"\s*\n\s*", " | ", quote.strip())))
    spans = _spans(text)
    triples = [q for q in spans if isinstance(q[3], tuple)]
    ours = [q for q in triples
            if all(_same(a, b) for a, b in zip(sorted(q[3]), sorted(sides)))]
    if not ours:
        ours = [q for q in spans if q[2] == "length" and any(
            _same(v, side) for v in (q[3] if isinstance(q[3], tuple) else (q[3],)))]

    def package(start, end):
        before = _words_before(text, spans, start)
        labels = list(_SIZE_LABEL_RE.finditer(before))
        near = [m.group(1) for m in reversed(labels)]
        if labels:  # "dimensions (package):" says it after the label word
            near[0] += " " + before[labels[-1].end():]
        for words in [_attached_label(text, end, sides, "length"), *near]:
            if _has_word(words, _PACKAGE_WORDS):
                return True
            if _has_word(words, _ITEM_WORDS):
                return False
        return False

    return bool(ours) and all(package(s, e) for s, e, _, _ in ours)


def _weight_note(quote, kg):
    """Note for an item weight whose own label never says item / net / product."""
    return "" if _has_word(" ".join(_own_label(quote, kg)), _ITEM_WORDS) else UNLABELLED_NOTE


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
        "item_weights": {
            "type": "array",
            "description": "every weight the page gives for the product itself, without "
                           "packaging: one entry per variant or configuration; usually one",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": "number",
                              "description": "the number exactly as printed on the page"},
                    "unit": {"type": "string",
                             "description": "the unit exactly as printed next to that number"},
                    "quote": {"type": "string",
                              "description": "verbatim text copied from the page that contains "
                                             "the label, the number & the unit"},
                    "variant": {"type": "string",
                                "description": "the page's own words for which variant or "
                                               "configuration this weight is for (a size, a model "
                                               "name, 'including battery'); empty if the page "
                                               "gives only one"},
                },
                "required": ["value", "unit", "quote", "variant"],
                "additionalProperties": False,
            },
        },
        "shipping_weight": _claim_schema("weight of the boxed parcel (shipping / package / gross)"),
        "net_content_weight": _claim_schema(
            "for a packaged consumable only: the net weight of its contents as printed on "
            "the pack or in the page title or size line"),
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
    "required": ["item_weights", "shipping_weight", "net_content_weight", "dimensions",
                 "materials", "capacity", "max_load"],
    "additionalProperties": False,
}

_PROMPT = """\
You are reading the text of one product page to pull out physical specifications.

Rules:
- Report only what is printed on the page. If something is not there, answer null (or an empty list). Never estimate.
- For every number, copy the number & its unit exactly as printed, & give a verbatim quote from the page that contains the label, the number & the unit. Copy the quote character for character; do not tidy, shorten the middle of, or reword it. A quote of one line or one table row is ideal.
- Do not convert units. If the page prints the same quantity in two units, report either one as printed. For a mixed quantity such as "5 lb 3 oz", report the first number & unit (5, lb) & include the whole "5 lb 3 oz" in the quote; the rest is read from the quote.
- The unit is the unit alone ("in", "cm", "lb"), without an axis letter such as L, W or H.
- item_weights are weights of the product itself with no packaging: labels like "item weight", "product weight", "net weight", or a plain "weight" in the product's specifications. Most pages give one. If the page gives several (different sizes or models of the product, or one product with & without its battery, lid or accessories), list every one, each with its own quote, & put the page's own words for which one it is in "variant" (for example "15 Plus", "Twin XL", "Including Battery And Memory Card"). Do not choose between them; that is done later. Do not list weights of separate accessories or of other products.
- shipping_weight is the boxed parcel: labels like "shipping weight", "package weight", "packaged weight", "gross weight", or a weight listed under a "Packaging" heading. Never put a shipping or package weight in item_weights. If the page gives only a shipping weight, leave item_weights empty.
- net_content_weight is only for a packaged consumable (food, drink, a cleaner, a cosmetic, paint: something sold by how much is inside): the net weight of the contents of ONE pack, which is what the label prints. It is often only in the page title or a size line: "Domino Sugar, 1 lb Box", "SPAM Classic, NET WT 12 OZ (340g)", "Size: 20 oz". Put it here & NOT in item_weights, because the can, box or bottle weighs extra. It must be a weight (oz, lb, g, kg); a volume such as "23 fl oz" or "750 ml" is capacity. For anything that is not a packaged consumable (a tool, a bottle sold empty, a device) answer null here, & a "net weight" on its page is an item weight as before.
- dimensions are the product's own size (assembled, in use), not the package's. Give exactly three entries, one per side, each with a quote that contains that number; the three may share one quote such as "12 x 8.5 x 3 inches". If the page lists several sizes or variants & it is unclear which one this page is for, answer an empty list.
- capacity is a volume the product holds (a bottle's 750 ml). max_load is a weight it can carry (a shelf rated for 50 lb). Neither is the product's own weight.
- materials: each with a verbatim quote.

Page URL: {url}
Page title: {title}

Page text:
<page>
{page}
</page>
"""


def build_request(prompt, schema, model=DEFAULT_MODEL):
    """Keyword arguments for the API's messages.create for one extraction."""
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {
            # "low" effort: little hidden reasoning, which is where output
            # tokens (the expensive kind) go. Copying fields off a page does
            # not need more.
            "effort": "low",
            # Structured output: the API guarantees JSON of exactly this shape.
            "format": {"type": "json_schema", "schema": schema},
        },
    }


class ExtractError(RuntimeError):
    """The model's reply could not be used (cut off, refused or not JSON)."""


def make_complete(cache=None, client=None, model=DEFAULT_MODEL):
    """The real `complete(prompt, schema) -> dict`: one Claude call per page,
    sent through llm.call_claude like every other call in the search layer.

    That one path looks in the on-disk cache first (a repeat costs nothing),
    writes the tokens of every real request to the usage ledger, & reads the
    API key from the environment itself. This file never touches the key.

    cache   the shared Cache (default: the standard cache folder)
    client  a fake API client for tests; None means the real one
    """
    cache = cache if cache is not None else Cache()

    def complete(prompt, schema):
        record, _hit = call_claude(STEP, build_request(prompt, schema, model), cache, client)
        response = record["response"]
        # "end_turn" is the only stop reason that guarantees a complete answer:
        # "max_tokens" means the JSON was cut off, "refusal" that there is none.
        if response.get("stop_reason") != "end_turn":
            raise ExtractError(f"model stopped early ({response.get('stop_reason')}); "
                               "no usable answer")
        try:
            return json.loads(final_text(response))
        except json.JSONDecodeError as e:
            raise ExtractError(f"reply is not JSON: {e}") from e

    return complete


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


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOPWORDS]


def _distinct_weights(options):
    """The options with repeats removed: weights within VARIANT_SAME_TOL of an
    earlier one are the same weight printed twice."""
    distinct = []
    for opt in options:
        if not any(abs(opt.value - d.value) <= VARIANT_SAME_TOL * max(opt.value, d.value)
                   for d in distinct):
            distinct.append(opt)
    return distinct


def choose_item_weight(options, hints=()):
    """Pick ONE item weight from the verified ones a page lists.

    options  SpecValues in kg; each one's `note` is the page's variant label
             ("15 Plus", "including battery"), possibly empty
    hints    text that identifies OUR object: the model number & features from
             the describer, the page title, ...

    Returns (chosen, spread_kg, rule): `chosen` is a SpecValue or None,
    `spread_kg` is how far the true weight may be from it because of the
    choice (0 when the choice is clear), & `rule` says in words what was done.

    The rule, in order:
      1. Weights within VARIANT_SAME_TOL of each other are one weight.
      2. One weight left: use it.
      3. Otherwise look at each option's variant label, but only at the words
         that tell the labels apart: a word every label shares ("Nintendo
         Switch" in "Nintendo Switch Lite" & "Nintendo Switch OLED") says
         nothing about which one is ours.
         a. An option whose telling words appear in the hints wins: the
            largest share of them, then the largest number. For hints
            "iPhone 15 Plus", label "15 Plus" wins over "15" on "plus".
         b. If no option's telling words appear, the plain one wins: a label
            with no telling words at all (it is contained in every other
            label) whose own words are all in the hints. For hints
            "iPhone 15", label "15" wins over "15 Plus".
         Either way there must be exactly one winner.
      4. No winner: if the options are within VARIANT_MAX_RATIO of each
         other, use the midpoint of the lightest & heaviest, & report half
         their range as the spread (so every option is within one spread of
         the value). If they are further apart, use none.
    """
    distinct = _distinct_weights(options)
    if not distinct:
        return None, 0.0, ""
    if len(distinct) == 1:
        return distinct[0], 0.0, ""

    hint_words = set(_tokens(" ".join(hints)))
    labels = [set(_tokens(opt.note)) for opt in distinct]
    shared = set.intersection(*labels)
    listed = ", ".join(f"{o.value:.4g} kg ({o.note or 'no label'})" for o in distinct)
    prefix = f"page lists {len(distinct)} item weights [{listed}]"

    # 3a. Positive evidence: a telling word of the label is in the hints.
    scored = []
    for opt, words in zip(distinct, labels):
        telling = words - shared
        hits = len(telling & hint_words)
        if hits:
            scored.append((hits / len(telling), hits, opt))
    if scored:
        best = max(s[:2] for s in scored)
        winners = [opt for share, hits, opt in scored if (share, hits) == best]
        if len(winners) == 1:
            return winners[0], 0.0, (f"{prefix}; chose '{winners[0].note}' because its "
                                     "label best matches the object")
    else:
        # 3b. The plain variant: nothing extra in its label, & no other
        # variant's extra words describe our object.
        plain = [opt for opt, words in zip(distinct, labels)
                 if words and not (words - shared) and words <= hint_words]
        if len(plain) == 1:
            return plain[0], 0.0, (f"{prefix}; chose '{plain[0].note}': the plain variant, "
                                   "& nothing about the object names another")

    low = min(distinct, key=lambda o: o.value)
    high = max(distinct, key=lambda o: o.value)
    if high.value > VARIANT_MAX_RATIO * low.value:
        return None, 0.0, (f"{prefix} more than {VARIANT_MAX_RATIO:g}x apart & nothing says "
                           "which is ours: none used")
    middle = (low.value + high.value) / 2
    spread = (high.value - low.value) / 2
    chosen = SpecValue(middle, "kg", " | ".join(o.quote for o in distinct), "")
    return chosen, spread, (f"{prefix} & nothing says "
                            f"which is ours: using the midpoint {middle:.4g} kg, "
                            f"+- {spread:.4g} kg to cover them all")


def specs_from_answer(answer, candidate, hints=()):
    """Check a model's raw answer against the page & build the ProductSpecs.

    `hints` is text identifying our object, used only to choose between
    several item weights (see choose_item_weight); the page title is always
    added to it.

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

    ship_kg, ship_quote = checked("shipping_weight", "weight")
    shipping = SpecValue(ship_kg, "kg", ship_quote, SHIPPING_NOTE) if ship_kg else None

    # Every item weight the model listed, each checked on its own. (A single
    # "item_weight" answer, the older shape, is read as a list of one.)
    claims = answer.get("item_weights")
    if claims is None:
        claims = [answer["item_weight"]] if answer.get("item_weight") else []
    options = []
    for i, claim in enumerate(claims):
        kg, reason = verify(claim, text, "weight")
        if kg is None:
            dropped.append(f"item_weights[{i}]: {reason}")
            continue
        quote = claim["quote"]
        # A last guard on the classic trap, in code: if this weight's own label
        # in the quote says "shipping" or "package", it is a shipping weight
        # whatever the model called it. Words of other fields don't count.
        if _is_package_label(*_own_label(quote, kg)):
            dropped.append(f"item_weights[{i}]: quote is labelled as a shipping/package "
                           "weight; moved")
            shipping = shipping or SpecValue(kg, "kg", quote, SHIPPING_NOTE)
            continue
        variant = claim.get("variant") if isinstance(claim.get("variant"), str) else ""
        options.append(SpecValue(kg, "kg", quote, " ".join(variant.split())))

    net_kg, net_quote = checked("net_content_weight", "weight")
    net = SpecValue(net_kg, "kg", net_quote, NET_NOTE) if net_kg else None

    other = {}
    item, spread, rule = choose_item_weight(options, tuple(hints) + (candidate.title,))
    kept_options = ()
    if rule:
        # More than one distinct weight: keep them all, visibly.
        kept_options = tuple(_distinct_weights(options))
        if item is None:
            dropped.append(f"item_weights: {rule}")
    if item is not None:
        notes = [n for n in (_weight_note(item.quote, item.value), rule) if n]
        item = SpecValue(item.value, "kg", item.quote, "; ".join(notes))

    # Dimensions: all three sides must pass, or there is no usable size.
    dims = None
    claims = answer.get("dimensions") or []
    if len(claims) == 3:
        sides = [verify(c, text, "length") for c in claims]
        if all(si is not None for si, _ in sides):
            sizes = tuple(si for si, _ in sides)
            quotes = " ".join(c["quote"] for c in claims)
            # Either only package words in the quotes, or a side whose own label
            # says package although an item word is there too.
            if (_has_word(quotes, _PACKAGE_WORDS) and not _has_word(quotes, _ITEM_WORDS)
                    or any(_is_package_side(c["quote"], si, sizes)
                           for c, si in zip(claims, sizes))):
                dropped.append("dimensions: quote is labelled as package dimensions")
            else:
                dims = sizes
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
    if load_kg:
        other["max_load"] = SpecValue(load_kg, "kg", load_quote, "rated load, not the item's weight")

    specs = ProductSpecs(
        url=candidate.url, item_weight=item, shipping_weight=shipping, net_weight=net,
        dimensions_m=dims, materials=tuple(materials),
        capacity=SpecValue(cap_m3, "m^3", cap_quote) if cap_m3 else None,
        other=other, item_weight_options=kept_options,
        item_weight_spread=spread if (item is not None and spread > 0) else None,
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
_SIZE_LABEL_RE = re.compile(  # either of a whole size or of one side
    r"((?:[a-z]+[ \-]){0,2})(?:dimensions?|measurements?|size|length|width|height|depth)\b")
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
        elif _is_package_label(_NOT_PACKAGED_RE.sub("unpackaged", quote),
                               _attached_label(text, end, (kg,))):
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
    return dataclasses.replace(specs, item_weight=_with_note(a, note))


def extract_specs(candidate: Candidate, complete=None, hints=(), cache=None,
                  client=None, model=DEFAULT_MODEL) -> ProductSpecs:
    """Step B5: one product page -> its checked specifications, in SI units.

    candidate  the page (its `page_text` is what gets read)
    complete   the model call, `complete(prompt, schema) -> dict`. Leave it out
               to use Claude through the shared cached path (`make_complete`
               with `cache`, `client` & `model`). Tests pass a fake.
    hints      text identifying our object (model number, features); used only
               to choose between several item weights on one page

    Every number in the result passed the two quote checks described at the top
    of this file. A value the model reported but that failed a check is simply
    absent: a missing value is safe (a later step estimates it), a wrong one is
    not. Use `extract_specs_detailed` to also get the list of what was dropped.

    If the page has no text, an empty ProductSpecs is returned & no call is made.
    """
    return extract_specs_detailed(candidate, complete, hints, cache, client, model)[0]


def extract_specs_detailed(candidate: Candidate, complete=None, hints=(), cache=None,
                           client=None, model=DEFAULT_MODEL):
    """Like extract_specs, but returns (specs, dropped): `dropped` lists
    "field: reason" for each value the model gave that failed a check."""
    if not _source_text(candidate).strip():
        return ProductSpecs(url=candidate.url), []
    if complete is None:
        complete = make_complete(cache, client, model)
    answer = complete(build_prompt(candidate), SPEC_SCHEMA)
    specs, dropped = specs_from_answer(answer, candidate, hints)
    return cross_check(specs, extract_specs_regex(candidate)), dropped
