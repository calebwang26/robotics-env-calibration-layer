"""Read container facts & rated loads out of documentation.

Given the text of a product page (as physest.search already fetches it), or
what the describer read off an object's label, pull out:

    net contents   what the pack holds, by weight ("NET WT 12 OZ (340g)") or
                   by volume ("23 fl oz")
    pack count     "Pack of 12", "6/Carton": the listing is for several
    capacity       what a reusable container holds ("1.5 L bottle")
    empty weight   the container with nothing in it
    rated load     what a shelf, hook, stool, cart or bin is rated to carry
    package        the page's words for the packaging ("glass jar")

Same rule as the project's spec extractor (physest/search/extract.py), whose
checker this file reuses: a value is kept only if

    1. its quote really appears in the text (ignoring spacing & case), &
    2. the number & unit can be read out of that quote by our own parser
       (physest/search/units.py).

The stored value is the one OUR parser read from the quote, never the model's
digits, & the model never converts units.

Two ways in, sharing the checks:

    extract_facts(text, ...)        one call to the cheapest Claude model the
                                    project uses, through physest.search.llm
                                    (on-disk cache + usage ledger)
    extract_facts_regex(text, ...)  no model: looks for labels such as "net
                                    wt" or "weight capacity" followed by a
                                    quantity. Free, weaker on messy pages, &
                                    used as a second opinion on the model.

This file is standalone: text in, a `ContainerFacts` record out. It does not
touch the search pipeline. `to_solve_kwargs` turns a record into arguments
for the container model (model.py).

A rated load is the MAKER'S RATING: a number chosen with a safety margin for
liability, not a measured failure load. Nothing here knows how much more the
object would really hold.
"""

import json
import re
from dataclasses import dataclass

from physest.containers import allowance, package_types
from physest.search import extract as search_extract
from physest.search import units
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text
from physest.search.types import ObjectDescription, SpecValue

# The cheapest current Claude model, the one the search layer's extractor uses.
DEFAULT_MODEL = search_extract.DEFAULT_MODEL
# Cache & ledger entries from this file are filed under this name.
STEP = "containers_extract"
# Longest text sent to the model (about 15k tokens). Net contents & load
# ratings sit in titles & spec tables, which are near the top; the quote
# check still runs against the full text.
MAX_TEXT_CHARS = 60_000

# Two quantities within this fraction are the same one printed twice
# ("12 oz" & "340 g").
SAME_TOL = 0.03
# Words that say a rating is for one part of the product, not all of it ...
_PER_PART = ("per", "each", "every", "single", "individual")
# ... parts a rating is often given for ("top shelf", "drawer") ...
_PARTS = ("shelf", "drawer", "hook", "tier", "step", "basket", "bin", "tray", "knob", "peg",
          "top", "rail", "rod", "bar", "arm", "level", "compartment", "pocket", "side")
# ... & words that say it is for the whole thing after all ("entire shelf unit").
_WHOLE = ("total", "entire", "overall", "whole", "unit", "combined", "maximum", "max")
# A count above this is not a pack of products (it is "100 count" tea bags).
MAX_PACK = 48


class ExtractError(RuntimeError):
    """The model's reply could not be used (cut off, refused or not JSON)."""


@dataclass(frozen=True)
class ContainerFacts:
    """What one piece of documentation says. Every value carries its quote.

    net_mass, net_volume  contents of ONE item, in kg / m^3. If the listing
                          is a pack & the page gave the total, it has been
                          divided by `pack_count` & the note says so.
    net_options           every distinct net contents found, when there were
                          several & none could be chosen (then net_mass &
                          net_volume are None).
    pack_count            how many items the listing is for, or None.
    capacity              m^3, what a reusable container holds.
    empty_weight          kg, the container alone.
    max_load              kg, the maker's rated load; `max_load_options` has
                          every rating found (per shelf, total, ...), each
                          with the page's words for what it applies to in its
                          note.
    package               the page's words for the packaging, & package_type
                          the kind read from them (package_types.py).
    dropped               "field: reason" for every value that failed a check.
    """

    net_mass: SpecValue | None = None
    net_volume: SpecValue | None = None
    net_options: tuple[SpecValue, ...] = ()
    pack_count: int | None = None
    pack_quote: str = ""
    capacity: SpecValue | None = None
    empty_weight: SpecValue | None = None
    max_load: SpecValue | None = None
    max_load_options: tuple[SpecValue, ...] = ()
    package: str = ""
    package_type: str = ""
    dropped: tuple[str, ...] = ()

    def stated(self):
        """Which fields this documentation states at all: {name: bool}."""
        return {"net_contents": self.net_mass is not None or self.net_volume is not None
                or bool(self.net_options),
                "pack_count": self.pack_count is not None,
                "capacity": self.capacity is not None,
                "empty_weight": self.empty_weight is not None,
                "max_load": self.max_load is not None,
                "package": bool(self.package)}


# ---- the model call -----------------------------------------------------------------
def _claim(what):
    return {
        "type": "object",
        "properties": {
            "value": {"type": "number",
                      "description": f"{what}: the number exactly as printed"},
            "unit": {"type": "string", "description": "the unit exactly as printed next to it"},
            "quote": {"type": "string",
                      "description": "verbatim text from the page containing the label (if "
                                     "any), the number & the unit"},
        },
        "required": ["value", "unit", "quote"],
        "additionalProperties": False,
    }


def _labelled_claim(what, label_name, label_description):
    claim = _claim(what)
    claim["properties"][label_name] = {"type": "string", "description": label_description}
    claim["required"] = [*claim["required"], label_name]
    return claim


SCHEMA = {
    "type": "object",
    "properties": {
        "net_contents": {
            "type": "array",
            "description": "how much product the package holds, as printed: net weight or "
                           "net volume. One entry per size the page lists; usually one",
            "items": _labelled_claim(
                "net contents", "covers",
                "'one item' if this is the contents of a single unit, 'whole pack' if it is "
                "the total of a multi-pack or case, 'unclear' otherwise"),
        },
        "pack_count": {
            "anyOf": [{"type": "null"}, {
                "type": "object",
                "properties": {
                    "count": {"type": "integer",
                              "description": "how many separate items the listing is for"},
                    "quote": {"type": "string",
                              "description": "verbatim text that says so, containing the number"},
                },
                "required": ["count", "quote"], "additionalProperties": False}],
        },
        "capacity": {"anyOf": [{"type": "null"},
                               _claim("volume a reusable container can hold")]},
        "empty_weight": {"anyOf": [{"type": "null"},
                                   _claim("weight of the container with nothing in it")]},
        "max_loads": {
            "type": "array",
            "description": "every load rating the page states: the heaviest load the product "
                           "is rated to carry or hold",
            "items": _labelled_claim(
                "rated load", "applies_to",
                "the page's own words for what the rating covers: 'per shelf', 'total', "
                "'each hook', 'top shelf', ...; empty if the page does not say"),
        },
        "package": {
            "anyOf": [{"type": "null"}, {
                "type": "object",
                "properties": {
                    "description": {"type": "string",
                                    "description": "the packaging in a few words, e.g. 'glass "
                                                   "jar with metal lid'"},
                    "quote": {"type": "string", "description": "verbatim text from the page"},
                },
                "required": ["description", "quote"], "additionalProperties": False}],
        },
    },
    "required": ["net_contents", "pack_count", "capacity", "empty_weight", "max_loads",
                 "package"],
    "additionalProperties": False,
}

PROMPT = """\
You are reading the text of one product page to pull out facts about containers & load ratings.

Rules:
- Report only what is printed in the text. If something is not there, answer null (or an empty list). Never estimate & never use what you know about the product.
- For every number, copy the number & its unit exactly as printed, & give a verbatim quote from the text that contains them. Copy the quote character for character. A quote of one line, one table row or the title is ideal.
- Do not convert units. If the same quantity is printed in two units ("12 oz (340 g)"), report either one & include both in the quote. For "1 lb 4 oz" report the first number & unit & include the whole quantity in the quote.
- net_contents: how much product is inside the package, as sold: "NET WT 12 OZ (340g)", "Net weight: 305 g", "23 fl oz", or the size in the product's name ("Granulated Sugar, 1 lb Box", "Yellow Mustard 20 oz"). Use the unit as printed: "oz" for a weight, "fl oz" for a volume. This is NOT the item weight, shipping weight or gross weight of the package, & not a serving size. Only products sold as a package of something to be used up (food, drink, cleaner, cosmetics, paint) have net contents: the "net weight" of a shelf, tool or appliance is that object's own weight, so leave net_contents empty for it. If the page lists several sizes of the product, list each. "covers" says whether the amount is for one item or for a whole multi-pack.
- pack_count: only if the listing is for several separate items sold together ("Pack of 12", "6/Carton", "Case of 24", "4 x 125 g", "Set of 2"). Not the number of servings, tea bags, sheets or pieces inside one package.
- capacity: the volume a reusable or empty container can hold (a 1.5 L bottle, a 66 qt storage bin). For a product sold full of food or drink, use net_contents instead & leave capacity null.
- empty_weight: the weight of a container with nothing in it, only if the page says so ("empty weight", "tare weight", "weight (empty)"). A plain "weight" or "item weight" also counts if the product is itself an empty container meant to be filled (storage bin, box, bottle, jar, bucket, basket); it does not for a filled product or for anything that is not a container (a stool, a shelf, a hook).
- max_loads: every load rating: "weight capacity", "max load", "load rating", "holds up to", "supports up to", "duty rating". List each one the page states (per shelf, total, each hook) & put the page's own words for what it applies to in "applies_to". This is never the product's own weight.
- package: the packaging of a filled product, if the page describes it (jar, can, bottle, box, pouch & its material).

Page URL: {url}
Page title: {title}

Page text:
<page>
{page}
</page>
"""


def build_prompt(text, title="", url=""):
    return PROMPT.format(url=url, title=title, page=text[:MAX_TEXT_CHARS])


def make_complete(cache=None, client=None, model=DEFAULT_MODEL):
    """The real `complete(prompt, schema) -> dict`: one Claude call, sent
    through physest.search.llm so it is cached on disk & costed in the ledger.
    Tests pass a fake `client` or replace `complete` altogether."""
    cache = cache if cache is not None else Cache()

    def complete(prompt, schema):
        request = search_extract.build_request(prompt, schema, model)
        record, _hit = call_claude(STEP, request, cache, client)
        response = record["response"]
        if response.get("stop_reason") != "end_turn":
            raise ExtractError(f"model stopped early ({response.get('stop_reason')})")
        try:
            return json.loads(final_text(response))
        except json.JSONDecodeError as e:
            raise ExtractError(f"reply is not JSON: {e}") from e

    return complete


# ---- checking an answer ---------------------------------------------------------------
def _verify_amount(claim, text):
    """A net-contents claim may be a weight or a volume. Returns
    (kind, si_value, None) or (None, None, reason). The kind is decided by
    which of our parsers can read the claimed quantity out of the quote, not
    by the model: "oz" in a quote that says "fl oz" is a volume."""
    reasons = []
    for kind in ("weight", "volume"):
        si, reason = search_extract.verify(claim, text, kind)
        if si is not None:
            return kind, si, None
        reasons.append(reason)
    if isinstance(claim, dict) and units.normalize(str(claim.get("unit", ""))) in ("oz", "oz."):
        # The model wrote "oz" for what the quote prints as "fl oz".
        si, reason = search_extract.verify({**claim, "unit": "fl oz"}, text, "volume")
        if si is not None:
            return "volume", si, None
    return None, None, reasons[0]


def _same(a, b):
    return abs(a - b) <= SAME_TOL * max(a, b)


def _distinct(options):
    out = []
    for o in options:
        if not any(o.units == d.units and _same(o.value, d.value) for d in out):
            out.append(o)
    return out


def _in_title(option, title):
    """True if the option's quantity is printed in the page title: a listing's
    title names the size being sold."""
    kind = "weight" if option.units == "kg" else "volume"
    return any(_same(option.value, q) for q in units.quantities_in(title, kind))


def _is_per_part(applies_to, quote=""):
    """True if a rating is for one part of the product ("per shelf", "each
    hook", "top shelf", "max load/shelf") & not for all of it."""
    label = re.findall(r"[a-z]+", units.normalize(applies_to))
    if any(w in _WHOLE for w in label):
        return False
    if any(w in _PER_PART for w in label) or any(w in _PARTS for w in label):
        return True
    q = units.normalize(quote)
    return bool(re.search(r"\bper\b|\beach\b|/\s*[a-z]", q)) and not any(
        re.search(rf"\b{w}\b", q) for w in _WHOLE if w not in ("max", "maximum"))


def _pack_count(claim, text):
    """A checked pack count: the quote is in the text & holds the number."""
    if not isinstance(claim, dict):
        return None, "", "not an object"
    count, quote = claim.get("count"), claim.get("quote")
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= MAX_PACK:
        return None, "", f"count {count!r} is not between 2 & {MAX_PACK}"
    if not isinstance(quote, str) or not search_extract.quote_in_text(quote, text):
        return None, "", "quote not found in the text"
    if not re.search(rf"(?<!\d){count}(?!\d)", quote):
        return None, "", f"{count} does not appear in the quote"
    return count, quote, None


def facts_from_answer(answer, text, title=""):
    """Check a model's (or the regex reader's) raw answer against the text &
    build the ContainerFacts. Everything that fails a check is listed in
    `dropped` instead of being kept."""
    source = "\n".join([title, text])
    dropped = []

    count, pack_quote = None, ""
    if answer.get("pack_count") is not None:
        count, pack_quote, reason = _pack_count(answer["pack_count"], source)
        if reason:
            dropped.append(f"pack_count: {reason}")

    # Net contents: check each, convert a whole-pack amount to one item.
    options = []
    for i, claim in enumerate(answer.get("net_contents") or []):
        kind, si, reason = _verify_amount(claim, source)
        if si is None:
            dropped.append(f"net_contents[{i}]: {reason}")
            continue
        covers = claim.get("covers") if isinstance(claim.get("covers"), str) else ""
        note = ""
        # "4 x 125 g" settles it in code: an amount equal to 125 g is one
        # item, one equal to 4 x 125 g is the whole pack.
        per_item = units.quantities_in(pack_quote, kind) if count else []
        if any(_same(si, q) for q in per_item):
            covers = "one item"
        elif any(_same(si, count * q) for q in per_item):
            covers = "whole pack"
        if count and covers == "whole pack":
            si, note = si / count, f"page gives the total for a pack of {count}; divided"
        elif count and covers != "one item":
            note = f"listing is a pack of {count}: unclear whether this is one item or all"
        options.append(SpecValue(si, "kg" if kind == "weight" else "m^3", claim["quote"], note))
    distinct = _distinct(options)
    # A weight & a volume for the same pack ("12 fl oz (355 ml) ... 13 oz") are
    # two facts, not two sizes; several weights (or several volumes) are sizes.
    net_mass, net_volume, net_options = None, None, ()
    for unit in ("kg", "m^3"):
        same_kind = [o for o in distinct if o.units == unit]
        chosen = None
        if len(same_kind) == 1:
            chosen = same_kind[0]
        elif len(same_kind) > 1:
            titled = [o for o in same_kind if _in_title(o, title)]
            if len(titled) == 1:
                chosen = SpecValue(titled[0].value, unit, titled[0].quote,
                                   "; ".join(n for n in (titled[0].note, "page lists several "
                                             "sizes; this one is in the title") if n))
            else:
                net_options += tuple(same_kind)
                dropped.append(f"net_contents: {len(same_kind)} different amounts & the title "
                               "does not say which is this listing")
        if unit == "kg":
            net_mass = chosen
        else:
            net_volume = chosen

    def checked(field, kind, unit, note=""):
        claim = answer.get(field)
        if claim is None:
            return None
        si, reason = search_extract.verify(claim, source, kind)
        if si is None:
            dropped.append(f"{field}: {reason}")
            return None
        return SpecValue(si, unit, claim["quote"], note)

    capacity = checked("capacity", "volume", "m^3")
    empty = checked("empty_weight", "weight", "kg")

    loads = []
    for i, claim in enumerate(answer.get("max_loads") or []):
        si, reason = search_extract.verify(claim, source, "weight")
        if si is None:
            dropped.append(f"max_loads[{i}]: {reason}")
            continue
        applies = claim.get("applies_to") if isinstance(claim.get("applies_to"), str) else ""
        loads.append(SpecValue(si, "kg", claim["quote"], " ".join(applies.split())))
    loads = _distinct(loads)
    # Which rating is "the" rated load: one that covers the whole product if
    # the page gives one, otherwise the first per-part rating, labelled.
    whole = [o for o in loads if not _is_per_part(o.note, o.quote)]
    max_load = None
    if whole:
        max_load = SpecValue(whole[0].value, "kg", whole[0].quote,
                             "; ".join(n for n in (whole[0].note, "maker's rating") if n))
    elif loads:
        max_load = SpecValue(loads[0].value, "kg", loads[0].quote,
                             f"{loads[0].note}; maker's rating for one part, not the whole")

    package, kind_of_package = "", ""
    p = answer.get("package")
    if isinstance(p, dict) and str(p.get("description", "")).strip():
        if search_extract.quote_in_text(p.get("quote", ""), source):
            package = " ".join(str(p["description"]).split())
            unit = "ml" if (net_volume is not None and net_mass is None) else "g"
            kind_of_package = package_types.package_type_from_text(package, unit)
        else:
            dropped.append("package: quote not found in the text")

    return ContainerFacts(
        net_mass=net_mass, net_volume=net_volume, net_options=net_options,
        pack_count=count, pack_quote=pack_quote, capacity=capacity, empty_weight=empty,
        max_load=max_load, max_load_options=tuple(loads), package=package,
        package_type=kind_of_package, dropped=tuple(dropped))


def extract_facts(text, title="", url="", complete=None, cache=None, client=None,
                  model=DEFAULT_MODEL):
    """Container facts from one page's text, using the model. See the module
    docstring. `complete` may be passed to replace the model call (tests)."""
    if complete is None:
        complete = make_complete(cache=cache, client=client, model=model)
    answer = complete(build_prompt(text, title, url), SCHEMA)
    if not isinstance(answer, dict):
        raise ExtractError("reply is not a JSON object")
    return facts_from_answer(answer, text, title)


# ---- the regex-only reader ------------------------------------------------------------
_NET_RE = re.compile(r"\bnet\s*(?:wt|weight|contents?|content|vol|volume|quantity)\b\.?")
_CAPACITY_RE = re.compile(r"\b(?:capacity|volume)\b")
_EMPTY_RE = re.compile(r"\b(?:empty weight|tare weight|tare|weight \(?empty\)?|"
                       r"weight when empty)\b")
_LOAD_RE = re.compile(
    r"\b(?:(?:max(?:imum)?\.?|rated|safe working|static|dynamic)\s+(?:load|weight)"
    r"(?:\s+(?:capacity|limit|rating))?|(?:load|weight)\s+(?:capacity|limit|rating)|"
    r"duty rating|load rating|(?:holds|supports|carries|rated (?:for|to|at))(?:\s+up to)?)\b")
_PACK_RES = (
    re.compile(r"\b(?:pack|case|set|box|carton|bundle) of (\d{1,2})\b"),
    re.compile(r"(?<![\d.,])(\d{1,2})\s*[- ]?\s*(?:pack|pk|count pack)\b"),
    re.compile(r"(?<![\d.,])(\d{1,2})\s*/\s*(?:pack|carton|case|box|set)\b"),
    # "4 x 125 g", but not the "12 x 8 x 3 in" of a size.
    re.compile(r"(?<![\d.,x] )(?<![\d.,x])(\d{1,2})\s*x\s*\d+(?:[.,]\d+)?\s*"
               r"(?:g|kg|ml|cl|l|oz|fl)\b(?!\s*x)"),
)
def _lines(text):
    """The text as normalized, non-empty lines."""
    return [n for n in (units.normalize(line) for line in text.splitlines()) if n]


def _labelled(lines, pattern, kind):
    """Every (quote, si, line) where a line holds `pattern` & a quantity of
    `kind` that belongs to it. Three layouts are understood:

        Weight capacity: 300 lbs              value after the label
        300 lb. per shelf weight capacity     value before the label
        Weight Capacity                       label alone on its line,
        300 lbs                               value starting the next line

    The value must be the first number after the label (or the last before
    it), so a label never picks up some other line's number.
    """
    found = []
    for i, line in enumerate(lines):
        m = pattern.search(line)
        if not m:
            continue
        quantities = units.scan(line, kind)
        after = [q for q in quantities if q[0] >= m.end()]
        before = [q for q in quantities if q[1] <= m.start()]
        if after and not re.search(r"\d", line[m.end():after[0][0]]):
            q = after[0]
            quote = line[m.start():q[1]]
        elif before and not after:
            q = before[-1]
            quote = line[q[0]:m.end()]
        elif not quantities and i + 1 < len(lines) and not line[m.end():].strip(" :.-"):
            following = units.scan(lines[i + 1], kind)
            if not following or following[0][0] != 0:
                continue
            q = following[0]
            quote = line[m.start():] + " " + lines[i + 1][:q[1]]
        else:
            continue
        found.append((quote.strip(), q[2], line))
    return found


def regex_answer(text, title=""):
    """The same shape of answer the model gives, found with patterns only."""
    lines, norm_title = _lines(text), units.normalize(title)
    answer = {"net_contents": [], "pack_count": None, "capacity": None,
              "empty_weight": None, "max_loads": [], "package": None}
    litre = units.VOLUME_TO_M3["l"]
    # In each claim the value & unit are re-read from the quote by the
    # checker; what is given here only has to agree with it.

    loads = _labelled(lines, _LOAD_RE, "weight")
    for quote, si, line in loads:
        applies = "per part" if _is_per_part("", line) else ""
        answer["max_loads"].append({"quote": quote, "value": si, "unit": "kg",
                                    "applies_to": applies})

    # Net contents: a "net wt"-style label, by weight or by volume. A page
    # that states a load rating is for a shelf or a stool, whose "net weight"
    # is its own weight, not contents.
    if not loads:
        for quote, si, _ in _labelled(lines, _NET_RE, "weight"):
            answer["net_contents"].append({"quote": quote, "value": si, "unit": "kg",
                                           "covers": "unclear"})
        for quote, si, _ in _labelled(lines, _NET_RE, "volume"):
            answer["net_contents"].append({"quote": quote, "value": si / litre, "unit": "l",
                                           "covers": "unclear"})
        # Or the size in the title, when the title holds exactly one amount.
        if not answer["net_contents"] and norm_title:
            amounts = [(si, "kg", 1.0) for _, _, si, _ in units.scan(norm_title, "weight")]
            amounts += [(si, "l", litre) for _, _, si, _ in units.scan(norm_title, "volume")]
            if len(_distinct([SpecValue(si, u) for si, u, _ in amounts])) == 1:
                si, unit, factor = amounts[0]
                answer["net_contents"].append({"quote": norm_title, "value": si / factor,
                                               "unit": unit, "covers": "unclear"})

    for line in [norm_title, *lines]:
        hit = next((m for m in (p.search(line) for p in _PACK_RES) if m), None)
        if hit and 2 <= int(hit.group(1)) <= MAX_PACK:
            answer["pack_count"] = {"count": int(hit.group(1)), "quote": hit.group(0)}
            break

    empty = _labelled(lines, _EMPTY_RE, "weight")
    if empty:
        answer["empty_weight"] = {"quote": empty[0][0], "value": empty[0][1], "unit": "kg"}
    # "Weight capacity" is a load, not a volume: skip lines with a load label.
    for quote, si, line in _labelled(lines, _CAPACITY_RE, "volume"):
        if not _LOAD_RE.search(line):
            answer["capacity"] = {"quote": quote, "value": si / litre, "unit": "l"}
            break
    # A volume in the title of a page that also has a capacity line is the
    # container's capacity ("Storage bin 66 qt"), not net contents.
    if answer["capacity"] is not None:
        answer["net_contents"] = [c for c in answer["net_contents"]
                                  if not (c["unit"] == "l" and c["quote"] == norm_title)]
    return answer


def extract_facts_regex(text, title=""):
    """Container facts from text with no model call. Finds labelled values
    ("NET WT 12 OZ", "Weight capacity: 250 lb", "Pack of 12") & a lone size
    in the title; misses anything phrased less plainly."""
    return facts_from_answer(regex_answer(text, title), text, title)


def facts_from_description(description: ObjectDescription):
    """Container facts from what the describer read off the object itself:
    its `model_text` (the printed label) & `features`. A label that reads
    "NET WT 10.5 OZ (297 g)" is documentation as good as a product page.

    The describer's search queries are left out on purpose: they are its
    guesses about what to look for, not text it saw.
    """
    label = description.model_text or ""
    return extract_facts_regex("\n".join([label, *description.features]), title=label)


# ---- handing the facts to the container model -------------------------------------------
def to_solve_kwargs(facts, contents=None, package_type=None):
    """Keyword arguments for `model.solve` from a ContainerFacts.

    contents      a contents-table name, needed to turn a net VOLUME into a
                  mass (the page rarely says "density")
    package_type  overrides the kind of package read from the page; with
                  neither, the allowance falls back to its all-packages line

    Net mass is preferred over net volume when the page gives both. The fill
    level is NOT set: documentation describes the product as sold, & whether
    the object in front of the robot is still full is not something a page
    can know. Pass fill_fraction yourself (model.FULL for a sealed product).
    """
    kwargs = {}
    if facts.net_mass is not None:
        kwargs["net_mass"] = facts.net_mass.value
    elif facts.net_volume is not None:
        kwargs["net_volume"] = facts.net_volume.value
        if contents is not None:
            kwargs["contents"] = contents
    elif facts.capacity is not None:
        kwargs["capacity"] = facts.capacity.value
        if contents is not None:
            kwargs["contents"] = contents
    if facts.empty_weight is not None:
        kwargs["mass_empty"] = facts.empty_weight.value
    else:
        kwargs["allowance"] = allowance.for_type(package_type or facts.package_type or None)
    return kwargs
