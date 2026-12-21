"""Read weights, lengths, volumes & dimension triples out of product-page text.

Why this exists: product pages write the same quantity many ways ("5 lb 3 oz",
"2.35 kg", `12" x 8.5" x 3"`, "30 x 20 x 10 cm"). The spec extractor (tracker
item B5) lets a language model FIND the right sentence on the page, but every
number is read & converted to SI here, in plain deterministic code that the
tests cover. A model that converts units in its head can get the arithmetic
wrong without anyone noticing; a lookup table cannot.

Everything is returned in SI: kilograms, meters, cubic meters.

The main entry points:
    parse_weight(text)      first weight in the text, in kg
    parse_length(text)      first length in the text, in m
    parse_volume(text)      first volume in the text, in m^3
    parse_dimensions(text)  first "A x B x C" triple in the text, in m
    quantities_in(text, kind)  EVERY quantity of that kind, for verification

Only the standard library is used.
"""

import re

# ---- conversion tables --------------------------------------------------------
# Multiply by the factor to get SI. Pound, ounce, inch & foot are defined exactly
# in terms of SI (1 lb = 0.45359237 kg, 1 in = 0.0254 m), so nothing is rounded.
# These are the same factors as physest/datasets/abo.py, which uses ABO's
# spelled-out unit names; here every spelling a web page might use maps to one
# short canonical name first.
WEIGHT_TO_KG = {
    "kg": 1.0,
    "g": 1e-3,
    "mg": 1e-6,
    "lb": 0.45359237,
    "oz": 0.45359237 / 16,
}
LENGTH_TO_M = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "in": 0.0254,
    "ft": 0.3048,
}
# US customary liquid measures (a US fluid ounce is exactly 29.5735295625 ml).
# Pages aimed at UK buyers may mean imperial units (about 4% smaller fl oz, 20%
# bigger gallon); we can't tell from the text, so US is assumed.
VOLUME_TO_M3 = {
    "l": 1e-3,
    "ml": 1e-6,
    "floz": 29.5735295625e-6,
    "gal": 3.785411784e-3,
    "qt": 0.946352946e-3,
}

# Every spelling we accept -> canonical unit. Keys are lowercase.
_WEIGHT_ALIASES = {
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "g": "g", "gram": "g", "grams": "g", "gm": "g",
    "mg": "mg", "milligram": "mg", "milligrams": "mg",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
}
_LENGTH_ALIASES = {
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm",
    "centimetre": "cm", "centimetres": "cm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm",
    "millimetre": "mm", "millimetres": "mm",
    "in": "in", "inch": "in", "inches": "in", '"': "in",
    "ft": "ft", "foot": "ft", "feet": "ft", "'": "ft",
}
_VOLUME_ALIASES = {
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml",
    "millilitre": "ml", "millilitres": "ml",
    "fl oz": "floz", "fl. oz": "floz", "floz": "floz",
    "fluid ounce": "floz", "fluid ounces": "floz",
    "gal": "gal", "gallon": "gal", "gallons": "gal",
    "qt": "qt", "quart": "qt", "quarts": "qt",
}

_KINDS = {
    "weight": (_WEIGHT_ALIASES, WEIGHT_TO_KG),
    "length": (_LENGTH_ALIASES, LENGTH_TO_M),
    "volume": (_VOLUME_ALIASES, VOLUME_TO_M3),
}

# In a mixed quantity the big unit comes first & the small one follows:
# "5 lb 3 oz" (weight), 5' 3" (length). Only these pairs are merged.
_MIXED_PAIRS = {("lb", "oz"), ("kg", "g"), ("ft", "in"), ("m", "cm")}


# ---- text clean-up --------------------------------------------------------------
# Pages use typographic look-alikes for the inch & foot marks & for "x". Map them
# all to plain ASCII so one set of patterns covers every page.
_CHAR_MAP = str.maketrans({
    "\u2033": '"', "\u201d": '"', "\u201c": '"',   # double prime, curly quotes
    "\u2032": "'", "\u2019": "'", "\u2018": "'",   # prime, curly apostrophes
    "\u00d7": "x", "\u2715": "x", "\u2716": "x",   # multiplication signs
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",   # non-breaking & thin spaces
    "\u2013": "-", "\u2014": "-",                  # en & em dashes
})


# Single-character fractions ("8½") become " 1/2", which the number pattern
# below already reads as part of a mixed fraction.
_FRACTION_CHARS = {
    "\u00bd": "1/2", "\u00bc": "1/4", "\u00be": "3/4",
    "\u2153": "1/3", "\u2154": "2/3",
    "\u215b": "1/8", "\u215c": "3/8", "\u215d": "5/8", "\u215e": "7/8",
}
_FRACTION_RE = re.compile("[" + "".join(_FRACTION_CHARS) + "]")


def normalize(text):
    """Lowercase, replace look-alike characters & collapse runs of whitespace.

    Used both before parsing numbers & when checking that a quote really appears
    on a page: two strings that differ only in spacing, case or quote style
    normalize to the same thing.
    """
    text = (text or "").translate(_CHAR_MAP).replace("''", '"')
    text = _FRACTION_RE.sub(lambda m: " " + _FRACTION_CHARS[m.group()], text)
    return re.sub(r"\s+", " ", text).strip().lower()


# ---- numbers --------------------------------------------------------------------
# One number, in the forms pages actually use. Order matters: the regex engine
# takes the first alternative that matches, so the longer forms come first.
_NUM = (
    r"(?:"
    r"\d+[ -]\d+/\d+"              # mixed fraction: "8 1/2" or "8-1/2"
    r"|\d+/\d+"                    # fraction: "1/2"
    r"|\d{1,3}(?:\.\d{3})+,\d+"    # European with both: "1.250,5"
    r"|0,\d+"                      # decimal comma after a zero: "0,250"
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"  # thousands separators: "1,250" or "1,250.5"
    r"|\d+,\d{1,2}(?!\d)"          # decimal comma (European): "2,5"
    r"|\d+(?:\.\d+)?"              # plain: "12" or "8.5"
    r"|\.\d+"                      # leading dot: ".5"
    r")"
)


def _to_float(num):
    """Turn one string matched by _NUM into a float."""
    num = num.strip()
    if "/" in num:
        # "8 1/2" -> 8 + 1/2 ; "1/2" -> 0 + 1/2
        whole, _, frac = num.replace("-", " ").rpartition(" ")
        top, bottom = frac.split("/")
        if float(bottom) == 0:
            raise ValueError("fraction with zero denominator")
        return (float(whole) if whole else 0.0) + float(top) / float(bottom)
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", num):
        num = num.replace(".", "")           # European thousands dots
    if re.fullmatch(r"0,\d+|\d+,\d{1,2}|\d{4,},\d+", num):
        return float(num.replace(",", "."))  # decimal comma
    return float(num.replace(",", ""))       # thousands separators


# One separator followed by exactly three digits can be read two ways: "1,250" is
# 1250 in the US & 1.25 in most of Europe; "1.100" is 1.1 in the US & 1100 in
# Europe. Where both readings are plausible for the unit, the number is REFUSED:
# a missing value is safe (a later step estimates it), a 1000x error is not.
#   comma + big metric unit    "1,250 kg"  1250 kg or 1.25 kg: refused
#   dot + small metric unit    "1.100 g"   1.1 g or 1100 g: refused
# Everything else keeps the US reading, because the European one is not
# plausible: "1,250 g" would be 1.25 g, "1.100 kg" would be over a tonne, &
# pounds, ounces, inches & feet are not used where the comma is a decimal.
_AMBIGUOUS_COMMA_UNITS = {"kg", "m", "l"}
_AMBIGUOUS_DOT_UNITS = {"g", "mg", "mm", "ml"}


def _ambiguous(num, unit):
    """True if `num` (as matched by _NUM) has two plausible readings in `unit`."""
    return bool((unit in _AMBIGUOUS_COMMA_UNITS and re.fullmatch(r"[1-9]\d{0,2},\d{3}", num))
                or (unit in _AMBIGUOUS_DOT_UNITS and re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", num)))


def _unit_pattern(aliases):
    """Regex alternation matching any spelling in `aliases`, longest first so
    "inches" is not cut short at "in". Word units must not run on into more
    letters ("5 gallons" is not "5 g"); the marks " & ' have no such rule."""
    words = sorted((a for a in aliases if a[0].isalpha()), key=len, reverse=True)
    marks = [a for a in aliases if not a[0].isalpha()]
    # "fl. oz" contains a dot & a space: allow flexible spacing inside.
    word_alts = "|".join(re.escape(w).replace(r"\ ", r"\s*") for w in words)
    pattern = rf"(?:{word_alts})\.?(?![a-z])"
    if marks:
        pattern += "|" + "|".join(re.escape(m) for m in marks)
    return rf"(?:{pattern})"


def _canonical(unit_text, aliases):
    """'Lbs.' -> 'lb'. Returns None for a spelling we don't know."""
    key = re.sub(r"\s+", " ", unit_text.strip().lower().rstrip("."))
    key = key.replace("fl.oz", "fl oz").replace("fl. oz", "fl oz")
    return aliases.get(key)


def canonical_unit(unit_text, kind):
    """Public form of the above: canonical_unit('Pounds', 'weight') -> 'lb'."""
    return _canonical(normalize(unit_text), _KINDS[kind][0])


def convert(value, unit_text, kind):
    """value in the named unit -> SI. Raises KeyError for a unit we don't know,
    so an unfamiliar unit is never silently treated as something else."""
    unit = canonical_unit(unit_text, kind)
    if unit is None and kind == "length":
        # An axis letter stuck to the unit, as in 24"L or 10 in (W): drop it.
        unit = canonical_unit(re.sub(r"\s*\(?[lwhd]\)?$", "", normalize(unit_text)), kind)
    if unit is None:
        raise KeyError(f"unknown {kind} unit {unit_text!r}")
    return float(value) * _KINDS[kind][1][unit]


# One compiled "number then unit" pattern per kind. (?<![\w.,/]) stops a match
# from starting in the middle of a longer number or word.
_QUANTITY_RE = {
    kind: re.compile(rf"(?<![\w.,/])({_NUM})\s*-?\s*({_unit_pattern(aliases)})")
    for kind, (aliases, _) in _KINDS.items()
}
# A unit written in the LABEL, with a bare number after it: "Weight (g): 136",
# "| Width [mm] | 270 |". Not used when the number has a unit of its own, starts
# a range or an "A x B", or when the bracket follows a number ("12 (g) 8"). Bare
# "(L)" & "(M)" are left out: they usually mean length & size medium.
_ANY_UNIT = "|".join(_unit_pattern(aliases) for aliases, _ in _KINDS.values())
_LABEL_GAP = r"[\s*]*[:=|\-]?[\s*]*"


def _label_unit(aliases):
    return _unit_pattern([a for a in aliases if a[0].isalpha() and a not in ("l", "m")])


_LABEL_QUANTITY_RE = {
    kind: re.compile(
        rf"(?<!\d)(?<!\d )[(\[]\s*(?:in\s+)?({_label_unit(aliases)})\s*[)\]]{_LABEL_GAP}({_NUM})"
        rf"(?![\d/]|[.,]\d)(?!\s*(?:-\s*\d|x\s*\d|%|-?\s*(?:{_ANY_UNIT})))")
    for kind, (aliases, _) in _KINDS.items()
}
# What may sit between the two halves of a mixed quantity: "5 lb 3 oz",
# "5 lb, 3 oz", "5 lb and 3 oz".
_MIXED_GAP_RE = re.compile(r"\s*(?:,|and|&)?\s*")


def scan(text, kind):
    """Every quantity of one kind in already-normalized text.

    Returns a list of (start, end, si_value, si_first_part) in reading order.
    A big unit directly followed by its small partner ("5 lb 3 oz") is one
    quantity; `si_first_part` is then the big part alone (5 lb), & otherwise
    equals `si_value`. That needs a whole number of big units & a small part
    under one of them: "1 lb, 16 oz" is the same weight given twice, not 2 lb.
    Numbers with two plausible readings are left out (see _ambiguous).
    """
    aliases, factors = _KINDS[kind]
    raw = []
    for m in _QUANTITY_RE[kind].finditer(text):
        unit = _canonical(m.group(2), aliases)
        try:
            value = _to_float(m.group(1))
        except ValueError:
            continue
        if kind == "weight" and unit == "oz" and re.search(r"fl(uid)?\.?\s*$", text[:m.start(2)]):
            continue  # "fl oz" is a volume, not a weight
        if _ambiguous(m.group(1), unit):
            continue
        raw.append((m.start(), m.end(), unit, value * factors[unit]))
    for m in _LABEL_QUANTITY_RE[kind].finditer(text):
        unit = _canonical(m.group(1), aliases)
        try:
            value = _to_float(m.group(2))
        except ValueError:
            continue
        if not _ambiguous(m.group(2), unit):
            # Unit None: a labelled number is never half of a mixed quantity.
            raw.append((m.start(2), m.end(2), None, value * factors[unit]))
    raw.sort(key=lambda q: q[0])

    merged, i = [], 0
    while i < len(raw):
        start, end, unit, si = raw[i]
        if i + 1 < len(raw):
            n_start, n_end, n_unit, n_si = raw[i + 1]
            if ((unit, n_unit) in _MIXED_PAIRS and _MIXED_GAP_RE.fullmatch(text[end:n_start])
                    and n_si < factors[unit]
                    and abs(si / factors[unit] - round(si / factors[unit])) < 1e-9):
                merged.append((start, n_end, si + n_si, si))
                i += 2
                continue
        merged.append((start, end, si, si))
        i += 1
    return merged


def _first(text, kind):
    found = scan(normalize(text), kind)
    return found[0][2] if found else None


def parse_weight(text):
    """First weight in the text, in kg, or None. '5 lb 3 oz' -> 2.353..."""
    return _first(text, "weight")


def parse_length(text):
    """First length in the text, in meters, or None."""
    return _first(text, "length")


def parse_volume(text):
    """First volume in the text, in cubic meters, or None."""
    return _first(text, "volume")


# ---- dimension triples ------------------------------------------------------------
# One side of "A x B x C": a number, then optionally a unit & an axis label in
# either order, e.g. `12"`, `12 in`, `12"L`, `12 in (W)`, `12 cm H`, or a label
# first: `L 12`, `Width: 12 in`.
_AXIS = r"(?:length|width|height|depth|diameter|dia|l|w|h|d)"
_LEN_UNIT = _unit_pattern(_LENGTH_ALIASES)
_TERM = (
    rf"(?:\(?{_AXIS}\)?\s*:?\s*)?"          # optional label before the number
    rf"({_NUM})\s*-?\s*"                    # the number (captured)
    rf"(?:\(?{_AXIS}\)?(?![a-z])\s*)?"      # optional label before the unit
    rf"({_LEN_UNIT})?"                      # optional unit (captured)
    rf"(?:\s*\(?{_AXIS}\)?(?![a-z]))?"      # optional label after the unit
)
_SEP = r"\s*(?:x|by|\*)\s*"
_TRIPLE_RE = re.compile(rf"(?<![\w.,/]){_TERM}{_SEP}{_TERM}{_SEP}{_TERM}")
# "Size (cm): " or "(L x W x H, mm) " just before a triple gives its unit.
_TRIPLE_LABEL_UNIT_RE = re.compile(
    rf"[(\[](?:[^()\[\]]{{0,20}}[\s,])?({_label_unit(_LENGTH_ALIASES)})\s*[)\]]{_LABEL_GAP}$")


def scan_triples(text):
    """Every "A x B x C" in already-normalized text, as (start, end, (a, b, c))
    in meters. A unit written once applies to the sides that have none:
    "30 x 20 x 10 cm" is all centimeters. So does a unit in the label before it,
    "Size (cm): 30 x 20 x 10". A triple with no unit at all is skipped, because
    guessing inches vs centimeters would be a 2.54x error."""
    out = []
    for m in _TRIPLE_RE.finditer(text):
        nums = [m.group(1), m.group(3), m.group(5)]
        units = [_canonical(u, _LENGTH_ALIASES) if u else None
                 for u in (m.group(2), m.group(4), m.group(6))]
        if not any(units):
            label = _TRIPLE_LABEL_UNIT_RE.search(text[max(0, m.start() - 40):m.start()])
            if not label:
                continue
            units[2] = _canonical(label.group(1), _LENGTH_ALIASES)
        # Fill each missing unit from the nearest one to its right, else the
        # nearest to its left ("12 x 8 x 3 in" & the rarer "12 in x 8 x 3").
        for i in range(3):
            if units[i] is None:
                right = [u for u in units[i + 1:] if u]
                left = [u for u in units[:i] if u]
                units[i] = right[0] if right else left[-1]
        if any(_ambiguous(n, u) for n, u in zip(nums, units)):
            continue
        try:
            dims = tuple(_to_float(n) * LENGTH_TO_M[u] for n, u in zip(nums, units))
        except ValueError:
            continue
        if min(dims) <= 0:
            continue
        out.append((m.start(), m.end(), dims))
    return out


def parse_dimensions(text):
    """First "A x B x C" in the text -> (a, b, c) in meters, in the order
    written, or None. Handles `12" x 8.5" x 3"`, "30 x 20 x 10 cm",
    "12 x 8.5 x 3 inches", `10"L x 5"W x 3"H` & "12 in. by 8 in. by 3 in."."""
    found = scan_triples(normalize(text))
    return found[0][2] if found else None


def quantities_in(text, kind):
    """EVERY quantity of one kind in the text, in SI, as a list of floats.

    This is what quote verification uses: a claimed value passes only if it
    equals one of the quantities this function can read out of the quote. For
    lengths, the sides of an "A x B x C" triple are included (their unit may be
    written only once, which the plain number-then-unit scan would miss).
    """
    text = normalize(text)
    values = [found[2] for found in scan(text, kind)]
    if kind == "length":
        for _, _, dims in scan_triples(text):
            values.extend(dims)
    return values


def mixed_quantities_in(text, kind):
    """The mixed quantities in the text ("7 lb 14 oz") as a list of
    (total, first_part) in SI: here (3.57, 3.18). Used to accept a claim of
    "7 lb" for that quote & still store the full 7 lb 14 oz."""
    return [(total, first) for _, _, total, first in scan(normalize(text), kind)
            if total != first]
