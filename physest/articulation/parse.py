"""Deterministic checks for joint extraction: no model is involved here.

The model proposes "the drawer pulls out 27 cm, & here is the quote". This
file is what decides whether to believe it:

  * `quote_in_text`  is the quote really in the page we read?
  * `find_angles` / `find_distances`  read the numbers & units out of the
    quote with ordinary pattern matching & convert them to SI (radians,
    metres), so a number never comes from the model's arithmetic.

Kept free of any API code so it can be tested exhaustively & reused.
"""

import math
import re
import unicodedata

# ---- quotes ---------------------------------------------------------------

MIN_QUOTE_CHARS = 4  # shorter "quotes" (e.g. "cm") would match almost any page

_TYPOGRAPHY = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2033": '"', "\u2032": "'",
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00ba": "\u00b0",
})


def _squash(text):
    """Text reduced to what matters for comparing: lower case, no spaces.

    Pages reach us as rough plain text where a label & its value can be run
    together ("Drawer pull-out27 cm") & the model tends to tidy that up
    when quoting ("Drawer pull-out 27 cm"). Removing all white space, list
    markers & typographic variants makes those equal while still requiring
    every letter & digit to be present in the same order.
    """
    text = unicodedata.normalize("NFKC", text.translate(_TYPOGRAPHY)).translate(_TYPOGRAPHY).lower()
    return re.sub(r"[\s*_`#|]+", "", text)


def quote_in_text(quote, text):
    """True if `quote` appears in `text`, ignoring spacing, case & markup."""
    q = _squash(quote or "")
    return len(q) >= MIN_QUOTE_CHARS and q in _squash(text or "")


# ---- numbers ----------------------------------------------------------------

# A number: "27", "27.5", "27,5", "15 3/4", "3/4". Not preceded by a
# digit, dot or comma, so we never start in the middle of another number.
_NUMBER = (r"(?<![\d.,/])"
           r"(?:(?P<whole>\d+(?:[.,]\d+)?)(?:\s+(?P<num>\d+)\s*/\s*(?P<den>\d+))?"
           r"|(?P<num2>\d+)\s*/\s*(?P<den2>\d+))")


def _number_value(m):
    """The float value of a _NUMBER match."""
    if m.group("num2"):
        return int(m.group("num2")) / int(m.group("den2")) if int(m.group("den2")) else None
    value = float(m.group("whole").replace(",", "."))
    if m.group("num"):
        if int(m.group("den")) == 0:
            return None
        value += int(m.group("num")) / int(m.group("den"))
    return value


# Metres per unit. Longer spellings first so "mm" is not read as "m".
_LENGTH_UNITS = [
    (r"millimet(?:er|re)s?|mm", 0.001),
    (r"centimet(?:er|re)s?|cm", 0.01),
    (r"inch(?:es)?|in\.?(?![a-z])|\"", 0.0254),
    (r"feet|foot|ft\.?(?![a-z])", 0.3048),
    (r"met(?:er|re)s?|m(?![a-z])", 1.0),
]
_LENGTH_RE = re.compile(
    _NUMBER + r"\s*(?P<unit>" + "|".join(u for u, _ in _LENGTH_UNITS) + ")",
    re.IGNORECASE)

# "110\u00b0", "110 degrees", "110-degree", "110 deg". Not a temperature: "40\u00b0C".
_ANGLE_RE = re.compile(
    _NUMBER + r"\s*-?\s*(?:\u00b0(?!\s*[CFcf]\b)|degrees?\b|deg\b)", re.IGNORECASE)


_FRACTION_TEXT = {"\u00bc": " 1/4", "\u00bd": " 1/2", "\u00be": " 3/4", "\u215b": " 1/8",
                  "\u215c": " 3/8", "\u215d": " 5/8", "\u215e": " 7/8", "\u2044": "/"}


def _clean(text):
    """Text ready for number matching: one-character fractions spelled out
    ("15\u00be" -> "15 3/4") BEFORE Unicode normalisation, which would
    otherwise glue the digits together as "153/4"."""
    text = text or ""
    for char, spelled in _FRACTION_TEXT.items():
        text = text.replace(char, spelled)
    # Typography is mapped first too: normalisation would turn the ordinal
    # sign some pages use for degrees into a plain letter "o".
    return unicodedata.normalize("NFKC", text.translate(_TYPOGRAPHY)).translate(_TYPOGRAPHY)


def find_distances(text):
    """Every length in `text`, in metres, in order of appearance."""
    out = []
    for m in _LENGTH_RE.finditer(_clean(text)):
        value = _number_value(m)
        if value is None:
            continue
        unit = m.group("unit").lower()
        for pattern, metres in _LENGTH_UNITS:
            if re.fullmatch(pattern, unit, re.IGNORECASE):
                out.append(value * metres)
                break
    return out


def find_angles(text):
    """Every angle in `text`, in radians, in order of appearance."""
    out = []
    for m in _ANGLE_RE.finditer(_clean(text)):
        value = _number_value(m)
        if value is not None:
            out.append(math.radians(value))
    return out


# The model reports its own reading as a number & one of these units; it is
# used only to pick WHICH quantity in the quote it meant, never as the value.
UNIT_TO_SI = {"deg": math.pi / 180, "rad": 1.0,
              "mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}
ANGLE_UNITS = ("deg", "rad")
LENGTH_UNITS = ("mm", "cm", "m", "in", "ft")


def pick_matching(found, claimed, tolerance=0.02):
    """The value in `found` within `tolerance` (relative) of `claimed`, or None.

    `found` are the quantities code parsed from the quote; `claimed` is the
    model's reading in SI. The parsed value is returned, so the result is
    exactly what the text says. No match means the model's number is not in
    its own quote, & the claim is rejected.
    """
    for value in found:
        if claimed and abs(value - claimed) <= tolerance * abs(claimed):
            return value
    return None


# ---- does the quote talk about movement? --------------------------------------

# A page lists many lengths (width, depth of drawer, package size). Only a
# quote that is about how far something MOVES may become a joint limit.
_TRAVEL_WORDS = re.compile(
    r"pull[\s-]*out|pulls?\s+out|extend|extension|travel|stroke|slides?\s+out|"
    r"opens?\b|opening", re.IGNORECASE)
# How big an opening is ("Drawer opening width: 40 cm") is a size, not a distance
# moved, though it contains "opening". These phrases are removed before looking.
_SIZE = r"(?:width|height|size|dimensions?|diameter|area)"
_OPENING_SIZE = re.compile(
    rf"\bopening\s*\(?\s*(?:{_SIZE}\b|w\s*x\s*h\b|h\s*x\s*w\b)"
    rf"|\b{_SIZE}\s+of\s+(?:the\s+)?(?:\w+\s+)?opening\b", re.IGNORECASE)
_SWING_WORDS = re.compile(
    r"open|angle|hinge|swing|tilt|recline|rotat|pivot|fold", re.IGNORECASE)


def mentions_travel(quote):
    return bool(_TRAVEL_WORDS.search(_OPENING_SIZE.sub(" ", quote or "")))


def mentions_swing(quote):
    return bool(_SWING_WORDS.search(quote or ""))
