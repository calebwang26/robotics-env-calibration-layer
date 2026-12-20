"""What is inside a container: a small table of densities of common contents.

Why it exists: a label gives contents by volume ("750 ml") or by mass
("NET WT 340 g"), & a spec page gives a capacity. To turn a volume into a
mass (or back) we need the density of what is inside: water 1000 kg/m^3,
cooking oil about 920, flour about 580 as it sits in the bag.

Same discipline as the material table (physest/materials): every number comes
from a page that was opened & read, & the table stores the page's own words
rather than a number somebody retyped:

    contents.csv           one row per kind of contents: name, aliases, kind,
                           & one or more QUOTES, each "source_key: exact text"
    contents_sources.csv   one row per source: URL, title, type, & the unit its
                           numbers are in

The density range of a row is not stored anywhere. It is computed here, by
parsing the number (or "low-high" range) at the end of every quote &
converting it with the source's unit. So a number can only enter the table by
being inside a quote, & `sourcecheck.py` can check that every quote really is
on its source page.

Three kinds of contents:
    liquid     takes the container's shape; density hardly varies
    paste      like a liquid for our purposes (yoghurt, jam, mayonnaise)
    granular   powders, grains & loose pieces. The number is a BULK density:
               the mass of a scoop divided by the scoop's volume, air gaps
               included. It changes with how the product settled, so the
               uncertainty is much larger than for a liquid.

Only the standard library is used.
"""

import csv
import math
import os
import re
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
CONTENTS_CSV = os.path.join(HERE, "contents.csv")
SOURCES_CSV = os.path.join(HERE, "contents_sources.csv")

KINDS = ("liquid", "paste", "granular")
# What each source's numbers must be multiplied by to give kg/m^3.
UNIT_TO_KG_M3 = {"g/ml": 1000.0, "kg/m^3": 1.0}
QUOTE_SEPARATOR = " || "

# A density has to fall in here to be believed: puffed cereal is about 100 &
# nothing a household container holds is denser than syrup or jam (about
# 1400). A parse that lands outside is a parsing mistake, not a density.
PLAUSIBLE_KG_M3 = (50.0, 2000.0)

# Smallest relative uncertainty (std / mean) a row may claim. These numbers
# are a judgement, not taken from a source:
#   liquids & pastes with two or more quotes, 1%: recipe & temperature.
#   liquids & pastes with ONE quote, 3%: one product's data sheet says
#     nothing about other brands (the table's own several-quote liquid rows
#     span 0.2% for water up to 7% for cream, lowest to highest).
#   granular, 12%: how tightly the product is packed. The table's own
#     granular rows with several quotes (sugar, flour, rice) span 16 to 33% of
#     their mean from lowest to highest, which is a std of 5 to 10% if the
#     values are spread evenly; a product in a shaken-down bag can sit outside
#     what the handbooks measured, so the floor is set a little above that.
MIN_REL_STD = {"liquid": 0.01, "paste": 0.01, "granular": 0.12}
MIN_REL_STD_ONE_QUOTE = {"liquid": 0.03, "paste": 0.03, "granular": 0.12}

# The FAO table ends each row with the short name of the table it was taken
# from, sometimes followed by an "x" (a column marking rows new in version
# 2.0). One of those names contains a number ("FNDDS 4.1", "UK 6th"), so they
# are cut off before the density is read from the end of the line.
_FAO_TAIL = re.compile(r"\s+(FNDDS 4\.1|UK 6th|USDA|ASI|KEN|TB|RC|DK|CSG|CG|S&W)(\s+x)?\s*$")
# A number that is not glued to letters: reads "1.02" in "1.02 g/cm3" but not
# the "3" of "cm3".
_NUMBER = r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])"
# The value at the end of a quote: one number, or a "low - high" range.
_VALUE_AT_END = re.compile(rf"({_NUMBER})(?:\s*-\s*({_NUMBER}))?\s*(?:g/cm3)?\s*$")


class ContentsError(ValueError):
    """The table files are malformed. The message names the row & the problem."""


@dataclass(frozen=True)
class Source:
    key: str
    url: str
    title: str
    type: str
    unit: str       # "g/ml" or "kg/m^3": what the source's numbers are in
    saved_as: str   # "pdf" or "html": how sourcecheck turns the page into text
    what_it_is: str
    accessed: str


@dataclass(frozen=True)
class Quote:
    source: Source
    text: str      # the source's own words, exactly
    low: float     # kg/m^3, parsed from `text`
    high: float


@dataclass(frozen=True)
class Contents:
    """One kind of contents & everything the table knows about its density."""

    name: str
    aliases: tuple[str, ...]
    kind: str
    quotes: tuple[Quote, ...]
    note: str

    @property
    def density_low(self):
        return min(q.low for q in self.quotes)

    @property
    def density_high(self):
        return max(q.high for q in self.quotes)

    @property
    def density_mean(self):
        """Middle of the range the sources span, in kg/m^3."""
        return 0.5 * (self.density_low + self.density_high)

    @property
    def density_std(self):
        """One standard deviation, in kg/m^3.

        If the sources span a range, the truth is taken to be equally likely
        anywhere in it; the std of such a flat spread is its width divided by
        sqrt(12). It is never allowed below a floor (MIN_REL_STD of the mean,
        higher for a row resting on one quote), so one lone number does not
        pass for an exact one.
        """
        spread = (self.density_high - self.density_low) / math.sqrt(12)
        floor = (MIN_REL_STD_ONE_QUOTE if len(self.quotes) == 1 else MIN_REL_STD)[self.kind]
        return max(spread, floor * self.density_mean)

    @property
    def source_urls(self):
        seen = []
        for q in self.quotes:
            if q.source.url not in seen:
                seen.append(q.source.url)
        return tuple(seen)


def parse_density(text, unit):
    """(low, high) in kg/m^3 read from the END of one quote.

    "Water, liquid, 20 °C 0.998 TB" in g/ml  -> (998, 998)
    "Milk 15 1020 - 1050" in kg/m^3          -> (1020, 1050)
    Raises ContentsError if no number is there or it is not a plausible
    density.
    """
    if unit not in UNIT_TO_KG_M3:
        raise ContentsError(f"unknown unit {unit!r}")
    body = _FAO_TAIL.sub("", text.replace("\u2013", "-")).strip()
    m = _VALUE_AT_END.search(body)
    if not m:
        raise ContentsError(f"no density at the end of the quote {text!r}")
    low = float(m.group(1)) * UNIT_TO_KG_M3[unit]
    high = float(m.group(2)) * UNIT_TO_KG_M3[unit] if m.group(2) else low
    if not (PLAUSIBLE_KG_M3[0] <= low <= high <= PLAUSIBLE_KG_M3[1]):
        raise ContentsError(f"{low:g} to {high:g} kg/m^3 from the quote {text!r} "
                            "is not a plausible density of contents")
    return low, high


def normalize_name(name):
    """Lowercase, punctuation to spaces: 'Olive-Oil ' -> 'olive oil'."""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def load_sources(path=SOURCES_CSV):
    sources = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["key"] in sources:
                raise ContentsError(f"source {row['key']!r} is listed twice")
            if not row["url"].startswith("https://"):
                raise ContentsError(f"source {row['key']!r} has no https URL")
            if row["unit"] not in UNIT_TO_KG_M3:
                raise ContentsError(f"source {row['key']!r}: unknown unit {row['unit']!r}")
            if row["saved_as"] not in ("pdf", "html"):
                raise ContentsError(f"source {row['key']!r}: saved_as must be pdf or html")
            sources[row["key"]] = Source(**row)
    return sources


def load_contents(path=CONTENTS_CSV, sources_path=SOURCES_CSV):
    """The whole table as {name: Contents}, refusing malformed files.

    Checks: a known kind; at least one quote; every quote names a known
    source & ends in a plausible density; no name or alias used twice.
    """
    sources = load_sources(sources_path)
    table, taken = {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = normalize_name(row["name"])
            if row["kind"] not in KINDS:
                raise ContentsError(f"{name}: unknown kind {row['kind']!r}")
            quotes = []
            for part in row["quotes"].split(QUOTE_SEPARATOR):
                key, sep, text = part.partition(": ")
                if not sep or key not in sources:
                    raise ContentsError(f"{name}: quote {part!r} does not start with a "
                                        "known 'source_key: '")
                low, high = parse_density(text, sources[key].unit)
                quotes.append(Quote(sources[key], text.strip(), low, high))
            aliases = tuple(a for a in (normalize_name(x) for x in row["aliases"].split(";")) if a)
            for label in (name, *aliases):
                if label in taken:
                    raise ContentsError(f"{label!r} names both {taken[label]!r} & {name!r}")
                taken[label] = name
            table[name] = Contents(name, aliases, row["kind"], tuple(quotes), row["note"])
    return table


_TABLE = None


def table():
    """The table, loaded once."""
    global _TABLE
    if _TABLE is None:
        _TABLE = load_contents()
    return _TABLE


def lookup(name):
    """The row for a contents name or alias, or None. Exact match after
    lower-casing & removing punctuation: there is no fuzzy matching, so
    "oil paint" is not "oil"."""
    key = normalize_name(name)
    for row in table().values():
        if key == row.name or key in row.aliases:
            return row
    return None
