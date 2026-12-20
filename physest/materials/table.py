"""Material lookup table: density & sliding friction ranges, each with a source.

What this is
    Part B's pipeline names an object's material ("oak", "ABS", "stainless
    steel"). This module turns that name into numbers a simulator needs, by
    looking them up in data files saved in this folder. Nothing is searched
    live & nothing is predicted: every number was copied from a published
    table or paper, & the files record which one.

The three data files (plain CSV, so they open in any spreadsheet & diff well)
    sources.csv         every publication used: a short key, its URL, what it is
    friction_pairs.csv  the friction values as published: one row per PAIR of
                        surfaces (friction belongs to a pair, not to a material)
    materials.csv       one row per material: a density range & a friction
                        range, each pointing at its sources

What you get back
    lookup("PP")                -> the Material row for polypropylene, or None
    friction_estimate("oak")    -> ParamEstimate(mean, std, "dimensionless", ...)
                                   kinetic (sliding) friction where the table
                                   has it; see friction_estimate for the rule
    density_estimate("oak")     -> ParamEstimate(mean, std, "kg/m^3", ...)

    ParamEstimate is the shared "best guess +- uncertainty, with a source"
    record from `estimates/`, so these values drop straight into an
    ObjectEstimate. An unknown material, or one whose friction (or density)
    could not be sourced, gets a wide fallback tagged source="default".

The files are checked when they are loaded (see `load_table`). A row with a
number but no source, a range with low > high, a duplicate alias & similar
mistakes raise MaterialTableError, so a broken table can never be used quietly.

Only the standard library is used. See README.md in this folder for the
simplifications behind the numbers.
"""

import csv
import math
import re
import statistics
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from estimates import ParamEstimate

# The data files live next to this file.
DATA_DIR = Path(__file__).parent

# Units written into the estimates. "dimensionless" is what the shared format
# requires for friction. Density is not one of its four fixed-unit parameters,
# so any non-empty string is allowed; we use SI.
FRICTION_UNITS = "dimensionless"
DENSITY_UNITS = "kg/m^3"

# ---- How a published range becomes "mean +- std" --------------------------
#
# The shared format stores each parameter as a Gaussian (mean & std), but the
# sources give a range (low, high). The choices below are OURS, not the
# sources'. They are stated here & in README.md so they can be argued with.
#
# mean = the midpoint of the range.
#
# std  = the range is read as the central 95% interval of the Gaussian, i.e.
#        low = mean - 1.96 std & high = mean + 1.96 std, which gives
#        std = (high - low) / (2 * 1.96).
#        Why 95% & not 100%: the range is the envelope of a few published
#        values, not a physical limit, so some probability belongs outside it.
RANGE_Z = 1.96

# A floor on std, as a fraction of the mean. Without it a material with one
# published value (paper: 0.20) would get std = 0, which the shared format
# reads as "known exactly", & that would be false.
#
# Friction, 20%: in the one source that measured several samples per material
# (Zhang et al. 2016, Table 1), the largest spread inside a single class is
# about 22% of its mean (leather: std 0.108 on mean 0.494). A table value for
# an unknown counter-surface can't be known better than that.
FRICTION_MIN_REL_STD = 0.20
# Density, 5%: a plain choice, not taken from a source. It stands for grade,
# moisture & manufacturing differences that a single handbook value hides.
DENSITY_MIN_REL_STD = 0.05

# ---- Kinds of friction ------------------------------------------------------
#
# A published pair row is one of:
#   static       the coefficient to overcome to START sliding
#   kinetic      the coefficient WHILE sliding (also called sliding or dynamic)
#   unspecified  the source gives a number but does not say which
PAIR_KINDS = ("static", "kinetic", "unspecified")
# What friction_estimate can be asked for:
#   kinetic / static  only the pair rows of that kind
#   combined          every pair row, all three kinds together
#   auto              kinetic if the material has a kinetic row, else combined.
#                     This is the default: an object being pushed is sliding,
#                     so kinetic is the right number where one was published.
ESTIMATE_KINDS = ("auto", "kinetic", "static", "combined")


class MaterialTableError(ValueError):
    """A data file is malformed. The message names the file, row & problem."""


@dataclass(frozen=True)
class Source:
    """One publication the numbers were copied from (a row of sources.csv)."""

    key: str       # short name used by the other two files, e.g. "zhang2016"
    url: str
    title: str
    kind: str      # what sort of source it is: handbook table, measurements, ...
    accessed: str  # the date it was read, YYYY-MM-DD


@dataclass(frozen=True)
class FrictionPair:
    """One published friction value for a pair of surfaces (friction_pairs.csv).

    applies_to lists the material-table entries whose range this row feeds. It
    is empty for rows that are recorded but deliberately not used; `note` then
    says why.
    """

    surface_a: str
    surface_b: str
    condition: str   # e.g. "dry"
    kind: str        # "static", "kinetic" or "unspecified" (see PAIR_KINDS)
    low: float
    high: float
    source: Source
    source_says: str  # the source's own row or sentence, so it can be checked
    applies_to: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class Material:
    """One material (a row of materials.csv).

    A range is None when it could not be sourced; the estimate helpers then
    return the default. friction_as names another entry whose friction range
    this one borrows (pine borrows "wood", because the sources' wood rows name
    no species).

    Friction comes as three ranges, each the envelope (lowest low to highest
    high) of the published pair rows behind it:
        friction_kinetic_*  kinetic rows only
        friction_static_*   static rows only
        friction_*          every row: kinetic, static & unspecified together
    The *_sources tuples of the kinetic & static ranges are worked out from
    the pair rows at load time, not typed into the file.
    """

    name: str
    aliases: tuple[str, ...]
    category: str
    density_low: float | None
    density_high: float | None
    density_sources: tuple[Source, ...]
    density_says: str
    density_note: str
    friction_low: float | None
    friction_high: float | None
    friction_sources: tuple[Source, ...]
    friction_as: str
    friction_note: str
    friction_kinetic_low: float | None = None
    friction_kinetic_high: float | None = None
    friction_kinetic_sources: tuple[Source, ...] = ()
    friction_static_low: float | None = None
    friction_static_high: float | None = None
    friction_static_sources: tuple[Source, ...] = ()

    @property
    def has_density(self):
        return self.density_low is not None

    @property
    def has_friction(self):
        return self.friction_low is not None

    @property
    def has_kinetic_friction(self):
        return self.friction_kinetic_low is not None

    @property
    def has_static_friction(self):
        return self.friction_static_low is not None

    def friction_range(self, kind="combined"):
        """(low, high, sources) for "kinetic", "static" or "combined".

        low & high are None when the material has no pair row of that kind.
        """
        if kind == "kinetic":
            return self.friction_kinetic_low, self.friction_kinetic_high, self.friction_kinetic_sources
        if kind == "static":
            return self.friction_static_low, self.friction_static_high, self.friction_static_sources
        if kind == "combined":
            return self.friction_low, self.friction_high, self.friction_sources
        raise ValueError(f"kind must be 'kinetic', 'static' or 'combined', got {kind!r}")

    def auto_friction_kind(self):
        """Which range the default ("auto") uses: kinetic if present, else combined."""
        return "kinetic" if self.has_kinetic_friction else "combined"


@dataclass(frozen=True)
class MaterialTable:
    """Everything read from the three files, already checked."""

    materials: dict[str, Material]   # canonical name -> row
    pairs: tuple[FrictionPair, ...]
    sources: dict[str, Source]       # key -> source
    index: dict[str, str]            # normalised name or alias -> canonical name

    def lookup(self, material_name):
        """Material for a free-text name, or None if it is not in the table."""
        if not isinstance(material_name, str):
            return None
        name = self.index.get(normalise(material_name))
        return None if name is None else self.materials[name]

    def pairs_for(self, material_name, kind="combined"):
        """The published pair rows behind a material's friction range.

        kind="combined" gives every row; "kinetic" or "static" only those.
        """
        m = self.lookup(material_name)
        if m is None:
            return ()
        key = m.friction_as or m.name
        return tuple(p for p in self.pairs if key in p.applies_to
                     and (kind == "combined" or p.kind == kind))

    def friction_ranges(self, kind="auto"):
        """[(low, high), ...]: one range of the asked kind per material that has it.

        With "auto" each material gives its kinetic range if it has one, else
        its combined range, i.e. what friction_estimate returns by default.
        """
        out = []
        for m in self.materials.values():
            low, high, _ = m.friction_range(m.auto_friction_kind() if kind == "auto" else kind)
            if low is not None:
                out.append((low, high))
        return out

    def friction_range(self, kind="combined"):
        """(low, high) envelope of that kind over every material that has it."""
        rows = self.friction_ranges(kind)
        return min(low for low, _ in rows), max(high for _, high in rows)

    def density_range(self):
        """(low, high) envelope over every material that has density."""
        rows = [m for m in self.materials.values() if m.has_density]
        return min(m.density_low for m in rows), max(m.density_high for m in rows)


def normalise(name):
    """Reduce a material name to a plain key so spellings match.

    Lower-cases, turns every run of punctuation or spaces into one space &
    trims. So "Stainless-Steel", "stainless_steel" & " stainless  steel " all
    become "stainless steel", & "Steel, stainless" becomes "steel stainless"
    (which is listed as an alias). No guessing beyond that: a name matches only
    if it, or an alias, is written in materials.csv.
    """
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


# ---- Reading & checking the files -----------------------------------------

_SOURCE_COLS = ["key", "url", "title", "kind", "accessed"]
_PAIR_COLS = ["surface_a", "surface_b", "condition", "kind", "low", "high",
              "source", "source_says", "applies_to", "note"]
_MATERIAL_COLS = ["name", "aliases", "category",
                  "density_low", "density_high", "density_sources",
                  "density_says", "density_note",
                  "friction_low", "friction_high",
                  "friction_kinetic_low", "friction_kinetic_high",
                  "friction_static_low", "friction_static_high",
                  "friction_sources", "friction_as", "friction_note"]


def _read_csv(path, columns):
    """Rows of a CSV file as dicts, with the line number for error messages."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                raise MaterialTableError(
                    f"{path.name}: header must be exactly {columns}, got {reader.fieldnames}")
            rows = []
            for line, row in enumerate(reader, start=2):  # line 1 is the header
                # A row with too few or too many cells shows up as None here.
                if None in row or None in row.values():
                    raise MaterialTableError(
                        f"{path.name} line {line}: wrong number of columns")
                rows.append((line, {k: v.strip() for k, v in row.items()}))
            return rows
    except FileNotFoundError:
        raise MaterialTableError(f"{path}: file not found") from None


def _split(cell):
    """'a;b; c' -> ('a', 'b', 'c'). An empty cell gives an empty tuple."""
    return tuple(part.strip() for part in cell.split(";") if part.strip())


def _positive(text, where):
    """Parse a cell as a finite number > 0, or fail naming the cell."""
    try:
        value = float(text)
    except ValueError:
        raise MaterialTableError(f"{where}: {text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise MaterialTableError(f"{where}: must be a finite number > 0, got {text!r}")
    return value


def _range(row, prefix, where):
    """Read the <prefix>_low / <prefix>_high cells: both numbers, or both empty."""
    low, high = row[f"{prefix}_low"], row[f"{prefix}_high"]
    if not low and not high:
        return None, None
    if not low or not high:
        raise MaterialTableError(f"{where}: {prefix}_low & {prefix}_high must both be given or both be empty")
    low = _positive(low, f"{where} {prefix}_low")
    high = _positive(high, f"{where} {prefix}_high")
    if low > high:
        raise MaterialTableError(f"{where}: {prefix}_low {low:g} is greater than {prefix}_high {high:g}")
    return low, high


def _sources(cell, sources, where):
    """Turn 'key1;key2' into Source objects, failing on unknown or repeated keys."""
    keys = _split(cell)
    if len(set(keys)) != len(keys):
        raise MaterialTableError(f"{where}: a source key is listed twice")
    for key in keys:
        if key not in sources:
            raise MaterialTableError(f"{where}: unknown source key {key!r} (not in sources.csv)")
    return tuple(sources[key] for key in keys)


def _load_sources(path):
    sources = {}
    for line, row in _read_csv(path, _SOURCE_COLS):
        where = f"{path.name} line {line}"
        for col in _SOURCE_COLS:
            if not row[col]:
                raise MaterialTableError(f"{where}: {col} is empty")
        if row["key"] in sources:
            raise MaterialTableError(f"{where}: duplicate source key {row['key']!r}")
        if not re.match(r"https?://\S+$", row["url"]):
            raise MaterialTableError(f"{where}: url must start with http:// or https://")
        sources[row["key"]] = Source(**row)
    return sources


def _load_pairs(path, sources):
    pairs = []
    for line, row in _read_csv(path, _PAIR_COLS):
        where = f"{path.name} line {line}"
        for col in ("surface_a", "surface_b", "condition", "source_says"):
            if not row[col]:
                raise MaterialTableError(f"{where}: {col} is empty")
        if row["kind"] not in PAIR_KINDS:
            raise MaterialTableError(f"{where}: kind must be one of {PAIR_KINDS}, got {row['kind']!r}")
        low = _positive(row["low"], f"{where} low")
        high = _positive(row["high"], f"{where} high")
        if low > high:
            raise MaterialTableError(f"{where}: low {low:g} is greater than high {high:g}")
        found = _sources(row["source"], sources, where)
        if len(found) != 1:
            raise MaterialTableError(f"{where}: every pair row needs exactly one source key")
        applies_to = _split(row["applies_to"])
        if not applies_to and not row["note"]:
            raise MaterialTableError(f"{where}: a row that is not used must say why in note")
        pairs.append(FrictionPair(
            surface_a=row["surface_a"], surface_b=row["surface_b"],
            condition=row["condition"], kind=row["kind"], low=low, high=high,
            source=found[0], source_says=row["source_says"],
            applies_to=applies_to, note=row["note"]))
    return tuple(pairs)


def _same(a, b):
    """Float comparison that forgives rounding in the last digits."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def load_table(data_dir=DATA_DIR):
    """Read & check the three CSV files. Returns a MaterialTable.

    Raises MaterialTableError on the first problem found. The checks:
      - every range has low <= high & only finite, positive numbers;
      - a range is either complete with at least one source, or fully empty
        (no number without a source, no source without a number);
      - every source key exists in sources.csv & has an http(s) URL;
      - no name or alias is used twice, after normalising;
      - each material's combined friction range is exactly the envelope
        (lowest low, highest high) of the pair rows that apply to it, & lists
        exactly their sources; its kinetic range is exactly the envelope of
        its kinetic pair rows, & its static range that of its static rows
        (empty when it has no row of that kind). So a friction number can't
        be typed into materials.csv without a published pair row behind it.
    """
    data_dir = Path(data_dir)
    sources = _load_sources(data_dir / "sources.csv")
    pairs = _load_pairs(data_dir / "friction_pairs.csv", sources)

    path = data_dir / "materials.csv"
    materials = {}
    index = {}   # normalised name or alias -> canonical name
    for line, row in _read_csv(path, _MATERIAL_COLS):
        where = f"{path.name} line {line} ({row['name'] or '?'})"
        if not row["name"] or not row["category"]:
            raise MaterialTableError(f"{where}: name & category are required")
        if row["name"] in materials:
            raise MaterialTableError(f"{where}: duplicate material name")

        # Every spelling this row answers to: its name plus its aliases.
        aliases = _split(row["aliases"])
        for spelling in (row["name"], *aliases):
            key = normalise(spelling)
            if not key:
                raise MaterialTableError(f"{where}: alias {spelling!r} has no letters or digits")
            # Writing "oak" & "Oak" on the same row is harmless; the same key
            # on two different rows would make lookup ambiguous.
            if index.get(key, row["name"]) != row["name"]:
                raise MaterialTableError(
                    f"{where}: {spelling!r} is already used by material {index[key]!r}")
            index[key] = row["name"]

        ranges = {}
        for prefix in ("density", "friction"):
            low, high = _range(row, prefix, where)
            found = _sources(row[f"{prefix}_sources"], sources, f"{where} {prefix}_sources")
            if low is not None and not found:
                raise MaterialTableError(f"{where}: {prefix} has a number but no source")
            if low is None and found:
                raise MaterialTableError(f"{where}: {prefix} has a source but no number")
            ranges[prefix] = (low, high, found)
        # The kinetic & static ranges have no source cell of their own: their
        # sources are taken from the pair rows further down.
        for prefix in ("friction_kinetic", "friction_static"):
            ranges[prefix] = _range(row, prefix, where)
        # The source's own words must be recorded next to a density number.
        if ranges["density"][0] is not None and not row["density_says"]:
            raise MaterialTableError(f"{where}: density_says is empty (quote what the source gives)")

        materials[row["name"]] = Material(
            name=row["name"], aliases=aliases, category=row["category"],
            density_low=ranges["density"][0], density_high=ranges["density"][1],
            density_sources=ranges["density"][2],
            density_says=row["density_says"], density_note=row["density_note"],
            friction_low=ranges["friction"][0], friction_high=ranges["friction"][1],
            friction_sources=ranges["friction"][2],
            friction_as=row["friction_as"], friction_note=row["friction_note"],
            friction_kinetic_low=ranges["friction_kinetic"][0],
            friction_kinetic_high=ranges["friction_kinetic"][1],
            friction_static_low=ranges["friction_static"][0],
            friction_static_high=ranges["friction_static"][1])

    if not materials:
        raise MaterialTableError(f"{path.name}: no materials")

    # Pair rows may only point at materials that exist.
    for n, p in enumerate(pairs, start=2):
        for name in p.applies_to:
            if name not in materials:
                raise MaterialTableError(
                    f"friction_pairs.csv line {n}: applies_to names unknown material {name!r}")

    # Tie each material's friction range to its published pair rows.
    for name, m in list(materials.items()):
        where = f"materials.csv ({m.name})"
        own = [p for p in pairs if m.name in p.applies_to]
        if m.friction_as:
            other = materials.get(m.friction_as)
            if other is None:
                raise MaterialTableError(f"{where}: friction_as names unknown material {m.friction_as!r}")
            if other.friction_as:
                raise MaterialTableError(f"{where}: friction_as must point at an entry with its own pair rows")
            if own:
                raise MaterialTableError(f"{where}: has friction_as but pair rows also apply to it")
            used = [p for p in pairs if other.name in p.applies_to]
        else:
            used = own
        if not used:
            if m.has_friction or m.has_kinetic_friction or m.has_static_friction:
                raise MaterialTableError(f"{where}: friction is given but no pair row applies to it")
            continue
        low, high = min(p.low for p in used), max(p.high for p in used)
        if not m.has_friction or not _same(m.friction_low, low) or not _same(m.friction_high, high):
            raise MaterialTableError(
                f"{where}: friction range must be the envelope of its pair rows, {low:g} to {high:g}")
        if {s.key for s in m.friction_sources} != {p.source.key for p in used}:
            raise MaterialTableError(
                f"{where}: friction_sources must list exactly the sources of its pair rows: "
                f"{sorted({p.source.key for p in used})}")

        # The same envelope rule, separately for the kinetic & the static rows.
        by_kind = {}
        for kind in ("kinetic", "static"):
            rows = [p for p in used if p.kind == kind]
            low, high, _ = m.friction_range(kind)
            if not rows:
                if low is not None:
                    raise MaterialTableError(
                        f"{where}: a {kind} friction range is given but it has no {kind} pair row")
                by_kind[kind] = ()
                continue
            want_low, want_high = min(p.low for p in rows), max(p.high for p in rows)
            if low is None or not _same(low, want_low) or not _same(high, want_high):
                raise MaterialTableError(
                    f"{where}: {kind} friction range must be the envelope of its {kind} "
                    f"pair rows, {want_low:g} to {want_high:g}")
            # Sources in sources.csv order, each once.
            keys = {p.source.key for p in rows}
            by_kind[kind] = tuple(s for s in sources.values() if s.key in keys)
        materials[name] = replace(m, friction_kinetic_sources=by_kind["kinetic"],
                                  friction_static_sources=by_kind["static"])

    return MaterialTable(materials=materials, pairs=pairs, sources=sources, index=index)


@lru_cache(maxsize=1)
def default_table():
    """The table shipped in this folder, read once & reused."""
    return load_table()


# ---- Lookups & estimates ---------------------------------------------------


def lookup(material_name, table=None):
    """Material for a free-text name ("PP", "Stainless steel"), or None."""
    return (table or default_table()).lookup(material_name)


def _std(low, high, min_rel_std):
    """std for a range read as a central 95% interval, with the floor applied."""
    mean = (low + high) / 2
    return max((high - low) / (2 * RANGE_Z), min_rel_std * mean)


def _reference(sources):
    """The URLs behind a value, as one text field ('; ' between several)."""
    return "; ".join(s.url for s in sources)


def _default(midpoints, envelope, what, why):
    """A wide fallback built from the whole table, tagged source='default'.

    mean = the median of the per-material midpoints: the middle of what the
          table holds, not skewed by one extreme row the way the midpoint of
          the envelope would be (copper would drag a density default to 4,500).
    std  = the whole table's envelope read as a 95% interval.
    It carries no information about the object. It only says "some material
    like the ones in the table". For density the std is larger than the mean,
    so a user of the value must clip it to stay positive.
    """
    low, high = envelope
    return ParamEstimate(
        mean=statistics.median(midpoints), std=(high - low) / (2 * RANGE_Z),
        units=what, source="default",
        reference=f"wide default, no evidence ({why}): median & envelope of "
                  f"physest/materials/materials.csv")


def default_friction(table=None, why="material not given", kind="auto"):
    """The wide friction fallback used when a material can't be looked up.

    Built from the table's ranges of the asked kind, so a default asked for
    with kind="static" is made of static ranges. With "auto" each material
    contributes what friction_estimate would return for it by default (its
    kinetic range if it has one, else its combined range).
    """
    table = table or default_table()
    _check_kind(kind)
    rows = table.friction_ranges(kind)
    mids = [(low + high) / 2 for low, high in rows]
    envelope = (min(low for low, _ in rows), max(high for _, high in rows))
    return _default(mids, envelope, FRICTION_UNITS, f"{why}; friction kind asked for: {kind}")


def default_density(table=None, why="material not given"):
    """The wide density fallback used when a material can't be looked up."""
    table = table or default_table()
    mids = [(m.density_low + m.density_high) / 2
            for m in table.materials.values() if m.has_density]
    return _default(mids, table.density_range(), DENSITY_UNITS, why)


def _check_kind(kind):
    if kind not in ESTIMATE_KINDS:
        raise ValueError(f"kind must be one of {ESTIMATE_KINDS}, got {kind!r}")


# How each range is described in an estimate's reference text.
_KIND_LABEL = {
    "kinetic": "kinetic (sliding) friction",
    "static": "static friction",
    "combined": "combined friction (static, kinetic & unspecified rows together)",
}


def friction_estimate(material_name, table=None, kind="auto"):
    """Friction for a material, as a ParamEstimate.

    kind chooses which published values are used:
        "auto"      (default) the kinetic range if the material has at least
                    one kinetic pair row, else the combined range. An object
                    being pushed is sliding, so kinetic is the right number
                    for the simulator's sliding coefficient where it exists.
        "kinetic"   kinetic rows only
        "static"    static rows only
        "combined"  every row, all kinds together

    Known material with a range of that kind: mean = midpoint, std from the
    range (see RANGE_Z & FRICTION_MIN_REL_STD above), source "material_table".
    The reference text starts by saying which range was used, e.g.
        "kinetic (sliding) friction, envelope of 5 pair rows: https://..."
    or, when "auto" had to fall back,
        "combined friction (...), envelope of 2 pair rows (no kinetic pair
         row for 'pet'): https://..."
    so the choice stays visible to whoever reads the estimate later.

    Unknown material, or no range of the asked kind: the wide default, source
    "default", with the reason in the reference. Asking for "kinetic" or
    "static" explicitly never falls back to another kind.

    The value is meant to be used directly as the object-table pair friction
    (what Part A calls `friction`); see README.md for why.
    """
    table = table or default_table()
    _check_kind(kind)
    m = table.lookup(material_name)
    if m is None:
        return default_friction(table, why=f"unknown material {material_name!r}", kind=kind)
    if not m.has_friction:
        return default_friction(table, why=f"no sourced friction for {m.name!r}", kind=kind)

    used = m.auto_friction_kind() if kind == "auto" else kind
    low, high, sources = m.friction_range(used)
    if low is None:
        return default_friction(table, why=f"no {used} pair row for {m.name!r}", kind=kind)
    n = len(table.pairs_for(m.name, used))
    fell_back = f" (no kinetic pair row for {m.name!r})" if kind == "auto" and used != "kinetic" else ""
    return ParamEstimate(
        mean=(low + high) / 2,
        std=_std(low, high, FRICTION_MIN_REL_STD),
        units=FRICTION_UNITS, source="material_table",
        reference=f"{_KIND_LABEL[used]}, envelope of {n} pair row{'s' if n != 1 else ''}"
                  f"{fell_back}: {_reference(sources)}")


def density_estimate(material_name, table=None):
    """Density of the solid material in kg/m^3, as a ParamEstimate.

    Same rules as friction_estimate. This is the density of the material
    itself: a hollow or mixed-material object weighs less than volume x this.
    """
    table = table or default_table()
    m = table.lookup(material_name)
    if m is None:
        return default_density(table, why=f"unknown material {material_name!r}")
    if not m.has_density:
        return default_density(table, why=f"no sourced density for {m.name!r}")
    return ParamEstimate(
        mean=(m.density_low + m.density_high) / 2,
        std=_std(m.density_low, m.density_high, DENSITY_MIN_REL_STD),
        units=DENSITY_UNITS, source="material_table",
        reference=_reference(m.density_sources))
