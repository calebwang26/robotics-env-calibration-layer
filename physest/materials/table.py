"""Material lookup table: density & friction, each number with its source.

What this is
    Part B's pipeline names an object's material ("oak", "ABS", "stainless
    steel"). This module turns that name into numbers a simulator needs, by
    looking them up in data files saved in this folder. Nothing is searched
    live & nothing is predicted: every sourced number was copied from a
    published table or paper, & the files record which one.

The data files (plain CSV, so they open in any spreadsheet & diff well)
    sources.csv         every publication used: key, URL, what type of source
                        it is, & which sources are really the same evidence
    friction_pairs.csv  the friction values as published: one row per PAIR of
                        surfaces, with its context (static or kinetic, dry or
                        lubricated, surface finish, speed, load, temperature)
    materials.csv       one row per material: a density range & friction
                        ranges, each pointing at its sources
    families.csv        groups of similar materials, used to derive a labelled
                        guess for a material that has no sourced friction

Friction depends on context, so the lookup takes the context
    friction_estimate("cast iron")                      kinetic, dry, any counter-surface
    friction_estimate("cast iron", against="oak")       that exact pair
    friction_estimate("cast iron", state="static")      to start it moving
    friction_estimate("steel", against="steel", condition="lubricated")

    & answers from the most specific evidence it has (the "tier"):
        1  the exact pair, in that state
        2  this material in that state, against any counter-surface
        3  this material, static & kinetic rows together
        4  derived from similar materials (its family), clearly labelled
        5  a wide default built from the whole table

    friction_lookup(...) returns the full story (tier, pair rows used, grade,
    how the independent sources differ). friction_estimate(...) returns just
    the ParamEstimate from `estimates/`, with that story summarised in its
    `note` text so it stays visible downstream. Its `reference` holds only
    the source URL(s).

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

# ---- How much to trust a range: the grade ---------------------------------
#
# Two handbook websites that copy the same old table are one piece of
# evidence, not two. So each source carries an `independence_group`, & what is
# counted is the number of different groups behind a range.
#
#   A  2 or more independent sources, at least one a primary measurement
#   B  2 or more independent sources, none a primary measurement
#   C  a single independent source
#   D  no source for this material: derived from similar materials
#
# The std (after the floor) is multiplied by the factor below, so the estimate
# widens as the grade drops. The factors are OUR choice, not measured: they
# only make "one handbook said so" & "guessed from a cousin" visibly less
# certain than "two labs agree". Change them here if you disagree.
GRADES = ("A", "B", "C", "D")
GRADE_STD_FACTOR = {"A": 1.0, "B": 1.25, "C": 1.5, "D": 2.0}

# What kind of publication a source is (sources.csv `type` column).
#   primary_measurement  the authors measured it themselves (a paper, a test report)
#   supplier_datasheet   a maker's or distributor's "typical value" sheet
#   compiled_table       a handbook table gathered from elsewhere
#   design_standard      a recommended value in a code of practice (chosen to be safe, not measured)
#   encyclopedia         an encyclopedia article
SOURCE_TYPES = ("primary_measurement", "supplier_datasheet", "compiled_table",
                "design_standard", "encyclopedia")

# ---- The context of a friction value ---------------------------------------
#
# state: is the object already moving?
#   static       the coefficient to overcome to START sliding
#   kinetic      the coefficient WHILE sliding (also called sliding or dynamic)
#   unspecified  the source gives a number but does not say which
PAIR_STATES = ("static", "kinetic", "unspecified")
# What a lookup can ask for. "combined" means every row whatever its state.
# The default is kinetic: an object being pushed is sliding.
STATES = ("kinetic", "static", "combined")

# condition: what is between the surfaces, as the source words it.
#   dry / clean      nothing; "clean" is kept apart because one source says
#                    only "clean"
#   lubricated / wet grease, oil or water
#   not_stated       the source is silent
CONDITIONS = ("dry", "clean", "lubricated", "wet", "not_stated")
# A lookup for condition="dry" accepts these three: none of them is
# lubricated or wet. A lookup for "lubricated" or "wet" accepts only that.
_DRY_LIKE = ("dry", "clean", "not_stated")

TIER_NAMES = {
    1: "exact pair",
    2: "this material in this state, any counter-surface",
    3: "this material, static & kinetic rows combined",
    4: "derived from similar materials",
    5: "wide default",
}


class MaterialTableError(ValueError):
    """A data file is malformed. The message names the file, row & problem."""


@dataclass(frozen=True)
class Source:
    """One publication the numbers were copied from (a row of sources.csv)."""

    key: str                 # short name used by the other files, e.g. "zhang2016"
    url: str
    title: str
    type: str                # one of SOURCE_TYPES
    independence_group: str  # sources sharing a group count as ONE piece of evidence
    what_it_is: str          # a line of description for humans
    accessed: str            # the date it was read, YYYY-MM-DD


@dataclass(frozen=True)
class FrictionPair:
    """One published friction value for a pair of surfaces (friction_pairs.csv).

    surface_a / surface_b are the source's own names. material_a / material_b
    say which table entry each one is, or are empty when it is not an entry
    (an unnamed "metal", concrete, a paper's unstated counter-surface); they
    are what an exact-pair lookup matches on.

    applies_to lists the entries whose dry, any-counter-surface ranges this
    row feeds. It is empty for rows kept out of those ranges (lubricated
    rows, outdoor surfaces, ...); `note` then says why.

    surface_finish, sliding_speed, load & temperature hold what the source
    states & are empty when it is silent. They are never guessed.
    """

    surface_a: str
    surface_b: str
    material_a: str
    material_b: str
    state: str       # one of PAIR_STATES
    condition: str   # one of CONDITIONS
    surface_finish: str
    sliding_speed: str
    load: str
    temperature: str
    low: float
    high: float
    source: Source
    source_says: str  # the source's own row or sentence, so it can be checked
    applies_to: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class Family:
    """A group of similar materials (a row of families.csv)."""

    name: str
    members: tuple[str, ...]
    justification: str


@dataclass(frozen=True)
class Material:
    """One material (a row of materials.csv).

    A range is None when it could not be sourced. friction_as names another
    entry whose friction rows this one borrows (pine borrows "wood", because
    the sources' wood rows name no species).

    Friction comes as three SOURCED ranges, each the envelope (lowest low to
    highest high) of the dry pair rows behind it:
        friction_kinetic_*  kinetic rows only
        friction_static_*   static rows only
        friction_*          every row: kinetic, static & unspecified together
    Values derived from a family are never stored here: they are worked out
    on request & labelled as derived.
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
    friction_static_low: float | None = None
    friction_static_high: float | None = None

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

    def friction_range(self, state="combined"):
        """(low, high) of the sourced range for a state; (None, None) if absent."""
        _check_state(state)
        if state == "kinetic":
            return self.friction_kinetic_low, self.friction_kinetic_high
        if state == "static":
            return self.friction_static_low, self.friction_static_high
        return self.friction_low, self.friction_high


@dataclass(frozen=True)
class Evidence:
    """A summary of the sources behind one range: how many, how good, how far apart."""

    low: float
    high: float
    n_rows: int
    sources: tuple[Source, ...]
    # One entry per independent source group: (group, low, high, number of rows).
    by_group: tuple[tuple[str, float, float, int], ...]
    has_primary: bool   # is at least one source a primary measurement?
    grade: str          # "A", "B" or "C" (see GRADES); "D" is set for derived values

    @property
    def n_independent(self):
        return len(self.by_group)

    @property
    def spread(self):
        """How far apart the independent sources sit: the gap between the
        lowest & highest of their midpoints. 0 with a single source."""
        mids = [(low + high) / 2 for _, low, high, _ in self.by_group]
        return max(mids) - min(mids)


@dataclass(frozen=True)
class FrictionResult:
    """The answer to one friction lookup, with everything needed to explain it.

    estimate      the ParamEstimate to hand on (mean, std, source, reference, note)
    tier          1 to 5: how specific the evidence was (see TIER_NAMES)
    material      canonical name of the material, or None if it was unknown
    against       canonical name of the counter-surface asked for, or None
    state_asked   what the caller asked for: "kinetic", "static" or "combined"
    state_used    the state of the rows actually used ("combined" at tier 3)
    condition     the condition asked for
    low, high     the range before it was turned into mean +- std (None at tier 5)
    grade         "A" to "D"; None at tier 5
    evidence      Evidence for the rows used (None at tier 5)
    pairs         the pair rows used
    family        the family name at tier 4, else ""
    members       the family members the value was derived from, at tier 4
    note          anything the caller should know (unknown counter-surface, ...)
    """

    estimate: ParamEstimate
    tier: int
    material: str | None
    against: str | None
    state_asked: str
    state_used: str
    condition: str
    low: float | None
    high: float | None
    grade: str | None
    evidence: Evidence | None
    pairs: tuple[FrictionPair, ...]
    family: str = ""
    members: tuple[str, ...] = ()
    note: str = ""

    @property
    def tier_name(self):
        return TIER_NAMES[self.tier]

    @property
    def n_independent(self):
        return 0 if self.evidence is None else self.evidence.n_independent


def summarise(rows):
    """Evidence for a set of pair rows (anything with .low, .high & .source)."""
    groups = {}
    for p in rows:
        g = p.source.independence_group
        low, high, n = groups.get(g, (p.low, p.high, 0))
        groups[g] = (min(low, p.low), max(high, p.high), n + 1)
    sources = {p.source.key: p.source for p in rows}
    has_primary = any(s.type == "primary_measurement" for s in sources.values())
    return Evidence(
        low=min(p.low for p in rows), high=max(p.high for p in rows), n_rows=len(rows),
        sources=tuple(sources.values()),
        by_group=tuple((g, *v) for g, v in groups.items()),
        has_primary=has_primary, grade=_grade(len(groups), has_primary))


def _grade(n_independent, has_primary):
    if n_independent >= 2:
        return "A" if has_primary else "B"
    return "C"


@dataclass(frozen=True)
class MaterialTable:
    """Everything read from the data files, already checked."""

    materials: dict[str, Material]   # canonical name -> row
    pairs: tuple[FrictionPair, ...]
    sources: dict[str, Source]       # key -> source
    index: dict[str, str]            # normalised name or alias -> canonical name
    families: dict[str, Family]      # family name -> family

    def lookup(self, material_name):
        """Material for a free-text name, or None if it is not in the table."""
        if not isinstance(material_name, str):
            return None
        name = self.index.get(normalise(material_name))
        return None if name is None else self.materials[name]

    def family_of(self, material_name):
        """The Family a material belongs to, or None."""
        m = self.lookup(material_name)
        if m is None:
            return None
        return next((f for f in self.families.values() if m.name in f.members), None)

    def pairs_for(self, material_name, state="combined", condition="dry"):
        """The pair rows behind a material's any-counter-surface range.

        Dry: the rows whose applies_to names the material (or the entry it
        borrows from). Lubricated or wet: the rows of that condition that
        have the material on either side.
        """
        _check_state(state)
        _check_condition(condition)
        m = self.lookup(material_name)
        if m is None:
            return ()
        key = m.friction_as or m.name
        if condition == "dry":
            rows = [p for p in self.pairs if key in p.applies_to]
        else:
            rows = [p for p in self.pairs
                    if p.condition == condition and key in (p.material_a, p.material_b)]
        return tuple(p for p in rows if state == "combined" or p.state == state)

    def exact_pairs(self, material_name, against, state="combined", condition="dry"):
        """The pair rows for exactly this material against exactly that one.

        Includes rows that are kept out of the any-counter-surface ranges
        (aluminum on aluminum, lubricated rows): when the pair itself is
        asked for, its own published value is the right answer.
        """
        _check_state(state)
        _check_condition(condition)
        m, a = self.lookup(material_name), self.lookup(against)
        if m is None or a is None:
            return ()
        key, other = m.friction_as or m.name, a.friction_as or a.name
        accepted = _DRY_LIKE if condition == "dry" else (condition,)
        return tuple(
            p for p in self.pairs
            if {p.material_a, p.material_b} == {key, other}
            and p.condition in accepted
            and (state == "combined" or p.state == state))

    def evidence(self, material_name, state="combined"):
        """Evidence (grade, independent sources, spread) behind a material's
        sourced dry range for a state, or None if it has no such rows."""
        rows = self.pairs_for(material_name, state)
        return summarise(rows) if rows else None

    def density_evidence(self, material_name):
        """Evidence behind a material's density, or None if it has none.

        Density sources give one combined range rather than one row each, so
        every source is credited with the whole range & `spread` is 0. The
        grade & the count of independent sources are what matter here.
        """
        m = self.lookup(material_name)
        if m is None or not m.has_density:
            return None
        rows = [_Row(m.density_low, m.density_high, s) for s in m.density_sources]
        return summarise(rows)

    def friction_ranges(self, state="kinetic"):
        """[(low, high), ...]: for each material with sourced friction, the
        range a default lookup in that state would use (that state's range,
        else its combined range)."""
        _check_state(state)
        out = []
        for m in self.materials.values():
            low, high = m.friction_range(state)
            if low is None:
                low, high = m.friction_range("combined")
            if low is not None:
                out.append((low, high))
        return out

    def friction_range(self, state="combined"):
        """(low, high) envelope of friction_ranges(state) over the whole table."""
        rows = self.friction_ranges(state)
        return min(low for low, _ in rows), max(high for _, high in rows)

    def density_range(self):
        """(low, high) envelope over every material that has density."""
        rows = [m for m in self.materials.values() if m.has_density]
        return min(m.density_low for m in rows), max(m.density_high for m in rows)


@dataclass(frozen=True)
class _Row:
    """A minimal stand-in for a pair row, used to summarise density sources."""

    low: float
    high: float
    source: Source


def normalise(name):
    """Reduce a material name to a plain key so spellings match.

    Lower-cases, turns every run of punctuation or spaces into one space &
    trims. So "Stainless-Steel", "stainless_steel" & " stainless  steel " all
    become "stainless steel", & "Steel, stainless" becomes "steel stainless"
    (which is listed as an alias). No guessing beyond that: a name matches only
    if it, or an alias, is written in materials.csv.
    """
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _check_state(state):
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, got {state!r}")


def _check_condition(condition):
    if condition not in ("dry", "lubricated", "wet"):
        raise ValueError(f"condition must be 'dry', 'lubricated' or 'wet', got {condition!r}")


# ---- Reading & checking the files -----------------------------------------

_SOURCE_COLS = ["key", "url", "title", "type", "independence_group", "what_it_is", "accessed"]
_PAIR_COLS = ["surface_a", "surface_b", "material_a", "material_b", "state", "condition",
              "surface_finish", "sliding_speed", "load", "temperature",
              "low", "high", "source", "source_says", "applies_to", "note"]
_MATERIAL_COLS = ["name", "aliases", "category",
                  "density_low", "density_high", "density_sources",
                  "density_says", "density_note",
                  "friction_low", "friction_high",
                  "friction_kinetic_low", "friction_kinetic_high",
                  "friction_static_low", "friction_static_high",
                  "friction_sources", "friction_as", "friction_note"]
_FAMILY_COLS = ["family", "members", "justification"]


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
        if row["type"] not in SOURCE_TYPES:
            raise MaterialTableError(f"{where}: type must be one of {SOURCE_TYPES}, got {row['type']!r}")
        sources[row["key"]] = Source(**row)
    return sources


def _load_pairs(path, sources):
    pairs = []
    for line, row in _read_csv(path, _PAIR_COLS):
        where = f"{path.name} line {line}"
        for col in ("surface_a", "surface_b", "source_says"):
            if not row[col]:
                raise MaterialTableError(f"{where}: {col} is empty")
        if row["state"] not in PAIR_STATES:
            raise MaterialTableError(f"{where}: state must be one of {PAIR_STATES}, got {row['state']!r}")
        if row["condition"] not in CONDITIONS:
            raise MaterialTableError(
                f"{where}: condition must be one of {CONDITIONS}, got {row['condition']!r}")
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
        # The any-counter-surface ranges are dry ranges. A greasy or wet value
        # must never leak into them.
        if applies_to and row["condition"] not in _DRY_LIKE:
            raise MaterialTableError(
                f"{where}: a {row['condition']} row can't feed the dry ranges; leave applies_to empty")
        pairs.append(FrictionPair(
            surface_a=row["surface_a"], surface_b=row["surface_b"],
            material_a=row["material_a"], material_b=row["material_b"],
            state=row["state"], condition=row["condition"],
            surface_finish=row["surface_finish"], sliding_speed=row["sliding_speed"],
            load=row["load"], temperature=row["temperature"],
            low=low, high=high, source=found[0], source_says=row["source_says"],
            applies_to=applies_to, note=row["note"]))
    return tuple(pairs)


def _load_families(path, materials):
    families = {}
    seen = {}   # material -> family, to catch a material listed twice
    for line, row in _read_csv(path, _FAMILY_COLS):
        where = f"{path.name} line {line}"
        if not row["family"] or not row["justification"]:
            raise MaterialTableError(f"{where}: family & justification are required")
        if row["family"] in families:
            raise MaterialTableError(f"{where}: duplicate family {row['family']!r}")
        members = _split(row["members"])
        if len(members) < 2:
            raise MaterialTableError(f"{where}: a family needs at least two members")
        for name in members:
            if name not in materials:
                raise MaterialTableError(f"{where}: unknown material {name!r}")
            if name in seen:
                raise MaterialTableError(
                    f"{where}: {name!r} is already in family {seen[name]!r}; one family per material")
            seen[name] = row["family"]
        families[row["family"]] = Family(row["family"], members, row["justification"])
    return families


def _same(a, b):
    """Float comparison that forgives rounding in the last digits."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def load_table(data_dir=DATA_DIR):
    """Read & check the data files. Returns a MaterialTable.

    Raises MaterialTableError on the first problem found. The checks:
      - every range has low <= high & only finite, positive numbers;
      - a range is either complete with at least one source, or fully empty
        (no number without a source, no source without a number);
      - every source key exists in sources.csv, has an http(s) URL, a known
        type & an independence group;
      - every pair row has a known state & condition, & material keys that
        exist; a lubricated or wet row feeds no dry range;
      - no name or alias is used twice, after normalising;
      - each material's combined friction range is exactly the envelope
        (lowest low, highest high) of the pair rows that apply to it, & lists
        exactly their sources; its kinetic range is exactly the envelope of
        its kinetic pair rows, & its static range that of its static rows
        (empty when it has no row of that kind). So a friction number can't
        be typed into materials.csv without a published pair row behind it;
      - every family member exists & sits in one family only.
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
        # sources are the sources of their pair rows, checked further down.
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
        for name in (*p.applies_to, p.material_a, p.material_b):
            if name and name not in materials:
                raise MaterialTableError(
                    f"friction_pairs.csv line {n}: names unknown material {name!r}")

    # Tie each material's friction ranges to its published pair rows.
    for m in materials.values():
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
        for state in ("kinetic", "static"):
            rows = [p for p in used if p.state == state]
            low, high = m.friction_range(state)
            if not rows:
                if low is not None:
                    raise MaterialTableError(
                        f"{where}: a {state} friction range is given but it has no {state} pair row")
                continue
            want_low, want_high = min(p.low for p in rows), max(p.high for p in rows)
            if low is None or not _same(low, want_low) or not _same(high, want_high):
                raise MaterialTableError(
                    f"{where}: {state} friction range must be the envelope of its {state} "
                    f"pair rows, {want_low:g} to {want_high:g}")

    families = _load_families(data_dir / "families.csv", materials)
    return MaterialTable(materials=materials, pairs=pairs, sources=sources,
                         index=index, families=families)


@lru_cache(maxsize=1)
def default_table():
    """The table shipped in this folder, read once & reused."""
    return load_table()


# ---- Lookups & estimates ---------------------------------------------------


def lookup(material_name, table=None):
    """Material for a free-text name ("PP", "Stainless steel"), or None."""
    return (table or default_table()).lookup(material_name)


def _std(low, high, min_rel_std, grade=None):
    """std for a range read as a central 95% interval, floored, then widened
    by the grade factor (no widening when grade is None)."""
    mean = (low + high) / 2
    std = max((high - low) / (2 * RANGE_Z), min_rel_std * mean)
    return std * (GRADE_STD_FACTOR[grade] if grade else 1.0)


def _urls(sources):
    """The URLs behind a value, as one text field ('; ' between several)."""
    return "; ".join(s.url for s in sources)


def _groups_text(evidence):
    """'handbook_friction_tables 0.15-0.56; zhang2016 0.29-0.37' for a reference."""
    return "; ".join(f"{g} {low:g}-{high:g}" for g, low, high, _ in evidence.by_group)


def _default(midpoints, envelope, units, why):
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
        units=units, source="default",
        # No reference: there is no publication behind a default.
        note=f"tier 5 of 5 (wide default, no evidence): {why}; median & envelope of "
             f"physest/materials/materials.csv")


def default_friction(table=None, why="material not given", state="kinetic"):
    """The wide friction fallback used when nothing better is available.

    Built from the table's sourced dry ranges: each material contributes the
    range a lookup in that state would use for it (that state's range, else
    its combined range).
    """
    table = table or default_table()
    rows = table.friction_ranges(state)
    mids = [(low + high) / 2 for low, high in rows]
    envelope = (min(low for low, _ in rows), max(high for _, high in rows))
    return _default(mids, envelope, FRICTION_UNITS, f"{why}; state asked for: {state}")


def default_density(table=None, why="material not given"):
    """The wide density fallback used when a material can't be looked up."""
    table = table or default_table()
    mids = [(m.density_low + m.density_high) / 2
            for m in table.materials.values() if m.has_density]
    return _default(mids, table.density_range(), DENSITY_UNITS, why)


_STATE_LABEL = {"kinetic": "kinetic", "static": "static",
                "combined": "combined (static, kinetic & unspecified rows)"}


def _sourced_result(table, rows, tier, m, a, state, state_used, condition, note, what):
    """Build the FrictionResult for tiers 1 to 3 from the pair rows used."""
    ev = summarise(rows)
    spread = f", their midpoints {ev.spread:.2f} apart" if ev.n_independent > 1 else ""
    # The human-readable story goes in the estimate's note; its reference
    # holds only the URLs, so a reader can follow them.
    text = (
        f"tier {tier} of 5 ({TIER_NAMES[tier]}): {_STATE_LABEL[state_used]} friction of {what}, "
        f"{condition}, {ev.low:g} to {ev.high:g} from {ev.n_rows} pair row{'s' if ev.n_rows != 1 else ''}; "
        f"grade {ev.grade}, {ev.n_independent} independent source{'s' if ev.n_independent != 1 else ''}"
        f" [{_groups_text(ev)}]{spread}"
        f"{'; ' + note if note else ''}")
    estimate = ParamEstimate(
        mean=(ev.low + ev.high) / 2,
        std=_std(ev.low, ev.high, FRICTION_MIN_REL_STD, ev.grade),
        units=FRICTION_UNITS, source="material_table",
        reference=_urls(ev.sources), note=text)
    return FrictionResult(
        estimate=estimate, tier=tier, material=m.name, against=a.name if a else None,
        state_asked=state, state_used=state_used, condition=condition,
        low=ev.low, high=ev.high, grade=ev.grade, evidence=ev, pairs=tuple(rows), note=note)


def friction_lookup(material_name, against=None, state="kinetic", condition="dry", table=None):
    """Friction for a material in a context, with the full explanation.

    material_name  the object's material ("cast iron", "PP")
    against        the surface it rests on, if known ("oak"); None = unknown
    state          "kinetic" (default: a pushed object is sliding), "static"
                   (to start it moving) or "combined" (every row)
    condition      "dry" (default), "lubricated" or "wet"

    The answer comes from the first tier that has data:
      1  exact pair      rows for exactly material vs `against`, in that state
      2  this state      the material's rows in that state, any counter-surface
      3  combined        all the material's rows, whatever their state
      4  family-derived  the envelope of similar materials' sourced rows
                         (families.csv), graded D & labelled as derived
      5  default         a wide value built from the whole table

    Tiers 4 & 5 hold dry data only. A lubricated or wet lookup that finds no
    row of its own therefore goes straight to tier 5, & the result says the
    default is a dry one.

    Returns a FrictionResult. Its `estimate` is the ParamEstimate to pass on;
    the note of that estimate repeats the tier, state, range & grade, & its
    reference lists the source URLs, so the reasoning survives being saved to
    JSON.
    """
    table = table or default_table()
    _check_state(state)
    _check_condition(condition)
    m = table.lookup(material_name)
    a = table.lookup(against) if against is not None else None
    note = "" if against is None or a is not None else f"counter-surface {against!r} is not in the table"

    def default(why):
        if condition != "dry":
            why += f"; no {condition} data, so this is the dry default"
        why = f"{why}; {note}" if note else why
        return FrictionResult(
            estimate=default_friction(table, why=why, state=state), tier=5,
            material=m.name if m else None, against=a.name if a else None,
            state_asked=state, state_used=state, condition=condition,
            low=None, high=None, grade=None, evidence=None, pairs=(), note=note)

    if m is None:
        return default(f"unknown material {material_name!r}")

    # Tier 1: the exact pair.
    if a is not None:
        rows = table.exact_pairs(m.name, a.name, state, condition)
        if rows:
            return _sourced_result(table, rows, 1, m, a, state, state, condition, note,
                                   f"{m.name} against {a.name}")
        miss = f"no {condition} {state} row for {m.name} against {a.name}"
        note = f"{note}; {miss}" if note else miss

    # Tier 2: this material in the asked state. Tier 3: all its rows.
    if state != "combined":
        rows = table.pairs_for(m.name, state, condition)
        if rows:
            return _sourced_result(table, rows, 2, m, a, state, state, condition, note, m.name)
    rows = table.pairs_for(m.name, "combined", condition)
    if rows:
        if state != "combined":
            miss = f"no {state} row for {m.name}"
            note = f"{note}; {miss}" if note else miss
        return _sourced_result(table, rows, 3, m, a, state, "combined", condition, note, m.name)

    # Tier 4: similar materials. Dry only.
    if condition == "dry":
        derived = _family_result(table, m, a, state, note)
        if derived is not None:
            return derived

    return default(f"no sourced friction for {m.name!r} & no family member to derive it from")


def _family_result(table, m, a, state, note):
    """Tier 4: the envelope of the family's sourced members, graded D."""
    family = table.family_of(m.name)
    if family is None:
        return None
    others = [name for name in family.members if name != m.name]
    # Prefer the members' rows in the asked state; else all their rows.
    for state_used in dict.fromkeys((state, "combined")):
        by_member = {name: table.pairs_for(name, state_used) for name in others}
        by_member = {name: rows for name, rows in by_member.items() if rows}
        if by_member:
            break
    else:
        return None
    # A row can feed two members (a wood row feeds oak & pine): count it once.
    rows = tuple(dict.fromkeys(p for member_rows in by_member.values() for p in member_rows))
    ev = replace(summarise(rows), grade="D")
    members = tuple(by_member)
    text = (
        f"tier 4 of 5 ({TIER_NAMES[4]}): DERIVED, not sourced. No friction source for {m.name}; "
        f"this is the {_STATE_LABEL[state_used]} envelope {ev.low:g} to {ev.high:g} of the sourced "
        f"members of family '{family.name}' ({', '.join(members)}), std doubled; grade D. "
        f"Why they are grouped: {family.justification}"
        f"{' ' + note + '.' if note else ''} The reference lists the members' sources.")
    estimate = ParamEstimate(
        mean=(ev.low + ev.high) / 2,
        std=_std(ev.low, ev.high, FRICTION_MIN_REL_STD, "D"),
        # "similar_material" is the shared format's source value for a number
        # derived from similar materials. The reference points at the MEMBERS'
        # sources: nothing was published for this material itself.
        units=FRICTION_UNITS, source="similar_material",
        reference=_urls(ev.sources), note=text)
    return FrictionResult(
        estimate=estimate, tier=4, material=m.name, against=a.name if a else None,
        state_asked=state, state_used=state_used, condition="dry",
        low=ev.low, high=ev.high, grade="D", evidence=ev, pairs=rows,
        family=family.name, members=members, note=note)


def friction_estimate(material_name, against=None, state="kinetic", condition="dry", table=None):
    """Friction for a material in a context, as a ParamEstimate.

    The same lookup as friction_lookup (read its docstring for the tiers),
    returning only the estimate. By default: kinetic, dry, counter-surface
    unknown. The estimate's note starts with the tier used, e.g.
        "tier 2 of 5 (this material in this state, any counter-surface):
         kinetic friction of cast_iron, dry, 0.15 to 0.56 from 6 pair rows;
         grade C, 1 independent source [...]"
    & its reference holds the source URL(s), joined with "; ".

    source is "material_table" for tiers 1 to 3, "similar_material" for tier
    4 (derived from the material's family; the reference then lists the
    family members' sources) & "default" for tier 5 (no reference).

    The value is meant to be used directly as the object-table pair friction
    (what Part A calls `friction`); see README.md for why.
    """
    return friction_lookup(material_name, against, state, condition, table).estimate


def density_estimate(material_name, table=None):
    """Density of the solid material in kg/m^3, as a ParamEstimate.

    Known material with a sourced range: mean = midpoint, std from the range
    (RANGE_Z & DENSITY_MIN_REL_STD) widened by the grade factor, source
    "material_table"; the note gives the range, the grade & the number of
    independent sources, & the reference the URLs. Otherwise the wide default.

    This is the density of the material itself: a hollow or mixed-material
    object weighs less than volume x this. No density is derived from a
    family.
    """
    table = table or default_table()
    m = table.lookup(material_name)
    if m is None:
        return default_density(table, why=f"unknown material {material_name!r}")
    if not m.has_density:
        return default_density(table, why=f"no sourced density for {m.name!r}")
    ev = table.density_evidence(m.name)
    return ParamEstimate(
        mean=(m.density_low + m.density_high) / 2,
        std=_std(m.density_low, m.density_high, DENSITY_MIN_REL_STD, ev.grade),
        units=DENSITY_UNITS, source="material_table",
        reference=_urls(m.density_sources),
        note=f"density of {m.name}, {m.density_low:g} to {m.density_high:g}; grade {ev.grade}, "
             f"{ev.n_independent} independent source{'s' if ev.n_independent != 1 else ''}")
