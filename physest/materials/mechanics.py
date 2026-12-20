"""Shared machinery for properties of ONE material: stiffness & hardness.

Friction belongs to a pair of surfaces, so `table.py` is built around pairs.
Young's modulus, Shore hardness & Poisson's ratio belong to a single material,
which makes them simpler: a published row is "this material, this value,
under these conditions". This module holds what `stiffness.py` & `hardness.py`
have in common, so the two files stay short & cannot drift apart:

    PropertyRow      one published value (a row of stiffness.csv / hardness.csv)
    Scale            is the property spread out over orders of magnitude (use
                     logarithms: Young's modulus) or over a fixed 0 to 100
                     scale (use the numbers as they are: Shore hardness)?
    load_rows        read & check a CSV of published rows
    PropertyTable    the rows for one property, plus the property's own
                     disagreement (how far apart two sources are for the same
                     material), measured from those rows when it is built
    PropertyTable.answer   "best guess, plus how sure" for a material, from the
                     most specific evidence there is (tiers, below)

How an answer is found (the "tier"), most specific first:

    1  rows published for this material
    2  rows for similar materials (its family in families.csv), labelled DERIVED
    3  rows for every material of its category (plastic, metal, ...), DERIVED
    4  a wide default built from every row of the property

`hardness.py` adds two tiers of its own between these (a value converted from
the other Shore scale, & a bound for materials stiffer than anything with a
published Shore value).

How wide an answer is. Exactly as for friction (tracker item B16), nothing is
typed in as "plus or minus 20%". The table looks at its own rows: for every
material that two INDEPENDENT sources give a value for, how far apart are
they? `d` is the 68th percentile of those gaps. One published value is then
taken to be off by about d / sqrt(2), & an answer resting on n independent
sources gets a std of at least

    (d / sqrt 2) * sqrt(1 + 1/n)

The same is measured between members of one family & between materials of one
category, & added (in quadrature) to the std of a tier 2 or tier 3 answer.
Materials are grouped into four broad classes first (SPREAD_CLASSES), because
two handbooks agree on steel to a few percent but not on rubber; a class with
too few pairs to measure falls back on all classes pooled.

Nothing here touches `table.py`'s data or `estimates/format.py`.
"""

import math
from dataclasses import dataclass, field

from physest.materials.table import (DATA_DIR, RANGE_Z, SOURCE_TYPES, MaterialTableError, Source,
                                     _grade, _load_sources, _quantile, _read_csv, _split,
                                     default_table)

# The files this module's users read (all in this folder).
SOURCES_FILE = "mechanics_sources.csv"   # same columns as sources.csv, kept apart
                                         # so parallel work never edits one file

ROW_COLS = ["source_name", "applies_to", "property", "low", "high", "unit", "kind",
            "condition", "direction", "temperature", "foam_density", "source",
            "source_says", "note"]

# Directions a row can state. Wood is roughly 10 to 20 times stiffer along the
# grain than across it, & paper differs between the machine direction & across
# it, so a row keeps what its source says. "" = the source does not say.
DIRECTIONS = ("", "along_grain", "across_grain", "in_plane", "through_thickness")
# A lookup that does not ask for a direction uses the rows a handbook's single
# "modulus of wood" means: along the grain / in the plane of a sheet.
DEFAULT_DIRECTIONS = ("", "along_grain", "in_plane")
OTHER_DIRECTIONS = ("across_grain", "through_thickness")

# Broad classes for measuring disagreement, by material category (materials.csv).
SPREAD_CLASSES = {
    "metal": "rigid", "glass": "rigid", "ceramic": "rigid", "stone": "rigid", "mineral": "rigid",
    "wood": "wood", "wood_panel": "wood",
    "plastic": "plastic", "composite": "plastic",
    "elastomer": "soft", "foam": "soft", "leather": "soft", "paper": "soft", "fabric": "soft",
    "plant": "soft",
}
# Fewer measured gaps than this & a class's own d is not trusted: the pooled
# value is used. Fewer than this pooled & the fallback constant is used.
SPREAD_MIN_PAIRS = 10
SPREAD_QUANTILE = 0.683   # the central 68%: one standard deviation's worth

TIER_NAMES = {
    1: "this material",
    2: "similar materials (family)",
    3: "every material of its category",
    4: "default",
}


@dataclass(frozen=True)
class Scale:
    """How a property's numbers are compared & averaged.

    log=True   differences are RATIOS (Young's modulus: rubber & steel differ
               by a factor of 100000, & "twice as stiff" means the same thing
               at both ends). All arithmetic is done on the natural logarithm.
    log=False  differences are plain differences (Shore points, Poisson's ratio).
    lower, upper   hard limits of the scale (0 & 100 for Shore), or None.
    fallback_d     d to use when the table is too small to measure one. Stated
                   here so it is visible; it is a plain choice.
    """

    name: str
    log: bool
    fallback_d: float
    lower: float | None = None
    upper: float | None = None

    def t(self, x):
        """A value on the scale the arithmetic is done on."""
        return math.log(x) if self.log else x

    def back(self, t):
        return math.exp(t) if self.log else t

    def centre(self, low, high):
        """Middle of a range: geometric for a log scale, plain otherwise."""
        return (self.t(low) + self.t(high)) / 2


@dataclass(frozen=True)
class PropertyRow:
    """One published value (a row of stiffness.csv or hardness.csv)."""

    source_name: str            # a short name for what the source describes (its wording: source_says)
    applies_to: tuple[str, ...]  # table entries this row is about; () = recorded, not used
    property: str
    low: float                  # in the property's standard unit (Pa for a modulus)
    high: float
    published_low: float        # the number as printed ...
    published_high: float
    unit: str                   # ... & its unit
    kind: str                   # tensile / flexural / compressive / "" (source's word)
    condition: str              # grade, moisture, plasticised or rigid, ...
    direction: str              # one of DIRECTIONS
    temperature: str
    foam_density: str
    source: Source
    source_says: str            # the source's wording, so the row can be checked
    note: str


def load_sources(data_dir=DATA_DIR):
    return _load_sources(data_dir / SOURCES_FILE)


def load_rows(filename, units, sources, table=None, data_dir=DATA_DIR, ranges=None):
    """Read & check a CSV of published rows. Returns a tuple of PropertyRow.

    units    {property: {unit text: factor to the standard unit}}. A row whose
             property or unit is not listed is refused, so a typo cannot slip
             a value in at the wrong size.
    ranges   {property: (lowest allowed, highest allowed)} in standard units.
    Refused: a missing number, low > high, an unknown source or material, a
    row that feeds nothing without a note saying why, an empty quote.
    """
    table = table or default_table()
    path = data_dir / filename
    out = []
    for line, r in _read_csv(path, ROW_COLS):
        where = f"{filename} line {line}"
        if r["property"] not in units:
            raise MaterialTableError(
                f"{where}: property must be one of {sorted(units)}, got {r['property']!r}")
        factors = units[r["property"]]
        if r["unit"] not in factors:
            raise MaterialTableError(
                f"{where}: unit for {r['property']} must be one of {sorted(factors)}, got {r['unit']!r}")
        try:
            low, high = float(r["low"]), float(r["high"])
        except ValueError:
            raise MaterialTableError(f"{where}: low & high must be numbers") from None
        if not (math.isfinite(low) and math.isfinite(high)):
            raise MaterialTableError(f"{where}: low & high must be finite")
        if low > high:
            raise MaterialTableError(f"{where}: low {low:g} is greater than high {high:g}")
        f = factors[r["unit"]]
        lo, hi = (ranges or {}).get(r["property"], (None, None))
        if (lo is not None and low * f < lo) or (hi is not None and high * f > hi):
            raise MaterialTableError(
                f"{where}: {r['property']} must lie between {lo:g} & {hi:g}, got {low:g} to {high:g} {r['unit']}")
        if r["source"] not in sources:
            raise MaterialTableError(f"{where}: unknown source key {r['source']!r} (not in {SOURCES_FILE})")
        if r["direction"] not in DIRECTIONS:
            raise MaterialTableError(f"{where}: direction must be one of {DIRECTIONS}, got {r['direction']!r}")
        if not r["source_name"] or not r["source_says"]:
            raise MaterialTableError(f"{where}: source_name & source_says are required")
        applies = []
        for name in _split(r["applies_to"]):
            m = table.lookup(name)
            if m is None or m.name != name:
                raise MaterialTableError(f"{where}: applies_to names an unknown material {name!r}")
            applies.append(name)
        if len(set(applies)) != len(applies):
            raise MaterialTableError(f"{where}: applies_to lists a material twice")
        if not applies and not r["note"].startswith("not used"):
            raise MaterialTableError(
                f"{where}: a row that feeds no entry must say why (note starting 'not used')")
        out.append(PropertyRow(
            source_name=r["source_name"], applies_to=tuple(applies), property=r["property"],
            low=low * f, high=high * f, published_low=low, published_high=high, unit=r["unit"],
            kind=r["kind"], condition=r["condition"], direction=r["direction"],
            temperature=r["temperature"], foam_density=r["foam_density"],
            source=sources[r["source"]], source_says=r["source_says"], note=r["note"]))
    return tuple(out)


@dataclass(frozen=True)
class Evidence:
    """Who stands behind a set of rows: one entry per independent source group."""

    by_group: tuple[tuple[str, float, float, int], ...]   # (group, low, high, rows)
    sources: tuple[Source, ...]
    has_primary: bool
    grade: str    # A: 2+ independent, one a measurement. B: 2+, none. C: one source.

    @property
    def n_independent(self):
        return len(self.by_group)


def summarise(rows):
    groups = {}
    for r in rows:
        g = r.source.independence_group
        low, high, n = groups.get(g, (r.low, r.high, 0))
        groups[g] = (min(low, r.low), max(high, r.high), n + 1)
    sources = {r.source.key: r.source for r in rows}
    has_primary = any(s.type == "primary_measurement" for s in sources.values())
    return Evidence(tuple((g, *v) for g, v in groups.items()), tuple(sources.values()),
                    has_primary, _grade(len(groups), has_primary))


@dataclass(frozen=True)
class Spread:
    """A property's own disagreement, measured from its rows.

    Each value is (d, number of gaps it rests on), keyed by spread class or
    "all". d is on the property's working scale: a log ratio for a modulus
    (0.2 means about 20% apart), Shore points for hardness.
      within    two independent sources, same material
      family    two members of one family
      category  two materials of one category (keyed by CATEGORY, or "all")
    """

    within: dict
    family: dict
    category: dict
    fallback: float

    def _pick(self, table, key):
        """(d, where it came from) with the fallbacks described in the module docstring."""
        for k in (key, "all"):
            v = table.get(k)
            if v is not None and v[1] >= SPREAD_MIN_PAIRS:
                return v[0], f"{v[1]} gaps, {'all classes' if k == 'all' else k}"
        return self.fallback, "fallback constant (too few gaps to measure)"

    def d_within(self, spread_class):
        return self._pick(self.within, spread_class)

    def d_family(self, spread_class):
        return self._pick(self.family, spread_class)

    def d_category(self, category):
        return self._pick(self.category, category)


@dataclass(frozen=True)
class Answer:
    """The full story of one lookup."""

    property: str
    tier: int
    tier_name: str
    asked: str                  # the name as asked
    material: str | None        # the table's name for it, or None
    low: float | None           # envelope of the rows used, standard units
    high: float | None
    centre: float               # best guess, standard units
    t_mean: float               # the same on the working scale (ln for a modulus)
    t_std: float                # one standard deviation on the working scale
    floor: float                # the part of t_std that came from measured disagreement
    grade: str | None           # A, B, C; D for a derived answer; None for the default
    rows: tuple                 # the published rows used
    evidence: Evidence | None
    members: tuple[str, ...]    # the materials borrowed from (tiers 2 & 3)
    derived: bool
    note: str

    @property
    def n_independent(self):
        return self.evidence.n_independent if self.evidence else 0

    def interval(self, scale, z=1.0):
        """(low, high) of the +-z std interval, in standard units."""
        lo, hi = scale.back(self.t_mean - z * self.t_std), scale.back(self.t_mean + z * self.t_std)
        if scale.lower is not None:
            lo = max(lo, scale.lower)
        if scale.upper is not None:
            hi = min(hi, scale.upper)
        return lo, hi


def _fmt(x):
    return f"{x:.3g}"


@dataclass(frozen=True)
class PropertyTable:
    """All rows of one property, & what can be said from them."""

    property: str
    scale: Scale
    rows: tuple                      # every PropertyRow of this property that feeds an entry
    table: object                    # the MaterialTable (names, categories, families)
    unit_text: str = ""              # shown in notes, e.g. "Pa"
    spread: Spread = field(default=None)

    @staticmethod
    def build(property, scale, rows, table=None, unit_text=""):
        table = table or default_table()
        mine = tuple(r for r in rows if r.property == property and r.applies_to)
        pt = PropertyTable(property, scale, mine, table, unit_text)
        return PropertyTable(property, scale, mine, table, unit_text, pt.measure_spread())

    # ---- which rows speak for a material ------------------------------------
    def rows_for(self, name, directions=DEFAULT_DIRECTIONS):
        return tuple(r for r in self.rows if name in r.applies_to and r.direction in directions)

    def materials_with_rows(self, directions=DEFAULT_DIRECTIONS):
        names = {n for r in self.rows if r.direction in directions for n in r.applies_to}
        return [n for n in self.table.materials if n in names]

    def spread_class(self, name):
        return SPREAD_CLASSES.get(self.table.materials[name].category, "soft")

    def centre_of(self, rows):
        """Middle of the envelope of some rows, on the working scale."""
        return self.scale.centre(min(r.low for r in rows), max(r.high for r in rows))

    # ---- the property's own disagreement --------------------------------------
    def measure_spread(self):
        s = self.scale
        within, family, category = {}, {}, {}

        def add(store, key, gap):
            for k in (key, "all"):
                store.setdefault(k, []).append(gap)

        centres = {}
        for name in self.materials_with_rows():
            rows = self.rows_for(name)
            centres[name] = self.centre_of(rows)
            # One centre per independent source group, then every pair of groups.
            # Design-standard rows are requirements, not measurements: left out.
            groups = {}
            for r in rows:
                if r.source.type != "design_standard":
                    groups.setdefault(r.source.independence_group, []).append(r)
            mids = [self.centre_of(g) for g in groups.values()]
            for i in range(len(mids)):
                for j in range(i + 1, len(mids)):
                    add(within, self.spread_class(name), abs(mids[i] - mids[j]))
        for fam in self.table.families.values():
            have = [m for m in fam.members if m in centres]
            for i in range(len(have)):
                for j in range(i + 1, len(have)):
                    add(family, self.spread_class(have[i]), abs(centres[have[i]] - centres[have[j]]))
        by_cat = {}
        for name, c in centres.items():
            by_cat.setdefault(self.table.materials[name].category, []).append(c)
        for cat, cs in by_cat.items():
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    add(category, cat, abs(cs[i] - cs[j]))

        def done(store):
            return {k: (_quantile(v, SPREAD_QUANTILE), len(v)) for k, v in store.items()}
        return Spread(done(within), done(family), done(category), s.fallback_d)

    # ---- answers ---------------------------------------------------------------
    def _floor(self, spread_class, n):
        d, where = self.spread.d_within(spread_class)
        return d / math.sqrt(2) * math.sqrt(1 + 1 / max(n, 1)), d, where

    def _make(self, tier, asked, material, rows, floor, floor_text, members=(), derived=False,
              lead="", tier_name=None, grade=None):
        s = self.scale
        ev = summarise(rows)
        low, high = min(r.low for r in rows), max(r.high for r in rows)
        t_low, t_high = s.t(low), s.t(high)
        t_mean = (t_low + t_high) / 2
        t_std = max((t_high - t_low) / (2 * RANGE_Z), floor)
        unit = f" {self.unit_text}" if self.unit_text else ""
        groups = "; ".join(f"{g} {_fmt(lo)}-{_fmt(hi)}" for g, lo, hi, _ in ev.by_group)
        grade = grade or ("D" if derived else ev.grade)
        name = tier_name or TIER_NAMES[tier]
        note = (f"{name}: {self.property} of {material or asked}, {lead}"
                f"{_fmt(low)} to {_fmt(high)}{unit} from {len(rows)} published "
                f"row{'s' if len(rows) != 1 else ''}; grade {grade}, {ev.n_independent} independent "
                f"source{'s' if ev.n_independent != 1 else ''} [{groups}]; {floor_text}")
        return Answer(self.property, tier, name, asked, material, low, high, s.back(t_mean),
                      t_mean, t_std, floor, grade, tuple(rows), ev, tuple(members), derived, note)

    def _width_text(self, floor):
        if self.scale.log:
            return f"std is at least a factor of {math.exp(floor):.2f} either way"
        return f"std is at least {floor:.3g}"

    def own(self, asked, m, directions=DEFAULT_DIRECTIONS, lead=""):
        """Tier 1, or None if the material has no row in these directions."""
        rows = self.rows_for(m.name, directions)
        if not rows:
            return None
        n = summarise(rows).n_independent
        floor, d, where = self._floor(self.spread_class(m.name), n)
        text = (f"{self._width_text(floor)} ({d:.3g}/sqrt2 x sqrt(1+1/{n}): how far two "
                f"independent sources disagree on one material in this table, {where})")
        return self._make(1, asked, m.name, rows, floor, text, lead=lead)

    def from_family(self, asked, m, directions=DEFAULT_DIRECTIONS):
        """Tier 2, or None."""
        fam = self.table.family_of(m.name)
        if fam is None:
            return None
        members = [x for x in fam.members if x != m.name and self.rows_for(x, directions)]
        if not members:
            return None
        rows = tuple(dict.fromkeys(r for x in members for r in self.rows_for(x, directions)))
        cls = self.spread_class(m.name)
        base, _, _ = self._floor(cls, summarise(rows).n_independent)
        d, where = self.spread.d_family(cls)
        floor = math.hypot(base, d / math.sqrt(2))
        text = (f"{self._width_text(floor)} (source disagreement plus the disagreement between "
                f"two members of one family, {d:.3g}, {where})")
        lead = (f"DERIVED, not sourced: no published value for {m.name}, so the range of "
                f"{', '.join(members)} is used ({fam.justification}); ")
        return self._make(2, asked, m.name, rows, floor, text, members, True, lead)

    def from_category(self, asked, category, material=None, directions=DEFAULT_DIRECTIONS):
        """Tier 3, or None. Also answers 'a plastic, kind unknown'."""
        members = [n for n in self.materials_with_rows(directions)
                   if self.table.materials[n].category == category and n != material]
        if not members:
            return None
        rows = tuple(dict.fromkeys(r for x in members for r in self.rows_for(x, directions)))
        cls = SPREAD_CLASSES.get(category, "soft")
        base, _, _ = self._floor(cls, summarise(rows).n_independent)
        d, where = self.spread.d_category(category)
        floor = math.hypot(base, d / math.sqrt(2))
        text = (f"{self._width_text(floor)} (source disagreement plus the disagreement between "
                f"two materials of this category, {d:.3g}, {where})")
        why = (f"no published value for {material} or its family" if material
               else "the kind is not known")
        lead = (f"DERIVED, not sourced: {why}, so the range of every '{category}' entry with a "
                f"value is used ({', '.join(members)}); ")
        return self._make(3, asked, material, rows, floor, text, members, True, lead)

    def default(self, asked, why, material=None, directions=DEFAULT_DIRECTIONS):
        """Tier 4: the envelope of every material's centre. Always available
        while the property has any row at all."""
        s = self.scale
        names = self.materials_with_rows(directions)
        if not names:
            raise MaterialTableError(f"no rows at all for {self.property}")
        centres = [self.centre_of(self.rows_for(n, directions)) for n in names]
        t_low, t_high = min(centres), max(centres)
        t_mean, t_std = (t_low + t_high) / 2, (t_high - t_low) / (2 * RANGE_Z)
        unit = f" {self.unit_text}" if self.unit_text else ""
        note = (f"{TIER_NAMES[4]}: {why}; the middle of all {len(names)} materials with a "
                f"published {self.property}, whose centres run from {_fmt(s.back(t_low))} to "
                f"{_fmt(s.back(t_high))}{unit}")
        return Answer(self.property, 4, TIER_NAMES[4], asked, material, None, None, s.back(t_mean),
                      t_mean, t_std, 0.0, None, (), None, (), False, note)

    def answer(self, name, directions=DEFAULT_DIRECTIONS):
        """Tiers 1 to 4 for a material name, or for "category:<name>"."""
        if isinstance(name, str) and name.startswith("category:"):
            category = name.split(":", 1)[1].strip()
            if category not in {m.category for m in self.table.materials.values()}:
                raise ValueError(f"unknown category {category!r}")
            return (self.from_category(name, category, directions=directions)
                    or self.default(name, f"no '{category}' entry has a published value",
                                    directions=directions))
        m = self.table.lookup(name) if isinstance(name, str) else None
        if m is None:
            return self.default(name, f"unknown material {name!r}", directions=directions)
        return (self.own(name, m, directions)
                or self.from_family(name, m, directions)
                or self.from_category(name, m.category, m.name, directions)
                or self.default(name, f"no published value for {m.name}, its family or its category",
                                m.name, directions))


def source_types():
    """The allowed source types (the same list as the friction table's)."""
    return SOURCE_TYPES
