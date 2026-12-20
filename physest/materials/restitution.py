"""Bounciness (coefficient of restitution) lookup. Tracker item B25.

What it is: given a material name, & optionally what the object lands on,
return a restitution estimate ("best guess +- uncertainty") in the shared
estimate format, from two data files saved next to this one:

    restitution_sources.csv   one row per publication that was opened & read
    restitution_pairs.csv     one row per published value for a PAIR of bodies

Restitution e is rebound speed / impact speed: 0 = lands dead, 1 = bounces
back to the height it fell from (rebound height / drop height = e squared).

Why it is built like the friction table: restitution is NOT a property of
one material. It belongs to two bodies, & it also moves with impact speed,
the size & shape of the bodies, how thick the target is & the temperature.
So every row keeps both bodies & whatever test conditions the source states,
& the lookup answers from the most specific rows it has & says which tier
that was:

    1 exact pair         rows for exactly this pair of materials
    2 same surface kind  rows for this material against the same KIND of
                         surface (hard, rubbery, foam, ...) as `against`
    3 material only      this material's rows, counter-body unknown
    4 family-derived     no rows of its own: rows of similar materials,
                         labelled source="similar_material"
    5 wide default       nothing known: a wide value built from every row

The uncertainty is not a flat percentage. The table measures how far apart
its own rows sit for "the same thing" (`measure_spread`) & no answer's std is
allowed below that. See physest/materials/RESTITUTION.md for the reasoning,
& RESULTS.md "B25" for how the answers did against measured bounces.

What it connects to: `estimates.ParamEstimate` (the output), the material
table in `table.py` (names, aliases, families & surface kinds are reused from
it, nothing there is changed), & `scenes/restitution.py`, which turns a
restitution into MuJoCo contact settings.

Standard library only.
"""

import math
import statistics
from dataclasses import dataclass
from functools import lru_cache

from estimates import ParamEstimate
from physest.materials.table import (
    DATA_DIR,
    RANGE_Z,
    SPREAD_MIN_PAIRS,
    SPREAD_QUANTILE,
    MaterialTableError,
    Source,
    default_table,
    summarise,
    # Small private helpers, reused so the two tables read files, take
    # quantiles & write references the same way.
    _groups_text,
    _load_sources,
    _quantile,
    _read_csv,
    _urls,
)

RESTITUTION_UNITS = "dimensionless"

TIER_NAMES = {
    1: "exact pair",
    2: "same surface kind",
    3: "material only",
    4: "family-derived",
    5: "wide default",
}

# How the two bodies met. Kept because the same pair of materials bounces
# differently as a small ball on a slab than as a block landing on an edge.
GEOMETRIES = ("sphere_on_plate", "sphere_on_sphere", "block_on_plate", "block_on_block",
              "not_stated")

# How the source states its number:
#   cor              a coefficient of restitution, used as published
#   rebound_percent  rebound height as a percent of drop height (the foam &
#                    rubber industries' "resilience"); e = sqrt(percent / 100)
PUBLISHED_AS = ("cor", "rebound_percent")

# Surface kinds (from surface_classes.csv) that do not give way under a small
# falling object. Used to decide which rows describe a material "in general":
# see `RestitutionTable.rows_for`.
RIGID_KINDS = ("hard", "rough_mineral")

# The levels at which the table measures its own disagreement, narrowest
# first. Each falls back to the next when it has too few row pairs.
SPREAD_LEVELS = ("pair", "same_kind", "any", "table")

# Used only if even the whole table has too few rows to measure a spread
# (it does not, today). A plain choice: about a third of the 0-to-1 scale.
FALLBACK_D = 0.3

_PAIR_COLS = ["body_a", "body_b", "material_a", "material_b", "geometry", "size",
              "impact_speed", "drop_height", "target_thickness", "temperature",
              "surface_finish", "published_as", "published_low", "published_high",
              "source", "source_says", "use", "note"]


@dataclass(frozen=True)
class RestitutionPair:
    """One published restitution value for two bodies, with its context."""

    body_a: str            # the two bodies in the source's words; a is the one
    body_b: str            # that moves (the ball), b the target, when that is clear
    material_a: str        # table entry for each body; "" if the source does
    material_b: str        # not name a material the table has
    geometry: str          # one of GEOMETRIES
    size: str              # as stated ("3.18 mm"), else ""
    impact_speed: str      # as stated, else ""
    drop_height: str       # as stated, else ""
    target_thickness: str  # as stated, else ""
    temperature: str       # as stated, else ""
    surface_finish: str    # as stated, else ""
    published_as: str      # one of PUBLISHED_AS
    published_low: float   # the numbers as the source prints them
    published_high: float
    low: float             # the same as a coefficient of restitution, 0 to 1
    high: float
    source: Source
    source_says: str       # the source's own wording for this row
    use: bool              # False = recorded but kept out of every answer
    note: str

    @property
    def mid(self):
        return (self.low + self.high) / 2

    @property
    def materials(self):
        """The table entries this row names (one or two; a like pair gives one)."""
        return frozenset(x for x in (self.material_a, self.material_b) if x)

    def counter_of(self, material):
        """The entry on the other side from `material` ("" if not named).

        A like-on-like row (glass on glass) returns the material itself.
        """
        if self.material_a == material:
            return self.material_b
        if self.material_b == material:
            return self.material_a
        return ""


@dataclass(frozen=True)
class Spread:
    """How much the table's own rows disagree, in units of e.

    d[level] is the 68th percentile of |e1 - e2| over two rows that describe
    "the same thing" at that level; n_pairs[level] is how many row pairs that
    was measured on. used[level] names the level whose d is actually used
    (a level with too few row pairs borrows the next wider one).
    """

    d: dict
    n_pairs: dict
    used: dict

    def floor(self, level, n):
        """Smallest honest std for an answer built from n different situations.

        If one row is a noisy reading of the answer with scatter s, two rows
        differ by s * sqrt(2), so s = d / sqrt(2). An answer that averages n
        situations still carries its own error: s * sqrt(1 + 1/n). The same
        formula as the friction table's floor, here in absolute units of e
        (restitution lives on a fixed 0-to-1 scale; a ratio would blow up for
        the foam rows near 0).
        """
        return self.d[self.used[level]] / math.sqrt(2) * math.sqrt(1 + 1 / max(n, 1))


@dataclass(frozen=True)
class RestitutionResult:
    """A lookup's answer with the story behind it."""

    tier: int
    material: str | None       # canonical name of the material asked about
    against: str | None        # canonical name of the counter-body, if known
    low: float                 # the range the answer is the midpoint of
    high: float
    rows: tuple                # the RestitutionPair rows that were used
    n_independent: int         # independent source groups behind them
    grade: str                 # A, B, C as in the friction table; D = derived
    level: str                 # which Spread level set the std floor
    floor: float               # that floor, in units of e
    estimate: ParamEstimate

    @property
    def tier_name(self):
        return TIER_NAMES[self.tier]


@dataclass(frozen=True)
class RestitutionTable:
    """The two restitution files, checked, plus the material table they key into."""

    pairs: tuple
    sources: dict
    materials: object          # the MaterialTable (names, families, surface kinds)
    spread: Spread | None = None

    @property
    def usable(self):
        """Rows that may feed an answer."""
        return tuple(p for p in self.pairs if p.use)

    def kind_of(self, material):
        """Surface kind of an entry ("hard", "rubbery", ...); "" if unknown."""
        return self.materials.class_of(material)

    def rows_naming(self, material):
        """Usable rows with this material on either side."""
        return tuple(p for p in self.usable if material in p.materials)

    def rows_for(self, material):
        """The rows behind a material's answer when the counter-body is unknown.

        A row counts when it names the material & the bounce it reports can
        fairly be put down to that material:
          * the other body is the material itself, a rigid kind of surface, or
            not named; or
          * the material is itself the soft body of the row.
        So "glass ball on a rubber block, 0.37 to 0.46" describes rubber, not
        glass, & "steel ball on foam" describes the foam, not steel. Without
        this rule every hard material's range would stretch down to whatever
        soft thing somebody once dropped it on.
        """
        soft = self.kind_of(material) not in RIGID_KINDS
        rows = []
        for p in self.rows_naming(material):
            other = p.counter_of(material)
            if soft or not other or other == material or self.kind_of(other) in RIGID_KINDS:
                rows.append(p)
        return tuple(rows)

    def midpoints(self):
        """{material: (low, high)} of every material's own any-counter range."""
        out = {}
        for name in sorted({m for p in self.usable for m in p.materials}):
            rows = self.rows_for(name)
            if rows:
                out[name] = (min(p.low for p in rows), max(p.high for p in rows))
        return out


def _to_e(value, published_as):
    """A published number as a coefficient of restitution."""
    return math.sqrt(value / 100) if published_as == "rebound_percent" else value


def _number(text, where, what):
    try:
        x = float(text)
    except ValueError:
        raise MaterialTableError(f"{where}: {what} must be a number, got {text!r}") from None
    if not math.isfinite(x):
        raise MaterialTableError(f"{where}: {what} must be finite, got {text!r}")
    return x


def _load_pairs(path, sources, materials):
    """Read & check restitution_pairs.csv. Refuses the file on the first bad row."""
    pairs = []
    for line, row in _read_csv(path, _PAIR_COLS):
        where = f"{path.name} line {line}"
        for col in ("body_a", "body_b", "geometry", "published_as", "published_low",
                    "published_high", "source", "source_says", "use"):
            if not row[col]:
                raise MaterialTableError(f"{where}: {col} is empty")
        if row["geometry"] not in GEOMETRIES:
            raise MaterialTableError(f"{where}: geometry must be one of {GEOMETRIES}")
        if row["published_as"] not in PUBLISHED_AS:
            raise MaterialTableError(f"{where}: published_as must be one of {PUBLISHED_AS}")
        if row["use"] not in ("yes", "no"):
            raise MaterialTableError(f"{where}: use must be yes or no")
        if row["use"] == "no" and not row["note"]:
            raise MaterialTableError(f"{where}: a row kept out (use=no) must say why in note")
        if row["source"] not in sources:
            raise MaterialTableError(f"{where}: unknown source {row['source']!r}")
        # Material keys must be the material table's own canonical names, so a
        # row can never point at a material that does not exist.
        for col in ("material_a", "material_b"):
            if row[col] and row[col] not in materials.materials:
                raise MaterialTableError(
                    f"{where}: {col} {row[col]!r} is not a name in materials.csv")
        if not (row["material_a"] or row["material_b"]):
            raise MaterialTableError(f"{where}: at least one body needs a material key")
        p_low = _number(row["published_low"], where, "published_low")
        p_high = _number(row["published_high"], where, "published_high")
        if p_low > p_high:
            raise MaterialTableError(f"{where}: published_low is above published_high")
        top = 100 if row["published_as"] == "rebound_percent" else 1
        # A measured e slightly above 1 is noise, not physics; such rows are
        # not entered, so anything outside 0..1 is a typing error.
        if p_low < 0 or p_high > top:
            raise MaterialTableError(f"{where}: value outside 0 to {top}")
        pairs.append(RestitutionPair(
            body_a=row["body_a"], body_b=row["body_b"],
            material_a=row["material_a"], material_b=row["material_b"],
            geometry=row["geometry"], size=row["size"], impact_speed=row["impact_speed"],
            drop_height=row["drop_height"], target_thickness=row["target_thickness"],
            temperature=row["temperature"], surface_finish=row["surface_finish"],
            published_as=row["published_as"], published_low=p_low, published_high=p_high,
            low=_to_e(p_low, row["published_as"]), high=_to_e(p_high, row["published_as"]),
            source=sources[row["source"]], source_says=row["source_says"],
            use=row["use"] == "yes", note=row["note"]))
    if not pairs:
        raise MaterialTableError(f"{path.name}: no rows")
    return tuple(pairs)


def _both_named(p):
    """True when the row gives a material key for both of its bodies."""
    return bool(p.material_a and p.material_b)


def measure_spread(table):
    """Measure how far apart the table's rows sit for "the same thing".

    For each level, take every two different usable rows that match at that
    level & record |midpoint 1 - midpoint 2|:

        pair       the same two named materials, in two rows from DIFFERENT
                   independent sources (any size or speed)
        same_kind  one material in common; counter-bodies are different
                   materials of the same surface kind
        any        one material in common, both rows in its `rows_for` set
        table      any two usable rows at all (the know-nothing scale)

    d is the 68th percentile of those gaps: the size of a typical
    disagreement. A level measured on fewer than SPREAD_MIN_PAIRS row pairs
    borrows the next wider level's d (the same threshold the friction table
    uses). Gaps between two rows of one pair from the SAME source are kept
    under "pair_same_source" for the report only.
    """
    rows = table.usable
    gaps = {level: [] for level in SPREAD_LEVELS}
    gaps["pair_same_source"] = []   # reported for comparison, never used as a floor
    for i, p in enumerate(rows):
        for q in rows[i + 1:]:
            gap = abs(p.mid - q.mid)
            gaps["table"].append(gap)
            if _both_named(p) and _both_named(q) and p.materials == q.materials:
                # Two rows from one lab share its balls, plate & camera, so
                # they agree better than two labs would. Only rows from
                # different independent sources count as a disagreement.
                if p.source.independence_group != q.source.independence_group:
                    gaps["pair"].append(gap)
                else:
                    gaps["pair_same_source"].append(gap)
                continue
            for m in p.materials & q.materials:
                cp, cq = p.counter_of(m), q.counter_of(m)
                if cp and cq and cp != cq and table.kind_of(cp) == table.kind_of(cq):
                    gaps["same_kind"].append(gap)
                if p in table.rows_for(m) and q in table.rows_for(m):
                    gaps["any"].append(gap)
    d = {level: _quantile(g, SPREAD_QUANTILE) for level, g in gaps.items()}
    n_pairs = {level: len(g) for level, g in gaps.items()}
    used = {}
    for i, level in enumerate(SPREAD_LEVELS):
        # The first level from here outward that was measured on enough pairs.
        used[level] = next((wider for wider in SPREAD_LEVELS[i:]
                            if n_pairs[wider] >= SPREAD_MIN_PAIRS), None)
    if used["table"] is None:
        d["table"], used = FALLBACK_D, {level: "table" for level in SPREAD_LEVELS}
    else:
        used = {level: u or "table" for level, u in used.items()}
    return Spread(d=d, n_pairs=n_pairs, used=used)


def load_restitution(data_dir=DATA_DIR, materials=None):
    """Read, check & return the restitution table.

    data_dir   folder holding restitution_sources.csv & restitution_pairs.csv
    materials  the MaterialTable to key into (default: the shipped one)
    """
    materials = materials or default_table()
    sources = _load_sources(data_dir / "restitution_sources.csv")
    pairs = _load_pairs(data_dir / "restitution_pairs.csv", sources, materials)
    cited = {p.source.key for p in pairs}
    unused = sorted(set(sources) - cited)
    if unused:
        raise MaterialTableError(f"restitution_sources.csv: sources with no row: {unused}")
    table = RestitutionTable(pairs=pairs, sources=sources, materials=materials)
    return RestitutionTable(pairs=pairs, sources=sources, materials=materials,
                            spread=measure_spread(table))


@lru_cache(maxsize=1)
def default_restitution_table():
    """The shipped table, loaded once."""
    return load_restitution()


def _conditions_text(rows):
    """One clause saying what kind of test the rows are, so nobody reads a
    3 mm ball on a slab as a mug on a table."""
    geoms = sorted({p.geometry.replace("_", " ") for p in rows})
    sizes = sorted({p.size for p in rows if p.size})
    speeds = sorted({p.impact_speed for p in rows if p.impact_speed})
    text = "tests: " + ", ".join(geoms)
    if sizes:
        text += "; sizes " + ", ".join(sizes[:4]) + (" ..." if len(sizes) > 4 else "")
    text += "; speeds " + (", ".join(speeds[:3]) if speeds else "not stated by the sources")
    return text


def _n_situations(rows):
    """How many different situations the rows cover: different pairs of
    bodies, or different sources for the same pair."""
    return len({(p.materials, p.source.independence_group) for p in rows})


def _answer(table, rows, tier, level, material, against, source, lead, grade=None):
    """Build a RestitutionResult from the rows chosen for a lookup."""
    ev = summarise(rows)
    low, high = ev.low, ev.high
    floor = table.spread.floor(level, _n_situations(rows))
    mean = (low + high) / 2
    std = max((high - low) / (2 * RANGE_Z), floor)
    used_level = table.spread.used[level]
    note = (
        f"tier {tier} of 5 ({TIER_NAMES[tier]}): {lead}; e {low:.3g} to {high:.3g} from "
        f"{len(rows)} pair row{'s' if len(rows) != 1 else ''}; grade {grade or ev.grade}, "
        f"{ev.n_independent} independent source{'s' if ev.n_independent != 1 else ''} "
        f"[{_groups_text(ev)}]; {_conditions_text(rows)}; std is at least {floor:.2f} "
        f"(how far the table's own rows disagree at the '{used_level}' level, "
        f"{table.spread.n_pairs[used_level]} row pairs). Restitution also depends on impact "
        f"speed, shape, size & thickness, which this lookup does not know; keep draws "
        f"inside 0 to 1")
    est = ParamEstimate(mean=mean, std=std, units=RESTITUTION_UNITS, source=source,
                        reference=_urls(ev.sources), note=note)
    return RestitutionResult(tier=tier, material=material, against=against, low=low,
                             high=high, rows=tuple(rows), n_independent=ev.n_independent,
                             grade=grade or ev.grade, level=level, floor=floor, estimate=est)


def default_restitution(table=None, why="material not given"):
    """The wide fallback (tier 5), built from the table itself, not typed in.

    mean = the median of the per-material midpoints; std = the envelope of
    every usable row read as a 95% interval. It says nothing about the
    object: only "some pair like the ones in the table".
    """
    table = table or default_restitution_table()
    ranges = table.midpoints().values()
    mids = [(low + high) / 2 for low, high in ranges]
    low = min(p.low for p in table.usable)
    high = max(p.high for p in table.usable)
    return ParamEstimate(
        mean=statistics.median(mids), std=(high - low) / (2 * RANGE_Z),
        units=RESTITUTION_UNITS, source="default",
        note=f"tier 5 of 5 (wide default, no evidence): {why}; median of the per-material "
             f"midpoints & envelope ({low:.3g} to {high:.3g}) of "
             f"physest/materials/restitution_pairs.csv; keep draws inside 0 to 1")


def _default_result(table, material, against, why):
    est = default_restitution(table, why)
    return RestitutionResult(
        tier=5, material=material, against=against,
        low=min(p.low for p in table.usable), high=max(p.high for p in table.usable),
        rows=(), n_independent=0, grade="-", level="table", floor=est.std, estimate=est)


def restitution_lookup(material_name, against=None, table=None):
    """Look a material's restitution up, with the full story.

    material_name  what the object is made of ("glass", "PP", "oak")
    against        what it lands on, if known ("steel", "wood"); None = unknown
    table          a RestitutionTable (default: the shipped one)

    Returns a RestitutionResult; `.estimate` is the ParamEstimate.
    """
    table = table or default_restitution_table()
    mat = table.materials.lookup(material_name)
    if mat is None:
        return _default_result(table, None, None,
                               f"material {material_name!r} is not in the material table")
    m = mat.name
    a = None
    against_text = ""
    if against is not None:
        hit = table.materials.lookup(against)
        if hit is None:
            against_text = f"; counter-body {against!r} is not in the material table, so ignored"
        else:
            a = hit.name

    # Tier 1: rows for exactly this pair.
    if a is not None:
        rows = [p for p in table.rows_naming(m) if p.counter_of(m) == a]
        if rows:
            return _answer(table, rows, 1, "pair", m, a, "material_table",
                           f"restitution of {m} against {a}")
        # Tier 2: rows against a different material of the same surface kind.
        kind = table.kind_of(a)
        rows = [p for p in table.rows_naming(m)
                if p.counter_of(m) and table.kind_of(p.counter_of(m)) == kind]
        if rows:
            others = sorted({p.counter_of(m) for p in rows})
            return _answer(
                table, rows, 2, "same_kind", m, a, "material_table",
                f"restitution of {m}; no row against {a}, so rows against other "
                f"{kind.replace('_', ' ')} surfaces are used ({', '.join(others)})")
        against_text = (f"; no row against {a} or against any {kind.replace('_', ' ')} "
                        f"surface, so the counter-body is treated as unknown")

    # Tier 3: this material's own rows, whatever it was dropped on.
    rows = table.rows_for(m)
    if rows:
        # A known counter-body of a kind the rows do not cover is a worse
        # match than an unknown one, so it gets the widest measured floor.
        level = "table" if (a is not None) else "any"
        return _answer(table, rows, 3, level, m, a, "material_table",
                       f"restitution of {m}, counter-body not known{against_text}")

    # Tier 4: nothing for this material; borrow from its family.
    fam = table.materials.family_of(m)
    if fam is not None:
        rows = [p for member in fam.members if member != m for p in table.rows_for(member)]
        # A row shared by two members (oak on pine) would otherwise count twice.
        rows = list(dict.fromkeys(rows))
        if rows:
            members = sorted({x for p in rows for x in p.materials if x in fam.members})
            return _answer(
                table, rows, 4, "table", m, a, "similar_material",
                f"DERIVED, not sourced: no restitution row for {m}; rows of its family "
                f"'{fam.name}' are used ({', '.join(members)}: {fam.justification}){against_text}",
                grade="D")

    return _default_result(table, m, a, f"no restitution row for {m} or its family{against_text}")


def restitution_estimate(material_name, against=None, table=None):
    """Restitution of a material as a ParamEstimate (mean, std, source, note).

    The short form of `restitution_lookup`. The estimate's `note` starts with
    the tier it came from; its `source` is "material_table" (tiers 1 to 3),
    "similar_material" (tier 4) or "default" (tier 5).
    """
    return restitution_lookup(material_name, against=against, table=table).estimate


def _print_summary(table):
    """What the table holds & what it measured about itself."""
    usable = table.usable
    print(f"{len(table.pairs)} pair rows ({len(usable)} used) from {len(table.sources)} sources; "
          f"{len(table.midpoints())} materials with rows of their own")
    print("\nThe table's own disagreement (68th percentile of |e1 - e2|):")
    for level in SPREAD_LEVELS:
        d = table.spread.d[level]
        print(f"  {level:10s} d = {'-' if d is None else f'{d:.3f}'}  on "
              f"{table.spread.n_pairs[level]:4d} row pairs; floor uses '{table.spread.used[level]}'")
    d = table.spread.d["pair_same_source"]
    print(f"  (same pair, same source: d = {'-' if d is None else f'{d:.3f}'} on "
          f"{table.spread.n_pairs['pair_same_source']} row pairs; not used)")
    print("\nAnswer per material, counter-body unknown:")
    for name in table.materials.materials:
        r = restitution_lookup(name, table=table)
        e = r.estimate
        print(f"  {name:22s} tier {r.tier} {e.mean:.2f} +- {e.std:.2f}  "
              f"({r.low:.2f} to {r.high:.2f}, {len(r.rows)} rows, grade {r.grade})")
    d = default_restitution(table)
    print(f"\nDefault: {d.mean:.2f} +- {d.std:.2f}")


if __name__ == "__main__":
    _print_summary(default_restitution_table())
