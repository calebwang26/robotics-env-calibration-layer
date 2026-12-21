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
    surface_classes.csv which kind of surface each material category is
                        (hard, fibrous, rubbery, foam, rough mineral)

Friction depends on context, so the lookup takes the context
    friction_estimate("cast iron")                      kinetic, dry, any counter-surface
    friction_estimate("cast iron", against="oak")       that exact pair
    friction_estimate("cast iron", state="static")      to start it moving
    friction_estimate("steel", against="steel", condition="lubricated")

    & answers from the most specific evidence it has (the "tier"):
        1  the exact pair (converted if its rows are in the other state)
        2  this material in that state: rows against the same kind of
           counter-surface if there are any, else all its rows
        3  this material, rows of another state, CONVERTED with the table's
           own kinetic/static ratio & labelled as such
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
# Friction, 20%: THE OLD RULE, no longer the default. It is kept so that
# LookupRules(spread_floor=False) can reproduce the table as it was scored
# before tracker item B16. Scored against measured friction it was far too
# small; the floor now comes from the table's own disagreement (see Spread).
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
# For DENSITY the std (after the floor) is multiplied by the factor below, so
# the estimate widens as the grade drops. The factors are our choice, not
# measured.
#
# For FRICTION the grade is a label only & no longer multiplies the std. The
# floor measured from the table's own disagreement (see `Spread` below) does
# that job, & a leave-one-source-out check inside the table (selfcheck.py)
# shows single-source answers are then covered as often as multi-source ones.
# Scored against measured friction, grade A answers had also been worse than
# grade C ones (RESULTS.md, B9 part 1 & B16).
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

# Words that say a surface is wet, read from a name such as "wet oak" or a
# describer's "wet kitchen floor" (see `says_wet`). The guards skip "not wet",
# "wet-look tile", "wet bar" & the like.
_WET_RE = re.compile(
    r"(?<!\bnot )(?<!\bno )(?<!\bnon )(?<!\bnever )(?<!\bwithout )"
    r"\b(?:wet|damp|moist|soaked|soaking|soggy|puddles?)\b(?! (?:look|bar|room|wipes?)\b)")

TIER_NAMES = {
    1: "exact pair",
    2: "this material in this state, other counter-surfaces",
    3: "this material, rows of another state",
    4: "derived from similar materials",
    5: "wide default",
}

# ---- How wide an answer must be: measured on the table itself --------------
#
# The std of an answer used to describe only how far apart the published rows
# sit. That is the wrong question. What matters is how far the rows are from
# the thing being asked about: another counter-surface, the other friction
# state, another material of the same family. A single row has no spread at
# all, yet it says little about a surface it was not measured against.
#
# So the table measures, on its own rows, how much two published values differ
# when they differ in exactly that way (`Spread`, filled in when the files are
# loaded), & no answer is allowed a std smaller than that. Nothing here is
# fitted to measured answer keys; the only input is the table.
#
#   d = the 68th percentile of |ln(value 1 / value 2)| over pairs of rows.
#       68% because one std of a Gaussian covers 68%.
#   A difference of two draws is sqrt(2) wider than one draw, so one draw has
#   relative std d / sqrt(2). Answering from n rows & then meeting one more,
#   new situation gives a relative std of (d / sqrt 2) * sqrt(1 + 1/n).
#
# The kinds of difference measured (per friction state):
#   pair         two rows for the SAME pair of materials (other source, finish, load)
#   same_class   same material, two counter-surfaces of the same surface class
#   cross_class  same material, two counter-surfaces of different classes
#   any          same material, any two different counter-surfaces
SPREAD_KINDS = ("pair", "same_class", "cross_class", "any")
# A statistic from fewer row pairs than this is not trusted; the lookup then
# uses the same statistic pooled over both states, & after that the "any" one.
SPREAD_MIN_PAIRS = 20
SPREAD_QUANTILE = 0.683
# Used only when a table is too small to measure anything (the tiny tables in
# the tests). They are the shipped table's own values, rounded.
FALLBACK_D = 0.55
FALLBACK_KINETIC_OVER_STATIC = 0.78
FALLBACK_RATIO_LOG_SD = 0.2

# Surface classes (surface_classes.csv maps each material category to one).
# A counter-surface of the same class as the one asked about is better
# evidence than one of another class.
SURFACE_CLASSES = ("hard", "fibrous", "rubbery", "foam", "rough_mineral")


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
    surface_class: str = ""   # one of SURFACE_CLASSES, from surface_classes.csv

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
    state_used    the state of the rows actually used ("combined" if mixed)
    match         how the rows relate to the counter-surface asked about:
                  "pair" (the exact pair), "same_class" (other counter-surfaces
                  of its class), "cross_class" (only counter-surfaces of other
                  classes) or "any" (counter-surface not given or unknown)
    converted     True when rows of another friction state were converted
    floor_rel     the smallest std allowed, as a fraction of the mean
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
    match: str = ""
    converted: bool = False
    floor_rel: float | None = None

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
class LookupRules:
    """Switches for the rules that widen or convert an answer.

    All on by default. They exist so each rule's effect can be measured on
    its own (eval/answer_keys); nothing else should turn one off.

    convert_state    a kinetic question answered from static rows multiplies
                     them by the table's kinetic/static ratio (& the reverse)
    spread_floor     the std floor measured from the table's own disagreement
                     (off: the old flat 20% of the mean)
    surface_classes  prefer rows against the asked counter-surface's class, &
                     widen when only other classes are available
    grade_factor     multiply the friction std by GRADE_STD_FACTOR, as before
                     B16 (off by default)
    both_sides       with no exact row for a known pair, use the rows of BOTH
                     materials, so swapping them gives the same answer (B37;
                     off: only the first material's rows, as before)
    """

    convert_state: bool = True
    spread_floor: bool = True
    surface_classes: bool = True
    grade_factor: bool = False
    both_sides: bool = True


@dataclass(frozen=True)
class Spread:
    """How much the table's own rows disagree. Measured at load time.

    kinetic_over_static  median of kinetic / static over pairs that publish both
    ratio_log_sd         half the width of the central 68% of ln(that ratio)
    n_ratio              how many such pairs
    d                    {(state, kind): (value, number of row pairs)}; see the
                         comment above SPREAD_KINDS. state is "kinetic",
                         "static" or "both" (the two pooled)
    family_d             {state: (value, n)}: the same statistic between the
                         midpoints of two members of one family
    """

    kinetic_over_static: float
    ratio_log_sd: float
    n_ratio: int
    d: dict
    family_d: dict

    def value(self, state, kind):
        """d for a state & kind, falling back to pooled statistics when the
        sample is too small. Returns (value, where it came from)."""
        states = ("kinetic", "static") if state == "combined" else (state,)
        best = None
        for st in states:
            for key in ((st, kind), ("both", kind), (st, "any"), ("both", "any")):
                v, n = self.d.get(key, (None, 0))
                if v is not None and n >= SPREAD_MIN_PAIRS:
                    # Rows against another class are never taken to agree
                    # BETTER than rows against any counter-surface.
                    if kind == "cross_class" and key[1] == "cross_class":
                        v = max(v, self.value(st, "any")[0])
                    found = (v, f"{key[0]} {key[1]}, {n} row pairs")
                    break
            else:
                found = (FALLBACK_D, "fallback constant (table too small to measure)")
            # "combined" asks about either state: take the wider of the two.
            if best is None or found[0] > best[0]:
                best = found
        return best

    def family(self, state):
        states = ("kinetic", "static") if state == "combined" else (state,)
        out = []
        for st in states:
            for key in (st, "both"):
                v, n = self.family_d.get(key, (None, 0))
                if v is not None and n >= SPREAD_MIN_PAIRS:
                    out.append(v)
                    break
            else:
                out.append(FALLBACK_D)
        return max(out)


def _mid(p):
    return (p.low + p.high) / 2


def _quantile(values, q):
    """The q-th quantile (0 to 1) by linear interpolation; None if empty."""
    xs = sorted(values)
    if not xs:
        return None
    i = q * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def _log_gap(a, b):
    return abs(math.log(_mid(a) / _mid(b)))


def measure_spread(materials, pairs, families):
    """Measure a Spread from the rows themselves (see SPREAD_KINDS).

    Only dry rows that state static or kinetic are used, & recommended design
    values are left out: they are chosen to be safe, not measured.
    """
    rows = [p for p in pairs if p.condition in _DRY_LIKE and p.state in ("static", "kinetic")
            and p.source.type != "design_standard"]

    # Kinetic / static, where one source gives both for the same surfaces.
    both = {}
    for p in rows:
        key = (p.source.key, p.surface_a, p.surface_b, p.condition, p.surface_finish, p.load)
        both.setdefault(key, {}).setdefault(p.state, []).append(p)
    ratios = [_mid(d["kinetic"][0]) / _mid(d["static"][0]) for d in both.values()
              if len(d.get("kinetic", ())) == 1 and len(d.get("static", ())) == 1]
    if len(ratios) >= SPREAD_MIN_PAIRS:
        logs = [math.log(r) for r in ratios]
        k = statistics.median(ratios)
        k_sd = (_quantile(logs, 0.5 + SPREAD_QUANTILE / 2) - _quantile(logs, 0.5 - SPREAD_QUANTILE / 2)) / 2
    else:
        k, k_sd = FALLBACK_KINETIC_OVER_STATIC, FALLBACK_RATIO_LOG_SD

    gaps = {}   # (state, kind) -> list of |ln ratio|

    def add(state, kind, gap):
        gaps.setdefault((state, kind), []).append(gap)
        gaps.setdefault(("both", kind), []).append(gap)

    for state in ("kinetic", "static"):
        in_state = [p for p in rows if p.state == state]
        # Two rows for the same pair of materials.
        by_pair = {}
        for p in in_state:
            if p.material_a and p.material_b:
                by_pair.setdefault(frozenset((p.material_a, p.material_b)), []).append(p)
        for same in by_pair.values():
            for i, a in enumerate(same):
                for b in same[i + 1:]:
                    add(state, "pair", _log_gap(a, b))
        # Same material, two different counter-surfaces.
        for name in materials:
            mine = [(p, p.material_b if p.material_a == name else p.material_a)
                    for p in in_state if name in (p.material_a, p.material_b)]
            mine = [(p, other) for p, other in mine if other]
            for i, (a, other_a) in enumerate(mine):
                for b, other_b in mine[i + 1:]:
                    if other_a == other_b:
                        continue
                    gap = _log_gap(a, b)
                    add(state, "any", gap)
                    same_class = materials[other_a].surface_class == materials[other_b].surface_class
                    add(state, "same_class" if same_class else "cross_class", gap)

    d = {key: (_quantile(v, SPREAD_QUANTILE), len(v)) for key, v in gaps.items()}

    # Between two members of one family: their sourced midpoints per state.
    fam = {}
    for state in ("kinetic", "static"):
        for f in families.values():
            mids = []
            for name in f.members:
                m = materials[name]
                low, high = m.friction_range(state)
                if low is not None and not m.friction_as:
                    mids.append((low + high) / 2)
            for i, a in enumerate(mids):
                for b in mids[i + 1:]:
                    gap = abs(math.log(a / b))
                    fam.setdefault(state, []).append(gap)
                    fam.setdefault("both", []).append(gap)
    family_d = {key: (_quantile(v, SPREAD_QUANTILE), len(v)) for key, v in fam.items()}
    return Spread(kinetic_over_static=k, ratio_log_sd=k_sd, n_ratio=len(ratios),
                  d=d, family_d=family_d)


@dataclass(frozen=True)
class MaterialTable:
    """Everything read from the data files, already checked."""

    materials: dict[str, Material]   # canonical name -> row
    pairs: tuple[FrictionPair, ...]
    sources: dict[str, Source]       # key -> source
    index: dict[str, str]            # normalised name or alias -> canonical name
    families: dict[str, Family]      # family name -> family
    spread: Spread | None = None     # the table's own disagreement, measured at load
    rules: LookupRules = LookupRules()

    def counter_of(self, pair, material_name):
        """The counter-surface of a pair row, seen from one material.

        Returns the table entry on the OTHER side of the row, or "" when the
        source does not name it. A row can apply to a material without naming
        it (an oak row applies to "wood"), so "this material's side" is the
        side that is the material or shares its family.
        """
        m = self.lookup(material_name)
        key = m.friction_as or m.name
        fam = self.family_of(key)

        def mine(side):
            return bool(side) and (side == key or (fam is not None and side in fam.members))

        a, b = pair.material_a, pair.material_b
        if mine(a):
            return b
        if mine(b):
            return a
        return ""

    def class_of(self, material_name):
        """The surface class of an entry ("" if the name is empty or unknown)."""
        m = self.lookup(material_name) if material_name else None
        return m.surface_class if m else ""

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


def says_wet(text):
    """Does a name or short description say the surface is wet? ("wet oak")"""
    return isinstance(text, str) and bool(_WET_RE.search(normalise(text)))


def _without_wet(name):
    """"wet oak" -> "oak"."""
    return normalise(_WET_RE.sub(" ", normalise(name)))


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
_CLASS_COLS = ["category", "surface_class", "reason"]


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


def _load_classes(path):
    """category -> surface class, from surface_classes.csv."""
    classes = {}
    for line, row in _read_csv(path, _CLASS_COLS):
        where = f"{path.name} line {line}"
        if not row["category"] or not row["reason"]:
            raise MaterialTableError(f"{where}: category & reason are required")
        if row["category"] in classes:
            raise MaterialTableError(f"{where}: duplicate category {row['category']!r}")
        if row["surface_class"] not in SURFACE_CLASSES:
            raise MaterialTableError(
                f"{where}: surface_class must be one of {SURFACE_CLASSES}, got {row['surface_class']!r}")
        classes[row["category"]] = row["surface_class"]
    return classes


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
      - every family member exists & sits in one family only;
      - every material category has a surface class in surface_classes.csv.

    After the checks the table measures its own disagreement (`measure_spread`),
    which the friction lookup uses as a floor on its std.
    """
    data_dir = Path(data_dir)
    classes = _load_classes(data_dir / "surface_classes.csv")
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
        if row["category"] not in classes:
            raise MaterialTableError(
                f"{where}: category {row['category']!r} has no row in surface_classes.csv")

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
            friction_static_high=ranges["friction_static"][1],
            surface_class=classes[row["category"]])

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
                         index=index, families=families,
                         spread=measure_spread(materials, pairs, families))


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


def default_friction(table=None, why="material not given", state="kinetic", condition="dry"):
    """The wide friction fallback used when nothing better is available.

    Built from the table's sourced dry ranges: each material contributes the
    range a lookup in that state would use for it (that state's range, else
    its combined range).

    For a wet or lubricated contact the middle is still the dry one, since no
    source gives a correction, but the std must not be: the largest
    disagreement the table measures between its own rows (counter-surfaces of
    different kinds) is added to it as one more independent error, & the note
    says so. The table has too few wet-&-dry pairs to measure that gap itself.
    """
    _check_condition(condition)
    table = table or default_table()
    rows = table.friction_ranges(state)
    mids = [(low + high) / 2 for low, high in rows]
    envelope = (min(low for low, _ in rows), max(high for _, high in rows))
    est = _default(mids, envelope, FRICTION_UNITS, f"{why}; state asked for: {state}")
    if condition == "dry":
        return est
    rel = table.spread.value(state, "cross_class")[0] if table.spread else FALLBACK_D
    return replace(est, std=math.hypot(est.std, rel * est.mean), note=(
        f"{est.note}; {condition.upper()} CONTACT, DRY NUMBERS: no {condition} data, so this is "
        f"the dry default with its std widened by {rel:.0%} of the mean"))


def default_density(table=None, why="material not given"):
    """The wide density fallback used when a material can't be looked up."""
    table = table or default_table()
    mids = [(m.density_low + m.density_high) / 2
            for m in table.materials.values() if m.has_density]
    return _default(mids, table.density_range(), DENSITY_UNITS, why)


_STATE_LABEL = {"kinetic": "kinetic", "static": "static",
                "combined": "combined (static, kinetic & unspecified rows)"}


_MATCH_TEXT = {
    "pair": "rows for this exact pair",
    "same_class": "rows against other {cls} surfaces (no row for this exact pair)",
    "cross_class": "no row against a {cls} surface, so rows against other kinds of surface are used & the std is widened",
    "any": "counter-surface not known, so every row is used",
}


def _interval(p, state, k, convert):
    """A row's range, expressed in the friction state that was asked for.

    Static friction is higher than kinetic. k is the table's own median
    kinetic / static ratio. A row that does not say which it is could be
    either, so it is stretched to cover both readings.
    """
    if state == "combined" or p.state == state or not convert:
        return p.low, p.high
    if state == "kinetic":
        return (p.low * k, p.high * k) if p.state == "static" else (p.low * k, p.high)
    return (p.low / k, p.high / k) if p.state == "kinetic" else (p.low, p.high / k)


def _n_situations(table, rows, material, match):
    """How many separate situations the rows cover: rows for an exact pair,
    else distinct counter-surfaces (an unnamed one counts once per source)."""
    if match == "pair":
        return len(rows)
    return len({table.counter_of(p, material) or ("?", p.source.key) for p in rows})


def _floor_rel(table, rows, material, state, match, converted, derived=False):
    """The smallest relative std an answer built from these rows may have."""
    rules = table.rules
    if not rules.spread_floor or table.spread is None:
        return FRICTION_MIN_REL_STD, "flat 20% floor"
    kind = match if rules.surface_classes or match == "pair" else "any"
    d, where = table.spread.value(state, kind)
    n = _n_situations(table, rows, material, match)
    floor = d / math.sqrt(2) * math.sqrt(1 + 1 / n)
    parts = [f"{d:.2f}/sqrt2 x sqrt(1+1/{n}) from the table's own {where}"]
    if converted and rules.convert_state:
        floor = math.hypot(floor, table.spread.ratio_log_sd)
        parts.append(f"state conversion {table.spread.ratio_log_sd:.2f}")
    if derived:
        fam = table.spread.family(state) / math.sqrt(2)
        floor = math.hypot(floor, fam)
        parts.append(f"family members differ {fam:.2f}")
    return floor, "; ".join(parts)


def _by_counter_class(table, rows, material, against):
    """Pick the rows to use given the counter-surface asked about (rule R3).

    Returns (rows, match). With a known counter-surface: the rows against
    surfaces of its class if there are any ("same_class"), else every row
    ("cross_class"). With none: every row ("any").
    """
    if against is None:
        return rows, "any"
    if not table.rules.surface_classes:
        return rows, "any"
    cls = table.class_of(against)
    same = tuple(p for p in rows if table.class_of(table.counter_of(p, material)) == cls)
    if same:
        return same, "same_class"
    return rows, "cross_class"


def _candidates(table, m, a, state, condition):
    """Every way the table could answer, as (rows, tier, match, converted)."""
    against = a.name if a else None
    out = []

    def split(rows):
        """(rows in the asked state, rows of any other state)."""
        if state == "combined":
            return tuple(rows), ()
        return (tuple(p for p in rows if p.state == state),
                tuple(p for p in rows if p.state != state))

    if a is not None:
        hit, other = split(table.exact_pairs(m.name, a.name, "combined", condition))
        if hit:
            out.append((hit, 1, "pair", False))
        elif other and table.rules.convert_state:
            # Only offered when it can be converted: a static value for the
            # right pair is not a kinetic answer as it stands.
            out.append((other, 1, "pair", True))
    hit, other = split(table.pairs_for(m.name, "combined", condition))
    if hit:
        rows, match = _by_counter_class(table, hit, m.name, against)
        out.append((rows, 3 if state == "combined" else 2, match, False))
    elif other:
        rows, match = _by_counter_class(table, other, m.name, against)
        out.append((rows, 3, match, True))
    return out


def _answer(table, rows, m, a, state, condition, tier, match, converted, note,
            family=None, members=()):
    """Turn the chosen rows into a FrictionResult (tiers 1 to 4)."""
    spread, rules = table.spread, table.rules
    k = spread.kinetic_over_static if spread else FALLBACK_KINETIC_OVER_STATIC
    spans = [_interval(p, state, k, rules.convert_state) for p in rows]
    low, high = min(lo for lo, _ in spans), max(hi for _, hi in spans)
    ev = summarise(rows)
    if family is not None:
        ev = replace(ev, grade="D")
    floor, floor_why = _floor_rel(table, rows, m.name, state, match, converted,
                                  derived=family is not None)
    mean = (low + high) / 2
    std = max((high - low) / (2 * RANGE_Z), floor * mean)
    if rules.grade_factor:
        std *= GRADE_STD_FACTOR[ev.grade]

    states = {p.state for p in rows}
    state_used = states.pop() if len(states) == 1 else "combined"
    what = f"{m.name} against {a.name}" if (a and match == "pair") else m.name
    cls = table.class_of(a.name) if a else ""
    text = [f"tier {tier} of 5 ({TIER_NAMES[tier]}): "]
    if family is not None:
        text.append(
            f"DERIVED, not sourced. No friction source for {m.name}; this uses the sourced "
            f"members of family '{family.name}' ({', '.join(members)}). Why they are grouped: "
            f"{family.justification} ")
    text.append(f"{_STATE_LABEL[state]} friction of {what}, {condition}, {low:.3g} to {high:.3g} "
                f"from {ev.n_rows} pair row{'s' if ev.n_rows != 1 else ''}")
    if converted and rules.convert_state:
        text.append(
            f"; CONVERTED: no {state} row, so {state_used if state_used != 'combined' else 'static, kinetic & unspecified'} "
            f"rows (published {ev.low:g} to {ev.high:g}) were scaled by the table's kinetic/static "
            f"ratio {k:.2f}")
    elif converted:
        text.append(f"; no {state} row, so rows of another state are used as they are")
    text.append("; " + _MATCH_TEXT[match].format(cls=cls.replace("_", " ")))
    text.append(
        f"; grade {ev.grade}, {ev.n_independent} independent source"
        f"{'s' if ev.n_independent != 1 else ''} [{_groups_text(ev)}]")
    if ev.n_independent > 1:
        text.append(f", their midpoints {ev.spread:.2f} apart")
    text.append(f"; std is at least {floor:.0%} of the mean ({floor_why})")
    if note:
        text.append("; " + note)
    estimate = ParamEstimate(
        mean=mean, std=std, units=FRICTION_UNITS,
        # "similar_material" is the shared format's source value for a number
        # derived from similar materials; the reference then points at the
        # MEMBERS' sources, since nothing was published for this material.
        source="similar_material" if family is not None else "material_table",
        reference=_urls(ev.sources), note="".join(text))
    return FrictionResult(
        estimate=estimate, tier=tier, material=m.name, against=a.name if a else None,
        state_asked=state, state_used=state_used, condition=condition,
        low=low, high=high, grade=ev.grade, evidence=ev, pairs=tuple(rows),
        family=family.name if family else "", members=tuple(members), note=note,
        match=match, converted=converted, floor_rel=floor)


def friction_lookup(material_name, against=None, state="kinetic", condition="dry", table=None):
    """Friction for a material in a context, with the full explanation.

    material_name  the object's material ("cast iron", "PP")
    against        the surface it rests on, if known ("oak"); None = unknown
    state          "kinetic" (default: a pushed object is sliding), "static"
                   (to start it moving) or "combined" (every row)
    condition      "dry" (default), "lubricated" or "wet". A name that says
                   it is wet ("wet oak") is looked up as "oak", wet.

    The tiers, from most to least specific:
      1  exact pair      rows for exactly material vs `against`
      2  this state      the material's rows in the asked state, against other
                         counter-surfaces
      3  another state   the material's rows of another state, converted with
                         the table's own kinetic/static ratio (or, for
                         state="combined", every row as published)
      4  family-derived  the rows of similar materials (families.csv), graded
                         D, source "similar_material"
      5  default         a wide value built from the whole table

    Which of tiers 1 to 3 answers is not fixed. Each candidate has a floor on
    its std that says how far its rows are from the question (another
    counter-surface, another state; see SPREAD_KINDS), & the candidate with
    the smallest floor wins. So a static row for the exact pair, converted,
    can beat kinetic rows against unrelated surfaces, & the reverse.

    When `against` is given but has no exact row, the rows against surfaces
    of its class (hard, fibrous, rubbery, ...) are used if there are any;
    otherwise all rows, with a wider floor.

    Friction belongs to the pair, so swapping material & counter-surface gives
    the same number (tracker item B37). With no exact row, BOTH materials'
    own answers are found as above & mixed (see `_mix_sides`). One asymmetry
    is intended: when the table has no friction for `material_name` itself
    (an unknown name, cork), the answer is the wide default even if `against`
    has rows. Judging a pair by its support surface alone is a separate,
    unproven rule that a caller must ask for (R4 in physest/surface/friction.py).

    Tiers 4 & 5 hold dry data only. A lubricated or wet lookup that finds no
    row of its own, on either side, therefore goes straight to tier 5: the dry
    default, widened & labelled (see `default_friction`).

    Returns a FrictionResult. Its `estimate` is the ParamEstimate to pass on;
    the note of that estimate says the tier, what the rows were, whether they
    were converted & what the floor was, & its reference lists the source
    URLs.
    """
    table = table or default_table()
    _check_state(state)
    _check_condition(condition)
    m = table.lookup(material_name)
    a = table.lookup(against) if against is not None else None
    if condition != "lubricated":
        if m is None and says_wet(material_name):
            condition, m = "wet", table.lookup(_without_wet(material_name))
        if a is None and says_wet(against):
            condition, a = "wet", table.lookup(_without_wet(against))
    note = "" if against is None or a is not None else f"counter-surface {against!r} is not in the table"

    def default(why):
        why = f"{why}; {note}" if note else why
        return FrictionResult(
            estimate=default_friction(table, why=why, state=state, condition=condition), tier=5,
            material=m.name if m else None, against=a.name if a else None,
            state_asked=state, state_used=state, condition=condition,
            low=None, high=None, grade=None, evidence=None, pairs=(), note=note)

    if m is None:
        return default(f"unknown material {material_name!r}")

    mine = _one_side(table, m, a, state, condition, note)
    if a is None or not table.rules.both_sides or (mine and mine.match == "pair"):
        return mine or default(
            f"no sourced friction for {m.name!r} & no family member to derive it from")
    theirs = _one_side(table, a, m, state, condition, note)
    if mine is None:
        # A material with dry data but no wet row can use the other side's wet
        # rows. One with no friction data at all gets the default (docstring).
        if theirs is None or condition == "dry" or _one_side(table, m, a, state, "dry", "") is None:
            return default(f"no sourced friction for {m.name!r} & no family member to derive it from")
        return replace(theirs, material=m.name, against=a.name)
    if theirs is None:
        return mine
    if theirs.match == "pair":
        return replace(theirs, material=m.name, against=a.name)
    return _mix_sides(mine, theirs)


def _mix_sides(mine, theirs):
    """One answer for a pair from the two materials' own answers.

    Rows of either material are evidence about the pair, so neither is
    preferred for being asked first. Each side is weighted by 1 / floor^2: the
    floor is the table's own measure of how far those rows are from the
    question, & inverse variance is the usual weight for that. The mean & std
    are those of the mix (the law of total variance, as in
    physest/surface/friction.py), so the std also covers how far apart the two
    sides are. No constant is added.

    The labels (tier, match, grade, source) are the weaker side's, so a mix
    never claims more than its worse half.
    """
    # Sorted, so both ways round give the same sums & the same text.
    sides = sorted((mine, theirs), key=lambda r: r.material)
    ests = [r.estimate for r in sides]
    if (sides[0].pairs == sides[1].pairs and ests[0].mean == ests[1].mean
            and ests[0].std == ests[1].std):
        return mine            # the same rows seen twice (pine & walnut borrow the same ones)
    weights = [1 / r.floor_rel ** 2 for r in sides]
    weights = [w / sum(weights) for w in weights]
    mean = sum(w * e.mean for w, e in zip(weights, ests))
    second = sum(w * (e.std ** 2 + e.mean ** 2) for w, e in zip(weights, ests))
    weak = max(sides, key=lambda r: (r.tier, r.floor_rel))
    rows = tuple(dict.fromkeys(p for r in sides for p in r.pairs))
    grade = max(r.grade for r in sides)
    states = {r.state_used for r in sides}
    note = sides[0].note
    parts = "; ".join(f"{r.material}'s own rows {e.mean:.3f} ± {e.std:.3f} (weight {w:.2f})"
                      for r, w, e in zip(sides, weights, ests))
    text = (f"tier {weak.tier} of 5 ({TIER_NAMES[weak.tier]}): {mine.state_asked} friction of "
            f"{sides[0].material} & {sides[1].material}, {mine.condition}, mixed from both "
            f"materials' rows, the same whichever is on top: {parts}; {note}. "
            + " ".join(f"[{r.material}: {e.note}]" for r, e in zip(sides, ests)))
    return FrictionResult(
        estimate=ParamEstimate(
            mean=mean, std=math.sqrt(max(0.0, second - mean ** 2)), units=FRICTION_UNITS,
            source=weak.estimate.source, reference=_urls({p.source.key: p.source for p in rows}.values()),
            note=text),
        tier=weak.tier, material=mine.material, against=mine.against,
        state_asked=mine.state_asked,
        state_used=states.pop() if len(states) == 1 else "combined", condition=mine.condition,
        low=min(r.low for r in sides), high=max(r.high for r in sides), grade=grade,
        evidence=replace(summarise(rows), grade=grade), pairs=rows,
        family=weak.family, members=weak.members, note=note, match=weak.match,
        converted=any(r.converted for r in sides), floor_rel=min(r.floor_rel for r in sides))


def _one_side(table, m, a, state, condition, note):
    """Tiers 1 to 4 for material `m`, from the pair's rows or m's own rows
    only. None when there are none."""
    candidates = _candidates(table, m, a, state, condition)
    if candidates:
        # The candidate whose rows are nearest the question: smallest floor.
        # min() keeps the first of equals, & candidates come most specific first.
        def floor_of(c):
            rows, _tier, match, converted = c
            return _floor_rel(table, rows, m.name, state, match, converted)[0]

        rows, tier, match, converted = min(candidates, key=floor_of)
        if a is not None and match != "pair":
            first, second = sorted((m.name, a.name)) if table.rules.both_sides else (m.name, a.name)
            miss = f"no {condition} row for {first} against {second}"
            note = f"{note}; {miss}" if note else miss
        return _answer(table, rows, m, a, state, condition, tier, match, converted, note)

    # Tier 4: similar materials. Dry only.
    if condition == "dry":
        return _family_result(table, m, a, state, note)
    return None


def _family_result(table, m, a, state, note):
    """Tier 4: the rows of the family's sourced members, graded D."""
    family = table.family_of(m.name)
    if family is None:
        return None
    others = [name for name in family.members if name != m.name]
    by_member = {name: table.pairs_for(name, "combined") for name in others}
    by_member = {name: rows for name, rows in by_member.items() if rows}
    if not by_member:
        return None
    # A row can feed two members (a wood row feeds oak & pine): count it once.
    rows = tuple(dict.fromkeys(p for member_rows in by_member.values() for p in member_rows))
    # Prefer the members' rows in the asked state; else convert the others.
    hit = tuple(p for p in rows if state == "combined" or p.state == state)
    converted = not hit
    rows = hit or rows
    members = tuple(n for n, member_rows in by_member.items() if set(member_rows) & set(rows))
    # Counter-surfaces are judged from the first member's side of each row.
    against = a.name if a else None
    picked, match = _by_counter_class(table, rows, members[0], against)
    return _answer(table, picked, m, a, state, "dry", 4, match, converted, note,
                   family=family, members=members)


def friction_estimate(material_name, against=None, state="kinetic", condition="dry", table=None):
    """Friction for a material in a context, as a ParamEstimate.

    The same lookup as friction_lookup (read its docstring for the tiers),
    returning only the estimate. By default: kinetic, dry, counter-surface
    unknown. The estimate's note starts with the tier used, e.g.
        "tier 2 of 5 (this material in this state, other counter-surfaces):
         kinetic friction of cast_iron, dry, 0.15 to 0.56 from 6 pair rows;
         counter-surface not known, so every row is used; grade C,
         1 independent source [...]; std is at least 44% of the mean (...)"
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
