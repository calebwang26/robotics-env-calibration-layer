"""Hardness of a material on the Shore A & Shore D durometer scales, with sources.

A durometer is a spring-loaded pin. Press it on a surface & it reads how far
the pin was pushed back in, from 0 (pin fully out: the material gave way) to
100 (pin pushed flush: no dent at all). Two scales matter here:

    Shore A   a blunt pin & a soft spring, for rubbers & soft plastics
    Shore D   a sharp pin & a stiff spring, for hard plastics

They are different instruments, not two units for one quantity: the same
numbers mean different things, the two scales overlap only in the middle, &
turning one into the other is a rule of thumb from suppliers' charts. Both
stop being informative near their ends. So this module keeps them apart
(two parameters, `shore_a` & `shore_d`) & labels every converted value.

    from physest.materials import hardness_estimate, hardness_lookup

    hardness_estimate("rubber")                  # Shore A (the scale rubber is sold by)
    hardness_estimate("polypropylene", "shore_d")
    hardness_estimate("rubber", "shore_d")       # CONVERTED from Shore A, wider
    hardness_estimate("steel", "shore_d")        # a BOUND: steel has no Shore value
    hardness_estimate("category:plastic", "shore_d")   # some hard plastic, kind unknown
    r = hardness_lookup("silicone", "shore_a")   # tier, rows, grade, note

Where an answer comes from (the "tier"), most specific first:

    1  published values for this material on the asked scale
    2  published values on the OTHER scale, converted with the suppliers'
       comparison charts in hardness_scales.csv, labelled CONVERTED
    3  a BOUND, for a dense rigid material (metal, glass, stone, ceramic,
       concrete, brick) that is stiffer than everything with a published
       value on this scale. Nobody publishes Shore hardness for steel,
       because the pin does not go in. The reading must lie between the
       hardest published value & the top of the scale. The stiffness comes
       from stiffness.csv.
    4  similar materials (its family), labelled DERIVED
    5  every material of its category, labelled DERIVED
    6  the whole scale, 0 to 100 (nothing is known)

How wide each answer is: see `mechanics.py`. The floor on the std is the
table's own disagreement between independent sources, in Shore points.

Data: hardness.csv (published values, also on other hardness scales, which
are recorded & not used), hardness_scales.csv (paired Shore A / Shore D
points printed by comparison charts), mechanics_sources.csv.
"""

import math
from dataclasses import dataclass, replace

from estimates import ParamEstimate
from physest.materials import mechanics, stiffness
from physest.materials.mechanics import Answer, PropertyRow, PropertyTable, Scale
from physest.materials.table import (DATA_DIR, RANGE_Z, MaterialTableError, _quantile, _read_csv,
                                     default_table)

HARDNESS_FILE = "hardness.csv"
SCALES_FILE = "hardness_scales.csv"
SHORE_SCALES = ("shore_a", "shore_d")
_OTHER = {"shore_a": "shore_d", "shore_d": "shore_a"}
_LABEL = {"shore_a": "Shore A", "shore_d": "Shore D"}

# Other hardness scales a source may give. They are kept in hardness.csv as
# a record (each measures something different & none converts cleanly to
# Shore), & no lookup uses them.
RECORDED_ONLY = ("shore_oo", "shore_o", "shore_c", "asker_c", "rockwell_r", "rockwell_m",
                 "rockwell_e", "rockwell_b", "rockwell_c", "brinell_hb", "vickers_hv", "mohs",
                 "janka_n", "janka_lbf", "barcol", "irhd")
UNITS = {s: {s: 1.0} for s in SHORE_SCALES + RECORDED_ONLY}
RANGES = {"shore_a": (0.0, 100.0), "shore_d": (0.0, 100.0)}

# fallback_d = 5 Shore points: used only when the table cannot measure its
# own disagreement. A plain choice.
SHORE_SCALE = Scale("linear", log=False, fallback_d=5.0, lower=0.0, upper=100.0)
# Scatter added to a converted value when it cannot be measured (too few
# materials with both scales published, & fewer than two charts).
FALLBACK_CONVERSION_SD = 5.0
CONVERSION_MIN_POINTS = 5

TIER_NAMES = {
    1: "this material, this scale",
    2: "this material, converted from the other Shore scale",
    3: "bound: stiffer than everything with a published value",
    4: "similar materials (family)",
    5: "every material of its category",
    6: "default",
}
_SCALE_COLS = ["chart", "shore_a", "shore_d", "source", "source_says"]


@dataclass(frozen=True)
class Chart:
    """One published Shore A / Shore D comparison chart: paired points."""

    name: str
    points: tuple[tuple[float, float], ...]   # (shore_a, shore_d), sorted by shore_a
    source: object

    def convert(self, value, to):
        """Read `value` across the chart by straight lines between its printed
        points. Returns None outside the chart: a chart is never extended."""
        i, j = (0, 1) if to == "shore_d" else (1, 0)
        pts = sorted((p[i], p[j]) for p in self.points)
        if value < pts[0][0] or value > pts[-1][0]:
            return None
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= value <= x1:
                return y0 if x1 == x0 else y0 + (y1 - y0) * (value - x0) / (x1 - x0)
        return pts[-1][1]

    def span(self, scale):
        k = 0 if scale == "shore_a" else 1
        return min(p[k] for p in self.points), max(p[k] for p in self.points)


def load_charts(sources, data_dir=DATA_DIR):
    by = {}
    for line, r in _read_csv(data_dir / SCALES_FILE, _SCALE_COLS):
        where = f"{SCALES_FILE} line {line}"
        if r["source"] not in sources:
            raise MaterialTableError(f"{where}: unknown source key {r['source']!r}")
        if not r["chart"] or not r["source_says"]:
            raise MaterialTableError(f"{where}: chart & source_says are required")
        try:
            a, d = float(r["shore_a"]), float(r["shore_d"])
        except ValueError:
            raise MaterialTableError(f"{where}: shore_a & shore_d must be numbers") from None
        if not (0 <= a <= 100 and 0 <= d <= 100):
            raise MaterialTableError(f"{where}: Shore values lie between 0 & 100")
        by.setdefault(r["chart"], (sources[r["source"]], []))[1].append((a, d))
    charts = []
    for name, (src, pts) in by.items():
        pts = sorted(pts)
        if len(pts) < 2:
            raise MaterialTableError(f"{SCALES_FILE}: chart {name!r} needs at least two points")
        if any(b[1] < a[1] for a, b in zip(pts, pts[1:])):
            raise MaterialTableError(f"{SCALES_FILE}: chart {name!r}: Shore D must rise with Shore A")
        charts.append(Chart(name, tuple(pts), src))
    return tuple(charts)


@dataclass(frozen=True)
class HardnessTables:
    """Everything the hardness lookups need."""

    by_scale: dict              # {"shore_a": PropertyTable, "shore_d": PropertyTable}
    charts: tuple
    all_rows: tuple             # every row of hardness.csv, used or not
    conversion_sd: float        # scatter of a converted value, Shore points
    conversion_sd_from: str     # how that number was obtained
    stiffness: object           # the youngs_modulus PropertyTable (for tier 3)
    table: object


def _across(chart, value, to):
    """(low, high) on scale `to` for one value on the other scale, by one chart.

    Inside the chart: its straight-line reading, as a point. Beyond the
    chart's hard end the other scale has run out of room, so the answer is
    "between the chart's last point & 100"; beyond its soft end, "between 0
    & the chart's first point". A chart is never extended as a line.
    """
    got = chart.convert(value, to)
    if got is not None:
        return got, got
    f_lo, f_hi = chart.span(_OTHER[to])
    t_lo, t_hi = chart.span(to)
    return (t_hi, 100.0) if value > f_hi else (0.0, t_lo)


def convert_range(charts, low, high, to):
    """(low, high, charts used) on scale `to`, or None when there is no chart.

    Each chart gives its own answer; the result is the envelope over the
    charts, so charts that disagree widen the range.
    """
    if not charts:
        return None
    los = [_across(c, low, to)[0] for c in charts]
    his = [_across(c, high, to)[1] for c in charts]
    return min(los), max(his), tuple(charts)


def _measure_conversion(by_scale, charts):
    """How far a chart-converted value lands from a published one.

    For every material with published values on BOTH scales: convert its
    Shore A centre to Shore D with the charts & compare with its published
    Shore D centre. Also, where two charts cover the same Shore A point, how
    far apart their Shore D answers are. The 68th percentile of all those
    gaps is the scatter added to a converted value.
    """
    gaps = []
    a_t, d_t = by_scale["shore_a"], by_scale["shore_d"]
    both = [n for n in a_t.materials_with_rows() if d_t.rows_for(n)]
    for n in both:
        ca, cd = a_t.centre_of(a_t.rows_for(n)), d_t.centre_of(d_t.rows_for(n))
        got = convert_range(charts, ca, ca, "shore_d")
        if got:
            gaps.append(abs((got[0] + got[1]) / 2 - cd))
    for i, c in enumerate(charts):
        for other in charts[i + 1:]:
            for a, d in c.points:
                d2 = other.convert(a, "shore_d")
                if d2 is not None:
                    gaps.append(abs(d - d2))
    if len(gaps) >= CONVERSION_MIN_POINTS:
        return _quantile(gaps, mechanics.SPREAD_QUANTILE), (
            f"measured: 68th percentile of {len(gaps)} gaps between charts & between a "
            f"converted & a published value ({len(both)} materials have both scales)")
    return FALLBACK_CONVERSION_SD, f"fallback constant (only {len(gaps)} gaps to measure from)"


_cache = {}


def load(data_dir=DATA_DIR, table=None, stiffness_tables=None):
    table = table or default_table()
    sources = mechanics.load_sources(data_dir)
    rows = mechanics.load_rows(HARDNESS_FILE, UNITS, sources, table, data_dir, RANGES)
    by_scale = {s: PropertyTable.build(s, SHORE_SCALE, rows, table, _LABEL[s]) for s in SHORE_SCALES}
    charts = load_charts(sources, data_dir)
    sd, how = _measure_conversion(by_scale, charts)
    st = (stiffness_tables or stiffness.load(data_dir, table))["youngs_modulus"]
    return HardnessTables(by_scale, charts, rows, sd, how, st, table)


def default_tables():
    if "t" not in _cache:
        _cache["t"] = load()
    return _cache["t"]


def default_scale(material_name, tables=None):
    """The scale to use when none is asked for: Shore A for rubbery & foam
    materials, Shore D for everything else. (A category decision, not data.)"""
    t = tables or default_tables()
    if isinstance(material_name, str) and material_name.startswith("category:"):
        cat = material_name.split(":", 1)[1].strip()
    else:
        m = t.table.lookup(material_name) if isinstance(material_name, str) else None
        cat = m.category if m else ""
    return "shore_a" if cat in ("elastomer", "foam", "leather", "fabric") else "shore_d"


def _retier(a, tier):
    name = TIER_NAMES[tier]
    old = a.tier_name
    note = name + a.note[len(old):] if a.note.startswith(old) else a.note
    return replace(a, tier=tier, tier_name=name, note=note)


def _converted(t, scale, asked, m):
    """Tier 2: this material's rows on the other scale, read across the charts."""
    other = t.by_scale[_OTHER[scale]]
    rows = other.rows_for(m.name)
    if not rows or not t.charts:
        return None
    low, high = min(r.low for r in rows), max(r.high for r in rows)
    got = convert_range(t.charts, low, high, scale)
    if got is None:
        return None
    c_low, c_high, used = got
    pt = t.by_scale[scale]
    ev = mechanics.summarise(rows)
    base, d, where = pt._floor(pt.spread_class(m.name), ev.n_independent)
    floor = math.hypot(base, t.conversion_sd)
    mean = (c_low + c_high) / 2
    std = max((c_high - c_low) / (2 * RANGE_Z), floor)
    groups = "; ".join(f"{g} {lo:.3g}-{hi:.3g}" for g, lo, hi, _ in ev.by_group)
    note = (f"{TIER_NAMES[2]}: {scale} of {m.name}, CONVERTED: no published {_LABEL[scale]} "
            f"value, so its published {_LABEL[_OTHER[scale]]} {low:.3g} to {high:.3g} was read "
            f"across {len(used)} comparison chart{'s' if len(used) != 1 else ''} "
            f"({', '.join(c.name for c in used)}) giving {c_low:.3g} to {c_high:.3g} "
            f"{_LABEL[scale]}; the two scales are different instruments & the charts are "
            f"approximate; grade {ev.grade}, {ev.n_independent} independent "
            f"source{'s' if ev.n_independent != 1 else ''} [{groups}]; std is at least "
            f"{floor:.3g} (source disagreement {d:.3g}/sqrt2 x sqrt(1+1/{ev.n_independent}), "
            f"{where}; plus conversion scatter {t.conversion_sd:.3g}, {t.conversion_sd_from})")
    return Answer(scale, 2, TIER_NAMES[2], asked, m.name, c_low, c_high, mean, mean, std, floor,
                  ev.grade, tuple(rows), ev, (), True, note)


def _bound(t, scale, asked, m):
    """Tier 3: a material stiffer than everything with a published value on
    this scale reads between the hardest published value & 100.

    Why this is fair: a stiffer material dents less under the same pin &
    spring, & the scale's top (100) is "no dent". Why it is only a bound: the
    argument is about elastic denting. A brittle or porous surface (brick,
    concrete) can crumble under the pin & read lower.
    """
    pt, st = t.by_scale[scale], t.stiffness
    mine = st.rows_for(m.name)
    # Only for dense, rigid, same-in-every-direction solids. Wood is stiff
    # along the grain but the pin presses across it, so one modulus does not
    # say how it dents; it is left to the other tiers, & left out of the
    # comparison set for the same reason.
    if not mine or pt.spread_class(m.name) != "rigid":
        return None
    have = [n for n in pt.materials_with_rows()
            if st.rows_for(n) and pt.spread_class(n) != "wood"]
    if not have:
        return None
    stiffest = max(have, key=lambda n: max(r.high for r in st.rows_for(n)))
    e_max = max(r.high for r in st.rows_for(stiffest))
    e_mine = min(r.low for r in mine)
    if e_mine <= e_max:
        return None
    hardest = max(have, key=lambda n: max(r.high for r in pt.rows_for(n)))
    h_top = max(r.high for r in pt.rows_for(hardest))
    base, d, where = pt._floor(pt.spread_class(hardest), 1)
    mean = (h_top + 100.0) / 2
    std = max((100.0 - h_top) / (2 * RANGE_Z), base)
    ev = mechanics.summarise(mine)
    note = (f"{TIER_NAMES[3]}: {scale} of {m.name}, a BOUND, not a published value: nobody "
            f"publishes {_LABEL[scale]} for {m.name}. Its Young's modulus (at least "
            f"{e_mine:.3g} Pa) is above that of every material with a published {_LABEL[scale]} "
            f"value (the stiffest is {stiffest}, up to {e_max:.3g} Pa), so the pin dents it less "
            f"than any of them: the reading lies between the hardest published value "
            f"({h_top:.3g}, {hardest}) & 100, the top of the scale (no dent). A crumbly or "
            f"porous surface can read lower; std is at least {base:.3g} "
            f"(source disagreement {d:.3g}/sqrt2 x sqrt2, {where})")
    return Answer(scale, 3, TIER_NAMES[3], asked, m.name, h_top, 100.0, mean, mean, std, base,
                  "D", tuple(mine), ev, (hardest, stiffest), True, note)


def _whole_scale(scale, asked, why, material=None):
    """Tier 6: nothing is known, so the answer is the whole scale.

    A Shore scale is a fixed 0 to 100, so "no idea" has an exact meaning:
    anywhere on it. Read as a 95% range that is 50 +- 25.5. (The general
    default in mechanics.py, the spread of the materials that have a
    published value, is not used here: only four soft materials have Shore A
    values, & their spread would claim far more than is known.)
    """
    std = 100.0 / (2 * RANGE_Z)
    note = (f"{TIER_NAMES[6]}: {why}; nothing is known, so this is the whole {_LABEL[scale]} "
            f"scale, 0 to 100, read as a 95% range")
    return Answer(scale, 6, TIER_NAMES[6], asked, material, 0.0, 100.0, 50.0, 50.0, std, 0.0,
                  None, (), None, (), False, note)


def hardness_lookup(material_name, scale=None, tables=None):
    """Shore hardness of a material: the full Answer (see the module docstring
    for the tiers). scale is "shore_a" or "shore_d"; None picks `default_scale`."""
    t = tables or default_tables()
    scale = scale or default_scale(material_name, t)
    if scale not in SHORE_SCALES:
        raise ValueError(f"scale must be one of {SHORE_SCALES}, got {scale!r}")
    pt = t.by_scale[scale]
    if isinstance(material_name, str) and material_name.startswith("category:"):
        category = material_name.split(":", 1)[1].strip()
        if category not in {x.category for x in t.table.materials.values()}:
            raise ValueError(f"unknown category {category!r}")
        a = pt.from_category(material_name, category)
        if a is not None:
            return _retier(a, 5)
        return _whole_scale(scale, material_name,
                            f"no '{category}' entry has a published {_LABEL[scale]} value")
    m = t.table.lookup(material_name) if isinstance(material_name, str) else None
    if m is None:
        return _whole_scale(scale, material_name, f"unknown material {material_name!r}")
    a = pt.own(material_name, m)
    if a is not None:
        return _retier(a, 1)
    a = _converted(t, scale, material_name, m) or _bound(t, scale, material_name, m)
    if a is not None:
        return a
    a = pt.from_family(material_name, m)
    if a is not None:
        return _retier(a, 4)
    a = pt.from_category(material_name, m.category, m.name)
    if a is not None:
        return _retier(a, 5)
    return _whole_scale(
        scale, material_name, f"no published or derivable {_LABEL[scale]} value for {m.name}", m.name)


def hardness_estimate(material_name, scale=None, tables=None):
    """Shore hardness as a ParamEstimate. Name it by its `units`: "shore_a"
    or "shore_d" (the two are separate parameters in the shared format).

    The mean is kept inside 0 to 100. The std is not shortened near the ends
    of the scale, so mean +- std can reach past 100: read that as "at or
    near the top of the scale".
    """
    t = tables or default_tables()
    scale = scale or default_scale(material_name, t)
    a = hardness_lookup(material_name, scale, t)
    source = "default" if a.tier == 6 else ("material_table" if a.tier == 1 else "similar_material")
    return ParamEstimate(
        mean=min(max(a.centre, 0.0), 100.0), std=a.t_std, units=scale, source=source,
        reference="; ".join(s.url for s in a.evidence.sources) if a.evidence else None,
        note=f"tier {a.tier} of 6 ({a.note})")


def recorded_rows(material_name, tables=None):
    """Every row of hardness.csv for a material, including the other hardness
    scales (Rockwell, Brinell, Mohs, Janka ...) that no lookup uses."""
    t = tables or default_tables()
    m = t.table.lookup(material_name)
    return () if m is None else tuple(r for r in t.all_rows if m.name in r.applies_to)
