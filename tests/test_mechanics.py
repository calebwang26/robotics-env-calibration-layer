"""Tests for the single-material property machinery (tracker item B22):
physest/materials/mechanics.py, stiffness.py & hardness.py.

Run with: uv run --locked python -m pytest -q tests/test_mechanics.py

These use small made-up data files written to a temporary folder, so that
every expected number can be worked out by hand & nothing here depends on
what the published tables say. The shipped data files are checked in
tests/test_stiffness_hardness_data.py. No network.
"""

import math

import pytest

from estimates import KNOWN_UNITS, ObjectEstimate, from_dict, to_dict
from physest.materials import hardness, mechanics, stiffness
from physest.materials.table import RANGE_Z, MaterialTableError

SRC_HEAD = "key,url,title,type,independence_group,what_it_is,accessed\n"
ROW_HEAD = ",".join(mechanics.ROW_COLS) + "\n"


def src(key, group=None, kind="compiled_table"):
    return f"{key},https://example.org/{key},Title {key},{kind},{group or key},a made-up source,2026-12-19\n"


def row(applies, prop, low, high, unit, source, name=None, direction="", note=""):
    return (f"{name or applies or 'thing'},{applies},{prop},{low},{high},{unit},,,{direction},,,"
            f"{source},made-up quote,{note}\n")


SOURCES = (SRC_HEAD + src("book_a") + src("book_b") + src("lab_c", kind="primary_measurement")
           + src("copy_of_a", group="book_a") + src("code_d", kind="design_standard"))

# Twelve materials with two independent sources each, so the disagreement can
# be measured (12 gaps >= SPREAD_MIN_PAIRS). Each pair differs by a factor of
# exactly e^0.2, except steel whose two books agree.
TWO_SOURCE = ("oak", "pine", "maple", "aluminum", "brass", "copper", "glass", "abs",
              "polypropylene", "polyethylene", "pvc", "acrylic")


def stiffness_files(tmp_path, extra=""):
    text = ROW_HEAD
    for i, name in enumerate(TWO_SOURCE):
        base = 1.0 + i
        text += row(name, "youngs_modulus", base, base, "GPa", "book_a")
        text += row(name, "youngs_modulus", base * math.exp(0.2), base * math.exp(0.2), "GPa", "book_b")
    text += row("steel", "youngs_modulus", 200, 200, "GPa", "book_a")
    text += row("rubber", "youngs_modulus", 1, 10, "MPa", "lab_c")
    text += row("oak", "youngs_modulus", 0.8, 0.8, "GPa", "book_a", direction="across_grain")
    text += row("rubber", "poissons_ratio", 0.49, 0.5, "dimensionless", "book_a")
    text += extra
    (tmp_path / mechanics.SOURCES_FILE).write_text(SOURCES, encoding="utf-8")
    (tmp_path / stiffness.STIFFNESS_FILE).write_text(text, encoding="utf-8")
    return tmp_path


def hardness_files(tmp_path, extra="", charts=None):
    stiffness_files(tmp_path)
    text = ROW_HEAD
    text += row("polypropylene", "shore_d", 70, 76, "shore_d", "book_a")
    text += row("polypropylene", "shore_d", 72, 80, "shore_d", "book_b")
    text += row("acrylic", "shore_d", 85, 90, "shore_d", "book_a")
    text += row("rubber", "shore_a", 40, 60, "shore_a", "lab_c")
    text += row("silicone", "shore_a", 30, 50, "shore_a", "book_a")
    text += row("acrylic", "rockwell_m", 90, 100, "rockwell_m", "book_a")
    text += extra
    (tmp_path / hardness.HARDNESS_FILE).write_text(text, encoding="utf-8")
    if charts is None:
        charts = ("chart,shore_a,shore_d,source,source_says\n"
                  "one,50,10,book_a,made-up\none,70,20,book_a,made-up\none,90,40,book_a,made-up\n")
    (tmp_path / hardness.SCALES_FILE).write_text(charts, encoding="utf-8")
    return tmp_path


# ---- Young's modulus: a log-scale quantity ------------------------------------


def test_units_are_converted_to_pascals(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    r = stiffness.stiffness_lookup("steel", tables=t)
    assert r.tier == 1 and r.low == r.high == pytest.approx(200e9)
    assert r.rows[0].published_low == 200 and r.rows[0].unit == "GPa"
    psi = stiffness.UNITS["youngs_modulus"]
    assert psi["Mpsi"] == pytest.approx(6.894757e9) and psi["ksi"] == pytest.approx(6.894757e6)


def test_centre_is_the_middle_on_a_log_scale(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    r = stiffness.stiffness_lookup("rubber", tables=t)
    # 1 MPa to 10 MPa: the log middle is sqrt(1 * 10) MPa, not 5.5 MPa.
    assert r.centre == pytest.approx(math.sqrt(10) * 1e6)
    assert r.t_mean == pytest.approx(math.log(r.centre))
    # Range read as a 95% interval, on the log scale.
    assert (math.log(10e6) - math.log(1e6)) / (2 * RANGE_Z) == pytest.approx(0.5874, abs=1e-4)
    assert r.t_std >= 0.5874 - 1e-4


def test_disagreement_is_measured_from_the_rows(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))["youngs_modulus"]
    d, where = t.spread.d_within("plastic")
    # Every two-source material differs by exactly 0.2 in ln; 12 gaps pooled.
    # Classes with fewer than SPREAD_MIN_PAIRS gaps fall back on the pool.
    assert d == pytest.approx(0.2) and "all classes" in where
    assert t.spread.within["all"][1] == len(TWO_SOURCE)
    # A copy of a source is not a second opinion: same independence group.
    t2 = stiffness.load(stiffness_files(
        tmp_path, row("steel", "youngs_modulus", 100, 100, "GPa", "copy_of_a")))["youngs_modulus"]
    assert t2.spread.within["all"][1] == len(TWO_SOURCE)
    # Nor is a design code a measurement.
    t3 = stiffness.load(stiffness_files(
        tmp_path, row("steel", "youngs_modulus", 100, 100, "GPa", "code_d")))["youngs_modulus"]
    assert t3.spread.within["all"][1] == len(TWO_SOURCE)


def test_std_floor_formula(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    # One source: (d / sqrt 2) * sqrt(1 + 1/1) = d.
    one = stiffness.stiffness_lookup("steel", tables=t)
    assert one.n_independent == 1 and one.grade == "C"
    assert one.t_std == pytest.approx(0.2) and one.floor == pytest.approx(0.2)
    # Two sources: the floor shrinks to d/sqrt2 * sqrt(1.5), but the range
    # (0.2 wide, so 0.2 / 3.92) is smaller still, so the floor decides.
    two = stiffness.stiffness_lookup("abs", tables=t)
    assert two.n_independent == 2 and two.grade == "B"
    assert two.t_std == pytest.approx(0.2 / math.sqrt(2) * math.sqrt(1.5))
    assert "std is at least a factor of" in two.note


def test_too_few_gaps_uses_the_stated_fallback(tmp_path):
    (tmp_path / mechanics.SOURCES_FILE).write_text(SOURCES, encoding="utf-8")
    (tmp_path / stiffness.STIFFNESS_FILE).write_text(
        ROW_HEAD + row("steel", "youngs_modulus", 200, 200, "GPa", "book_a"), encoding="utf-8")
    r = stiffness.stiffness_lookup("steel", tables=stiffness.load(tmp_path))
    assert r.t_std == pytest.approx(stiffness.MODULUS_SCALE.fallback_d)
    assert "fallback constant" in r.note


def test_estimate_is_in_pascals_and_says_it_is_log_scale(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    e = stiffness.stiffness_estimate("steel", tables=t)
    assert e.units == KNOWN_UNITS["youngs_modulus"] == "Pa" and e.source == "material_table"
    assert e.mean == pytest.approx(200e9)
    f = math.exp(0.2)
    assert e.std == pytest.approx((200e9 * f - 200e9 / f) / 2)
    assert "LOG-SCALE" in e.note and "x/÷ 1.22" in e.note and e.note.startswith("tier 1 of 4")
    assert e.reference == "https://example.org/book_a"
    # It goes through the shared format & back unchanged.
    obj = ObjectEstimate(id="pan", params={"youngs_modulus": e})
    assert from_dict(to_dict(obj)).params["youngs_modulus"] == e


def test_family_category_and_default_tiers(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    # Beech has no row; its family (solid wood) has oak, pine & maple.
    fam = stiffness.stiffness_lookup("beech", tables=t)
    assert fam.tier == 2 and fam.derived and fam.grade == "D"
    assert set(fam.members) == {"oak", "pine", "maple"}
    assert "DERIVED, not sourced" in fam.note
    assert stiffness.stiffness_estimate("beech", tables=t).source == "similar_material"
    assert fam.t_std > stiffness.stiffness_lookup("oak", tables=t).t_std
    # Nylon: no row & no family; other plastics have rows.
    cat = stiffness.stiffness_lookup("nylon", tables=t)
    assert cat.tier == 3 and cat.derived and "abs" in cat.members and "oak" not in cat.members
    # "Some plastic, kind unknown" is the same evidence.
    anyp = stiffness.stiffness_lookup("category:plastic", tables=t)
    assert anyp.tier == 3 and anyp.material is None and "the kind is not known" in anyp.note
    assert (anyp.low, anyp.high) == (cat.low, cat.high)
    # Leather: nothing in its family or category.
    dflt = stiffness.stiffness_lookup("leather", tables=t)
    assert dflt.tier == 4 and dflt.grade is None and dflt.rows == ()
    assert stiffness.stiffness_estimate("leather", tables=t).source == "default"
    assert stiffness.stiffness_estimate("unobtainium", tables=t).source == "default"
    # The default spans everything from rubber to steel: orders of magnitude.
    assert dflt.t_std > 2.0
    with pytest.raises(ValueError, match="unknown category"):
        stiffness.stiffness_lookup("category:plasma", tables=t)


def test_wood_direction(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    along = stiffness.stiffness_lookup("oak", tables=t)
    across = stiffness.stiffness_lookup("oak", direction="across", tables=t)
    # The across-grain row never leaks into the default (along-grain) answer.
    assert along.low == pytest.approx(1e9) and all(r.direction == "" for r in along.rows)
    assert across.high == pytest.approx(0.8e9) and "ACROSS the grain" in across.note
    # No across-grain row: the along-grain value comes back with a warning.
    pine = stiffness.stiffness_lookup("pine", direction="across", tables=t)
    assert pine.note.startswith("WARNING: no across-grain") and pine.low == pytest.approx(2e9)
    with pytest.raises(ValueError, match="direction"):
        stiffness.stiffness_lookup("oak", direction="sideways", tables=t)


def test_poissons_ratio_is_a_plain_scale(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path))
    e = stiffness.poisson_estimate("rubber", tables=t)
    assert e.units == "dimensionless" and e.mean == pytest.approx(0.495)
    assert e.std == pytest.approx(stiffness.POISSON_SCALE.fallback_d)   # one row: nothing to measure


@pytest.mark.parametrize("bad, message", [
    (row("steel", "youngs_modulus", 200, 100, "GPa", "book_a"), "greater than"),
    (row("steel", "youngs_modulus", 200, 200, "GigaPa", "book_a"), "unit for youngs_modulus"),
    (row("steel", "bulk_modulus", 200, 200, "GPa", "book_a"), "property must be one of"),
    (row("steel", "youngs_modulus", 200, 200, "GPa", "book_z"), "unknown source key"),
    (row("unobtainium", "youngs_modulus", 200, 200, "GPa", "book_a"), "unknown material"),
    (row("steel", "youngs_modulus", "stiff", 200, "GPa", "book_a"), "must be numbers"),
    (row("steel", "youngs_modulus", 200, 200, "Pa", "book_a").replace("200,200,Pa", "2e13,2e13,Pa"), "must lie between"),
    (row("steel", "youngs_modulus", 200, 200, "GPa", "book_a", direction="diagonal"), "direction must be one of"),
    (row("", "youngs_modulus", 200, 200, "GPa", "book_a", name="mystery metal"), "must say why"),
    (row("steel;steel", "youngs_modulus", 200, 200, "GPa", "book_a"), "twice"),
    (row("stainless", "youngs_modulus", 200, 200, "GPa", "book_a"), "unknown material"),   # an alias, not the name
])
def test_broken_rows_are_refused(tmp_path, bad, message):
    stiffness_files(tmp_path, bad)
    with pytest.raises(MaterialTableError, match=message):
        stiffness.load(tmp_path)


def test_a_row_can_be_recorded_without_being_used(tmp_path):
    t = stiffness.load(stiffness_files(tmp_path, row(
        "", "youngs_modulus", 1, 1, "GPa", "book_a", name="glass-filled nylon",
        note="not used: a filled grade & not plain nylon")))
    assert len(t["all_rows"]) == 2 * len(TWO_SOURCE) + 5
    assert not any(r.source_name == "glass-filled nylon" for r in t["youngs_modulus"].rows)


# ---- Shore hardness: two separate 0 to 100 scales ------------------------------


def test_tier_1_own_rows_on_the_asked_scale(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    r = hardness.hardness_lookup("polypropylene", "shore_d", t)
    assert r.tier == 1 and (r.low, r.high) == (70, 80) and r.centre == 75 and r.grade == "B"
    # Too few gaps to measure, so the stated fallback (5 points) is the floor:
    # 5/sqrt2 * sqrt(1 + 1/2).
    assert r.t_std == pytest.approx(5 / math.sqrt(2) * math.sqrt(1.5))
    e = hardness.hardness_estimate("polypropylene", "shore_d", t)
    assert e.units == KNOWN_UNITS["shore_d"] == "shore_d" and e.source == "material_table"
    assert e.note.startswith("tier 1 of 6 (this material, this scale")
    obj = ObjectEstimate(id="tub", params={"shore_d": e})
    assert from_dict(to_dict(obj)).params["shore_d"] == e


def test_default_scale_follows_the_kind_of_material(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    assert hardness.default_scale("rubber", t) == "shore_a"
    assert hardness.default_scale("polypropylene", t) == "shore_d"
    assert hardness.default_scale("category:elastomer", t) == "shore_a"
    assert hardness.hardness_estimate("rubber", tables=t).units == "shore_a"
    with pytest.raises(ValueError, match="scale must be one of"):
        hardness.hardness_lookup("rubber", "rockwell_m", t)


def test_tier_2_converted_from_the_other_scale(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    # Rubber: Shore A 40 to 60. The chart starts at A 50 = D 10 & has A 70 = D 20.
    r = hardness.hardness_lookup("rubber", "shore_d", t)
    assert r.tier == 2 and r.derived and "CONVERTED" in r.note
    # 40 is softer than the chart reaches: "between 0 & the chart's first point".
    # 60 is read between the printed points: 15.
    assert (r.low, r.high) == (0.0, 15.0)
    assert t.conversion_sd == hardness.FALLBACK_CONVERSION_SD and "fallback" in t.conversion_sd_from
    assert r.t_std >= math.hypot(5.0, hardness.FALLBACK_CONVERSION_SD)
    assert hardness.hardness_estimate("rubber", "shore_d", t).source == "similar_material"
    # The other way, off the hard end: acrylic D 85 to 90 is past the chart's
    # D 40, so on Shore A it reads between the chart's last point (90) & 100.
    a = hardness.hardness_lookup("acrylic", "shore_a", t)
    assert a.tier == 2 and (a.low, a.high) == (90.0, 100.0)


def test_chart_reading():
    c = hardness.Chart("one", ((50, 10), (70, 20), (90, 40)), None)
    assert c.convert(60, "shore_d") == 15 and c.convert(80, "shore_d") == 30
    assert c.convert(30, "shore_a") == 80 and c.convert(10, "shore_a") == 50
    assert c.convert(95, "shore_d") is None and c.convert(5, "shore_a") is None   # never extended
    two = (c, hardness.Chart("two", ((60, 20), (80, 30)), None))
    # Charts that disagree widen the answer: 70 is D 20 on one, D 25 on the other.
    assert hardness.convert_range(two, 70, 70, "shore_d")[:2] == (20, 25)
    assert hardness.convert_range((), 70, 70, "shore_d") is None


def test_conversion_scatter_is_measured_when_there_is_enough_to_measure(tmp_path):
    charts = ("chart,shore_a,shore_d,source,source_says\n"
              + "".join(f"one,{a},{d},book_a,q\n" for a, d in ((50, 10), (60, 15), (70, 20), (80, 30), (90, 40)))
              + "".join(f"two,{a},{d},book_b,q\n" for a, d in ((50, 14), (60, 19), (70, 24), (80, 34), (90, 44))))
    t = hardness.load(hardness_files(tmp_path, charts=charts))
    # Ten chart-against-chart gaps, each 4 Shore D points.
    assert t.conversion_sd == pytest.approx(4.0) and "measured" in t.conversion_sd_from


def test_tier_3_bound_for_a_material_stiffer_than_anything_rated(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    r = hardness.hardness_lookup("steel", "shore_d", t)
    # The hardest published Shore D is acrylic's 90; steel is stiffer than
    # every rated material, so it reads between 90 & 100.
    assert r.tier == 3 and (r.low, r.high) == (90, 100) and r.centre == 95
    assert "a BOUND, not a published value" in r.note and "acrylic" in r.note
    assert r.grade == "D" and hardness.hardness_estimate("steel", "shore_d", t).source == "similar_material"
    # Wood is stiff along the grain, but the pin presses across it: no bound.
    assert hardness.hardness_lookup("oak", "shore_d", t).tier != 3
    # A rigid material with no published stiffness gets no bound either.
    assert hardness.hardness_lookup("granite", "shore_d", t).tier != 3
    # & a rigid material that is NOT stiffer than every rated one gets none.
    soft_glass = hardness.load(hardness_files(
        tmp_path, row("steel", "shore_d", 99, 99, "shore_d", "book_a")))
    assert hardness.hardness_lookup("glass", "shore_d", soft_glass).tier != 3


def test_family_category_and_default_tiers_for_hardness(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    fam = hardness.hardness_lookup("polyurethane", "shore_a", t)      # family: rubber, silicone
    assert fam.tier == 4 and set(fam.members) == {"rubber", "silicone"} and (fam.low, fam.high) == (30, 60)
    cat = hardness.hardness_lookup("category:plastic", "shore_d", t)
    assert cat.tier == 5 and set(cat.members) == {"polypropylene", "acrylic"} and (cat.low, cat.high) == (70, 90)
    assert cat.note.startswith("every material of its category")
    dflt = hardness.hardness_lookup("unobtainium", "shore_d", t)
    assert dflt.tier == 6 and hardness.hardness_estimate("unobtainium", "shore_d", t).source == "default"
    assert hardness.hardness_estimate("unobtainium", "shore_d", t).note.startswith("tier 6 of 6 (default")
    # Paper: no row, no chart-able row, not rigid, family & category empty.
    assert hardness.hardness_lookup("paper", "shore_d", t).tier == 6


def test_other_hardness_scales_are_recorded_and_never_used(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    kept = hardness.recorded_rows("acrylic", t)
    assert {r.property for r in kept} == {"shore_d", "rockwell_m"}
    for scale in hardness.SHORE_SCALES:
        assert all(r.property == scale for r in t.by_scale[scale].rows)


@pytest.mark.parametrize("bad, message", [
    (row("rubber", "shore_a", 40, 140, "shore_a", "lab_c"), "must lie between"),
    (row("rubber", "shore_a", 40, 60, "shore_d", "lab_c"), "unit for shore_a"),
    (row("rubber", "shore_x", 40, 60, "shore_x", "lab_c"), "property must be one of"),
])
def test_broken_hardness_rows_are_refused(tmp_path, bad, message):
    hardness_files(tmp_path, bad)
    with pytest.raises(MaterialTableError, match=message):
        hardness.load(tmp_path)


@pytest.mark.parametrize("charts, message", [
    ("chart,shore_a,shore_d,source,source_says\none,50,10,book_a,q\n", "at least two points"),
    ("chart,shore_a,shore_d,source,source_says\none,50,20,book_a,q\none,70,10,book_a,q\n", "must rise"),
    ("chart,shore_a,shore_d,source,source_says\none,50,10,book_z,q\none,70,20,book_z,q\n", "unknown source key"),
    ("chart,shore_a,shore_d,source,source_says\none,50,110,book_a,q\none,70,20,book_a,q\n", "between 0 & 100"),
])
def test_broken_charts_are_refused(tmp_path, charts, message):
    hardness_files(tmp_path, charts=charts)
    with pytest.raises(MaterialTableError, match=message):
        hardness.load(tmp_path)
