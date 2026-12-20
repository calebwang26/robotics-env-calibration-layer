"""Checks on the SHIPPED stiffness & hardness data (tracker item B22).

`test_mechanics.py` tests the machinery on made-up rows. This file loads the
real files in physest/materials/ & checks the promises the README makes about
them: every number has a source with a URL & the source's wording, units are
ones the loader knows, & a few well-known facts come out the right way round
(steel is stiffer than plastic, plastic than rubber). No test here looks at
the NeRF2Physics measurements.
"""

import math

from estimates import KNOWN_UNITS, ParamEstimate
from physest import materials
from physest.materials import hardness, mechanics, stiffness


def test_files_load_and_every_row_has_a_source_and_a_quote():
    st, hd = stiffness.default_tables(), hardness.default_tables()
    rows = st["all_rows"] + hd.all_rows
    assert len(st["all_rows"]) > 300 and len(hd.all_rows) > 70
    for r in rows:
        assert r.source.url.startswith("http") and r.source_says and r.source.accessed
        assert r.applies_to or r.note.startswith("not used")


def test_every_source_listed_is_used():
    used = {r.source.key for r in stiffness.default_tables()["all_rows"]}
    used |= {r.source.key for r in hardness.default_tables().all_rows}
    used |= {c.source.key for c in hardness.default_tables().charts}
    assert set(mechanics.load_sources()) == used


def test_names_and_units_match_the_shared_format():
    e = materials.stiffness_estimate("steel")
    assert isinstance(e, ParamEstimate) and e.units == KNOWN_UNITS["youngs_modulus"] == "Pa"
    assert materials.hardness_estimate("rubber").units == KNOWN_UNITS["shore_a"]
    assert materials.hardness_estimate("polypropylene").units == KNOWN_UNITS["shore_d"]
    assert materials.poisson_estimate("steel").units == "dimensionless"


def test_order_of_magnitude_facts():
    e = {n: materials.stiffness_lookup(n).centre for n in
         ("steel", "aluminum", "glass", "oak", "polypropylene", "rubber", "polyurethane_foam")}
    assert e["steel"] > e["aluminum"] > e["oak"] > e["polypropylene"] > e["rubber"] > e["polyurethane_foam"]
    assert 1.5e11 < e["steel"] < 2.5e11          # about 200 GPa
    assert 1e6 < e["rubber"] < 1e8               # a few MPa to tens of MPa
    assert 0.25 < materials.poisson_lookup("steel").centre < 0.33
    assert materials.poisson_lookup("rubber").centre > 0.45


def test_modulus_is_log_scale_and_note_says_so():
    a = materials.stiffness_lookup("rubber")
    e = materials.stiffness_estimate("rubber")
    assert math.isclose(math.log(a.centre), a.t_mean)
    assert "LOG-SCALE" in e.note and e.source == "material_table" and e.reference
    assert a.low < a.centre < a.high


def test_wood_is_along_the_grain_unless_asked():
    along = materials.stiffness_lookup("pine")
    across = materials.stiffness_lookup("pine", direction="across")
    assert across.centre < along.centre / 5       # across the grain is far softer
    assert "ACROSS" in across.note
    no_rows = materials.stiffness_lookup("maple", direction="across")
    assert no_rows.note.startswith("WARNING")


def test_tiers_and_labels():
    assert materials.stiffness_lookup("steel").tier == 1
    fam = materials.stiffness_estimate("foam_rubber")            # no row of its own
    assert fam.source == "similar_material" and "DERIVED" in fam.note
    assert materials.stiffness_estimate("velvet").source == "default"
    assert materials.hardness_lookup("polypropylene", "shore_d").tier == 1
    conv = materials.hardness_estimate("polyurethane", "shore_d")
    assert conv.source == "similar_material" and "CONVERTED" in conv.note
    bound = materials.hardness_lookup("steel", "shore_d")
    assert bound.tier == 3 and "BOUND" in bound.note and bound.centre > 95
    assert materials.hardness_lookup("walnut", "shore_d").tier == 4
    assert materials.hardness_lookup("category:plastic", "shore_d").tier == 5


def test_unknown_hardness_is_the_whole_scale():
    a = materials.hardness_lookup("no such material", "shore_a")
    assert a.tier == 6 and a.centre == 50.0 and 25 < a.t_std < 26
    e = materials.hardness_estimate("velvet", "shore_d")
    assert e.source == "default" and e.mean == 50.0


def test_gauge_check_rows_are_recorded_but_not_used():
    hd = hardness.default_tables()
    checks = [r for r in hd.all_rows if "tops out" in r.note]
    assert len(checks) == 4 and not any(r.applies_to for r in checks)
    assert not hd.by_scale["shore_a"].rows_for("steel")


def test_household_ceramic_is_not_alumina():
    rows = [r for r in stiffness.default_tables()["all_rows"] if "alumina" in r.source_name]
    assert rows and not any(r.applies_to for r in rows)
    assert materials.stiffness_lookup("ceramic").centre < 1.5e11


def test_charts_disagree_and_that_widens_a_converted_value():
    hd = hardness.default_tables()
    assert len(hd.charts) == 3
    answers = [c.convert(70, "shore_d") for c in hd.charts]
    assert max(answers) - min(answers) >= 4          # 22, 30 & 26 at Shore A 70
    assert hd.conversion_sd >= 5
