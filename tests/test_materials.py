"""Tests for the material lookup table (tracker item B6).

Run with: uv run --locked python -m pytest -q tests/test_materials.py

No network: the table is three CSV files in physest/materials/. Most tests
read the shipped files. The "broken file" tests copy them to a temporary
folder, damage one cell & check that loading refuses the result.
"""

import csv
import math
import shutil

import pytest

from estimates import KNOWN_UNITS, ObjectEstimate, ParamEstimate, from_dict, to_dict
from physest.materials import (CONDITIONS, DENSITY_MIN_REL_STD, DENSITY_UNITS,
                               FRICTION_MIN_REL_STD, GRADE_STD_FACTOR, PAIR_STATES,
                               RANGE_Z, SOURCE_TYPES, STATES, MaterialTableError,
                               default_density, default_friction, default_table,
                               density_estimate, friction_estimate, friction_lookup,
                               load_table, lookup, normalise, summarise)
from physest.materials.table import DATA_DIR

FILES = ("sources.csv", "friction_pairs.csv", "materials.csv", "families.csv")


@pytest.fixture(scope="module")
def table():
    """The shipped table, loaded (& so validated) once for this file."""
    return default_table()


def broken_copy(tmp_path, filename, match, column, value):
    """Copy the data files to tmp_path & overwrite one cell.

    match is (column, text): the first row whose `column` equals `text` gets
    its `column` cell set to `value`. Returns the folder to pass to load_table.
    """
    for name in FILES:
        shutil.copy(DATA_DIR / name, tmp_path / name)
    path = tmp_path / filename
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hits = [r for r in rows if r[match[0]] == match[1]]
    assert hits, f"test setup: no row with {match[0]} == {match[1]!r}"
    hits[0][column] = value
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


# ---- the shipped files load & are well formed ------------------------------


def test_shipped_table_loads_and_validates(table):
    # load_table runs every check; reaching here means none failed.
    assert load_table() is not default_table()   # a fresh read also passes
    assert 30 <= len(table.materials) <= 60
    assert sum(m.has_friction for m in table.materials.values()) >= 25
    assert sum(m.has_density for m in table.materials.values()) >= 30


def test_expected_household_materials_are_present(table):
    for name in ("wood", "oak", "steel", "stainless steel", "aluminum", "glass",
                 "ceramic", "ABS", "PP", "PE", "PET", "PVC", "acrylic", "nylon",
                 "rubber", "silicone", "cardboard", "paper", "leather", "marble",
                 "laminate", "foam", "cotton"):
        assert lookup(name) is not None, name


def test_every_number_has_a_source_with_a_url(table):
    """The owner's rule: no number in the table without a published source.

    This walks the shipped rows directly, so it fails if a value is ever added
    without a source, even if the loader's own check were removed.
    """
    for m in table.materials.values():
        for what, low, high, sources in (
                ("density", m.density_low, m.density_high, m.density_sources),
                ("friction", m.friction_low, m.friction_high, m.friction_sources)):
            if low is None:
                # No number: there must be no half-filled range & no source.
                assert high is None and not sources, (m.name, what)
                continue
            assert sources, f"{m.name}: {what} has a number but no source"
            for s in sources:
                assert s.url.startswith(("http://", "https://")), (m.name, what, s.key)
        if m.has_density:
            assert m.density_says, f"{m.name}: no quote of what the density source says"
    for p in table.pairs:
        assert p.source.url.startswith(("http://", "https://"))
        assert p.source_says, (p.surface_a, p.surface_b)


def test_ranges_are_ordered_and_positive(table):
    for m in table.materials.values():
        if m.has_density:
            assert 0 < m.density_low <= m.density_high, m.name
        if m.has_friction:
            assert 0 < m.friction_low <= m.friction_high, m.name
    for p in table.pairs:
        assert 0 < p.low <= p.high
        assert p.state in PAIR_STATES and p.condition in CONDITIONS


def test_friction_range_is_the_envelope_of_its_published_pairs(table):
    """A material's friction range must come from pair rows, not be typed in."""
    for m in table.materials.values():
        pairs = table.pairs_for(m.name)
        if not m.has_friction:
            assert not pairs, m.name
            continue
        assert pairs, f"{m.name}: friction with no pair row behind it"
        assert math.isclose(m.friction_low, min(p.low for p in pairs))
        assert math.isclose(m.friction_high, max(p.high for p in pairs))
        assert {s.key for s in m.friction_sources} == {p.source.key for p in pairs}


@pytest.mark.parametrize("kind", ["kinetic", "static"])
def test_kinetic_and_static_ranges_are_the_envelope_of_their_own_pair_rows(table, kind):
    """The kinetic range may only come from kinetic pair rows (same for static).

    Walks the shipped rows directly, so it fails if a kinetic number is typed
    into materials.csv that its kinetic pair rows don't support, or if a
    material has kinetic rows but no kinetic range.
    """
    some = 0
    for m in table.materials.values():
        pairs = table.pairs_for(m.name, kind)
        low, high = m.friction_range(kind)
        assert all(p.state == kind and p.condition != "lubricated" for p in pairs)
        if not pairs:
            assert low is None and high is None, (m.name, kind)
            continue
        some += 1
        assert low is not None, f"{m.name}: has {kind} pair rows but no {kind} range"
        assert math.isclose(low, min(p.low for p in pairs)), (m.name, kind)
        assert math.isclose(high, max(p.high for p in pairs)), (m.name, kind)
        # A one-kind range can never reach outside the combined range.
        assert m.friction_low <= low <= high <= m.friction_high, (m.name, kind)
    assert some >= 20


def test_unspecified_rows_feed_the_combined_range_only(table):
    # PET's only rows are a supplier table that doesn't say static or kinetic.
    pet = lookup("PET")
    assert {p.state for p in table.pairs_for("PET")} == {"unspecified"}
    assert pet.has_friction and not pet.has_kinetic_friction and not pet.has_static_friction


def test_unused_pair_rows_say_why(table):
    unused = [p for p in table.pairs if not p.applies_to]
    assert unused   # e.g. aluminum on aluminum is recorded but not used
    assert all(p.note for p in unused)


def test_lubricated_and_wet_rows_never_feed_the_dry_ranges(table):
    greasy = [p for p in table.pairs if p.condition in ("lubricated", "wet")]
    assert greasy
    assert all(not p.applies_to for p in greasy)


def test_sources_have_a_type_and_an_independence_group(table):
    for s in table.sources.values():
        assert s.type in SOURCE_TYPES and s.independence_group, s.key
    # The two handbook friction tables overlap heavily, so they share a group
    # & count as ONE independent source.
    assert (table.sources["et_friction"].independence_group
            == table.sources["roymech"].independence_group)
    assert table.sources["zhang2016"].type == "primary_measurement"


def test_context_columns_hold_only_what_a_source_states(table):
    # Most rows come from handbook tables that give no finish, speed or load.
    blank = [p for p in table.pairs if not (p.surface_finish or p.sliding_speed or p.load or p.temperature)]
    filled = [p for p in table.pairs if p.sliding_speed]
    assert len(blank) > len(table.pairs) / 2 and filled
    for p in table.pairs:
        if p.source.key == "et_friction":
            assert not (p.surface_finish or p.sliding_speed or p.load), "the handbook table states none of these"


def test_no_duplicate_names_or_aliases(table):
    seen = {}
    for m in table.materials.values():
        for spelling in {normalise(s) for s in (m.name, *m.aliases)}:
            assert spelling not in seen, f"{spelling!r} used by {seen.get(spelling)} & {m.name}"
            seen[spelling] = m.name
    assert seen == table.index


# ---- name matching ----------------------------------------------------------


def test_normalise():
    assert normalise("  Stainless-Steel ") == "stainless steel"
    assert normalise("stainless_steel") == "stainless steel"
    assert normalise("Steel, stainless") == "steel stainless"
    assert normalise("PP") == "pp"


@pytest.mark.parametrize("spelling, name", [
    ("polypropylene", "polypropylene"), ("PP", "polypropylene"), ("Polypropylene.", "polypropylene"),
    ("stainless steel", "stainless_steel"), ("Steel, stainless", "stainless_steel"),
    ("STAINLESS-STEEL", "stainless_steel"), ("stainless_steel", "stainless_steel"),
    ("aluminium", "aluminum"), ("Plexiglas", "acrylic"), ("PMMA", "acrylic"),
    ("HDPE", "polyethylene"), ("cardboard box", "corrugated_cardboard"),
    ("Pyrex", "borosilicate_glass"), ("MDF", "mdf"), ("porcelain", "ceramic"),
])
def test_alias_matching(spelling, name):
    assert lookup(spelling).name == name


@pytest.mark.parametrize("bad", ["unobtainium", "", "   ", "steel wool", None, 7])
def test_unknown_material_is_none(bad):
    # "steel wool" checks there is no partial matching: it is not "steel".
    assert lookup(bad) is None


# ---- the context-aware lookup: tiers ---------------------------------------


def test_default_lookup_is_kinetic_dry_any_counter_surface():
    r = friction_lookup("oak")
    assert (r.state_asked, r.state_used, r.condition, r.against) == ("kinetic", "kinetic", "dry", None)
    assert r.tier == 2 and r.material == "oak"
    assert r.estimate == friction_estimate("Oak")
    est = r.estimate
    assert isinstance(est, ParamEstimate) and est.source == "material_table"
    assert est.units == "dimensionless" == KNOWN_UNITS["friction"]
    m = lookup("oak")
    assert (r.low, r.high) == (m.friction_kinetic_low, m.friction_kinetic_high)
    assert est.mean == pytest.approx((r.low + r.high) / 2)
    # The tier, the state & the grade are in the note; the reference holds
    # the source URLs & nothing else.
    assert est.note.startswith("tier 2 of 5")
    for word in ("kinetic friction of oak", "dry", f"grade {r.grade}", "independent source"):
        assert word in est.note
    for s in r.evidence.sources:
        assert s.url in est.reference
    assert est.reference == "; ".join(s.url for s in r.evidence.sources)
    assert "tier" not in est.reference and "https://" not in est.note


def test_cast_iron_is_no_longer_one_wide_number():
    """The owner's test case: whether the metal is already sliding matters."""
    kinetic = friction_lookup("cast iron")                  # default: already sliding
    static = friction_lookup("cast iron", state="static")   # to start it moving
    combined = friction_lookup("cast iron", state="combined")
    assert (combined.low, combined.high) == (0.15, 1.1) and combined.tier == 3
    # The default answer no longer reaches the static values near 1.
    assert kinetic.tier == 2 and kinetic.low == 0.15 and kinetic.high < 0.6
    assert all(p.state == "kinetic" for p in kinetic.pairs)
    assert static.tier == 2 and static.high == 1.1
    assert all(p.state == "static" for p in static.pairs)
    assert kinetic.estimate.mean < static.estimate.mean
    assert kinetic.estimate.std < combined.estimate.std


def test_tier_1_exact_pair():
    r = friction_lookup("cast iron", against="oak")
    assert r.tier == 1 and r.against == "oak" and (r.low, r.high) == (0.49, 0.49)
    assert len(r.pairs) == 1 and r.pairs[0].state == "kinetic"
    assert r.estimate.note.startswith("tier 1 of 5 (exact pair)")
    assert "cast_iron against oak" in r.estimate.note
    # The pair is found whichever way round it is asked.
    assert friction_lookup("oak", against="cast iron").low == 0.49
    # Same pair, other state: a different published number.
    s = friction_lookup("cast iron", against="cast iron", state="static")
    assert s.tier == 1 and s.low == 1.1
    k = friction_lookup("cast iron", against="cast iron")
    assert k.tier == 1 and k.high == 0.15


def test_exact_pair_uses_rows_kept_out_of_the_general_ranges():
    # Aluminum on aluminum is excluded from aluminum's any-surface range (it
    # is not a tabletop), but it is the right answer when asked for directly.
    r = friction_lookup("aluminum", against="aluminium", state="static")
    assert r.tier == 1 and (r.low, r.high) == (1.05, 1.35)
    assert lookup("aluminum").friction_high < 1.05


def test_exact_pair_missing_falls_to_tier_2_and_says_so():
    r = friction_lookup("cast iron", against="glass")
    assert r.tier == 2 and r.against == "glass"
    assert "no dry kinetic row for cast_iron against glass" in r.note
    assert r.note in r.estimate.note
    assert r.estimate.mean == friction_estimate("cast iron").mean


def test_unknown_counter_surface_is_reported_not_guessed():
    r = friction_lookup("oak", against="unobtainium")
    assert r.tier == 2 and r.against is None
    assert "counter-surface 'unobtainium' is not in the table" in r.estimate.note


def test_tier_3_when_the_state_has_no_rows():
    # PET has only rows that don't say static or kinetic.
    r = friction_lookup("PET")
    assert r.tier == 3 and r.state_asked == "kinetic" and r.state_used == "combined"
    assert "no kinetic row for pet" in r.estimate.note
    assert r.estimate.note.startswith("tier 3 of 5")
    # Acrylic has static rows only: a kinetic lookup gets the combined range
    # at tier 3, labelled as such, never static numbers under a kinetic label.
    a = friction_lookup("acrylic")
    assert a.tier == 3 and a.state_used == "combined"
    assert friction_lookup("acrylic", state="static").tier == 2


def test_state_combined_uses_every_row():
    m = lookup("steel")
    r = friction_lookup("steel", state="combined")
    assert r.tier == 3 and (r.low, r.high) == (m.friction_low, m.friction_high)
    assert {p.state for p in r.pairs} == {"static", "kinetic", "unspecified"}


def test_tier_4_family_derived_is_labelled_and_graded_d(table):
    r = friction_lookup("hardboard")
    assert r.tier == 4 and r.grade == "D" and r.family == "engineered_wood_boards"
    assert set(r.members) == {"plywood", "mdf", "particleboard"}
    assert r.low == min(lookup(n).friction_kinetic_low for n in r.members)
    assert r.high == max(lookup(n).friction_kinetic_high for n in r.members)
    # The shared format's own source value for a derived number.
    assert r.estimate.source == "similar_material"
    ref = r.estimate.note
    assert ref.startswith("tier 4 of 5") and "DERIVED, not sourced" in ref
    assert "plywood" in ref and "grade D" in ref and table.families[r.family].justification in ref
    # The reference lists the MEMBERS' sources (URLs only).
    assert r.estimate.reference == "; ".join(s.url for s in r.evidence.sources)
    assert friction_estimate("plywood").source == "material_table"
    # Wider than any member it was derived from.
    assert all(r.estimate.std > friction_estimate(n).std for n in r.members)
    assert r.estimate.std == pytest.approx(
        GRADE_STD_FACTOR["D"] * max((r.high - r.low) / (2 * RANGE_Z), FRICTION_MIN_REL_STD * r.estimate.mean))
    # Several members: the envelope of all of them, each listed.
    s = friction_lookup("silicone")
    assert s.tier == 4 and set(s.members) == {"rubber", "polyurethane"}
    assert s.low == min(lookup(n).friction_kinetic_low for n in s.members)
    assert s.high == max(lookup(n).friction_kinetic_high for n in s.members)


def test_derived_values_are_never_written_into_the_sourced_columns(table):
    """Sourced & derived stay separate: a material that only has a derived
    value still has EMPTY sourced cells & no pair rows of its own."""
    derived = [m for m in table.materials.values() if friction_lookup(m.name).tier == 4]
    assert {m.name for m in derived} == {"hardboard", "silicone", "bamboo"}
    for m in derived:
        assert not m.has_friction and not m.has_kinetic_friction and not m.has_static_friction, m.name
        assert not m.friction_sources and not table.pairs_for(m.name), m.name
    # & the other way round: a sourced material is never answered from its family.
    for m in table.materials.values():
        if m.has_friction:
            for state in STATES:
                assert friction_lookup(m.name, state=state).tier in (2, 3), m.name


def test_tier_5_default(table):
    # Unknown material; no name at all; a known one with no source & no
    # family; one whose family has no sourced member (soft foams).
    for name in ("unobtainium", None, "cork", "foam rubber"):
        r = friction_lookup(name)
        assert r.tier == 5 and r.grade is None and r.pairs == () and r.low is None
        assert r.estimate.source == "default"
        assert r.estimate.note.startswith("tier 5 of 5 (wide default, no evidence)")
    f = friction_estimate("unobtainium")
    assert "unobtainium" in f.note and f.reference is None
    assert (f.mean, f.std) == (default_friction().mean, default_friction().std)
    low, high = table.friction_range("kinetic")
    assert low < f.mean < high
    assert f.std == pytest.approx((high - low) / (2 * RANGE_Z))
    for state in STATES:
        k_low, k_high = table.friction_range(state)
        k = default_friction(state=state)
        assert k.source == "default" and k.std == pytest.approx((k_high - k_low) / (2 * RANGE_Z))


def test_condition_lubricated_and_wet():
    dry = friction_lookup("steel", against="steel")
    oily = friction_lookup("steel", against="steel", condition="lubricated")
    assert dry.tier == 1 and oily.tier == 1
    assert all(p.condition == "lubricated" for p in oily.pairs)
    assert oily.estimate.mean < dry.estimate.mean / 2
    assert "lubricated" in oily.estimate.note
    # No counter-surface given: the material's own lubricated rows.
    any_oily = friction_lookup("steel", condition="lubricated")
    assert any_oily.tier == 2 and all(p.condition == "lubricated" for p in any_oily.pairs)
    wet = friction_lookup("PVC", against="wood", condition="wet")
    assert wet.tier == 1 and wet.low == 0.324
    # Nothing wet is known about silicone. Its family value is dry data, so it
    # is NOT used; the default is returned & says it is a dry one.
    r = friction_lookup("silicone", condition="wet")
    assert r.tier == 5 and "no wet data, so this is the dry default" in r.estimate.note


def test_bad_arguments_are_errors():
    with pytest.raises(ValueError, match="state must be one of"):
        friction_estimate("oak", state="sliding")
    with pytest.raises(ValueError, match="condition must be"):
        friction_estimate("oak", condition="greasy")
    with pytest.raises(ValueError, match="state must be one of"):
        default_friction(state="unspecified")


def test_borrowed_friction_matches_the_entry_it_borrows_from():
    assert lookup("pine").friction_as == "wood"
    for kw in ({}, {"state": "static"}, {"against": "stone", "state": "static"}):
        a, b = friction_lookup("pine", **kw), friction_lookup("wood", **kw)
        assert (a.tier, a.low, a.high, a.estimate.std) == (b.tier, b.low, b.high, b.estimate.std)
    assert friction_lookup("pine", against="stone", state="static").tier == 1
    assert friction_lookup("granite").low == friction_lookup("stone").low


# ---- grades, independent sources & spread ----------------------------------


def test_grade_counts_independent_sources_not_websites(table):
    # Brass: rows from both handbook tables & nothing else. Two websites, one
    # piece of evidence -> grade C.
    brass = table.evidence("brass", "combined")
    assert {s.key for s in brass.sources} == {"et_friction", "roymech"}
    assert brass.n_independent == 1 and brass.grade == "C"
    # Wood, kinetic: a handbook plus three separate measurement papers -> A.
    wood = table.evidence("wood", "kinetic")
    assert wood.n_independent >= 3 and wood.has_primary and wood.grade == "A"
    # ABS: one paper -> C, even though it is a primary measurement.
    abs_ = table.evidence("abs", "kinetic")
    assert abs_.n_independent == 1 and abs_.has_primary and abs_.grade == "C"


def test_grade_rule():
    class S:   # a stand-in source
        def __init__(self, key, group, type_):
            self.key, self.independence_group, self.type = key, group, type_

    class R:   # a stand-in pair row
        def __init__(self, low, high, source):
            self.low, self.high, self.source = low, high, source

    lab = S("lab", "lab", "primary_measurement")
    book1 = S("b1", "books", "compiled_table")
    book2 = S("b2", "books", "compiled_table")
    shop = S("shop", "shop", "supplier_datasheet")
    assert summarise([R(0.2, 0.3, lab), R(0.4, 0.5, shop)]).grade == "A"
    assert summarise([R(0.2, 0.3, book1), R(0.4, 0.5, shop)]).grade == "B"
    assert summarise([R(0.2, 0.3, book1), R(0.4, 0.5, book2)]).grade == "C"
    assert summarise([R(0.2, 0.3, lab)]).grade == "C"
    # Disagreement is kept & reported, not hidden: each group's own range,
    # & how far apart their midpoints are.
    ev = summarise([R(0.2, 0.3, lab), R(0.4, 0.5, shop), R(0.45, 0.6, shop)])
    assert ev.by_group == (("lab", 0.2, 0.3, 1), ("shop", 0.4, 0.6, 2))
    assert (ev.low, ev.high) == (0.2, 0.6) and ev.spread == pytest.approx(0.25)


def test_spread_between_independent_sources_is_reported():
    r = friction_lookup("wood")
    assert r.evidence.n_independent >= 3 and r.evidence.spread > 0
    ref = r.estimate.note
    for group, low, high, _ in r.evidence.by_group:
        assert f"{group} {low:g}-{high:g}" in ref
    assert "midpoints" in ref and "apart" in ref
    # The envelope really is the envelope over the groups.
    assert r.low == min(g[1] for g in r.evidence.by_group)
    assert r.high == max(g[2] for g in r.evidence.by_group)


def test_std_widens_as_the_grade_drops():
    assert GRADE_STD_FACTOR["A"] < GRADE_STD_FACTOR["B"] < GRADE_STD_FACTOR["C"] < GRADE_STD_FACTOR["D"]
    for name, state in (("wood", "kinetic"), ("brass", "kinetic"), ("cast iron", "static"), ("hardboard", "kinetic")):
        r = friction_lookup(name, state=state)
        base = max((r.high - r.low) / (2 * RANGE_Z), FRICTION_MIN_REL_STD * r.estimate.mean)
        assert r.estimate.std == pytest.approx(GRADE_STD_FACTOR[r.grade] * base), name


def test_std_floor_when_the_source_gives_one_value():
    # Paper has a single friction value & ABS a single density value. A std of
    # 0 would claim "known exactly", so the floor must apply instead.
    paper = friction_lookup("paper", state="static")
    assert paper.low == paper.high and paper.grade == "C"
    assert paper.estimate.std == pytest.approx(GRADE_STD_FACTOR["C"] * FRICTION_MIN_REL_STD * paper.estimate.mean)
    abs_, d = lookup("abs"), density_estimate("abs")
    assert abs_.density_low == abs_.density_high
    assert d.std == pytest.approx(GRADE_STD_FACTOR["C"] * DENSITY_MIN_REL_STD * d.mean) and d.std > 0


# ---- rows added from the wider search ---------------------------------------


def test_polypropylene_now_has_independent_sources(table):
    ev = table.evidence("PP", "kinetic")
    # A conference paper (primary) & a resin maker's sheet: grade A.
    assert {"villacorta2013", "ineos"} <= {g[0] for g in ev.by_group} and ev.grade == "A"
    r = friction_lookup("polypropylene", against="steel")
    assert r.tier == 1 and (r.low, r.high) == (0.28, 0.28)


def test_context_columns_separate_laminated_from_raw_board(table):
    rows = table.exact_pairs("MDF", "steel", "kinetic")
    by_finish = {p.surface_finish.split(";")[0]: p.low for p in rows}
    assert by_finish["laminated external surface"] == 0.25
    assert by_finish["non-laminated external surface"] == 0.68
    assert all(p.sliding_speed == "22 mm/s" and p.load for p in rows)


def test_foam_on_foam_and_design_values_stay_out_of_the_general_ranges(table):
    eps = lookup("styrofoam")
    # Foam on foam reaches 1.16, but only an exact-pair lookup sees it.
    assert eps.friction_high < 0.8
    r = friction_lookup("EPS", against="EPS", state="static")
    assert r.tier == 1 and r.high == 1.16 and r.evidence.n_independent == 1
    # The cargo-securing code's recommended values feed no range at all.
    code = [p for p in table.pairs if p.source.key == "ctu_code_2014"]
    assert code and all(not p.applies_to and p.source.type == "design_standard" for p in code)
    # ...but an exact-pair lookup does see them, next to the measured rows,
    # & reports both sources.
    r = friction_lookup("cardboard", against="cardboard", state="static")
    assert r.tier == 1 and r.high == 0.5 and r.evidence.n_independent == 2


# ---- families ---------------------------------------------------------------


def test_families_file(table):
    assert {"polyolefins", "styrenics", "engineered_wood_boards", "elastomers", "soft_foams"} <= set(table.families)
    seen = set()
    for f in table.families.values():
        assert f.justification and len(f.members) >= 2
        for name in f.members:
            assert name in table.materials and name not in seen   # one family each
            seen.add(name)
    assert table.family_of("PP").name == "polyolefins"
    assert table.family_of("cork") is None


# ---- density ----------------------------------------------------------------


def test_density_estimate_for_a_known_material(table):
    m = lookup("oak")
    est = density_estimate("oak")
    ev = table.density_evidence("oak")
    assert est.source == "material_table"
    assert est.units == DENSITY_UNITS == "kg/m^3"
    assert est.mean == pytest.approx((m.density_low + m.density_high) / 2)
    # Two Engineering ToolBox pages are one independent source -> grade C.
    assert ev.n_independent == 1 and ev.grade == "C"
    assert est.std == pytest.approx(GRADE_STD_FACTOR["C"] * (m.density_high - m.density_low) / (2 * RANGE_Z))
    assert "grade C" in est.note and "density of oak, 600 to 900" in est.note
    assert est.reference == "; ".join(s.url for s in m.density_sources)
    # MDF: a handbook & an encyclopedia article -> two independent, grade B.
    assert table.density_evidence("mdf").grade == "B"


def test_every_material_gives_valid_estimates(table):
    for m in table.materials.values():
        f, d = friction_estimate(m.name), density_estimate(m.name)
        r = friction_lookup(m.name)
        assert (r.tier in (2, 3)) == m.has_friction, m.name
        want = {4: "similar_material", 5: "default"}.get(r.tier, "material_table")
        assert f.source == want, m.name
        # A reference is URLs only; there is none when nothing was published.
        assert (f.reference is None) == (r.tier == 5), m.name
        assert f.reference is None or f.reference.startswith("https://"), m.name
        assert (d.reference is None) == (not m.has_density), m.name
        assert d.source == ("material_table" if m.has_density else "default"), m.name
        assert f.std > 0 and d.std > 0 and f.mean > 0 and d.mean > 0
        assert f.units == "dimensionless" and d.units == "kg/m^3"
        assert f.note.startswith(f"tier {r.tier} of 5")


def test_unknown_material_density_gets_the_labelled_default(table):
    d = density_estimate("unobtainium")
    assert d.source == "default" and "unobtainium" in d.note and d.reference is None
    assert (d.mean, d.std) == (default_density().mean, default_density().std)
    assert density_estimate("cardboard box").source == "default"   # known, but no sourced density
    assert density_estimate("silicone").source == "material_table"


def test_estimates_pass_the_shared_format_checks(tmp_path):
    """Put the estimates in an ObjectEstimate & round-trip it through JSON."""
    for name in ("oak", "silicone", "hardboard", "unobtainium"):
        est = ObjectEstimate(
            id="obj_1", label=f"{name} block", dimensions_m=(0.1, 0.1, 0.05),
            # "friction" is one of the four fixed-unit parameters, so this
            # constructor rejects it unless the units are "dimensionless".
            # "density" is an extra parameter with its own units.
            params={"friction": friction_estimate(name, against="oak"),
                    "density": density_estimate(name)})
        assert from_dict(to_dict(est)) == est


# ---- broken files are refused ----------------------------------------------


@pytest.mark.parametrize("filename, match, column, value, message", [
    # a number without a source: the owner's rule
    ("materials.csv", ("name", "oak"), "density_sources", "", "number but no source"),
    ("materials.csv", ("name", "oak"), "friction_sources", "", "number but no source"),
    ("materials.csv", ("name", "silicone"), "friction_low", "0.5", "both be given"),
    ("materials.csv", ("name", "silicone"), "friction_sources", "et_friction", "source but no number"),
    ("materials.csv", ("name", "oak"), "density_sources", "made_up_book", "unknown source key"),
    ("materials.csv", ("name", "oak"), "density_says", "", "density_says"),
    # a kinetic or static number that the pair rows of that kind don't support
    ("materials.csv", ("name", "oak"), "friction_kinetic_high", "0.6", "kinetic friction range must be the envelope"),
    ("materials.csv", ("name", "oak"), "friction_kinetic_low", "0.2", "kinetic friction range must be the envelope"),
    ("materials.csv", ("name", "oak"), "friction_static_low", "0.3", "static friction range must be the envelope"),
    ("materials.csv", ("name", "pet"), "friction_kinetic_low", "0.18", "both be given"),
    ("materials.csv", ("name", "acrylic"), "friction_kinetic_low", "0.4", "both be given"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "state", "static", "kinetic friction range is given but it has no kinetic pair row"),
    ("friction_pairs.csv", ("surface_a", "plexiglas (acrylic)"), "state", "kinetic", "kinetic friction range must be the envelope"),
    ("friction_pairs.csv", ("surface_a", "polycarbonate"), "state", "kinetic", "kinetic friction range must be the envelope"),
    # context: state, condition, material keys
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "condition", "greasy", "condition must be one of"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "condition", "lubricated", "can't feed the dry ranges"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "material_a", "nonesuch", "unknown material"),
    # sources: type & independence group
    ("sources.csv", ("key", "zhang2016"), "type", "blog", "type must be one of"),
    ("sources.csv", ("key", "zhang2016"), "independence_group", "", "independence_group is empty"),
    # families
    ("families.csv", ("family", "styrenics"), "members", "polystyrene;nonesuch", "unknown material"),
    ("families.csv", ("family", "styrenics"), "members", "polystyrene;polyethylene", "one family per material"),
    ("families.csv", ("family", "styrenics"), "members", "abs", "at least two members"),
    ("families.csv", ("family", "styrenics"), "justification", "", "justification are required"),
    # a friction number that the pair rows don't support
    ("materials.csv", ("name", "oak"), "friction_high", "0.9", "envelope of its pair rows"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "applies_to", "marble", "no pair row applies"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "applies_to", "ceramic;nonesuch", "unknown material"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "source", "", "exactly one source"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "state", "rolling", "state must be one of"),
    ("friction_pairs.csv", ("surface_a", "composite flooring"), "note", "", "must say why"),
    # ranges
    ("materials.csv", ("name", "oak"), "density_low", "950", "greater than"),
    ("materials.csv", ("name", "oak"), "density_low", "-600", "> 0"),
    ("materials.csv", ("name", "oak"), "density_low", "0", "> 0"),
    ("materials.csv", ("name", "oak"), "density_low", "heavy", "not a number"),
    ("materials.csv", ("name", "oak"), "density_low", "nan", "finite"),
    ("materials.csv", ("name", "oak"), "density_high", "", "both be given"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "low", "0.3", "greater than"),
    # names
    ("materials.csv", ("name", "pine"), "name", "oak", "duplicate material name"),
    ("materials.csv", ("name", "pine"), "aliases", "Oak Wood", "already used"),
    ("materials.csv", ("name", "pine"), "aliases", "stainless-steel", "already used"),
    ("materials.csv", ("name", "pine"), "friction_as", "nonesuch", "unknown material"),
    # sources
    ("sources.csv", ("key", "zhang2016"), "url", "", "url is empty"),
    ("sources.csv", ("key", "zhang2016"), "url", "see the library", "http"),
    ("sources.csv", ("key", "zhang2016"), "key", "yu2016", "duplicate source key"),
])
def test_broken_file_is_refused(tmp_path, filename, match, column, value, message):
    folder = broken_copy(tmp_path, filename, match, column, value)
    with pytest.raises(MaterialTableError, match=message):
        load_table(folder)


def test_missing_file_or_wrong_header_is_refused(tmp_path):
    with pytest.raises(MaterialTableError, match="not found"):
        load_table(tmp_path)
    for name in FILES:
        shutil.copy(DATA_DIR / name, tmp_path / name)
    text = (tmp_path / "materials.csv").read_text(encoding="utf-8")
    (tmp_path / "materials.csv").write_text(text.replace("density_low", "rho_low", 1), encoding="utf-8")
    with pytest.raises(MaterialTableError, match="header"):
        load_table(tmp_path)
