"""Tests for the material lookup table (tracker item B6).

Run with: uv run --locked python -m pytest -q tests/test_materials.py

No network: the table is five CSV files in physest/materials/. Most tests
read the shipped files. The "broken file" tests copy them to a temporary
folder, damage one cell & check that loading refuses the result.
"""

import csv
import math
import shutil

import pytest

from estimates import KNOWN_UNITS, ObjectEstimate, ParamEstimate, from_dict, to_dict
from physest.materials import selfcheck
from physest.materials import (CONDITIONS, DENSITY_MIN_REL_STD, DENSITY_UNITS,
                               FRICTION_MIN_REL_STD, GRADE_STD_FACTOR, PAIR_STATES,
                               RANGE_Z, SOURCE_TYPES, STATES, MaterialTableError,
                               default_density, default_friction, default_table,
                               density_estimate, friction_estimate, friction_lookup,
                               load_table, lookup, normalise, says_wet, summarise,
                               FALLBACK_D, FALLBACK_KINETIC_OVER_STATIC, SPREAD_KINDS,
                               SPREAD_MIN_PAIRS, SURFACE_CLASSES, LookupRules,
                               measure_spread)
from physest.materials.table import DATA_DIR
from dataclasses import replace

FILES = ("sources.csv", "friction_pairs.csv", "materials.csv", "families.csv",
         "surface_classes.csv")


@pytest.fixture(scope="module")
def table():
    """The shipped table, loaded (& so validated) once for this file."""
    return default_table()


@pytest.fixture(scope="module")
def one_side(table):
    """The table answering from the first material's rows only, to test the
    rules that pick those rows apart from the mix of both sides (B37)."""
    return replace(table, rules=replace(table.rules, both_sides=False))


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


def test_exact_pair_missing_falls_to_tier_2_and_says_so(one_side):
    r = friction_lookup("cast iron", against="glass", table=one_side)
    assert r.tier == 2 and r.against == "glass"
    assert "no dry row for cast_iron against glass" in r.note
    assert r.note in r.estimate.note
    # Glass is a hard surface, so cast iron's rows against other hard
    # surfaces are used; rows against leather (fibrous) are left out.
    assert r.match == "same_class" and "against other hard surfaces" in r.estimate.note
    assert all(table_class(p, "cast iron") == "hard" for p in r.pairs)
    assert len(r.pairs) < len(friction_lookup("cast iron").pairs)


def test_unknown_counter_surface_is_reported_not_guessed():
    r = friction_lookup("oak", against="unobtainium")
    assert r.tier == 2 and r.against is None
    assert "counter-surface 'unobtainium' is not in the table" in r.estimate.note


def test_tier_3_when_the_state_has_no_rows():
    # PET has only rows that don't say static or kinetic.
    r = friction_lookup("PET")
    assert r.tier == 3 and r.state_asked == "kinetic" and r.state_used == "unspecified"
    assert r.converted and "CONVERTED: no kinetic row" in r.estimate.note
    assert r.estimate.note.startswith("tier 3 of 5")
    # Acrylic has static rows only: a kinetic lookup converts them at tier 3
    # & says so; it never hands back static numbers under a kinetic label.
    a = friction_lookup("acrylic")
    assert a.tier == 3 and a.state_used == "static" and a.converted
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
    assert r.match == "any" and not r.converted
    # The shared format's own source value for a derived number.
    assert r.estimate.source == "similar_material"
    ref = r.estimate.note
    assert ref.startswith("tier 4 of 5") and "DERIVED, not sourced" in ref
    assert "plywood" in ref and "grade D" in ref and table.families[r.family].justification in ref
    # The reference lists the MEMBERS' sources (URLs only).
    assert r.estimate.reference == "; ".join(s.url for s in r.evidence.sources)
    assert friction_estimate("plywood").source == "material_table"
    # Its floor adds the disagreement between family members to the usual one.
    sp = table.spread
    n = len({table.counter_of(p, r.members[0]) or ("?", p.source.key) for p in r.pairs})
    usual = sp.value("kinetic", "any")[0] / math.sqrt(2) * math.sqrt(1 + 1 / n)
    assert r.floor_rel == pytest.approx(math.hypot(usual, sp.family("kinetic") / math.sqrt(2)))
    assert r.estimate.std == pytest.approx(
        max((r.high - r.low) / (2 * RANGE_Z), r.floor_rel * r.estimate.mean))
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


# ---- how wide an answer is: floors measured on the table itself -------------


def table_class(pair, material):
    """Surface class of a pair row's counter-surface, seen from `material`."""
    t = default_table()
    return t.class_of(t.counter_of(pair, material))


def test_surface_classes_file(table):
    assert {m.surface_class for m in table.materials.values()} <= set(SURFACE_CLASSES)
    assert all(m.surface_class for m in table.materials.values())
    assert lookup("steel").surface_class == "hard" and lookup("cotton").surface_class == "fibrous"
    assert lookup("rubber").surface_class == "rubbery" and lookup("cardboard").surface_class == "fibrous"


def test_counter_of_finds_the_other_side(table):
    by_says = {p.source_says: p for p in table.pairs}
    iron_on_oak = next(p for p in table.pairs if {p.material_a, p.material_b} == {"cast_iron", "oak"}
                       and p.state == "kinetic" and p.condition == "dry")
    assert table.counter_of(iron_on_oak, "cast iron") == "oak"
    assert table.counter_of(iron_on_oak, "oak") == "cast_iron"
    # The row also applies to generic "wood" (oak is in its family), & from
    # wood's side the counter-surface is still the cast iron.
    assert table.counter_of(iron_on_oak, "wood") == "cast_iron"
    assert table.counter_of(iron_on_oak, "pine") == "cast_iron"
    # A paper that does not say what slid on its samples: counter unknown.
    zhang = next(p for p in table.pairs_for("cotton", "kinetic"))
    assert table.counter_of(zhang, "cotton") == "" and by_says


def test_spread_is_measured_from_the_tables_own_rows(table):
    sp = table.spread
    # Kinetic friction is lower than static; the table's own pairs say by how much.
    assert sp.n_ratio >= SPREAD_MIN_PAIRS and 0.6 < sp.kinetic_over_static < 0.9
    assert 0.05 < sp.ratio_log_sd < 0.5
    for state in ("kinetic", "static"):
        for kind in SPREAD_KINDS:
            d, where = sp.value(state, kind)
            assert 0.1 < d < 1.5 and "row pairs" in where, (state, kind)
        # Two rows for the same pair agree better than rows against different surfaces.
        assert sp.value(state, "pair")[0] < sp.value(state, "any")[0]
        # Rows against another class are never taken to agree better than "any".
        assert sp.value(state, "cross_class")[0] >= sp.value(state, "any")[0]
    # Re-measuring gives the same numbers: nothing is typed in by hand.
    again = measure_spread(table.materials, table.pairs, table.families)
    assert again == sp


def test_spread_ignores_design_values_and_wet_rows(table):
    kept = tuple(p for p in table.pairs if p.source.type != "design_standard"
                 and p.condition in ("dry", "clean", "not_stated"))
    assert len(kept) < len(table.pairs)
    assert measure_spread(table.materials, kept, table.families) == table.spread


def test_spread_falls_back_on_a_table_too_small_to_measure(table):
    tiny = measure_spread(table.materials, table.pairs[:3], {})
    assert tiny.kinetic_over_static == FALLBACK_KINETIC_OVER_STATIC
    assert tiny.value("kinetic", "any") == (FALLBACK_D, "fallback constant (table too small to measure)")
    assert tiny.family("kinetic") == FALLBACK_D


def test_std_floor_formula(table):
    """std >= (d / sqrt 2) * sqrt(1 + 1/n) * mean, d from the table's own rows."""
    sp = table.spread
    # One row, counter-surface unknown: n = 1.
    r = friction_lookup("abs")
    assert len(r.pairs) == 1 and r.match == "any"
    want = sp.value("kinetic", "any")[0] / math.sqrt(2) * math.sqrt(2)
    assert r.floor_rel == pytest.approx(want)
    assert r.estimate.std == pytest.approx(want * r.estimate.mean)
    assert r.estimate.std > 0.5 * r.estimate.mean     # nowhere near the old 20%
    assert "std is at least" in r.estimate.note and "table's own" in r.estimate.note
    # More counter-surfaces: a smaller floor, but never below d / sqrt 2.
    w = friction_lookup("wood")
    assert sp.value("kinetic", "any")[0] / math.sqrt(2) < w.floor_rel < r.floor_rel
    for name in ("wood", "brass", "paper", "rubber", "steel"):
        x = friction_lookup(name)
        assert x.estimate.std == pytest.approx(
            max((x.high - x.low) / (2 * RANGE_Z), x.floor_rel * x.estimate.mean)), name


def test_exact_pair_gets_the_smallest_floor(table):
    pair = friction_lookup("cast iron", against="oak")
    loose = friction_lookup("cast iron")
    assert pair.match == "pair" and pair.floor_rel < loose.floor_rel
    assert pair.floor_rel == pytest.approx(
        table.spread.value("kinetic", "pair")[0] / math.sqrt(2) * math.sqrt(1 + 1 / len(pair.pairs)))


def test_counter_surface_of_another_class_widens_the_answer(one_side):
    """ABS has one row, against stainless steel. Asked about ABS on a hard
    surface that row is reasonable evidence; asked about ABS on a fabric it
    is not, & the std must say so."""
    hard = friction_lookup("abs", against="glass", table=one_side)
    soft = friction_lookup("abs", against="cotton", table=one_side)
    unknown = friction_lookup("abs")
    assert (hard.match, soft.match, unknown.match) == ("same_class", "cross_class", "any")
    assert hard.estimate.mean == soft.estimate.mean == unknown.estimate.mean
    assert soft.estimate.std > unknown.estimate.std >= hard.estimate.std * 0.99
    assert soft.estimate.std > 1.5 * hard.estimate.std
    assert "no row against a fibrous surface" in soft.estimate.note
    assert "std is widened" in soft.estimate.note


# ---------- B37: the same answer both ways round, & wet surfaces ----------
# The entries with no friction data of their own or from a family.
NO_FRICTION = {"cork", "foam_rubber", "polyurethane_foam"}


@pytest.mark.parametrize("condition", ["dry", "wet", "lubricated"])
@pytest.mark.parametrize("state", ["kinetic", "static"])
def test_swapping_object_and_surface_gives_the_same_friction(table, state, condition):
    names = sorted(set(table.materials) - NO_FRICTION)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x = friction_lookup(a, against=b, state=state, condition=condition)
            y = friction_lookup(b, against=a, state=state, condition=condition)
            assert x.estimate.mean == pytest.approx(y.estimate.mean), (a, b)
            assert x.estimate.std == pytest.approx(y.estimate.std), (a, b)
            assert (x.material, x.against, y.material, y.against) == (a, b, b, a)


def test_mix_of_both_sides_covers_both(one_side):
    a = friction_lookup("abs", against="rubber", table=one_side)
    b = friction_lookup("rubber", against="abs", table=one_side)
    both = friction_lookup("abs", against="rubber")
    w = b.floor_rel ** 2 / (a.floor_rel ** 2 + b.floor_rel ** 2)
    mean = w * a.estimate.mean + (1 - w) * b.estimate.mean
    var = (w * (a.estimate.std ** 2 + a.estimate.mean ** 2)
           + (1 - w) * (b.estimate.std ** 2 + b.estimate.mean ** 2) - mean ** 2)
    assert both.estimate.mean == pytest.approx(mean)
    assert both.estimate.std == pytest.approx(math.sqrt(var))
    assert set(both.pairs) == set(a.pairs) | set(b.pairs)
    assert "abs's own rows" in both.estimate.note and "rubber's own rows" in both.estimate.note
    # An exact pair still answers alone, & the labels are the weaker side's.
    assert friction_lookup("cast iron", against="oak").match == "pair"
    derived = friction_lookup("oak", against="silicone")
    assert (derived.tier, derived.grade, derived.estimate.source) == (4, "D", "similar_material")


def test_an_object_without_friction_data_is_not_judged_by_its_surface():
    """The one intended asymmetry (see friction_lookup's docstring)."""
    assert friction_lookup("cork", against="oak").tier == 5
    assert friction_lookup("oak", against="cork").tier == 2
    assert friction_lookup("unobtainium", against="oak").tier == 5


def test_wet_without_a_wet_row_is_wider_than_dry_and_flagged(table):
    for state in ("kinetic", "static", "combined"):
        dry, wet = default_friction(state=state), default_friction(state=state, condition="wet")
        assert wet.mean == dry.mean                    # no made-up correction
        rel = table.spread.value(state, "cross_class")[0]
        assert wet.std == pytest.approx(math.hypot(dry.std, rel * dry.mean))
        assert "WET CONTACT, DRY NUMBERS" in wet.note and "WET" not in dry.note
    r = friction_lookup("silicone", condition="wet")
    assert r.estimate.std == default_friction(condition="wet").std


def test_a_name_that_says_wet_is_looked_up_wet():
    assert (friction_lookup("PVC", against="wet wood").estimate
            == friction_lookup("PVC", against="wood", condition="wet").estimate)
    assert friction_lookup("PVC", against="wet wood").low == 0.324    # a sourced wet row
    assert friction_lookup("wet cardboard").condition == "wet"
    assert friction_lookup("glass", against="wet lino").estimate.std > default_friction().std
    for text in ("wet oak", "a damp kitchen floor", "floor with puddles"):
        assert says_wet(text), text
    for text in ("oak", "not wet", "wet-look tile", "wet bar counter", "no puddles", "sweater",
                 "", None):
        assert not says_wet(text), text


def test_wet_rows_of_the_surface_serve_an_object_with_dry_data_only():
    # Glass has no wet row; wood has some against hard surfaces.
    r = friction_lookup("glass", against="wood", condition="wet")
    assert r.tier < 5 and all(p.condition == "wet" for p in r.pairs)
    assert friction_lookup("cork", against="wood", condition="wet").tier == 5


def test_a_kinetic_question_is_never_answered_with_raw_static_rows(table):
    """Rule R1. Cardboard's rows are all static."""
    k = table.spread.kinetic_over_static
    static = friction_lookup("cardboard", state="static")
    kinetic = friction_lookup("cardboard")
    assert all(p.state == "static" for p in kinetic.pairs)
    assert kinetic.tier == 3 and kinetic.converted and not static.converted
    assert kinetic.low == pytest.approx(static.low * k) and kinetic.high == pytest.approx(static.high * k)
    assert kinetic.estimate.mean == pytest.approx(static.estimate.mean * k)
    # The published numbers are still shown, next to the fact of conversion.
    note = kinetic.estimate.note
    assert "CONVERTED" in note and f"{static.low:g} to {static.high:g}" in note and f"{k:.2f}" in note
    # & the conversion's own scatter widens the std.
    n = len({table.counter_of(p, "cardboard") or ("?", p.source.key) for p in kinetic.pairs})
    plain = table.spread.value("kinetic", "any")[0] / math.sqrt(2) * math.sqrt(1 + 1 / n)
    assert kinetic.floor_rel == pytest.approx(math.hypot(plain, table.spread.ratio_log_sd))
    assert kinetic.estimate.std / kinetic.estimate.mean > static.estimate.std / static.estimate.mean


def test_conversion_the_other_way_and_for_unspecified_rows(table):
    k = table.spread.kinetic_over_static
    # A material with kinetic rows only, asked for static: divided by k.
    name = next(m.name for m in table.materials.values()
                if m.has_kinetic_friction and not m.has_static_friction
                and all(p.state == "kinetic" for p in table.pairs_for(m.name)))
    kin, sta = friction_lookup(name), friction_lookup(name, state="static")
    assert sta.converted and sta.tier == 3
    assert (sta.low, sta.high) == pytest.approx((kin.low / k, kin.high / k))
    # PET's rows do not say which state they are. For a kinetic question each
    # could be kinetic already (keep the top) or static (scale the bottom).
    pet = lookup("pet")
    r = friction_lookup("pet")
    assert (r.low, r.high) == pytest.approx((pet.friction_low * k, pet.friction_high))
    r = friction_lookup("pet", state="static")
    assert (r.low, r.high) == pytest.approx((pet.friction_low, pet.friction_high / k))
    # state="combined" asks for the published rows as they are.
    r = friction_lookup("pet", state="combined")
    assert (r.low, r.high) == (pet.friction_low, pet.friction_high) and not r.converted


def test_a_converted_exact_pair_can_beat_rows_against_other_surfaces(table):
    """The candidate whose rows are nearest the question wins: smallest floor."""
    # Aluminum on aluminum has static rows only; aluminum has kinetic rows
    # against other surfaces. The exact pair, converted, is the nearer evidence.
    r = friction_lookup("aluminum", against="aluminum")
    assert r.tier == 1 and r.match == "pair" and r.converted
    assert r.low == pytest.approx(1.05 * table.spread.kinetic_over_static)
    other = friction_lookup("aluminum", against="glass")
    assert other.tier == 2 and r.floor_rel < other.floor_rel


def test_the_grade_no_longer_multiplies_the_friction_std(table):
    assert table.rules == LookupRules() and not table.rules.grade_factor
    for name in ("wood", "brass", "abs"):
        r = friction_lookup(name)
        old = friction_lookup(name, table=replace(table, rules=replace(table.rules, grade_factor=True)))
        assert old.estimate.std == pytest.approx(GRADE_STD_FACTOR[r.grade] * r.estimate.std)
    # The grade itself is still reported.
    assert friction_lookup("wood").grade == "A" and "grade A" in friction_estimate("wood").note


def test_old_rules_can_be_switched_back_on_for_audits(table):
    """LookupRules exists so each rule's effect can be measured."""
    old = replace(table, rules=LookupRules(both_sides=False, convert_state=False, spread_floor=False,
                                           surface_classes=False, grade_factor=True))
    r = friction_lookup("cardboard", table=old)
    m = lookup("cardboard")
    assert (r.low, r.high) == (m.friction_low, m.friction_high) and r.tier == 3
    assert r.floor_rel == FRICTION_MIN_REL_STD
    a = friction_lookup("abs", against="cotton", table=old)
    assert a.estimate.std == pytest.approx(GRADE_STD_FACTOR["C"] * FRICTION_MIN_REL_STD * a.estimate.mean)


def test_leave_one_source_out_inside_the_table(table):
    """The evidence for the floor & for dropping the grade multiplier: hide
    one source group, answer from the rest, & see how often the hidden rows
    fall inside the stated std."""
    new = selfcheck.leave_one_group_out(table)
    old = selfcheck.leave_one_group_out(table, LookupRules(False, False, False, True))
    n, in1, in2 = selfcheck.coverage(new)
    _, old1, old2 = selfcheck.coverage(old)
    assert n >= 50
    assert in1 >= 0.68 and in2 >= 0.85        # honest on the table's own rows
    assert old1 < 0.6 and old2 < 0.85         # the old std was not
    # Without any grade multiplier, single-source answers are covered at
    # least as well as a calibrated std would be.
    _, c1, _ = selfcheck.coverage([r for r in new if r[3] == "C"])
    assert c1 >= 0.68
    assert "Leave one source group out" in selfcheck.report(table)


def test_density_std_still_uses_the_floor_and_grade():
    # ABS has a single density value. A std of 0 would claim "known exactly".
    abs_, d = lookup("abs"), density_estimate("abs")
    assert abs_.density_low == abs_.density_high
    assert d.std == pytest.approx(GRADE_STD_FACTOR["C"] * DENSITY_MIN_REL_STD * d.mean) and d.std > 0


# ---- everyday surfaces added in B16 ------------------------------------------


def test_everyday_surfaces_have_sourced_entries(table):
    for name, alias, kind in (("carpet", "rug", "fibrous"), ("terry_cloth", "terry towel", "fibrous"),
                              ("concrete", "mortar", "rough_mineral"), ("brick", "clay brick", "rough_mineral"),
                              ("painted_metal", "painted steel", "hard")):
        m = lookup(alias)
        assert m is not None and m.name == name and m.surface_class == kind
        assert m.has_friction and table.pairs_for(name)
        assert friction_lookup(name).tier in (2, 3)
    # Surfaces with no honest source stay out, & get the labelled default.
    for name in ("sand", "grass", "felt"):
        assert lookup(name) is None and friction_estimate(name).source == "default"
    # A plain "towel" is not assumed to be terry cloth (a tea towel is flat cloth).
    assert lookup("towel") is None


def test_rows_promoted_to_new_entries_leave_the_old_ranges_alone(table):
    # Wood on concrete feeds concrete, not wood's any-surface range ...
    row = next(p for p in table.pairs if {p.material_a, p.material_b} == {"wood", "concrete"})
    assert row.applies_to == ("concrete",)
    # ... but it is the exact-pair answer when concrete is named.
    r = friction_lookup("wood", against="concrete", state="static")
    assert r.tier == 1 and (r.low, r.high) == (0.62, 0.62)
    # The painted steel row is about paint: it never feeds the steel entry.
    painted = table.pairs_for("painted_metal")
    assert len(painted) == 1 and "steel" not in painted[0].applies_to
    # Wet carpet rows are recorded & unused.
    wet = [p for p in table.pairs if p.source.key == "hirai2000_carpet" and p.condition == "wet"]
    assert len(wet) == 3 and not any(p.applies_to for p in wet)


def test_terry_cloth_rows_do_not_claim_a_state(table):
    rows = table.pairs_for("terry_cloth")
    assert rows and all(p.state == "unspecified" for p in rows)
    r = friction_lookup("terry cloth")
    assert r.tier == 3 and r.converted and r.high == 0.467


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
