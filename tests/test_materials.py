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
from physest.materials import (DENSITY_MIN_REL_STD, DENSITY_UNITS, FRICTION_MIN_REL_STD,
                               RANGE_Z, MaterialTableError, default_density,
                               default_friction, default_table, density_estimate,
                               friction_estimate, load_table, lookup, normalise)
from physest.materials.table import DATA_DIR

FILES = ("sources.csv", "friction_pairs.csv", "materials.csv")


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
        assert p.kind in ("static", "kinetic")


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


def test_unused_pair_rows_say_why(table):
    unused = [p for p in table.pairs if not p.applies_to]
    assert unused   # e.g. aluminum on aluminum is recorded but not used
    assert all(p.note for p in unused)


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


# ---- estimates --------------------------------------------------------------


def test_friction_estimate_for_a_known_material(table):
    m = lookup("oak")
    est = friction_estimate("Oak")
    assert isinstance(est, ParamEstimate)
    assert est.source == "material_table"
    assert est.units == "dimensionless" == KNOWN_UNITS["friction"]
    assert est.mean == pytest.approx((m.friction_low + m.friction_high) / 2)
    # The stated interval: the range is mean +- 1.96 std (a central 95%).
    assert est.mean - RANGE_Z * est.std == pytest.approx(m.friction_low)
    assert est.mean + RANGE_Z * est.std == pytest.approx(m.friction_high)
    for s in m.friction_sources:
        assert s.url in est.reference


def test_density_estimate_for_a_known_material():
    m = lookup("oak")
    est = density_estimate("oak")
    assert est.source == "material_table"
    assert est.units == DENSITY_UNITS == "kg/m^3"
    assert est.mean == pytest.approx((m.density_low + m.density_high) / 2)
    assert est.mean + RANGE_Z * est.std == pytest.approx(m.density_high)
    assert est.reference.startswith("https://")


def test_std_floor_when_the_source_gives_one_value():
    # Paper has a single friction value & ABS a single density value. A std of
    # 0 would claim "known exactly", so the floor must apply instead.
    paper, f = lookup("paper"), friction_estimate("paper")
    assert paper.friction_low == paper.friction_high
    assert f.std == pytest.approx(FRICTION_MIN_REL_STD * f.mean) and f.std > 0
    abs_, d = lookup("abs"), density_estimate("abs")
    assert abs_.density_low == abs_.density_high
    assert d.std == pytest.approx(DENSITY_MIN_REL_STD * d.mean) and d.std > 0


def test_every_material_gives_valid_estimates(table):
    for m in table.materials.values():
        f, d = friction_estimate(m.name), density_estimate(m.name)
        assert f.source == ("material_table" if m.has_friction else "default"), m.name
        assert d.source == ("material_table" if m.has_density else "default"), m.name
        assert f.std > 0 and d.std > 0 and f.mean > 0 and d.mean > 0
        assert f.units == "dimensionless" and d.units == "kg/m^3"


def test_unknown_material_gets_the_labelled_default(table):
    f, d = friction_estimate("unobtainium"), density_estimate("unobtainium")
    assert f.source == "default" and d.source == "default"
    assert "default" in f.reference and "unobtainium" in f.reference
    assert isinstance(f, ParamEstimate) and isinstance(d, ParamEstimate)
    # The same numbers whether called by name or directly.
    assert (f.mean, f.std) == (default_friction().mean, default_friction().std)
    assert (d.mean, d.std) == (default_density().mean, default_density().std)
    # "Wide": the default is at least as uncertain as any single material.
    low, high = table.friction_range()
    assert low < f.mean < high
    assert f.std == pytest.approx((high - low) / (2 * RANGE_Z))
    for m in table.materials.values():
        if m.has_friction:
            assert friction_estimate(m.name).std <= f.std, m.name
        if m.has_density:
            assert density_estimate(m.name).std <= d.std, m.name


def test_known_material_without_sourced_friction_falls_back_to_default():
    m = lookup("silicone")
    assert m is not None and not m.has_friction and m.has_density
    f = friction_estimate("silicone")
    assert f.source == "default" and "silicone" in f.reference
    assert density_estimate("silicone").source == "material_table"
    # ...& the other way round: corrugated cardboard has friction, no density.
    assert friction_estimate("cardboard box").source == "material_table"
    assert density_estimate("cardboard box").source == "default"


def test_borrowed_friction_matches_the_entry_it_borrows_from():
    assert lookup("pine").friction_as == "wood"
    assert friction_estimate("pine") == friction_estimate("wood")
    assert friction_estimate("granite") == friction_estimate("stone")


def test_estimates_pass_the_shared_format_checks(tmp_path):
    """Put the estimates in an ObjectEstimate & round-trip it through JSON."""
    for name in ("oak", "silicone", "unobtainium"):
        est = ObjectEstimate(
            id="obj_1", label=f"{name} block", dimensions_m=(0.1, 0.1, 0.05),
            # "friction" is one of the four fixed-unit parameters, so this
            # constructor rejects it unless the units are "dimensionless".
            # "density" is an extra parameter with its own units.
            params={"friction": friction_estimate(name), "density": density_estimate(name)})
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
    # a friction number that the pair rows don't support
    ("materials.csv", ("name", "oak"), "friction_high", "0.9", "envelope of its pair rows"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "applies_to", "marble", "no pair row applies"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "applies_to", "ceramic;nonesuch", "unknown material"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "source", "", "exactly one source"),
    ("friction_pairs.csv", ("surface_a", "smooth ceramic tile"), "kind", "rolling", "static"),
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
