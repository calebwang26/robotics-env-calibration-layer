"""Tests for the restitution (bounciness) lookup, tracker item B25.

Run with: uv run --locked python -m pytest -q tests/test_restitution.py

No network: the table is two CSV files in physest/materials/. Most tests read
the shipped files. The "broken file" tests copy them to a temporary folder,
damage one cell & check that loading refuses the result.
"""

import csv
import math
import shutil

import pytest

from estimates import KNOWN_UNITS, ObjectEstimate, ParamEstimate, from_dict, to_dict
from physest.materials import MaterialTableError, default_table, restitution_estimate
from physest.materials import restitution as R
from physest.materials.table import DATA_DIR, RANGE_Z, SOURCE_TYPES, SPREAD_MIN_PAIRS

FILES = ("restitution_sources.csv", "restitution_pairs.csv")


@pytest.fixture(scope="module")
def table():
    return R.default_restitution_table()


def _copy(tmp_path):
    for name in FILES:
        shutil.copy(DATA_DIR / name, tmp_path / name)
    return tmp_path


def _edit(folder, line, column, value):
    """Overwrite one cell of the copied pairs file (line 2 is the first data row)."""
    path = folder / "restitution_pairs.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    rows[line - 1][rows[0].index(column)] = value
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


# ---- the files themselves ---------------------------------------------------

def test_shipped_table_loads(table):
    assert len(table.pairs) >= 50
    assert len(table.sources) >= 8
    assert table.spread is not None


def test_every_row_has_a_real_source_and_its_wording(table):
    for p in table.pairs:
        assert p.source.url.startswith("http")
        assert p.source.type in SOURCE_TYPES
        assert p.source.independence_group
        assert p.source_says, "the source's own wording must be recorded"


def test_material_keys_are_the_material_tables_own_names(table):
    names = set(default_table().materials)
    for p in table.pairs:
        assert p.materials, "a row must name at least one table material"
        assert p.materials <= names


def test_values_are_coefficients_between_0_and_1(table):
    for p in table.pairs:
        assert 0 <= p.low <= p.high <= 1
        assert p.geometry in R.GEOMETRIES


def test_rebound_percent_is_converted_with_a_square_root(table):
    """Foam 'resilience' is a height ratio in percent; e is its square root."""
    rows = [p for p in table.pairs if p.published_as == "rebound_percent"]
    assert rows
    for p in rows:
        assert p.low == pytest.approx(math.sqrt(p.published_low / 100))
        assert p.high == pytest.approx(math.sqrt(p.published_high / 100))
    for p in table.pairs:
        if p.published_as == "cor":
            assert (p.low, p.high) == (p.published_low, p.published_high)


def test_rows_kept_out_say_why_and_feed_nothing(table):
    out = [p for p in table.pairs if not p.use]
    assert out
    for p in out:
        assert p.note
        assert p not in table.usable


def test_every_source_is_cited(table):
    assert {p.source.key for p in table.pairs} == set(table.sources)


# ---- broken files are refused ------------------------------------------------

@pytest.mark.parametrize("column, value, message", [
    ("material_a", "unobtainium", "not a name in materials.csv"),
    ("published_high", "1.3", "outside 0 to 1"),
    ("published_low", "abc", "must be a number"),
    ("geometry", "cube_on_cat", "geometry must be one of"),
    ("source", "nobody2020", "unknown source"),
    ("source_says", "", "source_says is empty"),
    ("use", "maybe", "use must be yes or no"),
])
def test_a_damaged_pairs_file_is_refused(tmp_path, column, value, message):
    folder = _copy(tmp_path)
    _edit(folder, 2, column, value)
    with pytest.raises(MaterialTableError, match=message):
        R.load_restitution(folder)


def test_low_above_high_is_refused(tmp_path):
    folder = _copy(tmp_path)
    _edit(folder, 2, "published_low", "0.99")
    _edit(folder, 2, "published_high", "0.5")
    with pytest.raises(MaterialTableError, match="above published_high"):
        R.load_restitution(folder)


def test_a_row_kept_out_without_a_reason_is_refused(tmp_path):
    folder = _copy(tmp_path)
    _edit(folder, 2, "use", "no")
    _edit(folder, 2, "note", "")
    with pytest.raises(MaterialTableError, match="must say why"):
        R.load_restitution(folder)


# ---- the five tiers ------------------------------------------------------------

def test_tier_1_exact_pair():
    r = R.restitution_lookup("glass", against="granite")
    assert (r.tier, r.tier_name) == (1, "exact pair")
    assert r.estimate.source == "material_table"
    assert all(p.materials == {"glass", "granite"} for p in r.rows)
    assert r.estimate.note.startswith("tier 1 of 5 (exact pair)")
    assert r.estimate.reference.startswith("http")


def test_a_pair_is_the_same_whichever_way_round_it_is_asked():
    a = R.restitution_lookup("glass", against="aluminum")
    b = R.restitution_lookup("aluminum", against="glass")
    assert a.tier == b.tier == 1
    assert set(a.rows) == set(b.rows)
    assert a.estimate.mean == b.estimate.mean


def test_aliases_work_for_both_names():
    assert R.restitution_lookup("PMMA", against="aluminium").rows == \
        R.restitution_lookup("acrylic", against="aluminum").rows


def test_tier_2_same_kind_of_surface_and_says_so():
    """No glass-on-marble row; marble is a hard surface, so glass's rows
    against other hard surfaces answer, & the note says which."""
    r = R.restitution_lookup("glass", against="marble")
    assert (r.tier, r.tier_name) == (2, "same surface kind")
    assert "no row against marble" in r.estimate.note
    kinds = {default_table().class_of(p.counter_of("glass")) for p in r.rows}
    assert kinds == {"hard"}


def test_tier_3_material_only():
    r = R.restitution_lookup("glass")
    assert (r.tier, r.tier_name) == (3, "material only")
    assert "counter-body not known" in r.estimate.note


def test_a_soft_counter_body_owns_its_rows(table):
    """Glass on a rubber block (about 0.4) describes rubber, not glass."""
    glass = table.rows_for("glass")
    rubber = table.rows_for("rubber")
    soft_rows = [p for p in table.usable if p.materials == {"glass", "rubber"}]
    assert soft_rows
    assert not set(soft_rows) & set(glass)
    assert set(soft_rows) <= set(rubber)
    # ...but asking for that pair outright still finds them.
    assert R.restitution_lookup("glass", against="rubber").tier == 1
    assert R.restitution_lookup("glass", against="rubber").estimate.mean < \
        R.restitution_lookup("glass").estimate.mean


def test_tier_4_family_derived_is_labelled(table):
    r = R.restitution_lookup("oak")
    assert (r.tier, r.tier_name) == (4, "family-derived")
    assert r.estimate.source == "similar_material"
    assert r.grade == "D"
    assert "DERIVED, not sourced" in r.estimate.note
    assert not table.rows_naming("oak"), "oak must have no row of its own for this test"
    # Derived answers are the widest sourced ones.
    assert r.estimate.std >= R.restitution_lookup("wood").estimate.std


def test_tier_5_default_for_unknown_and_unsourced_materials(table):
    for name in ("unobtainium", "cork", None, 7):
        r = R.restitution_lookup(name)
        assert r.tier == 5
        assert r.estimate.source == "default"
        assert r.estimate.reference is None
    d = R.default_restitution(table)
    low = min(p.low for p in table.usable)
    high = max(p.high for p in table.usable)
    assert d.std == pytest.approx((high - low) / (2 * RANGE_Z))


def test_unknown_counter_body_is_ignored_and_mentioned():
    r = R.restitution_lookup("glass", against="unobtainium")
    assert r.tier == 3
    assert "not in the material table" in r.estimate.note
    assert r.estimate.mean == R.restitution_lookup("glass").estimate.mean


def test_a_known_counter_body_of_an_uncovered_kind_widens_the_answer():
    """Glass has no row against any fibrous surface: same rows, wider std."""
    known = R.restitution_lookup("glass", against="carpet")
    unknown = R.restitution_lookup("glass")
    assert known.tier == unknown.tier == 3
    assert known.estimate.mean == unknown.estimate.mean
    assert known.estimate.std > unknown.estimate.std


# ---- the uncertainty ---------------------------------------------------------

def test_spread_is_measured_from_the_tables_own_rows(table):
    s = table.spread
    for level in R.SPREAD_LEVELS:
        assert s.used[level] in R.SPREAD_LEVELS
        assert s.n_pairs[s.used[level]] >= SPREAD_MIN_PAIRS
        assert 0 < s.d[s.used[level]] < 1
    # Two labs disagree about a pair more than one lab does with itself.
    assert s.d["pair"] > s.d["pair_same_source"]


def test_std_is_never_below_the_measured_floor(table):
    for name in default_table().materials:
        r = R.restitution_lookup(name, table=table)
        if r.tier == 5:
            continue
        assert r.estimate.std >= r.floor - 1e-12
        assert r.estimate.std >= (r.high - r.low) / (2 * RANGE_Z) - 1e-12
        assert 0 <= r.estimate.mean <= 1


def test_std_is_not_a_flat_percentage(table):
    """One published value does not come out as 'known exactly', & the floor
    is an absolute disagreement, not a share of the mean."""
    one_row = [n for n in default_table().materials
               if len(table.rows_for(n)) == 1 and table.rows_for(n)[0].low == table.rows_for(n)[0].high]
    assert len(one_row) >= 2
    stds = {round(R.restitution_lookup(n).estimate.std, 6) for n in one_row}
    means = {round(R.restitution_lookup(n).estimate.mean, 6) for n in one_row}
    assert len(means) > 1 and len(stds) == 1      # same floor, different means
    n = 1
    expect = table.spread.d[table.spread.used["any"]] / math.sqrt(2) * math.sqrt(1 + 1 / n)
    assert stds.pop() == pytest.approx(expect, abs=1e-6)


def test_more_situations_give_a_smaller_floor(table):
    assert table.spread.floor("any", 5) < table.spread.floor("any", 1)


# ---- the output format ---------------------------------------------------------

def test_estimate_fits_the_shared_format():
    est = restitution_estimate("glass", against="steel")
    assert isinstance(est, ParamEstimate)
    assert est.units == KNOWN_UNITS["restitution"] == R.RESTITUTION_UNITS
    obj = ObjectEstimate(id="marble_01", label="glass marble", params={"restitution": est})
    assert from_dict(to_dict(obj)).params["restitution"] == est


def test_every_material_gets_an_answer_with_a_tier_in_its_note():
    for name in default_table().materials:
        est = restitution_estimate(name)
        assert est.note.startswith("tier ")
        assert est.std > 0


def test_summary_prints(capsys, table):
    R._print_summary(table)
    out = capsys.readouterr().out
    assert "disagreement" in out and "Default:" in out
