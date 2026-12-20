"""Tests for the answer-key evaluation (tracker item B9, eval/answer_keys/).

Nothing here touches the network, the API or downloaded data: measurements
are made up in the test & the material table is the one that ships in the
repo.

Run with: uv run --locked python -m pytest -q
"""

import os

import pytest

from eval.answer_keys import friction, mapping, scoring
from eval.answer_keys.scoring import Case
from physest import materials


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ---- scoring: one case ---------------------------------------------------------

def test_case_errors():
    c = Case("x", truth=0.5, mean=0.6, std=0.2)
    assert c.error == pytest.approx(0.1)       # signed: guess too high
    assert c.abs_error == pytest.approx(0.1)
    assert c.rel_error == pytest.approx(0.2)   # 0.1 off on 0.5
    assert c.z == pytest.approx(0.5)           # half a std away
    assert Case("x", truth=0.5, mean=0.3, std=0.2).error == pytest.approx(-0.2)


@pytest.mark.parametrize("kwargs, message", [
    (dict(truth=0.0, mean=0.1, std=0.1), "truth is 0"),
    (dict(truth=0.2, mean=0.1, std=0.0), "std must be positive"),
    (dict(truth=0.2, mean=float("nan"), std=0.1), "not a finite number"),
])
def test_unscorable_cases_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        scoring.summarise([Case("bad", **kwargs)])


# ---- scoring: summaries --------------------------------------------------------

def test_summarise_counts_and_averages():
    cases = [Case("a", truth=1.0, mean=1.1, std=0.2),    # 0.5 std off: inside 1 & 2
             Case("b", truth=1.0, mean=0.7, std=0.2),    # 1.5 std off: inside 2 only
             Case("c", truth=2.0, mean=3.0, std=0.2)]    # 5 std off: outside both
    s = scoring.summarise(cases)
    assert s["n"] == 3
    assert s["mae"] == pytest.approx((0.1 + 0.3 + 1.0) / 3)
    assert s["mean_rel_error"] == pytest.approx((0.1 + 0.3 + 0.5) / 3)
    assert s["bias"] == pytest.approx((0.1 - 0.3 + 1.0) / 3)
    assert (s["n_within_1"], s["n_within_2"]) == (1, 2)
    assert s["within_1"] == pytest.approx(1 / 3)
    assert s["within_2"] == pytest.approx(2 / 3)


def test_truth_exactly_on_the_edge_counts_as_inside():
    s = scoring.summarise([Case("edge", truth=1.0, mean=1.5, std=0.5)])
    assert s["n_within_1"] == 1


def test_summarise_of_nothing_has_no_statistics():
    s = scoring.summarise([])
    assert s["n"] == 0 and s["mae"] is None and s["within_1"] is None
    assert "| 0 |" in scoring.summary_row("empty", s)   # still printable


def test_breakdown_groups_by_tag():
    cases = [Case("a", 1.0, 1.1, 0.2, {"tier": 2}), Case("b", 1.0, 1.5, 0.2, {"tier": 3}),
             Case("c", 1.0, 0.9, 0.2, {"tier": 2}), Case("d", 1.0, 1.0, 0.2)]
    parts = scoring.breakdown(cases, "tier")
    assert list(parts) == [2, 3, None]          # untagged cases last, under None
    assert parts[2]["n"] == 2 and parts[3]["n"] == 1 and parts[None]["n"] == 1
    assert parts[3]["mae"] == pytest.approx(0.5)


def test_worst_orders_by_absolute_error():
    cases = [Case("small", 1.0, 1.1, 0.2), Case("big", 1.0, 0.2, 0.2), Case("mid", 1.0, 1.4, 0.2)]
    assert [c.label for c in scoring.worst(cases, 2)] == ["big", "mid"]


def test_share_interval_is_wide_for_few_cases():
    low, high = scoring.share_interval(5, 6)
    assert low < 0.5 and high > 0.95            # "5 of 6" pins down very little
    low, high = scoring.share_interval(500, 600)
    assert 0.79 < low < 0.833 < high < 0.87
    assert scoring.share_interval(0, 0) == (None, None)


def test_rank_correlation():
    assert scoring.rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert scoring.rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # only the order matters, not the values
    assert scoring.rank_correlation([0.1, 0.2, 0.9], [5, 6, 7]) == pytest.approx(1.0)
    assert scoring.rank_correlation([1, 2, 3], [7, 7, 7]) is None   # a constant list
    assert scoring.rank_correlation([1], [1]) is None
    with pytest.raises(ValueError):
        scoring.rank_correlation([1, 2], [1])


def test_summary_table_is_markdown():
    text = scoring.summary_table("estimator", [("table", scoring.summarise(
        [Case("a", 0.5, 0.6, 0.2)]))])
    lines = text.splitlines()
    assert lines[0].startswith("| estimator | n |") and lines[1].startswith("|---")
    assert "| table | 1 | 0.100 | 20% | +0.100 | 1/1 (100%) | 1/1 (100%) |" == lines[2]


# ---- the mapping file ------------------------------------------------------------

HEADER = "dataset,role,name,material,reason\n"


def test_mapping_loads_and_uses_the_tables_own_names(tmp_path):
    path = str(tmp_path / "m.csv")
    write(path, HEADER +
          "d,object,brick,ABS,\"LEGO is ABS\"\n"            # an alias, upper case
          "d,surface,towel,cloth,a towel is cloth\n"        # alias of 'fabric'
          "d,surface,mystery,,nobody says what it is\n")
    m = mapping.load_mapping(path)
    assert m[("d", "object", "brick")].material == "abs"
    assert m[("d", "surface", "towel")].material == "fabric"
    row = mapping.resolve(m, "d", "surface", "mystery")
    assert row.material is None and not row.mapped and row.reason


@pytest.mark.parametrize("body, message", [
    ("d,object,x,wood,\n", "no reason"),
    ("d,object,x,unobtainium,made up\n", "not in the material table"),
    ("d,thing,x,wood,bad role\n", "role must be"),
    ("d,object,x,wood,one\nd,object,x,oak,two\n", "appears twice"),
    (",object,x,wood,no dataset\n", "dataset & name are required"),
])
def test_mapping_rejects_bad_rows(tmp_path, body, message):
    path = str(tmp_path / "m.csv")
    write(path, HEADER + body)
    with pytest.raises(mapping.MappingError, match=message):
        mapping.load_mapping(path)


def test_mapping_rejects_wrong_columns(tmp_path):
    path = str(tmp_path / "m.csv")
    write(path, "dataset,name,material\nd,x,wood\n")
    with pytest.raises(mapping.MappingError, match="columns must be"):
        mapping.load_mapping(path)


def test_a_name_without_a_row_is_an_error_not_a_skip():
    with pytest.raises(mapping.MappingError, match="no mapping row"):
        mapping.resolve({}, "d", "object", "never-seen")


def test_committed_mapping_is_valid_and_complete():
    """The real file loads, & covers every name the three datasets use."""
    m = mapping.load_mapping()
    names = {
        ("idpp", "object"): ["disk", "lego", "paper-box", "pencil-box", "wooden-box"],
        ("idpp", "surface"): ["gray-towel", "kitchen-paper", "plastic-paperboard",
                              "red-towel", "table", "table-cloth"],
        ("nerf2physics", "object"): ["felt pad"],
        ("nerf2physics", "surface"): ["drawer", "gray_mat", "cardboard", "brick", "carpet",
                                      "table"],
        ("smdra", "object"): ["probe"],
        ("smdra", "surface"): ["carpet", "grass", "wood", "concrete", "sand", "rubber",
                               "stainless steel", "cardboard"],
    }
    for (dataset, role), wanted in names.items():
        for name in wanted:
            assert mapping.resolve(m, dataset, role, name).reason
    assert len(m) == sum(len(v) for v in names.values())   # & nothing extra
    assert any(not r.mapped for r in m.values())            # unmapped rows are kept


# ---- asking the table --------------------------------------------------------------

def tiny_mapping(tmp_path):
    path = str(tmp_path / "m.csv")
    write(path, HEADER +
          "t,object,block,oak,test\n"
          "t,object,blob,,unknown stuff\n"
          "t,surface,iron plate,cast iron,test\n"
          "t,surface,goo,,unknown stuff\n")
    return mapping.load_mapping(path)


def test_score_one_asks_about_the_object_against_the_surface(tmp_path):
    m = friction.Measurement("t", "block", "iron plate", truth=0.5, state="kinetic")
    s = friction.score_one(m, tiny_mapping(tmp_path))
    want = materials.friction_lookup("oak", against="cast iron", state="kinetic")
    assert s.query == "oak against cast_iron"
    assert s.case.mean == want.estimate.mean and s.case.std == want.estimate.std
    assert s.case.tags["tier"] == want.tier == 1      # the table has this exact pair
    assert s.case.tags["subject"] == "object" and s.case.tags["against_known"]
    assert s.case.truth == 0.5 and s.case.label == "block on iron plate"


def test_score_one_can_prefer_the_surface(tmp_path):
    m = friction.Measurement("t", "block", "iron plate", truth=0.5, state="kinetic")
    s = friction.score_one(m, tiny_mapping(tmp_path), subject="surface")
    assert s.query == "cast_iron against oak" and s.case.tags["subject"] == "surface"
    with pytest.raises(ValueError):
        friction.score_one(m, tiny_mapping(tmp_path), subject="both")


def test_score_one_falls_back_to_the_surface_when_the_object_is_unmapped(tmp_path):
    m = friction.Measurement("t", "blob", "iron plate", truth=0.3, state="static")
    s = friction.score_one(m, tiny_mapping(tmp_path))
    want = materials.friction_lookup("cast iron", state="static")
    assert s.query == "cast_iron" and s.case.tags["subject"] == "surface"
    assert not s.case.tags["against_known"]
    assert s.case.mean == want.estimate.mean          # the static answer, as asked


def test_score_one_leaves_unmappable_pairs_unscored(tmp_path):
    m = friction.Measurement("t", "blob", "goo", truth=0.3, state="kinetic")
    s = friction.score_one(m, tiny_mapping(tmp_path))
    assert s.case is None and "unknown stuff" in s.unmapped_why
    # the baseline needs no mapping, so it is still there
    default = materials.default_friction(state="kinetic")
    assert s.baseline.mean == default.mean and s.baseline.std == default.std


def test_baseline_uses_the_default_for_the_state_asked(tmp_path):
    for state in ("kinetic", "static", "combined"):
        m = friction.Measurement("t", "block", "goo", truth=0.3, state=state)
        s = friction.score_one(m, tiny_mapping(tmp_path))
        assert s.baseline.mean == materials.default_friction(state=state).mean


def test_dataset_report_counts_mapped_and_lists_unmapped(tmp_path):
    mp = tiny_mapping(tmp_path)
    friction.DATASET_STATE["t"] = ("kinetic", "test")
    friction.DATASET_TITLES["t"] = "Test set"
    try:
        scored = friction.score_all(
            [friction.Measurement("t", "block", "iron plate", 0.5, "kinetic"),
             friction.Measurement("t", "blob", "goo", 0.3, "kinetic")], mp)
        text = friction.dataset_report("t", scored)
    finally:
        del friction.DATASET_STATE["t"], friction.DATASET_TITLES["t"]
    assert "Mapped: **1 of 2**" in text
    assert "Unmapped, not scored: blob on goo (0.300)" in text
    assert "| blob on goo | 0.300 | (unmapped) |" in text
    assert "cast iron on oak, kinetic, 0.49 [et_friction]" in text   # the row behind the answer
    assert "| default, all cases | 2 |" in text
