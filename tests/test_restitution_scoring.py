"""Tests for eval/answer_keys/restitution.py (tracker item B25): the held-out
files are well formed & the scoring arithmetic does what the rules say. They
use made-up truths wherever a number is checked, so the tests themselves never
depend on how the real table scores. No network."""

import pytest

from eval.answer_keys import mapping as mapping_mod
from eval.answer_keys import restitution as rs
from eval.answer_keys import scoring
from physest.materials import restitution as rest

HEADER = ",".join(rs.COLUMNS) + "\n"
MAP_HEADER = "dataset,role,name,material,reason\n"


def test_shipped_cases_load_and_have_the_counts_the_rules_state():
    held = rs.load_cases()
    assert len(held) == 22
    direct = [h for h in held if h.measurement == "rebound_height"]
    assert len(direct) == 21 and sum(h.object_kind == "solid" for h in direct) == 4
    assert {h.dataset for h in held} == {"bennett2005", "haron2012", "chanda2026", "acosta2021"}
    haron = next(h for h in held if h.case == "haron_golf_steel")
    assert len(haron.values) == 5 and haron.truth == pytest.approx(0.8936)


def test_every_case_has_a_mapping_decision_and_no_row_is_spare():
    held = rs.load_cases()
    mapping = mapping_mod.load_mapping(rs.MAPPING_PATH)
    used = set()
    for h in held:
        for role, name in (("object", h.object), ("surface", h.surface)):
            mapping_mod.resolve(mapping, h.dataset, role, name)     # raises if missing
            used.add((h.dataset, role, name))
    assert used == set(mapping)


def test_held_out_sources_are_not_table_sources():
    table = rest.default_restitution_table()
    held = rs.load_cases()
    assert not ({h.dataset for h in held} & set(table.sources))
    urls = " ".join(s.url for s in table.sources.values())
    for marker in ("hypertextbook", "1757-899X/36/1/012038", "rs-11184187", "2110.00541"):
        assert marker not in urls


@pytest.mark.parametrize("bad_row, message", [
    ("a,d,ball,floor,squishy,rebound_height,1,0.5,words\n", "object_kind"),
    ("a,d,ball,floor,solid,guessed,1,0.5,words\n", "measurement"),
    ("a,d,ball,floor,solid,rebound_height,1,0.5,\n", "wording"),
    ("a,d,ball,floor,solid,rebound_height,1,1.5,words\n", "coefficients"),
])
def test_damaged_case_files_are_refused(tmp_path, bad_row, message):
    path = tmp_path / "cases.csv"
    path.write_text(HEADER + bad_row, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        rs.load_cases(path)


def test_duplicate_case_is_refused(tmp_path):
    row = "a,d,ball,floor,solid,rebound_height,1,0.5,words\n"
    path = tmp_path / "cases.csv"
    path.write_text(HEADER + row + row, encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        rs.load_cases(path)


def _fake_files(tmp_path):
    cases = tmp_path / "cases.csv"
    cases.write_text(
        HEADER
        + "one,made_up,glass thing,granite slab,solid,rebound_height,1,0.5;0.7,words\n"
        + "two,made_up,mystery thing,granite slab,structured,rebound_height,1,0.4,words\n"
        + "three,made_up,mystery thing,mystery floor,structured,rebound_height,1,0.4,words\n"
        + "four,made_up,glass thing,mystery floor,solid,fitted,,0.3,words\n", encoding="utf-8")
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        MAP_HEADER
        + "made_up,object,glass thing,glass,says glass\n"
        + "made_up,object,mystery thing,,not stated\n"
        + "made_up,surface,granite slab,granite,says granite\n"
        + "made_up,surface,mystery floor,,not stated\n", encoding="utf-8")
    return cases, mapping


def test_cases_are_asked_as_the_rules_say(tmp_path):
    cases_path, mapping_path = _fake_files(tmp_path)
    table = rest.default_restitution_table()
    held = rs.load_cases(cases_path)
    mapping = mapping_mod.load_mapping(mapping_path)
    cases, unmapped = rs.build_cases(table, held, mapping)
    by = {c.tags["case"]: c for c in cases}
    assert by["one"].truth == pytest.approx(0.6)                       # rule 1: mean of heights
    assert by["one"].tags["asked"] == "object on surface" and by["one"].tags["tier"] == 1
    assert by["one"].mean == rest.restitution_estimate("glass", against="granite").mean
    assert by["two"].tags["asked"] == "surface only"                   # rule 3
    assert by["two"].mean == rest.restitution_estimate("granite").mean
    assert by["four"].tags["asked"] == "object only"
    assert [h.case for h in unmapped] == ["three"]


def test_report_runs_on_made_up_cases(tmp_path):
    cases_path, mapping_path = _fake_files(tmp_path)
    text = rs.build_report(cases_path=cases_path, mapping_path=mapping_path)
    assert "Headline" in text and "(fitted)" in text and "unmapped" in text
    assert "table without the vendor page" in text


def test_spare_mapping_rows_are_refused(tmp_path):
    cases_path, mapping_path = _fake_files(tmp_path)
    with open(mapping_path, "a", encoding="utf-8") as f:
        f.write("made_up,object,nobody,glass,spare\n")
    with pytest.raises(ValueError, match="no case uses"):
        rs.build_report(cases_path=cases_path, mapping_path=mapping_path)


def test_table_without_drops_rows_and_remeasures():
    table = rest.default_restitution_table()
    cut = rs.table_without(table, lambda s: s.key == "samaterials")
    assert "samaterials" not in cut.sources
    assert all(p.source.key != "samaterials" for p in cut.pairs)
    assert len(cut.pairs) == len(table.pairs) - 10
    assert cut.spread is not None and cut.spread is not table.spread
    # Concrete's only rows were the vendor's, so it falls to the default.
    assert rest.restitution_lookup("concrete", table=table).tier == 3
    assert rest.restitution_lookup("concrete", table=cut).tier == 5


def test_reading_follows_the_pre_set_margins():
    def summary(mae, in1, in2, n=20):
        return {"n": n, "mae": mae, "n_within_1": in1, "n_within_2": in2}
    assert rs.reading(summary(0.10, 14, 19), summary(0.15, 0, 0))["verdict"] == "helps"
    assert rs.reading(summary(0.14, 14, 19), summary(0.15, 0, 0))["verdict"] == "no better"
    assert rs.reading(summary(0.16, 14, 19), summary(0.15, 0, 0))["verdict"] == "no better"
    assert rs.reading(summary(0.18, 14, 19), summary(0.15, 0, 0))["verdict"] == "worse"
    assert not rs.reading(summary(0.1, 14, 19), summary(0.15, 0, 0))["overconfident"]
    assert rs.reading(summary(0.1, 4, 10), summary(0.15, 0, 0))["overconfident"]
    assert rs.reading(summary(0.1, 3, 4, n=4), summary(0.15, 0, 0))["anecdote"]


def test_fixed_guess_keeps_the_truths():
    cases = [scoring.Case("a", 0.4, 0.9, 0.1, {"k": 1})]
    flat = rs.with_guess(cases, rs.FLAT_MEAN, rs.FLAT_STD)
    assert flat[0].truth == 0.4 and flat[0].mean == 0.5 and flat[0].tags == {"k": 1}
    assert rs.FLAT_STD == pytest.approx(0.2887, abs=1e-4)


def test_report_runs_on_the_shipped_files():
    # A smoke test added after the one scoring run: the report still builds &
    # still covers every case. It pins no score.
    text = rs.build_report()
    assert "22 (21 scored with a measured rebound, 1 fitted, 0 unmapped)" in text
    assert text.count("(bennett2005)") == 9 and "(fitted)" in text
