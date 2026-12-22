"""Tests for the support-surface scoring code (B24): eval/surface/.

No network, no API & no downloaded data: the answers are hand-built
SurfaceEstimates & the truths come from the mapping files in the repo.
"""

import pytest

from eval.answer_keys.mapping import load_mapping
from eval.surface import fetch
from eval.surface import friction as fr
from eval.surface import recognition as rec
from physest import materials
from physest.surface import UNKNOWN_SURFACE, SurfaceCandidate, SurfaceEstimate


def est(*cands, classes=None):
    """A SurfaceEstimate from (material, confidence) pairs."""
    table = materials.default_table()
    cs = tuple(SurfaceCandidate(m, table.class_of(m), c) for m, c in cands)
    by_class = {}
    for c in cs:
        by_class[c.surface_class] = by_class.get(c.surface_class, 0.0) + c.confidence
    by_class.update(classes or {})
    ranked = tuple(sorted(by_class.items(), key=lambda kv: -kv[1]))
    return SurfaceEstimate(candidates=cs, classes=ranked, unknown=1 - sum(by_class.values()))


def item(name, material=None, surface_class=None, category=None, n=0):
    truth = rec.truth_of(materials.default_table(), material, surface_class, category)
    return rec.Item("test", f"{name}_{n}", name, "nowhere.jpg", None, truth)


# ---------- truths ----------

def test_minc_mapping_agrees_with_the_table_and_covers_the_fetched_classes():
    truths = rec.load_minc_mapping()
    assert set(truths) == set(fetch.MINC_CLASSES)
    assert truths["carpet"] == rec.Truth("carpet", "fabric", "fibrous")
    assert truths["tile"].material == "ceramic"
    # No generic metal or plastic entry: scored at category & class level only.
    assert truths["metal"] == rec.Truth(None, "metal", "hard")
    assert truths["plastic"].material is None


def test_minc_mapping_rejects_a_row_that_contradicts_the_table(tmp_path):
    bad = tmp_path / "m.csv"
    bad.write_text("minc_label,material,category,surface_class,reason\n"
                   "carpet,carpet,fabric,hard,wrong class\n")
    with pytest.raises(ValueError, match="disagrees"):
        rec.load_minc_mapping(str(bad))


def test_answer_key_surfaces_get_their_truth_from_the_friction_mapping():
    table, mapping = materials.default_table(), load_mapping()
    assert rec.mapping_truth(mapping, table, "idpp", "gray-towel") == \
        rec.Truth("fabric", "fabric", "fibrous")
    assert rec.mapping_truth(mapping, table, "idpp", "table-cloth") == rec.Truth(None, None, None)
    # NeRF2Physics' table: no entry, but certainly a hard surface.
    assert rec.mapping_truth(mapping, table, "nerf2physics", "table") == \
        rec.Truth(None, None, "hard")


# ---------- recognition scoring ----------

def test_ranked_orders_categories_by_summed_confidence():
    e = est(("glass", 0.3), ("oak", 0.25), ("pine", 0.25))
    assert rec.ranked(e, "material") == ["glass", "oak", "pine"]
    assert rec.ranked(e, "category") == ["wood", "glass"]      # 0.5 beats 0.3
    assert rec.ranked(e, "class") == ["hard"]
    assert rec.ranked(None, "material") == [] and rec.ranked(UNKNOWN_SURFACE, "class") == []


def test_accuracy_top1_top3_and_levels():
    pairs = [
        (item("wood", "wood"), est(("wood", 0.6), ("laminate", 0.2))),           # right
        (item("wood", "wood", n=1), est(("laminate", 0.5), ("wood", 0.3))),      # top-3 only
        (item("carpet", "carpet"), est(("fabric", 0.8))),                        # category only
        (item("brick", "brick"), None),                                          # no answer
        (item("metal", None, "hard", "metal"), est(("steel", 0.9))),             # no material truth
    ]
    assert rec.accuracy(pairs, "material", 1) == (1, 4)
    assert rec.accuracy(pairs, "material", 3) == (2, 4)
    assert rec.accuracy(pairs, "category", 1) == (3, 5)
    assert rec.accuracy(pairs, "class", 1) == (4, 5)


def test_baseline_answers_the_most_common_truths():
    items = [item("wood", "wood", n=n) for n in range(3)] + [item("carpet", "carpet"),
                                                              item("glass", "glass"),
                                                              item("x", None, "hard")]
    assert rec.baseline(items, "material", 1) == (3, 5)
    assert rec.baseline(items, "material", 3) == (5, 5)
    assert rec.baseline(items, "class", 1) == (5, 6)       # hard: 3 wood + glass + x


def test_confusion_counts_top_answers_and_no_answers():
    pairs = [(item("wood", "wood"), est(("wood", 0.6))),
             (item("wood", "wood", n=1), est(("laminate", 0.6))),
             (item("wood", "wood", n=2), None)]
    conf = rec.confusion(pairs, "category")
    assert conf == {"wood": {"wood": 1, "composite": 1, rec.NONE: 1}}
    text = rec.confusion_table(pairs, "category")
    assert "**1**" in text and rec.NONE in text
    assert "wood" in rec.accuracy_table(pairs) or "material" in rec.accuracy_table(pairs)
    assert "1/3" in rec.by_name_table(pairs)


# ---------- which photos ----------

def test_clip_id_is_read_from_both_zip_naming_styles():
    assert fetch.clip_id_of("folder/lego_gray-towel_c1_2_rgb.mp4") == "lego_gray-towel_c1_2"
    long = "x/video_7_id_0_friction_test_test_test_0.385_wooden-box_table_c2_1_rgb.mp4"
    assert fetch.clip_id_of(long) == "wooden-box_table_c2_1"
    assert fetch.clip_id_of("folder/lego_gray-towel_c1_2_red2.mp4") is None


def test_choose_clips_takes_the_lowest_take_per_object_surface_camera():
    clips = ["lego_table_c1_3", "lego_table_c1_2", "lego_table_c2_1", "disk_table_c1_10",
             "disk_table_c1_9"]
    assert fetch.choose_clips(clips) == ["disk_table_c1_9", "lego_table_c1_2", "lego_table_c2_1"]


def test_photo_for_prefers_the_pairs_own_clip_then_borrows_the_surface():
    clips = ["lego_table_c2_1", "lego_table_c1_2", "disk_red-towel_c1_1"]
    assert fr.photo_for("lego", "table", clips) == ("lego_table_c1_2", False)
    assert fr.photo_for("wooden-box", "red-towel", clips) == ("disk_red-towel_c1_1", True)
    assert fr.photo_for("lego", "gray-towel", clips) == (None, False)


# ---------- friction, three ways ----------

def test_given_surface_puts_all_confidence_on_the_truth():
    s = fr.given_surface("fabric")
    assert s.top_materials() == ("fabric",) and s.unknown == 0.0 and s.classes == (("fibrous", 1.0),)
    assert fr.given_surface(None) is UNKNOWN_SURFACE


def test_score_pair_three_ways_match_the_plain_table_lookups():
    pair = fr.Pair("idpp", "lego", "gray-towel", 0.544, "abs", "fabric", "lego_gray-towel_c1_1")
    s = fr.score_pair(pair, est(("fabric", 1.0)))
    unknown = materials.friction_estimate("abs")
    given = materials.friction_estimate("abs", against="fabric")
    assert s["unknown"][0].mean == pytest.approx(unknown.mean)
    assert s["given"][0].mean == pytest.approx(given.mean)
    assert s["given"][0].std == pytest.approx(given.std)
    # Recognised perfectly = given; not recognised at all = unknown.
    assert s["recognised"][0].mean == pytest.approx(given.mean)
    none = fr.score_pair(pair, None)
    assert none["recognised"][0].mean == pytest.approx(unknown.mean)
    assert none["recognised"][1].fell_back


def test_score_pair_with_unmapped_object_and_surface_is_the_default_three_times():
    pair = fr.Pair("idpp", "disk", "table-cloth", 0.2, None, None, None)
    s = fr.score_pair(pair, None)
    default = materials.default_friction()
    assert {round(s[w][0].mean, 6) for w in fr.WAYS} == {round(default.mean, 6)}


def test_summary_and_case_tables_render():
    pair = fr.Pair("idpp", "lego", "gray-towel", 0.544, "abs", "fabric", "clip", borrowed=True)
    answer = est(("fabric", 0.9))
    scored = [(pair, fr.score_pair(pair, answer))]
    text = fr.summary_table(scored)
    assert all(w in text for w in fr.WAYS) and "| 1 |" in text
    assert "0 | -" in fr.summary_table(scored, keep=lambda p: False)
    # ABS has one row, but the towel's own rows count too (B37), so it moves closer.
    assert "| recognised vs unknown | 1 | 0 | 0 |" in fr.closer_table(scored)
    table = fr.case_table(scored, {("idpp", "clip"): answer})
    assert "fabric 0.90" in table and "another object" in table
