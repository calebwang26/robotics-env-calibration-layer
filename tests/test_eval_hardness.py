"""Tests for the hardness scoring script (eval/answer_keys/hardness.py, B22).

The scoring is tested on made-up points & a made-up table, so no test here
reads or depends on a measured hardness value. One test checks the shipped
mapping file's form (every point has a decision & a reason); it needs no
dataset file either.
"""

import pytest

from eval.answer_keys import hardness as ev
from eval.answer_keys.mapping import MappingError
from physest.datasets.answer_keys import AnswerKey
from physest.materials import hardness
from tests.test_mechanics import hardness_files

HEAD = "dataset,point,name,material,reason\n"


def point(n, label, scale, value):
    return AnswerKey(dataset="nerf2physics", object_id=f"{label}#{n}", label=label,
                     values={scale: value}, how={scale: "measured: made up for this test"}, info={}, files={})


def mapping_file(tmp_path, body):
    p = tmp_path / "map.csv"
    p.write_text(HEAD + body, encoding="utf-8")
    return str(p)


def test_shipped_mapping_has_a_decision_and_reason_for_all_31_points():
    m = ev.load_mapping()
    assert sorted(m) == list(range(31))
    assert all(reason for _, _, reason in m.values())
    unmapped = [n for n, (_, material, _) in m.items() if material is None]
    by_category = [n for n, (_, material, _) in m.items() if material and material.startswith("category:")]
    assert unmapped == [16, 24] and len(by_category) == 9
    # The moulded "brick" is mapped by what the photo shows, with the reason given.
    assert m[2][1] == "concrete" and "cast concrete" in m[2][2]


def test_scoring_asks_on_the_measured_scale_and_keeps_unmapped_points(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    mapping = ev.load_mapping(mapping_file(tmp_path, (
        "nerf2physics,0,tub,polypropylene,made-up reason\n"
        "nerf2physics,1,tub,category:plastic,made-up reason\n"
        "nerf2physics,2,pan,steel,made-up reason\n"
        "nerf2physics,3,grip,rubber,made-up reason\n"
        "nerf2physics,4,cap,,cannot tell\n")))
    points = [point(0, "tub", "shore_d", 71), point(1, "tub", "shore_d", 60),
              point(2, "pan", "shore_d", 97), point(3, "grip", "shore_a", 55),
              point(4, "cap", "shore_a", 80)]
    scored = ev.score_all(points, mapping, t)
    cases = [s[1] for s in scored]
    assert cases[4] is None and scored[4][2].truth == 80          # counted, not scored
    assert (cases[0].mean, cases[0].error) == (75, 4)             # tier 1: 70 to 80
    assert cases[0].tags["tier"].startswith("1 ") and cases[1].tags["tier"].startswith("5 ")
    assert cases[1].tags["kind"] == "category" and cases[1].mean == 80
    assert cases[2].tags["tier"].startswith("3 ") and cases[2].mean == 95     # the bound
    assert cases[3].tags["scale"] == "shore_a" and cases[3].mean == 50
    # The baseline is the table's own default for that scale, whatever the material.
    d = hardness.hardness_lookup("no such material", "shore_d", t)
    assert all(s[2].mean == d.centre and s[2].std == d.t_std for s in scored[:3])
    assert scored[3][2].mean == hardness.hardness_lookup("no such material", "shore_a", t).centre


@pytest.mark.parametrize("body, message", [
    ("nerf2physics,0,tub,polypropylene,\n", "no reason"),
    ("nerf2physics,0,tub,unobtainium,r\n", "not in the material table"),
    ("nerf2physics,0,tub,category:plasma,r\n", "unknown category"),
    ("nerf2physics,0,tub,polypropylene,r\nnerf2physics,0,tub,abs,r\n", "appears twice"),
    ("nerf2physics,zero,tub,polypropylene,r\n", "row number"),
    ("idpp,0,tub,polypropylene,r\n", "only the nerf2physics"),
])
def test_broken_mapping_is_refused(tmp_path, body, message):
    with pytest.raises(MappingError, match=message):
        ev.load_mapping(mapping_file(tmp_path, body))


def test_a_point_nobody_decided_about_is_an_error(tmp_path):
    t = hardness.load(hardness_files(tmp_path))
    mapping = ev.load_mapping(mapping_file(tmp_path, "nerf2physics,0,tub,polypropylene,r\n"))
    with pytest.raises(MappingError, match="no row in the mapping file"):
        ev.score_all([point(1, "tub", "shore_d", 70)], mapping, t)
    with pytest.raises(MappingError, match="the dataset says"):
        ev.score_all([point(0, "bucket", "shore_d", 70)], mapping, t)
