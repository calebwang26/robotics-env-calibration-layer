"""Tests for the YCB mass run (tracker item B9 part 2, eval/answer_keys/ycb_mass.py).

Nothing here touches the network or the API: the photo archive is built in
memory, the pipeline's output is replaced by small stand-ins, & the only
files read are the two CSVs committed next to the script.

Run with: uv run --locked python -m pytest -q
"""

import io
import os
import tarfile

import pytest

from estimates.format import ObjectEstimate, ParamEstimate
from eval.answer_keys import ycb_mass
from physest.search.fuse import mean_and_std


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ---- YCB: the object list -----------------------------------------------------------

def test_committed_ycb_files_are_consistent():
    products = ycb_mass.load_products()
    table = ycb_mass.ycb.read_csv(ycb_mass.TABLE_PATH)
    assert len(table) == 77 and len(products) == 77       # a decision for every table row
    assert [p["id"] for p in products] == [r["id"] for r in table]
    chosen = ycb_mass.selected(products, table)
    assert len(chosen) == 18
    cracker = next(o for o in chosen if o["scan"] == "003_cracker_box")
    assert cracker["mass_kg"] == pytest.approx(0.411)     # Table 2: 411 g
    assert cracker["dimensions_m"] == pytest.approx((0.060, 0.158, 0.210))
    assert all(o["scan"].startswith(f"{o['id']:03d}_") for o in chosen)


def test_dimensions_from_the_table():
    assert ycb_mass.dimensions_m((60.0, 158.0, 210.0)) == pytest.approx((0.06, 0.158, 0.21))
    # a can: diameter x height -> the diameter is used for both horizontal sides
    assert ycb_mass.dimensions_m((66.0, 101.0)) == pytest.approx((0.066, 0.066, 0.101))
    assert ycb_mass.dimensions_m((75.0,)) is None
    assert ycb_mass.dimensions_m(()) is None


def test_products_file_is_checked(tmp_path):
    head = "id,name,scan,include,reason\n"
    for body, message in [("1,Can,,yes,branded\n", "no scan folder"),
                          ("1,Can,001_can,maybe,branded\n", "'yes' or 'no'"),
                          ("1,Can,001_can,yes,\n", "no reason")]:
        path = str(tmp_path / "p.csv")
        write(path, head + body)
        with pytest.raises(ValueError, match=message):
            ycb_mass.load_products(path)


def test_selected_refuses_an_object_without_a_single_mass():
    products = [{"id": 45, "name": "Nails", "scan": "045_nails", "include": True, "reason": "x"}]
    table = [{"id": 45, "name": "Nails", "mass_g": None, "dims_mm": (), "note": "set"}]
    with pytest.raises(ValueError, match="no single mass"):
        ycb_mass.selected(products, table)


# ---- YCB: photos --------------------------------------------------------------------

def test_parse_photo_name():
    assert ycb_mass.parse_photo_name("003_cracker_box/N2_33.jpg") == (2, 33)
    assert ycb_mass.parse_photo_name("N1_0.jpg") == (1, 0)
    assert ycb_mass.parse_photo_name("N1_0.h5") is None
    assert ycb_mass.parse_photo_name("masks/N1_0_mask.pbm") is None


def test_choose_views_prefers_side_cameras_and_spreads_the_angles():
    names = ["N5_0.jpg", "N1_177.jpg", "N1_180.jpg", "N2_3.jpg", "N1_90.jpg", "N4_270.jpg"]
    # pool = N1 & N2; start at the smallest (camera, angle) = N1_90, then the
    # angle farthest from 90 (N1_180 vs N2_3 vs N1_177: 3 is 87 away, 180 is 90 away)
    assert ycb_mass.choose_views(names, 3) == ["N1_90.jpg", "N1_180.jpg", "N2_3.jpg"]


def test_choose_views_widens_to_higher_cameras_only_when_short():
    names = ["N1_0.jpg", "N3_120.jpg", "N5_240.jpg", "N4_200.jpg"]
    assert ycb_mass.choose_views(names, 2) == ["N1_0.jpg", "N3_120.jpg"]
    assert ycb_mass.choose_views(["N4_10.jpg"], 3) == ["N4_10.jpg"]
    assert ycb_mass.choose_views(["readme.txt"], 3) == []


def test_choose_views_does_not_depend_on_input_order():
    names = ["N1_30.jpg", "N2_200.jpg", "N1_110.jpg", "N2_290.jpg"]
    assert ycb_mass.choose_views(names, 3) == ycb_mass.choose_views(names[::-1], 3)


def make_tgz(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_read_archive_head_survives_a_cut_off_archive():
    # incompressible payloads, so cutting the .tgz really cuts inside a file
    blobs = [os.urandom(4000) for _ in range(3)]
    data = make_tgz([("obj/N1_0.jpg", blobs[0]), ("obj/notes.txt", b"hello"),
                     ("../N2_90.jpg", blobs[1]), ("obj/N3_180.jpg", blobs[2])])
    whole = ycb_mass.read_archive_head(io.BytesIO(data))
    # only photos, keyed by base name (a path in the archive is never trusted)
    assert sorted(whole) == ["N1_0.jpg", "N2_90.jpg", "N3_180.jpg"]
    assert whole["N1_0.jpg"] == blobs[0]
    cut = ycb_mass.read_archive_head(io.BytesIO(data[:len(data) - 3000]))
    assert "N1_0.jpg" in cut and "N3_180.jpg" not in cut    # the unfinished photo is dropped
    assert ycb_mass.read_archive_head(io.BytesIO(b"not a tgz")) == {}


# ---- YCB: the result table ------------------------------------------------------------

class FakeVerdict:
    level = "exact"


class FakeCandidate:
    url = "https://www.example.com/product/1"
    verdict = FakeVerdict()
    specs = None


class FakeDescription:
    brand, model_text = "Acme", "Crackers 16 oz"


class FakeTrace:
    def __init__(self, with_page=True):
        self.description = FakeDescription()
        self.candidates = [FakeCandidate()] if with_page else []
        self.chosen = 0 if with_page else None
        self.flags = []
        self.cost = {"cost_usd": 0.0312}


OBJ = {"id": 3, "name": "Cracker box", "scan": "003_cracker_box", "mass_kg": 0.411,
       "dimensions_m": (0.06, 0.158, 0.21)}


def estimate_with(mass):
    friction_param = ParamEstimate(0.4, 0.2, "dimensionless", "default")
    params = {"friction": friction_param}
    if mass is not None:
        params["mass"] = mass
    return ObjectEstimate(id="003_cracker_box", label="box", dimensions_m=None, params=params)


def test_result_row_with_a_mass():
    mass = ParamEstimate(*mean_and_std(0.453, 0.045), "kg", "exact_match")
    row, case = ycb_mass.result_row(OBJ, estimate_with(mass), FakeTrace())
    assert case.truth == 0.411 and case.mean == pytest.approx(0.453) and case.tags == {"level": "exact"}
    assert ("| Cracker box | Acme / Crackers 16 oz | exact | 453 ± 45 g | 411 g | +10% | "
            "yes | yes | $0.031 | example.com |  |") == row


def test_result_row_scores_the_median_not_the_mean():
    # A page that lists 400 g, held with a 50% spread, is stored as a lognormal
    # with mean 447 g; the row & the score must show the listed 400 g.
    mass = ParamEstimate(*mean_and_std(0.400, 0.200), "kg", "near_match")
    assert mass.mean == pytest.approx(0.447, abs=1e-3)
    row, case = ycb_mass.result_row(OBJ, estimate_with(mass), FakeTrace())
    assert (case.mean, case.std) == pytest.approx((0.400, 0.200))
    assert "| 400 ± 200 g | 411 g | -3% |" in row


def test_result_row_flags_a_far_miss():
    mass = ParamEstimate(0.600, 0.050, "kg", "exact_match")
    trace = FakeTrace()
    trace.flags = ["denser than cardboard allows"]
    row, case = ycb_mass.result_row(OBJ, estimate_with(mass), trace)
    assert "| no | no |" in row and case.z > 2
    assert "more than 2 std from the measured mass FLAG: denser than cardboard allows" in row


def test_result_row_without_a_mass_is_not_scored():
    row, case = ycb_mass.result_row(OBJ, estimate_with(None), FakeTrace(with_page=False))
    assert case is None
    assert "| (none) | 411 g |  | - | - |" in row and "search returned nothing readable" in row


def test_run_scores_search_alone_with_the_estimator_fallback_off(tmp_path, monkeypatch):
    # run_pipeline's default fills a missing mass from the learned estimator;
    # scored here, that would count an estimator answer as a search result.
    from physest.search import pipeline

    monkeypatch.setattr(pipeline, "format_trace", lambda estimate, trace: "trace")
    write(str(tmp_path / "photos" / OBJ["scan"] / "N1_0.jpg"), "")
    seen = {}

    def fake_pipeline(query, **kwargs):
        seen.update(kwargs)
        return estimate_with(None), FakeTrace(with_page=False)

    rows, cases, _ = ycb_mass.run([OBJ], photo_dir=str(tmp_path / "photos"),
                                  trace_dir=str(tmp_path / "traces"),
                                  cache_dir=str(tmp_path / "cache"), pipeline_fn=fake_pipeline)
    assert seen["estimator"] is False
    assert cases == [] and "(none)" in rows[0]
