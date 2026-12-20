"""Tests for the outside-ABO evaluation & the material-from-photo experiment
(tracker item B15, second part).

All on tiny made-up data: no network, no downloads, no image encoder.
"""

import io
import math
import struct
import zipfile

import numpy as np
import pytest

from physest.estimator import external, material
from physest.estimator.predict import Predictor
from tests.test_estimator import row
from tests.test_estimator_v2 import FakeEncoder, checkpoint_dir  # noqa: F401 (a fixture)


# ---- frames from the start of a recording (VisPhysQuant) -------------------------

def recording_zip(stored_first=False):
    """A fake .r3d: a zip holding a metadata file, a depth map & two jpg frames."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata", b"{}" * 50)
        z.writestr("rgbd/0.depth", bytes(3000))
        z.writestr("rgbd/0.jpg", b"JPEG-ONE" * 200,
                   compress_type=zipfile.ZIP_STORED if stored_first else zipfile.ZIP_DEFLATED)
        z.writestr("rgbd/1.jpg", b"JPEG-TWO" * 200)
    return buf.getvalue()


def outer_prefix(recording, cut=None, method=zipfile.ZIP_DEFLATED):
    """The first `cut` bytes of an outer zip whose only member is the recording."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        z.writestr("r3d_data/obj_001_scan.r3d", recording)
    return buf.getvalue()[:cut]


@pytest.mark.parametrize("stored_first", [False, True])
@pytest.mark.parametrize("outer", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_frames_are_read_from_a_zip_inside_a_zip(stored_first, outer):
    frames = external.frames_from_prefix(outer_prefix(recording_zip(stored_first), method=outer),
                                         want=5)
    assert [name for name, _ in frames] == ["rgbd/0.jpg", "rgbd/1.jpg"]
    assert frames[0][1] == b"JPEG-ONE" * 200 and frames[1][1] == b"JPEG-TWO" * 200


def test_a_cut_off_prefix_yields_only_the_whole_frames():
    recording = recording_zip(stored_first=True)
    # Stored outer zip: cut it just after the second frame's name, before its data.
    second = recording.index(b"rgbd/1.jpg")
    prefix = outer_prefix(recording, method=zipfile.ZIP_STORED)
    header = 30 + struct.unpack("<H", prefix[26:28])[0] + struct.unpack("<H", prefix[28:30])[0]
    frames = external.frames_from_prefix(prefix[:header + second + 12], want=5)
    assert [name for name, _ in frames] == ["rgbd/0.jpg"]
    assert external.frames_from_prefix(prefix[:header + 20], want=5) == []


# ---- scoring outside ABO -----------------------------------------------------------

def test_cube_dims_has_the_requested_volume():
    dims = external.cube_dims(0.008)
    assert dims == pytest.approx((0.2, 0.2, 0.2))


def test_score_reports_bias_and_coverage():
    true = np.array([1.0, 2.0, 4.0])
    s = external.score(np.log(true * 2), np.full(3, 1.0), true)   # every guess 2x too heavy
    assert s["bias"] == pytest.approx(math.log(2))
    assert s["ALDE"] == pytest.approx(math.log(2))
    assert s["in 68%"] == 1.0                                      # ln 2 < 1 sigma
    assert s["corr"] == pytest.approx(1.0)                         # wrong scale, right order
    c = external.constant_guess(true)
    assert c["ADE"] == pytest.approx((1 + 0 + 2) / 3)              # everyone guessed at 2 kg
    assert c["corr"] == 0.0


def test_external_evaluate_uses_both_heads(checkpoint_dir):  # noqa: F811 (the fixture above)
    folder, _, _, val, emb = checkpoint_dir
    predictor = Predictor(str(folder), encoder=FakeEncoder({}))
    some = val[:20]
    embeddings = {r["item_id"]: emb[r["item_id"]] for r in some}
    masses = {r["item_id"]: r["weight_kg"] for r in some}
    volumes = {r["item_id"]: r["bbox_volume_m3"] for r in some}
    assert [n for n, _ in external.evaluate(predictor, embeddings, masses)][1:] == ["photo only"]
    results = external.evaluate(predictor, embeddings, masses, volumes)
    assert len(results) == 3 and "cube" in results[2][0]
    assert all(0 <= s["in 68%"] <= 1 and s["ALDE"] >= 0 for _, s in results)


# ---- material from the photo --------------------------------------------------------

def test_material_label_maps_abo_text_onto_one_table_name():
    assert material.material_label("Stainless Steel") == "stainless_steel"
    assert material.material_label("Glass | glass") == "glass"
    assert material.material_label("Glass | Stainless Steel") is None   # two materials
    assert material.material_label("unobtainium") is None
    assert material.material_label("") is None and material.material_label(None) is None


def test_top_k_accuracy():
    scores = [[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]
    assert material.top_k_accuracy(scores, [1, 1, 0], 1) == pytest.approx(1 / 3)
    assert material.top_k_accuracy(scores, [1, 1, 0], 2) == pytest.approx(2 / 3)
    assert material.top_k_accuracy(scores, [1, 1, 0], 3) == 1.0


def test_material_cross_validation_learns_a_clear_signal_and_keeps_families_together():
    rng = np.random.default_rng(0)
    names = ["glass", "oak", "steel"]
    assert all(material.material_label(n) for n in names)
    rows, emb, fam = [], {}, {}
    for i in range(240):
        k = [0, 0, 0, 1, 1, 2][i % 6]            # glass is the most common: half of all rows
        item_id = f"m{i:03d}"
        r = row(item_id)
        r["material"] = names[k]
        rows.append(r)
        vec = rng.normal(scale=0.3, size=8)
        vec[k] += 2.0                            # the "photo" gives the material away
        emb[item_id] = vec.astype(np.float32)
        fam[item_id] = f"family{i // 4}"
    unlabelled = row("none")
    unlabelled["material"] = ""
    emb["none"], fam["none"] = np.zeros(8, np.float32), "none"
    out = material.cross_validate(rows + [unlabelled], emb, fam, min_class=10)
    assert out["used"] == 240 and len(out["classes"]) == 3
    assert out["baseline_top1"] == pytest.approx(0.5)
    assert out["top1"] > 0.95 and out["top3"] == 1.0
    assert out["friction_error_guess"] < out["friction_error_baseline"]
    # Every member of a family lands in the same fold.
    assert len({material.fold_of("family3") for _ in range(5)}) == 1
