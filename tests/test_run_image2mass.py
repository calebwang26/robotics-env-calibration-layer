"""Tests for the image2mass experiment's helpers (tracker item B20).

Made-up rows & embeddings only: no image2mass data, no network, no encoder.
"""

import io
import pickle
import zipfile

import numpy as np
import pytest
from PIL import Image

from physest.datasets import image2mass
from physest.datasets.answer_keys import AnswerKey
from physest.estimator import embed_image2mass
from physest.estimator import run_image2mass as run
from physest.estimator.predict import HEAD_WITH_SIZE, Predictor
from tests.test_estimator_v2 import checkpoint_dir  # noqa: F401  (a pytest fixture)

HOW = {k: "measured: made up" for k in ("mass", "size_x_m", "size_y_m", "size_z_m", "density_kg_m3")}


def key(oid, kg, dims, images=()):
    return AnswerKey("made_up", oid, values={"mass": kg, "size_x_m": dims[0], "size_y_m": dims[1],
                                             "size_z_m": dims[2], "density_kg_m3": kg / np.prod(dims)},
                     how=HOW, files={"images": tuple(images)})


def test_as_rows_adds_the_blank_fields_the_estimator_reads():
    row = run.as_rows([{"item_id": "i2m_train_1", "weight_kg": 0.5, "split": "train"}])[0]
    assert row["product_type"] == "" and row["abo500_split"] == "" and row["name"] == ""
    assert row["weight_kg"] == 0.5 and row["split"] == "train"


def test_object_rows_and_per_photo_rows():
    recs = [key("mug", 0.3, (0.1, 0.1, 0.1), ["photos/mug_1.jpg", "photos/mug_2.jpg"]),
            key("hammer", 0.6, (0.3, 0.1, 0.03), ["photos/hammer_1.jpg"])]
    rows = run.object_rows(recs, "household", lambda r: "tools")
    assert rows[0]["item_id"] == "mug" and rows[0]["density_kg_m3"] == pytest.approx(300.0)
    assert rows[1]["length_m"] == 0.3 and rows[1]["category"] == "tools" and rows[1]["dataset"] == "household"
    photo_rows, paths = run.per_photo_rows(rows, recs)
    assert [r["item_id"] for r in photo_rows] == ["mug_1", "mug_2", "hammer_1"]
    assert photo_rows[1]["object"] == "mug" and photo_rows[1]["weight_kg"] == 0.3
    assert paths["hammer_1"] == "photos/hammer_1.jpg"


def test_nearest_is_the_highest_cosine_similarity():
    emb = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 2.0]), "q": np.array([3.0, 3.0]), "r": np.array([0.0, -1.0])}
    sims = run.nearest([{"item_id": "q"}, {"item_id": "r"}], [{"item_id": "a"}, {"item_id": "b"}], emb)
    assert sims == pytest.approx([2 ** -0.5, 0.0])


def box_rows(densities, side=0.1):
    return [{"item_id": f"o{i}", "product_type": "", "weight_kg": d * side ** 3, "length_m": side,
             "width_m": side, "height_m": side, "density_kg_m3": d} for i, d in enumerate(densities)]


def test_constant_density_is_perfect_when_every_object_has_the_same_density():
    rows = box_rows([500.0] * 5)
    for i, r in enumerate(rows):                     # different sizes, same density
        r["length_m"] = 0.1 * (i + 1)
        r["weight_kg"] = 500.0 * r["length_m"] * 0.01
    assert run.constant_density(rows)["ALDE"] == pytest.approx(0.0, abs=1e-9)
    mixed = run.constant_density(box_rows([100.0, 1000.0, 10000.0]))
    assert mixed["ALDE"] == pytest.approx(2 * np.log(10) / 3)


class FixedBundle:
    """Stands in for a Predictor: its with-size head predicts a density that
    is the true one raised to `power` (1 = perfect, 0 = same for everything)."""

    def __init__(self, power):
        outer = self

        class Head:
            def predict_log_mass(self, rows, embeddings=None):
                d = np.array([r["density_kg_m3"] for r in rows])
                return outer.power * np.log(d) + run.log_volume(rows) + 0.01 * np.arange(len(rows)), np.full(len(rows), 0.5)
        self.power, self.heads = power, {HEAD_WITH_SIZE: Head()}


def test_density_agreement_tells_a_head_that_follows_density_from_one_that_does_not():
    rows = box_rows([10.0, 100.0, 1000.0, 8000.0])
    corr, slope = run.density_agreement(FixedBundle(1.0), rows, {})
    assert corr > 0.99 and slope == pytest.approx(1.0, abs=0.02)
    corr, slope = run.density_agreement(FixedBundle(0.0), rows, {})
    assert abs(slope) < 0.02


def test_evaluate_set_scores_every_bundle_before_and_after_the_check(checkpoint_dir):  # noqa: F811
    folder, with_size, _, val, emb = checkpoint_dir
    bundle = Predictor(str(folder))
    rows = val[:40]
    results = run.evaluate_set({"made-up": bundle}, rows, emb, has_size=True)
    names = [n for n, _ in results]
    assert names[0].startswith("yardstick: constant mass") and names[1].startswith("yardstick: constant density")
    assert names[2:] == ["made-up, photo only", "made-up, photo only, familiarity check",
                         "made-up, photo + size", "made-up, photo + size, familiarity check"]
    by_name = dict(results)
    mu, sigma = with_size.predict_log_mass(rows, emb)
    assert by_name["made-up, photo + size"]["ALDE"] == pytest.approx(
        float(np.mean(np.abs(mu - np.log([r["weight_kg"] for r in rows])))))
    assert "declined" in by_name["made-up, photo + size, familiarity check"]
    assert "declined" not in by_name["made-up, photo + size"]
    no_size = run.evaluate_set({"made-up": bundle}, rows, emb, has_size=False)
    assert len(no_size) == 3                           # one yardstick, photo only before & after
    run.print_set("title", results)                    # prints without error


def test_leave_one_dataset_out_never_fits_on_the_tested_dataset():
    pool = [dict(r, dataset=d) for d in ("a", "b", "c") for r in box_rows([100.0, 200.0, 400.0])]
    seen = []

    def method(train, test):
        seen.append(({r["dataset"] for r in train}, {r["dataset"] for r in test}))
        return np.log([r["weight_kg"] for r in test]), np.ones(len(test))

    out = run.leave_one_dataset_out(pool, [("perfect", method)])
    assert sorted(out) == ["a", "b", "c"] and out["a"][0][1]["ALDE"] == pytest.approx(0.0)
    assert all(not (train & test) for train, test in seen) and len(seen) == 3


def test_train_bundle_saves_something_predictor_can_load(tmp_path, checkpoint_dir):  # noqa: F811
    _, _, _, val, emb = checkpoint_dir
    from tests.test_estimator import synthetic
    train, emb_t = synthetic(200, 5)
    emb = {**emb, **emb_t}
    folder = str(tmp_path / "bundle")
    lines = []
    run.train_bundle(folder, train, val, emb, 8000.0, "made-up rows", log=lines.append)
    bundle = Predictor(folder)
    assert bundle.heads[HEAD_WITH_SIZE].info["restriction"] == run.RESTRICTION
    assert bundle.familiarity.info["restriction"] == run.RESTRICTION
    assert len(lines) == 3 and "validation ALDE" in lines[0]
    mu, sigma, w = run.predict_rows(bundle, val[:5], emb, True, True)
    assert mu.shape == (5,) and (sigma > 0).all()


# ---- the embedding step ---------------------------------------------------------------------

class CountingEncoder:
    """Stands in for the image encoder: 'embeds' a photo as its mean colour."""

    def __init__(self):
        self.seen = 0

    def encode(self, files, batch=64):
        out = []
        for f in files:
            with Image.open(f) as im:
                out.append(np.asarray(im.convert("RGB"), np.float32).mean(axis=(0, 1)))
        self.seen += len(files)
        return np.stack(out)


def test_embed_rows_reads_photos_from_the_zip_in_memory_and_resumes(tmp_path):
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as z:
        for i, colour in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)], start=1):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), colour).save(buf, "WEBP", lossless=True)
            rec = {"dimensions": ("4", "4", "4"), "image_data": buf.getvalue(), "id": i,
                   "thickness_mask": np.zeros((32, 32), np.float32), "weight": "0.5"}
            z.writestr(f"train_data/{i}_thing red.pklz", image2mass.compress(pickle.dumps(rec, protocol=4)))
    rows, _ = image2mass.build_table(image2mass.iter_records(str(path)))
    encoder = CountingEncoder()
    out = embed_image2mass.embed_rows(str(path), rows, str(tmp_path / "out"), encoder, part_size=2, log=lambda s: None)
    assert out["i2m_train_1"] == pytest.approx([255, 0, 0], abs=2) and out["i2m_train_3"] == pytest.approx([0, 0, 255], abs=2)
    assert encoder.seen == 3
    assert not list((tmp_path / "out").rglob("*.webp"))            # no photo written to disk
    again = embed_image2mass.embed_rows(str(path), rows, str(tmp_path / "out"), encoder, part_size=2, log=lambda s: None)
    assert encoder.seen == 3 and set(again) == set(out)            # nothing embedded twice
