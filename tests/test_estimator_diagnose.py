"""Tests for the transfer diagnosis (tracker item B17): crops, error by mass
bin, nearest neighbours, & the ways of learning from a few in-domain objects.

All on tiny made-up data: no network, no downloads, no image encoder.
"""

import math

import numpy as np
import pytest
from PIL import Image

from physest.estimator import crops, diagnose
from physest.estimator.head import HeadConfig, train_head
from tests.test_estimator import FAST, synthetic


# ---- crops ------------------------------------------------------------------------

def scene(width=200, height=100, box=(120, 30, 160, 70), background=(200, 190, 170)):
    """A plain background with one red rectangle on it."""
    pixels = np.zeros((height, width, 3), np.uint8)
    pixels[:] = background
    left, top, right, bottom = box
    pixels[top:bottom, left:right] = (220, 30, 30)
    return Image.fromarray(pixels)


def test_centre_box_is_the_middle_fraction():
    assert crops.centre_box(200, 100, 0.5) == (50, 25, 150, 75)
    assert crops.crop(scene(), "centre60").size == (120, 60)
    assert crops.crop(scene(), "full").size == (200, 100)


def test_object_box_finds_the_thing_on_a_plain_background():
    left, top, right, bottom = crops.object_box(np.asarray(scene()), margin=0.0)
    assert abs(left - 120) <= 2 and abs(right - 160) <= 2
    assert abs(top - 30) <= 2 and abs(bottom - 70) <= 2
    # With a margin the box grows but stays inside the image.
    wide = crops.object_box(np.asarray(scene()), margin=0.5)
    assert wide[0] < left and wide[2] > right and wide[1] >= 0 and wide[3] <= 100


def test_object_box_gives_up_on_empty_or_busy_images():
    empty = np.full((50, 50, 3), 128, np.uint8)
    assert crops.object_box(empty) is None
    rng = np.random.default_rng(0)
    assert crops.object_box(rng.integers(0, 255, (50, 50, 3))) is None


def test_object_crop_is_square_and_falls_back_to_a_centre_crop():
    cut = crops.crop(scene(), "object")
    assert cut.size[0] == cut.size[1]
    assert np.asarray(cut)[cut.size[1] // 2, cut.size[0] // 2].tolist() == [220, 30, 30]
    blank = Image.fromarray(np.full((100, 200, 3), 128, np.uint8))
    assert crops.crop(blank, "object").size == (120, 60)   # nothing found: centre60 instead
    with pytest.raises(ValueError, match="unknown crop"):
        crops.crop(scene(), "zoom")


def test_write_crops_saves_one_file_per_object(tmp_path):
    src = tmp_path / "a.jpg"
    scene().save(src)
    out = crops.write_crops({"a": str(src)}, str(tmp_path / "crops"), "centre40")
    with Image.open(out["a"]) as im:
        assert im.size == (80, 40)


# ---- error by mass, slope, neighbours ------------------------------------------------

def test_by_mass_bin_scores_each_bin_separately():
    true = np.array([0.01, 0.05, 0.5, 0.7, 20.0])
    mu = np.log(true) + np.array([1.0, 1.0, 0.0, 0.0, -0.5])   # light objects guessed too heavy
    out = diagnose.by_mass_bin(true, mu, np.ones(5))
    assert [(label, n) for label, n, _ in out] == [
        ("under 100 g", 2), ("100 g to 1 kg", 2), ("1 to 10 kg", 0), ("over 10 kg", 1)]
    assert out[0][2]["bias"] == pytest.approx(1.0) and out[1][2]["bias"] == pytest.approx(0.0)
    assert out[2][2] is None and out[3][2] is None            # too few objects to score


def test_slope_measures_how_squeezed_predictions_are():
    x = np.linspace(-3, 3, 50)
    assert diagnose.slope(x, x) == pytest.approx(1.0)
    assert diagnose.slope(x, 0.4 * x + 2) == pytest.approx(0.4)
    assert diagnose.slope(x, np.full(50, 7.0)) == pytest.approx(0.0)


def test_knn_predict_returns_the_neighbours_median():
    reference = np.array([[1, 0], [1, 0.1], [0.9, 0], [0, 1], [0.1, 1]], float)
    values = np.array([1.0, 2.0, 3.0, 10.0, 12.0])
    mu, sigma, nearest = diagnose.knn_predict(np.array([[1, 0.05], [0, 1.0]]), reference, values, k=3)
    assert mu[0] == pytest.approx(2.0)          # its 3 neighbours are the first three
    assert mu[1] in (10.0, 12.0, 3.0, 2.0, 1.0) and mu[1] >= 3.0
    assert nearest[1] == pytest.approx(1.0) and sigma[0] > 0


# ---- learning from a few in-domain objects -------------------------------------------

def test_fold_ids_are_stable_and_category_folds_hold_whole_categories():
    rows = [{"item_id": f"o{i}", "category": "abc"[i % 3]} for i in range(30)]
    fold = diagnose.fold_ids(rows)
    assert set(fold) <= set(range(diagnose.FOLDS)) and len(set(fold)) > 1
    assert (diagnose.fold_ids(rows[::-1])[::-1] == fold).all()
    by_cat = diagnose.fold_ids(rows, by_category=True)
    assert len(set(by_cat)) == 3
    assert all(len({r["category"] for r, f in zip(rows, by_cat) if f == k}) == 1 for k in range(3))


def test_ridge_recovers_a_linear_signal_and_reports_an_honest_sigma():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 40))
    t = 2.0 * x[:, 0] - 1.0 * x[:, 1] + 5.0 + 0.3 * rng.normal(size=120)
    predict, sigma = diagnose.ridge_cv(x[:90], t[:90], alphas=(0.1, 1.0, 10.0, 100.0))
    err = t[90:] - predict(x[90:])
    assert np.sqrt(np.mean(err ** 2)) < 0.8                # far better than t's spread (~2.2)
    assert sigma == pytest.approx(np.sqrt(np.mean(err ** 2)), rel=0.6)
    # A huge penalty flattens the model to the mean.
    flat = diagnose.ridge_fit(x[:90], t[:90], 1e9)(x[90:])
    assert np.allclose(flat, t[:90].mean(), atol=0.01)


@pytest.fixture(scope="module")
def shifted_world():
    """A head trained on one world, & 60 objects from a world where everything
    weighs 5x less: the situation of an ABO head meeting lighter objects."""
    train, emb = synthetic(300, 0)
    val, emb_v = synthetic(80, 1)
    emb.update(emb_v)
    head = train_head(train, val, HeadConfig(use_image=True, use_type=False, use_dims=False,
                                             target="mass", **FAST), emb)
    new, emb_n = synthetic(60, 2)
    for i, r in enumerate(new):
        r["weight_kg"] /= 5.0
        r["density_kg_m3"] /= 5.0
        r["category"] = "ab"[i % 2]
    return head, new, emb_n


def test_fine_tune_moves_the_head_toward_the_new_objects_without_touching_the_old(shifted_world):
    head, new, emb = shifted_world
    before = head.predict_log_mass(new, emb)[0]
    tuned = diagnose.fine_tune(head, new[:40], emb, epochs=200, lr=3e-3)
    after = tuned.predict_log_mass(new[40:], emb)[0]
    truth = diagnose.log_mass(new)
    assert np.mean(before - truth) == pytest.approx(math.log(5), abs=0.5)   # 5x too heavy
    assert abs(np.mean(after - truth[40:])) < abs(np.mean(before[40:] - truth[40:])) / 2
    np.testing.assert_allclose(head.predict_log_mass(new, emb)[0], before)  # original unchanged


def test_cross_validation_compares_the_adaptation_methods(shifted_world):
    head, new, emb = shifted_world
    methods = diagnose.adapt_methods(new, emb, head, use_volume=False)
    names = [n for n, _ in methods]
    assert names[0].startswith("constant") and any("fine-tuned" in n for n in names)
    assert any("per-category" in n for n in names)          # the rows have categories
    results = dict(diagnose.cross_validate(new, methods, diagnose.fold_ids(new)))
    as_is = results["ABO head as it is (no in-domain data)"]
    shifted = results["ABO head + one fitted shift"]
    assert as_is["bias"] > 1.0                                # still 5x too heavy
    assert abs(shifted["bias"]) < 0.3 and shifted["ALDE"] < as_is["ALDE"]
    assert all(0 <= s["in 68%"] <= 1 for s in results.values())


def test_transfer_fits_on_one_set_and_scores_on_another(shifted_world):
    head, new, emb = shifted_world
    methods = diagnose.adapt_methods(new, emb, head, use_volume=False)
    out = dict(diagnose.transfer(new[:40], new[40:], methods))
    assert abs(out["ABO head + one fitted shift"]["bias"]) < 0.4


def test_adaptation_with_volume_predicts_density_then_multiplies(shifted_world):
    head, new, emb = shifted_world
    methods = dict(diagnose.adapt_methods(new, emb, head, use_volume=True))
    mu, sigma = methods["constant: median of the training objects"](new[:40], new[40:])
    density = diagnose.log_mass(new[:40]) - diagnose.log_volume(new[:40])
    np.testing.assert_allclose(mu, np.median(density) + diagnose.log_volume(new[40:]))
