"""Tests for the familiarity check (tracker item B17): noticing a photo unlike
the training photos & widening or declining the mass estimate.

All on tiny made-up data: no network, no downloads, no image encoder.
"""

import math

import numpy as np
import pytest
from PIL import Image

from estimates import from_dict, to_dict
from physest.estimator.estimate import object_estimate, object_estimate_without_size
from physest.estimator.familiarity import Familiarity, blend, range_prior
from physest.estimator.head import HeadConfig, train_head
from physest.estimator.predict import FAMILIARITY, HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, Predictor
from tests.test_estimator import FAST, synthetic
from tests.test_estimator_v2 import FakeEncoder


def test_blend_returns_the_head_or_the_prior_at_the_ends():
    assert blend(1.0, 0.5, 4.0, 2.0, 1.0) == (pytest.approx(1.0), pytest.approx(0.5))
    assert blend(1.0, 0.5, 4.0, 2.0, 0.0) == (pytest.approx(4.0), pytest.approx(2.0))


def test_blend_matches_sampling_from_the_mixture():
    rng = np.random.default_rng(0)
    n, w = 200000, 0.3
    from_head = rng.random(n) < w
    samples = np.where(from_head, rng.normal(1.0, 0.5, n), rng.normal(4.0, 2.0, n))
    mu, sigma = blend(1.0, 0.5, 4.0, 2.0, w)
    assert mu == pytest.approx(samples.mean(), abs=0.02)
    assert sigma == pytest.approx(samples.std(), abs=0.02)
    # Disagreement between head & prior widens the result beyond either's own share.
    assert blend(1.0, 0.5, 9.0, 0.5, 0.5)[1] > 0.5


def test_range_prior_puts_95_percent_between_the_ends():
    mu, sigma = range_prior(10.0, 8000.0)
    assert math.exp(mu - 1.96 * sigma) == pytest.approx(10.0)
    assert math.exp(mu + 1.96 * sigma) == pytest.approx(8000.0)


def tiny_familiarity():
    reference = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return Familiarity(reference, low=0.6, high=0.8, density_prior=(math.log(300.0), 1.5),
                       mass_prior=(math.log(1.0), 2.0))


def test_similarity_is_to_the_nearest_training_photo():
    fam = tiny_familiarity()
    sims = fam.similarity(np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 5.0]]))
    assert sims == pytest.approx([1.0, math.sqrt(0.5), 0.0])


def test_weight_rises_in_a_straight_line_between_the_thresholds():
    fam = tiny_familiarity()
    assert fam.weight([0.1, 0.6, 0.7, 0.8, 0.99]) == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])
    with pytest.raises(ValueError, match="low < high"):
        Familiarity(np.eye(2), 0.8, 0.8, (0, 1), (0, 1))


def test_adjust_leaves_familiar_objects_alone_and_declines_unfamiliar_ones():
    fam = tiny_familiarity()
    mu, sigma = np.array([0.0, 0.0, 0.0]), np.array([0.3, 0.3, 0.3])
    volume = np.log([0.001, 0.001, 0.001])
    out_mu, out_sigma, w = fam.adjust(mu, sigma, [0.95, 0.7, 0.2], volume)
    assert w == pytest.approx([1.0, 0.5, 0.0])
    assert out_mu[0] == 0.0 and out_sigma[0] == pytest.approx(0.3)             # untouched
    assert out_mu[2] == pytest.approx(math.log(300.0 * 0.001)) and out_sigma[2] == 1.5   # the prior
    assert out_sigma[0] < out_sigma[1] and out_mu[2] < out_mu[1] < out_mu[0]   # in between
    # Without a size the mass prior is used instead.
    no_size = fam.adjust(mu, sigma, [0.95, 0.7, 0.2])
    assert no_size[0][2] == pytest.approx(0.0) and no_size[1][2] == 2.0


def test_build_takes_thresholds_and_priors_from_the_training_data_and_round_trips(tmp_path):
    train, emb = synthetic(300, 0)
    val, emb_v = synthetic(100, 1)
    emb.update(emb_v)
    fam = Familiarity.build(train, val, emb, densest_material=8000.0)
    sims = fam.similarity(np.stack([emb[r["item_id"]] for r in val]))
    assert np.mean(sims < fam.low) == pytest.approx(0.01, abs=0.02)
    assert np.mean(sims < fam.high) == pytest.approx(0.05, abs=0.03)
    # A training photo is identical to itself.
    assert fam.similarity(emb[train[0]["item_id"]][None])[0] == pytest.approx(1.0, abs=1e-4)
    low, high = (math.exp(fam.density_prior[0] + s * 1.96 * fam.density_prior[1]) for s in (-1, 1))
    assert high == pytest.approx(8000.0)
    assert low == pytest.approx(np.quantile([r["density_kg_m3"] for r in train], 0.025))
    assert fam.mass_prior == pytest.approx(range_prior(0.001, 20.0))   # the assumed tabletop range

    fam.save(str(tmp_path / "f" / FAMILIARITY))
    loaded = Familiarity.load(str(tmp_path / "f" / FAMILIARITY))
    assert (loaded.low, loaded.high) == (fam.low, fam.high)
    assert loaded.density_prior == pytest.approx(fam.density_prior)
    assert loaded.similarity(np.stack([emb[r["item_id"]] for r in val])) == pytest.approx(sims, abs=2e-3)


# ---- the notes & sources Part A sees ---------------------------------------------------

def test_mass_source_and_note_say_how_much_is_the_model():
    dims = (0.1, 0.1, 0.1)
    plain = object_estimate("o", dims, 5.0, 0.3).params["mass"]
    familiar = object_estimate("o", dims, 5.0, 0.3, familiarity={"similarity": 0.9, "weight": 1.0}).params["mass"]
    widened = object_estimate("o", dims, 5.0, 0.9, familiarity={"similarity": 0.74, "weight": 0.4}).params["mass"]
    declined = object_estimate("o", dims, 5.5, 1.8, familiarity={"similarity": 0.6, "weight": 0.0}).params["mass"]
    assert plain.source == familiar.source == widened.source == "learned_estimator"
    assert plain.note == familiar.note and "unlike" not in plain.note
    assert "widened" in widened.note and "similarity 0.74" in widened.note and "weight 0.40" in widened.note
    assert declined.source == "default" and declined.note.startswith("low-trust guess")
    assert "only the range is widened" in widened.note
    assert declined.std > widened.std > plain.std
    no_size = object_estimate_without_size("o", 0.0, 2.0, familiarity={"similarity": 0.5, "weight": 0.0})
    assert no_size.params["mass"].source == "default" and "give a size" in no_size.params["mass"].note
    assert from_dict(to_dict(no_size)) == no_size


# ---- through predict() ------------------------------------------------------------------

@pytest.fixture(scope="module")
def strict_predictor(tmp_path_factory):
    """Saved heads plus a familiarity check that actually bites."""
    folder = tmp_path_factory.mktemp("strict")
    train, emb = synthetic(300, 0)
    val, emb_v = synthetic(80, 1)
    emb.update(emb_v)
    train_head(train, val, HeadConfig(use_image=True, use_type=False, **FAST), emb).save(
        str(folder / HEAD_WITH_SIZE))
    train_head(train, val, HeadConfig(use_image=True, use_type=False, use_dims=False, target="mass",
                                      **FAST), emb).save(str(folder / HEAD_WITHOUT_SIZE))
    fam = Familiarity.build(train, val, emb, densest_material=8000.0)
    # The made-up embeddings have only 8 numbers, so every vector is fairly
    # similar to some training vector. Thresholds this strict make only an
    # exact training photo count as familiar.
    fam.low, fam.high = 0.999, 0.9995
    fam.save(str(folder / FAMILIARITY))
    return Predictor(str(folder), encoder=FakeEncoder({})), train, emb, fam


def test_predict_trusts_a_familiar_photo_and_declines_a_strange_one(strict_predictor):
    predictor, train, emb, fam = strict_predictor
    dims = (0.2, 0.3, 0.4)
    known = predictor.predict("a.jpg", dims, embedding=emb[train[0]["item_id"]])
    assert known.params["mass"].source == "learned_estimator" and "unlike" not in known.params["mass"].note
    # The opposite direction of a training photo is as unlike it as a vector can be.
    strange = predictor.predict("b.jpg", dims, embedding=-emb[train[0]["item_id"]])
    mass = strange.params["mass"]
    assert mass.source == "default" and "low-trust guess" in mass.note
    # B35: the center is the head's own (the opposite photo's prediction), not the prior's.
    row = dict(item_id="b", product_type="", length_m=0.2, width_m=0.3, height_m=0.4)
    head_mu, _ = predictor.heads[HEAD_WITH_SIZE].predict_log_mass([row], {"b": -emb[train[0]["item_id"]]})
    assert f"median mass {math.exp(head_mu[0]):.4g} kg" in mass.note
    # The range is the prior's or wider: compare log-stds, since a plain std also scales with the mass.
    assert math.log1p((mass.std / mass.mean) ** 2) == pytest.approx(fam.density_prior[1] ** 2)
    assert set(strange.params) == {"mass", "friction", "com_x", "com_y"}
    assert from_dict(to_dict(strange)) == strange
    without_size = predictor.predict("b.jpg", None, embedding=-emb[train[0]["item_id"]])
    assert without_size.params["mass"].source == "default"


def test_predict_rows_matches_predict(strict_predictor):
    predictor, train, emb, fam = strict_predictor
    rows = train[:5]
    mu, sigma, sims, w = predictor.predict_rows(rows, emb, with_size=True)
    assert sims == pytest.approx(1.0, abs=1e-3) and w == pytest.approx(1.0)
    raw_mu, raw_sigma = predictor.heads[HEAD_WITH_SIZE].predict_log_mass(rows, emb)
    assert mu == pytest.approx(raw_mu) and sigma == pytest.approx(raw_sigma)


def test_missing_saved_files_are_an_error_that_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_v2 --save"):
        Predictor(str(tmp_path))


def test_box_crops_the_photo_before_it_is_embedded(strict_predictor, tmp_path):
    predictor, train, emb, _ = strict_predictor
    pixels = np.zeros((100, 200, 3), np.uint8)
    pixels[20:60, 50:90] = (250, 10, 10)
    photo = tmp_path / "scene.png"
    Image.fromarray(pixels).save(photo)

    class Looking:
        """An "encoder" that reports the size & mean colour of what it was shown."""
        def encode(self, files, batch=64):
            with Image.open(files[0]) as im:
                self.size, self.mean = im.size, np.asarray(im).mean(axis=(0, 1))
            return np.stack([emb[train[0]["item_id"]]])

    looking = Looking()
    predictor._encoder, saved = looking, predictor._encoder
    try:
        predictor.predict(str(photo), (0.1, 0.1, 0.1), box=(50, 20, 90, 60))
        assert looking.size == (40, 40) and looking.mean[0] > 240   # just the red square
        predictor.predict(str(photo), (0.1, 0.1, 0.1))
        assert looking.size == (200, 100)
    finally:
        predictor._encoder = saved
