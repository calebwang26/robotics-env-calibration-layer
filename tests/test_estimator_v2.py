"""Tests for the estimator's second version (tracker item B15): product
families, calibration, saving & loading a head & the predict-one-object path.

All on tiny made-up data: no network, no ABO download, no image encoder.
"""

import math

import numpy as np
import pytest

from estimates import from_dict, to_dict
from physest.estimator.calibration import fit_coverage_scale, fit_scale, z_scores
from physest.estimator.estimate import (COM_STD_FRACTION, center_of_mass_default,
                                        object_estimate_without_size)
from physest.estimator.families import (build_families, drop_families_of, family_stats,
                                        placeholder_rows, split_by_family, title_stem)
from physest.estimator.head import HeadConfig, TrainedHead, train_head
from physest.estimator.metrics import coverage
from physest.estimator.familiarity import Familiarity
from physest.estimator.predict import FAMILIARITY, HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, Predictor
from tests.test_estimator import FAST, row, synthetic


def unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def product(item_id, name, image, ptype="CHAIR", split=""):
    r = row(item_id, ptype=ptype, split=split)
    r.update(name=name, main_image_id=image)
    return r


# ---- families -----------------------------------------------------------------

def test_title_stem_ignores_case_punctuation_and_the_tail():
    a = title_stem("Rivet Mid-Century Modern Accent Chair, Blue Velvet")
    b = title_stem("RIVET mid century modern accent chair - Grey")
    assert a == b == "rivet mid century modern accent chair"
    assert title_stem("Blue chair") is None  # too short to be evidence of anything


def family_fixture():
    rows = [
        product("a1", "Acme Oak Dining Table With Drawer Brown", "img1"),
        product("a2", "Acme Oak Dining Table With Drawer White", "img2"),   # same title stem as a1
        product("b1", "Nice lamp", "img3"),
        product("b2", "Another lamp entirely", "img3"),                      # same photo as b1
        product("c1", "Steel bolt", "img4"),
        product("c2", "Bolt of steel", "img5"),                              # photo nearly identical to c1
        product("d1", "Lonely vase", "img6"),
    ]
    emb = {"a1": unit(1, 0, 0, 0, 0, 0), "a2": unit(0, 1, 0, 0, 0, 0),
           "b1": unit(0, 0, 1, 0, 0, 0), "b2": unit(0, 0, 1, 0, 0, 0),
           "c1": unit(0, 0, 0, 1, 0, 0), "c2": unit(0, 0, 0, 1, 0.05, 0),
           "d1": unit(0, 0, 0, 0, 0, 1)}
    return rows, emb


def test_each_rule_links_products_into_a_family():
    rows, emb = family_fixture()
    fam = build_families(rows, emb)
    assert fam["a1"] == fam["a2"] == "a1"   # title stem
    assert fam["b1"] == fam["b2"] == "b1"   # same main photo
    assert fam["c1"] == fam["c2"] == "c1"   # near-identical photo
    assert fam["d1"] == "d1"                # nothing in common with anyone
    assert len(set(fam.values())) == 4
    assert family_stats(fam) == {"products": 7, "families": 4, "singletons": 1,
                                 "largest": 2, "in_families_of_50_plus": 0}


def test_families_are_transitive_and_do_not_depend_on_row_order():
    rows, emb = family_fixture()
    # e1 shares a photo with b2 & a title stem with a1: it welds the two families.
    rows.append(product("e1", "Acme Oak Dining Table With Drawer Black", "img3"))
    emb["e1"] = unit(0, 0, 1, 0, 0, 0)
    fam = build_families(rows, emb)
    assert len({fam[i] for i in ("a1", "a2", "b1", "b2", "e1")}) == 1
    assert build_families(rows[::-1], emb) == fam


def test_similarity_threshold_is_respected():
    rows = [product("x", "One thing", "i1"), product("y", "Other thing", "i2")]
    emb = {"x": unit(1, 0), "y": unit(1, 0.5)}  # cosine 0.894
    assert len(set(build_families(rows, emb, photo_similarity=0.95).values())) == 2
    assert len(set(build_families(rows, emb, photo_similarity=0.85).values())) == 1


def test_placeholder_photos_do_not_link_unrelated_products():
    # 12 products of 6 different types all "photographed" as the same brand logo,
    # plus one whose logo is stored under another image id.
    rows = [product(f"p{i:02d}", f"Thing number {i}", "logo", ptype=f"TYPE{i % 6}")
            for i in range(12)]
    rows.append(product("p99", "Yet another thing", "logo-copy", ptype="TYPE0"))
    rows += [product("q1", "Real photo one", "real"), product("q2", "Real photo two", "real")]
    emb = {r["item_id"]: unit(1, 0, 0) for r in rows[:13]}
    emb.update(q1=unit(0, 1, 0), q2=unit(0, 1, 0))
    flags = placeholder_rows(rows, emb)
    assert flags.tolist() == [True] * 13 + [False, False]
    fam = build_families(rows, emb)
    assert len({fam[r["item_id"]] for r in rows[:13]}) == 13   # the logo links nothing
    assert fam["q1"] == fam["q2"]                              # a shared real photo still does


def test_a_photo_shared_within_one_product_type_is_not_a_placeholder():
    # 12 colour variants of one sheet set share a photo: that is a real family.
    rows = [product(f"s{i:02d}", f"Sheet {i}", "sheet", ptype="FLAT_SHEET") for i in range(12)]
    emb = {r["item_id"]: unit(1, 0) for r in rows}
    assert not placeholder_rows(rows, emb).any()
    assert len(set(build_families(rows, emb).values())) == 1


def test_split_by_family_keeps_every_family_on_one_side():
    rng = np.random.default_rng(0)
    rows, emb = [], {}
    for f in range(60):                      # 60 families of 1 to 5 look-alikes
        base = rng.normal(size=16)
        for k in range(1 + f % 5):
            item_id = f"f{f:02d}_{k}"
            rows.append(product(item_id, f"Item {item_id}", f"img_{item_id}"))
            emb[item_id] = (base + 0.01 * rng.normal(size=16)).astype(np.float32)
    fam = build_families(rows, emb)
    assert len(set(fam.values())) == 60
    train, val = split_by_family(rows, fam, val_fraction=0.3)
    assert train and val and len(train) + len(val) == len(rows)
    assert not {fam[r["item_id"]] for r in train} & {fam[r["item_id"]] for r in val}
    # Deterministic, & a different seed gives a different split.
    assert split_by_family(rows, fam, val_fraction=0.3) == (train, val)
    assert split_by_family(rows, fam, val_fraction=0.3, seed=1)[1] != val


def test_split_by_family_refuses_benchmark_rows():
    rows, emb = family_fixture()
    rows[0]["abo500_split"] = "test"
    with pytest.raises(ValueError, match="benchmark"):
        split_by_family(rows, build_families(rows, emb))


def test_drop_families_of_removes_relatives_only():
    rows, emb = family_fixture()
    fam = build_families(rows, emb)
    bench = [rows[1], rows[4]]               # a2 & c1
    kept = drop_families_of([rows[0], rows[2], rows[5], rows[6]], bench, fam)
    assert [r["item_id"] for r in kept] == ["b1", "d1"]   # a1 & c2 are relatives


# ---- calibration ----------------------------------------------------------------

def test_fit_scale_recovers_a_known_overconfidence():
    rng = np.random.default_rng(0)
    n = 20000
    mu, sigma = rng.normal(size=n), rng.uniform(0.2, 0.6, size=n)
    truth = mu + 2.5 * sigma * rng.normal(size=n)   # real spread is 2.5x the stated one
    assert z_scores(truth, mu, sigma).std() == pytest.approx(2.5, rel=0.03)
    scale = fit_scale(truth, mu, sigma)
    assert scale == pytest.approx(2.5, rel=0.03)
    assert fit_coverage_scale(truth, mu, sigma) == pytest.approx(2.5, rel=0.03)
    assert coverage(truth, mu, sigma) < 0.35                                # far too sure before
    assert coverage(truth, mu, sigma * scale) == pytest.approx(0.683, abs=0.01)
    assert coverage(truth, mu, sigma * scale, 1.96) == pytest.approx(0.95, abs=0.01)


def test_a_calibrated_model_gets_scale_one():
    rng = np.random.default_rng(1)
    mu, sigma = np.zeros(20000), np.full(20000, 0.7)
    truth = 0.7 * rng.normal(size=20000)
    assert fit_scale(truth, mu, sigma) == pytest.approx(1.0, abs=0.02)


def test_the_two_scales_differ_when_errors_have_heavy_tails():
    truth = np.array([0.1] * 95 + [20.0] * 5)       # mostly tiny errors, a few huge
    mu, sigma = np.zeros(100), np.ones(100)
    assert fit_scale(truth, mu, sigma) > 4           # dragged up by the huge ones
    assert fit_coverage_scale(truth, mu, sigma) == pytest.approx(0.1)


# ---- saving & loading a head ------------------------------------------------------

def test_saved_head_predicts_the_same_after_loading(tmp_path):
    train, emb = synthetic(300, 0)
    val, emb_v = synthetic(80, 1)
    emb.update(emb_v)
    head = train_head(train, val, HeadConfig(use_image=True, **FAST), emb)
    head.sigma_scale = 1.3
    before = head.predict(val)
    prefix = str(tmp_path / "heads" / "image_dims_type")
    head.save(prefix, info={"trained_on": "made-up data"})

    loaded = TrainedHead.load(prefix)
    assert loaded.config == head.config
    assert loaded.sigma_scale == 1.3
    assert loaded.info == {"trained_on": "made-up data"}
    # The loaded head has no embedding cache of its own: the caller supplies them.
    after = loaded.predict(val, emb)
    np.testing.assert_allclose(after[0], before[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(after[1], before[1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(loaded.predict_log_mass(val, emb)[0], head.predict_log_mass(val)[0],
                               rtol=1e-5, atol=1e-5)
    with pytest.raises(KeyError):
        loaded.predict(val)  # no embeddings given: an error, not a silent zero


def test_sigma_scale_widens_sigma_and_leaves_mu_alone():
    train, emb = synthetic(200, 2)
    head = train_head(train, train[:40], HeadConfig(**FAST))
    mu1, s1 = head.predict(train[:10])
    head.sigma_scale = 2.0
    mu2, s2 = head.predict(train[:10])
    np.testing.assert_allclose(mu2, mu1)
    np.testing.assert_allclose(s2, 2.0 * s1)


# ---- predict one object -----------------------------------------------------------

class FakeEncoder:
    """Stands in for the image encoder: the "photo" path's name picks the vector."""

    def __init__(self, table):
        self.table, self.calls = table, 0

    def encode(self, files, batch=64):
        self.calls += 1
        return np.stack([self.table[f] for f in files])


@pytest.fixture(scope="module")
def checkpoint_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ckpt")
    train, emb = synthetic(300, 0)
    val, emb_v = synthetic(80, 1)
    emb.update(emb_v)
    with_size = train_head(train, val, HeadConfig(use_image=True, use_type=False, **FAST), emb)
    with_size.sigma_scale = 1.2
    with_size.save(str(folder / HEAD_WITH_SIZE))
    without = train_head(train, val, HeadConfig(use_image=True, use_type=False, use_dims=False,
                                                target="mass", **FAST), emb)
    without.save(str(folder / HEAD_WITHOUT_SIZE))
    # The familiarity check, built from the same made-up data. Thresholds are
    # set to 0 & 0.01 so every test object counts as familiar (weight 1) & the
    # tests below see the heads' own output; test_estimator_familiarity.py
    # covers what happens when an object is not familiar.
    fam = Familiarity.build(train, val, emb, densest_material=8000.0)
    fam.low, fam.high = 0.0, 0.01
    fam.save(str(folder / FAMILIARITY))
    return folder, with_size, without, val, emb


def test_predict_with_size_matches_the_head_and_fills_all_four_parameters(checkpoint_dir):
    folder, with_size, _, val, emb = checkpoint_dir
    r = val[0]
    dims = (r["length_m"], r["width_m"], r["height_m"])
    encoder = FakeEncoder({"photos/thing.jpg": emb[r["item_id"]]})
    predictor = Predictor(str(folder), encoder=encoder)
    est = predictor.predict("photos/thing.jpg", dims, product_type="WHATEVER", label="a thing")

    assert est.id == "thing" and est.label == "a thing" and est.dimensions_m == dims
    assert set(est.params) == {"mass", "friction", "com_x", "com_y"}
    mu, sigma = with_size.predict_log_mass([r])          # includes the 1.2 calibration factor
    expected_mean = math.exp(mu[0] + sigma[0] ** 2 / 2)  # mean of a lognormal
    assert est.params["mass"].mean == pytest.approx(expected_mean, rel=1e-4)
    assert est.params["mass"].source == "learned_estimator"
    assert est.params["com_x"].std == pytest.approx(COM_STD_FRACTION * dims[0])
    assert from_dict(to_dict(est)) == est                 # valid in the shared format
    assert encoder.calls == 1


def test_predict_without_size_uses_the_photo_only_head_and_omits_center_of_mass(checkpoint_dir):
    folder, _, without, val, emb = checkpoint_dir
    r = val[1]
    predictor = Predictor(str(folder), encoder=FakeEncoder({"x.png": emb[r["item_id"]]}))
    est = predictor.predict("x.png", None, material="oak")
    assert est.dimensions_m is None
    assert set(est.params) == {"mass", "friction"}
    mu, sigma = without.predict([r])
    assert est.params["mass"].mean == pytest.approx(math.exp(mu[0] + sigma[0] ** 2 / 2), rel=1e-4)
    assert "no size" in est.params["mass"].note
    assert from_dict(to_dict(est)) == est


def test_predict_accepts_a_ready_embedding_and_rejects_bad_sizes(checkpoint_dir):
    folder, _, _, val, emb = checkpoint_dir
    r = val[2]
    predictor = Predictor(str(folder), encoder=FakeEncoder({}))
    est = predictor.predict("never_opened.jpg", (0.2, 0.3, 0.4), embedding=emb[r["item_id"]],
                            item_id="obj-7")
    assert est.id == "obj-7" and predictor._encoder.calls == 0
    # A zero side is an impossible size: ignored, with a note (B35; it used to raise).
    est = predictor.predict("never_opened.jpg", (0.2, 0.0, 0.4), embedding=emb[r["item_id"]])
    assert est.dimensions_m is None and "SIZE IGNORED" in est.params["mass"].note


def test_missing_checkpoint_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_v2 --save"):
        Predictor(str(tmp_path))


def test_center_of_mass_default_and_sizeless_estimate():
    com = center_of_mass_default((0.4, 0.2, 0.1))
    assert com["com_x"].mean == 0.0 and com["com_x"].std == pytest.approx(COM_STD_FRACTION * 0.4)
    assert com["com_y"].std == pytest.approx(COM_STD_FRACTION * 0.2)
    est = object_estimate_without_size("o", math.log(2.0), 0.5)
    assert est.params["mass"].mean == pytest.approx(2.0 * math.exp(0.125))
    assert "median mass 2 kg" in est.params["mass"].note
