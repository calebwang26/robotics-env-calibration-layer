"""Tests for the learned mass estimator (tracker item B7).

All on tiny made-up data: no network, no ABO download, no image encoder.

Run with: uv run python -m pytest
"""

import math

import numpy as np
import pytest

from envs.push_box import PARAM_HIGH, PARAM_LOW, PARAM_NAMES
from estimates import ObjectEstimate, from_dict, to_dict
from estimates.theta import to_theta
from physest.estimator import estimate, metrics
from physest.materials import friction_estimate
from physest.estimator.baselines import GlobalMedian, TypeMedian
from physest.estimator.data import NO_LIMITS, in_validation, lookalikes, split_train_val
from physest.estimator.embed import load_embeddings, save_embeddings
from physest.estimator.head import (OTHER, Featurizer, HeadConfig, dim_features, log_volume,
                                    train_head)


def row(item_id, kg=1.0, dims=(0.1, 0.2, 0.5), ptype="CHAIR", split=""):
    volume = dims[0] * dims[1] * dims[2]
    return {"item_id": item_id, "product_type": ptype, "name": "thing " + item_id,
            "weight_kg": kg, "length_m": dims[0], "width_m": dims[1], "height_m": dims[2],
            "bbox_volume_m3": volume, "density_kg_m3": kg / volume, "abo500_split": split}


# ---- metrics (definitions from NeRF2Physics' evaluation.py) ------------------

def test_point_metrics_on_hand_worked_numbers():
    pred, true = [2.0, 1.0, 5.0], [1.0, 4.0, 5.0]
    assert metrics.ade(pred, true) == pytest.approx((1 + 3 + 0) / 3)
    assert metrics.alde(pred, true) == pytest.approx((math.log(2) + math.log(4) + 0) / 3)
    assert metrics.ape(pred, true) == pytest.approx((1 / 1 + 3 / 4 + 0) / 3)
    assert metrics.mnre(pred, true) == pytest.approx((1 / 2 + 1 / 4 + 1) / 3)
    assert metrics.point_metrics(pred, true) == {
        "ADE": metrics.ade(pred, true), "ALDE": metrics.alde(pred, true),
        "APE": metrics.ape(pred, true), "MnRE": metrics.mnre(pred, true)}


def test_perfect_predictions_score_perfectly():
    m = metrics.point_metrics([0.5, 3.0], [0.5, 3.0])
    assert m == {"ADE": 0.0, "ALDE": 0.0, "APE": 0.0, "MnRE": 1.0}


def test_alde_and_mnre_treat_over_and_under_estimates_alike():
    assert metrics.alde([2.0], [1.0]) == pytest.approx(metrics.alde([0.5], [1.0]))
    assert metrics.mnre([2.0], [1.0]) == pytest.approx(metrics.mnre([0.5], [1.0]))
    # ...while APE does not, which is why it favours models that guess low.
    assert metrics.ape([2.0], [1.0]) > metrics.ape([0.5], [1.0])


def test_coverage_counts_truths_inside_the_band():
    truth = [0.0, 0.9, 1.1, -3.0]
    assert metrics.coverage(truth, [0.0] * 4, [1.0] * 4) == 0.5          # 0.0 & 0.9
    assert metrics.coverage(truth, [0.0] * 4, [1.0] * 4, n_sigma=2) == 0.75
    # A well-calibrated bell curve covers ~68% at 1 sigma & ~95% at 1.96.
    draws = np.random.default_rng(0).normal(2.0, 0.5, 20000)
    assert metrics.coverage(draws, np.full(20000, 2.0), np.full(20000, 0.5)) == pytest.approx(0.683, abs=0.01)
    assert metrics.coverage(draws, np.full(20000, 2.0), np.full(20000, 0.5), 1.96) == pytest.approx(0.95, abs=0.01)


# ---- splits -----------------------------------------------------------------

def test_split_is_deterministic_and_independent_of_order_and_company():
    rows = [row(f"B{i:05d}") for i in range(2000)]
    train, val = split_train_val(rows)
    assert len(train) + len(val) == 2000
    assert not {r["item_id"] for r in train} & {r["item_id"] for r in val}
    assert 150 < len(val) < 250                          # about 10%
    # Same answer on a second call, with the rows reversed, & on a subset.
    train2, val2 = split_train_val(rows[::-1])
    assert {r["item_id"] for r in val2} == {r["item_id"] for r in val}
    _, val3 = split_train_val(rows[:500])
    assert {r["item_id"] for r in val3} == {r["item_id"] for r in val} & {r["item_id"] for r in rows[:500]}


def test_split_changes_with_the_seed():
    ids = [f"B{i:05d}" for i in range(2000)]
    a = {i for i in ids if in_validation(i, seed=0)}
    b = {i for i in ids if in_validation(i, seed=1)}
    assert a != b
    assert in_validation("B00000", val_fraction=1.0) and not in_validation("B00000", val_fraction=0.0)


def test_split_refuses_benchmark_rows():
    with pytest.raises(ValueError, match="benchmark"):
        split_train_val([row("A"), row("B", split="test")])


def test_no_limits_keeps_any_positive_value():
    assert NO_LIMITS.max_kg == math.inf and NO_LIMITS.min_density == 0.0


def test_lookalikes_flags_rows_whose_photo_matches_a_benchmark_object():
    emb = {"bench": np.array([1.0, 0.0, 0.0]),
           "copy": np.array([3.0, 0.0, 0.0]),            # same direction: similarity 1
           "close": np.array([1.0, 0.3, 0.0]),           # similarity ~0.96
           "other": np.array([0.0, 1.0, 0.0])}           # similarity 0
    rows = [row("copy"), row("close"), row("other")]
    bench = [row("bench", split="test")]
    assert lookalikes(rows, bench, emb, 0.9) == [True, True, False]
    assert lookalikes(rows, bench, emb, 0.99) == [True, False, False]
    assert lookalikes([], bench, emb, 0.9) == [] and lookalikes(rows, [], emb, 0.9) == [False] * 3


# ---- density <-> mass -------------------------------------------------------

def test_log_density_to_log_mass():
    dims = (0.5, 0.4, 0.1)                               # 0.02 m^3
    mu_mass = estimate.log_density_to_log_mass(math.log(700.0), dims)
    assert math.exp(mu_mass) == pytest.approx(700.0 * 0.02)   # 14 kg
    assert estimate.bbox_volume(dims) == pytest.approx(0.02)


def test_lognormal_mean_and_std_match_sampling():
    mu, sigma = 1.2, 0.7
    mean, std = estimate.lognormal_mean_std(mu, sigma)
    draws = np.exp(np.random.default_rng(0).normal(mu, sigma, 400000))
    assert mean == pytest.approx(draws.mean(), rel=0.01)
    assert std == pytest.approx(draws.std(), rel=0.03)
    assert mean > math.exp(mu)                           # mean sits above the median
    # With no uncertainty the mean is the median & the std is zero.
    assert estimate.lognormal_mean_std(mu, 0.0) == (pytest.approx(math.exp(mu)), 0.0)


# ---- output in the shared format --------------------------------------------

def test_object_estimate_covers_everything_part_a_corrects():
    dims = (0.5, 0.4, 0.1)
    est = estimate.object_estimate("B01", dims, math.log(700.0), 0.5, label="oak shelf")
    assert isinstance(est, ObjectEstimate)
    assert (est.id, est.label, est.dimensions_m) == ("B01", "oak shelf", dims)
    assert set(est.params) == set(PARAM_NAMES)           # mass, friction, com_x, com_y

    mass = est.params["mass"]
    mean, std = estimate.lognormal_mean_std(math.log(14.0), 0.5)
    assert (mass.mean, mass.std) == (pytest.approx(mean), pytest.approx(std))
    assert (mass.units, mass.source) == ("kg", "learned_estimator")

    assert "median mass 14 kg" in mass.note

    # No material given: friction is the material table's own wide default.
    fr = est.params["friction"]
    assert fr == friction_estimate(None) and fr.source == "default"
    # Center of mass is a default tied to the object's size, explained in the note.
    cx, cy = est.params["com_x"], est.params["com_y"]
    assert cx.mean == cy.mean == 0.0 and cx.source == cy.source == "default"
    assert cx.std == pytest.approx(0.5 * 0.5 / math.sqrt(12))   # tied to the length
    assert cy.std == pytest.approx(0.4 * 0.5 / math.sqrt(12))   # tied to the width
    assert "length" in cx.note and "width" in cy.note and cx.reference is None

    # It survives the JSON format & converts to Part A's theta vector.
    assert from_dict(to_dict(est)) == est
    theta, theta_std = to_theta(est)
    assert theta[PARAM_NAMES.index("mass")] == pytest.approx(mean)
    assert (theta_std > 0).all()


def test_friction_uses_the_material_table_when_one_material_is_known():
    oak = estimate.object_estimate("a", (0.1, 0.1, 0.1), 5.0, 0.5, material="Oak").params["friction"]
    assert oak == friction_estimate("Oak") and oak.source == "material_table"
    assert oak.std < friction_estimate(None).std         # sourced value is tighter
    # Several materials, none, or one the table doesn't know: a labelled default.
    for material in ("Oak | Steel", "", None, "Unobtainium"):
        fr = estimate.friction_for(material)
        assert fr.source == "default" and fr.std == friction_estimate(None).std
    assert estimate.friction_for(" Oak ") == friction_estimate("Oak")


def test_com_default_matches_the_range_part_a_uses():
    """The default is 'a flat spread over Part A's range'. If Part A changes
    its range or its box, this test flags that the default needs a look."""
    lo, hi = (dict(zip(PARAM_NAMES, p)) for p in (PARAM_LOW, PARAM_HIGH))
    # Part A's box is 0.12 m (x) by 0.08 m (y); its CoM range is +- a quarter of each.
    assert hi["com_x"] == pytest.approx(0.12 / 4) and hi["com_y"] == pytest.approx(0.08 / 4)
    assert estimate.COM_STD_FRACTION * 0.12 == pytest.approx((hi["com_x"] - lo["com_x"]) / math.sqrt(12))
    assert estimate.COM_STD_FRACTION * 0.08 == pytest.approx((hi["com_y"] - lo["com_y"]) / math.sqrt(12))


def test_wider_uncertainty_gives_wider_mass_std():
    narrow = estimate.object_estimate("a", (0.1, 0.1, 0.1), 5.0, 0.2).params["mass"]
    wide = estimate.object_estimate("a", (0.1, 0.1, 0.1), 5.0, 1.0).params["mass"]
    assert wide.std > narrow.std and wide.mean > narrow.mean


# ---- baselines --------------------------------------------------------------

def typed_rows():
    # CHAIR densities 10, 20, 40 (median 20); BRICK 1000 x5; LAMP has one example.
    rows = [row(f"c{i}", kg=d * 0.01, ptype="CHAIR") for i, d in enumerate([10, 20, 40, 20, 20])]
    rows += [row(f"b{i}", kg=1000 * 0.01, ptype="BRICK") for i in range(5)]
    rows += [row("l0", kg=300 * 0.01, ptype="LAMP")]
    return rows


def test_global_median_baseline():
    base = GlobalMedian().fit(typed_rows())
    mu, sigma = base.predict([row("x"), row("y", ptype="BRICK")])
    assert np.exp(mu) == pytest.approx([300.0, 300.0])   # the middle one of the 11 densities
    assert sigma[0] == sigma[1] > 0


def test_type_median_baseline_with_fallback():
    base = TypeMedian(min_count=5).fit(typed_rows())
    mu, sigma = base.predict([row("x", ptype="CHAIR"), row("y", ptype="BRICK"),
                              row("z", ptype="LAMP"), row("w", ptype="NEVER_SEEN")])
    assert np.exp(mu) == pytest.approx([20.0, 1000.0, 300.0, 300.0])   # rare & unseen -> global
    assert sigma[1] == pytest.approx(0.0)                # all bricks identical
    assert sigma[0] < sigma[2]                           # one type is tighter than everything


# ---- the trained head -------------------------------------------------------

def synthetic(n, seed, with_split=""):
    """Objects whose density depends on product type & on a hidden 'image'
    signal: FOAM ~ 30, WOOD ~ 600 kg/m^3, times a factor carried by emb[0]."""
    rng = np.random.default_rng(seed)
    rows, emb = [], {}
    for i in range(n):
        ptype = ["FOAM", "WOOD"][i % 2]
        signal = rng.normal()
        density = {"FOAM": 30.0, "WOOD": 600.0}[ptype] * math.exp(0.5 * signal + 0.05 * rng.normal())
        dims = tuple(rng.uniform(0.05, 1.0, 3))
        item_id = f"{with_split or 's'}{seed}_{i}"
        rows.append(row(item_id, kg=density * dims[0] * dims[1] * dims[2], dims=dims,
                        ptype=ptype, split=with_split))
        emb[item_id] = np.concatenate([[signal], rng.normal(size=7)]).astype(np.float32)
    return rows, emb


FAST = dict(hidden=32, max_epochs=40, patience=40, min_type_count=5, lr=3e-3)


def test_dim_features_and_log_volume():
    r = [row("a", dims=(0.5, 0.1, 0.2))]
    f = dim_features(r)[0]
    assert f[:3] == pytest.approx(np.log([0.5, 0.1, 0.2]))
    assert f[3:6] == pytest.approx(np.log([0.1, 0.2, 0.5]))      # sorted copy
    assert f[6] == pytest.approx(math.log(0.01)) and log_volume(r)[0] == pytest.approx(f[6])


def test_featurizer_groups_rare_types_and_uses_training_statistics_only():
    train, _ = synthetic(40, 0)
    train.append(row("rare", ptype="UNICORN"))
    f = Featurizer(HeadConfig(min_type_count=5), train)
    assert set(f.type_index) == {OTHER, "FOAM", "WOOD"}
    _, types, image = f.inputs([row("q", ptype="UNICORN"), row("r", ptype="NEW"), row("s", ptype="WOOD")])
    assert types.tolist() == [0, 0, f.type_index["WOOD"]]
    assert image.shape == (3, 0)                         # images switched off


def test_head_learns_type_and_beats_the_global_median():
    train, _ = synthetic(400, 0)
    val, _ = synthetic(100, 1)
    test, _ = synthetic(200, 2)
    head = train_head(train, val, HeadConfig(**FAST))
    mu, sigma = head.predict_log_mass(test)
    true = np.array([r["weight_kg"] for r in test])
    base_mu, _ = GlobalMedian().fit(train).predict(test)
    assert metrics.alde(np.exp(mu), true) < 0.6 * metrics.alde(np.exp(base_mu + log_volume(test)), true)
    # The stated uncertainty is in the right ballpark (true spread is ~0.5).
    assert 0.3 < float(np.mean(sigma)) < 0.8
    assert 0.5 < metrics.coverage(np.log(true), mu, sigma) < 0.85


def test_image_embedding_adds_information():
    train, e1 = synthetic(400, 0)
    val, e2 = synthetic(100, 1)
    test, e3 = synthetic(200, 2)
    emb = {**e1, **e2, **e3}
    true = np.array([r["weight_kg"] for r in test])
    plain = train_head(train, val, HeadConfig(**FAST))
    with_image = train_head(train, val, HeadConfig(use_image=True, image_dropout=0.0, **FAST), emb)
    err_plain = metrics.alde(np.exp(plain.predict_log_mass(test)[0]), true)
    err_image = metrics.alde(np.exp(with_image.predict_log_mass(test)[0]), true)
    assert err_image < 0.6 * err_plain


def test_training_is_reproducible_for_a_seed():
    train, _ = synthetic(200, 0)
    val, _ = synthetic(50, 1)
    a = train_head(train, val, HeadConfig(seed=3, **FAST)).predict(val)
    b = train_head(train, val, HeadConfig(seed=3, **FAST)).predict(val)
    c = train_head(train, val, HeadConfig(seed=4, **FAST)).predict(val)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_mass_target_needs_no_dimensions():
    """The 'no sizes' ablation predicts ln(mass) directly; predict_log_mass
    must then NOT add the volume on top."""
    train, e1 = synthetic(200, 0)
    val, e2 = synthetic(50, 1)
    head = train_head(train, val, HeadConfig(use_dims=False, use_type=False, use_image=True,
                                             target="mass", **FAST), {**e1, **e2})
    mu_direct, _ = head.predict(val)
    mu_mass, _ = head.predict_log_mass(val)
    assert np.array_equal(mu_direct, mu_mass)
    dens = train_head(train, val, HeadConfig(**FAST))
    assert np.allclose(dens.predict_log_mass(val)[0], dens.predict(val)[0] + log_volume(val))


def test_missing_embedding_is_an_error_not_a_silent_zero():
    train, emb = synthetic(60, 0)
    val, _ = synthetic(20, 1)                            # embeddings for val left out
    with pytest.raises(KeyError, match="no image embedding"):
        train_head(train, val, HeadConfig(use_image=True, **FAST), emb)


def test_head_with_no_inputs_is_refused():
    train, _ = synthetic(60, 0)
    with pytest.raises(ValueError, match="at least one"):
        train_head(train, train, HeadConfig(use_dims=False, use_type=False, **FAST))


# ---- embedding cache --------------------------------------------------------

def test_embedding_cache_round_trip(tmp_path):
    path = str(tmp_path / "emb" / "model.npz")
    assert load_embeddings(path) == {}
    emb = {"B2": np.arange(4, dtype=np.float32), "B1": np.ones(4, dtype=np.float32) / 3}
    save_embeddings(path, emb)
    back = load_embeddings(path)
    assert set(back) == {"B1", "B2"} and back["B1"].dtype == np.float32
    assert np.allclose(back["B2"], emb["B2"]) and np.allclose(back["B1"], emb["B1"], atol=1e-3)
