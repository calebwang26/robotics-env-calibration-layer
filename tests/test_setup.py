"""Tests for envs/setup.py: parameter scaling, object sampling & the wide setup."""

import numpy as np
import pytest
import torch

from datagen.generate import generate
from editor.model import Editor, load_editor, save_editor
from envs.push_box import sample_pushes, sample_theta
from envs.setup import MASS, NARROW, WIDE


@pytest.mark.parametrize("setup", [NARROW, WIDE])
def test_unit_round_trip(setup):
    theta = np.array([setup.low, (setup.low + setup.high) / 2, setup.high])
    u = setup.to_unit(theta)
    assert np.allclose(u[0], 0) and np.allclose(u[2], 1)
    assert np.allclose(setup.from_unit(u), theta)


def test_log_mass_makes_errors_relative():
    u = WIDE.to_unit([[0.5, m, 0, 0] for m in (0.1, 0.2, 4.0, 8.0)])[:, MASS]
    assert np.isclose(u[1] - u[0], u[3] - u[2])  # doubling is the same step anywhere


def test_narrow_draws_the_original_random_numbers():
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    want = (sample_theta(a), sample_theta(a), *sample_pushes(a))
    for x, y in zip(NARROW.sample_pair(b), want):
        assert np.array_equal(x, y)


def test_wide_masses_guess_and_force():
    rng = np.random.default_rng(0)
    pairs = [WIDE.sample_pair(rng) for _ in range(2000)]
    nom, real = np.array([p[0][MASS] for p in pairs]), np.array([p[1][MASS] for p in pairs])
    assert real.min() >= WIDE.mass_low and real.max() <= WIDE.mass_high
    assert nom.min() >= WIDE.mass_low and nom.max() <= WIDE.mass_high
    inside = (nom > WIDE.mass_low) & (nom < WIDE.mass_high)
    assert 0.4 < np.log(nom / real)[inside].std() < 0.55
    force = np.array([np.linalg.norm(p[3][:, 0], axis=-1).mean() for p in pairs])
    assert force[nom > 5].min() > 20 and force[nom < 0.2].max() < 12


def test_wide_rollouts_are_finite_and_test_objects_match_across_setups():
    a = generate(50, split="test", workers=1, setup=WIDE)
    b = generate(50, split="test", workers=1, setup=NARROW, real=WIDE)
    assert all(np.isfinite(v).all() for v in a.values())
    assert np.array_equal(a["theta_real"], b["theta_real"])


def test_checkpoint_keeps_the_setup_and_std_is_physical(tmp_path):
    ds = generate(8, split="test", workers=1, setup=WIDE)
    ed = Editor(WIDE)
    save_editor(ed, tmp_path / "e.pt")
    back = load_editor(tmp_path / "e.pt")
    assert back.setup == WIDE
    theta, std = ed.predict_theta(ds)
    assert np.allclose(back.predict_theta(ds)[0], theta)
    # One std up in log(mass) should move mass by about std (for small std).
    unit, unit_std = ed.predict_unit(ds)
    up = unit.copy()
    up[:, MASS] += 1e-3 * unit_std[:, MASS]
    assert np.allclose(WIDE.from_unit(up)[:, MASS] - theta[:, MASS], 1e-3 * std[:, MASS], rtol=0.02)
    assert torch.isfinite(torch.as_tensor(std)).all()


def test_wide_friction_round_trip_and_log_scale():
    from envs.setup import FRICTION, WIDE_FRICTION as W
    theta = np.array([W.low, W.high, [0.3, 1.0, 0.0, 0.0]])
    assert np.allclose(W.from_unit(W.to_unit(theta)), theta)
    u = W.to_unit([[f, 1.0, 0, 0] for f in (0.1, 0.2, 0.6, 1.2)])[:, FRICTION]
    assert np.isclose(u[1] - u[0], u[3] - u[2])


def test_wide_friction_test_objects_match_across_setups():
    from envs.setup import FRICTION, WIDE_FRICTION
    r1 = generate(40, split="test", workers=1, setup=WIDE, real=WIDE_FRICTION)
    r2 = generate(40, split="test", workers=1, setup=WIDE_FRICTION)
    assert np.array_equal(r1["theta_real"], r2["theta_real"])
    f = r2["theta_real"][:, FRICTION]
    assert f.min() >= 0.1 and f.max() <= 1.2 and (f < 0.2).any()


@pytest.mark.parametrize("kind,bias,std", [("catalog", 0.0, 0.63), ("everyday", 0.95, 1.18)])
def test_part_b_guesses_match_the_measured_errors(kind, bias, std):
    from dataclasses import replace
    from envs.setup import FRICTION, PART_B_GUESSES, WIDE_FRICTION
    setup = replace(PART_B_GUESSES, part_b=kind)
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    pairs = [setup.sample_pair(a) for _ in range(6000)]
    nom, real = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    # Same real objects as the setup it is compared with.
    assert np.array_equal(real, [WIDE_FRICTION.sample_pair(b)[1] for _ in range(6000)])
    assert (nom[:, 2:] == 0).all()
    # Middle masses & frictions, where clipping to the range barely matters.
    q = (real[:, MASS] > 0.4) & (real[:, MASS] < 0.8)
    err = np.log(nom[q, MASS] / real[q, MASS])
    assert abs(np.median(err) - bias) < 0.12
    lo, hi = np.percentile(err, [30, 70])  # inside the clipped tails
    assert abs((hi - lo) / 1.0488 - std) < 0.12
    q = (real[:, FRICTION] > 0.15) & (real[:, FRICTION] < 0.9)
    slope = np.polyfit(np.log(real[q, FRICTION]), np.log(nom[q, FRICTION]), 1)[0]
    assert 0.1 < slope < 0.32


def test_part_b_mix_contains_both_kinds():
    from envs.setup import PART_B_GUESSES
    from dataclasses import replace
    for mix, lo, hi in (("mixed", 0.25, 0.65), ("mixed_b17", -0.45, -0.05)):
        setup, rng = replace(PART_B_GUESSES, part_b=mix), np.random.default_rng(2)
        err = np.array([np.log(n[MASS] / r[MASS]) for n, r, _, _ in
                        (setup.sample_pair(rng) for _ in range(6000)) if 0.3 < r[MASS] < 1.0])
        assert lo < err.mean() < hi  # halfway between the two kinds' biases


def test_close_pairs_keep_the_object_and_pushes():
    from envs.setup import PART_B_CLOSE, PART_B_GUESSES
    close = 0
    for seed in range(600):
        n0, r0, _, act0 = PART_B_GUESSES.sample_pair(np.random.default_rng(seed))
        n1, r1, _, act1 = PART_B_CLOSE.sample_pair(np.random.default_rng(seed))
        assert np.array_equal(r0, r1) and np.array_equal(act0, act1)  # same object & pushes
        if not np.array_equal(n0, n1):
            close += 1
            assert np.abs(PART_B_CLOSE.to_unit(n1) - PART_B_CLOSE.to_unit(r1)).max() < 0.8
    assert 150 < close < 250  # about a third
