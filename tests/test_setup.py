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
