"""A8: choosing pushes. No MIT Push data needed."""

import numpy as np
import pytest

from payoff import bench_a8 as a8
from payoff import bench_c13 as c13


def test_particles_fixed_and_in_range():
    u1, t1 = a8.particles()
    u2, _ = a8.particles()
    np.testing.assert_array_equal(u1, u2)
    assert u1.shape == (a8.N_PART, 4) and 0 <= u1.min() and u1.max() <= 1
    assert np.all(t1[:, :2] >= 0.05 - 1e-12) and np.all(t1[:, :2] <= 1.5 + 1e-12)


def test_score_limits():
    rng = np.random.default_rng(0)
    unit = rng.uniform(size=(200, 4))
    prior = np.full(200, 1 / 200)
    nothing = a8.score(np.zeros((200, 200)), prior, unit)
    spread = ((unit - unit.mean(0)) ** 2).sum(1).mean()
    assert nothing == pytest.approx(spread, rel=1e-9)        # no pushes: the prior's spread
    tells_apart = np.full((200, 200), 1.0)
    np.fill_diagonal(tells_apart, 0.0)
    assert a8.score(tells_apart, prior, unit) == pytest.approx(0, abs=1e-12)


def test_offline_prefers_informative_and_not_repeats():
    rng = np.random.default_rng(1)
    unit = rng.uniform(size=(64, 4))
    # push 0 tells nothing; push 1 separates by number 0; push 2 by number 1; push 3 = copy of push 1
    by = lambda k: ((unit[:, None, k] - unit[None, :, k]) * 0.01) ** 2
    dists = [np.zeros((64, 64)), by(0), by(1), by(0)]
    chosen = a8.choose_offline(dists, [0, 1, 2, 3], unit, n=2)
    assert 0 not in chosen
    assert set(chosen) in ({1, 2}, {3, 2})


def test_as_it_goes_concentrates_on_the_truth():
    rng = np.random.default_rng(2)
    unit = rng.uniform(size=(64, 4))
    truth = 17
    feats = [rng.normal(size=(64,)) * 0.01 for _ in range(6)]
    dists = [(f[:, None] - f[None]) ** 2 for f in feats]
    record = lambda k: (feats[k] - feats[k][truth]) ** 2
    chosen, belief = a8.choose_as_it_goes(dists, list(range(6)), unit, record, n=4)
    assert len(set(chosen)) == 4
    assert belief.argmax() == truth and belief[truth] > 0.9


def test_pair_loss_matches_c13_loss_and_caps_blowups():
    rng = np.random.default_rng(3)
    sims = rng.normal(size=(5, 10, 3)) * 0.002
    d = a8.pair_loss(sims)
    diff = sims[1] - sims[3]
    diff[:, 2] *= c13.YAW_WEIGHT
    assert d[1, 3] == pytest.approx(((diff ** 2).sum(1)).mean())
    np.testing.assert_allclose(d, d.T)
    np.testing.assert_allclose(a8.loss_to(sims, sims[2]), d[2])
    sims[0] = np.nan
    assert a8.pair_loss(sims)[0, 1] == pytest.approx(c13.LOSS_CAP ** 2)


def test_belief_and_particle_mean():
    unit, _ = a8.particles()
    losses = np.full(a8.N_PART, 1.0)
    losses[5] = 0.0
    b = a8.belief_after(losses)
    assert b.argmax() == 5 and b.sum() == pytest.approx(1)
    np.testing.assert_allclose(a8.particle_mean(b, unit), a8.ae.SPACE.from_unit(unit[5]), rtol=1e-6)
