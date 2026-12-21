"""Tests for calibration by maximum a posteriori (tracker item C7). Small budgets.

Run with: uv run python -m pytest tests/test_payoff_prior.py
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from estimates import ObjectEstimate, ParamEstimate
from payoff import real_objects as ro
from payoff.calibrate import (LOST_DISTANCE, NOISE_XY, NOISE_YAW, CmaCalibrator, MapCalibrator,
                              observe, path_nll, plan_pushes)
from payoff.env import BOX_ID, Simulator

SIZE = (0.175, 0.089, 0.038)  # the sugar box, lying down
TRUE = {"friction": 0.5, "mass": 0.514, "com_x": 0.01, "com_y": -0.004}


def estimate(mean, std, units=("dimensionless", "kg", "m", "m")):
    names = ("friction", "mass", "com_x", "com_y")
    return ObjectEstimate(id=BOX_ID, dimensions_m=SIZE, params={
        n: ParamEstimate(mean[n], std[n], u, "default") for n, u in zip(names, units) if n in mean})


@pytest.fixture(scope="module")
def sim():
    simulator = Simulator(nthread=1, size=SIZE)
    yield simulator
    simulator.close()


def test_likelihood_uses_the_camera_noise_and_sums_frames():
    seen = np.zeros((1, 3, 3))
    seen[0, 2] = np.nan                                # the last frame was not seen
    paths = np.zeros((2, 1, 3, 3))
    paths[0, 0, 0] = [NOISE_XY, 0, 0]                  # one std off in x: 0.5
    paths[0, 0, 1] = [0, 0, NOISE_YAW + 2 * math.pi]   # one std off in angle, wrapped: 0.5
    paths[1, 0, 0] = np.nan                            # blew up: as far as LOST_DISTANCE
    paths[:, 0, 2] = 5.0                               # unseen frames add nothing
    nll = path_nll(paths, seen)
    assert nll[0] == pytest.approx(1.0)
    assert nll[1] == pytest.approx(0.5 * (LOST_DISTANCE / NOISE_XY) ** 2)


def test_prior_is_log_scale_for_mass_and_meters_for_com(sim):
    cal = MapCalibrator(sim, worlds=10)
    est = estimate({"friction": 0.4, "mass": 0.5, "com_x": 0.0, "com_y": 0.0},
                   {"friction": 0.2, "mass": 0.1, "com_x": 0.01, "com_y": 0.01})
    prior = cal.prior(est)
    at = (np.array([math.log(0.4), math.log(0.5), 0.0, 0.01]) - cal.low) / cal.span
    sigma_mass = math.sqrt(math.log1p(0.2 ** 2))
    assert cal.prior_nll(at, prior)[0] == pytest.approx(0.5)  # one std off in com_y
    at[1] += sigma_mass / cal.span[1]                           # & one log-std off in mass
    assert cal.prior_nll(at, prior)[0] == pytest.approx(1.0)


def test_confident_prior_and_no_data_stays_at_the_prior(sim):
    est = estimate({"friction": 0.3, "mass": 0.8, "com_x": 0.005, "com_y": 0.0},
                   {"friction": 0.006, "mass": 0.016, "com_x": 0.001, "com_y": 0.001})
    pushes = plan_pushes(sim, est, 1, np.random.default_rng(0))
    seen = observe(sim, sim.model_with(TRUE), pushes, np.random.default_rng(1)).seen
    blind = replace(pushes, seen=np.full_like(seen, np.nan))  # the camera saw nothing
    # 200 worlds, so the search itself settles well inside the tolerances below: at 60
    # it stopped up to 0.02 off in friction (over 40 seeds on a Mac; 0.004 at 200), &
    # CPUs round differently, so Linux & Windows landed outside 3% where Macs passed.
    out = MapCalibrator(sim, worlds=200)(est, blind)
    assert out.params["mass"].mean == pytest.approx(0.8, rel=0.03)
    assert out.params["friction"].mean == pytest.approx(0.3, rel=0.03)
    assert out.params["com_x"].mean == pytest.approx(0.005, abs=0.002)


def test_lots_of_data_beats_a_vague_wrong_prior(sim):
    est = estimate({"friction": 0.38, "mass": 1.0, "com_x": 0.0, "com_y": 0.0},
                   {"friction": 0.3, "mass": 1.0, "com_x": 0.02, "com_y": 0.01})
    pushes = plan_pushes(sim, est, 4, np.random.default_rng(0))
    seen = observe(sim, sim.model_with(TRUE), pushes, np.random.default_rng(1))
    cal = MapCalibrator(sim, worlds=300)
    out = cal(est, seen)
    assert out.params["mass"].mean == pytest.approx(TRUE["mass"], rel=0.15)
    # Friction settles less well than mass here: 0.43 to 0.52 over 20 search seeds on a
    # Mac, 0.415 on Linux & Windows. 20% allows that & still rejects the prior's 0.38.
    assert out.params["friction"].mean == pytest.approx(TRUE["friction"], rel=0.2)
    assert out.params["mass"].source == "calibration"
    assert "MAP" in out.params["mass"].note
    assert cal(est, seen).params == out.params  # repeatable


def test_zero_or_missing_std_does_not_crash(sim):
    est = estimate({"friction": 0.5, "mass": 0.514, "com_x": 0.0},
                   {"friction": 0.0, "mass": 0.0, "com_x": 0.0})  # com_y missing
    cal = MapCalibrator(sim, worlds=20)
    mean, std = cal.prior(est)
    assert np.all(std[:3] > 0) and np.isnan(std[3])  # the format refuses a NaN std
    pushes = plan_pushes(sim, est, 1, np.random.default_rng(0))
    seen = observe(sim, sim.model_with(TRUE), pushes, np.random.default_rng(1))
    out = cal(est, seen)
    assert out.params["mass"].mean == pytest.approx(0.514, rel=0.1)  # held by std 0
    assert set(out.params) >= {"friction", "mass", "com_x", "com_y"}


def test_rows_pick_the_calibrator(sim):
    assert type(ro.make_calibrator(sim, ro.Row("a", "part_b", 2, 10), 0)) is CmaCalibrator
    assert type(ro.make_calibrator(sim, ro.Row("b", "part_b", 2, 10, "map"), 0)) is MapCalibrator
