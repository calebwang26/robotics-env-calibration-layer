"""Tests for payoff/active.py & the editor's keep-start (tracker item C16)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from estimates import ParamEstimate
from payoff import active as ac
from payoff import real_objects as ro
from payoff.calibrate import (NAMES, Pushes, box_paths, mean_std, observe, path_loss, path_nll,
                              plan_pushes, search_coordinates)
from payoff.env import Simulator
from tests.test_c12 import box_object  # noqa: F401  (a fixture)

SIZE = (0.175, 0.089, 0.038)  # the sugar box, lying down
TRUE = {"friction": 0.5, "mass": 0.514, "com_x": 0.01, "com_y": -0.004}


def make_estimate(mass=0.4, mass_std=0.15):
    return ro.on_table({"mass": ParamEstimate(mass, mass_std, "kg", "near_match"),
                        "friction": ParamEstimate(0.38, 0.17, "dimensionless", "material_table")}, SIZE)


@pytest.fixture(scope="module")
def sim():
    simulator = Simulator(nthread=1, size=SIZE)
    yield simulator
    simulator.close()


@pytest.fixture(scope="module")
def recorded(sim):
    pushes = plan_pushes(sim, make_estimate(), 3, np.random.default_rng(0))
    return observe(sim, sim.model_with(TRUE), pushes, np.random.default_rng(1))


def test_the_prior_is_the_estimates_lognormal(sim):
    belief = ac.prior_belief(sim, make_estimate())
    z = np.random.default_rng(0).standard_normal((20000, 4))
    mass = np.exp(belief.coordinates(z)[:, 1])
    assert np.median(mass) == pytest.approx(0.4, rel=0.02)
    assert np.log(mass).std() == pytest.approx(math.sqrt(math.log1p((0.15 / 0.4) ** 2)), rel=0.02)
    exact = replace(make_estimate(), params={**make_estimate().params,
                                             "mass": ParamEstimate(0.4, 0.0, "kg", "measured")})
    assert (ac.prior_belief(sim, exact).std > 0).all()


def test_misfit_without_extras_is_the_camera_likelihood(sim, recorded):
    models = [sim.model_with(TRUE), sim.model_with({**TRUE, "mass": 0.05})]
    paths = box_paths(sim, models, recorded)
    nll = path_nll(paths.copy(), recorded.seen)
    assert np.allclose(ac.misfit(paths.copy(), recorded.seen, SIZE, 1.0, 0.0), nll)
    assert np.allclose(ac.misfit(paths.copy(), recorded.seen, SIZE, 10.0, 0.0), nll / 10)
    assert (ac.misfit(paths.copy(), recorded.seen, SIZE, 1.0, 0.1) < nll).all()


def test_angles_wrap(sim):
    seen, path = np.zeros((1, 25, 3)), np.zeros((1, 1, 25, 3))
    seen[..., 2], path[..., 2] = math.pi - 0.01, -math.pi + 0.01
    assert ac.misfit(path, seen, SIZE, 1.0, 0.0)[0] < 25


def test_the_belief_moves_to_the_truth_and_narrows(sim, recorded):
    before = ac.prior_belief(sim, make_estimate())
    after = ac.updated(sim, before, recorded, np.random.default_rng(2), (32, 5))
    truth = search_coordinates([TRUE[n] for n in NAMES], np.zeros(4))[0]
    miss = np.abs(after.coordinates(after.centre) - truth)
    assert miss[0] < 0.2 and miss[1] < 0.2
    assert np.trace(after.cov) < 0.5 * np.trace(before.cov)
    assert after.worlds == 160 and after.weight.sum() == pytest.approx(1)
    assert 1 / (after.weight ** 2).sum() >= 0.95 * ac.MIN_ESS


def test_nothing_seen_teaches_nothing(sim, recorded):
    blind = replace(recorded, seen=np.full_like(recorded.seen, np.nan))
    after = ac.updated(sim, ac.prior_belief(sim, make_estimate()), blind, np.random.default_rng(0), (400, 2))
    assert np.allclose(np.sqrt(np.diag(after.cov)), 1, atol=0.25)
    assert np.allclose(after.centre, 0, atol=0.25)


def test_a_push_that_shows_nothing_leaves_all_the_doubt():
    z = np.random.default_rng(0).standard_normal((32, 4))
    frames = np.linspace(0, 1, 25)
    still = np.zeros((32, 25, 3))
    telling = still.copy()
    telling[..., 0] = 0.05 * z[:, :1] * frames        # travel shows the first number
    left = ac.doubt_left(z, np.stack([still, telling], axis=1), np.eye(4), SIZE, 1.0, 0.0)
    assert left[0] == pytest.approx(4, rel=1e-3) and left[1] < 3.1


def test_tipping_and_leaving_are_unsafe():
    tall = Simulator(nthread=1, size=(0.06, 0.06, 0.2))
    try:
        push = plan_pushes(tall, make_estimate(), 1, np.random.default_rng(0))
        along = push.force_xy / np.linalg.norm(push.force_xy)
        pushes = Pushes(np.repeat(push.pusher_xy, 2, axis=0), np.concatenate([1e-3 * along, 25 * along]))
        models = [tall.model_with({**TRUE, "com_x": 0.0, "com_y": 0.0, "friction": 1.0})]
        paths, unsafe = ac.outlook(tall, models, pushes)
        assert unsafe.tolist() == [[False, True]]
        assert np.allclose(paths[:, 0], box_paths(tall, models, pushes)[:, 0])
        # max_tilt: the default is MAX_TILT; inf lets the object turn over, not leave the view.
        lean = Pushes(np.repeat(push.pusher_xy, 2, axis=0), np.concatenate([10 * along, 25 * along]))
        near = np.linalg.norm(np.nan_to_num(box_paths(tall, models, lean)[0, :, :, :2], nan=9), axis=-1).max(axis=1) < 1
        assert ac.outlook(tall, models, lean, ac.MAX_TILT)[1].tolist() == ac.outlook(tall, models, lean)[1].tolist()
        assert ac.outlook(tall, models, lean)[1][0, 0] and near[0]
        assert ac.outlook(tall, models, lean, math.inf)[1][0].tolist() == (~near).tolist()
    finally:
        tall.close()


def test_choosing_only_sees_recordings_and_is_repeatable(sim):
    real, asked = sim.model_with(TRUE), []

    def act(push, k):
        asked.append(k)
        assert push.seen is None and len(push.force_xy) == 1
        return ac.camera(sim, real, 7)(push, k)
    three = ac.choose_pushes(sim, make_estimate(), 3, act, np.random.default_rng([7, 5]))
    assert asked == [0, 1, 2] and three.pushes.seen.shape == (3, 25, 3)
    # The first pushes do not depend on how many follow.
    two = ac.recorded_pushes(sim, real, make_estimate(), 7, 2, choose=True)
    assert np.array_equal(two.force_xy, three.pushes.force_xy[:2])
    assert np.array_equal(two.seen, three.pushes.seen[:2])
    assert three.worlds[0] == ac.PARTICLES * ac.CANDIDATES


def test_options_off_change_nothing(sim):
    real = sim.model_with(TRUE)
    mine = ac.recorded_pushes(sim, real, make_estimate(), 5, 2)
    old = ro.recorded_pushes(sim, real, make_estimate(), 5, 2)
    assert np.array_equal(mine.seen, old.seen) and np.array_equal(mine.force_xy, old.force_xy)
    row = ac.Row("a", "part_b", 2, 16)
    assert not (row.choose or row.keep_start or row.tested)
    new = ac.make_calibrator(sim, row, 3)(make_estimate(), old)
    assert new == ro.make_calibrator(sim, ro.Row("a", "part_b", 2, 16), 3)(make_estimate(), old)


def test_tested_std_keeps_the_means(sim, recorded):
    row = ac.Row("a", "part_b", 2, 16)
    plain = ac.make_calibrator(sim, row, 3)(make_estimate(), recorded)
    calibrate = ac.make_calibrator(sim, replace(row, tested=True), 3)
    out = calibrate(make_estimate(), recorded)
    assert [out.params[n].mean for n in NAMES] == [plain.params[n].mean for n in NAMES]
    assert calibrate.worlds_used == calibrate.calibrator.worlds_used + ac.FINAL[0] * ac.FINAL[1]
    # The std is the belief's spread about the answer, read back by search_coordinates.
    at, spread = search_coordinates(*mean_std(out))
    b = calibrate.belief
    assert np.allclose(spread ** 2, b.weight @ (b.coordinates(b.z) - at) ** 2)


def test_choosing_and_the_tested_std_run_in_a_scan_world(box_object):  # noqa: F811
    """Benchmark v2 plans in payoff/scan_world.py."""
    from payoff.scan_world import ScanSim
    sim = ScanSim(box_object)
    try:
        estimate = box_object["part_b"]
        real = sim.model_with({"friction": 0.5, "mass": 0.3, "com_x": 0.005, "com_y": 0.0})
        pushes = ac.recorded_pushes(sim, real, estimate, 1, 2, choose=True)
        out = ac.make_calibrator(sim, ac.Row("a", "part_b", 2, 16, tested=True), 1)(estimate, pushes)
        assert pushes.seen.shape == (2, 25, 3) and all(out.params[n].std > 0 for n in NAMES)
    finally:
        sim.close()


class StubEditor:
    """Always answers the same place in the editor's unit range."""

    def __init__(self, unit):
        self.unit = np.array([unit])

    def predict_unit(self, ds):
        return self.unit, np.full((1, 4), 0.1)


def test_keep_start_never_fits_worse_and_costs_nothing(sim, recorded):
    from payoff.editor import SPACE, EditorCalibrator
    good = make_estimate(mass=0.5)
    bad = StubEditor(SPACE.to_unit(np.array([0.1, 5.0, 0.4, 0.4])))
    off, on = (EditorCalibrator(sim, bad, rounds=2, keep_start=k) for k in (False, True))
    loss = lambda e: path_loss(box_paths(sim, [sim.model_with({n: e.params[n].mean for n in NAMES})],
                                         recorded), recorded.seen)[0]
    worse, kept = off(good, recorded), on(good, recorded)
    assert loss(worse) > loss(good) and on.kept_start and not off.kept_start
    assert kept.params["mass"].mean == pytest.approx(0.5) and kept.params["mass"].std == pytest.approx(0.15)
    assert on.worlds_used == off.worlds_used == 3
    right = StubEditor(SPACE.to_unit(np.array([0.5, 0.514, 0.01 / SIZE[0], -0.004 / SIZE[1]])))
    off, on = (EditorCalibrator(sim, right, rounds=2, keep_start=k) for k in (False, True))
    assert on(good, recorded) == off(good, recorded) and not on.kept_start


