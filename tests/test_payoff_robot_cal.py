"""Tests for A19: the simulator's own reality & payoff/robot_cal.py."""

import numpy as np

from payoff import mismatch
from payoff.calibrate import box_paths, plan_pushes
from payoff.env import Simulator
from payoff.robot_cal import (ROBOT, RobotCalibrator, calibration_kit, known_estimate, record_kit,
                              robot_of)

PARAMS = {"friction": 0.4, "mass": 0.5, "com_x": 0.01, "com_y": -0.005}


def _paths(sim, models):
    pushes = plan_pushes(sim, known_estimate(calibration_kit(np.random.default_rng(0), 1)[0]), 2,
                         np.random.default_rng(1))
    return box_paths(sim, models, pushes)


def test_no_reality_is_byte_identical_to_before():
    sim = Simulator(nthread=1)
    try:
        a, b = _paths(sim, [sim.model_with(PARAMS)]), _paths(sim, [sim.model_with(PARAMS, None)])
        assert np.array_equal(a, b)
    finally:
        sim.close()


def test_own_reality_is_used_unless_told_otherwise():
    weak = mismatch.Reality(force_gain=0.7)
    own, plain = Simulator(nthread=1, reality=weak), Simulator(nthread=1)
    try:
        assert own.model_with(PARAMS).actuator_gear[0, 0] == 0.7
        assert own.model_with(PARAMS, None).actuator_gear[0, 0] == 1.0
        assert own.model_with(PARAMS, mismatch.SAME).actuator_gear[0, 0] == 1.0
        assert np.array_equal(_paths(own, [own.model_with(PARAMS)]),
                              _paths(plain, [plain.model_with(PARAMS, weak)]))
    finally:
        own.close()
        plain.close()


def test_kits_are_nested_and_in_range():
    five = calibration_kit(np.random.default_rng([3, 19]), 5)
    assert calibration_kit(np.random.default_rng([3, 19]), 2) == five[:2]
    for obj in five:
        assert obj.size[0] >= obj.size[1] >= obj.size[2] and 0.2 <= obj.mass <= 2.0
        assert 0.2 <= obj.friction <= 0.8


def test_units_round_trip():
    cal = RobotCalibrator()
    r = mismatch.HELD_OUT["Part A's pusher"]
    fitted = robot_of(cal.robot(cal.robot_units(r)))
    assert all(np.isclose(getattr(fitted, n), getattr(r, n)) for n in ROBOT)
    obj = calibration_kit(np.random.default_rng(0), 1)[0]
    p = cal.object_params(obj, cal.object_units(obj, obj.friction, obj.com))
    assert np.isclose(p["friction"], obj.friction) and np.allclose([p["com_x"], p["com_y"]], obj.com)


def test_fit_beats_the_start_on_a_weak_motor():
    weak = mismatch.HELD_OUT["weak motor"]
    recorded = record_kit(calibration_kit(np.random.default_rng(0), 1), weak, np.random.default_rng(1),
                          n_push=3)
    cal = RobotCalibrator(worlds_per_dim=30, restarts=0)
    fit = cal.fit(recorded)
    sims = [Simulator(nthread=1, size=obj.size) for obj, _ in recorded]
    try:
        start = cal.loss(cal.start(recorded), recorded, sims)[0]
    finally:
        for s in sims:
            s.close()
    assert cal.best_loss < start
    assert fit.force_gain < 0.95
