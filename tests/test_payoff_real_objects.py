"""Tests for the linked pipeline (tracker item C6). Tiny settings, no network.

Run with: uv run python -m pytest tests/test_payoff_real_objects.py
"""

import numpy as np
import pytest

from estimates import ParamEstimate
from payoff import real_objects as ro
from payoff.calibrate import CmaCalibrator, box_paths, observe, path_loss, plan_pushes
from payoff.env import Simulator, box_error, distance_to_box, initial_state, pusher_start, size_of
from payoff.median import lognormal_median
from payoff.planner import PlannerConfig

SIZE = (0.175, 0.089, 0.038)  # the sugar box, lying down
TRUE = {"friction": 0.5, "mass": 0.514, "com_x": 0.01, "com_y": -0.004}


def make_object(mass=0.4):
    params = {"mass": ParamEstimate(mass, 0.1, "kg", "near_match"),
              "friction": ParamEstimate(0.38, 0.17, "dimensionless", "material_table")}
    return {"id": 4, "scan": "004_sugar_box", "name": "Sugar box", "mass_kg": 0.514,
            "size": SIZE, "part_b": ro.on_table(params, SIZE)}


@pytest.fixture(scope="module")
def sim():
    simulator = Simulator(nthread=1, size=SIZE)
    yield simulator
    simulator.close()


def test_world_takes_the_objects_size(sim):
    assert size_of(sim.base) == pytest.approx(SIZE)
    state = initial_state(sim.base)[None, :]
    assert box_error(state, np.zeros(2), SIZE)[0] == pytest.approx(0.0)
    # Along the long side the pusher must start beyond its end.
    start = pusher_start(state, np.array([[1.0, 0.0]]), np.zeros(1), SIZE)
    assert start[0, 0] < -SIZE[0] / 2
    assert 0.015 < distance_to_box(state, start, SIZE)[0] < 0.022


def test_calibration_recovers_the_truth_from_clean_pushes(sim):
    estimate = make_object()["part_b"]
    pushes = plan_pushes(sim, estimate, 4, np.random.default_rng(0))
    real = sim.model_with(TRUE)
    seen = observe(sim, real, pushes, np.random.default_rng(1))
    assert path_loss(box_paths(sim, [real], pushes), seen.seen)[0] < 2e-5  # only camera noise
    calibrator = CmaCalibrator(sim, worlds=300)
    fitted = calibrator(estimate, seen)
    assert 300 <= calibrator.worlds_used < 320
    assert fitted.params["mass"].mean == pytest.approx(TRUE["mass"], rel=0.15)
    assert fitted.params["friction"].mean == pytest.approx(TRUE["friction"], rel=0.15)
    assert fitted.params["mass"].source == "calibration"
    again = CmaCalibrator(sim, worlds=300)(estimate, seen)
    assert again.params == fitted.params


def test_nothing_is_seen_after_the_box_leaves_the_view(sim):
    light = sim.model_with({**TRUE, "mass": 0.01, "friction": 0.2})
    pushes = plan_pushes(sim, make_object(mass=2.0)["part_b"], 1, np.random.default_rng(0))
    seen = observe(sim, light, pushes, np.random.default_rng(1)).seen
    assert np.isfinite(seen[0, 0]).all() and np.isnan(seen[0, -1]).all()
    assert np.isfinite(path_loss(box_paths(sim, [light], pushes), seen)).all()


def test_episode_is_repeatable_and_scores_every_condition(sim):
    rows = (ro.ROWS[0], ro.ROWS[2], ro.Row("tiny", "part_b", 1, 8))
    config = PlannerConfig(population=16, iterations=2, n_elite=4)
    first = ro.run_episode(sim, 4000, make_object(), rows, config)
    assert first == ro.run_episode(sim, 4000, make_object(), rows, config)
    assert first["true"]["mass"] == 0.514
    # C11: Part B's mass is planned from the middle of its lognormal (mean 0.4, std 0.1)
    assert first["rows"]["Part B"]["believed"]["mass"] == pytest.approx(lognormal_median(0.4, 0.1))
    assert first["rows"]["truth"]["believed"] == first["true"]
    assert first["rows"]["tiny"]["worlds"] == 16  # CMA-ES finishes the round it is in


def test_defaults_ignore_the_object():
    rng = np.random.default_rng(0)
    true, target = ro.draw_episode(rng, make_object())
    assert 0.15 <= np.linalg.norm(target) <= 0.35
    estimate = ro.starting_estimate("defaults", true, make_object())
    assert estimate.params["mass"].source == "default"
    assert estimate.params["mass"].mean == pytest.approx(0.65, abs=0.01)


def test_a_cache_miss_refuses_instead_of_spending():
    client = ro.NoPaidCalls()
    with pytest.raises(RuntimeError, match="no paid API calls"):
        client.messages.create(model="x")
    assert client.refused == 1


def test_intervals_resample_objects():
    results = [{"object": o, "rows": {"a": {"open": v}}} for o, v in
               (("x", 1), ("x", 2), ("y", 3), ("y", 4))]
    assert ro.errors(results, "a", "open").tolist() == [[1, 2], [3, 4]]
