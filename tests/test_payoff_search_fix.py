"""Tests for C8's search fix: start scored, best kept, local refinement, same budget.
Small budgets.

Run with: uv run python -m pytest tests/test_payoff_search_fix.py
"""

import cma
import numpy as np
import pytest

from estimates import ObjectEstimate, ParamEstimate
from payoff import real_objects as ro
from payoff.calibrate import CmaCalibrator, MapCalibrator, observe, plan_pushes
from payoff.env import BOX_ID, Simulator

SIZE = (0.175, 0.089, 0.038)  # the sugar box, lying down
TRUE = {"friction": 0.5, "mass": 0.514, "com_x": 0.01, "com_y": -0.004}
NAMES = ("friction", "mass", "com_x", "com_y")


def estimate(mean, std):
    units = ("dimensionless", "kg", "m", "m")
    return ObjectEstimate(id=BOX_ID, dimensions_m=SIZE, params={
        n: ParamEstimate(mean[n], std[n], u, "default") for n, u in zip(NAMES, units)})


GOOD = estimate(TRUE, {"friction": 0.1, "mass": 0.1, "com_x": 0.005, "com_y": 0.005})


@pytest.fixture(scope="module")
def sim():
    simulator = Simulator(nthread=1, size=SIZE)
    yield simulator
    simulator.close()


@pytest.fixture(scope="module")
def pushes(sim):
    planned = plan_pushes(sim, GOOD, 2, np.random.default_rng(0))
    return observe(sim, sim.model_with(TRUE), planned, np.random.default_rng(1))


def counting(calibrator):
    """Record every batch the calibrator simulates."""
    batches, score = [], calibrator.score

    def recorded(units, loss, pushes):
        batches.append(np.array(units, dtype=float))
        return score(units, loss, pushes)
    calibrator.score = recorded
    return batches


@pytest.mark.parametrize("kind", [CmaCalibrator, MapCalibrator])
def test_start_is_scored_first_and_budget_is_exact(sim, pushes, kind):
    cal = kind(sim, 20, seed=3, polish=True)
    batches = counting(cal)
    cal(GOOD, pushes)
    assert cal.budget() == 24
    np.testing.assert_allclose(batches[0], [cal.start(GOOD)[0]])
    assert sum(len(b) for b in batches) == cal.worlds_used == 24
    assert 0 < cal.cma_worlds < 23  # both parts got some


@pytest.mark.parametrize("kind", [CmaCalibrator, MapCalibrator])
def test_answer_never_scores_worse_than_the_start(sim, pushes, kind):
    cal = kind(sim, 20, seed=5, polish=True)
    out = cal(GOOD, pushes)
    loss = cal.objective(GOOD, pushes)
    start, answer = cal.score([cal.start(GOOD)[0], cal.to_units(
        {n: out.params[n].mean for n in NAMES})], loss, pushes)
    assert answer <= start + 1e-9
    assert answer == pytest.approx(cal.best_loss)


def test_switched_off_is_the_old_search(sim, pushes):
    """polish=False gives what C6/C7's loop gave, number for number."""
    cal = CmaCalibrator(sim, 20, seed=2)
    out = cal(GOOD, pushes)
    # C6's loop, copied.
    centre, step = cal.start(GOOD)
    loss = cal.objective(GOOD, pushes)
    es = cma.CMAEvolutionStrategy(centre, 1.0, {"bounds": [0, 1], "CMA_stds": step,
                                                "maxfevals": 20, "seed": 3, "verbose": -9})
    while not es.stop():
        units = es.ask()
        es.tell(units, cal.score(units, loss, pushes).tolist())
    old = cal.to_params(es.result.xbest)
    assert all(out.params[n].mean == pytest.approx(old[n], rel=1e-12) for n in NAMES)
    assert cal.worlds_used == es.result.evaluations == cal.budget()


def test_rows_switch_the_fix(sim):
    assert not ro.make_calibrator(sim, ro.Row("a", "part_b", 2, 10), 0).polish
    on = ro.make_calibrator(sim, ro.Row("b", "part_b", 2, 10, "map", polish=True), 0)
    assert type(on) is MapCalibrator and on.polish
