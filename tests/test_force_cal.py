"""payoff/force_cal.py & payoff/bench_c21.py (tracker item C21). A made-up block, no downloads."""

import json
import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from payoff import bench_c21 as c21
from payoff import bench_v2 as b2
from payoff import force_cal as fc
from payoff import real_objects as ro
from payoff.calibrate import CmaCalibrator, Pushes, path_loss
from payoff.env import PUSHER_VEL, PUSHER_XY, Simulator, initial_state
from payoff.mismatch import Reality

ROBOT = Reality(pusher_mass=0.2, pusher_damping=2.0, pusher_friction=0.4, force_gain=0.8)
NUMBERS = {"friction": 0.4, "mass": 0.5, "com_x": 0.005, "com_y": -0.004}


@pytest.fixture(scope="module")
def sim():
    s = Simulator(reality=ROBOT)
    yield s
    s.close()


@pytest.fixture(scope="module")
def pushes(sim):
    guess = ro.starting_estimate("defaults", None, {"size": sim.size})
    return b2.random_pushes(sim, guess, 5, 3)


def filmed(sim, pushes, sensor, reality=ROBOT, seed=1):
    real = sim.model_with(NUMBERS, reality)
    return fc.record(sim, real, reality, initial_state(sim.base), pushes, seed, sensor)


def test_contact_force_is_mujocos_own(sim, pushes):
    model, start = sim.model_with(NUMBERS), initial_state(sim.base)
    path = sim.push(model, start[None], pushes.pusher_xy[:1], pushes.force_xy[:1], whole_path=True)
    found = fc.contact_force(sim, path, Pushes(pushes.pusher_xy[:1], pushes.force_xy[:1]), ROBOT)[0]
    data = mujoco.MjData(model)
    start[PUSHER_XY], start[PUSHER_VEL] = pushes.pusher_xy[0], 0.0
    mujoco.mj_setState(model, data, start, b2.FULL_STATE)
    pusher, own = model.geom("pusher").id, []
    for step in range(sim.n_total):
        data.ctrl[:] = pushes.force_xy[0] * (step < sim.n_push)
        mujoco.mj_step(model, data)
        total = np.zeros(3)
        for i, c in enumerate(data.contact):
            if pusher in c.geom:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, wrench)
                total += (1 if c.geom[0] == pusher else -1) * c.frame.reshape(3, 3).T @ wrench[:3]
        own.append(total[:2])
    assert np.abs(own).max() > 1
    np.testing.assert_allclose(found, own, atol=1e-8)


def test_a_skipped_push_feels_nothing(sim):
    on_top = Pushes(np.zeros((1, 2)), np.array([[3.0, 0.0]]))  # the pusher's spot is taken
    _, force = fc.simulate(sim, [sim.model_with(NUMBERS)], on_top)
    assert np.abs(force).max() < 1e-9


def test_scaling_robot_and_object_changes_only_the_force(sim, pushes):
    s, paths, forces = 1.3, [], []
    for f in (1.0, s):
        robot = replace(ROBOT, pusher_mass=f * 0.2, pusher_damping=f * 2.0, force_gain=f * 0.8)
        world = Simulator(reality=robot)
        path, force = fc.simulate(world, [world.model_with({**NUMBERS, "mass": f * 0.5})], pushes)
        world.close()
        paths.append(path)
        forces.append(force)
    np.testing.assert_allclose(paths[0], paths[1], atol=1e-3)
    np.testing.assert_allclose(s * forces[0], forces[1], atol=1e-2)


def test_the_sensor_has_the_stated_errors():
    true = np.zeros((4000, 25, 2))
    got = fc.read_force(true, fc.Sensor(0.02, 0.05, 0.0), 0)
    assert got.std(axis=1).mean() == pytest.approx(0.02, rel=0.05)
    assert got.mean(axis=1).std() == pytest.approx(math.hypot(0.05, 0.02 / 5), rel=0.05)
    ones = [fc.read_force(np.ones((1, 1, 2)), fc.Sensor(0.0, 0.0, 0.05), k)[0, 0] for k in range(400)]
    assert np.ptp(ones, axis=1).max() == 0  # one factor per episode
    assert np.std(ones) == pytest.approx(0.05, rel=0.15)


def test_impulse_ignores_the_zero_offset():
    force = np.random.default_rng(0).normal(size=(3, 25, 2))
    np.testing.assert_allclose(fc.impulse(force), fc.impulse(force + 0.7), atol=1e-12)


def test_film_is_benchmark_v2s(sim, pushes):
    plain, felt = filmed(sim, pushes, None), filmed(sim, pushes, fc.GOOD)
    np.testing.assert_array_equal(plain.seen, felt.seen)
    assert not hasattr(plain, "force") and felt.force.shape == (5, 25, 2)


def test_nll_prefers_the_truth_and_force_adds_to_it(sim, pushes):
    seen = filmed(sim, pushes, fc.GOOD)
    worlds = [NUMBERS, {**NUMBERS, "mass": 0.7}, {**NUMBERS, "friction": 0.6}, {**NUMBERS, "com_x": 0.03}]
    paths, forces = fc.simulate(sim, [sim.model_with(w) for w in worlds], pushes)
    before = seen.seen.copy(), paths.copy()
    both, camera = fc.nll(paths, forces, seen), fc.nll(paths, None, filmed(sim, pushes, None))
    assert both.shape == (4,) and both.argmin() == 0 == camera.argmin()
    np.testing.assert_allclose(both - camera, fc.force_nll(forces, seen)[0])
    assert both[0] < 0.5 * 5 * (75 + 2)  # noise units: about half a unit per value, less by the logarithm
    np.testing.assert_array_equal(before[0], seen.seen)
    np.testing.assert_array_equal(before[1], paths)


def test_a_blown_up_world_is_worst_but_finite(sim, pushes):
    seen = filmed(sim, pushes, fc.GOOD)
    paths, forces = fc.simulate(sim, [sim.model_with(NUMBERS)] * 2, pushes)
    paths[1], forces[1] = np.nan, np.nan
    score = fc.nll(paths, forces, seen)
    assert np.isfinite(score).all() and score[1] > score[0]


def test_unseen_frames_say_nothing(sim, pushes):
    seen = filmed(sim, pushes, None)
    paths, _ = fc.simulate(sim, [sim.model_with(NUMBERS)], pushes)
    seen.seen[1, 10:] = np.nan
    moved = paths.copy()
    moved[:, 1, 10:] += 0.5
    np.testing.assert_allclose(fc.nll(paths, None, seen), fc.nll(moved, None, seen))


@pytest.fixture(scope="module")
def stronger(sim, pushes):
    """(factor, recording): reality's robot is 8% stronger & heavier than the calibrated one in everything."""
    s = 1.08
    robot = replace(ROBOT, pusher_mass=s * 0.2, pusher_damping=s * 2.0, force_gain=s * 0.8)
    return s, filmed(sim, pushes, fc.GOOD, robot)


def test_force_finds_the_robots_scale_and_leaves_the_plan_alone(sim, pushes, stronger, monkeypatch):
    """The score prefers the mass relative to the wrong robot, & from there the force gives the real
    one. The search is left out on purpose: with 300 worlds it lands elsewhere for 10 of 24 seeds,
    & which ones depends on the machine."""
    s, seen = stronger
    relative = {**NUMBERS, "mass": 0.5 / s}
    others = [NUMBERS, {**relative, "mass": 0.9 * 0.5 / s}, {**relative, "friction": 0.44}, {**relative, "friction": 0.36}]
    score = fc.nll(*fc.simulate(sim, [sim.model_with(n) for n in [relative, *others]], pushes), seen)
    assert score.argmin() == 0

    monkeypatch.setattr(CmaCalibrator, "__call__", lambda self, estimate, pushes: estimate)
    fit = fc.ForceCalibrator(sim)
    out = fit(ro.starting_estimate("truth", relative, {"size": sim.size}), seen)
    assert out.params["mass"].mean == pytest.approx(0.5 / s)          # the plan keeps the relative mass
    assert fit.measured_mass == pytest.approx(0.5, rel=0.03)          # the real one


def test_the_search_keeps_c6s_budget_and_improves_on_the_guess(sim, pushes, stronger):
    seen, wrong = stronger[1], {**NUMBERS, "mass": 0.6}
    fit = fc.ForceCalibrator(sim, seed=0)
    out = fit(ro.starting_estimate("truth", wrong, {"size": sim.size}), seen)
    assert fit.worlds_used == 304
    found = {n: out.params[n].mean for n in NUMBERS}
    score = fc.nll(*fc.simulate(sim, [sim.model_with(n) for n in (found, wrong)], pushes), seen)
    assert score[0] < score[1]


def test_without_force_measured_mass_is_the_mass(sim, pushes):
    fit = fc.ForceCalibrator(sim, worlds=8, seed=0)
    out = fit(ro.starting_estimate("truth", NUMBERS, {"size": sim.size}), filmed(sim, pushes, None))
    assert fit.measured_mass == out.params["mass"].mean


def test_simulate_agrees_with_c6s_paths(sim, pushes):
    from payoff.calibrate import box_paths
    models = [sim.model_with(NUMBERS), sim.model_with({**NUMBERS, "mass": 0.8})]
    np.testing.assert_array_equal(fc.simulate(sim, models, pushes)[0], box_paths(sim, models, pushes))
    assert path_loss(box_paths(sim, models, pushes), filmed(sim, pushes, None).seen).argmin() == 0


# --- the benchmark ---------------------------------------------------------------------------------
def test_the_fresh_design_is_c22s_too():
    names = c21.fresh_names()
    assert names[0] == "random 500" and names[39] == "random 539" and names[40:] == [f"near {k}" for k in range(30, 50)]
    assert c21.DRAW == 500 and c21.DRAW + len(names) - 1 == 559
    seeds = {b2.fit_seed(n) for n in names}
    assert len(seeds) == 60
    assert not set(names) & set(c21.DEV_FITS)
    assert set(c21.fit_jobs([])) == {(n, "new, C20's search") for n in names}


def fake(gain, spread=0.02, near=0.0, seed=0):
    """A results file in which the good sensor lands `gain` m closer than no force."""
    rng, out = np.random.default_rng(seed), []
    for i in range(17):
        for k, name in enumerate(c21.fresh_names()):
            base, rows = 0.06 + abs(rng.normal(0, 0.01)), {}
            for row in c21.ROWS:
                better = {c21.GOOD: gain if name.startswith("random") else near}.get(row, 0.0)
                error = max(base - better + rng.normal(0, spread), 0.0)
                one = {"error": error, "distance": error, "lost": False, "over": False, "moving": False}
                rows[row] = {"open": one, "closed": one, "believed": NUMBERS, "measured_mass": 0.5, "worlds": 304}
            out.append({"key": [f"o{i}", name], "object": f"o{i}", "class": "slides", "reality": name, "seed": k,
                        "true": NUMBERS, "true_robot": {"force_gain": 1.0}, "robot": {"force_gain": 1.05}, "do_nothing": 0.2, "rows": rows})
    return out


@pytest.mark.parametrize("gain, near, word", [(0.03, 0.0, "closer"), (-0.03, 0.0, "farther"), (0.0, 0.0, "not shown")])
def test_landing_verdict(gain, near, word):
    done = fake(gain, near=near)
    assert c21.verdict(c21.difference(done, "random", *c21.MAIN, c21.landing("open"))) == word


def test_decide_covers_every_outcome():
    noise = np.random.default_rng(0).normal(0, 0.02, (17, 40))
    flat = {p: noise for p in (c21.MAIN, (c21.TODAY, c21.NO_FORCE))}
    up, down = ({p: noise + shift for p in flat} for shift in (0.03, -0.03))
    force, loss = c21.decide(flat, flat, noise)
    assert "no sensor for landing" in force and "is ruled out" in force and "is not shown" in force and "today's" in loss
    wide = {p: noise * 20 for p in flat}
    assert "not ruled out" in c21.decide(wide, flat, noise)[0]
    force, loss = c21.decide(up, flat, noise + 0.03)
    assert "joins" in force and "does make" in force and "noise-unit" in loss
    for random, near in ((down, flat), (up, down)):
        force, loss = c21.decide(random, near, noise)
        assert "must not" in force and "today's" in loss


def test_errors_know_the_robots_scale():
    e = fake(0.0)[0]
    row = {**e["rows"][c21.GOOD], "believed": {**NUMBERS, "mass": 0.525}, "measured_mass": 0.5}
    e["rows"][c21.GOOD] = row
    assert c21.measured_mass_error(e, c21.GOOD) == pytest.approx(0, abs=1e-12)
    assert c21.relative_mass_error(e, c21.GOOD) == pytest.approx(0, abs=1e-12)


def test_report_needs_every_job_to_decide(capsys):
    done = fake(0.03)
    c21.report(done[:-1], [])
    assert "No decision" in capsys.readouterr().out
    c21.report(done, [])
    assert "By the rules" in capsys.readouterr().out


def test_results_files_resume(tmp_path):
    from payoff import bench_c18 as c18
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps({"key": ["a", "b"], "x": 1}) + "\n{\"key\": [\"c\"")
    assert c18.run(None, {("a", "b"): None}, str(path), 1) == [{"key": ["a", "b"], "x": 1}]
