"""Tests for C28: payoff/shove.py & payoff/bench_c28.py (rules: docs/c28_rules.md)."""

import math
from itertools import product

import mujoco
import numpy as np
import pytest

from payoff import bench_c28 as b
from payoff import shove as sh

SIZE = (0.12, 0.09, 0.05)
TRUE = {"friction": 0.3, "mass": 0.15, "com_x": 0.02, "com_y": -0.01}
CENTERED = {**TRUE, "com_x": 0.0, "com_y": 0.0}


@pytest.fixture(scope="module")
def sims():
    out = {k: sh.ShoveSim(k, SIZE) for k in sh.KINDS}
    yield out
    for s in out.values():
        s.close()


def straight(strengths, angle=math.pi / 2):
    n = len(strengths)
    return sh.command(np.array([0, 0, angle]), np.full(n, angle), np.zeros(n), np.array(strengths), SIZE)


# --- the rules' own list ------------------------------------------------------------------------------

@pytest.mark.parametrize("target", range(4))
def test_wrong_with_zero_error_is_the_truth_exactly(target):
    worlds = b.beliefs(TRUE, SIZE, target, np.random.default_rng(0), off=1, close=1, close_center=0, center_off=0)
    for row in b.BLIND[:-1]:
        assert worlds[row] == [TRUE], row


def test_the_same_belief_plans_the_same_shove(sims):
    sim, seen, target = sims["spring"], np.zeros(3), np.array([0.0, 0.13, 0.1])
    shoves = [b.plan(sim, [sim.model_with(dict(TRUE))], seen, target, np.random.default_rng(3))[0] for _ in range(2)]
    assert np.array_equal(*shoves)


@pytest.mark.parametrize("angle", [0.0, math.radians(30), math.radians(45), math.pi / 2])
def test_a_sliding_box_stops_where_the_friction_formula_says(sims, angle):
    sim = sims["force"]
    model = sim.model_with(CENTERED)
    data = mujoco.MjData(model)
    data.qpos[7:9] = 5.0                       # the pusher out of the way
    mujoco.mj_step(model, data, 200)           # let the box settle on the table
    start = data.qpos[:2].copy()
    data.qvel[:2] = np.array([math.cos(angle), math.sin(angle)])
    mujoco.mj_step(model, data, 400)
    went = np.linalg.norm(data.qpos[:2] - start)
    assert went == pytest.approx(1.0 / (2 * TRUE["friction"] * sh.G), rel=0.02)
    assert np.linalg.norm(data.qvel[:2]) < sh.RESTING


def test_the_motor_never_exceeds_its_torque_speed_line(sims):
    sim = sims["arm"]
    model = sim.model_with({**TRUE, "mass": 0.4})
    cmd = straight(np.geomspace(*sh.STRENGTH["arm"], 5))
    out, control = sim.run(model, np.array([0, 0, math.pi / 2]), cmd)
    torque, speed, _ = sim.torques(out, control)
    driving = torque * speed > 0
    line = sh.STALL * (1 - np.abs(speed) / sh.NO_LOAD)
    assert driving.any() and (np.abs(torque) <= line + 1e-9)[driving].all()
    # & what MuJoCo itself applies is that torque: its actuator plus the damping
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, out[4, 100], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    data.ctrl[:] = control[4, 101]
    mujoco.mj_forward(model, data)
    whole = data.qfrc_actuator[6:] - model.dof_damping[6:] * data.qvel[6:]
    assert whole == pytest.approx(torque[4, 100], abs=1e-9)
    assert model.dof_damping[6:] == pytest.approx(sh.STALL / sh.NO_LOAD)
    assert np.abs(speed).max() < sh.NO_LOAD


@pytest.mark.parametrize("kind", sh.KINDS)
def test_every_target_is_hit_by_its_own_shove_without_noise(sims, kind):
    sim = sims[kind]
    model = sim.model_with(TRUE)
    for goal in b.draw_targets(sim, TRUE, 5):
        shove = goal["shove"]
        got = b.play(sim, model, shove, goal["start"], goal["start"], goal["target"], np.ones(3), 0.0)
        assert got["hit"] and got["distance"] < 1e-9 and got["angle"] < 1e-9
        assert 0.10 <= np.linalg.norm(goal["target"][:2]) <= 0.22


def test_the_four_directions_of_error_are_equally_common():
    assert sorted(b.SIGNS) == sorted(product((1, -1), repeat=2)) and b.TARGETS == 4
    for t, (up_mass, up_friction) in enumerate(b.SIGNS):
        w = b.beliefs(TRUE, SIZE, t, np.random.default_rng(t))
        assert w["all wrong"][0]["mass"] == pytest.approx(0.15 * 1.5 ** up_mass)
        assert w["all wrong"][0]["friction"] == pytest.approx(0.3 * 1.5 ** up_friction)
        assert w["mass wrong"][0] == {**TRUE, "mass": w["all wrong"][0]["mass"]}
        assert w["friction wrong"][0] == {**TRUE, "friction": w["all wrong"][0]["friction"]}
        assert w["center wrong"][0] == CENTERED
        near = w["all close"][0]
        assert near["mass"] == pytest.approx(0.15 * 1.1 ** up_mass)
        assert math.hypot((near["com_x"] - 0.02) / SIZE[0], (near["com_y"] + 0.01) / SIZE[1]) == pytest.approx(0.05)
        assert len(w["randomized"]) == 16


def test_both_rows_with_tests_get_the_same_shoves_guess_and_budget(monkeypatch):
    calls = {"fitted": [], "cloud": []}

    class Stop(Exception):
        pass

    def spy(name):
        def call(sim, guess, tests, seed):
            calls[name].append((id(guess), id(tests), seed))
            if name == "cloud":
                raise Stop
            return dict(TRUE)
        return call
    monkeypatch.setattr(b, "fitted", spy("fitted"))
    monkeypatch.setattr(b, "cloud", spy("cloud"))
    with pytest.raises(Stop):
        b.one_box((1000, "spring"))
    assert calls["fitted"] == calls["cloud"] and len(calls["cloud"]) == 1


# --- the pieces -------------------------------------------------------------------------------------------

def test_the_arm_reaches_where_it_is_told(sims):
    sim, rng = sims["arm"], np.random.default_rng(0)
    far, way = rng.uniform(0.17, 0.38, 50), rng.uniform(-1.2, 1.2, 50)
    xy = np.stack([far * np.cos(way) - sh.ARM_REACH, far * np.sin(way)], axis=1)
    q = sim.arm.reach(xy)
    assert sim.arm.nose(q) == pytest.approx(np.column_stack([xy, np.full(50, sh.NOSE_HEIGHT)]), abs=1e-6)
    data = mujoco.MjData(sim.base)
    for i in range(5):       # MuJoCo agrees with the geometry
        data.qpos[7:] = q[i]
        mujoco.mj_forward(sim.base, data)
        assert data.geom_xpos[sim.base.geom("nose").id] == pytest.approx(sim.arm.nose(q[i]), abs=1e-6)
    limits = {"shoulder_pan": 1.92, "shoulder_lift": 1.745, "elbow_flex": 1.69, "wrist_flex": 1.658}
    assert (np.abs(q) <= list(limits.values())).all()


def test_the_hand_path_starts_stops_and_has_the_right_speed():
    t = np.arange(0, 1.6, 0.0005)
    s = sh.sweep(np.array([0.3, 1.0]), t)
    v = np.diff(s, axis=1) / 0.0005
    assert v.max(axis=1) == pytest.approx([0.3, 1.0], rel=1e-3)
    at = [np.interp(0.0, s[i], v[i].tolist() + [0]) for i in range(2)]
    assert at == pytest.approx([0.3, 1.0], rel=1e-3) and (v > -1e-6).all() and v[:, -1] == pytest.approx(0, abs=1e-6)


def test_first_touch_is_where_the_nose_meets_the_box():
    pose = np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.7]])
    at = sh.first_touch(np.zeros((2, 2)), np.array([math.pi / 2, 1.2]), pose, SIZE)
    assert at[0] == pytest.approx(-(0.045 + sh.NOSE), abs=1e-4)
    place = at[1] * np.array([math.cos(1.2), math.sin(1.2)])
    assert sh.gap_to_box(place, pose[1], SIZE) == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("kind", ["spring", "force", "path"])
def test_turning_the_whole_scene_changes_nothing(sims, kind):
    sim = sims[kind]
    model, strength = sim.model_with(TRUE), np.array([np.sqrt(np.prod(sh.STRENGTH[kind]))])
    ends = []
    for turn in (0.0, 0.9):
        pose = np.array([0.0, 0.0, 0.3 + turn])
        cmd = sh.command(pose, np.array([0.2 + turn]), np.array([0.01]), strength, SIZE)
        end, fine = sim.shove(model, pose, cmd)
        assert fine[0]
        c, s = math.cos(-turn), math.sin(-turn)
        ends.append([c * end[0, 0] - s * end[0, 1], s * end[0, 0] + c * end[0, 1], end[0, 2] - turn])
    assert ends[0] == pytest.approx(ends[1], abs=1e-4)


def test_a_path_hides_mass_and_a_force_does_not(sims):
    pose = np.array([0, 0, math.pi / 2])
    moved = {}
    for kind, strength in (("path", 0.15), ("force", 2.0)):
        sim = sims[kind]
        moved[kind] = [np.linalg.norm(sim.shove(sim.model_with({**CENTERED, "mass": m}), pose, straight([strength]))[0][0, :2])
                       for m in (0.1, 0.225)]
    assert moved["path"][0] == pytest.approx(moved["path"][1], abs=0.001)
    assert moved["force"][0] > 1.5 * moved["force"][1]


def test_a_four_times_smaller_step_moves_the_landing_by_a_few_percent(sims):
    # Up to 5% on the arm. Both the "real" world & the planner's use the same step, so it cancels there.
    for kind in b.CANDIDATES:
        fine = sh.ShoveSim(kind, SIZE, step=sh.STEP / 4)
        cmd = straight(np.geomspace(*sh.STRENGTH[kind], 4)[1:])
        pose = np.array([0, 0, math.pi / 2])
        a, c = (s.shove(s.model_with(CENTERED), pose, cmd)[0] for s in (sims[kind], fine))
        fine.close()
        off = np.linalg.norm(a[:, :2] - c[:, :2], axis=1) / np.linalg.norm(c[:, :2], axis=1)
        assert off.max() < 0.06, kind


def test_boxes_follow_the_table():
    for box in range(60):
        size, p = b.draw_box(box)
        c = np.abs([p["com_x"] / size[0], p["com_y"] / size[1]])
        assert 0.10 <= c.max() <= 0.25 and p["mass"] * p["friction"] * sh.G <= 1
        assert 0.05 <= p["mass"] <= 0.4 and 0.15 <= p["friction"] <= 0.45
        assert (size[:2] >= 0.08).all() and (size[:2] <= 0.14).all() and 0.04 <= size[2] <= 0.06
    assert not set(b.DEV) & (set(b.BOXES) | set(b.EXTENSION)) and not set(b.BOXES) & set(b.EXTENSION)


def test_aim_and_success_follow_the_rule():
    target = np.zeros(3)
    pose = np.array([[0.019, 0, 0], [0.021, 0, 0], [0, 0, math.radians(14)], [0, 0, math.radians(16)], [np.nan] * 3])
    fine = np.array([True] * 4 + [False])
    assert b.succeeded(pose, fine, target).tolist() == [True, False, True, False, False]
    cost = b.aim(pose, fine, target)
    assert cost[0] == pytest.approx(math.log(1.95)) and cost[4] == pytest.approx(math.log(51))
    assert not b.succeeded(pose[:1], np.array([False]), target)[0]


def test_the_fit_beats_its_start_and_scores_no_worse_than_the_truth(sims):
    sim = sims["spring"]
    tests = b.draw_tests(sim, sim.model_with(TRUE), 7, 0)
    wrong = b.beliefs(TRUE, SIZE, 0, np.random.default_rng(0))["all wrong"][0]
    guess = b.guess_of(wrong, SIZE)
    fit = b.Fit(sim, 200)
    loss = fit.objective(guess, tests)
    score = lambda p: float(loss(np.array([fit.to_units(p)]), fit.paths(fit.to_units(p), tests))[0])
    found = fit.answer(guess, tests)
    assert score(found) < score(wrong) and score(found) <= score(TRUE) + 0.1
    # the guess counts, by the spread of "randomized"
    mean, std = fit.prior(guess)
    assert std[:2] == pytest.approx(0.4) and std[2:] == pytest.approx([0.14 * 0.12, 0.14 * 0.09])
    assert np.exp(mean[:2]) == pytest.approx([wrong["friction"], wrong["mass"]])


# --- the verdicts --------------------------------------------------------------------------------------------

def made_up(hits, kind="arm", boxes=100):
    """Results where row r succeeds in hits[r] of every 4 targets."""
    return [{"box": i, "kind": kind, "episodes": [
        {"rows": {r: {"hit": t < hits.get(r, 4)} for r in b.rows_of(kind)}} for t in range(4)]} for i in range(boxes)]


def test_the_rules_verdicts():
    good = {"mass wrong": 2, "friction wrong": 2, "center wrong": 2, "all wrong": 1, "randomized": 2}
    arm = b.judge(made_up(good), "arm")
    assert arm["full pass"] and arm["method holds up"]
    no_mass = b.judge(made_up({**good, "mass wrong": 4}), "arm")
    assert no_mass["passes"] and not no_mass["full pass"] and no_mass["verdicts"]["mass"] == "does not matter"
    hidden = b.judge(made_up({**good, "friction wrong": 4}), "arm")
    assert not hidden["passes"]
    # losing the method check does not fail the pusher
    assert b.judge(made_up({**good, "fitted": 3}), "arm")["full pass"]
    assert not b.judge(made_up({**good, "fitted": 3}), "arm")["method holds up"]
    force = b.judge(made_up({"mass wrong": 2, "friction wrong": 2}, "force"), "force")
    path = b.judge(made_up({}, "path"), "path")
    spring = b.judge(made_up(good, "spring"), "spring")
    all_of = {"arm": no_mass, "spring": spring, "force": force, "path": path}
    assert b.decide(all_of).startswith("P2 full pass")
    assert b.decide({**all_of, "spring": hidden}).startswith("P1 passes, but not for mass")
    assert b.decide({**all_of, "arm": arm}).startswith("P1 full pass")
    assert b.decide({**all_of, "arm": hidden, "spring": hidden}).startswith("neither")
    assert b.decide({**all_of, "path": force}).startswith("no verdict")


@pytest.mark.parametrize("drop, said", [((20, 6, 30), "matters"), ((20, 4, 30), "unclear"), ((14, 8, 20), "unclear"),
                                        ((3, -2, 9), "does not matter"), ((8, 2, 12), "unclear")])
def test_verdict_of_a_drop(drop, said):
    assert b.verdict(drop) == said
