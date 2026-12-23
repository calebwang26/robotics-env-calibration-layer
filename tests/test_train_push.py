"""C24's learner & pilot (payoff/train_push.py, payoff/bench_c24.py). No data files needed."""

import copy
import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

from payoff import bench_c24 as c24
from payoff import bench_v2 as b2
from payoff import train_push as tp
from payoff.env import BOX_XY, LOST_DISTANCE, MAX_FORCE
from payoff.mismatch import SAME
from payoff.scan_world import ScanSim, true_numbers

SMALL = tp.Settings(episodes=8, hidden=16, epochs=2, minibatch=12, chunk=4)


def box_triangles(x, y, z):
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) - 0.5
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return (corners * [x, y, z])[np.array(faces)]


@pytest.fixture(scope="module")
def entry(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("mesh"))
    obj, _ = b2.posed({"scan": "007_test", "id": 7, "name": "test", "mass_kg": 0.2}, box_triangles(0.12, 0.08, 0.04), folder)
    guess = {n: {"mean": m, "std": s, "units": u, "source": "default"} for n, m, s, u in (
        ("mass", 0.35, 0.2, "kg"), ("friction", 0.4, 0.1, "dimensionless"), ("com_x", 0.0, 0.01, "m"), ("com_y", 0.0, 0.01, "m"))}
    return {"object": {**obj, "set": "v1", "class": "slides"}, "guess": guess}


@pytest.fixture(scope="module")
def pair(entry):
    """A made-up pair, on a reality no benchmark uses."""
    obj = c24.with_guess(entry)
    rng = np.random.default_rng(0)
    return {"key": ["007_test", "random 303"], "seed": 5, "start": b2.rest_state(ScanSim(obj).model_with(b2.scan_numbers(obj, 0.5), SAME)).tolist(),
            "targets": tp.draw_targets(6, rng).tolist(), "true": true_numbers(obj, 0.5), "reality": asdict(b2.ROBOT_ONLY),
            "robot": asdict(SAME), "calibrated": {"friction": 0.45, "mass": 0.22, "com_x": 0.001, "com_y": 0.0},
            "std": {"friction": 0.05, "mass": 0.03, "com_x": 0.002, "com_y": 0.002}, "tests": [0.0] * tp.TEST_DIM}


def test_a_rewritten_world_is_the_same_world(entry):
    sim = ScanSim(entry["object"])
    pool = tp.WorldPool(sim, 3)
    rng = np.random.default_rng(1)
    pool.fill(tp.draw_worlds({"kind": "wide"}, sim.size, 3, rng))
    worlds = tp.draw_worlds({"kind": "wide"}, sim.size, 3, rng)
    start = np.tile(b2.rest_state(sim.model_with(*worlds[0])), (3, 1))
    at, force = np.array([[-0.09, 0.01]] * 3), np.array([[4.0, 0.5]] * 3)
    ours = sim.push(pool.fill(worlds), start, at, force)
    assert np.array_equal(ours, sim.push([sim.model_with(*w) for w in worlds], start, at, force))
    pool.fill([(worlds[0][0], SAME)])  # SAME after another robot leaves nothing behind
    assert np.array_equal(sim.push(pool.models[0], start[:1], at[:1], force[:1]),
                          sim.push(sim.model_with(worlds[0][0], SAME), start[:1], at[:1], force[:1]))


# --- no true physics where it does not belong -------------------------------------------------------
def spoiled(entry, pair):
    """The same object & recordings with every true number changed."""
    e, p = copy.deepcopy(entry), copy.deepcopy(pair)
    e["object"]["mass_kg"] *= 3
    e["object"]["inertia"] = (3 * np.array(e["object"]["inertia"])).tolist()  # same density
    e["object"]["com"][:2] = [0.02, -0.01]
    p["true"] = {"friction": 0.21, "mass": 0.6, "com_x": 0.02, "com_y": -0.01}
    p["reality"] = asdict(b2.SURFACE_ONLY)
    return e, p


def inputs(arm, entry, pair):
    job = c24.Job(arm, "007_test", "random 303" if arm.per_reality else "", 0)
    return c24.practice_inputs(job, {"007_test": entry}, {("007_test", "random 303"): pair})


@pytest.mark.parametrize("arm", c24.ARMS, ids=lambda a: a.name)
def test_only_arm_7_depends_on_the_truth(entry, pair, arm):
    """Trained with & without every true number changed: the same network, bit for bit. This covers
    observations, the force scale, the reward, the worlds & the start at once."""
    nets = []
    for e, p in ((entry, pair), spoiled(entry, pair)):
        shape, spec, guess = inputs(arm, e, p)
        bank, tp.TestPushBank.SIZE = tp.TestPushBank.SIZE, 16
        try:
            out = tp.train(shape, spec, 48, 0, None, guess, SMALL, 1)
        finally:
            tp.TestPushBank.SIZE = bank
        nets.append(out["policies"][-1])
    same = all(torch.equal(nets[0][k], nets[1][k]) for k in nets[0])
    assert same == (arm != c24.TRUE)


def test_what_a_policy_sees_does_not_name_the_physics(entry):
    """Before the first push two worlds with nothing in common look the same, & a given action is
    the same force in both."""
    sim = ScanSim(entry["object"])
    worlds = [({"friction": 0.2, "mass": 0.03, "com_x": 0.0, "com_y": 0.0}, SAME),
              ({"friction": 0.9, "mass": 1.4, "com_x": 0.02, "com_y": 0.01}, b2.ROBOT_ONLY)]
    start = b2.rest_state(sim.model_with(*worlds[0]))
    seen, forces = [], []
    for w in worlds:
        e = tp.Episodes(sim, sim.model_with(*w), start, np.array([[0.2, 0.1]]), np.random.default_rng(3))
        seen.append(e.observation())
        forces.append(e.commands(np.array([[0.1, 0.2, 0.3]]))[2])
        assert seen[-1].shape == (1, tp.OBS_DIM)
    assert np.array_equal(*seen) and np.array_equal(*forces)


def test_every_arm_but_4_sees_the_same_numbers(entry, pair):
    for arm in c24.ARMS:
        shape, spec, guess = inputs(arm, entry, pair)
        practice = tp.Practice(shape, spec, guess, SMALL)
        assert practice.n_obs == tp.OBS_DIM + (tp.TEST_DIM if arm == c24.WIDE_TESTS else 0)
        practice.close()


def test_forces_are_raw_newtons():
    assert tp.newtons(np.array([-1.0, 1.0, 9.0])) == pytest.approx([tp.FORCE_RANGE[0], MAX_FORCE, MAX_FORCE])
    assert tp.force_unit(tp.newtons(np.array([0.3]))) == pytest.approx([0.3])


# --- worlds -------------------------------------------------------------------------------------------
def test_wide_ranges_cover_every_test_reality():
    for name, (lo, hi) in b2.RANGES.items():  # every "random k" is drawn from these
        assert tp.WIDE_ROBOT[name][0] < lo and hi < tp.WIDE_ROBOT[name][1]
    for name in c24.REALITIES:
        for s, (lo, hi) in tp.WIDE_ROBOT.items():
            assert lo < getattr(b2.reality_of(name), s) < hi
    assert tp.WIDE_OBJECT["friction"][0] < b2.FRICTION[0] and b2.FRICTION[1] < tp.WIDE_OBJECT["friction"][1]
    masses = {o["scan"]: o["mass_kg"] for o in b2.scored_objects()[0]}
    for scan in c24.OBJECTS:
        assert tp.WIDE_OBJECT["mass"][0] < masses[scan] < tp.WIDE_OBJECT["mass"][1]


def test_drawn_worlds_stay_in_their_ranges():
    size, rng = (0.12, 0.08), np.random.default_rng(0)
    for params, robot in tp.draw_worlds({"kind": "wide"}, size, 200, rng):
        assert all(lo <= params[n] <= hi for n, (lo, hi) in tp.WIDE_OBJECT.items())
        assert abs(params["com_x"]) <= tp.WIDE_COM * size[0] and abs(params["com_y"]) <= tp.WIDE_COM * size[1]
        assert all(lo <= getattr(robot, n) <= hi for n, (lo, hi) in tp.WIDE_ROBOT.items())
    middle = {"friction": 0.4, "mass": 0.3, "com_x": 0.01, "com_y": 0.0}
    spec = {"kind": "narrow", "params": middle, "std": {"friction": 0.04, "mass": 0.06, "com_x": 0.002, "com_y": 0.001},
            "robot": asdict(SAME)}
    drawn = [p for p, _ in tp.draw_worlds(spec, size, 4000, rng)]
    assert np.median([p["mass"] for p in drawn]) == pytest.approx(0.3, rel=0.03)
    assert np.std([math.log(p["mass"]) for p in drawn]) == pytest.approx(0.2, rel=0.06)
    assert np.std([p["com_x"] for p in drawn]) == pytest.approx(0.002, rel=0.06)


def test_reserved_realities_are_not_used():
    assert set(c24.REALITIES) <= {f"random {k}" for k in range(302, 314)} and len(set(c24.REALITIES)) == 4
    assert len(set(c24.OBJECTS)) == 6


# --- episodes ------------------------------------------------------------------------------------------
def test_an_episode(entry):
    """Pushes at the target bring the object closer, are remembered as seen, & a lost object stays lost."""
    sim = ScanSim(entry["object"])
    real = sim.model_with({"friction": 0.4, "mass": 0.2, "com_x": 0.0, "com_y": 0.0}, SAME)
    e = tp.Episodes(sim, real, b2.rest_state(real), np.array([[0.3, 0.0], [0.0, 0.3], [0.2, 0.2]]), np.random.default_rng(0))
    first = e.observation()
    assert not first[:, 6 + tp.N_PUSHES:].any()
    e.step(np.array([[0.0, 0.0, tp.force_unit(3.0)]] * 2 + [[0.0, 0.0, 1.0]]))
    assert (e.distance()[:2] < 0.29).all() and e.lost.tolist() == [False, False, True] and e.distance()[2] == LOST_DISTANCE
    past = e.observation()[:, 6 + tp.N_PUSHES:][:, :tp.PAST]
    moved = np.linalg.norm(e.states[:2, BOX_XY], axis=1)
    assert past[:2, 6] * tp.LENGTH == pytest.approx(moved, abs=0.015) and past[0, 3] == pytest.approx(tp.force_unit(3.0), abs=1e-5)
    where = e.states[2].copy()
    e.step(np.zeros((3, 3)))
    assert np.array_equal(e.states[2], where)


def test_reward_prefers_closer_everywhere():
    d = np.linspace(0, LOST_DISTANCE, 200)
    assert (np.diff(tp.value_of(d)) < 0).all()


# --- learning --------------------------------------------------------------------------------------------
def test_ppo_learns_a_toy_problem():
    """No physics: the best action is a known function of the observation."""
    torch.manual_seed(0)
    settings, make = tp.Settings(hidden=32), torch.Generator().manual_seed(0)
    policy, critic = tp.Policy(tp.OBS_DIM, settings), tp.layers(tp.OBS_DIM, 32, 1, 1.0)
    optimizer, rng = torch.optim.Adam([*policy.parameters(), *critic.parameters()], lr=3e-3), np.random.default_rng(0)

    def miss(actions, obs):
        return ((actions - np.stack([obs[:, 0], -obs[:, 1], 0.5 * obs[:, 0]], 1)) ** 2).sum(1)
    for _ in range(80):
        obs = rng.uniform(-0.5, 0.5, (512, tp.OBS_DIM)).astype(np.float32)
        actions, log_prob = policy.act(obs, make)
        tp.ppo(policy, critic, optimizer, (obs, actions, log_prob, -miss(actions, obs).astype(np.float32), np.ones(512, bool)), settings, make)
    assert miss(policy.act(obs)[0], obs).mean() < 0.02 < miss(np.zeros((512, 3)), obs).mean()


@pytest.mark.parametrize("arm", (c24.NARROW, c24.WIDE_TESTS), ids=lambda a: a.name)
def test_a_stopped_run_goes_on_as_if_unbroken(entry, pair, arm, tmp_path, monkeypatch):
    monkeypatch.setattr(tp.TestPushBank, "SIZE", 16)
    monkeypatch.setattr(tp.TestPushBank, "RENEW", 4)
    monkeypatch.setattr(tp, "CHECK", 4)
    shape, spec, guess = inputs(arm, entry, pair)
    whole = tp.train(shape, spec, 96, 1, None, guess, SMALL, 4)
    path = str(tmp_path / "p.pt")
    first = tp.train(shape, spec, 96, 1, path, guess, SMALL, 4, stop_after=1e-6)
    assert not first["done"]
    for _ in range(3):
        rest = tp.train(shape, spec, 96, 1, path, guess, SMALL, 4, stop_after=1e-6)
    assert rest["done"] and [c["pushes"] for c in rest["curve"]] == [c["pushes"] for c in whole["curve"]]
    assert all(torch.equal(a[k], b[k]) for a, b in zip(rest["policies"], whole["policies"]) for k in a)


def test_scoring(entry, pair, monkeypatch):
    """The same policy gets the same score twice; the planner, told the truth, lands close on the
    policies' terms, & what it is shown is the noisy look."""
    real = c24.RealPair(entry, pair)
    policy = tp.Policy(tp.OBS_DIM, SMALL)
    a, b = (tp.score(policy, real.sim, real.model, real.start, real.targets, 5) for _ in range(2))
    assert np.array_equal(a, b) and a.shape == (6,)
    e = tp.Episodes(real.sim, real.model, real.start, real.targets, np.random.default_rng(0))
    s = c24.seen_state(real.sim, e, 2)
    assert s[BOX_XY] == pytest.approx(e.xy[2]) and float(tp.yaw_of(s[tp.BOX_QUAT])) == pytest.approx(e.yaw[2])
    far = np.array(c24.score_planner(("planner, true physics", entry, pair))["distances"][0])
    assert np.median(far) < 0.02


# --- the design & its gates ---------------------------------------------------------------------------------
def test_the_design():
    jobs = [j for j in c24.train_jobs() if not j.half]
    count = lambda arm: sum(j.arm == arm for j in jobs)  # noqa: E731
    assert [count(a) for a in c24.ARMS] == [12, 12, 12, 12, 48, 48, 48]
    assert len({j.path for j in c24.train_jobs()}) == len(c24.train_jobs())
    assert {j.pushes for j in jobs if j.arm in (c24.WIDE, c24.WIDE_TESTS)} == {5 * c24.PUSHES}


def test_gates():
    final = {a.name: s for a, s in zip(c24.ARMS, (0.3, 0.4, 0.6, 0.65, 0.7, 0.75, 0.8))}
    final["planner, true physics"] = 0.9
    flat = {a.name: (0.01, None) for a in c24.ARMS}
    passed, futile = c24.gates(final, flat, 0.5)
    assert all(passed.values()) and len(passed) == 5 and not futile
    def failing(change=None, flat_=flat, cost=0.5):
        return [g[0] for g, ok in c24.gates({**final, **(change or {})}, flat_, cost)[0].items() if not ok]
    assert failing({"planner, true physics": 0.91}) == ["1"]
    assert failing({"1 default": 0.61}) == ["2"]
    assert failing(flat_={**flat, "3 wide": (0.0, 0.05)}) == ["3"]
    assert failing(cost=1.1) == ["4"]
    assert failing({"3 wide": 0.71}) == ["5"]
    assert c24.gates({**final, "6 calibrated narrow": 0.49}, flat, 0.5)[1]


def test_the_estimate():
    assert c24.finish_time([3, 3, 2, 2], 2) == 5
    e = c24.estimate({a.name: 3.6e-3 for a in c24.ARMS})
    assert e["pushes"] == sum(j.pushes for j in c24.train_jobs())
    assert e["core_hours"] == pytest.approx(e["pushes"] / 1e6, rel=0.25) and e["dollars"] == pytest.approx(
        sum(e["hours"].values()) * c24.DOLLARS_PER_HOUR)


def test_the_report_runs(capsys):
    """On made-up scores: complete ones end in a decision, missing ones do not."""
    rng, curve = np.random.default_rng(0), [{"pushes": 50000 * (i + 1), "success": 0.5} for i in range(tp.SNAPSHOTS)]
    rows = [{"key": [c24.os.path.basename(j.path), r], "arm": j.arm.name, "scan": j.scan, "reality": r, "seed": j.seed, "half": j.half,
             "distances": rng.uniform(0, 0.06, (tp.SNAPSHOTS, 10)).tolist(), "curve": curve, "pushes": j.pushes, "seconds": 1.0}
            for j in c24.train_jobs() for r in ([j.reality] if j.arm.per_reality else c24.REALITIES)]
    plans = [{"key": [n, s, r], "arm": n, "scan": s, "reality": r, "seed": 0, "half": False, "distances": [[0.01, 0.03]]}
             for n in c24.PLANNERS for s in c24.OBJECTS for r in c24.REALITIES]
    c24.report(rows, plans)
    assert "By the rules" in capsys.readouterr().out
    c24.report(rows[:-1], plans)
    assert "No decision" in capsys.readouterr().out
