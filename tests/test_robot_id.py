"""Tests for C18: payoff/robot_id.py & payoff/bench_c18.py. Synthetic boxes, no network."""

import json
import math

import numpy as np
import pytest

from payoff import bench_c18 as c18
from payoff import bench_v2 as b2
from payoff import robot_cal, robot_id
from payoff import real_objects as ro
from payoff.mismatch import SAME, Reality
from payoff.planner import PlannerConfig
from tests.test_bench_v2 import box  # noqa: F401  (a fixture)

REALITY = Reality(pusher_mass=0.2, pusher_damping=2.0, force_gain=0.8, pusher_friction=0.45)


@pytest.fixture(scope="module")
def setting(box):  # noqa: F811
    """(sims, recorded kit, free moves) of a one-object kit."""
    sims = [b2.ScanSim(box)]
    recorded, free = c18.record_new_kit([box], sims, REALITY, 7, "adaptive")
    yield sims, recorded, free
    sims[0].close()


def small(monkeypatch):
    for name, value in (("MASSES", np.array([0.1, 0.2])), ("ZOOMS", ((np.array([0.95, 1.0]), 0.3),)),
                        ("OBJECT_WORLDS", 6), ("OBJECT_ROUNDS", 1), ("OBJECT_ELITE", 2), ("MAX_ITERATIONS", 2),
                        ("RANDOM_ROBOTS", 2)):
        monkeypatch.setattr(robot_id, name, value)


def test_whitened_noise_has_unit_size():
    rng = np.random.default_rng(0)
    noise = 0.002 * rng.standard_normal((4000, 25, 2)) + 0.003 * rng.standard_normal((4000, 1, 2))
    white = robot_id.whiten(noise, 0.002, 0.003)
    assert np.mean(white ** 2) == pytest.approx(1, abs=0.02)
    assert np.mean(white.mean(axis=1) ** 2) * 25 == pytest.approx(1, abs=0.05)  # the shared part too


def test_free_moves_give_the_ratios_but_not_the_scale(setting):
    sims, recorded, free = setting
    c = robot_id.RobotIdentifier(sims, recorded, free)
    robots = [c.reality(x) for x in c.robots(np.random.default_rng(0))]
    for r in robots:
        assert r.force_gain / r.pusher_mass == pytest.approx(0.8 / 0.2, rel=0.01)
        assert r.pusher_damping / r.pusher_mass == pytest.approx(2.0 / 0.2, rel=0.01)
    x = np.tile(c.position(REALITY, [(0.4, (0.0, 0.0))]), (3, 1))
    x[:, :3] += np.log([[0.5], [1.0], [2.0]])
    assert np.ptp(c.score(c.free_residuals(x))) < 0.1


def test_the_truth_fits_to_the_noise_and_beats_a_wrong_scale(setting):
    sims, recorded, free = setting
    c = robot_id.RobotIdentifier(sims, recorded, free)
    obj = recorded[0][0]
    x = c.position(REALITY, [(obj.friction, obj.com)])
    groups = c.residuals(x[None])
    assert np.mean(np.concatenate([g.ravel() for g in groups]) ** 2) == pytest.approx(1, abs=0.25)
    wrong = x.copy()
    wrong[:3] += math.log(1.2)
    assert c.score(c.residuals(wrong[None]))[0] > 1.5 * c.score(groups)[0]


def test_position_round_trip(setting):
    sims, recorded, free = setting
    c = robot_id.RobotIdentifier(sims, recorded, free)
    x = c.position(REALITY, [(0.6, (0.01, -0.005))])
    r, p = c.reality(x), c.numbers(x, 0)
    assert r.pusher_mass == pytest.approx(0.2) and r.force_gain == pytest.approx(0.8)
    assert (p["friction"], p["com_x"], p["com_y"]) == pytest.approx((0.6, 0.01, -0.005))


def test_adaptive_pushes_are_filmed_with_the_hand(setting):
    _, recorded, _ = setting
    pushes = recorded[0][1]
    assert pushes.seen.shape == (robot_cal.KIT_PUSHES, 25, 3) and pushes.hand.shape == (robot_cal.KIT_PUSHES, 25, 2)


def test_the_answer_does_not_depend_on_hidden_numbers(setting, monkeypatch):
    """The kit's true friction & center of mass travel with it (KnownObject): never used."""
    small(monkeypatch)
    sims, recorded, free = setting
    other = [(robot_cal.KnownObject(o.size, o.mass, 0.123, (0.02, 0.02)), p) for o, p in recorded]
    a, b = (robot_id.RobotIdentifier(sims, r, free, robot_id.Recipe(starts=1)).fit() for r in (recorded, other))
    assert a == b


def test_the_guard_keeps_the_default_robot_only_without_evidence(setting):
    sims, recorded, free = setting
    c = robot_id.RobotIdentifier(sims, recorded, free)
    c.best = c.position(REALITY, [(0.5, (0, 0))])
    c.free_gap, c.kit_ratio = 0.5, 1.0
    assert c.guarded() == SAME
    c.free_gap = 100.0
    assert c.guarded().force_gain == pytest.approx(0.8)


def test_every_method_fits_and_old_rows_still_run(box, monkeypatch, tmp_path):  # noqa: F811
    small(monkeypatch)
    monkeypatch.setattr(b2, "FIT", {"worlds_per_dim": 4, "restarts": 0})
    fits = [c18.fit(("random 100", m, [box])) for m in (c18.OLD, *c18.METHODS)]
    robots = c18.fits_by_reality(json.loads(json.dumps(fits)))["random 100"]
    rows = c18.TRUTH_ROWS + c18.PUSH_ROWS + c18.SAME_ROWS
    for r in rows:
        assert b2.known_robot(r, REALITY, robots) is not None
    assert robots["new, C6's surface"].contact_time == SAME.contact_time
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    done = [c18.episodes(({**box, "class": "slides"}, "random 100", robots, [1], c18.TRUTH_ROWS))]
    c18.report(json.loads(json.dumps(done)), fits)


def test_fresh_realities_do_not_touch_benchmark_v2s():
    assert [b2.fit_seed(n) for n in b2.REALITIES] == list(range(1500, 1500 + len(b2.REALITIES)))
    seeds = [b2.fit_seed(n) for d in (c18.DEV, c18.HELD_OUT) for n in d.names()]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= 2000
    assert b2.reality_of("random 3") == b2.REALITIES["random 3"] and b2.reality_of("same 7") == SAME
    assert b2.reality_of("random 100") not in b2.REALITIES.values()


def test_the_design_fits_what_its_rows_need():
    jobs = c18.fit_jobs(c18.HELD_OUT, [])
    assert sum(m == c18.CAMERA_ONLY for _, m in jobs) == c18.CAMERA_ONLY_REALITIES
    robots = {n: {} for n in c18.HELD_OUT.names()}
    for n, m in jobs:
        robots[n][m] = SAME
        robots[n].update({"new, C6's surface": SAME, "new, no guard": SAME})
    for (_, n), job in c18.episode_jobs(c18.HELD_OUT, [{"id": 3, "scan": "x"}], robots).items():
        for r in job[4]:
            assert b2.known_robot(r, REALITY, robots[n]) is not None


def _double(job):
    return {"key": [job], "value": 2 * job}


def test_a_stopped_run_resumes(tmp_path):
    path = str(tmp_path / "r.jsonl")
    with open(path, "w") as f:
        f.write('{"key": [1], "value": "kept"}\n{"key": [2], "val')  # cut off by a crash
    out = c18.run(_double, {(k,): k for k in (1, 2, 3)}, path, 1)
    assert {r["key"][0]: r["value"] for r in out} == {1: "kept", 2: 4, 3: 6}
