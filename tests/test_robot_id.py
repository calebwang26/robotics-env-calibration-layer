"""Tests for C18 to C20: payoff/robot_id.py & payoff/bench_c18.py. Synthetic boxes, no network."""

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
                        ("RANDOM_ROBOTS", 2), ("JOINT_WORLDS", 6), ("JOINT_ROUNDS", 2), ("JOINT_STARTS", 2)):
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


def test_the_default_is_the_guarded_fit_without_its_surface(box, setting, monkeypatch):  # noqa: F811
    small(monkeypatch)
    sims, recorded, free = setting
    robot = robot_id.robot_to_plan_with(sims, recorded, free, seed=b2.fit_seed("random 100"))
    c = robot_id.RobotIdentifier(sims, recorded, free, recipe=robot_id.C20, seed=b2.fit_seed("random 100"))
    fitted = c.fit()
    assert fitted.contact_time != SAME.contact_time and c.guarded() == fitted  # nothing to guard here
    assert (robot.contact_time, robot.spin_friction) == (SAME.contact_time, SAME.spin_friction)
    for n in ("pusher_mass", "pusher_damping", "force_gain", "pusher_friction"):
        assert getattr(robot, n) == getattr(fitted, n)
    # The same robot as the row C20 scored.
    row = c18.fits_by_reality([{"key": ["x", c18.C20], "fitted": vars(fitted), "guarded": vars(c.guarded())}])["x"]
    assert row[f"{c18.C20}, C6's surface"] == robot
    monkeypatch.setattr(robot_id.RobotIdentifier, "guarded", lambda self: SAME)
    assert robot_id.robot_to_plan_with(sims, recorded, free) == SAME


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


def test_the_confirmation_reports_without_deciding_early(box, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    monkeypatch.setitem(b2.CALIBRATORS, "CMA-ES", lambda *_: lambda estimate, pushes: estimate)
    robots = {c18.OLD: SAME, "new": REALITY, "new, C6's surface": REALITY}
    done = [c18.episodes(({**box, "class": "slides"}, n, robots, [i], c18.CONFIRM_ROWS))
            for i, n in enumerate(("random 100", "near 100"))]
    fits = [{"key": [n, m], "true": vars(REALITY), "fitted": vars(REALITY), "guarded": vars(SAME), "seconds": 1.0}
            for n in ("random 100", "near 100") for m in (c18.OLD, "new")]
    c18.confirm_report(json.loads(json.dumps(done)), fits)
    printed = capsys.readouterr().out
    assert "No decision: 2 of 850" in printed and "Default by the rules" not in printed
    assert "near: uncorrected -> new fit" in printed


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


def test_the_confirmation_is_fresh_and_complete():
    d = c18.CONFIRM
    assert len(d.random) == 40 and not d.same and d.folder == "c19"
    names = d.names()
    seen = {n for other in (c18.DEV, c18.HELD_OUT) for n in other.names()} | set(b2.REALITIES)
    assert not seen & set(names) and len({b2.fit_seed(n) for n in {*seen, *names}}) == len(seen) + len(names)
    draws = set(range(d.draw, d.draw + len(names)))
    used = {*range(10), 100, 101, *range(200, 205), *range(300, 312), *range(400, 414), 900}
    assert not draws & used and max(draws) < 500  # from 500 on they would run into the next object's
    assert [m for _, m in c18.fit_jobs(d, [])] == [c18.OLD] * 50 + ["new"] * 50
    rows = [r.name for r in c18.CONFIRM_ROWS]
    assert len(rows) == 10 and all(f"{k}, {x}" in rows for k in c18.KINDS for p in c18.CONFIRM_PAIRS for x in p)
    robots = {n: {c18.OLD: SAME, "new": SAME, "new, C6's surface": SAME} for n in names}
    jobs = c18.episode_jobs(d, [{"id": 3, "scan": "x"}], robots)
    assert len(jobs) == 50 and all(j[4] is c18.CONFIRM_ROWS for j in jobs.values())


def test_near_robots_are_near():
    for k in range(100, 110):  # not the ones C19 runs
        r = b2.reality_of(f"near {k}")
        for n in ("pusher_mass", "pusher_damping", "force_gain"):
            assert 1 / 1.1 <= getattr(r, n) / getattr(SAME, n) <= 1.1
        assert r != SAME and (r.pusher_friction, r.contact_time, r.spin_friction) == (
            SAME.pusher_friction, SAME.contact_time, SAME.spin_friction)


def test_resampling_both_is_wider_than_either_alone():
    rng = np.random.default_rng(0)
    d = 0.02 + 0.03 * rng.standard_normal((17, 1)) + 0.03 * rng.standard_normal((1, 40)) + 0.05 * rng.standard_normal((17, 40))
    low, high = c18.both(d, 0.95)
    assert low < d.mean() < high and c18.both(d, 0.975)[0] < low
    from payoff import metrics
    for one in (d, d.T):
        a, b = metrics.bootstrap_ci(one, np.mean)
        assert high - low > b - a


def test_verdicts_and_the_decision():
    rng = np.random.default_rng(0)
    d = lambda mean: mean + 0.02 * rng.standard_normal((17, 40))  # noqa: E731
    assert c18.verdict({"a": d(0.02), "b": d(0.02)}) == "closer"
    assert c18.verdict({"a": d(0.02), "b": d(0.0)}) == "closer"     # one kind, at the stricter level
    assert c18.verdict({"a": d(0.02), "b": d(-0.02)}) == "not shown"  # they contradict each other
    assert c18.verdict({"a": d(-0.02), "b": d(-0.02)}) == "farther"
    assert c18.verdict({"a": d(0.0), "b": d(0.0)}) == "not shown"
    assert c18.harm({"a": d(-0.03), "b": d(0.0)}) == "harm"
    assert c18.harm({"a": d(0.0), "b": d(0.0)}) == "no harm"
    assert c18.harm({"a": d(-0.009), "b": d(0.0)}) == "not settled"
    new, bare = "new fit", c18.NO_SURFACE
    def decide(a, b, ab, near_a="not shown", near_b="not shown", hurt="no harm"):
        return c18.decide({("old fit", new): a, ("old fit", bare): b, (new, bare): ab},
                          {("old fit", new): near_a, ("old fit", bare): near_b, ("uncorrected", "old fit"): "harm",
                           ("uncorrected", new): hurt, ("uncorrected", bare): "no harm"})
    assert decide("not shown", "not shown", "closer") == ("old fit", ["old fit"])
    assert decide("closer", "not shown", "not shown")[0] == new
    assert decide("closer", "closer", "not shown")[0] == bare
    assert decide("closer", "closer", "farther")[0] == new
    assert decide("closer", "closer", "closer", near_b="farther", hurt="harm") == (new, ["old fit", new])


# --- C20's search ---
def test_a_heavy_pusher_with_a_weak_motor_gets_the_right_ratios(box, setting):  # noqa: F811
    """Its gain / mass needs a gain of 0.21 at C6's mass, below RANGE: the old way stops at 0.3."""
    heavy = Reality(pusher_mass=0.38, pusher_damping=1.0, force_gain=0.8)
    sims, recorded, _ = setting
    free = robot_id.free_moves(sims[0], sims[0].model_with(b2.scan_numbers(box, 0.4), heavy), sims[0].start, 7)
    old, new = ([c.reality(x) for x in c.robots(np.random.default_rng(0))] for c in (
        robot_id.RobotIdentifier(sims, recorded, free, r) for r in (robot_id.Recipe(), robot_id.C20)))
    ratios = lambda r: (r.force_gain / r.pusher_mass, r.pusher_damping / r.pusher_mass)  # noqa: E731
    for r in new:
        assert ratios(r) == pytest.approx(ratios(heavy), rel=0.01)
    assert ratios(old[0])[0] > 1.1 * ratios(heavy)[0]
    for robots in (old, new):
        assert [r.pusher_mass for r in robots] == pytest.approx(list(robot_id.MASSES))


def test_c20_steps_along_the_common_scale(setting):
    sims, recorded, free = setting
    old, new = (robot_id.RobotIdentifier(sims, recorded, free, r) for r in (robot_id.Recipe(), robot_id.C20))
    every = np.arange(old.n + 3)
    assert (old.ways(every) == np.eye(old.n + 3)).all()
    step = new.ways(every)[:, 0]
    assert list(np.flatnonzero(step)) == [0, 1, 2]
    assert (new.ways([0, 1]) == np.eye(old.n + 3)).all()  # the free moves' own fit holds the gain
    x = new.position(REALITY, [(0.4, (0.0, 0.0))])
    scores = [new.score(new.free_residuals((x + d)[None]))[0] for d in (0 * step, 0.3 * step, 0.3 * np.eye(len(x))[0])]
    assert scores[1] == pytest.approx(scores[0], abs=0.1) and scores[2] > 5 * scores[0]


def test_c20_fits_without_hidden_numbers_and_finds_the_robot(setting, monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(robot_id, "JOINT_ROUNDS", 15)
    sims, recorded, free = setting
    other = [(robot_cal.KnownObject(o.size, o.mass, 0.123, (0.02, 0.02)), p) for o, p in recorded]
    fits = [robot_id.RobotIdentifier(sims, r, free, robot_id.C20) for r in (recorded, other)]
    a, b = (c.fit() for c in fits)
    assert a == b and a.pusher_mass == pytest.approx(REALITY.pusher_mass, rel=0.25)
    assert fits[0].best_score == fits[0].scores[0] and fits[0].guarded() == a
    with pytest.raises(ValueError, match="free moves"):
        robot_id.RobotIdentifier(sims, recorded, None, robot_id.C20)


def test_the_default_keeps_c19s_search_until_the_fresh_run_decides():
    assert not robot_id.Recipe().joint and robot_id.C20.joint
    assert c18.METHODS["new"].recipe == robot_id.Recipe() and c18.METHODS[c18.C20].recipe == robot_id.C20
    assert all(m != c18.C20 for d in (c18.DEV, c18.HELD_OUT, c18.CONFIRM) for _, m in c18.fit_jobs(d, []))


def test_the_search_run_is_fresh_and_complete():
    d, others = c18.SEARCH, (c18.DEV, c18.HELD_OUT, c18.CONFIRM)
    names, seen = d.names(), {n for o in others for n in o.names()} | set(b2.REALITIES)
    assert names == [f"random {k}" for k in range(400, 440)] + [f"near {k}" for k in range(10, 30)]
    assert not seen & set(names) and len({b2.fit_seed(n) for n in {*seen, *names}}) == len(seen) + len(names)
    draws = set(range(d.draw, d.draw + len(names)))
    used = {*range(10), 100, 101, *range(102, 152), *range(200, 205), *range(300, 312), *range(400, 414), 900}
    assert not draws & used and max(draws) < 500
    assert [m for _, m in c18.fit_jobs(d, [])] == [c18.C20] * 60 + ["new"] * 60
    fits = [{"key": [n, m], "fitted": vars(REALITY), "guarded": vars(REALITY)} for n in names for m in ("new", c18.C20)]
    jobs = c18.episode_jobs(d, [{"id": 3, "scan": "x"}], c18.fits_by_reality(fits))
    assert len(jobs) == 60 and all(j[4] is c18.SEARCH_ROWS for j in jobs.values())
    rows = [r.name for r in c18.SEARCH_ROWS]
    assert len(rows) == 8 and all(f"{k}, {x}" in rows for k in c18.KINDS for p in c18.SEARCH_PAIRS for x in p)
    for r in c18.SEARCH_ROWS:  # what is planned with has C6's surface
        assert b2.known_robot(r, REALITY, jobs["x", "random 400"][2]).contact_time == SAME.contact_time


def test_the_search_decision():
    old, new = np.full(40, 0.03), np.full(40, 0.03)
    old[:6] = 0.3
    decide = lambda a, b, *landing: c18.decide_search(np.stack([a, b], axis=1), landing)  # noqa: E731
    assert "confirmed" in decide(old, new, "not shown", "closer")
    assert "stays" in decide(old, new, "closer", "farther") and "stays" in decide(new, old, "closer", "closer")
    few = new.copy()
    few[0] = 0.3
    assert "correction" in decide(few, new, "not shown", "not shown")


def test_the_search_run_reports_without_deciding_early(box, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    monkeypatch.setitem(b2.CALIBRATORS, "CMA-ES", lambda *_: lambda estimate, pushes: estimate)
    names = ("random 100", "near 100")  # not the ones C20 runs
    fits = [{"key": [n, m], "true": vars(REALITY), "fitted": vars(SAME), "guarded": vars(SAME), "seconds": 1.0, "score": 1.0}
            for n in names for m in ("new", c18.C20)]
    robots = c18.fits_by_reality(fits)
    done = [c18.episodes(({**box, "class": "slides"}, n, robots[n], [i], c18.SEARCH_ROWS)) for i, n in enumerate(names)]
    c18.search_report(json.loads(json.dumps(done)), fits)
    printed = capsys.readouterr().out
    assert "No decision: 2 of 1020" in printed and "By the rules" not in printed
    assert "| random 100 | 0.693, 1 | 0.693, 1 |" in printed


def _double(job):
    return {"key": [job], "value": 2 * job}


def test_a_stopped_run_resumes(tmp_path):
    path = str(tmp_path / "r.jsonl")
    with open(path, "w") as f:
        f.write('{"key": [1], "value": "kept"}\n{"key": [2], "val')  # cut off by a crash
    out = c18.run(_double, {(k,): k for k in (1, 2, 3)}, path, 1)
    assert {r["key"][0]: r["value"] for r in out} == {1: "kept", 2: 4, 3: 6}
