"""Tests for C22: payoff/posterior.py, payoff/bench_c22.py & the planner's worst-case option.
Synthetic boxes & made-up likelihoods, no network."""

import json
from dataclasses import replace

import numpy as np
import pytest

from payoff import bench_c18 as c18
from payoff import bench_c22 as c22
from payoff import bench_v2 as b2
from payoff import planner
from payoff import posterior as po
from payoff import real_objects as ro
from payoff.calibrate import NAMES, CmaCalibrator
from payoff.mismatch import SAME
from payoff.planner import PlannerConfig
from tests.test_bench_v2 import box  # noqa: F401  (a fixture)

CENTRE = np.array([0.5, 0.45, 0.5, 0.55])
STD = np.array([0.03, 0.04, 0.02, 0.02])
CORRELATION = np.eye(4)
CORRELATION[0, 1] = CORRELATION[1, 0] = -0.9
COV = CORRELATION * np.outer(STD, STD)


def bell(units):
    """A negative log likelihood whose cloud is known: a bell curve, no simulator involved."""
    away = np.atleast_2d(units) - CENTRE
    return 0.5 * np.einsum("ni,ij,nj->n", away, np.linalg.inv(COV), away)


def cloud_of(seed=0, widen=1.0, **settings):
    rng = np.random.default_rng(seed)
    units = np.clip(CENTRE + 0.1 * rng.standard_normal((300, 4)), 0, 1)
    return po.plausible(units, bell(units), bell, rng, widen, **settings)


def test_the_cloud_recovers_a_known_spread_and_its_correlation():
    found = [cloud_of(k, per_round=100, rounds=6).moments() for k in range(5)]
    centre, cov = np.mean([c for c, _ in found], axis=0), np.mean([c for _, c in found], axis=0)
    std = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(centre, CENTRE, atol=0.005)
    np.testing.assert_allclose(std, STD, rtol=0.15)
    assert cov[0, 1] / (std[0] * std[1]) == pytest.approx(-0.9, abs=0.05)


def test_widen_scales_the_spread():
    std = [np.mean([np.sqrt(np.diag(cloud_of(k, w, per_round=100, rounds=6).moments()[1])) for k in range(5)], axis=0)
           for w in (1.0, 2.0)]
    np.testing.assert_allclose(std[1] / std[0], 2, rtol=0.2)


def test_an_honest_cloud_holds_the_truth_as_often_as_it_says():
    rng, ranks, distance2 = np.random.default_rng(1), [], []
    for k in range(150):
        truth = rng.multivariate_normal(CENTRE, COV)  # the cloud is the same bell curve
        cloud = cloud_of(k)
        centre, cov = cloud.moments()
        ranks.append(cloud.ranks(truth))
        distance2.append((truth - centre) @ np.linalg.solve(cov, truth - centre))
    in68, in95, *_ = c22.coverage(ranks, distance2)
    assert in68 == pytest.approx(0.68, abs=0.07) and in95 == pytest.approx(0.95, abs=0.05)


def test_worlds_are_counted_and_a_needle_does_not_collapse_the_cloud():
    asked = []

    def needle(units):
        asked.append(len(units))
        return 1e6 * bell(units)
    units = np.random.default_rng(0).uniform(0.3, 0.7, (100, 4))
    cloud = po.plausible(units, 1e6 * bell(units), needle, np.random.default_rng(0))
    assert sum(asked) == cloud.worlds == po.PER_ROUND * po.ROUNDS
    assert cloud.power < 1 and cloud.ess >= 0.7 * po.MIN_ESS and np.isfinite(cloud.weight).all()
    assert ((cloud.units > 0) & (cloud.units < 1)).all()


def test_the_small_set_keeps_the_correlation_and_the_control_only_the_spread():
    cloud = cloud_of(0, per_round=200, rounds=5)
    rng = np.random.default_rng(0)
    sets = [po.pick(cloud, po.N_WORLDS, rng) for _ in range(200)]
    corr = lambda us: np.corrcoef(np.concatenate(us).T)[0, 1]  # noqa: E731
    np.testing.assert_allclose(np.concatenate(sets).std(axis=0), np.sqrt(np.diag(cloud.moments()[1])), rtol=0.1)
    assert corr(sets) < -0.8
    mixed = [po.independent(s, rng) for s in sets]
    assert abs(corr(mixed)) < 0.15
    for a, b in zip(sets, mixed):
        np.testing.assert_array_equal(np.sort(a, axis=0), np.sort(b, axis=0))


@pytest.fixture(scope="module")
def world(box):  # noqa: F811
    """(object, simulator, its filmed test pushes, starting estimate)."""
    sim, real_sim = c22.CountingSim(box), b2.ScanSim(box)
    real = real_sim.model_with(b2.scan_numbers(box, 0.4), SAME)
    start = b2.rest_state(real)
    sim.start = sim.seen(start)
    estimate = ro.starting_estimate("part_b", None, box)
    pushes, _ = b2.calibration_pushes(sim, real_sim, real, start, estimate, b2.Row("", "part_b", pushes=2), 5)
    yield box, sim, pushes, estimate
    sim.close()
    real_sim.close()


def test_the_recorder_gives_cma_es_answer_and_keeps_every_world(world):
    _, sim, pushes, estimate = world
    plain, recorder = CmaCalibrator(sim, 24, 3), po.Recorder(sim, 24, 3)
    a, b = plain(estimate, pushes), recorder(estimate, pushes)
    assert c22.means(a) == c22.means(b)
    assert recorder.units.shape == (plain.worlds_used, 4) and len(recorder.losses) == plain.worlds_used
    np.testing.assert_allclose(recorder.scorer(pushes)(recorder.units[:3]), recorder.losses[:3])
    assert len(recorder.units) == plain.worlds_used  # scoring extra worlds is not recorded


def test_the_true_numbers_explain_the_films_better_than_wrong_ones(world):
    obj, sim, pushes, _ = world
    recorder = po.Recorder(sim, 0)
    true = {"friction": 0.4, "mass": obj["mass_kg"], "com_x": obj["com"][0], "com_y": obj["com"][1]}
    right, heavy = recorder.scorer(pushes)([recorder.to_units(true), recorder.to_units({**true, "mass": 2 * obj["mass_kg"]})])
    assert right < heavy


def test_worst_share_scores_a_plan_where_it_does_worst(world):
    obj, sim, _, _ = world
    params = [{"friction": f, "mass": obj["mass_kg"], "com_x": 0.0, "com_y": 0.0} for f in (0.2, 0.3, 0.5, 0.7)]
    config, state, target = PlannerConfig(), sim.start, np.array([0.2, 0.0])
    plans = np.random.default_rng(0).uniform([-0.3, -0.01, 0.2], [0.3, 0.01, 0.8], (6, 1, 3))
    cost = lambda ps, worst=1.0: planner.evaluate(sim, po.belief_over(sim, ps, params[1], worst), state, target, 0.0, plans, config)[0]  # noqa: E731
    each = np.array([cost([p]) for p in params])
    np.testing.assert_allclose(cost(params), each.mean(axis=0))
    np.testing.assert_allclose(cost(params, 0.5), np.sort(each, axis=0)[-2:].mean(axis=0))


def test_todays_row_is_benchmark_v2s(box, monkeypatch):  # noqa: F811
    """Same pushes, fit, plan & landing as bench_v2's "Part B + 5 CMA-ES"."""
    small = PlannerConfig(population=8, iterations=2, n_elite=3)
    monkeypatch.setattr(ro, "planner_config", lambda size: small)
    seed = b2.seeds_of(box, 0, 1)[0]
    line = c22.play((box, "random 100", SAME, seed, "part_b", c22.DEV_ROWS))
    old = b2.run_job((box, "random 100", SAME, [seed], (b2.Row("x", "part_b", pushes=5, calibrator="CMA-ES"),)))[0]["rows"]["x"]
    new = line["episodes"][0]["rows"]
    assert new["today"]["open"] == old["open"] and new["today"]["closed"] == old["closed"]
    assert new["today"]["believed"] == old["believed"]
    json.dumps(line)
    # The larger budget really spends what the set does (a lost object saves the second plan).
    spent = {n: r["runs"] for n, r in new.items()}
    if new["set"]["closed"]["distance"] < 1 and new["larger budget"]["closed"]["distance"] < 1:
        assert spent["larger budget"] == pytest.approx(spent["set"], rel=0.03)
    assert spent["set"] == spent["independent"] or new["independent"]["closed"]["distance"] >= 1


def test_the_design():
    assert len(c22.FRESH) == 60 and not set(c22.FRESH) & set(c22.DEV_FITS)
    assert not set(c22.FRESH) & {n for d in (c18.DEV, c18.HELD_OUT, c18.CONFIRM, c18.SEARCH) for n in d.names()}
    used = [d for x in (c18.DEV, c18.HELD_OUT, c18.CONFIRM, c18.SEARCH) for d in range(x.draw, x.draw + len(x.names()))]
    dev = range(c22.DEV_DRAW, c22.DEV_DRAW + len(c22.DEV_FITS))
    assert c22.FRESH_DRAW == 600 and not set(dev) & set(used) and max(used) < 600


def test_decision():
    base = {p: "closer" for p in c22.PAIRS}
    near = {p: "not shown" for p in c22.PAIRS}
    assert "part of the gain" in c22.decide(base, near)
    assert "is not shown" in c22.decide({**base, ("independent", "set"): "not shown"}, near)
    assert "single guess stays" in c22.decide({**base, c22.MAIN: "not shown"}, near)
    assert "single guess stays" in c22.decide({**base, ("today", "set"): "not shown"}, near)
    assert "farther" in c22.decide(base, {**near, c22.MAIN: "farther"})


def test_shared_fits_are_read_and_the_surface_put_back(tmp_path, monkeypatch):
    robot = {"pusher_mass": 0.2, "pusher_damping": 2.0, "pusher_friction": 0.4, "force_gain": 0.9, "contact_time": 0.03,
             "cone": "elliptic", "spin_friction": 0.005}
    shared = tmp_path / "fits.jsonl"
    shared.write_text(json.dumps({"key": ["random 500", c18.C20], "fitted": robot, "guarded": robot}) + "\n"
                      + json.dumps({"key": ["random 501", "new"], "fitted": robot, "guarded": robot}) + "\n")
    monkeypatch.setattr(c22, "SHARED_FITS", str(shared))
    found = c22.fresh_robots(("random 500", "random 501"), 0, str(tmp_path / "none.jsonl"))
    assert found == {"random 500": replace(SAME, pusher_mass=0.2, pusher_damping=2.0, pusher_friction=0.4, force_gain=0.9)}
    assert set(NAMES) == {"friction", "mass", "com_x", "com_y"}


def test_the_report_decides_only_when_every_episode_is_there(capsys):
    """Made-up landings: the set 3 cm closer than the rest, in 3 objects x 4 + 4 realities."""
    rng, done = np.random.default_rng(0), []
    for o in ("a", "b", "c"):
        for n in [f"{kind} {k}" for kind in ("random", "near") for k in range(4)]:
            rows = {}
            for r in c22.ROWS:
                e = 0.02 + 0.001 * rng.uniform() + 0.03 * (r not in ("set", "truth"))
                end = {"error": e, "distance": e, "lost": False, "over": False, "moving": False}
                rows[r] = {"open": end, "closed": end, "runs": 10, "worlds": 0, "believed": {"friction": 0.4, "mass": 0.3}}
            cloud = {"ranks": [0.5] * 4, "std": [0.1] * 4, "power": 1.0, "distance2": 1.0, "correlation": -0.9}
            done.append({"key": [o, n], "seconds": 1.0, "peak_mb": 500.0, "episodes": [{
                "object": o, "reality": n, "class": "slides", "set": "v1", "do_nothing": 0.2, "rows": rows,
                "true": {"friction": 0.4, "mass": 0.3}, "cloud": cloud}]})
    c22.report(done[:-1], c22.ROWS, c22.PAIRS, len(done))
    assert "No decision: 23 of 24" in capsys.readouterr().out
    c22.report(done, c22.ROWS, c22.PAIRS, len(done))
    assert "By the rules: plan over the set" in capsys.readouterr().out
