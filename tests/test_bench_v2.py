"""Tests for Benchmark v2 (tracker item C15): the class rule, waiting, realities, rows & the
zero-mismatch self-check. Synthetic scans, no network, no API; the self-check on YCB's scans
runs only where they have been downloaded.

Run with: uv run python -m pytest tests/test_bench_v2.py
"""

import json
import math
import os

import numpy as np
import pytest

from estimates import ParamEstimate
from payoff import active
from payoff import bench_v1 as bv
from payoff import bench_v2 as b2
from payoff import real_objects as ro
from payoff.calibrate import Pushes
from payoff.env import BOX_QUAT, BOX_XY, initial_state
from payoff.mismatch import SAME, Reality
from payoff.planner import PlannerConfig
from payoff.scan_world import ScanSim, true_numbers
from tests.test_bench_v1 import box_tris

SIZE = (0.12, 0.08, 0.04)


def bar(n, radius, length):
    """Corner points of a bar with n sides lying along x on a flat side, from its center."""
    t = 2 * math.pi * (np.arange(n) + 0.5) / n - math.pi / 2
    ring = radius * np.stack([np.cos(t), np.sin(t)], 1)
    return np.array([[x, y, z] for x in (-length / 2, length / 2) for y, z in ring])


def kind(points):
    return b2.classify({"scan": "test", "scan_size": tuple(np.ptp(points, axis=0))}, points)["class"]


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    obj = {"id": 999, "name": "test box", "scan": "999_test_box", "mass_kg": 0.3, "set": "v1"}
    p, _, tilt = b2.resting(obj, box_tris(SIZE), str(tmp_path_factory.mktemp("mesh")))
    assert tilt < 0.01
    params = {"mass": ParamEstimate(0.25, 0.1, "kg", "near_match"),
              "friction": ParamEstimate(0.38, 0.17, "dimensionless", "material_table")}
    return {**p, **b2.classify(p), "part_b": ro.on_table(params, p["size"])}


def test_class_rule_on_known_shapes():
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2
    assert kind(corners * [0.12, 0.08, 0.04]) == "slides"
    assert kind(corners * [0.08, 0.08, 0.20]) == "tips"      # tall: lever 4 cm, demand 8 cm
    assert kind(bar(48, 0.03, 0.2)) == "rolls"
    assert kind(bar(8, 0.03, 0.2)) == "rolls"                # rounder than a hexagon


def test_a_plate_resting_on_a_small_foot_slides():
    """A small foot lets it rock, but the rim stops it long before 30 degrees."""
    t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = lambda r, z: np.stack([r * np.cos(t), r * np.sin(t), np.full(24, z)], 1)  # noqa: E731
    assert kind(np.concatenate([ring(0.005, -0.01), ring(0.12, -0.008), ring(0.12, 0.01)])) == "slides"


def test_lying_down_puts_the_shortest_side_up_without_mirroring():
    for size in ((0.04, 0.1, 0.2), (0.1, 0.04, 0.2), (0.2, 0.1, 0.04)):
        for tris in b2.lying_down(box_tris(size)):
            np.testing.assert_allclose(np.ptp(tris.reshape(-1, 3), axis=0)[2], 0.04, atol=1e-6)
            assert bv.mass_properties(tris)[0] == pytest.approx(np.prod(size), rel=1e-4)  # negative if mirrored


def test_realities_share_the_numerics_and_stay_in_range():
    assert len(b2.REALITIES) == b2.N_RANDOM + 4 and b2.REALITIES["no mismatch"] == SAME
    for name, r in b2.REALITIES.items():
        assert r.cone == SAME.cone
        if name.startswith("random"):
            assert all(lo <= getattr(r, k) <= hi for k, (lo, hi) in b2.RANGES.items())


def test_scan_world_takes_a_reality(box):
    sim = ScanSim(box)
    try:
        params, reality = true_numbers(box, 0.5), Reality(pusher_mass=0.3, force_gain=0.8, spin_friction=0.006)
        plain = sim.model_with(params)
        assert plain.body_mass[plain.body("pusher").id] == pytest.approx(SAME.pusher_mass)
        for model in (sim.model_with(params, reality), setattr(sim, "reality", reality) or sim.model_with(params)):
            assert model.body_mass[model.body("pusher").id] == pytest.approx(0.3)
            assert model.actuator_gear[0, 0] == pytest.approx(0.8)
            assert model.geom_condim[sim.geom] == 4
            assert model.body_mass[sim.body] == pytest.approx(box["mass_kg"])
        assert sim.model_with(params, None).actuator_gear[0, 0] == 1.0
    finally:
        sim.close()


def test_settle_waits_for_a_moving_object(box):
    sim = ScanSim(box)
    try:
        model = sim.model_with(true_numbers(box, 0.3))
        state = initial_state(model)
        state[10] = 1.0  # the object's speed along x, m/s
        end, waited, moving = b2.settle(model, state)
        assert end[BOX_XY][0] == pytest.approx(1 / (2 * 0.3 * 9.81), rel=0.1) and not moving
        assert 0.3 < waited < 1 and not end[10:].any()
        still, waited, _ = b2.settle(model, end)
        assert waited < 0.2
        np.testing.assert_allclose(still[BOX_XY], end[BOX_XY], atol=1e-3)
    finally:
        sim.close()


def test_outcome_applies_the_tilt_rule_only_to_error():
    state = np.zeros(18)
    state[BOX_XY], state[BOX_QUAT] = [0.1, 0.0], [math.cos(0.5), math.sin(0.5), 0, 0]  # tilted 57 degrees
    o = b2.outcome(state, False, np.zeros(2))
    assert (o["error"], o["lost"], o["over"], o["distance"]) == (1.0, True, True, pytest.approx(0.1))
    assert b2.outcome(np.full(18, np.nan), False, np.zeros(2))["distance"] == 1.0


def test_rows_name_things_that_exist():
    names = {r.name for r in b2.ROWS} | {b2.STILL}
    assert len(names) == len(b2.ROWS) + 1 and set(b2.FIXED_ROWS) <= set(b2.ROWS) and len(b2.FIXED_ROWS) == 5
    assert all(a in names and b in names for a, b in b2.COMPARISONS)
    for r in b2.ROWS:
        assert not r.pushes or (r.calibrator in b2.CALIBRATORS and r.push_plan in {**b2.PUSH_PLANS, **b2.STEP_PLANS})
    v1, c6 = [[o for o in b2.scored_objects()[0] if o["set"] == s] for s in ("v1", "C6")]
    assert (len(v1), len(c6)) == (14, 15)


def test_what_each_row_knows_of_the_robot():
    reality, fitted = b2.random_reality(0), Reality(pusher_mass=0.2)
    know = lambda robot: b2.known_robot(b2.Row("", "truth", robot), reality, fitted)  # noqa: E731
    assert (know("nothing"), know("calibrated"), know("everything")) == (SAME, fitted, reality)
    assert know("true").force_gain == reality.force_gain and know("true").contact_time == SAME.contact_time


def test_new_calibrators_plug_in_by_name(box, monkeypatch):
    monkeypatch.setitem(b2.CALIBRATORS, "mine", lambda sim, row, seed: lambda estimate, pushes: estimate)
    rows = (b2.Row("mine", "part_b", pushes=2, calibrator="mine"), b2.Row("Part B", "part_b"))
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    e = b2.run_job((box, "random 0", SAME, [1], rows))[0]
    assert e["rows"]["mine"]["open"] == e["rows"]["Part B"]["open"]


def test_a_step_plan_sees_each_push_before_the_next(box, monkeypatch):
    looks = []

    def plan(sim, estimate, n, seed, act):
        made = []
        for k in range(n):
            push = act(b2.random_pushes(sim, estimate, 1, seed), k)  # the same push every time
            looks.append(push.seen)
            made.append(push)
        return Pushes(*(np.concatenate([getattr(p, f) for p in made]) for f in ("pusher_xy", "force_xy", "seen"))), 7

    given = []
    monkeypatch.setitem(b2.STEP_PLANS, "mine", plan)
    monkeypatch.setitem(b2.CALIBRATORS, "mine", lambda *_: lambda estimate, pushes: given.append(pushes) or estimate)
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    row = b2.Row("mine", "part_b", pushes=2, calibrator="mine", push_plan="mine")
    e = b2.run_job((box, "random 0", SAME, [1], (row,)))[0]
    assert e["rows"]["mine"]["choosing_runs"] == 7 and given[0].seen.shape == (2, 25, 3)
    np.testing.assert_array_equal(given[0].seen, np.concatenate(looks))
    difference = looks[0] - looks[1]           # one push, two noise streams of the camera's size
    assert 0.001 < np.nanstd(difference[..., :2]) < 0.006
    assert "| mine | 7 | 0 | 7 |" in b2.cost_table(b2.view([{**e, "class": "slides"}], "slides"), (row,))


def test_c16_plugs_in(box, monkeypatch):
    """C16's chooser, keep-start & tested std on a scan (payoff/active.py)."""
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    monkeypatch.setattr(b2, "cma", lambda sim, row, seed: ro.make_calibrator(sim, ro.Row("", "", 2, 16), seed))
    monkeypatch.setitem(b2.CALIBRATORS, "CMA-ES", b2.cma)
    monkeypatch.setitem(b2.CALIBRATORS, "tested", b2.tested(b2.cma))
    rows = [b2.Row(c, "part_b", pushes=2, calibrator=c, push_plan="chosen", world=w)
            for c, w in (("CMA-ES", "scan"), ("tested", "scan"))]
    rows.append(b2.Row("box", "part_b", pushes=2, calibrator="CMA-ES", push_plan="chosen", world="box"))
    out = b2.run_job((box, "random 0", b2.ROBOT_ONLY, [1], rows))[0]["rows"]
    runs = 2 * active.CANDIDATES * active.PARTICLES + active.UPDATE[0] * active.UPDATE[1]
    assert all(r["choosing_runs"] == runs for r in out.values())
    assert out["tested"]["open"] == out["CMA-ES"]["open"]          # the means do not move
    assert out["tested"]["worlds"] == out["CMA-ES"]["worlds"] + active.FINAL[0] * active.FINAL[1]
    assert all(v > 0 for v in out["tested"]["std"].values()) and "std" not in out["CMA-ES"]


@pytest.mark.parametrize("kind, limit", [("rolls", math.inf), ("tips", None), ("slides", None)])
def test_the_chooser_lets_only_rolling_objects_turn_over(box, monkeypatch, kind, limit):
    given = []

    def choose(sim, estimate, n, act, rng, max_tilt=None):
        given.append(max_tilt)
        push = act(b2.random_pushes(sim, estimate, n, 0), 0)
        return active.Chosen(push, (1,) * n, (0.0,) * n)

    monkeypatch.setattr(b2, "choose_pushes", choose)
    monkeypatch.setitem(b2.CALIBRATORS, "mine", lambda *_: lambda estimate, pushes: estimate)
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    b2.run_job(({**box, "class": kind}, "random 0", SAME, [1],
                (b2.Row("mine", "part_b", pushes=2, calibrator="mine", push_plan="chosen"),)))
    assert given == [limit]


def test_robot_fit_runs_on_scans(box):
    fit = b2.fit_robot(("robot only", b2.ROBOT_ONLY, [box], {"worlds_per_dim": 4, "restarts": 0}))
    assert fit["worlds"] >= 16 and math.isfinite(fit["loss"]) and fit["fitted"]["cone"] == "elliptic"


def test_report_runs_for_every_class(box, monkeypatch, capsys):
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=2))
    monkeypatch.setattr(b2, "ROWS", (b2.Row("truth", "truth"), b2.Row("defaults", "defaults")))
    monkeypatch.setattr(b2, "FIXED_ROWS", b2.ROWS[:1])
    monkeypatch.setattr(b2, "COMPARISONS", (("defaults", "truth"),))
    monkeypatch.setattr(b2, "MAIN", (0,))
    objects = [{**box, "scan": k, "class": k} for k in ("slides", "tips", "rolls")]
    fits = {n: SAME for n in b2.REALITIES}
    results = [e for o in objects for name, rows in (("random 0", b2.ROWS), ("no mismatch", b2.FIXED_ROWS))
               for e in b2.run_job((o, name, SAME, [1, 2], rows))]
    b2.report(json.loads(json.dumps(results)), objects, fits)
    printed = capsys.readouterr().out
    assert "knocked over" in printed and "turned by more" in printed and "not pushing" in printed


def test_self_check_on_a_synthetic_box(box):
    opened, closed, lost = b2.self_check([box], 5, 1)
    assert lost == 0 and max(np.median(opened), np.median(closed)) < 0.02


@pytest.mark.skipif(not os.path.exists(os.path.join(bv.MESH_DIR, "029_plate.stl")), reason="YCB scans not downloaded")
def test_self_check_on_scans():
    """With no mismatch & the true numbers a sliding object lands where it was sent."""
    objects = b2.load_objects(["029_plate"])
    opened, closed, lost = b2.self_check(objects, 5, 1)
    assert objects[0]["class"] == "slides" and lost == 0
    assert max(np.median(opened), np.median(closed)) < 0.02
