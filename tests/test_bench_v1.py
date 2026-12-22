"""Tests for Benchmark v1 (tracker item C10). Tiny settings, no network, no API.

Run with: uv run python -m pytest tests/test_bench_v1.py
"""

import math

import numpy as np
import pytest

from estimates import ParamEstimate
from eval import bench_v1_mass as bm
from payoff import bench_v1 as bv
from payoff import real_objects as ro
from payoff.env import Simulator
from payoff.planner import PlannerConfig
from scenes.builder import box_inertia


def box_tris(size):
    """A closed box mesh, outward-facing triangles, from z = 0 up (like a scan)."""
    x, y, z = size
    v = np.array([[i * x, j * y, k * z] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    v[:, :2] -= [x / 2 + 0.01, y / 2]  # off-center, as scans are
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(faces)]


def test_mass_properties_of_a_box():
    size = (0.1, 0.06, 0.04)
    tris = box_tris(size) - [[-0.01, 0, 0.02]]  # centered
    volume, com, second = bv.mass_properties(tris)
    assert volume == pytest.approx(0.1 * 0.06 * 0.04)
    np.testing.assert_allclose(com, 0, atol=1e-12)
    inertia = (np.trace(second) * np.eye(3) - second) / volume
    np.testing.assert_allclose(np.diag(inertia), box_inertia(1.0, size), rtol=1e-9)


def test_hull_angle_polygon_distance_and_axes():
    t = 0.3
    rect = np.array([[-0.1, -0.02], [0.1, -0.02], [0.1, 0.02], [-0.1, 0.02]])
    rot = rect @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    hull = bv.hull_2d(np.vstack([rot, rot * 0.5]))
    assert len(hull) == 4
    a = bv.footprint_angle(hull)
    back = hull @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    np.testing.assert_allclose(back.max(0) - back.min(0), [0.2, 0.04], atol=1e-5)
    d = bv.distance_to_polygon(np.array([[0.0, 0.0], [0.13, 0.0], [0.1, 0.05]]), bv.hull_2d(rect))
    np.testing.assert_allclose(d, [0.0, 0.03, 0.03], atol=1e-12)
    assert bv.box_size_for((0.031, 0.031, 0.215), (0.216, 0.034, 0.036)) == (0.215, 0.031, 0.031)
    assert bv.box_size_for((0.08, 0.08, 0.082), (0.105, 0.093, 0.081)) == (0.08, 0.08, 0.082)


def test_candidates_follow_the_category_rules():
    included, excluded = bv.candidates()
    ids = {o["id"] for o in included}
    assert len(ids) == 21 and not ids & {o["id"] for o in ro.ycb_mass.selected()}
    assert not ids & (bv.ROLLS | bv.SET_OF_PIECES | bv.DEFORMABLE | bv.NO_MESH | {47})
    assert len(included) + len(excluded) == 77 - 18
    dice = next(o for o in included if o["id"] == 62)
    assert dice["dimensions_m"] == pytest.approx((0.0162,) * 3)


@pytest.fixture(scope="module")
def box_object(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mesh")
    bv.write_stl(str(folder / "999_test_box.stl"), box_tris((0.12, 0.08, 0.05)))
    obj = {"id": 999, "name": "test box", "scan": "999_test_box", "mass_kg": 0.3,
           "dimensions_m": (0.05, 0.08, 0.12)}
    p = bv.prepare(obj, folder=str(folder))
    params = {"mass": ParamEstimate(0.25, 0.1, "kg", "near_match"),
              "friction": ParamEstimate(0.38, 0.17, "dimensionless", "material_table")}
    return {**p, "part_b": ro.on_table(params, p["size"])}


def test_prepare_poses_the_scan(box_object):
    assert box_object["size"] == (0.12, 0.08, 0.05)
    np.testing.assert_allclose(box_object["scan_size"], (0.12, 0.08, 0.05), atol=1e-6)
    np.testing.assert_allclose(box_object["com"], 0, atol=1e-6)
    assert box_object["size_factor"] == pytest.approx(1.0, abs=1e-4)


def test_reality_rests_records_and_runs_an_episode(box_object):
    real_sim, sim = bv.RealSim(box_object), Simulator(nthread=1, size=box_object["size"])
    try:
        start, moved, tilt = real_sim.rest()
        assert moved < 1e-3 and tilt < math.radians(1)
        real = real_sim.model_with(0.5)
        est = box_object["part_b"]
        pushes = bv.recorded_pushes(sim, real_sim, real, start, est, seed=1, n=2)
        assert pushes.seen.shape == (2, 25, 3) and np.isfinite(pushes.seen[:, 0]).all()
        assert np.abs(pushes.seen[:, -1, :2]).max() > 0.01  # the object moved
        assert real_sim.blocked(start[None], np.array([[0.0, 0.0]]))[0]
        assert not real_sim.blocked(start[None], np.array([[0.2, 0.0]]))[0]
        rows = (ro.Row("truth", "truth"), ro.Row("Part B + 2 pushes, CMA-ES", "part_b", 2, 16))
        out = bv.run_episode(sim, real_sim, start, 999001, box_object, rows,
                             PlannerConfig(population=16, iterations=2, n_elite=4))
        for r in out["rows"].values():
            assert 0 <= r["open"] <= 1 and 0 <= r["closed"] <= 1
        assert out["rows"]["Part B + 2 pushes, CMA-ES"]["worlds"] > 0
    finally:
        real_sim.close()
        sim.close()


def test_rows_and_comparisons_line_up():
    names = {r.name for r in bv.ROWS}
    assert len(bv.ROWS) == 15
    assert all(a in names and b in names for a, b in bv.COMPARISONS)


def test_mass_run_with_fakes_and_score(tmp_path, monkeypatch):
    monkeypatch.setattr(bv, "ESTIMATE_DIR", str(tmp_path / "part_b"))
    monkeypatch.setattr(ro.ycb_mass, "fetch_photos", lambda scan: [f"/x/{scan}/N1_0.jpg"])

    def fake_pipeline(query, **kw):
        assert kw["vision"] is False     # the benchmark ran before the photo guess was the default
        est = ro.on_table({"mass": ParamEstimate(0.2, 0.05, "kg", "exact_match"),
                           "friction": ParamEstimate(0.4, 0.1, "dimensionless", "material_table")},
                          query.dimensions_m)
        return est, None

    objs = [{"id": i, "name": f"o{i}", "scan": f"o{i}", "mass_kg": 0.1 * i,
             "dimensions_m": (0.1, 0.05, 0.02)} for i in (1, 2, 3)]
    out = tmp_path / "r.jsonl"
    bm.run(objs, cache_dir=str(tmp_path / "cache"), results=str(out), pipeline_fn=fake_pipeline,
           est_fn=lambda item: (0.15, 0.1, 0.2),
           ask_fn=lambda kind, item, cache, client: {"mass_kg": 0.3, "low_kg": 0.2, "high_kg": 0.4})
    text = bm.score(str(out))
    assert "3 of 3 objects" in text and "| branded | c1 | 3 |" in text
    assert bm.lognormal_answer(1.0, 0.0) == pytest.approx([1.0, 1.0, 1.0])
