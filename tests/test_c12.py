"""Tests for C12: the scan-aware planning world, the scan editor & the benchmark rows.
Tiny settings, no network, no API.

Run with: uv run python -m pytest tests/test_c12.py
"""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from editor.model import Editor, load_editor, save_editor
from estimates import ParamEstimate
from payoff import bench_c12 as bc
from payoff import bench_v1 as bv
from payoff import editor as ed
from payoff import real_objects as ro
from payoff import scan_editor as se
from payoff import scan_world as sw
from payoff.calibrate import box_paths, plan_pushes
from payoff.env import Simulator, initial_state
from payoff.planner import PlannerConfig
from scenes.builder import box_inertia
from tests.test_bench_v1 import box_tris

SIZE = (0.12, 0.08, 0.05)


@pytest.fixture(scope="module")
def box_object(tmp_path_factory):
    """A box-shaped 'scan', prepared as Benchmark v1 prepares a YCB scan."""
    folder = tmp_path_factory.mktemp("mesh")
    bv.write_stl(str(folder / "999_test_box.stl"), box_tris(SIZE))
    obj = {"id": 999, "name": "test box", "scan": "999_test_box", "mass_kg": 0.3,
           "dimensions_m": (0.05, 0.08, 0.12)}
    p = bv.prepare(obj, folder=str(folder))
    params = {"mass": ParamEstimate(0.25, 0.1, "kg", "near_match"),
              "friction": ParamEstimate(0.38, 0.17, "dimensionless", "material_table")}
    return {**p, "part_b": ro.on_table(params, p["size"])}


def test_planner_xml_has_the_planners_contact(box_object):
    root = ET.fromstring(sw.planner_xml(box_object, scale=(2, 1, 1)))
    assert root.find("option").get("cone") == "elliptic"
    geom = root.find(".//body[@name='box']/geom")
    assert "condim" not in geom.attrib and geom.get("type") == "mesh"
    assert root.find("contact/pair").get("friction").startswith("0.3 0.3")
    assert root.find("asset/mesh").get("scale") == "2.0 1.0 1.0"
    assert root.find("option/flag").get("multiccd") == "enable"  # the shape is handled as reality's


def test_scan_world_sets_the_four_numbers(box_object):
    sim = sw.ScanSim(box_object)
    try:
        np.testing.assert_allclose(sim.size, SIZE, atol=1e-6)
        model = sim.model_with({"friction": 0.7, "mass": 0.9, "com_x": 0.01, "com_y": -0.02})
        b = sim.body
        assert model.body_mass[b] == pytest.approx(0.9)
        np.testing.assert_allclose(model.body_ipos[b, :2], [0.01, -0.02])
        np.testing.assert_allclose(np.sort(model.body_inertia[b]), np.sort(box_inertia(0.9, SIZE)), rtol=1e-6)
        assert model.geom_friction[sim.geom, 0] == pytest.approx(0.7)
        assert sim.base.body_mass[b] == pytest.approx(0.3)  # the base is untouched
    finally:
        sim.close()


def test_a_box_scan_moves_like_the_box(box_object):
    """The same box as a mesh (scan world) & as a primitive (C6's world): the same pushes
    land within 1 cm after 4 to 17 cm (a mesh's contacts are not a box primitive's), &
    the bounding box written into geom_size changes nothing."""
    scan, box = sw.ScanSim(box_object), Simulator(nthread=1, size=SIZE)
    try:
        est = box_object["part_b"]
        pushes = plan_pushes(box, est, 3, np.random.default_rng(0))
        params = {"friction": 0.4, "mass": 0.3, "com_x": 0.0, "com_y": 0.0}
        a = box_paths(scan, [scan.model_with(params)], pushes)[0, :, -1]
        b = box_paths(box, [box.model_with(params)], pushes)[0, :, -1]
        assert np.abs(b[:, :2]).max() > 0.02  # it moved
        np.testing.assert_allclose(a[:, :2], b[:, :2], atol=0.01)
        model = scan.model_with(params)
        model.geom_size[scan.geom] = 0.001
        np.testing.assert_array_equal(box_paths(scan, [model], pushes)[0, :, -1], a)
    finally:
        scan.close()
        box.close()


def test_scan_context_and_stretching_of_a_box(box_object):
    ctx = sw.scan_context(box_object)
    assert ctx.shape == (sw.CTX_DIM,)
    np.testing.assert_allclose(ctx[:3], np.log(np.array(SIZE) / 0.1), atol=1e-5)
    np.testing.assert_allclose(ctx[3:], [1, 0, 0, 0, 0], atol=1e-5)  # fills its box, centered
    tris, _ = bv.pose_scan(box_tris(SIZE))
    volume, com, second = bv.mass_properties(tris)
    shape = {"name": "box", "mesh": box_object["mesh"], "scan_size": box_object["scan_size"],
             "volume_m3": volume, "com": com.tolist(), "second": second.tolist(),
             "footprint": box_object["footprint"]}
    obj = se.stretched(shape, (2, 1, 0.5), 1.5)
    big = (0.24, 0.08, 0.025)
    np.testing.assert_allclose(obj["scan_size"], big, atol=1e-6)
    np.testing.assert_allclose(np.diag(obj["inertia"]), box_inertia(1.5, big), rtol=1e-6)
    sim = sw.ScanSim(obj, scale=(2, 1, 0.5))
    try:
        # geom_aabb is in the mesh's own (principal) axes, so compare the sorted half sides
        np.testing.assert_allclose(np.sort(sim.base.geom_aabb[sim.geom, 3:]), np.sort(big) / 2, atol=1e-4)
    finally:
        sim.close()


@pytest.fixture(scope="module")
def shapes_file(box_object, tmp_path_factory):
    tris, _ = bv.pose_scan(box_tris(SIZE))
    volume, com, second = bv.mass_properties(tris)
    shape = {"name": "box", "source": "test", "mesh": box_object["mesh"],
             "scan_size": box_object["scan_size"], "volume_m3": volume, "com": com.tolist(),
             "second": second.tolist(), "footprint": box_object["footprint"]}
    assert se.rests(shape)[0]
    path = tmp_path_factory.mktemp("shapes") / "shapes.json"
    path.write_text(json.dumps({"kept": [shape], "dropped": []}))
    return str(path)


def test_pairs_and_scan_editor_calibrator(shapes_file, box_object):
    ds = se.make_pairs(("train", 0, 0, 2, shapes_file))
    assert ds["context"].shape == (2, sw.CTX_DIM) and ds["obs_real"].shape == (2, ed.N_PUSH, ed.N_FRAMES, ed.OBS_DIM)
    assert all(np.isfinite(v).all() for v in ds.values())
    assert (ds["theta_real"][:, 1] >= ed.SPACE.mass_low).all()
    torch.manual_seed(0)
    editor = Editor(ed.SPACE, **se.DIMS)
    sim, real = sw.ScanSim(box_object), bv.RealSim(box_object)
    try:
        pushes = bv.recorded_pushes(sim, real, real.model_with(0.5), initial_state(real.base),
                                    box_object["part_b"], 1, 2)
        out = ed.EditorCalibrator(sim, editor, rounds=2)(box_object["part_b"], pushes)
        assert out.params["mass"].source == "calibration"
    finally:
        sim.close()
        real.close()


def test_old_editors_load_and_predict_as_before(tmp_path):
    """A C6-style editor (3 context numbers) saves, loads & predicts the same, & a box
    world still hands it the size as before."""
    torch.manual_seed(0)
    old = Editor(ed.SPACE, **ed.DIMS)
    save_editor(old, tmp_path / "old.pt")
    new = load_editor(tmp_path / "old.pt")
    rng = np.random.default_rng(0)
    ds = {"obs_nom": rng.normal(size=(2, 5, 25, 5)), "obs_real": rng.normal(size=(2, 5, 25, 5)),
          "actions": rng.normal(size=(2, 5, 25, 5)), "theta_nom": np.array([[0.4, 0.3, 0, 0]] * 2),
          "context": ed.context([SIZE, SIZE])}
    np.testing.assert_array_equal(old.predict_unit(ds)[0], new.predict_unit(ds)[0])
    sim = Simulator(nthread=1, size=SIZE)
    try:
        np.testing.assert_array_equal(ed.context_of(sim), ed.context(SIZE))
    finally:
        sim.close()


def test_c12_rows_and_an_episode(box_object, tmp_path):
    assert len(bc.ROWS) == 30 and sum(bc.is_scan(r) for r in bc.ROWS) == 15
    names = {r.name for r in bc.ROWS}
    assert all(a in names and b in names for a, b in bc.COMPARISONS)
    assert len(bc.CMA_ROWS) == 18 and not any(r.editor for r in bc.CMA_ROWS)
    cma = {r.name for r in bc.CMA_ROWS}
    assert all(a in cma and b in cma for a, b in bc.CMA_COMPARISONS) and len(bc.CMA_COMPARISONS) == 9 + 4
    torch.manual_seed(0)
    save_editor(Editor(ed.SPACE, **se.DIMS), tmp_path / "scan.pt")
    save_editor(Editor(ed.SPACE, **ed.DIMS), tmp_path / "box.pt")
    rows = [r for r in bc.make_rows(str(tmp_path / "box.pt"), str(tmp_path / "scan.pt"))
            if r.name.startswith("Part B + 2 pushes") or r.name.startswith("truth, ")
            or r.name == "truth"]
    rows = [r if r.editor or not r.pushes else bc.replace(r, worlds=16) for r in rows]
    sim, scan, real = Simulator(nthread=1, size=box_object["size"]), sw.ScanSim(box_object), bv.RealSim(box_object)
    try:
        start, _, _ = real.rest()
        out = bc.run_episode(sim, scan, real, start, 999001, box_object, rows,
                             PlannerConfig(population=16, iterations=2, n_elite=4))
        assert set(out["rows"]) == {r.name for r in rows} and len(rows) == 6
        for r in out["rows"].values():
            assert 0 <= r["open"] <= 1 and 0 <= r["closed"] <= 1
        assert out["rows"]["Part B + 2 pushes, editor, scan-aware"]["worlds"] == 6
    finally:
        for s in (sim, scan, real):
            s.close()


def test_scan_planner_scores_like_reality_and_starts_from_the_seen_pose(box_object):
    """The two diagnostic fixes: the scan world scores distance as reality does (a scan
    resting a few mm lower is not 'lost'), & plans & test pushes start from the pose it
    was told, tilt included."""
    from payoff.calibrate import start_state
    sim = sw.ScanSim(box_object)
    try:
        state = initial_state(sim.base, (0.1, 0.0))
        lower = state.copy()
        lower[3] -= 0.008  # 8 mm lower than its resting height: the box test would say lost
        np.testing.assert_allclose(sim.error(np.stack([state, lower]), np.zeros(2)), [0.1, 0.1])
        tipped = state.copy()
        tipped[4:8] = [np.cos(0.3), np.sin(0.3), 0, 0]  # 34 degrees about x
        assert sim.error(tipped[None], np.zeros(2))[0] == 1.0
        np.testing.assert_array_equal(start_state(sim), initial_state(sim.base))
        real = state.copy()
        real[4:8] = [np.cos(0.02), np.sin(0.02), 0, 0]
        real[11:] = 0.3  # moving; the planner is told it is at rest
        sim.start = sim.seen(real)
        np.testing.assert_array_equal(sim.start[1:8], real[1:8])
        assert not sim.start[10:].any() and sim.start[8] == 100.0
        np.testing.assert_array_equal(start_state(sim), sim.start)
    finally:
        sim.close()
