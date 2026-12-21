"""Tests for the B23 estimates & the dataset checks. No network, no dataset:
every "object" here is built in the test.

Run with: uv run python -m pytest tests/test_geometry_checks.py
"""

import numpy as np
import pytest

from estimates.format import KNOWN_UNITS, SOURCES, ObjectEstimate, from_dict, to_dict
from physest.geometry import box_inertia, mass_properties, spread
from physest.geometry import hilo_check, xden_check
from physest.geometry.density_grid import (cavity_cells, cell_properties, enclosed_empty,
                                           uniform_solid)
from physest.geometry.estimate import SOURCE, estimates_from_mesh, shape_estimates
from tests.test_geometry import write_glb

SIZE = (0.12, 0.08, 0.06)


def box(size, center=(0.0, 0.0, 0.0)):
    half = np.array(size) / 2
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return vertices + np.array(center), np.array(faces)


def write_obj(path, vertices, faces):
    path.write_text("\n".join([f"v {x} {y} {z}" for x, y, z in vertices]
                              + ["f " + " ".join(str(i + 1) for i in f) for f in faces]) + "\n")


def lattice(counts, step):
    """Centers of a block of counts[0] x counts[1] x counts[2] cells, centered on 0."""
    axes = [(np.arange(n) - (n - 1) / 2) * step for n in counts]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


# --- cells -------------------------------------------------------------------

def test_cells_of_a_block_give_the_box_formulas_exactly():
    xyz = lattice((6, 4, 3), 0.02)
    mass, com, inertia = cell_properties(xyz + [1.0, 2.0, 3.0], 0.5 / len(xyz), 0.02)
    assert mass == pytest.approx(0.5)
    assert com == pytest.approx([1.0, 2.0, 3.0])
    assert inertia == pytest.approx(np.diag(box_inertia(0.5, (0.12, 0.08, 0.06))), abs=1e-12)


def test_sealed_space_is_found_and_a_drilled_one_is_not():
    grid = np.zeros((10, 10, 10), dtype=bool)
    grid[1:9, 1:9, 1:9] = True
    grid[3:7, 3:7, 3:7] = False                  # a sealed 4x4x4 hollow
    assert enclosed_empty(grid).sum() == 64
    grid[5, 5, 7:9] = False                      # drill through the wall
    assert enclosed_empty(grid).sum() == 0


def hollow_block(step=0.002, turn=0.0):
    """A 40x40x40 mm block of cells with a sealed 20 mm hollow, off-center
    towards +z, so the walls are thick at the bottom & thin at the top.
    turn rotates the cells' grid about z, as some XDen objects have."""
    c, s = np.cos(turn), np.sin(turn)
    xyz = lattice((40, 40, 40), step) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    inside = np.all(np.abs(xyz) <= 0.02, axis=1)
    hollow = np.all(np.abs(xyz - [0, 0, 0.006]) <= 0.01, axis=1)
    return xyz[inside & ~hollow]


@pytest.mark.parametrize("turn", [0.0, 0.4])
def test_uniform_solid_fills_the_hollow_a_scan_cannot_see(turn):
    xyz = hollow_block(turn=turn)
    _, material_centroid, _ = cell_properties(xyz, 1.0, 0.002)
    assert material_centroid[2] < -0.0008        # the material sits low
    centers, volumes, edges, hollow_share = uniform_solid(xyz, 0.002)
    _, centroid, _ = cell_properties(centers, volumes, edges)
    # Filled in, the block is symmetric again: centroid back near the middle.
    assert abs(centroid[2]) < 0.0003
    assert hollow_share == pytest.approx(0.02**3 / 0.04**3, rel=0.35)
    hollow, edge = cavity_cells(xyz, 0.002)
    assert edge == pytest.approx(0.004) and len(hollow) > 0
    assert np.all(np.abs(hollow - [0, 0, 0.006]) <= 0.01 + 1e-9)   # all inside the true hollow


# --- estimates ---------------------------------------------------------------

def test_spread_treats_a_cubes_axes_alike_and_a_long_side_apart():
    assert spread.com_std_fractions((0.1, 0.1, 0.1)) == [spread.COM_STD_FRACTION_LONGEST] * 3
    assert spread.com_std_fractions((0.3, 0.1, 0.05)) == [
        spread.COM_STD_FRACTION_LONGEST, spread.COM_STD_FRACTION_OTHER,
        spread.COM_STD_FRACTION_OTHER]


def test_estimates_for_a_box_with_a_known_mass():
    props = mass_properties(*box(SIZE, center=(5.0, 5.0, 5.0)), mass=1.0)
    est = shape_estimates(props, mass_mean=2.0)
    assert set(est) == {"com_x", "com_y", "com_z", "inertia_xx", "inertia_yy", "inertia_zz"}
    for name, e in est.items():
        assert e.units == KNOWN_UNITS[name] and e.source == SOURCE and e.source in SOURCES
        assert e.note.startswith("geometry:") and "X-ray-derived" in e.note
    # Center of mass at the box center (not at the mesh's far-away origin).
    assert [est[f"com_{a}"].mean for a in "xyz"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert est["com_x"].std == pytest.approx(spread.COM_STD_FRACTION_LONGEST * 0.12)
    assert est["com_y"].std == pytest.approx(spread.COM_STD_FRACTION_OTHER * 0.08)
    assert est["com_z"].std == pytest.approx(spread.COM_STD_FRACTION_OTHER * 0.06)
    # Inertia is rescaled to the mass estimate; with the mass known exactly,
    # the only spread left is the uniform-density one.
    expected = box_inertia(2.0, SIZE)
    for i, a in enumerate("xyz"):
        assert est[f"inertia_{a}{a}"].mean == pytest.approx(expected[i])
        assert est[f"inertia_{a}{a}"].std == pytest.approx(spread.INERTIA_REL_STD * expected[i])
    # The shared format accepts them alongside the usual parameters.
    ObjectEstimate(id="thing", label="a box", dimensions_m=list(SIZE), params=est)


def test_a_turned_shape_also_gives_the_off_diagonal_inertia():
    v, f = box((0.3, 0.02, 0.02))
    c = np.sqrt(0.5)
    props = mass_properties(v @ np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]]).T, f, mass=1.0)
    est = shape_estimates(props, mass_mean=2.0, mass_std=1.0)
    thin, long = box_inertia(2.0, (0.3, 0.02, 0.02))[:2]
    assert est["inertia_xy"].mean == pytest.approx((thin - long) / 2)  # x-y turned by 45 degrees
    assert est["inertia_xz"].mean == pytest.approx(0, abs=1e-12)
    assert est["inertia_xy"].units == "kg*m^2" and est["inertia_xy"].source == SOURCE
    # One shared scale error: the same relative std as the diagonal.
    rel = est["inertia_zz"].std / est["inertia_zz"].mean
    assert est["inertia_xy"].std == pytest.approx(rel * abs(est["inertia_xy"].mean))
    # The shared format carries them without a change, there & back.
    whole = ObjectEstimate(id="rod", params=est)
    assert from_dict(to_dict(whole)) == whole


def test_the_xden_check_reads_glb_files_in_the_datasets_own_axes(tmp_path):
    # XDen-1K's density points use the axes of its mesh.glb as stored.
    v, f = box((0.04, 0.10, 0.06))
    write_glb(tmp_path / "mesh.glb", [(v / 2, f, None)])
    record = {"id": "1", "center_norm": [0, 0, 0], "unit_m": 1.0, "mass_kg": 1.0,
              "size_m": [0.04, 0.10, 0.06], "cell_m": 0.002}
    out = xden_check.mesh_record(record, tmp_path / "mesh.glb")
    assert out["mesh_size_m"] == pytest.approx([0.04, 0.10, 0.06], rel=1e-6)


def test_an_uncertain_mass_widens_inertia_but_not_center_of_mass():
    props = mass_properties(*box(SIZE), mass=1.0)
    sure = shape_estimates(props, 2.0, 0.0)
    unsure = shape_estimates(props, 2.0, 1.0)     # mass known to +-50%
    assert unsure["com_x"].std == sure["com_x"].std
    r = spread.INERTIA_REL_STD
    expected = np.sqrt(0.5**2 + r**2 + 0.5**2 * r**2)
    assert unsure["inertia_zz"].std / unsure["inertia_zz"].mean == pytest.approx(expected)
    assert unsure["inertia_zz"].mean == sure["inertia_zz"].mean
    with pytest.raises(ValueError):
        shape_estimates(props, 0.0)
    with pytest.raises(ValueError):
        shape_estimates(props, 1.0, -0.1)


def test_estimates_follow_an_off_center_shape(tmp_path):
    # A big block with a small one stuck on its +x end, written in millimeters.
    big_v, big_f = box((100, 60, 40))
    small_v, small_f = box((60, 20, 20), center=(80, 0, -10))
    path = tmp_path / "club.obj"
    write_obj(path, np.concatenate([big_v, small_v]), np.concatenate([big_f, small_f + 8]))
    est, props = estimates_from_mesh(path, mass_mean=0.4, mass_std=0.1, scale=0.001)
    assert props.method == "mesh" and props.bbox_size == pytest.approx([0.16, 0.06, 0.04])
    # By hand: volumes 240 & 24 cm^3; centers x = 0 & 80 mm; box center x = 30 mm.
    com_x = (240 * 0 + 24 * 80) / 264 - 30
    assert est["com_x"].mean == pytest.approx(com_x / 1000)
    assert est["com_z"].mean == pytest.approx(24 * -10 / 264 / 1000)
    assert est["com_y"].mean == pytest.approx(0, abs=1e-12)


def test_voxel_and_last_resort_results_get_wider_stds():
    vertices, faces = box(SIZE)
    exact = shape_estimates(mass_properties(vertices, faces), 1.0)
    holed = mass_properties(vertices, faces[:-2])           # a missing side: voxel fill
    assert holed.method == "voxel"
    assert shape_estimates(holed, 1.0)["com_y"].std > exact["com_y"].std
    sheet = mass_properties(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.001], [0, 1, 0.0]]),
                            np.array([(0, 1, 2), (0, 2, 3)]))
    last = shape_estimates(sheet, 1.0)
    assert last["com_x"].std == pytest.approx(0.144 * 1.0)
    assert "LAST RESORT" in last["com_x"].note and "X-ray" not in last["com_x"].note
    assert last["inertia_xx"].std == pytest.approx(0.5 * last["inertia_xx"].mean)


# --- the XDen-1K check, on made-up objects -----------------------------------

def xden_points(density_of):
    """A 4 x 10 x 6 cm block as XDen stores it: cell centers in units where the
    longest side spans -1..1, plus a density in g/cm^3 per cell."""
    xyz_cm = lattice((20, 50, 30), 0.2)
    return np.column_stack([xyz_cm / 5.0, density_of(xyz_cm)]), (4.0, 10.0, 6.0)


def test_split_is_fixed_and_roughly_even():
    halves = [xden_check.split_of(i) for i in range(1000)]
    assert halves == [xden_check.split_of(str(i)) for i in range(1000)]
    assert 440 < halves.count("fit") < 560


def test_record_of_a_uniform_block():
    points, size_cm = xden_points(lambda xyz: np.full(len(xyz), 1.2))
    r = xden_check.object_record("7", "Brick", points, size_cm)
    assert r["size_m"] == pytest.approx([0.04, 0.10, 0.06])
    assert r["cell_m"] == pytest.approx(0.002)
    assert r["mass_kg"] == pytest.approx(1200 * 0.04 * 0.10 * 0.06)
    assert r["single_density"] and r["hollow_share"] == 0
    for key in ("com_xray", "com_shape", "com_material"):
        assert r[key] == pytest.approx([0, 0, 0], abs=1e-12)
    expected = box_inertia(r["mass_kg"], (0.04, 0.10, 0.06))
    for key in ("inertia_xray", "inertia_shape", "inertia_material", "inertia_box"):
        assert r[key] == pytest.approx(expected)


def test_record_of_a_block_with_a_heavy_end():
    # The +y fifth is steel-like, the rest plastic-like: a hammer, roughly.
    points, size_cm = xden_points(lambda xyz: np.where(xyz[:, 1] > 3.0, 7.8, 1.0))
    r = xden_check.object_record("8", "Hammer", points, size_cm)
    assert not r["single_density"]
    # By hand: masses 8 x 1.0 & 2 x 7.8 (per cm of length), centers -1 & +4 cm.
    com_y = (8 * 1.0 * -1 + 2 * 7.8 * 4) / (8 * 1.0 + 2 * 7.8) / 100
    assert r["com_xray"] == pytest.approx([0, com_y, 0], abs=1e-9)
    assert r["com_shape"] == pytest.approx([0, 0, 0], abs=1e-12)   # shape cannot know
    # Mass bunched at one end: less inertia about the center of mass than uniform.
    assert r["inertia_xray"][0] < 0.95 * r["inertia_shape"][0]
    assert r["inertia_xray"][1] == pytest.approx(r["inertia_shape"][1])  # spin about y: same


def fake_records(n=60, seed=0, longest=spread.COM_STD_FRACTION_LONGEST,
                 other=spread.COM_STD_FRACTION_OTHER):
    """Records with known error sizes: the shape prediction is off by
    `longest` x the longest side & `other` x the other sides (1 std, by
    default exactly the shipped spread), & inertia is off by 10%."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        size = np.array([0.04, 0.10, 0.06])
        truth = rng.normal(0, 0.01, 3)
        shape = truth + rng.normal(0, 1, 3) * np.array([other, longest, other]) * size
        i_true = box_inertia(1.0, size)
        records.append({
            "id": str(i), "category": "Hammer" if i % 3 else "Cup",
            "split": xden_check.split_of(i), "size_m": size.tolist(), "cell_m": 0.002,
            "single_density": i % 5 == 0, "mass_kg": 1.0, "unit_m": 0.05,
            "center_norm": [0.0, 0.0, 0.0],
            "com_xray": truth.tolist(), "com_shape": shape.tolist(),
            "com_material": shape.tolist(),
            "inertia_xray": i_true.tolist(),
            "inertia_shape": (i_true * np.exp(rng.normal(0, 0.1, 3))).tolist(),
            "inertia_box": (i_true * 1.3).tolist()})
    return records


def test_fit_recovers_the_planted_spread_from_the_fit_half_only():
    records = fake_records(4000, longest=0.05, other=0.02)
    fitted = xden_check.fit_spread(records)
    assert fitted["objects"] == sum(r["split"] == "fit" for r in records)
    assert fitted["com_std_fraction_longest"] == pytest.approx(0.05, rel=0.05)
    assert fitted["com_std_fraction_other"] == pytest.approx(0.02, rel=0.05)
    assert fitted["inertia_rel_std"] == pytest.approx(0.10, rel=0.05)
    # Ruining the report half's predictions must not move the fit.
    for r in records:
        if r["split"] == "report":
            r["com_shape"] = [9.0, 9.0, 9.0]
    assert xden_check.fit_spread(records) == fitted


def test_scores_use_the_report_half_and_count_coverage():
    records = fake_records(400)
    results = xden_check.score(records)
    report = [r for r in records if r["split"] == "report"]
    assert results["objects"] == len(report)
    shape = results["all"]["com"]["shape"]
    assert shape["objects"] == len(report)
    # Errors planted at about 1 std of the shipped spread: near-Gaussian coverage.
    assert 0.55 < shape["within_1_std"] < 0.80 and shape["within_2_std"] > 0.9
    assert results["all"]["com"]["box center"]["distance"]["median"] > 0
    assert results["all"]["inertia"]["uniform box"]["median_ratio"] == pytest.approx(1.3)
    assert results["all"]["inertia"]["uniform box"]["abs_pct_error"]["median"] == pytest.approx(30)
    assert set(results["by_category"]) == {"Cup", "Hammer"}
    n_single = sum(r["single_density"] for r in report)
    assert results["single density only"]["com"]["shape"]["objects"] == n_single
    # Hand check of one coverage number.
    r = report[0]
    error = np.abs(np.array(r["com_shape"]) - r["com_xray"])
    std = np.array([spread.COM_STD_FRACTION_OTHER, spread.COM_STD_FRACTION_LONGEST,
                    spread.COM_STD_FRACTION_OTHER]) * r["size_m"]
    one = xden_check.com_scores(np.array([r["size_m"]]), np.array([r["com_xray"]]),
                                np.array([r["com_shape"]]), xden_check.shape_std(
                                    np.array([r["size_m"]])))
    assert one["within_1_std"] == pytest.approx((error <= std).mean())


def test_every_table_says_the_truth_is_x_ray_derived():
    records = fake_records(400)
    fitted = {"grid": xden_check.fit_spread(records), "mesh": None}
    text = xden_check.format_report(fitted, xden_check.score(records))
    tables = [block for block in text.split("\n\n") if block.startswith("|")]
    captions = [line for line in text.splitlines() if "Truth:" in line]
    assert len(captions) == 7 and len(tables) == 8   # + the table of fitted spreads
    assert all("X-ray-derived, not measured" in c for c in captions)


def test_mesh_sample_is_fixed_and_from_the_report_half():
    records = fake_records(400)
    sample = xden_check.mesh_sample(records, count=20)
    assert sample == xden_check.mesh_sample(records, count=20) and len(set(sample)) == 20
    by_id = {r["id"]: r for r in records}
    assert all(by_id[i]["split"] == "report" for i in sample)


def test_mesh_record_places_the_mesh_in_the_grid_frame(tmp_path):
    record = fake_records(1)[0]
    # File units: the longest side (10 cm) spans -1..1, as in XDen meshes.
    vertices, faces = box((0.8, 2.0, 1.2))
    write_obj(tmp_path / "ok.obj", vertices, faces)
    m = xden_check.mesh_record(record, tmp_path / "ok.obj")
    assert m["method"] == "mesh" and not m["size_mismatch"]
    assert m["mesh_size_m"] == pytest.approx([0.04, 0.10, 0.06])
    assert m["com_mesh"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert m["inertia_mesh"] == pytest.approx(box_inertia(1.0, (0.04, 0.10, 0.06)))
    write_obj(tmp_path / "wrong.obj", vertices * [3, 1, 1], faces)
    assert xden_check.mesh_record(record, tmp_path / "wrong.obj")["size_mismatch"]


# --- the HILO check, on made-up objects --------------------------------------

def test_hilo_check_on_a_box_and_an_l_shape(tmp_path):
    (tmp_path / "simplified").mkdir()
    header = ("ID#,Description,Mass (g),UHR Vertices,UHR Faces,HR Vertices,HR Faces,"
              "Hi-Lo Class,Type,Aspect Ratio,\"Length (X, mm)\",\"Width (Y, mm)\","
              "\"Height (Z, mm)\",Volume (mm³),Surface area (mm²),Density (gm/cm³)")
    rows = ["B1,box,500,1,1,1,1,Toy,F,1:1,120,80,60,576000,1,1",
            "L1,two blocks,300,1,1,1,1,Tool,F,1:1,160,60,40,264000,1,1",
            "X9,no mesh,300,1,1,1,1,Tool,F,1:1,1,1,1,1,1,1",
            "BAD,blank mass,,1,1,1,1,Tool,F,1:1,1,1,1,1,1,1"]
    (tmp_path / "objects_metadata.csv").write_text("\n".join([header] + rows) + "\n",
                                                   encoding="utf-8")
    write_obj(tmp_path / "simplified" / "B1_simplified.obj", *box((120, 80, 60)))
    big_v, big_f = box((100, 60, 40))
    small_v, small_f = box((60, 20, 20), center=(80, 0, -10))
    write_obj(tmp_path / "simplified" / "L1_simplified.obj",
              np.concatenate([big_v, small_v]), np.concatenate([big_f, small_f + 8]))
    results, missing = hilo_check.run(tmp_path)
    assert missing == ["X9"] and [r["id"] for r in results] == ["B1", "L1"]
    b, l = results
    assert b["volume_ratio"] == pytest.approx(1.0) and l["volume_ratio"] == pytest.approx(1.0)
    assert b["size_ratio"] == pytest.approx([1, 1, 1]) and b["fill"] == pytest.approx(1.0)
    assert b["box_over_shape"] == pytest.approx([1, 1, 1])       # a box is a box
    assert b["centroid_distance_fraction"] == pytest.approx(0, abs=1e-12)
    assert l["fill"] == pytest.approx(264 / 384)
    assert max(l["box_over_shape"]) > 1.2                        # the box overstates it
    assert l["centroid_distance_fraction"] > 0.1
    summary = hilo_check.summarise(results)
    assert summary["objects"] == 2 and summary["methods"]["mesh"] == 2
    assert "2 objects (1 rows had no mesh" in hilo_check.format_report(summary, missing)


def test_mesh_spread_is_fitted_on_fit_half_meshes_only(tmp_path):
    # Every object's "scan" is the same box, shifted 2 mm along y from where
    # the X-ray-derived center says the mass is (truth is set to 0 here).
    records = fake_records(40)
    for r in records:
        r["com_xray"] = [0.0, 0.0, 0.0]
        r["inertia_xray"] = box_inertia(1.0, (0.04, 0.10, 0.06)).tolist()
    vertices, faces = box((0.8, 2.0, 1.2), center=(0, 0.04, 0))   # 0.04 file units = 2 mm
    for r in records:
        (tmp_path / r["id"]).mkdir()
        # mesh_rows looks for mesh.glb; an OBJ is enough to prove who gets read
        write_obj(tmp_path / r["id"] / "mesh.obj", vertices, faces)
    real = xden_check.mesh_record
    seen = []

    def record_from_obj(record, path):
        seen.append(record["id"])
        return real(record, str(path).replace("mesh.glb", "mesh.obj"))

    try:
        xden_check.mesh_record = record_from_obj
        for r in records:
            (tmp_path / r["id"] / "mesh.glb").write_bytes(b"placeholder")
        cache = tmp_path / "rows.json"
        fitted = xden_check.fit_mesh_spread(records, str(tmp_path), str(cache))
        by_id = {r["id"]: r for r in records}
        assert seen and all(by_id[i]["split"] == "fit" for i in seen)
        assert fitted["objects"] == len(seen) == sum(r["split"] == "fit" for r in records)
        assert fitted["com_std_fraction_longest"] == pytest.approx(0.002 / 0.10)
        assert fitted["com_std_fraction_other"] == pytest.approx(0, abs=1e-12)
        assert fitted["inertia_rel_std"] == pytest.approx(0, abs=1e-9)
        # A second call reads the cache instead of the meshes.
        seen.clear()
        assert xden_check.fit_mesh_spread(records, str(tmp_path), str(cache)) == fitted
        assert seen == []
    finally:
        xden_check.mesh_record = real
