"""Tests for shape-based mass properties (tracker item B23). No network.

Run with: uv run python -m pytest tests/test_geometry.py
"""

import json
import struct

import numpy as np
import pytest

from physest.geometry import (GeometryError, MeshError, box_inertia, mass_properties,
                              polyhedron_integrals, read_mesh, surface_checks, voxelize, weld)

# --- shapes with known answers ----------------------------------------------


def box(size, center=(0.0, 0.0, 0.0)):
    """A closed box with outward-facing triangles."""
    half, center = np.array(size) / 2, np.array(center)
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return vertices + center, np.array(faces)


def prism(outline, height):
    """A flat outline (list of (x, y), counter-clockwise, convex or not, as
    long as corner 0 sees every other corner) pulled up from z=0 to z=height."""
    n = len(outline)
    bottom = [(x, y, 0.0) for x, y in outline]
    top = [(x, y, height) for x, y in outline]
    faces = []
    for i in range(1, n - 1):
        faces.append((0, i + 1, i))              # bottom, facing down
        faces.append((n, n + i, n + i + 1))      # top, facing up
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i)]  # side walls
    return np.array(bottom + top), np.array(faces)


def sphere(radius=1.0, splits=3):
    """A ball made by splitting an icosahedron's triangles `splits` times."""
    t = (1 + 5 ** 0.5) / 2
    vertices = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    vertices = [np.array(v, dtype=float) / np.linalg.norm(v) for v in vertices]
    for _ in range(splits):
        cache, new_faces = {}, []

        def middle(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = vertices[i] + vertices[j]
                vertices.append(m / np.linalg.norm(m))
                cache[key] = len(vertices) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return np.array(vertices) * radius, np.array(faces)


def rotation(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues' formula)."""
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


SIZE = (0.12, 0.08, 0.06)
L_OUTLINE = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (0, 2)]  # an L: 3x1 bar + 1x1 block


# --- exact integrals --------------------------------------------------------

def test_box_matches_the_textbook_formulas():
    vertices, faces = box(SIZE, center=(1.0, -2.0, 0.5))
    p = mass_properties(vertices, faces, mass=2.0)
    assert p.method == "mesh" and "exact" in p.note
    assert p.volume == pytest.approx(0.12 * 0.08 * 0.06, rel=1e-12)
    assert p.center_of_mass == pytest.approx([1.0, -2.0, 0.5], abs=1e-12)
    assert p.com_offset == pytest.approx([0, 0, 0], abs=1e-12)
    assert p.inertia == pytest.approx(np.diag(box_inertia(2.0, SIZE)), abs=1e-15)
    assert p.principal_moments == pytest.approx(sorted(box_inertia(2.0, SIZE)))
    assert p.bbox_size == pytest.approx(SIZE)
    assert p.density == pytest.approx(2.0 / p.volume)


def test_tetrahedron_matches_the_textbook_formulas():
    # Corners at the origin & one unit along each axis: volume 1/6, centroid
    # at (1/4, 1/4, 1/4), & (for mass 1) inertia 3/40 about each axis through
    # the centroid with products of inertia +1/80.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
    p = mass_properties(vertices, faces, mass=1.0)
    assert p.volume == pytest.approx(1 / 6)
    assert p.center_of_mass == pytest.approx([0.25, 0.25, 0.25])
    expected = np.full((3, 3), 1 / 80) + np.eye(3) * (3 / 40 - 1 / 80)
    assert p.inertia == pytest.approx(expected, abs=1e-15)


def test_sphere_approaches_the_textbook_formulas():
    vertices, faces = sphere(radius=0.05, splits=4)
    p = mass_properties(vertices, faces, mass=0.3)
    assert p.volume == pytest.approx(4 / 3 * np.pi * 0.05**3, rel=0.01)
    assert p.center_of_mass == pytest.approx([0, 0, 0], abs=1e-9)
    assert np.diag(p.inertia) == pytest.approx([0.4 * 0.3 * 0.05**2] * 3, rel=0.01)


def test_l_shape_matches_two_boxes_added_by_hand():
    vertices, faces = prism(L_OUTLINE, height=1.0)
    p = mass_properties(vertices, faces, mass=4.0)
    assert p.method == "mesh"
    # By hand: a 3x1x1 bar (3/4 of the mass) centered (1.5, 0.5, 0.5) plus a
    # 1x1x1 block (1/4) centered (0.5, 1.5, 0.5).
    assert p.volume == pytest.approx(4.0)
    com = np.array([0.75 * 1.5 + 0.25 * 0.5, 0.75 * 0.5 + 0.25 * 1.5, 0.5])
    assert p.center_of_mass == pytest.approx(com)
    # The center of mass is NOT the middle of the bounding box (1.5, 1, 0.5).
    assert p.com_offset == pytest.approx(com - [1.5, 1.0, 0.5])
    # Inertia: each box's own, moved to the joint center of mass (parallel-axis rule).
    total = np.zeros((3, 3))
    for mass, size, center in ((3.0, (3, 1, 1), (1.5, 0.5, 0.5)), (1.0, (1, 1, 1), (0.5, 1.5, 0.5))):
        d = np.array(center) - com
        total += np.diag(box_inertia(mass, size)) + mass * (d @ d * np.eye(3) - np.outer(d, d))
    assert p.inertia == pytest.approx(total, abs=1e-12)
    assert abs(p.inertia[0, 1]) > 0.1  # the L's own axes are not x & y
    # Principal axes: inertia is diagonal in them, & they are perpendicular.
    turned = p.principal_axes.T @ p.inertia @ p.principal_axes
    assert turned == pytest.approx(np.diag(p.principal_moments), abs=1e-12)
    assert p.principal_axes.T @ p.principal_axes == pytest.approx(np.eye(3), abs=1e-12)


def test_hollow_box_is_the_outer_box_minus_the_cavity():
    outer_v, outer_f = box((2, 2, 2))
    inner_v, inner_f = box((1, 1, 1), center=(0.3, 0, 0))
    vertices = np.concatenate([outer_v, inner_v])
    faces = np.concatenate([outer_f, inner_f[:, ::-1] + len(outer_v)])  # cavity faces inwards
    p = mass_properties(vertices, faces, mass=7.0)
    assert p.method == "mesh"
    assert p.volume == pytest.approx(8 - 1)
    # The cavity is off to +x, so the material's center shifts to -x.
    assert p.center_of_mass == pytest.approx([-0.3 / 7, 0, 0])


def test_moving_and_turning_the_mesh_moves_and_turns_the_answer():
    vertices, faces = prism(L_OUTLINE, height=0.7)
    base = mass_properties(vertices, faces, mass=1.3)
    turn, shift = rotation((1, 2, 3), 0.8), np.array([10.0, -20.0, 5.0])
    moved = mass_properties(vertices @ turn.T + shift, faces, mass=1.3)
    assert moved.volume == pytest.approx(base.volume, rel=1e-12)
    assert moved.center_of_mass == pytest.approx(turn @ base.center_of_mass + shift, abs=1e-10)
    assert moved.inertia == pytest.approx(turn @ base.inertia @ turn.T, abs=1e-12)
    assert moved.principal_moments == pytest.approx(base.principal_moments, rel=1e-10)


def test_inertia_scales_with_mass_and_scale_converts_units():
    vertices, faces = box(SIZE)
    one = mass_properties(vertices, faces, mass=1.0)
    assert mass_properties(vertices, faces, mass=3.0).inertia == pytest.approx(3 * one.inertia)
    # The same box given in millimeters.
    mm = mass_properties(vertices * 1000, faces, mass=1.0, scale=0.001)
    assert mm.volume == pytest.approx(one.volume) and mm.inertia == pytest.approx(one.inertia)


def test_inward_facing_mesh_gives_the_same_answer_and_says_so():
    vertices, faces = prism(L_OUTLINE, height=1.0)
    out = mass_properties(vertices, faces, mass=2.0)
    flipped = mass_properties(vertices, faces[:, ::-1], mass=2.0)
    assert "facing inwards" in flipped.note and flipped.method == "mesh"
    assert flipped.volume == pytest.approx(out.volume)
    assert flipped.inertia == pytest.approx(out.inertia)


# --- messy meshes -----------------------------------------------------------

def test_surface_checks_count_holes_and_flipped_triangles():
    vertices, faces = box(SIZE)
    assert surface_checks(faces) == {"open_edges": 0, "crowded_edges": 0,
                                     "flipped_edges": 0, "watertight": True}
    holed = surface_checks(faces[:-1])       # one triangle missing: 3 rim edges
    assert holed["open_edges"] == 3 and not holed["watertight"]
    one_flipped = faces.copy()
    one_flipped[0] = one_flipped[0][::-1]
    assert surface_checks(one_flipped)["flipped_edges"] == 3
    fin = np.concatenate([faces, [[0, 1, 7]]])  # an extra triangle through the inside
    assert surface_checks(fin)["crowded_edges"] > 0


def test_triangle_soup_is_welded_back_into_a_closed_mesh():
    # Every triangle with its own three vertices, as an STL or a textured
    # mesh stores them, plus a little rounding noise.
    vertices, faces = prism(L_OUTLINE, height=1.0)
    soup = vertices[faces].reshape(-1, 3) + np.random.default_rng(0).normal(0, 1e-9, (len(faces) * 3, 3))
    soup_faces = np.arange(len(soup)).reshape(-1, 3)
    assert not surface_checks(soup_faces)["watertight"]
    welded_v, welded_f = weld(soup, soup_faces)
    assert len(welded_v) == len(vertices) and surface_checks(welded_f)["watertight"]
    p = mass_properties(soup, soup_faces, mass=4.0)
    assert p.method == "mesh" and p.volume == pytest.approx(4.0, rel=1e-6)


def test_weld_drops_collapsed_and_duplicate_triangles():
    vertices, faces = box(SIZE)
    extra = np.concatenate([faces, faces[:2], [[0, 0, 1]]])
    _, cleaned = weld(vertices, extra)
    assert len(cleaned) == len(faces)


@pytest.mark.parametrize("damage", ["hole", "flipped", "fin"])
def test_damaged_mesh_falls_back_to_voxels_and_stays_close(damage):
    vertices, faces = sphere(radius=0.05, splits=3)
    vertices = vertices * [1.0, 0.7, 0.5] + [0.3, 0.1, -0.2]  # an off-center ellipsoid
    truth = mass_properties(vertices, faces, mass=0.4)
    rng = np.random.default_rng(1)
    if damage == "hole":       # scans often miss the patch the object stood on
        keep = vertices[faces].mean(axis=1)[:, 2] > vertices[:, 2].min() + 0.004
        broken = faces[keep]
    elif damage == "flipped":  # a tenth of the triangles face the wrong way
        broken = faces.copy()
        pick = rng.random(len(faces)) < 0.1
        broken[pick] = broken[pick][:, ::-1]
    else:                      # stray triangles poking through the surface
        broken = np.concatenate([faces, rng.integers(0, len(vertices), (5, 3))])
    with pytest.raises(GeometryError, match="cannot integrate the mesh exactly"):
        mass_properties(vertices, broken, mass=0.4, method="mesh")
    p = mass_properties(vertices, broken, mass=0.4)
    assert p.method == "voxel" and "mesh not usable" in p.note
    # Holes & flipped triangles leave the crossing count usable; stray
    # triangles inside do not, & the fill notices & trusts the outer skin only.
    assert p.checks["voxel_fill"] == ("envelope" if damage == "fin" else "parity")
    assert p.volume == pytest.approx(truth.volume, rel=0.03)
    assert p.center_of_mass == pytest.approx(truth.center_of_mass, abs=0.0015)  # 1.5% of its length
    assert np.diag(p.inertia) == pytest.approx(np.diag(truth.inertia), rel=0.04)


def test_voxel_fill_handles_a_concave_shape_and_a_cavity():
    vertices, faces = prism(L_OUTLINE, height=1.0)
    exact = mass_properties(vertices, faces, mass=4.0)
    filled = mass_properties(vertices, faces, mass=4.0, method="voxel", resolution=96)
    assert filled.method == "voxel" and "asked for" in filled.note
    assert filled.volume == pytest.approx(exact.volume, rel=0.02)
    assert filled.center_of_mass == pytest.approx(exact.center_of_mass, abs=0.02)
    assert filled.inertia == pytest.approx(exact.inertia, abs=0.02 * exact.inertia.max())
    assert filled.checks["voxel_agreement"] == 1.0 and filled.checks["voxel_fill"] == "parity"
    # The notch of the L is empty under both fill rules.
    for rule in ("parity", "envelope"):
        inside, origin, edge, info = voxelize(vertices, faces, 48, fill=rule)
        assert info["fill"] == rule
        notch = np.floor((np.array([2.0, 1.5, 0.5]) - origin) / edge).astype(int)
        bar = np.floor((np.array([2.0, 0.5, 0.5]) - origin) / edge).astype(int)
        assert not inside[tuple(notch)] and inside[tuple(bar)]
    # A closed cavity stays empty with parity; the envelope rule fills it in.
    inside, origin, edge, _ = voxelize(vertices, faces, 48)
    notch = np.floor((np.array([2.0, 1.5, 0.5]) - origin) / edge).astype(int)
    bar = np.floor((np.array([2.0, 0.5, 0.5]) - origin) / edge).astype(int)
    assert not inside[tuple(notch)] and inside[tuple(bar)]
    outer_v, outer_f = box((2, 2, 2))
    inner_v, inner_f = box((1, 1, 1))
    hollow = mass_properties(np.concatenate([outer_v, inner_v]),
                             np.concatenate([outer_f, inner_f[:, ::-1] + 8]), method="voxel")
    assert hollow.volume == pytest.approx(7.0, rel=0.03)
    solid, _, edge, _ = voxelize(np.concatenate([outer_v, inner_v]),
                                 np.concatenate([outer_f, inner_f[:, ::-1] + 8]), 48,
                                 fill="envelope")
    assert solid.sum() * edge**3 == pytest.approx(8.0, rel=0.03)


def test_a_cup_stays_hollow_under_both_fill_rules():
    # A square cup: a 4x4x4 block with a 2x2x3 pocket cut in from the top.
    # Built as two overlapping-free prisms is fiddly, so it is described by
    # its surface directly: outer walls, rim, inner walls, inner floor.
    o, i = 2.0, 1.0
    v = np.array([[-o, -o, 0], [o, -o, 0], [o, o, 0], [-o, o, 0],      # 0-3 outer bottom
                  [-o, -o, 4], [o, -o, 4], [o, o, 4], [-o, o, 4],      # 4-7 outer top
                  [-i, -i, 4], [i, -i, 4], [i, i, 4], [-i, i, 4],      # 8-11 inner top
                  [-i, -i, 1], [i, -i, 1], [i, i, 1], [-i, i, 1]])     # 12-15 inner floor
    f = [(0, 2, 1), (0, 3, 2)]                                         # underside
    for a in range(4):
        b = (a + 1) % 4
        f += [(a, b, 4 + b), (a, 4 + b, 4 + a)]                        # outer walls
        f += [(4 + a, 4 + b, 8 + b), (4 + a, 8 + b, 8 + a)]            # rim
        f += [(8 + a, 8 + b, 12 + b), (8 + a, 12 + b, 12 + a)]         # inner walls
    f += [(12, 13, 14), (12, 14, 15)]                                  # inner floor
    f = np.array(f)
    exact = mass_properties(v, f)
    assert exact.method == "mesh" and exact.volume == pytest.approx(64 - 12)
    assert exact.center_of_mass[2] < 2.0  # the heavy base pulls it down
    for rule in ("parity", "envelope"):
        inside, origin, edge, _ = voxelize(v, f, 64, fill=rule)
        assert inside.sum() * edge**3 == pytest.approx(52.0, rel=0.03), rule


def test_a_flat_sheet_falls_back_to_the_bounding_box_and_says_so():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.001], [0, 1, 0]], dtype=float)
    p = mass_properties(vertices, np.array([(0, 1, 2), (0, 2, 3)]))
    assert p.method == "bounding_box" and "LAST RESORT" in p.note
    assert p.center_of_mass == pytest.approx([0.5, 0.5, 0.0005])


def test_bad_requests_are_refused():
    vertices, faces = box(SIZE)
    with pytest.raises(GeometryError, match="unknown method"):
        mass_properties(vertices, faces, method="guess")
    with pytest.raises(GeometryError, match="mass must be > 0"):
        mass_properties(vertices, faces, mass=0.0)
    with pytest.raises(GeometryError, match="no usable triangles"):
        mass_properties(vertices, np.array([[0, 0, 1]]))


def test_integrals_stay_exact_far_from_the_origin():
    vertices, faces = box(SIZE, center=(1e4, -1e4, 1e4))
    volume, centroid, second = polyhedron_integrals(vertices, faces)
    assert volume == pytest.approx(np.prod(SIZE), rel=1e-9)
    assert centroid == pytest.approx([1e4, -1e4, 1e4], abs=1e-9)
    assert np.diag(second) == pytest.approx(volume * np.array(SIZE) ** 2 / 12, rel=1e-6)


# --- mesh files -------------------------------------------------------------

def write_obj(path, vertices, faces, with_extras=False):
    lines = [f"v {x} {y} {z}" for x, y, z in vertices]
    if with_extras:  # texture coordinates, normals & "vertex/texture/normal" corners
        lines += ["vt 0 0", "vn 0 0 1", "# a comment", "o thing"]
        lines += ["f " + " ".join(f"{i + 1}/1/1" for i in f) for f in faces]
    else:
        lines += ["f " + " ".join(str(i + 1) for i in f) for f in faces]
    path.write_text("\n".join(lines) + "\n")


def write_ply(path, vertices, faces, binary, extra_column=False):
    header = ["ply", f"format {'binary_little_endian' if binary else 'ascii'} 1.0",
              f"element vertex {len(vertices)}", "property float x", "property float y",
              "property float z"] + (["property uchar red"] if extra_column else []) + [
              f"element face {len(faces)}", "property list uchar int vertex_indices",
              "end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        if binary:
            for v in vertices:
                f.write(struct.pack("<3f", *v) + (b"\x07" if extra_column else b""))
            for face in faces:
                f.write(struct.pack(f"<B{len(face)}i", len(face), *face))
        else:
            for v in vertices:
                f.write((" ".join(repr(float(c)) for c in v) + (" 7" if extra_column else "")
                         + "\n").encode())
            for face in faces:
                f.write((f"{len(face)} " + " ".join(str(i) for i in face) + "\n").encode())


def write_stl(path, vertices, faces, binary):
    triangles = vertices[faces]
    if binary:
        with open(path, "wb") as f:
            f.write(b"solid looks like text but is binary".ljust(80, b" "))
            f.write(struct.pack("<I", len(triangles)))
            for t in triangles:
                f.write(struct.pack("<12fH", 0, 0, 0, *t.reshape(-1), 0))
    else:
        lines = ["solid thing"]
        for t in triangles:
            lines += ["facet normal 0 0 0", " outer loop"]
            lines += [f"  vertex {x} {y} {z}" for x, y, z in t] + [" endloop", "endfacet"]
        path.write_text("\n".join(lines + ["endsolid thing"]) + "\n")


def write_glb(path, parts):
    """parts: list of (vertices, faces, 4x4 placement or None). One node each
    under a root node that itself scales everything by 2."""
    blob, views, accessors, meshes, nodes = b"", [], [], [], [{"children": [], "scale": [2, 2, 2]}]
    for vertices, faces, matrix in parts:
        for data, kind, ctype in ((faces.astype("<u4"), "SCALAR", 5125),
                                  (vertices.astype("<f4"), "VEC3", 5126)):
            raw = data.tobytes()
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
            accessors.append({"bufferView": len(views) - 1, "componentType": ctype,
                              "type": kind, "count": data.size if kind == "SCALAR" else len(data)})
            blob += raw
        meshes.append({"primitives": [{"attributes": {"POSITION": len(accessors) - 1},
                                       "indices": len(accessors) - 2}]})
        node = {"mesh": len(meshes) - 1}
        if matrix is not None:
            node["matrix"] = np.asarray(matrix, dtype=float).T.reshape(-1).tolist()  # by column
        nodes.append(node)
        nodes[0]["children"].append(len(nodes) - 1)
    doc = json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
                      "nodes": nodes, "meshes": meshes, "accessors": accessors,
                      "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}).encode()
    doc += b" " * (-len(doc) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(doc) + 8 + len(blob)))
        f.write(struct.pack("<I4s", len(doc), b"JSON") + doc)
        f.write(struct.pack("<I4s", len(blob), b"BIN\x00") + blob)


@pytest.mark.parametrize("kind", ["obj", "obj_extras", "ply_ascii", "ply_binary",
                                  "ply_binary_extra", "stl_ascii", "stl_binary"])
def test_mesh_files_read_back_to_the_same_solid(tmp_path, kind):
    vertices, faces = prism(L_OUTLINE, height=1.0)
    vertices = vertices * 0.05
    truth = mass_properties(vertices, faces, mass=0.5)
    ext = kind.split("_")[0]
    path = tmp_path / f"shape.{ext}"
    if ext == "obj":
        write_obj(path, vertices, faces, with_extras=kind.endswith("extras"))
    elif ext == "ply":
        write_ply(path, vertices, faces, binary="binary" in kind, extra_column="extra" in kind)
    else:
        write_stl(path, vertices, faces, binary="binary" in kind)
    read_v, read_f = read_mesh(path)
    assert read_v.dtype == np.float64 and read_f.dtype == np.int64 and read_f.shape[1] == 3
    p = mass_properties(read_v, read_f, mass=0.5)
    assert p.method == "mesh"  # STL's repeated vertices were welded
    assert p.volume == pytest.approx(truth.volume, rel=1e-5)
    assert p.center_of_mass == pytest.approx(truth.center_of_mass, abs=1e-7)
    assert p.inertia == pytest.approx(truth.inertia, rel=1e-4, abs=1e-12)


def test_polygons_with_more_than_three_corners_are_split(tmp_path):
    # A box written with 6 four-cornered faces, & with negative (relative) indices.
    vertices, _ = box(SIZE)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    obj = tmp_path / "quads.obj"
    obj.write_text("\n".join([f"v {x} {y} {z}" for x, y, z in vertices]
                             + ["f " + " ".join(str(i - 8) for i in q) for q in quads]) + "\n")
    ply = tmp_path / "quads.ply"
    write_ply(ply, vertices, quads, binary=True)
    for path in (obj, ply):
        read_v, read_f = read_mesh(path)
        assert len(read_f) == 12
        assert mass_properties(read_v, read_f).volume == pytest.approx(np.prod(SIZE), rel=1e-6)


def test_glb_parts_are_placed_and_joined(tmp_path):
    a_v, a_f = box((1, 1, 1))
    b_v, b_f = box((1, 1, 1))
    shift = np.eye(4)
    shift[:3, 3] = [3.0, 0.0, 0.0]
    path = tmp_path / "two.glb"
    write_glb(path, [(a_v, a_f, None), (b_v, b_f, shift)])
    vertices, faces = read_mesh(path)
    assert len(vertices) == 16 and len(faces) == 24
    p = mass_properties(vertices, faces)
    # Root scale 2: two 2x2x2 cubes, the second moved by 2 * 3 = 6 along x.
    assert p.volume == pytest.approx(16.0, rel=1e-6)
    assert p.center_of_mass == pytest.approx([3.0, 0, 0], abs=1e-6)
    assert p.bbox_size == pytest.approx([8, 2, 2])


def test_glb_is_turned_from_y_up_to_z_up_and_other_formats_are_not(tmp_path):
    v, f = box((0.2, 0.6, 0.4), center=(1.0, 2.0, 3.0))
    write_glb(tmp_path / "a.glb", [(v / 2, f, None)])
    write_obj(tmp_path / "a.obj", v, f)

    def center(name, **kw):
        p = mass_properties(*read_mesh(tmp_path / name, **kw))
        assert p.method == "mesh" and "facing inwards" not in p.note  # turned, not mirrored
        return p.center_of_mass

    turned = [1.0, -3.0, 2.0]
    assert center("a.glb") == pytest.approx(turned, abs=1e-5)
    assert center("a.glb", up="z") == pytest.approx([1.0, 2.0, 3.0], abs=1e-5)
    assert center("a.obj") == pytest.approx([1.0, 2.0, 3.0])
    assert center("a.obj", up="y") == pytest.approx(turned)
    assert center("a.obj", up="x") == pytest.approx([2.0, 3.0, 1.0])
    with pytest.raises(MeshError, match="up must be"):
        read_mesh(tmp_path / "a.obj", up="down")


@pytest.mark.parametrize("name, content, message", [
    ("a.xyz", b"whatever", "unsupported mesh type"),
    ("a.obj", b"# nothing here\n", "no vertices or no faces"),
    ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", "does not exist"),
    ("a.ply", b"not a ply", "not a PLY"),
    ("a.ply", b"ply\nformat binary_big_endian 1.0\nelement vertex 0\nend_header\n", "unsupported PLY"),
    ("a.stl", b"solid x\nendsolid x\n", "not a readable STL"),
    ("a.glb", b"nope", "not a GLB"),
    ("a.obj", b"v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "not a finite"),
])
def test_unreadable_files_are_refused_with_a_reason(tmp_path, name, content, message):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(MeshError, match=message):
        read_mesh(path)


def test_compressed_glb_is_refused(tmp_path):
    doc = json.dumps({"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "nodes": [],
                      "extensionsRequired": ["KHR_draco_mesh_compression"]}).encode()
    doc += b" " * (-len(doc) % 4)
    path = tmp_path / "draco.glb"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(doc))
                     + struct.pack("<I4s", len(doc), b"JSON") + doc)
    with pytest.raises(MeshError, match="unsupported glTF extensions"):
        read_mesh(path)
