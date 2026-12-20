"""Volume, center of mass & rotational inertia of a shape (tracker item B23).

Given a triangle mesh of an object's surface & its mass, & ASSUMING THE
OBJECT HAS THE SAME DENSITY EVERYWHERE, this module works out:

    volume            how much space the shape encloses
    center of mass    for uniform density this is the shape's centroid
    inertia tensor    a 3x3 table saying how hard the object is to spin about
                      each axis through its center of mass. Its diagonal is
                      the inertia about x, y & z; the off-diagonal entries
                      are zero only if x, y, z happen to be the object's
                      natural spin axes.
    principal axes    those natural spin axes, & the inertia about each

Why it exists: the scene builder used to treat every object as a uniform box
with its mass in the middle. A scan gives the real shape, & a mug or a hammer
is not a box.

The uniform-density assumption is the weak point, not the arithmetic. A
hollow toy & a solid one have the same surface. How wrong the assumption
typically is has been measured against X-ray data; see `estimate.py` &
RESULTS.md, section B23.

Two ways of doing the sums:

"mesh"   Exact. A closed surface can be cut into tetrahedra (pyramids with a
         triangular base) from any one point to each triangle. Volume, center
         & inertia of a tetrahedron have textbook formulas; adding them up,
         with a minus sign for triangles facing the point, gives the exact
         answer for the whole shape. Needs a "watertight" mesh: no holes, &
         every triangle facing outwards.

"voxel"  For meshes with holes, loose triangles or inconsistent facing, as
         scans often have. The shape is rebuilt from small cubes ("voxels"):
         shoot rays through the mesh along x, along y & along z; a point is
         inside if a ray crosses the surface an odd number of times before
         reaching it. Each cube takes the majority vote of the three
         directions, so a hole that fools the rays along one direction is
         outvoted by the other two. If the directions disagree a lot (stray
         or overlapping surfaces inside the object), the fill switches to a
         cruder rule that only trusts the outer skin; see `voxelize`.
         Accurate to about one cube.

`mass_properties` picks "mesh" when the surface is watertight & "voxel"
otherwise, & always says which it used.
"""

from dataclasses import dataclass, field

import numpy as np

METHODS = ("auto", "mesh", "voxel")
DEFAULT_RESOLUTION = 64  # voxels along the longest side


class GeometryError(ValueError):
    """Mass properties could not be computed. The message says why."""


@dataclass(frozen=True)
class MassProperties:
    """What `mass_properties` returns. Lengths are in the mesh's own units
    (meters if the mesh is in meters), in the mesh's own axes.

    mass               as given
    volume             enclosed volume
    center_of_mass     [3] position of the uniform-density center of mass
    inertia            [3, 3] inertia tensor about the center of mass
    principal_moments  [3] inertia about the three natural spin axes, ascending
    principal_axes     [3, 3] those axes as columns (unit vectors)
    bbox_min, bbox_max [3] corners of the axis-aligned bounding box
    method             "mesh", "voxel" or "bounding_box" (last resort)
    note               plain words on why that method was used
    checks             numbers behind the choice: open edges, voxel size, ...
    """

    mass: float
    volume: float
    center_of_mass: np.ndarray
    inertia: np.ndarray
    principal_moments: np.ndarray
    principal_axes: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    method: str
    note: str
    checks: dict = field(default_factory=dict)

    @property
    def bbox_size(self):
        return self.bbox_max - self.bbox_min

    @property
    def bbox_center(self):
        return (self.bbox_max + self.bbox_min) / 2

    @property
    def com_offset(self):
        """Center of mass relative to the bounding-box center: what the
        estimate format calls com_x, com_y, com_z."""
        return self.center_of_mass - self.bbox_center

    @property
    def density(self):
        return self.mass / self.volume


# --- cleaning & checking a mesh ---------------------------------------------

def weld(vertices, faces, tolerance=1e-6):
    """Merge vertices that sit at the same place & drop useless triangles.

    Textured meshes & STL files repeat a vertex once per triangle or per
    texture seam, so triangles that touch in space do not share indices &
    the surface looks full of cracks. Rounding positions to `tolerance` times
    the bounding-box diagonal & merging equal ones repairs that. Triangles
    that collapse to a line or point, & exact duplicates, are removed.

    Returns (vertices, faces).
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    diagonal = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    step = max(tolerance * diagonal, 1e-300)
    keys = np.round((vertices - vertices.min(axis=0)) / step).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (a != c)]
    # Two triangles are duplicates if they use the same three vertices in the
    # same cyclic order; rotate each so its smallest index comes first.
    shift = np.argmin(faces, axis=1)
    rolled = np.stack([np.take_along_axis(faces, ((shift + k) % 3)[:, None], axis=1)[:, 0]
                       for k in range(3)], axis=1)
    _, keep = np.unique(rolled, axis=0, return_index=True)
    return vertices[first], faces[np.sort(keep)]


def surface_checks(faces):
    """Is the surface closed, & do its triangles face consistently?

    Looks at every edge. On a proper closed surface each edge belongs to
    exactly two triangles, which run along it in opposite directions.

    Returns a dict:
        open_edges        edges with one triangle only (a hole's rim)
        crowded_edges     edges with more than two triangles (fins, overlaps)
        flipped_edges     edges whose two triangles run the same way (one of
                          them faces inwards)
        watertight        True if all three counts are zero
    """
    faces = np.asarray(faces, dtype=np.int64)
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    lo, hi = directed.min(axis=1), directed.max(axis=1)
    forward = (directed[:, 0] == lo).astype(np.int64)  # 1 if the edge runs low -> high
    pairs, inverse, counts = np.unique(np.stack([lo, hi], axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
    forward_count = np.bincount(inverse.reshape(-1), weights=forward, minlength=len(pairs))
    two = counts == 2
    out = {
        "open_edges": int((counts == 1).sum()),
        "crowded_edges": int((counts > 2).sum()),
        "flipped_edges": int((two & (forward_count != 1)).sum()),
    }
    out["watertight"] = not any(out.values())
    return out


# --- the two ways of integrating --------------------------------------------

def _finish_integrals(volume, first, second):
    """(volume, sum of positions, sum of position x position) -> centroid &
    the second-moment matrix about the centroid, both for density 1."""
    centroid = first / volume
    return centroid, second - volume * np.outer(centroid, centroid)


def polyhedron_integrals(vertices, faces):
    """Exact volume, centroid & second moments of a closed, outward-facing mesh.

    Returns (volume, centroid [3], second [3, 3]) where second[i, j] is the
    integral of (r_i * r_j) over the solid, r measured from the centroid. The
    volume comes out negative if every triangle faces inwards.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    # Measure from the middle of the mesh: the tetrahedra then have similar
    # sizes & the sums lose less precision than when measured from far away.
    origin = vertices.mean(axis=0)
    a, b, c = (vertices[np.asarray(faces)[:, k]] - origin for k in range(3))
    # Six times the signed volume of the tetrahedron (origin, a, b, c).
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = det.sum() / 6.0
    total = a + b + c
    first = (det[:, None] * total).sum(axis=0) / 24.0
    # Integral of r_i r_j over one tetrahedron with a corner at the origin:
    # det / 120 * (total_i total_j + a_i a_j + b_i b_j + c_i c_j).
    outer = (np.einsum("n,ni,nj->ij", det, total, total)
             + sum(np.einsum("n,ni,nj->ij", det, v, v) for v in (a, b, c)))
    centroid, second = _finish_integrals(volume, first, outer / 120.0)
    return float(volume), centroid + origin, second


def voxelize(vertices, faces, resolution=DEFAULT_RESOLUTION, fill="auto"):
    """Rebuild the solid from small cubes. See "voxel" in the module docstring.

    fill  "parity"    inside = an odd number of surface crossings so far along
                      the ray; majority vote of the ray directions that could
                      be read. Right for hollow & cup-like shapes; fooled by
                      stray or overlapping surfaces inside the object.
          "envelope"  inside = between a ray's FIRST & LAST crossing, & all
                      readable directions must agree. Ignores anything inside
                      the outer skin, so stray surfaces do no harm, but dents
                      that no axis can see into are filled in.
          "auto"      parity, unless the ray directions disagree on more than
                      1% of the cubes (on a clean mesh they never disagree),
                      in which case envelope.

    Returns (inside [nx, ny, nz] booleans, origin [3], cube edge length, info)
    where cube (i, j, k) has its center at origin + (i + 0.5, j + 0.5,
    k + 0.5) * edge, & info is {"fill": the rule used, "agreement": share of
    cubes on which the readable parity directions agreed}.
    """
    if fill not in ("auto", "parity", "envelope"):
        raise GeometryError(f"unknown fill rule {fill!r}")
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    edge = float((hi - lo).max()) / resolution
    if edge <= 0:
        raise GeometryError("the mesh has no size")
    # One spare cube all round, & a small odd shift so that cube centers never
    # sit exactly on a triangle's edge (where a ray would count it twice).
    origin = lo - edge * (1.0 + np.array([0.0137, 0.0291, 0.0419]))
    shape = np.ceil((hi - origin) / edge).astype(int) + 1
    tri = vertices[faces]  # [m, 3 corners, 3 coordinates]

    # Per ray direction & fill rule: which cubes it calls inside, & which
    # cubes it can say anything about ("readable").
    said = {"parity": [], "envelope": []}
    for d in range(3):
        u, v = [k for k in range(3) if k != d]
        column, depth = _ray_crossings(tri[:, :, u], tri[:, :, v], tri[:, :, d],
                                       origin[u], origin[v], edge, shape[u], shape[v])
        for rule in said:
            filled, readable = _fill_columns(column, depth, origin[d], edge,
                                             shape[u] * shape[v], shape[d], rule)
            said[rule].append(tuple(
                np.moveaxis(np.broadcast_to(a.reshape(shape[u], shape[v], -1),
                                            (shape[u], shape[v], shape[d])), [0, 1, 2], [u, v, d])
                for a in (filled, readable)))

    yes = sum(f & r for f, r in said["parity"])       # readable directions saying "inside"
    readable = sum(r.astype(np.int8) for _, r in said["parity"])
    touched = yes > 0
    agreement = float((yes[touched] == readable[touched]).mean()) if touched.any() else 1.0
    if fill == "auto":
        fill = "parity" if agreement >= 0.99 else "envelope"
    if fill == "parity":
        inside = (2 * yes > readable)                 # a strict majority of those readable
    else:
        yes = sum(f & r for f, r in said["envelope"])
        readable = sum(r.astype(np.int8) for _, r in said["envelope"])
        inside = (readable > 0) & (yes == readable)   # every readable direction agrees
    return inside, origin, edge, {"fill": fill, "agreement": agreement}


def _ray_crossings(tu, tv, td, origin_u, origin_v, edge, nu, nv):
    """Where do rays along one direction cross the triangles?

    One ray runs through each (u, v) column of cube centers. tu, tv, td are
    the triangles' corner coordinates [m, 3] across (u, v) & along (d) the
    rays. Returns (column index, depth of the crossing) for every hit.
    """
    # The range of columns each triangle's flat outline could cover.
    u0 = np.ceil((tu.min(axis=1) - origin_u) / edge - 0.5).astype(np.int64)
    u1 = np.floor((tu.max(axis=1) - origin_u) / edge - 0.5).astype(np.int64)
    v0 = np.ceil((tv.min(axis=1) - origin_v) / edge - 0.5).astype(np.int64)
    v1 = np.floor((tv.max(axis=1) - origin_v) / edge - 0.5).astype(np.int64)
    span_u, span_v = u1 - u0 + 1, v1 - v0 + 1
    # Twice the triangle's signed area as seen along the ray. Zero means the
    # triangle is edge-on to the ray & cannot be crossed.
    area = ((tu[:, 1] - tu[:, 0]) * (tv[:, 2] - tv[:, 0])
            - (tv[:, 1] - tv[:, 0]) * (tu[:, 2] - tu[:, 0]))
    usable = np.abs(area) > 1e-300
    columns, depths = [], []
    for du in range(int(span_u.max(initial=0))):
        some = np.nonzero(usable & (span_u > du))[0]
        for dv in range(int(span_v[some].max(initial=0))):
            t = some[span_v[some] > dv]
            iu, iv = u0[t] + du, v0[t] + dv
            pu = origin_u + (iu + 0.5) * edge - tu[t, 0]
            pv = origin_v + (iv + 0.5) * edge - tv[t, 0]
            # Weights of the triangle's corners at the ray; all three are
            # between 0 & 1 exactly when the ray passes through the triangle.
            w1 = (pu * (tv[t, 2] - tv[t, 0]) - pv * (tu[t, 2] - tu[t, 0])) / area[t]
            w2 = ((tu[t, 1] - tu[t, 0]) * pv - (tv[t, 1] - tv[t, 0]) * pu) / area[t]
            w0 = 1.0 - w1 - w2
            hit = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            t, w0, w1, w2 = t[hit], w0[hit], w1[hit], w2[hit]
            columns.append(iu[hit] * nv + iv[hit])
            depths.append(w0 * td[t, 0] + w1 * td[t, 1] + w2 * td[t, 2])
    if not columns:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.concatenate(columns), np.concatenate(depths)


def _fill_columns(column, depth, origin_d, edge, n_columns, n_depth, rule):
    """Crossings along one ray direction -> filled cubes.

    rule "parity":   inside between the 1st & 2nd crossing, the 3rd & 4th, &
                     so on. A column with an odd number of crossings went
                     through a hole & is not readable.
    rule "envelope": inside between the first & the last crossing. A column
                     with exactly one crossing is not readable.
    Returns (filled [n_columns, n_depth] booleans, readable [n_columns, 1]).
    """
    filled = np.zeros((n_columns, n_depth + 1), dtype=np.int32)
    count = np.bincount(column, minlength=n_columns)
    readable = (count % 2 == 0) if rule == "parity" else (count != 1)
    if len(column):
        order = np.lexsort((depth, column))
        column, depth = column[order], depth[order]
        start = np.cumsum(count) - count          # index of each column's first crossing
        rank = np.arange(len(column)) - start[column]
        ok = readable[column]
        if rule == "parity":
            enter = ok & (rank % 2 == 0)
            leave = ok & (rank % 2 == 1)
        else:
            enter = ok & (rank == 0)
            leave = ok & (rank == count[column] - 1) & (count[column] > 1)
        # Crossings are sorted, so the k-th "enter" & k-th "leave" belong together.
        first = np.ceil((depth[enter] - origin_d) / edge - 0.5).astype(np.int64)
        last = np.floor((depth[leave] - origin_d) / edge - 0.5).astype(np.int64)
        good = last >= first
        np.add.at(filled, (column[enter][good], np.clip(first[good], 0, n_depth)), 1)
        np.add.at(filled, (column[enter][good], np.clip(last[good] + 1, 0, n_depth)), -1)
    return np.cumsum(filled, axis=1)[:, :n_depth] > 0, readable[:, None]


def voxel_integrals(inside, origin, edge):
    """Volume, centroid & second moments (about the centroid) of a cube grid.

    Same return values as `polyhedron_integrals`. Each cube counts as a small
    solid of its own, so its own spread (edge^2 / 12 per axis) is included.
    """
    index = np.argwhere(inside)
    if len(index) == 0:
        raise GeometryError("the voxel fill came out empty")
    centers = origin + (index + 0.5) * edge
    cube = edge ** 3
    volume = len(centers) * cube
    middle = centers.mean(axis=0)
    r = centers - middle
    second = cube * (r.T @ r) + volume * edge ** 2 / 12.0 * np.eye(3)
    return float(volume), middle, second


def inertia_from_second_moments(second, mass, volume):
    """Second moments of the solid -> inertia tensor, for a uniform density.

    The inertia about x adds up mass * (y^2 + z^2), & likewise for the other
    axes; in matrix form that is density * (trace(second) * identity - second).
    """
    return mass / volume * (np.trace(second) * np.eye(3) - second)


def box_inertia(mass, size):
    """Inertia [Ixx, Iyy, Izz] of a uniform box with full edge lengths `size`
    about its center: the baseline the real shape is compared against."""
    sx, sy, sz = size
    return mass / 12.0 * np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])


# --- the front door ---------------------------------------------------------

def mass_properties(vertices, faces, mass=1.0, method="auto", scale=1.0,
                    resolution=DEFAULT_RESOLUTION):
    """Volume, center of mass & inertia of a uniform-density object.

    vertices, faces  the surface mesh (see mesh_io.read_mesh)
    mass             the object's mass; inertia scales with it
    method           "auto" (exact if the mesh is watertight, voxel fill if
                     not), "mesh" (exact, or raise) or "voxel" (always fill)
    scale            multiply the vertices by this first, e.g. 0.001 for a
                     mesh in millimeters, so the results are in meters
    resolution       voxels along the longest side, for the voxel method

    Returns a `MassProperties`. Its `method` & `note` say what was done; a
    caller should pass them on to whoever reads the numbers.
    """
    if method not in METHODS:
        raise GeometryError(f"unknown method {method!r}; allowed: {', '.join(METHODS)}")
    if not mass > 0:
        raise GeometryError(f"mass must be > 0, got {mass}")
    vertices = np.asarray(vertices, dtype=np.float64) * scale
    vertices, faces = weld(vertices, faces)
    if len(faces) == 0:
        raise GeometryError("the mesh has no usable triangles")
    used = vertices[np.unique(faces)]
    bbox_min, bbox_max = used.min(axis=0), used.max(axis=0)
    box_volume = float(np.prod(bbox_max - bbox_min))
    checks = surface_checks(faces)
    checks["triangles"] = int(len(faces))

    result = None
    if method in ("auto", "mesh"):
        problem = _why_not_exact(checks)
        if not problem:
            volume, centroid, second = polyhedron_integrals(vertices, faces)
            note = "watertight mesh: exact integrals"
            if volume < 0:  # every triangle faces inwards: same solid, mirrored signs
                volume, second = -volume, -second
                note = "watertight mesh with all triangles facing inwards: exact integrals"
            # A closed surface cannot hold more than its bounding box. If it
            # seems to, parts overlap or facing is mixed in a way the edge
            # test cannot see.
            if 0 < volume <= box_volume * (1 + 1e-9):
                result = (volume, centroid, second, "mesh", note)
            else:
                problem = "the closed mesh's volume is not between 0 & its bounding box"
        if result is None and method == "mesh":
            raise GeometryError(f"cannot integrate the mesh exactly: {problem}")
    if result is None:
        inside, origin, edge, info = voxelize(vertices, faces, resolution)
        checks.update(voxel_edge=edge, voxel_agreement=info["agreement"],
                      voxel_fill=info["fill"], voxels=int(inside.sum()))
        why = "asked for" if method == "voxel" else f"mesh not usable ({problem})"
        if inside.any():
            volume, centroid, second = voxel_integrals(inside, origin, edge)
            rule = ("counting surface crossings" if info["fill"] == "parity" else
                    f"outer envelope, because ray directions disagreed on "
                    f"{100 * (1 - info['agreement']):.0f}% of cubes (stray or overlapping "
                    f"surfaces)")
            result = (volume, centroid, second, "voxel",
                      f"voxel fill ({rule}), {resolution} cubes along the longest side: {why}")
        else:
            # Nothing came out filled: a flat sheet, or a surface too open to
            # have an inside. Fall back to the bounding box & say so loudly.
            size = bbox_max - bbox_min
            result = (box_volume, (bbox_min + bbox_max) / 2,
                      box_volume / 12.0 * np.diag(size ** 2), "bounding_box",
                      f"LAST RESORT, bounding box: {why}, & the voxel fill was empty")
    volume, centroid, second, used_method, note = result
    if not volume > 0:
        raise GeometryError("the shape has no volume")
    inertia = inertia_from_second_moments(second, mass, volume)
    inertia = (inertia + inertia.T) / 2  # remove rounding asymmetry
    moments, axes = np.linalg.eigh(inertia)
    return MassProperties(
        mass=float(mass), volume=float(volume), center_of_mass=centroid, inertia=inertia,
        principal_moments=moments, principal_axes=axes, bbox_min=bbox_min,
        bbox_max=bbox_max, method=used_method, note=note, checks=checks)


def _why_not_exact(checks):
    """Empty text if the mesh can be integrated exactly, else the reason."""
    reasons = []
    if checks["open_edges"]:
        reasons.append(f"{checks['open_edges']} open edges (holes)")
    if checks["crowded_edges"]:
        reasons.append(f"{checks['crowded_edges']} edges shared by more than two triangles")
    if checks["flipped_edges"]:
        reasons.append(f"{checks['flipped_edges']} edges where neighbouring triangles "
                       f"face opposite ways")
    return ", ".join(reasons)
