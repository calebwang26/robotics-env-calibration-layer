# physest/geometry: mass properties from an object's real shape

Tracker item B23. The scene builder used to treat every object as a uniform
box with its mass in the middle. The real pipeline starts from a 3D scan at
true scale, so the real shape is available. This package turns a shape plus a
mass into the numbers a simulator needs to spin & tip the object correctly:

- **volume**
- **center of mass** (for uniform density, the shape's centroid)
- **inertia tensor** about the center of mass (how hard the object is to spin
  about each axis), plus its **principal axes & moments** (the object's
  natural spin axes & the inertia about each)

Everything is numpy & the standard library; no new dependency.

```python
from physest.geometry import read_mesh, mass_properties

vertices, faces = read_mesh("mug.obj")            # .obj, .ply, .stl or .glb
p = mass_properties(vertices, faces, mass=0.35,   # kg
                    scale=0.001)                  # the file is in millimeters
p.volume, p.center_of_mass, p.inertia             # m^3, m, kg*m^2
p.com_offset        # center of mass relative to the bounding-box center
p.principal_moments, p.principal_axes
p.method, p.note    # how it was computed & why: pass these on
```

## The one big assumption

**Uniform density.** A hollow toy & a solid one have the same surface, & this
code cannot tell them apart. The arithmetic is exact; the assumption is the
error. How wrong it typically is was measured on real objects (RESULTS.md,
section B23) & is built into the std of every estimate below.

## Estimates with an honest std

```python
from physest.geometry.estimate import estimates_from_mesh

est, props = estimates_from_mesh("mug.obj", mass_mean=0.35, mass_std=0.12, scale=0.001)
est["com_x"], est["com_y"], est["com_z"]              # m, from the bounding-box center
est["inertia_xx"], est["inertia_yy"], est["inertia_zz"]   # kg*m^2, about the center of mass
```

These are `ParamEstimate`s in the shared format (`estimates/format.py`).

- Center of mass: std = 8% of the side along the object's longest side, 5%
  along the others. It does not depend on the mass.
- Inertia: mass times a shape factor. Its relative std combines the mass's
  own relative std with 28% for the uniform-density assumption.
- The numbers live in `spread.py` with their caveats. They were fitted on
  scan meshes of 140 real objects against X-RAY-DERIVED (not measured)
  center of mass & inertia. The errors are heavy-tailed: about 85% fall
  within 1 std & 94% within 2.
- Inertia is given along the mesh's own x, y, z. When those are not the
  shape's natural spin axes, three off-diagonal terms are added:
  `inertia_xy`, `inertia_xz`, `inertia_yz`. Their std covers the tensor's
  overall size only; how far off the axes' direction is was not measured.
- **Source label.** Every one of these estimates has source `geometry`
  ("computed from the scanned shape, assuming uniform density").

## Files

| file | what it holds |
|---|---|
| `mass_properties.py` | `mass_properties` (the front door), the exact integrals, the voxel fill, mesh cleaning & checks |
| `mesh_io.py` | `read_mesh` & one small reader per format |
| `estimate.py` | `shape_estimates` & `estimates_from_mesh`: the six `ParamEstimate`s, plus three off-diagonal ones when needed |
| `spread.py` | the measured spread numbers, & where they came from |
| `density_grid.py` | the same mass properties for an object given as a grid of cells with densities (XDen-1K) |
| `xden_check.py` | the check against XDen-1K's X-ray-derived center of mass & inertia |
| `hilo_check.py` | the check of mesh volume on HILO, & box inertia against real-shape inertia |

## Rerunning the checks

Neither dataset is in the repo. Results are in RESULTS.md, section B23.

```
# XDen-1K: needs the density point clouds (physest/datasets/xden1k.py fetches
# them, 0.6 GB); --download-meshes adds 290 scan meshes (about 4.6 GB)
uv run python -m physest.geometry.xden_check --root data/xden1k --download-meshes

# HILO: --download fetches objects_metadata.csv & the 253 simplified meshes
# (87 MB) by range request from Zenodo record 15263380
uv run python -m physest.geometry.hilo_check --root data/hilo --download
```

## How it decides what to do

1. **Weld.** Vertices at the same place are merged (STL & textured meshes
   repeat them), & collapsed or duplicate triangles are dropped.
2. **Check.** Every edge should belong to exactly two triangles that run
   along it in opposite directions. Counted: open edges (holes), crowded
   edges (fins, overlapping parts), flipped edges (a triangle facing inwards).
3. **Integrate.**
   - All counts zero → `method = "mesh"`: exact sums over tetrahedra. An
     all-inwards-facing mesh is handled & noted.
   - Otherwise → `method = "voxel"`: the solid is rebuilt from small cubes
     (64 along the longest side by default) by shooting rays along x, y & z &
     counting surface crossings, with a majority vote of the three directions
     so a hole seen by one direction is outvoted. If the directions disagree
     on more than 1% of cubes (stray or overlapping surfaces inside), it
     switches to trusting only the outer skin, which fills in closed cavities
     & says so in the note.
   - If even that comes out empty (a flat sheet) → `method = "bounding_box"`,
     flagged `LAST RESORT` in the note.

The task brief offered "convex hull or voxel fill" as the fallback; this uses
voxel fill only. A convex hull fills in every dent & handle (a mug becomes a
solid cylinder plus a wedge), which moves the center of mass, & a correct 3D
hull is a fair amount of code. The voxel fill keeps concave shapes concave.

## Accuracy, measured in the tests

- Box, tetrahedron, L-shaped prism, hollow box, cup: exact method matches
  hand-worked formulas to rounding error.
- Moving & turning a mesh moves & turns the answer exactly.
- Voxel fill at 64 cubes: volume within 3%, center of mass within 1.5% of
  the object's length, inertia within 4%, on an ellipsoid with a hole, with
  10% of triangles flipped, or with stray triangles through it.

On one real scan (an XDen-1K mesh, 282k triangles, watertight after welding):
exact method 0.8 s; voxel fill 0.7 s & within 0.7% on volume, 0.3% of length
on center of mass, 0.8% on inertia. With 2% of its triangles deleted the
voxel fill gives the same answer.

## Limits

- Self-intersecting but edge-clean meshes (two closed parts pushed into each
  other) pass the check & count the overlap twice. Only a volume larger than
  the bounding box is caught.
- A closed surface made of several separate closed parts is treated as one
  solid of one density.
- GLB: uncompressed only (no Draco / meshopt); OBJ: no curves or groups
  logic; PLY: text or little-endian binary; faces with more than three
  corners are split as a fan, which is exact only for convex faces.
- Units are whatever the file uses. Pass `scale` to get meters.
- Meshes come back with z up. `.glb` files are y-up by the glTF standard, so
  `read_mesh` turns them; the other formats do not say, & are left alone. Pass
  `up="x"`, `"y"` or `"z"` for a file that differs (`"z"` = as stored).

Tests: `uv run python -m pytest tests/test_geometry.py tests/test_geometry_checks.py`
