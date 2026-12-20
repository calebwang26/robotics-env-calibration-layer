"""XDen-1K: center of mass (& mass) of real objects, from X-ray density fields.

What the dataset is: ~1,000 real household objects were each X-rayed from two
directions. The authors split each object's 3D model into parts, assumed every
part is one uniform material, & tuned one attenuation number per part until
simulated X-rays matched the real ones. Attenuation was then converted to
density with a single constant (density = attenuation / 0.17). The result is a
3D grid saying how dense the object is at every point inside: a "density
field". 882 objects are in the public release (Dec 2026), not 1,000, & 54 of
those fail our scale check (see `size_mismatch`), leaving 828.

Why we care: it is the only public source we found for where the weight sits
inside real objects, which is what the `com_x` / `com_y` parameters describe.

READ THIS BEFORE TRUSTING THE NUMBERS. Nothing here is a direct measurement:
  - Center of mass is COMPUTED from the reconstructed density field. Nobody
    balanced these objects on a knife edge.
  - The density field is a fit to two X-ray pictures under a "each part is one
    material" assumption, & the attenuation-to-density constant varies by
    material (the paper's own table spans 0.15 to 0.19).
  - The paper never compares total mass against a weighing scale. Treat `mass`
    here as a rough derived number; `com_*` is less sensitive (it depends on
    density RATIOS between parts, not on the absolute scale) but inherits the
    same assumptions.
  - We found parts with impossible densities: 142 of the 828 usable objects
    have a part above 8 g/cm^3 (steel is 7.8) & 3 have one denser than any
    element. Metal objects are the worst affected.
So this is the best available answer key for center of mass, but it is a
derived one, & any write-up must say so. Details: docs/answer_keys.md.

Files used (per object folder `dataset/<id>/`):
    dense_pc.ply   every filled cell of the density grid as a point:
                   x, y, z (normalised so the longest side runs -1..1, centred
                   on the bounding box) & "intensity" = density in g/cm^3
    ../metadata.json   {"<id>": {"category": ..., "size": [x, y, z] in cm}}
Not needed here: mesh.glb (3D model, 4 to 29 MB each, 14.5 GB in total; same
frame as the points), ori_image.jpg (one photo), the X-rays & the raw grid.

Frame of the output: axes are the dataset's own (the same as mesh.glb), origin
at the center of the object's bounding box. `com_x/y/z` is therefore "offset of
the center of mass from the geometric center of the bounding box", which is
what `estimates/format.py` means by com_x / com_y. The dataset does not say
which axis points up when the object rests on a table, so mapping the 3D
offset onto the table plane is left to the caller.

Usage:
    uv run python -m physest.datasets.xden1k --download            # ~0.6 GB of point clouds
    uv run python -m physest.datasets.xden1k --download --limit 20 # a small sample
    uv run python -m physest.datasets.xden1k                       # report on what is there
"""

import argparse
import json
import os

import numpy as np

from physest.datasets.answer_keys import CM_TO_M, G_TO_KG, AnswerKey
from physest.datasets.remote import download

BASE_URL = "https://huggingface.co/datasets/zhangjxx/XDen-1K/resolve/main"
DEFAULT_DIR = "data/xden1k"

_HOW_COM = ("derived: density-weighted mean position of the X-ray-reconstructed "
            "density grid (not a direct measurement)")
_HOW_MASS = ("derived: sum of reconstructed density x cell volume; never checked "
             "against a scale by the dataset authors")
_HOW_SIZE = "measured: object size listed in the dataset's metadata.json (cm)"


def read_ply_points(path):
    """Read a binary little-endian PLY of float columns -> (n, k) array & names.

    PLY is a simple 3D point format: a short text header listing the columns,
    then the raw numbers. The dataset's files hold 4 float32 columns
    (x, y, z, intensity). Only that flavour is supported; anything else raises,
    so a format change is noticed instead of silently misread.
    """
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.find(b"end_header\n")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    header = raw[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    count, names = None, []
    for line in header:
        words = line.split()
        if words[:2] == ["element", "vertex"]:
            count = int(words[2])
        elif words[0] == "element":
            raise ValueError(f"{path}: unexpected PLY element {words[1]!r}")
        elif words[0] == "property":
            if words[1] != "float":
                raise ValueError(f"{path}: unexpected PLY column type {words[1]!r}")
            names.append(words[2])
    data = np.frombuffer(raw, dtype="<f4", offset=end + len(b"end_header\n"))
    if count is None or data.size != count * len(names):
        raise ValueError(f"{path}: PLY body does not match its header")
    return data.reshape(count, len(names)), names


def grid_step(xyz, sample=32):
    """Spacing between neighbouring cells of the density grid.

    The points are the centers of the filled cells of a regular 3D grid, so
    every point's nearest neighbour is exactly one cell away. For some objects
    the grid is rotated relative to the x, y, z axes (the X-ray machine's axes
    were turned to line up with the 3D model), so we cannot just look at the
    gaps along one axis. Instead: take a small spread-out sample of points, find each
    one's nearest neighbour by brute force, & use the median distance (a point
    on a thin sliver may have no direct neighbour, which the median ignores).
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) < 2:
        raise ValueError("need at least two grid cells to find the spacing")
    picks = xyz[np.linspace(0, len(xyz) - 1, min(sample, len(xyz))).astype(int)]
    nearest = []
    for p in picks:
        d2 = ((xyz - p) ** 2).sum(axis=1)
        nearest.append(np.sqrt(d2[d2 > 1e-12].min()))   # skip the point itself
    return float(np.median(nearest))


def mass_properties(points, size_cm):
    """Density points + real size -> dict of mass, center of mass & checks (SI).

    points   (n, 4) array: x, y, z in normalised units, density in g/cm^3
    size_cm  the object's real (x, y, z) size in cm from metadata.json

    The normalised frame maps the object's LONGEST side to the range -1..1, so
    one normalised unit is (longest side / 2) in real length. Returned keys:
        mass_kg            sum over cells of density x cell volume
        com_m              center of mass relative to the bounding-box center
        centroid_m         center of the SHAPE (every cell weighted equally),
                           same origin. com_m - centroid_m is the part of the
                           offset caused by uneven density rather than by an
                           asymmetric shape.
        extent_m           size of the filled grid along each axis, for
                           checking against size_cm
        voxel_m            edge length of one grid cell
    """
    xyz = points[:, :3].astype(np.float64)
    density = points[:, 3].astype(np.float64)            # g/cm^3
    if density.sum() <= 0:
        raise ValueError("density field is empty")
    unit_cm = max(size_cm) / 2.0                          # cm per normalised unit
    voxel_cm = grid_step(xyz) * unit_cm
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    center = (lo + hi) / 2.0                              # bounding-box center
    com = (xyz * density[:, None]).sum(axis=0) / density.sum()
    return {
        "mass_kg": float(density.sum() * voxel_cm ** 3 * G_TO_KG),
        "com_m": tuple(float(v) for v in (com - center) * unit_cm * CM_TO_M),
        "centroid_m": tuple(
            float(v) for v in (xyz.mean(axis=0) - center) * unit_cm * CM_TO_M),
        # Cell centers span hi - lo; the cells themselves reach half a cell
        # further on each side, hence the + one cell.
        "extent_m": tuple(float(v) for v in ((hi - lo) * unit_cm + voxel_cm) * CM_TO_M),
        "voxel_m": float(voxel_cm * CM_TO_M),
    }


def size_mismatch(extent_m, size_cm, voxel_m, tolerance=0.25):
    """Check the density grid's shape against the size in metadata.json.

    Returns "" when they agree, else a short description of the disagreement.

    Why this exists: real size comes from metadata.json, shape comes from the
    point cloud, & we join them by assuming the longest side maps to -1..1.
    For about 4% of the released objects the two do not describe the same box
    (for example a bottle listed as 5.7 x 19.9 x 5.7 cm whose grid is 20 x 2 x
    20 cm). For those, lengths in meters cannot be trusted, so mass & center of
    mass cannot either. An axis passes if grid & listed size differ by under
    `tolerance` (25%) or by under two grid cells; the second allowance is for
    thin objects, where a 4 mm blade is only two or three cells thick.
    """
    bad = []
    for axis, extent, size in zip("xyz", extent_m, size_cm):
        size_m = size * CM_TO_M
        if abs(extent - size_m) > max(tolerance * size_m, 2 * voxel_m):
            bad.append(f"{axis}: grid {extent * 100:.1f} cm vs listed {size:.1f} cm")
    return "; ".join(bad)


def load_metadata(root=DEFAULT_DIR):
    """metadata.json -> {object id: {"category": str, "size": [x, y, z] cm}}."""
    with open(os.path.join(root, "metadata.json"), encoding="utf-8") as f:
        return json.load(f)


def load(root=DEFAULT_DIR, ids=None, include_inconsistent=False):
    """Answer-key records for every object whose point cloud is on disk.

    ids limits the objects (default: all in metadata.json). Objects without a
    downloaded dense_pc.ply are skipped, so this works on a partial download.

    Objects whose grid does not match their listed size (see `size_mismatch`)
    are left out unless include_inconsistent=True; when included, the problem
    is described in info["size_mismatch"]. Leaving them out is the default
    because an answer key with a wrong length scale is worse than none.
    """
    meta = load_metadata(root)
    records = []
    for oid in (ids if ids is not None else sorted(meta, key=int)):
        folder = os.path.join("dataset", str(oid))
        ply = os.path.join(root, folder, "dense_pc.ply")
        if not os.path.exists(ply):
            continue
        size_cm = meta[str(oid)]["size"]
        points, names = read_ply_points(ply)
        if names != ["x", "y", "z", "intensity"]:
            raise ValueError(f"{ply}: unexpected columns {names}")
        mp = mass_properties(points, size_cm)
        mismatch = size_mismatch(mp["extent_m"], size_cm, mp["voxel_m"])
        if mismatch and not include_inconsistent:
            continue
        values = {"mass": mp["mass_kg"]}
        how = {"mass": _HOW_MASS}
        for axis, com, cen, size in zip("xyz", mp["com_m"], mp["centroid_m"], size_cm):
            values[f"com_{axis}"] = com
            values[f"centroid_{axis}_m"] = cen
            values[f"size_{axis}_m"] = size * CM_TO_M
            how[f"com_{axis}"] = _HOW_COM
            how[f"centroid_{axis}_m"] = "derived: mean position of the filled grid cells"
            how[f"size_{axis}_m"] = _HOW_SIZE
        records.append(AnswerKey(
            dataset="xden1k", object_id=str(oid), label=meta[str(oid)]["category"],
            values=values, how=how,
            info={"frame": "dataset mesh axes, origin at bounding-box center",
                  "grid_cell_m": f"{mp['voxel_m']:.6f}",
                  "size_mismatch": mismatch,
                  # Densities above ~8 g/cm^3 (steel) are a sign that the
                  # attenuation-to-density constant does not fit this object.
                  "max_density_kg_m3": f"{float(points[:, 3].max()) * 1000:.0f}",
                  "licence": "CC BY 4.0"},
            files={"image": os.path.join(folder, "ori_image.jpg"),
                   "mesh": os.path.join(folder, "mesh.glb"),
                   "density_points": os.path.join(folder, "dense_pc.ply")}))
    return records


def download_points(root=DEFAULT_DIR, limit=None, max_mb=20):
    """Fetch metadata.json & each object's dense_pc.ply (0.7 MB on average).

    One file at a time, skipping files already present, so it can be stopped &
    restarted. The 14.5 GB of meshes are never touched.
    """
    download(f"{BASE_URL}/metadata.json", os.path.join(root, "metadata.json"), max_mb=5)
    ids = sorted(load_metadata(root), key=int)[:limit]
    for n, oid in enumerate(ids, 1):
        rel = f"dataset/{oid}/dense_pc.ply"
        download(f"{BASE_URL}/{rel}", os.path.join(root, rel), max_mb=max_mb)
        if n % 50 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} point clouds present", flush=True)


def format_report(records):
    """Human-readable summary: how far centers of mass sit from the center."""
    if not records:
        return "no XDen-1K objects found; run with --download first"
    com = np.array([[r.values[f"com_{a}"] for a in "xyz"] for r in records])
    cen = np.array([[r.values[f"centroid_{a}_m"] for a in "xyz"] for r in records])
    size = np.array([[r.values[f"size_{a}_m"] for a in "xyz"] for r in records])
    mass = np.array([r.values["mass"] for r in records])
    # Offsets as a fraction of the object's size along the same axis, so a
    # 30 cm pan & a 5 cm toy can be compared.
    rel_box = np.abs(com / size).max(axis=1)
    rel_density = np.abs((com - cen) / size).max(axis=1)
    pcts = [5, 25, 50, 75, 95]

    def line(label, v, scale=1.0):
        return f"  {label:46s}" + " ".join(f"{x * scale:9.3f}" for x in np.percentile(v, pcts))

    return "\n".join([
        f"XDen-1K: {len(records)} objects, {len({r.label for r in records})} categories",
        "all values are DERIVED from X-ray reconstructions (see module docstring)",
        "  " + " " * 46 + " ".join(f"{'p' + str(p):>9s}" for p in pcts),
        line("derived mass (kg)", mass),
        line("|com - box center|, largest axis (cm)", np.abs(com).max(axis=1), 100),
        line("  same, as a fraction of that side", rel_box),
        line("|com - shape centroid|, largest axis (cm)", np.abs(com - cen).max(axis=1), 100),
        line("  same, as a fraction of that side", rel_density),
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--download", action="store_true",
                    help="fetch metadata.json & the density point clouds first")
    ap.add_argument("--limit", type=int, default=None,
                    help="with --download: only the first N objects")
    a = ap.parse_args()
    if a.download:
        download_points(a.dir, a.limit)
    everything = load(a.dir, include_inconsistent=True)
    consistent = [r for r in everything if not r.info["size_mismatch"]]
    print(f"{len(everything)} objects on disk; {len(everything) - len(consistent)} left out "
          "because their grid does not match their listed size")
    print(format_report(consistent))
