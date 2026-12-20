"""Check mesh volume, & compare box inertia with real-shape inertia, on HILO
(tracker item B23).

HILO (Zenodo record 15263380, CC BY 4.0) has about 250 scanned household
objects with a weighed mass, a bounding box & a volume. For each object this
reads the 10,000-vertex "simplified" scan (millimeters) & reports:

  1. Volume from our mesh code against the volume the dataset lists. The
     dataset's number was itself computed from a scan (most likely the full
     1.2-million-vertex one), so this checks our arithmetic & mesh reader on
     real scans; it is not a comparison with a measured volume.
  2. Bounding box from the mesh against the listed length, width & height.
  3. How much inertia changes when the real shape replaces a uniform box of
     the same mass & bounding box, & how far the shape's centroid sits from
     the box center. Both sides assume uniform density, so this shows what
     the SHAPE buys; it says nothing about whether uniform density is right.
     Nothing here is a measured inertia.

Rules fixed before the run: every object with a mesh on disk & a row in the
metadata is included; none are dropped for looking odd.

Run:  uv run python -m physest.geometry.hilo_check --root data/hilo --download
      (--download fetches objects_metadata.csv & simplified/<ID>_simplified.obj)
"""

import argparse
import csv
import json
import os

import numpy as np

from physest.geometry.mass_properties import box_inertia, mass_properties
from physest.geometry.mesh_io import read_mesh

MM = 0.001
ZIP_URL = "https://zenodo.org/api/records/15263380/files/HILO_Dataset.zip/content"


def download(root):
    """Fetch the metadata table & the 253 simplified meshes (87 MB) out of
    the 39.5 GB zip, by asking the server for just those byte ranges."""
    from physest.datasets.remote import fetch_zip_members, open_remote_zip
    archive, _ = open_remote_zip(ZIP_URL)
    wanted = {}
    for name in archive.namelist():
        if name.endswith("objects_metadata.csv"):
            wanted[name] = "objects_metadata.csv"
        elif "/simplified/" in name and name.endswith(".obj"):
            wanted[name] = "simplified/" + name.rsplit("/", 1)[1]
    fetch_zip_members(ZIP_URL, wanted, root, max_member_mb=50)
    return len(wanted)


def load_rows(root):
    """objects_metadata.csv -> list of dicts with plain keys & SI units."""
    rows = []
    with open(os.path.join(root, "objects_metadata.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "id": row["ID#"].strip(), "label": row["Description"].strip(),
                    "kind": row["Hi-Lo Class"].strip(),
                    "mass_kg": float(row["Mass (g)"]) / 1000.0,
                    "listed_size_m": [float(row[k]) * MM for k in
                                      ("Length (X, mm)", "Width (Y, mm)", "Height (Z, mm)")],
                    "listed_volume_m3": float(row["Volume (mm³)"]) * MM**3,
                })
            except (ValueError, KeyError):
                continue  # a row with a blank or unreadable number
    return rows


def object_result(row, mesh_path):
    """One object's numbers. See the module docstring for what each means."""
    vertices, faces = read_mesh(mesh_path)
    props = mass_properties(vertices, faces, mass=row["mass_kg"], scale=MM)
    shape = np.diag(props.inertia)
    box = box_inertia(row["mass_kg"], props.bbox_size)
    return {
        "id": row["id"], "label": row["label"], "kind": row["kind"],
        "method": props.method,
        "volume_ratio": props.volume / row["listed_volume_m3"],
        # Sorted, because some listed boxes name the sides in another order.
        "size_ratio": (np.sort(props.bbox_size) / np.sort(row["listed_size_m"])).tolist(),
        "fill": props.volume / float(np.prod(props.bbox_size)),
        "box_over_shape": (box / shape).tolist(),
        "principal_box_over_shape": (np.sort(box) / props.principal_moments).tolist(),
        "centroid_offset_fraction": (np.abs(props.com_offset) / props.bbox_size).tolist(),
        "centroid_distance_fraction": float(np.linalg.norm(props.com_offset)
                                            / props.bbox_size.max()),
    }


def run(root):
    rows = load_rows(root)
    results, missing = [], []
    for row in rows:
        path = os.path.join(root, "simplified", f"{row['id']}_simplified.obj")
        if os.path.exists(path):
            results.append(object_result(row, path))
        else:
            missing.append(row["id"])
    return results, missing


def _quantiles(values):
    q = np.quantile(np.asarray(values, dtype=np.float64), [0.05, 0.25, 0.5, 0.75, 0.95])
    return [float(v) for v in q]


def summarise(results):
    """The headline numbers over all objects."""
    volume = np.array([r["volume_ratio"] for r in results])
    ratio = np.array([r["box_over_shape"] for r in results])
    return {
        "objects": len(results),
        "methods": {m: sum(r["method"] == m for r in results)
                    for m in ("mesh", "voxel", "bounding_box")},
        "volume_ratio_quantiles": _quantiles(volume),
        "volume_within_1pct": float((np.abs(volume - 1) <= 0.01).mean()),
        "volume_within_5pct": float((np.abs(volume - 1) <= 0.05).mean()),
        "size_ratio_quantiles": _quantiles([r["size_ratio"] for r in results]),
        "fill_quantiles": _quantiles([r["fill"] for r in results]),
        "box_over_shape_quantiles": _quantiles(ratio),
        "box_over_shape_worst_axis_quantiles": _quantiles(ratio.max(axis=1)),
        "box_overestimates_share": float((ratio > 1).mean()),
        "box_off_by_over_25pct_share": float((np.abs(ratio - 1) > 0.25).mean()),
        "box_off_by_over_100pct_share": float((ratio > 2).mean()),
        "centroid_distance_quantiles": _quantiles(
            [r["centroid_distance_fraction"] for r in results]),
        "centroid_over_5pct_share": float(np.mean(
            [r["centroid_distance_fraction"] > 0.05 for r in results])),
    }


def format_report(summary, missing):
    s = summary
    q = "5th / 25th / median / 75th / 95th percentile"

    def five(values, fmt="{:.2f}"):
        return " / ".join(fmt.format(v) for v in values)

    return "\n".join([
        f"HILO, {s['objects']} objects ({len(missing)} rows had no mesh on disk). "
        f"Method used: {s['methods']}.",
        "",
        f"| quantity | {q} |", "|---|---|",
        f"| mesh volume / listed volume | {five(s['volume_ratio_quantiles'], '{:.3f}')} |",
        f"| mesh bounding box / listed size, per side | "
        f"{five(s['size_ratio_quantiles'], '{:.3f}')} |",
        f"| share of the bounding box the object fills | {five(s['fill_quantiles'])} |",
        f"| uniform-box inertia / real-shape inertia, per axis | "
        f"{five(s['box_over_shape_quantiles'])} |",
        f"| same, each object's worst axis | "
        f"{five(s['box_over_shape_worst_axis_quantiles'])} |",
        f"| shape centroid to box center, as a share of the longest side | "
        f"{five(s['centroid_distance_quantiles'], '{:.3f}')} |",
        "",
        f"Volume within 1% of listed: {100 * s['volume_within_1pct']:.0f}% of objects; "
        f"within 5%: {100 * s['volume_within_5pct']:.0f}%.",
        f"Box inertia is too high on {100 * s['box_overestimates_share']:.0f}% of axes, "
        f"off by more than 25% on {100 * s['box_off_by_over_25pct_share']:.0f}%, & more "
        f"than double on {100 * s['box_off_by_over_100pct_share']:.0f}%.",
        f"Shape centroid more than 5% of the longest side from the box center: "
        f"{100 * s['centroid_over_5pct_share']:.0f}% of objects.",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="data/hilo")
    parser.add_argument("--out", default="data/b23/hilo_results.json")
    parser.add_argument("--download", action="store_true",
                        help="fetch the metadata & simplified meshes first (87 MB)")
    args = parser.parse_args()
    if args.download:
        print(f"fetched {download(args.root)} files into {args.root}")
    results, missing = run(args.root)
    summary = summarise(results)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "missing": missing, "objects": results}, f, indent=1)
    print(format_report(summary, missing))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
