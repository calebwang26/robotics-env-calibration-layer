"""Check shape-based center of mass & inertia against XDen-1K (tracker item B23).

XDen-1K gives, for 828 usable real objects, a 3D grid of density
reconstructed from two X-rays. From it comes an X-RAY-DERIVED center of mass
& inertia: derived from a reconstruction, never measured on a balance or a
pendulum. Every table this file prints says so.

THE RULES BELOW WERE WRITTEN BEFORE ANY REPORT-HALF OBJECT WAS SCORED.

Split
    Each object goes to the "fit" half or the "report" half by a hash of its
    id (`split_of`). Everything that is chosen or tuned (the spread numbers
    in `spread.py`, & the form of the spread model) uses the fit half only.
    All reported scores come from the report half, scored once.

What is predicted, from shape alone
    "box center"   the center of the bounding box: today's default.
    "shape"        the centroid of the uniform-density solid a surface scan
                   would suggest: the filled grid cells plus any sealed
                   hollow space (`density_grid.uniform_solid`). This is the
                   B23 prediction.
    "material"     the centroid of the filled cells only. It knows where the
                   sealed hollows are, which a surface scan cannot, so it is
                   shown for reference, not as something we could ship.
    For a random sample of report-half objects the dataset's own scan mesh
    is also downloaded & run through `mass_properties` ("mesh"), to confirm
    that the grid-based "shape" row stands in fairly for a real scan mesh.

Scores
    Center of mass: per-axis error divided by the object's size along that
    axis, & 3D distance divided by the longest side. Median, mean & 90th
    percentile, overall & per category (categories with at least
    MIN_CATEGORY report-half objects; the rest pooled as "other").
    Coverage: share of per-axis errors within 1 & within 2 predicted std
    (a well-sized Gaussian gives 68% & 95%).
    Inertia (Ixx, Iyy, Izz about the center of mass, along the grid's axes):
    predicted / X-ray-derived, given the X-ray-derived mass, for "shape" &
    for a uniform box filling the bounding box. Median absolute percentage
    error, & coverage of the predicted std.

Second pass, added AFTER the first scoring (see RESULTS.md, B23)
    The first scoring used a spread fitted on the grid-based "shape"
    prediction. It covered the grid-based report rows as intended but was
    too narrow for the real scan meshes. So scan meshes for a fixed random
    sample of FIT-half objects (FIT_MESH_SAMPLE) were fetched as well, the
    spread was refitted on those (`fit_mesh_spread`), & coverage on the
    report half was computed a second time with the refitted numbers. The
    refit used fit-half objects only, but the decision to refit was made
    after seeing report-half coverage. Both passes are reported.

Kept in, & flagged
    Objects whose cells nearly all share one density (SINGLE_DENSITY_SHARE)
    are uniform by construction of the dataset's reconstruction, so "shape"
    is nearly right for free. Scores are given with & without them.

Left out
    The 54 objects the loader already drops for a size mismatch.

Run:  uv run python -m physest.geometry.xden_check --root <xden1k folder>
"""

import argparse
import hashlib
import json
import os

import numpy as np

from physest.datasets import xden1k
from physest.geometry import spread
from physest.geometry.density_grid import cell_properties, uniform_solid
from physest.geometry.mass_properties import mass_properties
from physest.geometry.mesh_io import read_mesh

MIN_CATEGORY = 8
SINGLE_DENSITY_SHARE = 0.99
MESH_SAMPLE = 150            # report-half objects whose scan mesh is fetched
FIT_MESH_SAMPLE = 140        # fit-half objects whose scan mesh is fetched (second pass)
MESH_SAMPLE_SEED = 23
G_CM3_TO_KG_M3 = 1000.0


def split_of(object_id):
    """ "fit" or "report", fixed by a hash of the id so it never changes."""
    digest = hashlib.sha256(f"xden1k:{object_id}".encode()).hexdigest()
    return "fit" if int(digest, 16) % 2 == 0 else "report"


def box_inertia_diag(mass, size):
    sx, sy, sz = size
    return mass / 12.0 * np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])


def object_record(object_id, category, points, size_cm):
    """Everything the check needs about one object, in SI units.

    Positions are relative to the center of the cells' bounding box, in the
    dataset's own axes.
    """
    xyz = points[:, :3].astype(np.float64)
    density = points[:, 3].astype(np.float64) * G_CM3_TO_KG_M3
    unit_m = max(size_cm) / 2.0 / 100.0            # meters per normalised unit
    step = xden1k.grid_step(xyz) * unit_m
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    center_norm = (lo + hi) / 2.0
    xyz = (xyz - center_norm) * unit_m
    size = (hi - lo) * unit_m + step               # cells reach half a cell past their centers

    mass, com, inertia = cell_properties(xyz, density * step**3, step)
    _, material_centroid, material_inertia = cell_properties(xyz, 1.0, step)
    centers, volumes, edges, hollow_share = uniform_solid(xyz, step)
    volume, shape_centroid, shape_inertia = cell_properties(centers, volumes, edges)

    _, counts = np.unique(np.round(density, 3), return_counts=True)
    return {
        "id": str(object_id), "category": category, "split": split_of(object_id),
        "size_m": size.tolist(), "cell_m": step, "cells": int(len(xyz)),
        # to place the dataset's mesh in the same frame: meters per file unit,
        # & where the cells' bounding-box center sits in file units
        "unit_m": unit_m, "center_norm": center_norm.tolist(),
        "mass_kg": mass,
        "single_density": bool(counts.max() / len(density) >= SINGLE_DENSITY_SHARE),
        "max_density_kg_m3": float(density.max()),
        "hollow_share": hollow_share,
        "volume_m3": volume,
        # centers, relative to the bounding-box center (so "box center" is 0)
        "com_xray": com.tolist(),
        "com_shape": shape_centroid.tolist(),
        "com_material": material_centroid.tolist(),
        # inertia about each one's own center, for the X-ray-derived mass
        "inertia_xray": np.diag(inertia).tolist(),
        "inertia_shape": (np.diag(shape_inertia) * mass / volume).tolist(),
        "inertia_material": (np.diag(material_inertia) * mass / len(xyz)).tolist(),
        "inertia_box": box_inertia_diag(mass, size).tolist(),
    }


def build_records(root, cache=None):
    """One record per usable object. Cached as JSON because it takes a minute."""
    if cache and os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    meta = xden1k.load_metadata(root)
    usable = {r.object_id for r in xden1k.load(root)}
    records = []
    for oid in sorted(usable, key=int):
        points, _ = xden1k.read_ply_points(os.path.join(root, "dataset", oid, "dense_pc.ply"))
        records.append(object_record(oid, meta[oid]["category"], points, meta[oid]["size"]))
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(records, f)
    return records


def mesh_sample(records, split="report", count=MESH_SAMPLE, seed=MESH_SAMPLE_SEED):
    """The ids whose scan mesh is fetched: a fixed random draw from one half."""
    ids = sorted((r["id"] for r in records if r["split"] == split), key=int)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=min(count, len(ids)), replace=False).tolist(), key=int)


def download_meshes(ids, mesh_root, max_mb=64):
    """Fetch dataset/<id>/mesh.glb for each id (about 16 MB each). Skips files
    already on disk. Returns the megabytes downloaded."""
    from physest.datasets.remote import download
    fetched = 0.0
    for oid in ids:
        path = os.path.join(mesh_root, str(oid), "mesh.glb")
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        download(f"{xden1k.BASE_URL}/dataset/{oid}/mesh.glb", path, max_mb=max_mb)
        fetched += os.path.getsize(path) / 1e6
    return fetched


# --- fitting the spread (fit half only) --------------------------------------

def _arrays(records, *names):
    return [np.array([r[n] for r in records], dtype=np.float64) for n in names]


def _longest_mask(size):
    return size >= spread.LONGEST_TOLERANCE * size.max(axis=1, keepdims=True)


def fit_spread(records):
    """The numbers that go into `spread.py`, from the fit half only.

    Each is a root-mean-square error of the "shape" prediction: center of
    mass as a fraction of the side (longest side & other sides apart), &
    inertia as the log of predicted / X-ray-derived.
    """
    fit = [r for r in records if r["split"] == "fit"]
    size, truth, shape, i_true, i_shape = _arrays(
        fit, "size_m", "com_xray", "com_shape", "inertia_xray", "inertia_shape")
    rel = (shape - truth) / size
    longest = _longest_mask(size)
    return {
        "objects": len(fit),
        "com_std_fraction_longest": float(np.sqrt(np.mean(rel[longest] ** 2))),
        "com_std_fraction_other": float(np.sqrt(np.mean(rel[~longest] ** 2))),
        "com_std_fraction_one_number": float(np.sqrt(np.mean(rel ** 2))),
        "inertia_rel_std": float(np.sqrt(np.mean(np.log(i_shape / i_true) ** 2))),
    }


# --- scoring (report half) ---------------------------------------------------

def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(values)), "mean": float(values.mean()),
            "p90": float(np.quantile(values, 0.9))}


def com_scores(size, truth, predicted, std=None):
    """Center-of-mass error of one predictor over a set of objects.

    per_axis: |error| / side along that axis. distance: 3D error / longest
    side. With std (same shape as predicted): coverage at 1 & 2 std.
    """
    error = predicted - truth
    out = {"objects": int(len(size)),
           "per_axis": _summary(np.abs(error) / size),
           "distance": _summary(np.linalg.norm(error, axis=1) / size.max(axis=1)),
           "distance_mm": _summary(np.linalg.norm(error, axis=1) * 1000)}
    if std is not None:
        z = np.abs(error) / std
        out["within_1_std"] = float((z <= 1).mean())
        out["within_2_std"] = float((z <= 2).mean())
    return out


def inertia_scores(truth, predicted, rel_std=None):
    """Inertia error: predicted / X-ray-derived over all objects & 3 axes."""
    ratio = predicted / truth
    out = {"median_ratio": float(np.median(ratio)),
           "abs_pct_error": _summary(np.abs(ratio - 1) * 100)}
    if rel_std is not None:
        z = np.abs(predicted - truth) / (rel_std * predicted)
        out["within_1_std"] = float((z <= 1).mean())
        out["within_2_std"] = float((z <= 2).mean())
    return out


def shape_std(size):
    """The std `estimate.shape_estimates` would attach, per object & axis."""
    return np.where(_longest_mask(size), spread.COM_STD_FRACTION_LONGEST,
                    spread.COM_STD_FRACTION_OTHER) * size


def score_set(records):
    """All scores for one set of objects (grid-based predictors)."""
    size, truth, shape, material, i_true, i_shape, i_box = _arrays(
        records, "size_m", "com_xray", "com_shape", "com_material",
        "inertia_xray", "inertia_shape", "inertia_box")
    return {
        "com": {
            # Today's default: mean at the box center, std 0.144 x side.
            "box center": com_scores(size, truth, np.zeros_like(truth), 0.144 * size),
            "shape": com_scores(size, truth, shape, shape_std(size)),
            "material": com_scores(size, truth, material),
        },
        "inertia": {
            "uniform box": inertia_scores(i_true, i_box),
            "shape": inertia_scores(i_true, i_shape, spread.INERTIA_REL_STD),
        },
    }


def mesh_record(record, mesh_path):
    """Run one object's real scan mesh through `mass_properties`, placed in
    the same frame as the grid record. Returns a dict, or raises."""
    # up="z" = as stored: the density points use the .glb file's own axes.
    vertices, faces = read_mesh(mesh_path, up="z")
    vertices = (vertices - np.array(record["center_norm"])) * record["unit_m"]
    props = mass_properties(vertices, faces, mass=record["mass_kg"])
    grid_size = np.array(record["size_m"])
    # Same test the loader uses to drop objects whose files disagree on size.
    gap = np.abs(props.bbox_size - grid_size)
    mismatch = bool(np.any((gap > 0.25 * grid_size) & (gap > 2 * record["cell_m"])))
    return {"id": record["id"], "method": props.method, "note": props.note,
            "size_mismatch": mismatch, "mesh_size_m": props.bbox_size.tolist(),
            "com_mesh": props.center_of_mass.tolist(),
            "com_mesh_box": props.bbox_center.tolist(),
            "volume_m3": props.volume,
            "inertia_mesh": np.diag(props.inertia).tolist()}


def mesh_rows(records, mesh_root, ids, cache=None):
    """`mesh_record` for each id whose mesh is on disk.

    Returns (rows, ids with no mesh on disk, list of {id, error}). With a
    cache file, rows computed earlier are reused (a mesh takes a second or
    two, & there are a few hundred).
    """
    by_id = {r["id"]: r for r in records}
    known = {}
    if cache and os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            known = json.load(f)
    rows, missing, failed = [], [], []
    for oid in ids:
        path = os.path.join(mesh_root, oid, "mesh.glb")
        if oid in known:
            rows.append(known[oid])
        elif not os.path.exists(path):
            missing.append(oid)
        else:
            try:
                known[oid] = mesh_record(by_id[oid], path)
                rows.append(known[oid])
            except Exception as error:  # an unreadable mesh is a result, not a crash
                failed.append({"id": oid, "error": f"{type(error).__name__}: {error}"})
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(known, f)
    return rows, missing, failed


def fit_mesh_spread(records, mesh_root, cache=None):
    """The same three numbers as `fit_spread`, but for the prediction made
    from real scan meshes of FIT-half objects. These are the ones shipped in
    `spread.py`, because a scan mesh is what the real pipeline starts from.
    Returns None if no fit-half mesh is on disk.
    """
    ids = mesh_sample(records, split="fit", count=FIT_MESH_SAMPLE)
    rows, missing, failed = mesh_rows(records, mesh_root, ids, cache)
    kept = [m for m in rows if not m["size_mismatch"]]
    if not kept:
        return None
    by_id = {r["id"]: r for r in records}
    assert all(by_id[m["id"]]["split"] == "fit" for m in kept)
    truth, i_true = _arrays([by_id[m["id"]] for m in kept], "com_xray", "inertia_xray")
    size, com, i_mesh = _arrays(kept, "mesh_size_m", "com_mesh", "inertia_mesh")
    rel = (com - truth) / size
    longest = _longest_mask(size)
    return {
        "objects": len(kept), "sampled": len(ids), "missing": len(missing),
        "unreadable": len(failed), "size_mismatch": len(rows) - len(kept),
        "com_std_fraction_longest": float(np.sqrt(np.mean(rel[longest] ** 2))),
        "com_std_fraction_other": float(np.sqrt(np.mean(rel[~longest] ** 2))),
        "inertia_rel_std": float(np.sqrt(np.mean(np.log(i_mesh / i_true) ** 2))),
    }


def score_meshes(records, mesh_root, ids, cache=None):
    """Scores for the objects whose mesh is on disk, mesh & grid side by side."""
    by_id = {r["id"]: r for r in records}
    rows, missing, failed = mesh_rows(records, mesh_root, ids, cache)
    kept = [m for m in rows if not m["size_mismatch"]]
    out = {"sampled": len(ids), "missing": missing, "failed": failed,
           "size_mismatch": [m["id"] for m in rows if m["size_mismatch"]],
           "scored": len(kept),
           "methods": {k: sum(m["method"] == k for m in kept)
                       for k in ("mesh", "voxel", "bounding_box")},
           "rows": rows}
    if kept:
        grid = [by_id[m["id"]] for m in kept]
        size, truth, shape, i_true, i_shape = _arrays(
            grid, "size_m", "com_xray", "com_shape", "inertia_xray", "inertia_shape")
        mesh_size, com_mesh, mesh_box, i_mesh = _arrays(
            kept, "mesh_size_m", "com_mesh", "com_mesh_box", "inertia_mesh")
        out["com"] = {
            "mesh box center": com_scores(mesh_size, truth, mesh_box),
            "mesh": com_scores(mesh_size, truth, com_mesh, shape_std(mesh_size)),
            "shape (grid), same objects": com_scores(size, truth, shape, shape_std(size)),
        }
        out["mesh_vs_grid_shape"] = _summary(
            np.linalg.norm(com_mesh - shape, axis=1) / size.max(axis=1))
        out["inertia"] = {
            "mesh": inertia_scores(i_true, i_mesh, spread.INERTIA_REL_STD),
            "shape (grid), same objects": inertia_scores(i_true, i_shape,
                                                         spread.INERTIA_REL_STD),
        }
    return out


def score(records, mesh_root=None, mesh_cache=None):
    """Every reported number, from the report half only."""
    report = [r for r in records if r["split"] == "report"]
    counts = {}
    for r in report:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    big = sorted(c for c, n in counts.items() if n >= MIN_CATEGORY)
    out = {
        "objects": len(report),
        "all": score_set(report),
        "varied density only": score_set([r for r in report if not r["single_density"]]),
        "single density only": score_set([r for r in report if r["single_density"]]),
        "by_category": {c: score_set([r for r in report if r["category"] == c]) for c in big},
    }
    rest = [r for r in report if r["category"] not in big]
    if rest:
        out["by_category"]["other"] = score_set(rest)
    if mesh_root:
        out["meshes"] = score_meshes(records, mesh_root, mesh_sample(records), mesh_cache)
    return out


# --- printing ----------------------------------------------------------------

TRUTH = "X-ray-derived, not measured"


def _pct(x):
    return f"{100 * x:.1f}%"


def _com_row(name, s):
    cover = (f"{_pct(s['within_1_std'])} | {_pct(s['within_2_std'])}"
             if "within_1_std" in s else "- | -")
    return (f"| {name} | {s['objects']} | {_pct(s['distance']['median'])} | "
            f"{_pct(s['distance']['mean'])} | {_pct(s['distance']['p90'])} | "
            f"{s['distance_mm']['median']:.1f} | {_pct(s['per_axis']['median'])} | "
            f"{_pct(s['per_axis']['mean'])} | {cover} |")


COM_HEADER = (
    "| predictor | objects | 3D error / longest side: median | mean | 90th pct | "
    "median, mm | per-axis error / side: median | mean | within 1 std | within 2 std |\n"
    "|---|---|---|---|---|---|---|---|---|---|")


def _inertia_row(name, s):
    cover = (f"{_pct(s['within_1_std'])} | {_pct(s['within_2_std'])}"
             if "within_1_std" in s else "- | -")
    e = s["abs_pct_error"]
    return (f"| {name} | {s['median_ratio']:.2f} | {e['median']:.1f}% | {e['mean']:.1f}% | "
            f"{e['p90']:.1f}% | {cover} |")


INERTIA_HEADER = (
    "| predictor | median predicted / truth | abs error: median | mean | 90th pct | "
    "within 1 std | within 2 std |\n|---|---|---|---|---|---|---|")


def format_report(fitted, results):
    """Markdown tables. Every table's caption names the truth as X-ray-derived."""
    lines = ["Spread, fitted on the fit half only. Shipped in spread.py: center of mass "
             f"{spread.COM_STD_FRACTION_LONGEST} of the longest side & "
             f"{spread.COM_STD_FRACTION_OTHER} of the other sides; inertia "
             f"{spread.INERTIA_REL_STD} of its value.", "",
             "| fitted on | objects | center of mass, longest side | other sides | "
             "inertia, relative |", "|---|---|---|---|---|"]
    for name, f in (("grid-based 'shape'", fitted.get("grid")),
                    ("real scan meshes", fitted.get("mesh"))):
        if f:
            lines.append(f"| {name} | {f['objects']} | {f['com_std_fraction_longest']:.4f} | "
                         f"{f['com_std_fraction_other']:.4f} | {f['inertia_rel_std']:.4f} |")
    lines.append("")
    for name in ("all", "varied density only", "single density only"):
        block = results[name]
        n = block["com"]["shape"]["objects"]
        lines += [f"Center of mass, report half, {name} ({n} objects). Truth: {TRUTH}.",
                  "", COM_HEADER]
        lines += [_com_row(k, v) for k, v in block["com"].items()]
        lines += ["", f"Inertia given the X-ray-derived mass, report half, {name} "
                      f"({n} objects x 3 axes). Truth: {TRUTH}.", "", INERTIA_HEADER]
        lines += [_inertia_row(k, v) for k, v in block["inertia"].items()] + [""]
    lines += [f"Center of mass by category, report half (categories with at least "
              f"{MIN_CATEGORY} objects). 3D error / longest side. Truth: {TRUTH}.", "",
              "| category | objects | box center: median | mean | shape: median | mean | "
              "shape within 1 std | within 2 std |", "|---|---|---|---|---|---|---|---|"]
    for name, block in results["by_category"].items():
        b, s = block["com"]["box center"], block["com"]["shape"]
        lines.append(f"| {name} | {s['objects']} | {_pct(b['distance']['median'])} | "
                     f"{_pct(b['distance']['mean'])} | {_pct(s['distance']['median'])} | "
                     f"{_pct(s['distance']['mean'])} | {_pct(s['within_1_std'])} | "
                     f"{_pct(s['within_2_std'])} |")
    if "meshes" in results:
        m = results["meshes"]
        lines += ["", f"Real scan meshes: {m['sampled']} sampled, {len(m['missing'])} not "
                      f"downloaded, {len(m['failed'])} unreadable, "
                      f"{len(m['size_mismatch'])} dropped for a size mismatch with the "
                      f"grid, {m['scored']} scored. Method used: {m['methods']}."]
        if m["scored"]:
            g = m["mesh_vs_grid_shape"]
            lines += [f"Mesh centroid vs grid 'shape' centroid, distance / longest side: "
                      f"median {_pct(g['median'])}, mean {_pct(g['mean'])}, "
                      f"90th pct {_pct(g['p90'])}.", "",
                      f"Center of mass from the scan mesh. Truth: {TRUTH}.", "", COM_HEADER]
            lines += [_com_row(k, v) for k, v in m["com"].items()]
            lines += ["", f"Inertia from the scan mesh, given the X-ray-derived mass. "
                          f"Truth: {TRUTH}.", "", INERTIA_HEADER]
            lines += [_inertia_row(k, v) for k, v in m["inertia"].items()]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=xden1k.DEFAULT_DIR,
                        help="folder with metadata.json & dataset/<id>/dense_pc.ply")
    parser.add_argument("--mesh-root", default="data/xden1k_meshes",
                        help="folder with <id>/mesh.glb for the sampled objects")
    parser.add_argument("--download-meshes", action="store_true",
                        help=f"fetch the {MESH_SAMPLE} + {FIT_MESH_SAMPLE} sampled meshes "
                             f"(about 4.6 GB)")
    parser.add_argument("--cache", default="data/b23/xden_records.json")
    parser.add_argument("--mesh-cache", default="data/b23/xden_mesh_rows.json")
    parser.add_argument("--out", default="data/b23/xden_results.json")
    parser.add_argument("--fit-only", action="store_true",
                        help="print the fitted spread & stop, without scoring")
    args = parser.parse_args()

    records = build_records(args.root, args.cache)
    if args.download_meshes:
        ids = mesh_sample(records) + mesh_sample(records, "fit", FIT_MESH_SAMPLE)
        print(f"downloaded {download_meshes(ids, args.mesh_root):.0f} MB")
    have_meshes = os.path.isdir(args.mesh_root)
    fitted = {"grid": fit_spread(records),
              "mesh": (fit_mesh_spread(records, args.mesh_root, args.mesh_cache)
                       if have_meshes else None)}
    if args.fit_only:
        print(json.dumps(fitted, indent=2))
        return
    results = score(records, args.mesh_root if have_meshes else None, args.mesh_cache)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"fitted": fitted, "results": results}, f, indent=1)
    print(format_report(fitted, results))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
