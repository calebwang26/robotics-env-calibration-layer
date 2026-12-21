"""Part A's editor on scanned shapes (tracker item C12).

The C6 editor (payoff/editor.py, checkpoints/c6_editor_300k.pt) was trained in C6's
box world. This trains the same model in the scan-aware planning world
(payoff/scan_world.py), on scanned meshes that are neither Benchmark v1's 14 test
objects nor C6's 18. Rules: docs/c12_rules.md.

Training shapes (`shapes`, written once to data/c12/shapes.json):
    YCB      the meshes Benchmark v1 downloaded & excluded by its rules 8 & 9
             (banana, skillet lid, spoon, knife, adjustable wrench, hammer,
             medium clamp), from data/bench_v1/meshes
    GSO      Google Scanned Objects (Google Research, CC-BY 4.0) from Gazebo Fuel:
             categories GSO_CATEGORIES, sorted by name, every GSO_EVERY-th
    Each is posed as Benchmark v1 poses a scan (bench_v1.pose_scan) & kept only if
    it is closed (positive volume), its longest side is at most MAX_SIDE & it rests
    untouched in the planner's scan world (bench_v1's rule 9).

A training pair: one shape, stretched (longest side 1.5 to 30 cm on a log scale,
each axis then jittered by up to AXIS_JITTER on a log scale), density 50 to
4,000 kg/m^3 of the closed mesh's volume (mass 3 g to 10 kg), friction 0.1 to
1.2, center of mass at the scan's own (one density) plus up to COM_SPREAD of each
side, within the calibrators' range. First guess, test pushes, recordings &
training as the C6 editor's (payoff/editor.py, eval/run_c6_editor.py). The editor
reads the shape through its context: scan_world.scan_context (8 numbers), the
model's existing `ctx_dim` option, so the model's code is unchanged.

    uv run python -m payoff.scan_editor --shapes          # download & check the shapes
    uv run python -m payoff.scan_editor --time 200        # time generation & training
    uv run python -m payoff.scan_editor --train           # generate & train (long)
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import time
import urllib.error
import urllib.request

import mujoco
import numpy as np

from payoff import bench_v1 as bv
from payoff import editor as ed
from payoff.calibrate import box_paths, plan_pushes
from payoff.scan_world import CTX_DIM, ScanSim, scan_context

DATA = os.path.join("data", "c12")
SHAPES = os.path.join(DATA, "shapes.json")
MESHES = os.path.join(DATA, "meshes")
CHECKPOINT = os.path.join("checkpoints", "c12_scan_editor.pt")
DIMS = {**ed.DIMS, "ctx_dim": CTX_DIM}

YCB_TRAIN = ("011_banana", "028_skillet_lid", "031_spoon", "032_knife", "042_adjustable_wrench",
             "048_hammer", "050_medium_clamp")
GSO_LIST = "https://fuel.gazebosim.org/1.0/GoogleResearch/models?per_page=100&page={page}"
GSO_MESH = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/{name}/1/files/meshes/model.obj"
GSO_CATEGORIES = ("Consumer Goods", "Bottles and Cans and Cups", "Media Cases", "Board Games", None)
GSO_EVERY = 4
MAX_SIDE = 0.35         # m
SIDE_RANGE = (0.015, 0.30)  # m, the stretched shape's longest side
AXIS_JITTER = 0.2       # ln-scale, uniform +-
COM_SPREAD = 0.2        # share of each side, uniform +-, around the scan's own center of mass
DENSITY = (50.0, 4000.0)


# --- the training shapes ------------------------------------------------------------------
def gso_names():
    """The chosen GSO models, by the fixed rule above."""
    models, page = [], 1
    while True:
        req = urllib.request.Request(GSO_LIST.format(page=page), headers=bv.HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                got = json.load(r)
        except urllib.error.HTTPError as e:  # past the last page
            if e.code != 404:
                raise
            break
        if not isinstance(got, list) or not got:
            break
        models += got
        page += 1
    keep = [m["name"] for m in models
            if (m.get("categories") or [None])[0] in GSO_CATEGORIES
            and m.get("license_name") == "Creative Commons Attribution 4.0 International"]
    return sorted(keep)[::GSO_EVERY]


def read_obj(data):
    """Wavefront OBJ text -> triangles [n, 3, 3] (polygons fanned)."""
    verts, tris = [], []
    for line in data.splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return np.array(verts)[np.array(tris)]


def fetch_gso(name, folder=MESHES):
    path = os.path.join(folder, f"gso_{name}.stl")
    if not os.path.exists(path):
        req = urllib.request.Request(GSO_MESH.format(name=name), headers=bv.HEADERS)
        with urllib.request.urlopen(req, timeout=300) as r:
            tris = read_obj(r.read().decode("utf-8", "replace"))
        os.makedirs(folder, exist_ok=True)
        bv.write_stl(path, tris)
    return path


def describe(name, source, raw_path, folder=MESHES):
    """Pose a mesh & work out what the scan world needs (at 1 kg). None if not closed."""
    with open(raw_path, "rb") as f:
        tris, scan_size = bv.pose_scan(bv.read_stl_bytes(f.read()))
    volume, com, second = bv.mass_properties(tris)
    if not volume > 0:
        return None
    posed = os.path.join(folder, f"{name}_posed.stl")
    bv.write_stl(posed, tris)
    return {"name": name, "source": source, "mesh": os.path.abspath(posed), "scan_size": scan_size,
            "volume_m3": volume, "com": [float(x) for x in com], "second": second.tolist(),
            "footprint": bv.hull_2d(tris.reshape(-1, 3)[:, :2]).tolist()}


def stretched(shape, scale, mass):
    """The shape stretched by scale [3] at this mass: an object dict for ScanSim(obj, scale=scale)."""
    s = np.asarray(scale, dtype=float)
    det = float(np.prod(s))
    volume = shape["volume_m3"] * det
    com = s * np.array(shape["com"])
    second = det * (s[:, None] * np.array(shape["second"]) * s[None, :])
    centered = second - volume * np.outer(com, com)
    inertia = (np.trace(centered) * np.eye(3) - centered) * mass / volume
    size = tuple(float(x) for x in s * np.array(shape["scan_size"]))
    return {"scan": shape["name"], "mesh": shape["mesh"], "size": size, "scan_size": size,
            "mass_kg": float(mass), "com": com.tolist(), "inertia": inertia.tolist(),
            "volume_m3": volume, "footprint": (np.array(shape["footprint"]) * s[:2]).tolist()}


def rests(shape):
    """Bench_v1's rule 9 in the planner's scan world, at 0.3 kg & friction 0.5."""
    obj = stretched(shape, (1, 1, 1), 0.3)
    sim = ScanSim(obj)
    try:
        model = sim.model_with({"friction": 0.5, "mass": 0.3, "com_x": obj["com"][0], "com_y": obj["com"][1]})
        data = mujoco.MjData(model)
        data.qpos[7:9] = [100.0, 100.0]
        mujoco.mj_forward(model, data)
        for _ in range(round(bv.REST_SECONDS / model.opt.timestep)):
            mujoco.mj_step(model, data)
        moved, tilt = float(np.linalg.norm(data.qpos[0:2])), float(bv.tilt_of(data.qpos[3:7]))
        return moved <= bv.REST_MOVE and tilt <= bv.REST_TILT and np.isfinite(data.qpos).all(), moved, tilt
    finally:
        sim.close()


def build_shapes(ycb_folder, out=SHAPES):
    """Download, pose & check every candidate; write the kept ones (& why others were dropped)."""
    kept, dropped = [], []
    cands = [(f"ycb_{s}", "YCB", os.path.join(ycb_folder, s + ".stl")) for s in YCB_TRAIN]
    for name in gso_names():
        try:
            cands.append((f"gso_{name}", "GSO (CC-BY 4.0)", fetch_gso(name)))
        except Exception as e:  # noqa: BLE001 - a missing model is dropped & recorded
            dropped.append((f"gso_{name}", f"download failed: {e}"))
    for name, source, path in cands:
        d = describe(name, source, path)
        if d is None:
            dropped.append((name, "not closed"))
        elif max(d["scan_size"]) > MAX_SIDE:
            dropped.append((name, f"longest side {max(d['scan_size']):.2f} m"))
        else:
            ok, moved, tilt = rests(d)
            if ok:
                kept.append(d)
            else:
                dropped.append((name, f"does not rest: {1000 * moved:.1f} mm, {math.degrees(tilt):.1f} deg"))
        print(f"  {name}: {'kept' if kept and kept[-1]['name'] == name else dropped[-1][1]}", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"kept": kept, "dropped": dropped}, f)
    return kept, dropped


def load_shapes(path=SHAPES):
    with open(path) as f:
        return json.load(f)["kept"]


# --- training pairs -------------------------------------------------------------------------
def sample_object(rng, shapes):
    """(shape, scale [3], obj, true theta [4]) of a random stretched shape."""
    shape = shapes[rng.integers(len(shapes))]
    longest = math.exp(rng.uniform(*np.log(SIDE_RANGE)))
    scale = longest / max(shape["scan_size"]) * np.exp(rng.uniform(-AXIS_JITTER, AXIS_JITTER, 3))
    volume = shape["volume_m3"] * float(np.prod(scale))
    density = math.exp(rng.uniform(*np.log(DENSITY)))
    mass = float(np.clip(density * volume, ed.SPACE.mass_low, ed.SPACE.mass_high))
    obj = stretched(shape, scale, mass)
    friction = math.exp(rng.uniform(math.log(ed.SPACE.friction_low), math.log(ed.SPACE.friction_high)))
    own = np.array(obj["com"][:2]) / np.array(obj["scan_size"][:2])
    com = np.clip(own + rng.uniform(-COM_SPREAD, COM_SPREAD, 2), -ed.SPACE.com_limit, ed.SPACE.com_limit)
    return shape, scale, obj, np.array([friction, mass, *com])


def make_pairs(args):
    """Worker: n pairs from their own random stream (as payoff/editor.make_pairs)."""
    split, seed, job, n, shapes_path = args
    shapes = load_shapes(shapes_path)
    rng = np.random.default_rng([ed.SPLITS[split], seed, job, 12])
    keys = ("theta_nom", "theta_real", "size", "context", "obs_nom", "obs_real", "actions",
            "pusher_xy", "force_xy")
    out = {k: [] for k in keys}
    for _ in range(n):
        shape, scale, obj, theta = sample_object(rng, shapes)
        guess = ed.first_guess(rng, theta)
        sim = ScanSim(obj, scale=scale)
        try:
            size = sim.size
            pushes = plan_pushes(sim, ed.as_estimate(guess, size), ed.N_PUSH, rng)
            nominal = ed.close_guess(rng, theta) if rng.uniform() < ed.CLOSE_SHARE else guess
            models = [sim.model_with(ed.to_params(t, size)) for t in (nominal, theta)]
            paths = box_paths(sim, models, pushes)
        finally:
            sim.close()
        for k, v in zip(keys, (nominal, theta, size, sim.editor_context, ed.recording(paths[0]),
                               ed.recording(paths[1]), ed.push_features(pushes), pushes.pusher_xy,
                               pushes.force_xy)):
            out[k].append(v)
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}


def generate(n, seed=0, split="train", workers=7, shapes_path=SHAPES, chunk=ed.CHUNK):
    """Same (n, seed, split, shapes) gives the same pairs on any machine."""
    jobs = [(split, seed, j, chunk, shapes_path) for j in range(math.ceil(n / chunk))]
    workers = min(workers, len(jobs))
    if workers == 1:
        parts = [make_pairs(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(make_pairs, jobs)
    return {k: np.concatenate([p[k] for p in parts])[:n] for k in parts[0]}


TRAIN_KEYS = ("theta_nom", "theta_real", "obs_nom", "obs_real", "actions", "context")


def train_editor(ds, epochs=30, out=CHECKPOINT, verbose=True):
    from editor.model import save_editor
    from editor.train import train
    from envs.noise import training_noise
    model = train({k: ds[k] for k in TRAIN_KEYS}, ed.SPACE, epochs=epochs, verbose=verbose,
                  augment=training_noise, random_pushes=True, dims=DIMS)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save_editor(model, out + ".part")
    os.replace(out + ".part", out)
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shapes", action="store_true", help="download, pose & check the training shapes")
    ap.add_argument("--ycb", default=bv.MESH_DIR, help="folder with Benchmark v1's downloaded YCB meshes")
    ap.add_argument("--time", type=int, help="time generating this many pairs & one training epoch on them")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--n", type=int, default=300_000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args(argv)
    if a.shapes:
        kept, dropped = build_shapes(a.ycb)
        print(f"kept {len(kept)}, dropped {len(dropped)}")
        for name, why in dropped:
            print(f"  dropped {name}: {why}")
        return
    if a.time:
        t0 = time.perf_counter()
        ds = generate(a.time, workers=a.workers, chunk=max(1, math.ceil(a.time / a.workers)))
        gen = time.perf_counter() - t0
        print(f"generated {a.time} pairs in {gen:.0f} s on {a.workers} processes: "
              f"{a.n} pairs ~ {gen / a.time * a.n / 60:.0f} min")
        return
    if a.train:
        t0 = time.perf_counter()
        ds = generate(a.n, workers=a.workers)
        assert all(np.isfinite(v).all() for v in ds.values())
        print(f"generated {a.n} pairs in {time.perf_counter() - t0:.0f} s", flush=True)
        train_editor(ds, a.epochs)
        print(f"saved {CHECKPOINT} after {(time.perf_counter() - t0) / 60:.0f} min total")


if __name__ == "__main__":
    main()
