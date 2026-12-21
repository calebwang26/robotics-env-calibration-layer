"""Benchmark v1, part 2: C6's pushing task on objects the pipeline never saw (tracker item C10).

Rules (fixed & committed before any paid call or result): docs/bench_v1_rules.md.

What is new against C6 (payoff/real_objects.py, whose code path is unchanged):
"reality" is no longer the planner's own box world. It is a second MuJoCo world
built from each object's YCB scan:

    shape     the scan's convex hull (MuJoCo collides meshes by their hull),
              standing as it stood on YCB's turntable, turned so its footprint's
              longest side lies along x
    mass      the YCB table's measured mass
    center of mass & inertia   from the scan, as if the object were solid &
              of one density (signed tetrahedra over the closed mesh)
    contact   changed from the planner's, see REAL_* below
    camera    the test pushes are recorded with envs/noise.py's noise: 2 mm &
              1 degree in every frame plus a 2 mm offset per push

The planner, CMA-ES & the editor still think in C6's box world: a box of the
measured size (the YCB table's), so nothing is graded in its own simulator.

    uv run python -m payoff.bench_v1 --check          # geometry & rest checks, free
    uv run python -m payoff.bench_v1 --draws 2 --only 025_mug 048_hammer   # timing
    uv run python -m payoff.bench_v1                  # the run
"""

import argparse
import copy
import json
import math
import multiprocessing
import os
import struct
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import replace

import mujoco
import numpy as np

from envs import noise
from estimates import load
from eval.answer_keys import ycb_mass
from payoff import real_objects as ro
from payoff.calibrate import OBSERVE_EVERY, Pushes, plan_pushes, start_state
from payoff.env import (BOX_ID, BOX_QUAT, BOX_XY, LOST_DISTANCE, PUSHER_RADIUS, Simulator,
                        initial_state, pushing_xml, yaw_of)
from payoff.experiment import TARGET_DISTANCE, TARGET_YAW, Condition, make_belief
from payoff.planner import PlannerConfig, execute, plan
from physest.datasets import ycb
from physest.datasets.remote import HEADERS
from scenes.builder import COM_MAX_FRACTION

DATA = os.path.join("data", "bench_v1")
MESH_DIR = os.path.join(DATA, "meshes")
ESTIMATE_DIR = os.path.join(DATA, "part_b")
EDITOR = os.path.join("checkpoints", "c6_editor_300k.pt")
MESH_URL = ycb.SCAN_URL + "/google/{scan}_google_16k.tgz"

# --- the objects (rules: docs/bench_v1_rules.md) ---------------------------------------
# YCB scan folder per table id, for the rows that have a scan & a single mass.
SCANS = {11: "011_banana", 12: "012_strawberry", 13: "013_apple", 14: "014_lemon",
         15: "015_peach", 16: "016_pear", 17: "017_orange", 18: "018_plum",
         19: "019_pitcher_base", 23: "023_wine_glass", 24: "024_bowl", 25: "025_mug",
         26: "026_sponge", 27: "027-skillet", 28: "028_skillet_lid", 29: "029_plate",
         30: "030_fork", 31: "031_spoon", 32: "032_knife", 33: "033_spatula",
         36: "036_wood_block", 37: "037_scissors", 39: "039_key", 42: "042_adjustable_wrench",
         43: "043_phillips_screwdriver", 44: "044_flat_screwdriver", 46: "046_plastic_bolt",
         47: "047_plastic_nut", 48: "048_hammer", 49: "049_small_clamp", 50: "050_medium_clamp",
         51: "051_large_clamp", 52: "052_extra_large_clamp", 53: "053_mini_soccer_ball",
         54: "054_softball", 55: "055_baseball", 56: "056_tennis_ball", 57: "057_racquetball",
         58: "058_golf_ball", 59: "059_chain", 61: "061_foam_brick", 62: "062_dice",
         70: "070-a_colored_wood_blocks", 71: "071_nine_hole_peg_test",
         72: "072-a_toy_airplane", 73: "073-a_lego_duplo"}
NO_MESH = {23, 27, 39, 46, 49}   # YCB has no closed (Google 16k) mesh for these
SET_OF_PIECES = {70, 71, 72, 73}
DEFORMABLE = {26, 59}
ROLLS = {12, 13, 14, 15, 16, 17, 18, 53, 54, 55, 56, 57, 58}
MIN_MASS_KG = 0.003   # the calibrators' lowest mass (payoff/calibrate.py MASS_RANGE)
SIZE_FACTOR = 1.5     # scan & table size must agree within this factor on every side
REST_SECONDS, REST_MOVE, REST_TILT = 1.0, 0.005, math.radians(5)  # untouched rest check

# --- reality's contact settings, against the planner's (scenes/builder.py, payoff/env.py) --
REAL_PUSHER_FRICTION = 0.5   # planner: 0.3 (pusher against object)
REAL_CONDIM = 4              # planner: 3; 4 adds friction against spinning on the table
REAL_TORSION = 0.005         # m, that spinning friction's coefficient (planner: unused)
REAL_CONE = "pyramidal"      # planner: elliptic
MAX_HULL_VERTICES = 128      # MuJoCo collides a mesh by its convex hull; cap its size
TILT_LOST = math.radians(30)  # reality: an object tilted further than this counts as lost
NOISE_JITTER_MM, NOISE_OFFSET_MM = 2.0, 2.0  # envs/noise.py, on the test pushes

FRICTION_DRAW = ro.FRICTION_DRAW


def candidates(table=None):
    """(included, excluded): YCB table rows not among C6's 18, after the category rules.
    Excluded is a list of (id, name, reason)."""
    table = table if table is not None else ycb.read_csv(ycb_mass.TABLE_PATH)
    c6 = {o["id"] for o in ycb_mass.selected()}
    included, excluded = [], []
    for r in table:
        if r["id"] in c6:
            continue
        reason = ("no single mass in the table" if r["mass_g"] is None else
                  "no scan on YCB's website" if r["id"] not in SCANS else
                  "no closed scan mesh (YCB's Google 16k mesh is missing)" if r["id"] in NO_MESH else
                  "a set of pieces, not one rigid object" if r["id"] in SET_OF_PIECES else
                  "deformable" if r["id"] in DEFORMABLE else
                  "rolls freely (ball or round fruit); the box planner cannot" if r["id"] in ROLLS else
                  "lighter than the calibrators' 3 g floor" if r["mass_g"] / 1000 < MIN_MASS_KG else "")
        if reason:
            excluded.append((r["id"], r["name"], reason))
        else:
            included.append({"id": r["id"], "name": r["name"], "scan": SCANS[r["id"]],
                             "mass_kg": r["mass_g"] * ycb.G_TO_KG,
                             "dimensions_m": measured_size(r["dims_mm"])})
    return included, excluded


def measured_size(dims_mm):
    """C6's reading of the table's size (ycb_mass.dimensions_m), plus one number
    read as a cube's side (only the dice has one)."""
    if len(dims_mm) == 1:
        return (dims_mm[0] * ycb.MM_TO_M,) * 3
    return ycb_mass.dimensions_m(dims_mm)


# --- the scan ----------------------------------------------------------------------------
def fetch_mesh(scan, folder=MESH_DIR):
    """Download the scan's 16k-triangle mesh once (about 8 MB). Only the archive's
    nontextured.stl is read, as bytes; nothing else is unpacked."""
    path = os.path.join(folder, scan + ".stl")
    if os.path.exists(path):
        return path
    request = urllib.request.Request(MESH_URL.format(scan=scan), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=300) as response, \
            tarfile.open(fileobj=response, mode="r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith("google_16k/nontextured.stl"):
                data = tar.extractfile(member).read()
                break
        else:
            raise RuntimeError(f"{scan}: no nontextured.stl in the mesh archive")
    read_stl_bytes(data)  # refuse anything that is not a binary STL
    os.makedirs(folder, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def read_stl_bytes(data):
    """Binary STL -> triangles [n, 3, 3] (float64)."""
    n = struct.unpack("<I", data[80:84])[0]
    if len(data) != 84 + 50 * n:
        raise ValueError("not a binary STL")
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data, dt, count=n, offset=84)["v"].astype(np.float64)


def write_stl(path, tris):
    head = struct.pack("<80sI", b"bench_v1 posed scan", len(tris))
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec = np.zeros(len(tris), dt)
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(head + rec.tobytes())


def mass_properties(tris):
    """Volume, center of mass [3] & second moment about the origin [3, 3] of a
    closed mesh of one density 1, by signed tetrahedra from the origin."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    volume = v.sum()
    com = (v[:, None] * (a + b + c)).sum(0) / 4 / volume
    s = a + b + c
    second = sum(np.einsum("i,ij,ik->jk", v, p, p) for p in (a, b, c, s)) / 20
    return float(volume), com, second


def hull_2d(points):
    """Convex hull of 2-D points, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, np.round(points, 6))))
    if len(pts) < 3:
        return np.array(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) -
                                     (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def footprint_angle(hull):
    """Rotation about z that turns the smallest-area rectangle around the footprint
    to the axes, with its longer side along x."""
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        t = -math.atan2(e[1], e[0])
        r = hull @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        ext = r.max(0) - r.min(0)
        if best is None or ext[0] * ext[1] < best[0]:
            best = (ext[0] * ext[1], t + (math.pi / 2 if ext[0] < ext[1] else 0.0))
    return best[1]


def box_size_for(measured, scan_size):
    """The measured sides on the planner's axes: the one closest (by ratio) to the
    scan's height goes up, the longer of the other two along x."""
    measured = list(measured)
    up = min(range(3), key=lambda i: abs(math.log(measured[i] / scan_size[2])))
    rest = sorted((m for i, m in enumerate(measured) if i != up), reverse=True)
    return (rest[0], rest[1], measured[up])


def pose_scan(tris):
    """Turn the scan about z so its footprint's smallest enclosing rectangle has its
    longer side along x, & move it so its bounding-box center is the origin (the
    body frame). Returns (triangles, size of the bounding box)."""
    t = footprint_angle(hull_2d(tris.reshape(-1, 3)[:, :2]))
    rot = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    tris = tris @ rot.T
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    return tris - (lo + hi) / 2, tuple(float(x) for x in hi - lo)


def prepare(obj, folder=MESH_DIR):
    """Pose the scan & work out everything reality needs. Returns a copy of obj with
    size (the planner's box), scan_size, com (from the box center), inertia (at the
    true mass), footprint (hull in the body frame), mesh (the posed STL) & checks."""
    with open(fetch_mesh(obj["scan"], folder), "rb") as f:
        tris, scan_size = pose_scan(read_stl_bytes(f.read()))
    volume, com, second = mass_properties(tris)
    centered = second - volume * np.outer(com, com)
    inertia = (np.trace(centered) * np.eye(3) - centered) * obj["mass_kg"] / volume
    size = box_size_for(obj["dimensions_m"], scan_size)
    factor = max(max(a / b, b / a) for a, b in zip(scan_size, size))
    path = os.path.join(folder, obj["scan"] + "_posed.stl")
    write_stl(path, tris)
    return {**obj, "size": size, "scan_size": scan_size, "size_factor": factor,
            "volume_m3": volume, "com": [float(x) for x in com], "inertia": inertia.tolist(),
            "footprint": hull_2d(tris.reshape(-1, 3)[:, :2]).tolist(), "mesh": os.path.abspath(path)}


# --- reality -----------------------------------------------------------------------------
def reality_xml(obj):
    """C6's pushing world, with the box swapped for the posed scan & reality's contact."""
    root = ET.fromstring(pushing_xml(obj["size"]))
    option = root.find("option")
    option.set("cone", REAL_CONE)
    ET.SubElement(option, "flag", multiccd="enable")  # several contact points per mesh contact
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "mesh", name="scan", file=obj["mesh"], inertia="convex",
                  maxhullvert=str(MAX_HULL_VERTICES))
    body = root.find(f".//body[@name='{BOX_ID}']")
    body.set("pos", f"0 0 {obj['scan_size'][2] / 2}")
    inertial = body.find("inertial")
    i = np.array(obj["inertia"])
    inertial.attrib = {"pos": " ".join(map(repr, obj["com"])), "mass": repr(obj["mass_kg"]),
                       "fullinertia": " ".join(repr(float(x)) for x in
                                               (i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]))}
    geom = body.find("geom")
    del geom.attrib["size"]
    geom.set("type", "mesh")
    geom.set("mesh", "scan")
    geom.set("condim", str(REAL_CONDIM))
    geom.set("friction", f"0.5 {REAL_TORSION} 0.0001")
    pair = root.find("contact/pair")
    f = REAL_PUSHER_FRICTION
    pair.set("friction", f"{f} {f} 0.005 0.0001 0.0001")
    return ET.tostring(root, encoding="unicode")


def distance_to_polygon(local, poly):
    """Distance from points [n, 2] to a convex counter-clockwise polygon (0 inside)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    rel = local[:, None, :] - a[None]
    inside = (e[None, :, 0] * rel[..., 1] - e[None, :, 1] * rel[..., 0] >= 0).all(axis=1)
    t = np.clip((rel * e[None]).sum(-1) / (e * e).sum(-1)[None], 0, 1)
    d = np.linalg.norm(rel - t[..., None] * e[None], axis=-1).min(axis=1)
    return np.where(inside, 0.0, d)


class RealSim(Simulator):
    """Simulator of reality: the posed scan with reality's contact. Pushes are the
    planner's; a pusher put down on the scan's own footprint is skipped, as in C6."""

    def __init__(self, obj, nthread=1):
        super().__init__(nthread=nthread, size=obj["size"])
        self.base = mujoco.MjModel.from_xml_string(reality_xml(obj))
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self._datas = [mujoco.MjData(self.base) for _ in range(self.nthread)]
        self.footprint = np.array(obj["footprint"])
        self.geom = self.base.geom(BOX_ID).id

    def model_with(self, friction):
        model = copy.copy(self.base)
        model.geom_friction[self.geom, 0] = friction
        return model

    def blocked(self, states, pusher_xy):
        rel = pusher_xy - states[:, BOX_XY]
        yaw = yaw_of(states[:, BOX_QUAT])
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=1)
        return distance_to_polygon(local, self.footprint) < PUSHER_RADIUS

    def rest(self, friction=0.5):
        """Leave the object alone for REST_SECONDS. Returns (start state with the object
        at the origin, how far it moved in m, how far it tilted in rad)."""
        model = self.model_with(friction)
        data = mujoco.MjData(model)
        data.qpos[7:9] = [100.0, 100.0]
        mujoco.mj_forward(model, data)
        for _ in range(round(REST_SECONDS / model.opt.timestep)):
            mujoco.mj_step(model, data)
        moved, tilt = float(np.linalg.norm(data.qpos[0:2])), float(tilt_of(data.qpos[3:7]))
        data.qpos[0:2] = 0.0
        data.qvel[:] = 0.0
        data.time = 0.0
        state = np.zeros(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return state, moved, tilt


def tilt_of(quat):
    """Angle between the body's up axis & the world's, rad. quat [..., 4] (w, x, y, z)."""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))


def real_error(state, target):
    """(distance of the object's center from the target, m; lost)."""
    d = float(np.linalg.norm(state[BOX_XY] - target))
    if not np.isfinite(state).all() or d >= LOST_DISTANCE or tilt_of(state[BOX_QUAT]) > TILT_LOST:
        return LOST_DISTANCE, True
    return d, False


def seen_as_box(sim, real_state):
    """What the closed-loop planner is told: the box at rest at the object's x, y & angle."""
    return initial_state(sim.base, real_state[BOX_XY], float(yaw_of(real_state[BOX_QUAT])))


def recorded_pushes(sim, real_sim, real, start, estimate, seed, n):
    """C6's n test pushes (planned in the box world, sized from `estimate`), done in
    reality from its resting start & seen by envs/noise.py's camera."""
    chosen = [plan_pushes(sim, estimate, 1, np.random.default_rng([seed, 3, k])) for k in range(n)]
    pusher_xy = np.concatenate([p.pusher_xy for p in chosen])
    force_xy = np.concatenate([p.force_xy for p in chosen])
    path = real_sim.push(real, np.tile(start, (n, 1)), pusher_xy, force_xy,
                         whole_path=True)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    xy, yaw = path[..., BOX_XY], yaw_of(path[..., BOX_QUAT])
    obs = np.concatenate([xy, np.sin(yaw)[..., None], np.cos(yaw)[..., None]], -1)[None]
    noisy = noise.add_noise(obs, NOISE_JITTER_MM, NOISE_OFFSET_MM, seed=seed)[0].astype(float)
    pose = np.concatenate([noisy[..., :2], np.arctan2(noisy[..., 2], noisy[..., 3])[..., None]], -1)
    with np.errstate(invalid="ignore"):
        inside = np.linalg.norm(xy, axis=-1) < LOST_DISTANCE  # NaN counts as outside
    visible = np.logical_and.accumulate(inside, axis=1)
    return Pushes(pusher_xy, force_xy, np.where(visible[..., None], pose, np.nan))


def true_numbers(obj, friction):
    """The box-world numbers closest to reality: the true mass & friction, & the scan's
    center of mass in x & y (kept inside the scene builder's limit)."""
    lim = COM_MAX_FRACTION * np.array(obj["size"][:2]) / 2
    com = np.clip(obj["com"][:2], -lim, lim)
    return {"friction": friction, "mass": obj["mass_kg"], "com_x": float(com[0]), "com_y": float(com[1])}


# --- rows & episodes -----------------------------------------------------------------------
def make_rows(editor=EDITOR):
    rows = []
    for name, start in (("truth", "truth"), ("defaults", "defaults"), ("Part B", "part_b")):
        rows.append(ro.Row(name, start))
        for k, worlds in ((2, 100), (5, 300)):
            rows.append(ro.Row(f"{name} + {k} pushes, CMA-ES", start, k, worlds))
            rows.append(ro.Row(f"{name} + {k} pushes, editor", start, k, editor=editor))
    return tuple(rows)


ROWS = make_rows()
COMPARISONS = (
    ("defaults", "Part B"),
    ("defaults + 2 pushes, CMA-ES", "Part B + 2 pushes, CMA-ES"),
    ("defaults + 5 pushes, CMA-ES", "Part B + 5 pushes, CMA-ES"),
    ("defaults + 2 pushes, editor", "Part B + 2 pushes, editor"),
    ("defaults + 5 pushes, editor", "Part B + 5 pushes, editor"),
    ("Part B + 2 pushes, CMA-ES", "Part B + 2 pushes, editor"),
    ("Part B + 5 pushes, CMA-ES", "Part B + 5 pushes, editor"),
    ("defaults + 2 pushes, CMA-ES", "defaults + 2 pushes, editor"),
    ("defaults + 5 pushes, CMA-ES", "defaults + 5 pushes, editor"),
    ("Part B", "Part B + 2 pushes, editor"),
    ("truth", "truth + 5 pushes, CMA-ES"),
    ("truth", "truth + 5 pushes, editor"),
    ("Part B + 5 pushes, editor", "truth"),
)


def run_episode(sim, real_sim, start, seed, obj, rows=ROWS, config=PlannerConfig()):
    """Every row on one draw (friction & target) of one object. C6's random streams."""
    rng = np.random.default_rng([seed, 0])
    friction = float(rng.uniform(*FRICTION_DRAW))
    distance, direction = rng.uniform(*TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
    target = distance * np.array([math.cos(direction), math.sin(direction)])
    true = true_numbers(obj, friction)
    real, config = real_sim.model_with(friction), ro.planner_config(obj["size"], config)
    out = {"seed": seed, "object": obj["scan"], "true": true,
           "do_nothing": float(np.linalg.norm(target)), "rows": {}}
    for row in rows:
        out["rows"][row.name] = play_row(sim, real_sim, real, start, target, true, obj, row, seed,
                                         config)
    return out


def play_row(sim, real_sim, real, start, target, true, obj, row, seed, config):
    """One row on one draw: calibrate if the row pushes, plan in `sim`, push in reality.
    `true` & obj["size"] are in `sim`'s own terms (payoff/bench_c12.py passes a scan world)."""
    box_start = start_state(sim)
    seen = getattr(sim, "seen", None) or (lambda state: seen_as_box(sim, state))
    estimate, worlds = ro.starting_estimate(row.start, true, obj), 0
    if row.pushes:
        pushes = recorded_pushes(sim, real_sim, real, start, estimate, seed, row.pushes)
        calibrate = ro.make_calibrator(sim, row, seed)
        estimate = calibrate(estimate, pushes)
        worlds = getattr(calibrate, "worlds_used", 0)
    belief, _ = make_belief(sim, Condition("mean planning"), estimate, None, None)
    plan_rng = np.random.default_rng([seed, 1])
    commands, _ = plan(sim, belief, box_start, target, TARGET_YAW, config, plan_rng)
    opened = execute(real_sim, real, start, commands)
    state = start
    for k in range(config.n_pushes):  # closed loop: look, re-plan the rest, push once
        if k:
            if real_error(state, target)[1]:
                break
            commands, _ = plan(sim, belief, seen(state), target, TARGET_YAW,
                               config, plan_rng, n_pushes=config.n_pushes - k)
        state = execute(real_sim, real, state, commands[:1])
    open_pos, open_lost = real_error(opened, target)
    closed_pos, closed_lost = real_error(state, target)
    return {"open": open_pos, "open_lost": open_lost, "closed": closed_pos,
            "closed_lost": closed_lost, "worlds": worlds,
            "believed": {n: p.mean for n, p in estimate.params.items()}}


def run_object(job):
    obj, seeds, rows = job
    sim, real_sim = Simulator(nthread=1, size=obj["size"]), RealSim(obj)
    try:
        start, _, _ = real_sim.rest()
        return [run_episode(sim, real_sim, start, seed, obj, rows) for seed in seeds]
    finally:
        sim.close()
        real_sim.close()


def run_experiment(objects, draws, processes=1, rows=ROWS):
    """C6's job layout & seeds (YCB number x 1000 + draw)."""
    chunk = 5
    jobs = [(obj, [1000 * obj["id"] + d for d in range(first, min(first + chunk, draws))], rows)
            for obj in objects for first in range(0, draws, chunk)]
    started, results = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for i, episodes in enumerate(pool.imap(run_object, jobs)):
            results += episodes
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"  {len(results)} episodes, {time.perf_counter() - started:.0f} s", flush=True)
    return results


# --- objects, checks & report -----------------------------------------------------------
def check(objects):
    """The two geometric rules: scan & table sizes agree; the object rests untouched.
    Returns (kept, rows of a Markdown table)."""
    kept, lines = [], ["| object | table size, cm | scan size, cm | factor | moved at rest, mm "
                       "| tilt, deg | com from box center, mm | kept |", "|---|---|---|---|---|---|---|---|"]
    for obj in objects:
        p = prepare(obj)
        real_sim = RealSim(p)
        _, moved, tilt = real_sim.rest()
        real_sim.close()
        ok_size = p["size_factor"] <= SIZE_FACTOR
        ok_rest = moved <= REST_MOVE and tilt <= REST_TILT
        why = "yes" if ok_size and ok_rest else "no: " + "; ".join(
            w for w, bad in (("sizes disagree", not ok_size), ("does not rest", not ok_rest)) if bad)
        cm = lambda v: " x ".join(f"{100 * x:.1f}" for x in v)  # noqa: E731
        lines.append(f"| {p['name']} | {cm(p['size'])} | {cm(p['scan_size'])} | {p['size_factor']:.2f} "
                     f"| {1000 * moved:.1f} | {math.degrees(tilt):.1f} | "
                     f"{1000 * p['com'][0]:.0f}, {1000 * p['com'][1]:.0f}, {1000 * p['com'][2]:.0f} | {why} |")
        if why == "yes":
            kept.append(p)
    return kept, lines


def load_objects(only=None):
    """The included objects, prepared, each with Part B's estimate on the box."""
    included, _ = candidates()
    kept, _ = check([o for o in included if not only or o["scan"] in only])
    return [{**o, "part_b": ro.on_table(load(os.path.join(ESTIMATE_DIR, o["scan"] + ".json")).params,
                                        o["size"])} for o in kept]


def branded(obj):
    return obj["part_b"].params["mass"].source in ("exact_match", "near_match")


def report(results, objects, rows=ROWS, comparisons=COMPARISONS):
    print("\n### Final distance from the target\n\n" + ro.error_table(results, rows))
    print("\n### Paired differences\n\n" + ro.difference_table(results, comparisons))
    print("\n### Parameter error\n\n" + ro.parameter_table(results, rows[1:]))
    for title, keep in (("Branded (search found the mass)", True), ("Not branded", False)):
        names = [o["scan"] for o in objects if branded(o) == keep]
        some = [e for e in results if e["object"] in names]
        if some:
            print(f"\n### {title}: {len(names)} objects ({', '.join(names)})\n\n"
                  f"{ro.error_table(some, rows)}\n\n{ro.difference_table(some, comparisons[:5])}")
    print("\n### Open-loop, per object\n\n" + ro.object_table(results, objects, rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="the object list & geometric checks only")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--processes", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(DATA, "robot_results.json"))
    a = ap.parse_args(argv)
    if a.check:
        included, excluded = candidates()
        print(f"Excluded by category ({len(excluded)}):")
        for i, name, why in excluded:
            print(f"  {i:>2} {name}: {why}")
        kept, lines = check([o for o in included if not a.only or o["scan"] in a.only])
        print(f"\nGeometric checks on {len(included)}:\n\n" + "\n".join(lines))
        print(f"\nIncluded: {len(kept)}: {', '.join(o['name'] for o in kept)}")
        return
    objects, started = load_objects(a.only), time.perf_counter()
    results = run_experiment(objects, a.draws, a.processes)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"{len(objects)} objects x {a.draws} draws, {(time.perf_counter() - started) / 60:.1f} "
          f"minutes; raw results in {a.out}")
    report(results, objects)


if __name__ == "__main__":
    main()
