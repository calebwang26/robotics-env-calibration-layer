"""Benchmark v2: planned pushes on scanned objects, with a reality that differs only in
things that physically differ (tracker item C15). Rules: docs/bench_v2_rules.md.

What it fixes in Benchmark v1 (payoff/bench_v1.py):
    one numerical recipe   every world, planning or real, is payoff/scan_world.py's:
                           elliptic cone, same integrator & time step. Reality differs by
                           a payoff.mismatch.Reality (robot & surface) & the camera
    classes                each object is called slides, tips or rolls by a rule on its
                           scan (`classify`), & every table is per class
    waiting                the robot waits until the object is at rest before it looks
                           again, & the score is read at rest (`settle`)

The pieces, in the order they run:
    load_objects    scans -> resting pose, mass properties, class, Part B's estimate
    robot_fits      one robot calibration (payoff/robot_cal.py) per reality, cached
    run_episode     every row on one draw of one object in one reality
    report          tables per class & per reality

New calibrators & push choosers plug in by name: add a line to CALIBRATORS, PUSH_PLANS
(all pushes up front) or STEP_PLANS (one at a time, watching each), then a Row that names it.

    uv run python -m payoff.bench_v2 --classes      # objects & classes, free
    uv run python -m payoff.bench_v2 --self-check   # no mismatch, true numbers
    uv run python -m payoff.bench_v2 --time 025_mug # 1 draw's timing, prints no scores
    uv run python -m payoff.bench_v2                # the run
"""

import argparse
import json
import math
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np

from envs import noise
from estimates import load
from eval.answer_keys import ycb_mass
from payoff import bench_v1 as bv
from payoff import metrics, robot_cal
from payoff import real_objects as ro
from payoff.active import TestedStd, choose_pushes
from payoff.calibrate import OBSERVE_EVERY, Pushes, plan_pushes, start_state
from payoff.env import (BOX_ID, BOX_QUAT, BOX_XY, LOST_DISTANCE, N_STATE, Simulator, yaw_of)
from payoff.experiment import TARGET_DISTANCE, TARGET_YAW, Condition, make_belief
from payoff.mismatch import SAME, Reality
from payoff.planner import execute, plan
from payoff.scan_world import ScanSim, true_numbers

DATA = os.path.join("data", "bench_v2")
FULL_STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS

# --- objects -------------------------------------------------------------------------------
V1 = ("019_pitcher_base", "024_bowl", "025_mug", "029_plate", "030_fork", "033_spatula",
      "036_wood_block", "037_scissors", "043_phillips_screwdriver", "044_flat_screwdriver",
      "051_large_clamp", "052_extra_large_clamp", "061_foam_brick", "062_dice")
C6_NO_MESH = ("001_chips_can", "041_small_marker", "076_timer")  # no closed Google 16k mesh on YCB's site
KIT_SIZE = 3  # known objects the robot is calibrated on; never scored

# --- the class rule ------------------------------------------------------------------------
FRICTION = bv.FRICTION_DRAW        # object against table, drawn per episode
ACCELERATION = 0.9                 # g: the hardest test push (payoff.calibrate.DRIVE_RANGE)
ROUND = 2 / math.sqrt(3) - 1        # 15%: rolls if rounder than a hexagonal bar, see `classify`

# --- waiting -------------------------------------------------------------------------------
REST_SPEED, REST_SPIN = 0.002, 0.05  # m/s & rad/s
REST_STEPS = 10                      # this many time steps in a row
REST_CAP = 5.0                       # s; then the robot looks anyway

# --- realities -----------------------------------------------------------------------------
RANGES = {"pusher_mass": (0.05, 0.4), "pusher_damping": (0.5, 4.0), "pusher_friction": (0.2, 0.6),
          "force_gain": (0.75, 1.25), "contact_time": (0.012, 0.045), "spin_friction": (0.001, 0.01)}
N_RANDOM = 10
NEAR = math.log(1.1)
ROBOT_ONLY = Reality(pusher_mass=0.3, pusher_damping=3.0, pusher_friction=0.45, force_gain=0.8)
SURFACE_ONLY = Reality(contact_time=0.035, spin_friction=0.006)
FIXED = {"no mismatch": SAME, "robot only": ROBOT_ONLY, "surface only": SURFACE_ONLY,
         "robot & surface": replace(ROBOT_ONLY, contact_time=0.035, spin_friction=0.006)}
ROBOT_SETTINGS = ("pusher_mass", "pusher_damping", "pusher_friction", "force_gain")


def random_reality(k):
    """Random reality k: every setting log-uniform in RANGES."""
    rng = np.random.default_rng([15, k])
    return Reality(**{n: math.exp(rng.uniform(*np.log(r))) for n, r in RANGES.items()})


def near_reality(k):
    """A robot that is nearly right (C19): mass, damping & gain each within 10%, the rest C6's."""
    rng = np.random.default_rng([19, k])
    return Reality(**{n: getattr(SAME, n) * math.exp(rng.uniform(-NEAR, NEAR))
                      for n in ("pusher_mass", "pusher_damping", "force_gain")})


REALITIES = {**{f"random {k}": random_reality(k) for k in range(N_RANDOM)}, **FIXED}


def reality_of(name):
    """A reality by name: this benchmark's REALITIES, or C18's & C19's fresh ones, "random k" for
    any k, "same k": no mismatch, with its own robot fit k, & "near k": `near_reality`."""
    if name in REALITIES:
        return REALITIES[name]
    kind, k = name.split()
    return {"random": random_reality, "same": lambda _: SAME, "near": near_reality}[kind](int(k))


def fit_seed(name):
    """A reality's robot-fit seed: 1500 + its place in REALITIES, fresh ones apart from those."""
    if name in REALITIES:
        return 1500 + list(REALITIES).index(name)
    kind, k = name.split()
    return {"random": 2000, "same": 5000, "near": 7000}[kind] + int(k)


# --- rows ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    """One condition.
    start       "truth", "defaults" or "part_b": what is believed before any push
    robot       what the planning world knows of reality: "nothing", "calibrated" (robot_fits),
                "true" (the robot's four settings) or "everything" (the surface too)
    pushes      test pushes; 0 = no calibration
    calibrator  a name in CALIBRATORS
    push_plan   a name in PUSH_PLANS or STEP_PLANS
    world       "scan" or "box": the shape the planner & calibrator simulate"""

    name: str
    start: str
    robot: str = "calibrated"
    pushes: int = 0
    calibrator: str = ""
    push_plan: str = "random"
    world: str = "scan"


def random_pushes(sim, estimate, n, seed):
    """C6's test pushes: one random stream per push, so budgets are nested."""
    chosen = [plan_pushes(sim, estimate, 1, np.random.default_rng([seed, 3, k])) for k in range(n)]
    return Pushes(np.concatenate([p.pusher_xy for p in chosen]), np.concatenate([p.force_xy for p in chosen]))


def cma(sim, row, seed):
    """C6's CMA-ES at C6's budgets: 100 worlds for 2 pushes, 300 for 5."""
    return ro.make_calibrator(sim, ro.Row("", "", row.pushes, 100 if row.pushes <= 2 else 300), seed)


def c6_editor(sim, row, seed, keep_start=False):
    """A17's editor (trained on boxes). It reads the object's three sides, so a scan world's
    longer context is switched off while it runs; the worlds it compares with the recording
    are `sim`'s. keep_start (C16): its starting guess may win."""
    editor = ro.make_calibrator(sim, ro.Row("", "", row.pushes, editor=bv.EDITOR), seed)
    editor.keep_start = keep_start

    def calibrate(estimate, pushes):
        own = getattr(sim, "editor_context", None)
        sim.editor_context = None
        try:
            return editor(estimate, pushes)
        finally:
            sim.editor_context = own
            calibrate.worlds_used = editor.worlds_used
            if keep_start:
                calibrate.kept_start = editor.kept_start
    return calibrate


def keep_start_editor(sim, row, seed):
    return c6_editor(sim, row, seed, keep_start=True)


def tested(base):
    """C16's tested std around any calibrator of this file: the same means, so the same plan &
    landing; what changes is the stated uncertainty."""
    return lambda sim, row, seed: TestedStd(sim, base(sim, row, seed), seed)


def chosen_pushes(sim, estimate, n, seed, act):
    """C16's push chooser (payoff/active.py), with its own random stream. Where turning over
    is how the object moves (run_job lifts tilt_lost for the rolling class) its 20 degree
    rule is lifted too; otherwise the chooser is C16's as scored."""
    rolls = getattr(sim, "tilt_lost", 0) == math.inf
    chosen = choose_pushes(sim, estimate, n, act, np.random.default_rng([seed, 5]),
                           max_tilt=math.inf if rolls else None)
    return chosen.pushes, chosen.worlds[-1]


# name -> (sim, row, seed) -> calibrate(estimate, pushes) -> estimate
CALIBRATORS = {"CMA-ES": cma, "editor": c6_editor, "editor, keep start": keep_start_editor,
               "CMA-ES, tested std": tested(cma), "editor, tested std": tested(c6_editor)}
# name -> (sim, estimate, n, seed) -> Pushes
PUSH_PLANS = {"random": random_pushes}
# name -> (sim, estimate, n, seed, act) -> (Pushes with what was seen, runs simulated to choose).
# act(push, k) makes push k in reality & returns it with its recording: all a plan may see of it.
STEP_PLANS = {"chosen": chosen_pushes}

ROWS = (
    Row("truth, all known", "truth", "everything"),
    Row("truth, true robot", "truth", "true"),
    Row("truth", "truth"),
    Row("truth, robot uncorrected", "truth", "nothing"),
    Row("truth, box", "truth", world="box"),
    Row("defaults", "defaults"),
    Row("Part B", "part_b"),
    Row("defaults + 5 CMA-ES", "defaults", pushes=5, calibrator="CMA-ES"),
    Row("Part B + 5 CMA-ES", "part_b", pushes=5, calibrator="CMA-ES"),
    Row("Part B + 5 editor", "part_b", pushes=5, calibrator="editor"),
    Row("Part B + 2 CMA-ES", "part_b", pushes=2, calibrator="CMA-ES"),
    Row("Part B + 5 CMA-ES, robot uncorrected", "part_b", "nothing", 5, "CMA-ES"),
    Row("Part B + 5 CMA-ES, true robot", "part_b", "true", 5, "CMA-ES"),
    Row("Part B + 5 CMA-ES, box", "part_b", pushes=5, calibrator="CMA-ES", world="box"),
    Row("Part B + 2 chosen CMA-ES", "part_b", pushes=2, calibrator="CMA-ES", push_plan="chosen"),
    Row("Part B + 5 chosen CMA-ES", "part_b", pushes=5, calibrator="CMA-ES", push_plan="chosen"),
    Row("Part B + 5 chosen editor", "part_b", pushes=5, calibrator="editor", push_plan="chosen"),
)
FIXED_ROWS = tuple(r for r in ROWS if r.name in (
    "truth, all known", "truth", "truth, robot uncorrected", "Part B + 5 CMA-ES",
    "Part B + 5 CMA-ES, robot uncorrected"))
STILL = "not pushing"
COMPARISONS = (
    ("Part B", "Part B + 5 CMA-ES"),                                # a. calibration
    ("defaults", "defaults + 5 CMA-ES"),
    ("defaults", "Part B"),                                         # b. Part B
    ("defaults + 5 CMA-ES", "Part B + 5 CMA-ES"),
    ("Part B + 5 CMA-ES, robot uncorrected", "Part B + 5 CMA-ES"),  # c. robot calibration
    ("truth, robot uncorrected", "truth"),
    ("Part B + 5 CMA-ES", "Part B + 5 CMA-ES, true robot"),
    ("Part B + 5 CMA-ES", "truth"),                                 # d. ceiling
    ("truth", "truth, true robot"),
    ("truth, true robot", "truth, all known"),
    ("Part B + 5 CMA-ES, box", "Part B + 5 CMA-ES"),                # e. the scan
    ("truth, box", "truth"),
    ("Part B + 5 CMA-ES", "Part B + 5 editor"),                     # secondary
    ("Part B + 2 CMA-ES", "Part B + 5 CMA-ES"),
    (STILL, "Part B + 5 CMA-ES"),
    ("Part B + 2 CMA-ES", "Part B + 2 chosen CMA-ES"),              # C16's chosen pushes
    ("Part B + 5 CMA-ES", "Part B + 5 chosen CMA-ES"),
    ("Part B + 5 editor", "Part B + 5 chosen editor"),
)
MAIN = (0, 3, 4, 7, 10)  # the main comparison of each question, a to e


# --- the scan at rest -------------------------------------------------------------------------
def posed(obj, tris, folder):
    """The scan as it stands: what payoff.bench_v1.prepare returns, but the planner's size is
    the scan's own bounding box, so the box & scan worlds agree on it."""
    tris, size = bv.pose_scan(tris)
    volume, com, second = bv.mass_properties(tris)
    centered = second - volume * np.outer(com, com)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, obj["scan"] + "_posed.stl")
    bv.write_stl(path, tris)
    return {**obj, "size": size, "scan_size": size, "volume_m3": volume, "com": [float(x) for x in com],
            "inertia": ((np.trace(centered) * np.eye(3) - centered) * obj["mass_kg"] / volume).tolist(),
            "footprint": bv.hull_2d(tris.reshape(-1, 3)[:, :2]).tolist(), "mesh": os.path.abspath(path)}, tris


def resting(obj, tris, folder):
    """Leave the scan alone in the planner's world until it rests & turn the mesh to that pose.
    Returns (the object, its triangles, how far it tilted in rad)."""
    first, tris = posed(obj, tris, folder)
    sim = ScanSim(first)
    try:
        state = rest_state(sim.model_with(scan_numbers(first, 0.5)))
    finally:
        sim.close()
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, state[BOX_QUAT])
    return *posed(obj, tris @ rot.reshape(3, 3).T, folder), float(bv.tilt_of(state[BOX_QUAT]))


def lying_down(tris):
    """The scan turned so its shortest side is up, both ways round (C6's objects lie on
    their largest face)."""
    side = int(np.argmin(np.ptp(tris.reshape(-1, 3), axis=0)))
    if side == 2:
        turns = [np.eye(3), np.diag([1.0, -1.0, -1.0])]
    else:  # a quarter turn about the other horizontal axis, one way & the other
        axis = np.eye(3)[1 - side]
        cross = np.cross(np.eye(3), -axis)
        turns = [np.outer(axis, axis) + s * cross for s in (1, -1)]
    return [tris @ t.T for t in turns]


def prepare(obj, lie, folder=None):
    """lie=False: as it stood on YCB's turntable (Benchmark v1's 14 & the kit); lie=True: on
    its largest face (C6's), whichever way round leaves the center of mass lowest."""
    folder = folder or os.path.join(DATA, "meshes")
    with open(bv.fetch_mesh(obj["scan"]), "rb") as f:
        tris = bv.read_stl_bytes(f.read())
    if not lie:
        out, _, tilt = resting(obj, tris, folder)
        return {**out, "settle_tilt": tilt, **classify(out)}
    ways = [resting(obj, t, folder) for t in lying_down(tris)]
    heights = [o["com"][2] + o["scan_size"][2] / 2 for o, _, _ in ways]
    best = 1 if heights[1] < heights[0] - 0.001 else 0  # 1 mm: no reason to prefer either
    out, _ = posed(obj, ways[best][1], folder)          # both ways wrote the same file
    return {**out, "settle_tilt": ways[best][2], **classify(out)}


def scan_numbers(obj, friction):
    """The four numbers of the real object: center of mass exactly as in the scan."""
    return {"friction": friction, "mass": obj["mass_kg"], "com_x": obj["com"][0], "com_y": obj["com"][1]}


def collision_hull(obj):
    """The points MuJoCo collides (at most 128), relative to the center of mass. [n, 3]"""
    sim = ScanSim(obj)
    try:
        m = sim.base
        graph = m.mesh_graph[m.mesh_graphadr[0]:]
        n = graph[0]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[sim.geom])
        return m.mesh_vert[graph[2 + n:2 + 2 * n]] @ rot.reshape(3, 3).T + m.geom_pos[sim.geom] - obj["com"]
    finally:
        sim.close()


def classify(obj, points=None):
    """slides, tips or rolls, from the resting scan alone.

    Turn the scan by an angle t towards a direction, as if it were tipping that way. The point
    that then carries it lies some distance ahead of the center of mass: the lever (a box: from
    half its width, falling as it tips; a ball: 0). z = the center of mass's height at rest,
    h = the pusher's (half the object's). Pushed with acceleration a (in g) against friction mu,
    the push & the friction turn the object, per unit weight, with
        pushed      (mu + a) h - a z      forwards
        pushed low  a z - (mu + a) h      backwards
        coasting    mu z                  forwards
    `demand` is the largest of these (all are linear in mu & a, so the ends of the ranges do).
    It can be knocked over in a direction if the demand beats the lever at every t from 0 to
    TILT_LOST, the angle from which an object counts as knocked over. In no direction: "slides".
    Otherwise "rolls" if in one such direction the center of mass's height changes by less than
    ROUND over a quarter turn (a cylinder: 0, a cube: 41%), else "tips".
    `points` [n, 3] replaces the collision hull (tests)."""
    points = collision_hull(obj) if points is None else points
    z, h = -points[:, 2].min(), obj["scan_size"][2] / 2
    demand = max(max((mu + a) * h - a * z, a * z - (mu + a) * h, mu * z)
                 for mu in FRICTION for a in (0.0, ACCELERATION))
    turn = np.radians(np.arange(0, 91))
    levers, changes = [], []
    for way in np.radians(np.arange(0, 360, 5)):
        ahead = points[:, :2] @ [math.cos(way), math.sin(way)]
        low = ahead[:, None] * np.sin(turn) - points[:, 2:] * np.cos(turn)       # how far down each point is
        forward = ahead[:, None] * np.cos(turn) + points[:, 2:] * np.sin(turn)   # & how far ahead
        height, carrier = low.max(0), low.argmax(0)
        levers.append(forward[carrier, np.arange(len(turn))][turn <= bv.TILT_LOST + 1e-9].max())
        changes.append(height.max() / height.min() - 1)
    over = demand > np.array(levers)
    change = float(np.array(changes)[over].min()) if over.any() else None
    kind = "slides" if change is None else "rolls" if change < ROUND else "tips"
    return {"class": kind, "tip_ratio": float(demand / max(min(levers), 1e-6)), "roundness": change}


def scored_objects():
    """(YCB rows of the 29 scored objects with their set, the unscored rows a kit may use)."""
    included, excluded = bv.candidates()
    v1 = [{**o, "set": "v1"} for o in included if o["scan"] in V1]
    c6 = [{**o, "set": "C6"} for o in ycb_mass.selected() if o["scan"] not in C6_NO_MESH]
    return v1 + c6, [o for o in included if o["scan"] not in V1]


def load_objects(only=None):
    """The scored objects, posed & classified, each with Part B's estimate."""
    out = []
    for o in scored_objects()[0]:
        if only and o["scan"] not in only:
            continue
        p = prepare(o, lie=o["set"] == "C6")
        folder = bv.ESTIMATE_DIR if o["set"] == "v1" else ro.ESTIMATE_DIR
        params = load(os.path.join(folder, o["scan"] + ".json")).params
        out.append({**p, "part_b": ro.on_table(params, p["size"])})
    return out


def load_kit():
    """The robot's known objects: the KIT_SIZE heaviest unscored ones that slide. They are
    Benchmark v1's leftovers (table size or rest rule); their published mass is what is used."""
    ready = [prepare(o, lie=False) for o in scored_objects()[1]]
    return sorted((o for o in ready if o["class"] == "slides"), key=lambda o: -o["mass_kg"])[:KIT_SIZE]


# --- doing a push in reality ----------------------------------------------------------------------
def settle(model, state):
    """Take the pusher away & wait until the object is at rest. Returns (state at rest, with
    zero speed; seconds waited; whether it was still moving at REST_CAP)."""
    if not np.isfinite(state).all():
        return state, 0.0, False
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, state, FULL_STATE)
    data.qpos[7:9], data.qvel[6:8], data.ctrl[:] = 100.0, 0.0, 0.0
    calm, steps, cap = 0, 0, round(REST_CAP / model.opt.timestep)
    while calm < REST_STEPS and steps < cap:
        mujoco.mj_step(model, data)
        steps += 1
        slow = np.linalg.norm(data.qvel[:3]) < REST_SPEED and np.linalg.norm(data.qvel[3:6]) < REST_SPIN
        calm = calm + 1 if slow else 0
        if np.linalg.norm(data.qpos[:2]) > 10 * LOST_DISTANCE:
            break
    moving = calm < REST_STEPS
    out = np.zeros(N_STATE)
    data.qvel[:] = 0.0
    mujoco.mj_getState(model, data, out, FULL_STATE)
    return out, steps * model.opt.timestep, moving


def rest_state(model):
    """The object left alone from upright at the origin until it rests, moved back to the origin."""
    data = mujoco.MjData(model)
    state = np.zeros(N_STATE)
    mujoco.mj_getState(model, data, state, FULL_STATE)
    state, _, _ = settle(model, state)
    state[BOX_XY] = 0.0
    state[0] = 0.0
    return state


def record(sim, real, start, pushes, seed):
    """Do the pushes in `real` from rest & film them with Benchmark v1's camera
    (envs/noise.py: 2 mm & 1 degree per frame, 2 mm per push)."""
    path = sim.push(real, np.tile(start, (len(pushes.force_xy), 1)), pushes.pusher_xy, pushes.force_xy,
                    whole_path=True)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    xy, yaw = path[..., BOX_XY], yaw_of(path[..., BOX_QUAT])
    with np.errstate(invalid="ignore"):
        visible = np.logical_and.accumulate(np.linalg.norm(xy, axis=-1) < LOST_DISTANCE, axis=1)
    obs = np.concatenate([xy, np.sin(yaw)[..., None], np.cos(yaw)[..., None]], -1)[None]
    seen = noise.add_noise(obs, bv.NOISE_JITTER_MM, bv.NOISE_OFFSET_MM, seed=seed)[0].astype(float)
    pose = np.concatenate([seen[..., :2], np.arctan2(seen[..., 2], seen[..., 3])[..., None]], -1)
    return replace(pushes, seen=np.where(visible[..., None], pose, np.nan))


def push_seed(seed, k):
    """The camera's seed for push k of a step-by-step plan: one stream per push, away from
    every episode's own seed (all below 100,000)."""
    return 10_000_000 + 10 * seed + k


def calibration_pushes(sim, real_sim, real, start, estimate, row, seed):
    """The row's test pushes, made & filmed: (Pushes, runs simulated to choose them, None for
    a plan made up front)."""
    if row.push_plan not in STEP_PLANS:
        return record(real_sim, real, start, PUSH_PLANS[row.push_plan](sim, estimate, row.pushes, seed), seed), None
    return STEP_PLANS[row.push_plan](
        sim, estimate, row.pushes, seed,
        lambda push, k: record(real_sim, real, start, push, push_seed(seed, k)))


def outcome(state, moving, target):
    """Where the object came to rest: distance without & with Benchmark v1's tilt rule."""
    far = float(np.linalg.norm(state[BOX_XY] - target)) if np.isfinite(state).all() else math.inf
    over = bool(math.isfinite(far) and bv.tilt_of(state[BOX_QUAT]) > bv.TILT_LOST)
    lost = far >= LOST_DISTANCE or over
    return {"error": LOST_DISTANCE if lost else far, "lost": bool(lost), "over": over,
            "distance": min(far, LOST_DISTANCE), "moving": bool(moving)}


# --- the robot, calibrated once per reality ---------------------------------------------------------
class ScanRobotCalibrator(robot_cal.RobotCalibrator):
    """payoff.robot_cal's fit with the kit simulated as scans. `worlds` holds one ScanSim per
    kit object; the box simulator the parent builds for each object is ignored."""

    def __init__(self, worlds, **settings):
        super().__init__(**settings)
        self.worlds = worlds

    def _paths(self, units, j, obj, pushes, sim):
        return super()._paths(units, j, obj, pushes, self.worlds[j])


FIT = {"worlds_per_dim": robot_cal.WORLDS_PER_DIM, "restarts": robot_cal.RESTARTS}  # A19's budget


def kit_frictions(kit, seed):
    """The kit's hidden friction, drawn once per robot fit."""
    return np.random.default_rng([seed, 0]).uniform(*FRICTION, len(kit))


def film_kit(kit, sims, reality, seed, film=record):
    """[(known object, its filmed pushes)]: each kit object pushed KIT_PUSHES times in one
    reality. `film(sim, real, start, pushes, seed)` makes the recording. Leaves each sim's
    start at the object's observed resting pose."""
    recorded = []
    for j, (o, sim, mu) in enumerate(zip(kit, sims, kit_frictions(kit, seed))):
        known = robot_cal.KnownObject(tuple(o["size"]), o["mass_kg"], float(mu), tuple(o["com"][:2]))
        real = sim.model_with(scan_numbers(o, float(mu)), reality)
        start = rest_state(real)
        sim.start = sim.seen(start)
        pushes = random_pushes(sim, robot_cal.known_estimate(known), robot_cal.KIT_PUSHES, 10 * seed + j)
        recorded.append((known, film(sim, real, start, pushes, 10 * seed + j)))
    return recorded


def fit_robot(job):
    """Push each kit object KIT_PUSHES times in one reality, fit the robot. Friction (drawn) &
    center of mass (the scan's) of the kit are hidden & fitted alongside."""
    name, reality, kit, fit = job
    started, seed = time.perf_counter(), fit_seed(name)
    sims = [ScanSim(o) for o in kit]
    try:
        recorded = film_kit(kit, sims, reality, seed)
        calibrator = ScanRobotCalibrator(sims, seed=seed, **fit)
        fitted = calibrator.fit(recorded)
    finally:
        for s in sims:
            s.close()
    return {"name": name, "true": asdict(reality), "fitted": asdict(fitted), "loss": calibrator.best_loss,
            "worlds": calibrator.worlds_used, "seconds": time.perf_counter() - started}


def robot_fits(names, kit, processes, fit=None, path=os.path.join(DATA, "robots.json")):
    """{reality name: fitted Reality}. Cached under everything that decides the answer."""
    fit = fit or FIT
    key = lambda n: json.dumps([n, asdict(reality_of(n)), [o["scan"] for o in kit], fit], sort_keys=True)  # noqa: E731
    cache = json.load(open(path)) if os.path.exists(path) else {}
    jobs = [(n, reality_of(n), kit, fit) for n in names if key(n) not in cache]
    if jobs:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with multiprocessing.get_context("spawn").Pool(min(processes, len(jobs))) as pool:
            for r in pool.imap_unordered(fit_robot, jobs):
                cache[key(r["name"])] = r
                with open(path, "w") as f:
                    json.dump(cache, f)
                print(f"  robot fitted in '{r['name']}', {r['seconds']:.0f} s", flush=True)
    return {n: Reality(**cache[key(n)]["fitted"]) for n in names}


def known_robot(row, reality, fitted):
    """The settings the row's planning world gets. `fitted` may also be {name: Reality}: several
    robot calibrations, which rows pick by name (C18)."""
    if isinstance(fitted, dict) and row.robot in fitted:
        return fitted[row.robot]
    return {"nothing": SAME, "calibrated": fitted, "everything": reality,
            "true": replace(SAME, **{n: getattr(reality, n) for n in ROBOT_SETTINGS})}[row.robot]


# --- one episode ------------------------------------------------------------------------------------
def draw_episode(seed):
    """Friction & target, from C6's & v1's streams at new seeds."""
    rng = np.random.default_rng([seed, 0])
    friction = float(rng.uniform(*FRICTION))
    distance, direction = rng.uniform(*TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
    return friction, distance * np.array([math.cos(direction), math.sin(direction)])


def play_row(sim, real_sim, real, start, target, true, obj, row, seed, config):
    """Calibrate if the row pushes, plan in `sim`, push in `real`. Open loop: both pushes
    planned up front, 1 s apart. Closed loop: push, wait for rest, look, re-plan, push."""
    seen = getattr(sim, "seen", None) or (lambda state: bv.seen_as_box(sim, state))
    estimate, worlds, extra = ro.starting_estimate(row.start, true, obj), 0, {}
    if row.pushes:
        pushes, choosing = calibration_pushes(sim, real_sim, real, start, estimate, row, seed)
        calibrate = CALIBRATORS[row.calibrator](sim, row, seed)
        estimate = calibrate(estimate, pushes)
        worlds = getattr(calibrate, "worlds_used", 0)
        if choosing is not None:
            extra["choosing_runs"] = choosing
        if hasattr(calibrate, "kept_start"):
            extra["kept_start"] = calibrate.kept_start
        if hasattr(calibrate, "belief"):  # the tested std
            extra["std"] = {n: p.std for n, p in estimate.params.items()}
    belief, _ = make_belief(sim, Condition("mean planning"), estimate, None, None)
    rng = np.random.default_rng([seed, 1])
    commands, _ = plan(sim, belief, start_state(sim), target, TARGET_YAW, config, rng)
    ended, _, moving = settle(real, execute(real_sim, real, start, commands))
    out = {"open": outcome(ended, moving, target)}
    state, waited = start, 0.0
    for k in range(config.n_pushes):
        if k:
            now = outcome(state, moving, target)  # a rolling object may turn over & go on
            if now["distance"] >= LOST_DISTANCE or (now["over"] and obj["class"] != "rolls"):
                break
            commands, _ = plan(sim, belief, seen(state), target, TARGET_YAW, config, rng,
                               n_pushes=config.n_pushes - k)
        state, wait, moving = settle(real, execute(real_sim, real, state, commands[:1]))
        waited += wait
    out["closed"] = outcome(state, moving, target)
    return {**out, "waited": waited, "worlds": worlds,
            "believed": {n: p.mean for n, p in estimate.params.items()}, **extra}


def run_job(job):
    """One object in one reality: job = (object, reality's name, fitted robot, seeds, rows)."""
    obj, name, fitted, seeds, rows = job
    reality, config = reality_of(name), ro.planner_config(obj["size"])
    worlds = {"scan": ScanSim(obj), "box": Simulator(nthread=1, size=obj["size"])}
    real_sim, out = ScanSim(obj), []
    if obj["class"] == "rolls":
        worlds["scan"].tilt_lost = math.inf  # turning over is how it moves
    try:
        for seed in seeds:
            friction, target = draw_episode(seed)
            real, true = real_sim.model_with(scan_numbers(obj, friction), reality), true_numbers(obj, friction)
            start = rest_state(real)
            worlds["scan"].start = worlds["scan"].seen(start)
            episode = {"seed": seed, "object": obj["scan"], "class": obj["class"], "set": obj["set"],
                       "reality": name, "true": true, "do_nothing": float(np.linalg.norm(target)), "rows": {}}
            for row in rows:
                sim = worlds[row.world]
                sim.reality = known_robot(row, reality, fitted)
                began = time.perf_counter()
                episode["rows"][row.name] = play_row(sim, real_sim, real, start, target, true, obj, row, seed, config)
                episode["rows"][row.name]["seconds"] = time.perf_counter() - began
            out.append(episode)
        return out
    finally:
        for s in (*worlds.values(), real_sim):
            s.close()


# --- the design ---------------------------------------------------------------------------------------
FIXED_DRAWS = 2
SEED_OFFSET = 500  # Benchmark v1 used draws 0 to 29


def seeds_of(obj, first, n):
    return [1000 * obj["id"] + SEED_OFFSET + d for d in range(first, first + n)]


def make_jobs(objects, fits, draws=1, fixed_draws=FIXED_DRAWS):
    """Every object meets every random reality `draws` times (all rows, a new friction & target
    each) & every fixed one `fixed_draws` times (FIXED_ROWS, the same draws in all four)."""
    jobs = [(o, f"random {k}", fits[f"random {k}"], seeds_of(o, k * draws, draws), ROWS)
            for o in objects for k in range(N_RANDOM)]
    return jobs + [(o, name, fits[name], seeds_of(o, 100, fixed_draws), FIXED_ROWS)
                   for o in objects for name in FIXED]


def run_jobs(jobs, processes):
    started, results = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for i, episodes in enumerate(pool.imap(run_job, jobs)):
            results += episodes
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1} of {len(jobs)} jobs, {time.perf_counter() - started:.0f} s", flush=True)
    return results


def self_check(objects, draws, processes):
    """No mismatch & true numbers on the sliding class. Returns (open-loop, closed-loop errors in
    m, number lost in either)."""
    sliders = [o for o in objects if o["class"] == "slides"]
    results = run_jobs([(o, "no mismatch", SAME, seeds_of(o, 200, draws), (Row("truth", "truth", "nothing"),))
                        for o in sliders], processes)
    rows = [e["rows"]["truth"] for e in results]
    for o in sliders:
        mine = [r for e, r in zip(results, rows) if e["object"] == o["scan"]]
        print(f"  {o['scan']}: open {[round(100 * r['open']['error'], 1) for r in mine]} cm, "
              f"closed {[round(100 * r['closed']['error'], 1) for r in mine]} cm")
    errors = [np.array([r[m]["error"] for r in rows]) for m in ("open", "closed")]
    return *errors, sum(r[m]["lost"] for r in rows for m in ("open", "closed"))


# --- report ----------------------------------------------------------------------------------------------
def view(results, kind, names=None):
    """One class's episodes in the shape payoff.real_objects's tables read. Rolling objects are
    scored without the tilt rule; "not pushing" becomes a row."""
    value = "distance" if kind == "rolls" else "error"
    out = []
    for e in results:
        if e["class"] != kind or (names and e["reality"] not in names):
            continue
        rows = {STILL: {m + s: v for m in ("open", "closed") for s, v in (("", e["do_nothing"]), ("_lost", False))}}
        for name, r in e["rows"].items():
            rows[name] = {"worlds": r["worlds"], "believed": r["believed"],
                          "choosing_runs": r.get("choosing_runs", 0)}
            for m in ("open", "closed"):
                rows[name].update({m: r[m][value], m + "_lost": r[m][value] >= LOST_DISTANCE,
                                   m + "_over": r[m]["over"], m + "_moving": r[m]["moving"]})
        out.append({**e, "rows": rows})
    return out


def over_table(results, rows, kind):
    """Yes or no: turned over (tips: knocked over; rolls: rolled), & still moving after REST_CAP."""
    word = "knocked over" if kind == "tips" else "turned by more than 30 degrees"
    lines = [f"| planned with | open-loop {word} | still moving | closed-loop {word} | still moving |",
             "|---|---|---|---|---|"]
    for row in rows:
        cells = []
        for m in ("open", "closed"):
            over = ro.errors(results, row.name, m + "_over")
            low, high = metrics.bootstrap_ci(over, np.mean)
            cells += [f"{over.mean():.0%} [{low:.0%}, {high:.0%}]", f"{ro.errors(results, row.name, m + '_moving').mean():.0%}"]
        lines.append(f"| {row.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def reality_table(results, names, rows):
    """Median open-loop & closed-loop error in each reality, cm."""
    lines = ["| reality | " + " | ".join(r.name for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for name in names:
        mine = [e for e in results if e["reality"] == name]
        if mine:
            lines.append(f"| {name} | " + " | ".join(
                " / ".join(f"{100 * np.median(ro.errors(mine, r.name, m)):.1f}" for m in ("open", "closed"))
                for r in rows) + " |")
    return "\n".join(lines)


def cost_table(results, rows):
    """Simulated runs (one push in one world) per episode before the plan is made: `worlds`
    in the parameter table counts parameter sets, each run through every push, & leaves out
    what choosing the pushes cost."""
    lines = ["| planned with | runs to choose the pushes | runs to calibrate | together |", "|---|---|---|---|"]
    for row in rows:
        if row.pushes:
            choose = ro.by_object(results, lambda e: e["rows"][row.name]["choosing_runs"]).mean()
            fit = ro.by_object(results, lambda e: e["rows"][row.name]["worlds"]).mean() * row.pushes
            lines.append(f"| {row.name} | {choose:.0f} | {fit:.0f} | {choose + fit:.0f} |")
    return "\n".join(lines)


def class_table(objects):
    lines = ["| object | set | mass, g | size at rest, cm | tip ratio | height change | class |", "|---|---|---|---|---|---|---|"]
    for o in objects:
        size = " x ".join(f"{100 * s:.1f}" for s in o["size"])
        change = "" if o["roundness"] is None else f"{o['roundness']:.0%}"
        lines.append(f"| {o['name']} | {o.get('set', 'kit')} | {1000 * o['mass_kg']:.0f} | {size} | "
                     f"{o['tip_ratio']:.2f} | {change} | {o['class']} |")
    return "\n".join(lines)


def robot_table(fits):
    names = robot_cal.ROBOT
    lines = ["| reality | " + " | ".join(f"{n}, true -> fitted" for n in names) + " |", "|---|" + "---|" * len(names)]
    for name, fit in fits.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{getattr(REALITIES[name], n):.2f} -> {getattr(fit, n):.2f}" for n in names) + " |")
    return "\n".join(lines)


def report(results, objects, fits):
    randoms, comparisons = [n for n in REALITIES if n not in FIXED], COMPARISONS
    print("\n### Objects\n\n" + class_table(objects) + "\n\n### Robot fits\n\n" + robot_table(fits))
    for kind in ("slides", "tips", "rolls"):
        some, fixed = view(results, kind, randoms), view(results, kind, FIXED)
        mine = [o for o in objects if o["class"] == kind]
        if not some:
            continue
        print(f"\n## {kind}: {len(mine)} objects\n\n### Random realities\n\n{ro.error_table(some, ROWS)}\n\n"
              f"{ro.difference_table(some, comparisons)}\n\n{ro.parameter_table(some, ROWS)}\n\n{cost_table(some, ROWS)}")
        if kind != "slides":
            print("\n" + over_table(some, ROWS, kind))
        print(f"\n### Fixed realities, median open / closed, cm\n\n{reality_table(fixed, FIXED, FIXED_ROWS)}"
              f"\n\n### Each random reality, median open / closed, cm\n\n{reality_table(some, randoms, ROWS)}"
              f"\n\n### Open-loop mean per object, cm\n\n{ro.object_table(some, mine, ROWS)}")
        for which in ("v1", "C6"):
            part = [e for e in some if e["set"] == which]
            if part:
                print(f"\n### {kind}, only the {which} set\n\n{ro.difference_table(part, [comparisons[i] for i in MAIN])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--classes", action="store_true", help="the objects, kit & their classes only")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--time", action="store_true", help="1 random & the fixed realities, timing only")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--draws", type=int, default=1, help="draws per object & random reality")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(DATA, "results.json"))
    a = ap.parse_args(argv)
    started = time.perf_counter()
    objects = load_objects(a.only)
    if a.self_check:
        opened, closed, lost = self_check(objects, 5, a.processes)
        ok = max(np.median(opened), np.median(closed)) < 0.02 and lost == 0
        print(f"{len(opened)} episodes: median open {100 * np.median(opened):.2f} cm, closed "
              f"{100 * np.median(closed):.2f} cm; mean {100 * opened.mean():.2f} & {100 * closed.mean():.2f}; "
              f"worst {100 * opened.max():.1f} & {100 * closed.max():.1f}; lost {lost}: "
              + ("PASS" if ok else "FAIL"))
        return
    if a.time:
        for o in objects:
            for name, rows in (("random 0", ROWS), ("no mismatch", FIXED_ROWS)):
                e = run_job((o, name, SAME, seeds_of(o, 900, 1), rows))[0]
                took = {n: round(r["seconds"], 1) for n, r in e["rows"].items()}
                print(f"{o['scan']}, {len(rows)} rows: {sum(took.values()):.1f} s: {took}")
        return
    kit = load_kit()
    if a.classes:
        print(class_table(objects) + "\n\nKit:\n\n" + class_table(kit))
        return
    fits = robot_fits(list(REALITIES), kit, a.processes)
    results = run_jobs(make_jobs(objects, fits, a.draws), a.processes)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"{len(objects)} objects, {len(results)} episodes, {(time.perf_counter() - started) / 60:.1f} "
          f"minutes; raw results in {a.out}")
    report(results, objects, fits)


if __name__ == "__main__":
    main()
