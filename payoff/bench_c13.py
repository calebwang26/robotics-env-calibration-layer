"""C13: how large is the real contact gap? MuJoCo against real pushes from MIT Push.

Rules: `docs/c13_rules.md` (committed before anything was scored).

For each of N_FOLDS draws ("folds") of the same object (rect1 on plywood):
K_TRAIN training pushes & N_TEST held-out pushes of other push types. Each
held-out push is replayed in MuJoCo (`envs/planar_replay.py`, the robot's
recorded pusher path) under four conditions, & its predicted final object pose
is compared with what Vicon saw:

  (a) defaults   MuJoCo's defaults for every contact setting, the dataset's mass
  (b) fit        CMA-ES fit of both frictions & the center of mass on the fold's
                 training pushes (mass known)
  (c) fit+contact  as (b) plus contact softness (solref, solimp) & torsional &
                 rolling friction (condim 6), the same budget
  (d) measured   the dataset's own friction measurements, nothing fitted

Two reference rows need no simulator: "does not move" & "repeat floor" (the
mean outcome of other repeats of the same push type: the best a deterministic
simulator could do, roughly).

Run:  uv run python -m payoff.bench_c13 [--processes 7]
Time: uv run python -m payoff.bench_c13 --time   (calibrates fold 0's training
      pushes only; scores nothing)
"""

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cma
import numpy as np

from envs.planar_replay import Body, Contact, replay
from payoff.metrics import bootstrap_ci
from physest.datasets import mitpush as mp

SEED = 0
N_FOLDS = 20
K_TRAIN = 5
N_TEST = 30
FLOOR_REPEATS = 20     # other repeats averaged for the repeat floor
WORLDS = 600           # CMA-ES budget per fold & condition (rounded up to a whole generation)
N_FRAMES = 10          # frames per push compared in the training loss
YAW_WEIGHT = 0.05      # m per rad, as payoff/calibrate.py
LOSS_CAP = 0.05        # m: a frame further off, or blown up, counts as this far
N_BOOT = 4000
OUT = Path("data/c13/results.json")

OBJECT, SURFACE = "rect1", "plywood"
BODY = Body(mp.OBJECTS[OBJECT]["size"], mp.THICKNESS, mp.OBJECTS[OBJECT]["mass"],
            pusher_radius=mp.PUSHER_RADIUS)
HALF = BODY.size[0] / 2
COM_RANGE = 0.9 * HALF  # +-, as scenes.builder.COM_MAX_FRACTION

# (name, low, high, log scale?) per searched number, in search order.
FIT_B = [("table_friction", 0.05, 1.5, True), ("pusher_friction", 0.05, 1.5, True),
         ("com_x", -COM_RANGE, COM_RANGE, False), ("com_y", -COM_RANGE, COM_RANGE, False)]
FIT_C = FIT_B + [("timeconst", 0.004, 0.1, True), ("dampratio", 0.1, 3.0, True),
                 ("dmin", 0.5, 0.99, False), ("dmax", 0.5, 0.999, False),
                 ("width", 1e-4, 1e-2, True), ("torsional", 1e-5, 0.05, True),
                 ("rolling", 1e-6, 1e-2, True)]
DEFAULTS = {"table_friction": 1.0, "pusher_friction": 1.0, "com_x": 0.0, "com_y": 0.0,
            "timeconst": 0.02, "dampratio": 1.0, "dmin": 0.9, "dmax": 0.95, "width": 0.001,
            "torsional": 0.005, "rolling": 0.0001}


def world(params, contact_fit):
    """{name: value} -> (Body, Contact). contact_fit: condition (c)'s condim 6 & softness."""
    p = {**DEFAULTS, **params}
    contact = Contact(table_friction=p["table_friction"], pusher_friction=p["pusher_friction"])
    if contact_fit:
        contact = replace(contact, torsional=p["torsional"], rolling=p["rolling"], condim=6,
                          solref=(p["timeconst"], p["dampratio"]),
                          solimp=(p["dmin"], p["dmax"], p["width"], 0.5, 2.0))
    return replace(BODY, com=(p["com_x"], p["com_y"])), contact


def to_params(unit, spec):
    out = {}
    for u, (name, low, high, log) in zip(unit, spec):
        out[name] = (math.exp(math.log(low) + u * (math.log(high) - math.log(low))) if log
                     else low + u * (high - low))
    return out


def to_unit(params, spec):
    out = []
    for name, low, high, log in spec:
        v = params[name]
        out.append((math.log(v) - math.log(low)) / (math.log(high) - math.log(low)) if log
                   else (v - low) / (high - low))
    return np.clip(out, 0.01, 0.99)


def frames_of(push):
    return push.tip[-1, 0] * np.arange(1, N_FRAMES + 1) / N_FRAMES


def path_loss(body, contact, pushes):
    """Mean squared mismatch over N_FRAMES frames of every push (x, y & YAW_WEIGHT x angle)."""
    total = []
    for p in pushes:
        fr = frames_of(p)
        diff = replay(body, contact, p.tip, fr) - p.object_at(fr)
        diff[:, 2] *= YAW_WEIGHT
        sq = np.nan_to_num((diff ** 2).sum(axis=1), nan=LOSS_CAP ** 2)
        total.append(np.minimum(sq, LOSS_CAP ** 2))
    return float(np.mean(total))


def calibrate(pushes, spec, contact_fit, seed, worlds=WORLDS):
    """CMA-ES from MuJoCo's defaults; returns (best params, loss, worlds used)."""
    es = cma.CMAEvolutionStrategy(to_unit(DEFAULTS, spec), 0.3,
                                  {"bounds": [0, 1], "seed": seed + 1, "verbose": -9,
                                   "maxfevals": worlds})
    while not es.stop():
        units = es.ask()
        es.tell(units, [path_loss(*world(to_params(u, spec), contact_fit), pushes) for u in units])
    return to_params(es.result.xbest, spec), float(es.result.fbest), int(es.result.evaluations)


def final_errors(predicted, push):
    """(position error m, angle error rad) of a predicted final pose against the
    real one; a blown-up prediction counts as the object not moving."""
    return pose_errors(predicted, push.final())


def pose_errors(predicted, real):
    predicted = np.asarray(predicted, dtype=float)
    if not np.all(np.isfinite(predicted)):
        predicted = np.zeros(3)
    d_angle = (predicted[2] - real[2] + math.pi) % (2 * math.pi) - math.pi
    return float(np.linalg.norm(predicted[:2] - real[:2])), abs(float(d_angle))


def draw_folds(names, skip, seed=SEED):
    """The fixed subset: side-0 pushes of the validation set minus the flagged ones,
    grouped by push type; each fold draws K_TRAIN + N_TEST different types & one
    repeat of each. Also FLOOR_REPEATS other repeats per test push."""
    types = defaultdict(list)
    for n in names:
        if mp.parse_name(n)["side"] == 0 and n not in skip:
            types[mp.push_type(n)].append(n)
    keys = sorted(types)
    rng = np.random.default_rng(seed)
    folds = []
    for _ in range(N_FOLDS):
        order = rng.permutation(len(keys))[:K_TRAIN + N_TEST]
        chosen = [sorted(types[keys[i]]) for i in order]
        picks = [reps[rng.integers(len(reps))] for reps in chosen]
        floor = []
        for reps, pick in zip(chosen[K_TRAIN:], picks[K_TRAIN:]):
            others = [r for r in reps if r != pick]
            floor.append([others[i] for i in rng.permutation(len(others))[:FLOOR_REPEATS]])
        folds.append({"train": picks[:K_TRAIN], "test": picks[K_TRAIN:], "floor": floor})
    return folds


def run_fold(args):
    index, fold, zip_path, worlds = args
    z = mp.PushZip(zip_path)
    train = [z.load(n) for n in fold["train"]]
    test = [z.load(n) for n in fold["test"]]
    t0 = time.time()
    fit_b, loss_b, used_b = calibrate(train, FIT_B, False, index, worlds)
    fit_c, loss_c, used_c = calibrate(train, FIT_C, True, index, worlds)
    worlds_by = {"a_defaults": world({}, False),
                 "b_fit": world(fit_b, False),
                 "c_fit_contact": world(fit_c, True),
                 "d_measured": world(MEASURED, False)}
    rows = []
    for push, floor_names in zip(test, fold["floor"]):
        row = {"name": push.name, "travel": push.travel(), "real": push.final().tolist()}
        for cond, (body, contact) in worlds_by.items():
            row[cond] = final_errors(replay(body, contact, push.tip, [push.tip[-1, 0]])[0], push)
        row["no_motion"] = final_errors(np.zeros(3), push)
        # C10's invented contact change, measured on this real pusher path: the
        # planner's contact vs C10's reality, both with the measured frictions.
        planner, c10 = (replay(b, c, push.tip, [push.tip[-1, 0]])[0] for b, c in C10_WORLDS)
        row["c10_gap"] = pose_errors(planner, c10)
        others = np.array([z.load(n).final() for n in floor_names])
        row["repeat_floor"] = final_errors(others.mean(axis=0), push)
        rows.append(row)
    return {"fold": index, "fit_b": fit_b, "fit_c": fit_c, "loss_b": loss_b, "loss_c": loss_c,
            "worlds_b": used_b, "worlds_c": used_c, "seconds": time.time() - t0, "rows": rows}


MEASURED = {"table_friction": mp.SURFACE_FRICTION[SURFACE][1], "pusher_friction": mp.PUSHER_FRICTION}
# C10 (payoff/bench_v1.py): the planner's contact (pusher 0.3, condim 3, elliptic cone)
# against reality's (pusher 0.5, condim 4 with spinning friction 0.005, pyramidal cone).
C10_WORLDS = [(BODY, Contact(table_friction=MEASURED["table_friction"], pusher_friction=0.3,
                             cone="elliptic")),
              (BODY, Contact(table_friction=MEASURED["table_friction"], pusher_friction=0.5,
                             condim=4, torsional=0.005, cone="pyramidal"))]

CONDITIONS = [("a_defaults", "(a) MuJoCo defaults, true mass"),
              ("b_fit", "(b) CMA-ES: frictions & center of mass"),
              ("c_fit_contact", "(c) as (b) + contact softness, torsional & rolling"),
              ("d_measured", "(d) dataset's measured friction, nothing fitted"),
              ("no_motion", "reference: the object does not move"),
              ("repeat_floor", "reference: mean of 20 other repeats (repeat floor)"),
              ("c10_gap", "reference: C10's invented contact change (sim vs sim)")]
PAIRS = [("b_fit", "a_defaults"), ("c_fit_contact", "b_fit"), ("d_measured", "a_defaults"),
         ("b_fit", "d_measured")]


def tables(results):
    rows = [r for f in results for r in f["rows"]]
    lines = ["| condition | position error, mm: median | mean | % of push travel: median | mean "
             "| angle error, deg: median | mean |", "|---|---|---|---|---|---|---|"]
    for key, label in CONDITIONS:
        pos = np.array([r[key][0] for r in rows]) * 1000
        pct = 100 * pos / (1000 * np.array([r["travel"] for r in rows]))
        ang = np.degrees([r[key][1] for r in rows])
        lines.append(f"| {label} | {np.median(pos):.2f} | {pos.mean():.2f} | {np.median(pct):.1f} "
                     f"| {pct.mean():.1f} | {np.median(ang):.2f} | {ang.mean():.2f} |")
    lines += ["", "| difference (first minus second), per-fold mean | position, mm | angle, deg |",
              "|---|---|---|"]
    for a, b in PAIRS:
        pos = 1000 * np.array([np.mean([r[a][0] - r[b][0] for r in f["rows"]]) for f in results])
        ang = np.degrees([np.mean([r[a][1] - r[b][1] for r in f["rows"]]) for f in results])
        lp, hp = bootstrap_ci(pos, np.mean, seed=SEED, n_boot=N_BOOT)
        la, ha = bootstrap_ci(ang, np.mean, seed=SEED, n_boot=N_BOOT)
        lines.append(f"| {a} minus {b} | {pos.mean():.2f} [{lp:.2f}, {hp:.2f}] "
                     f"| {ang.mean():.2f} [{la:.2f}, {ha:.2f}] |")
    real = np.array([r["real"] for r in rows])
    lines += ["", f"Held-out pushes: {len(rows)} ({len(results)} folds). Real object travel: median "
              f"{1000 * np.median(np.linalg.norm(real[:, :2], axis=1)):.2f} mm, angle median "
              f"{np.median(np.abs(np.degrees(real[:, 2]))):.2f} deg; push travel median "
              f"{1000 * np.median([r['travel'] for r in rows]):.2f} mm."]
    lines += ["", "| fitted (median over folds [min, max]) | (b) | (c) |", "|---|---|---|"]
    for name, *_ in FIT_C:
        cells = []
        for fit in ("fit_b", "fit_c"):
            v = [f[fit][name] for f in results if name in f[fit]]
            cells.append(f"{np.median(v):.4g} [{min(v):.3g}, {max(v):.3g}]" if v else "")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=7)
    ap.add_argument("--zip", default=str(mp.RAW_DIR / "rect1_json.zip"))
    ap.add_argument("--time", action="store_true", help="time fold 0's calibration only")
    args = ap.parse_args()
    z = mp.PushZip(args.zip)
    folds = draw_folds(z.names(), mp.unreliable(Path(args.zip).parent))
    if args.time:
        train = [z.load(n) for n in folds[0]["train"]]
        for spec, cf in ((FIT_B, False), (FIT_C, True)):
            t = time.time()
            _, _, used = calibrate(train, spec, cf, 0, worlds=48)
            print(f"{len(spec)} numbers: {(time.time() - t) / used:.3f} s per world of {K_TRAIN} pushes")
        return
    t = time.time()
    with Pool(args.processes) as pool:
        results = pool.map(run_fold, [(i, f, args.zip, WORLDS) for i, f in enumerate(folds)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"folds": folds, "results": results}, indent=1))
    print(tables(results))
    print(f"\n{(time.time() - t) / 60:.1f} min on {args.processes} processes; worlds used per fold "
          f"(b) {results[0]['worlds_b']}, (c) {results[0]['worlds_c']}")


if __name__ == "__main__":
    main()
