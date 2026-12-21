"""A21: does calibrating the center of mass pay when it is off-center?

Rules: `docs/a21_rules.md` (committed before anything was scored).

MIT Push's recorded pusher paths (C13's folds) push a *simulated* rect1 whose
center of mass is off-center (10 to 35 mm, one per fold). Two realities: the
calibrators' own simulator ("same") & one with a contact change ("gap").
"gap" has C10's friction cones reversed; the rerun (rules, addendum) has C10's
direction: calibrators elliptic, reality elliptic ("same_c10") or C10's
pyramidal one ("gap_c10").
A20's friction guesses, calibrators & push sets (random / chosen) are reused.

    uv run python -m payoff.bench_a21 score
    uv run python -m payoff.bench_a21 rerun     # same_c10 & gap_c10
"""

import argparse
import json
import math
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from payoff import a12_editor as ae
from payoff import bench_a8 as a8
from payoff import bench_a20 as a20
from payoff import bench_c13 as c13
from physest.datasets import mitpush as mp

REALITIES = ("same", "gap")
RERUN = ("same_c10", "gap_c10")
CAL_CONE = {"same": "pyramidal", "gap": "pyramidal", "same_c10": "elliptic", "gap_c10": "elliptic"}
NOISE = np.array([0.0005, 0.0005, math.radians(0.5)])   # m, m, rad per frame
A20_RESULTS = Path("data/a20/results.json")
OUT = {"score": Path("data/a21/results.json"), "rerun": Path("data/a21/rerun.json")}
CALS, SETS = a20.CALS, a20.SETS


def true_com(fold):
    rng = np.random.default_rng([21, fold])
    r, a = rng.uniform(0.010, 0.035), rng.uniform(0, 2 * math.pi)
    return np.array([r * math.cos(a), r * math.sin(a)])


def truth(fold):
    return np.array([*ae.MEASURED[:2], *true_com(fold)])


def reality_world(theta, reality):
    with ae.calibrator_cone(CAL_CONE[reality]):
        body, contact = ae.world(theta)
    if reality in ("gap", "gap_c10"):
        contact = replace(contact, pusher_friction=2 * contact.pusher_friction, condim=4,
                          torsional=0.005, cone="elliptic" if reality == "gap" else "pyramidal")
    return body, contact


def reality_pose(theta, reality, tip, frames):
    body, contact = reality_world(theta, reality)
    return ae.safe_replay(body, contact, tip, frames)


def recorded(theta, reality, tips, rng):
    """mitpush.Push records of the "real" block on these pusher paths, with camera noise."""
    out = []
    for tip in tips:
        fr = ae.frames_of(tip)
        pose = reality_pose(theta, reality, tip, fr) + rng.normal(size=(len(fr), 3)) * NOISE
        obj = np.column_stack([np.concatenate([[0.0], fr]), np.vstack([np.zeros(3), pose])])
        out.append(mp.Push("simulated", tip, obj))
    return out


def particle_com(pushes, guess):
    unit, theta = a20.particles(guess)
    total = np.zeros(a8.N_PART)
    for p in pushes:
        real = p.object_at(ae.frames_of(p.tip))
        total += a8.loss_to(np.stack([ae.poses(t, [p.tip])[0] for t in theta]), real)
    belief = a8.belief_after(total)
    return a20.full(guess, -a20.COM + (belief @ unit) * 2 * a20.COM)


def final_error(pred_theta, real_final, tip):
    body, contact = ae.world(pred_theta)
    return c13.pose_errors(ae.safe_replay(body, contact, tip, [tip[-1, 0]])[0], real_final)


def run_fold(args):
    import torch
    torch.set_num_threads(1)
    index, fold, a20_sets, zip_path, realities = args
    z = mp.PushZip(zip_path)
    editor = ae.load(str(a8.CKPT))
    th_true = truth(index)
    test_tips = [z.load(n).tip for n in fold["test"]]
    t0 = time.time()
    out = {"fold": index, "truth": th_true.tolist(), "thetas": {}, "rows": {}}
    for reality in realities:
        with ae.calibrator_cone(CAL_CONE[reality]):
            out["thetas"][reality], out["rows"][reality] = run_reality(
                index, th_true, reality, test_tips, a20_sets, z, editor)
    out["seconds"] = time.time() - t0
    return out


def run_reality(index, th_true, reality, test_tips, a20_sets, z, editor):
    """(numbers found, held-out errors) of every row in one reality."""
    finals = [reality_pose(th_true, reality, t, [t[-1, 0]])[0] for t in test_tips]
    thetas = {}
    for g in a20.GUESSES:
        thetas[f"{g}_nofit"] = a20.full(g, (0.0, 0.0))
        thetas[f"{g}_truth"] = th_true if g == "measured" else a20.full(g, th_true[2:])
        for s in SETS:
            tips = [z.load(n).tip for n in a20_sets[g][s]]
            pushes = recorded(th_true, reality, tips, np.random.default_rng([21, index, 1]))
            thetas[f"{g}_cma_{s}"], _ = a20.cma_com(pushes, g, index)
            thetas[f"{g}_editor_{s}"] = a20.editor_com(editor, pushes, g)
            thetas[f"{g}_particle_{s}"] = particle_com(pushes, g)
    return ({k: [float(x) for x in v] for k, v in thetas.items()},
            [{k: final_error(th, f, t) for k, th in thetas.items()}
             for t, f in zip(test_tips, finals)])


def ci(results, reality, a, b):
    v = 1000 * np.array([np.mean([r[a][0] - r[b][0] for r in f["rows"][reality]]) for f in results])
    lo, hi = c13.bootstrap_ci(v, np.mean, seed=c13.SEED, n_boot=c13.N_BOOT)
    return f"{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def tables(results):
    out = []
    for reality in results[0]["rows"]:
        rows = [r for f in results for r in f["rows"][reality]]
        out += [f"### reality: {reality}", "", "| row | position, mm: median | mean | angle, deg: median | mean "
                "| CoM error, mm: median [min, max] | within 10 mm |", "|---|---|---|---|---|---|---|"]
        for g in a20.GUESSES:
            for key in [f"{g}_nofit", f"{g}_truth"] + [f"{g}_{c}_{s}" for c in CALS for s in SETS]:
                pos = 1000 * np.array([r[key][0] for r in rows])
                ang = np.degrees([r[key][1] for r in rows])
                err = 1000 * np.array([np.linalg.norm(np.array(f["thetas"][reality][key][2:]) - f["truth"][2:])
                                       for f in results])
                out.append(f"| {key} | {np.median(pos):.2f} | {pos.mean():.2f} | {np.median(ang):.2f} "
                           f"| {ang.mean():.2f} | {np.median(err):.1f} [{err.min():.1f}, {err.max():.1f}] "
                           f"| {int((err <= 10).sum())} |")
        out += ["", "| first minus second, per-fold means | position, mm |", "|---|---|"]
        for g in a20.GUESSES:
            for c in CALS:
                for s in SETS:
                    out.append(f"| {g}_{c}_{s} minus {g}_nofit | {ci(results, reality, f'{g}_{c}_{s}', f'{g}_nofit')} |")
            out.append(f"| {g}_truth minus {g}_nofit | {ci(results, reality, f'{g}_truth', f'{g}_nofit')} |")
            for c in CALS:
                out.append(f"| {g}_{c}_O minus {g}_{c}_R | {ci(results, reality, f'{g}_{c}_O', f'{g}_{c}_R')} |")
            for c in ("cma", "particle"):
                out.append(f"| {g}_{c}_O minus {g}_editor_O | {ci(results, reality, f'{g}_{c}_O', f'{g}_editor_O')} |")
        out.append("")
    com = 1000 * np.array([np.linalg.norm(f["truth"][2:]) for f in results])
    out.append(f"True centers of mass: {np.median(com):.1f} mm from the center (median), {com.min():.1f} to {com.max():.1f}.")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["score", "rerun"])
    ap.add_argument("--zip", default=a8.ZIP)
    ap.add_argument("--processes", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    _, folds, _, _ = a8.setup(args.zip)
    a20_sets = {r["fold"]: r["sets"] for r in json.loads(A20_RESULTS.read_text())}
    realities = REALITIES if args.step == "score" else RERUN
    with Pool(args.processes) as p:
        results = p.map(run_fold, [(i, f, a20_sets[i], args.zip, realities) for i, f in enumerate(folds)])
    OUT[args.step].parent.mkdir(parents=True, exist_ok=True)
    OUT[args.step].write_text(json.dumps(results, indent=1))
    print(tables(results))
    print(f"\n{(time.time() - t0) / 60:.1f} min on {args.processes} processes")


if __name__ == "__main__":
    main()
