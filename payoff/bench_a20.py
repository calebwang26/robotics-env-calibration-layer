"""A20: friction fixed at a guess, only the center of mass calibrated (MIT Push).

Rules: `docs/a20_rules.md` (committed before anything was scored).

Two friction guesses (the dataset's measured friction; the middle of the search
range) x three center-of-mass calibrators (CMA-ES, A12's editor, a particle mean)
x two push sets (C13's random training pushes; 5 chosen offline by A8's rule for
the center of mass). Each predicts the fold's 30 held-out pushes.

    uv run python -m payoff.bench_a20 particles   # 2 guesses x 341 push types x 256 particles
    uv run python -m payoff.bench_a20 score       # the one scored run
"""

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import cma
import numpy as np

from payoff import a12_editor as ae
from payoff import bench_a8 as a8
from payoff import bench_c13 as c13
from physest.datasets import mitpush as mp

PART_SEED = 82
GUESSES = {"measured": ae.MEASURED[:2], "middle": ae.MIDDLE[:2]}
NO_FIT = {"measured": "d_measured", "middle": "g_middle"}
COM = c13.COM_RANGE
SIMS = Path("data/a20/particle_sims.npz")
OUT = Path("data/a20/results.json")
CALS = ("cma", "editor", "particle")
SETS = ("R", "O")


def particles(guess):
    """(unit com [N, 2], full theta [N, 4]) with friction at the guess."""
    unit = np.random.default_rng(PART_SEED).uniform(size=(a8.N_PART, 2))
    com = -COM + unit * 2 * COM
    theta = np.column_stack([np.tile(GUESSES[guess], (a8.N_PART, 1)), com])
    return unit, theta


def full(guess, com):
    return np.array([*GUESSES[guess], *com], dtype=float)


def sim_type(args):
    guess, tip = args
    _, theta = particles(guess)
    return np.stack([ae.poses(t, [tip])[0] for t in theta]).astype(np.float32)


def cma_com(pushes, guess, seed, worlds=c13.WORLDS):
    """CMA-ES on the center of mass alone, friction at the guess; C13's settings."""
    to_com = lambda u: -COM + np.clip(u, 0, 1) * 2 * COM
    es = cma.CMAEvolutionStrategy([0.5, 0.5], 0.3, {"bounds": [0, 1], "seed": seed + 1, "verbose": -9,
                                                    "maxfevals": worlds})
    while not es.stop():
        units = es.ask()
        es.tell(units, [c13.path_loss(*ae.world(full(guess, to_com(u))), pushes) for u in units])
    return full(guess, to_com(es.result.xbest)), int(es.result.evaluations)


def editor_com(editor, pushes, guess, rounds=ae.ROUNDS):
    """A12's editor; each round keeps its center of mass & puts friction back to the guess."""
    tips = [p.tip for p in pushes]
    real = np.stack([p.object_at(ae.frames_of(p.tip)) for p in pushes])
    base = {"obs_real": ae.observed(real)[None], "actions": np.stack([ae.actions(t) for t in tips])[None]}
    cur = full(guess, (0.0, 0.0))
    pose = ae.poses(cur, tips)
    best, best_loss = cur, np.inf
    for _ in range(rounds):
        ds = {**base, "obs_nom": ae.observed(pose)[None], "theta_nom": cur[None].astype(np.float32)}
        unit, _ = editor.predict_unit(ds)
        pred = ae.SPACE.from_unit(np.clip(unit[0], 0, 1))
        cur = full(guess, pred[2:])
        pose = ae.poses(cur, tips)
        loss = ae.loss_of(pose, real)
        if loss < best_loss:
            best, best_loss = cur, loss
    return best


def particle_com(z, names, guess):
    unit, theta = particles(guess)
    total = np.zeros(a8.N_PART)
    for n in names:
        p = z.load(n)
        real = p.object_at(ae.frames_of(p.tip))
        total += a8.loss_to(np.stack([ae.poses(t, [p.tip])[0] for t in theta]), real)
    belief = a8.belief_after(total)
    return full(guess, -COM + (belief @ unit) * 2 * COM)


def run_fold(args):
    import torch
    torch.set_num_threads(1)
    index, fold, zip_path = args
    z = mp.PushZip(zip_path)
    pool = ae.push_pool(z, mp.unreliable(Path(zip_path).parent))
    keys = [mp.push_type(r[0]) for r in pool]
    test_types = {mp.push_type(n) for n in fold["test"]}
    candidates = [k for k, key in enumerate(keys) if key not in test_types]
    reps = a8.fold_repeats(pool, index)
    editor = ae.load(str(a8.CKPT))
    with np.load(SIMS) as f:
        all_sims = {g: f[g] for g in GUESSES}
    t0 = time.time()
    sets, thetas = {}, {}
    for g in GUESSES:
        unit, _ = particles(g)
        dists = [a8.pair_loss(s) for s in all_sims[g]]
        chosen = a8.choose_offline(dists, candidates, unit)
        sets[g] = {"R": list(fold["train"]), "O": [reps[k] for k in chosen]}
        for s, names in sets[g].items():
            pushes = [z.load(n) for n in names]
            thetas[f"{g}_cma_{s}"], _ = cma_com(pushes, g, index)
            thetas[f"{g}_editor_{s}"] = editor_com(editor, pushes, g)
            thetas[f"{g}_particle_{s}"] = particle_com(z, names, g)
    thetas["a_defaults"], thetas["d_measured"], thetas["g_middle"] = ae.DEFAULTS, ae.MEASURED, ae.MIDDLE
    rows = []
    for n in fold["test"]:
        push = z.load(n)
        row = {"name": n}
        for key, th in thetas.items():
            body, contact = ae.world(th)
            row[key] = c13.final_errors(ae.safe_replay(body, contact, push.tip, [push.tip[-1, 0]])[0], push)
        rows.append(row)
    return {"fold": index, "sets": sets, "thetas": {k: [float(x) for x in v] for k, v in thetas.items()},
            "seconds": time.time() - t0, "rows": rows}


def tables(results):
    rows = [r for f in results for r in f["rows"]]
    keys = [(f"{g}_{c}_{s}", f"{g} friction, {c}, {'random' if s == 'R' else 'chosen'}")
            for g in GUESSES for c in CALS for s in SETS]
    keys += [("d_measured", "(d) measured friction, nothing fitted"),
             ("g_middle", "(g) middle of the ranges, nothing fitted"), ("a_defaults", "(a) MuJoCo defaults")]
    out = ["| row | position, mm: median | mean | angle, deg: median | mean |", "|---|---|---|---|---|"]
    for key, label in keys:
        pos = 1000 * np.array([r[key][0] for r in rows])
        ang = np.degrees([r[key][1] for r in rows])
        out.append(f"| {label} | {np.median(pos):.2f} | {pos.mean():.2f} | {np.median(ang):.2f} | {ang.mean():.2f} |")
    out += ["", "| first minus second, per-fold means | position, mm | angle, deg |", "|---|---|---|"]
    pairs = [(f"{g}_{c}_{s}", NO_FIT[g]) for g in GUESSES for c in CALS for s in SETS]
    pairs += [(f"{g}_{c}_O", f"{g}_{c}_R") for g in GUESSES for c in CALS]
    for a, b in pairs:
        out.append(f"| {a} minus {b} | {a8.diff_ci(results, a, b, 0)} | {a8.diff_ci(results, a, b, 1)} |")
    out += ["", "| center of mass found, mm from center: median [min, max] | folds within 10 mm |", "|---|---|"]
    for g in GUESSES:
        for c in CALS:
            for s in SETS:
                v = np.array([f["thetas"][f"{g}_{c}_{s}"] for f in results])
                com = 1000 * np.linalg.norm(v[:, 2:], axis=1)
                out.append(f"| {g}_{c}_{s}: {np.median(com):.1f} [{com.min():.1f}, {com.max():.1f}] "
                           f"| {int((com <= 10).sum())} of {len(v)} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["particles", "score"])
    ap.add_argument("--zip", default=a8.ZIP)
    ap.add_argument("--processes", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    z, folds, pool, _ = a8.setup(args.zip)
    if args.step == "particles":
        tips = [z.load(r[0]).tip for r in pool]
        out = {}
        with Pool(args.processes) as p:
            for g in GUESSES:
                out[g] = np.stack(p.map(sim_type, [(g, t) for t in tips]))
        SIMS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SIMS, **out)
        print(f"{ {g: s.shape for g, s in out.items()} } in {(time.time() - t0) / 60:.1f} min; blown up: "
              f"{ {g: int(np.isnan(s).any(axis=(2, 3)).sum()) for g, s in out.items()} }")
    else:
        with Pool(args.processes) as p:
            results = p.map(run_fold, [(i, f, args.zip) for i, f in enumerate(folds)])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1))
        print(tables(results))
        print(f"\n{(time.time() - t0) / 60:.1f} min on {args.processes} processes")


if __name__ == "__main__":
    main()
