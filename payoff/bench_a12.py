"""A12: Part A's editor on MIT Push's real pushes, against C13's conditions.

Rules: `docs/a12_rules.md` (committed before any training or scoring).

Steps (each reads what the one before wrote, under data/a12/ & checkpoints/):

    uv run python -m payoff.bench_a12 time       # timings only, nothing scored
    uv run python -m payoff.bench_a12 smoke      # 2,000 pairs, 2 epochs; editor thrown away
    uv run python -m payoff.bench_a12 generate   # 200,000 pairs
    uv run python -m payoff.bench_a12 train      # 30 epochs on the GPU
    uv run python -m payoff.bench_a12 score      # the one scored run

Scoring reruns C13's fold function (`bench_c13.run_fold`: conditions (a) to (d) &
the reference rows) & adds, on the same folds & held-out pushes:

    (e) editor from MuJoCo's defaults     (e1: its first round alone)
    (f) editor from the measured friction
    (g) the middle of the search ranges, nothing fitted
"""

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from envs.planar_replay import replay
from payoff import a12_editor as ae
from payoff import bench_c13 as c13
from payoff.metrics import bootstrap_ci
from physest.datasets import mitpush as mp

N_PAIRS = 200_000
PAIRS = Path("data/a12/pairs.npz")
CKPT = Path("checkpoints/a12_editor.pt")
OUT = Path("data/a12/results.json")
ZIP = str(mp.RAW_DIR / "rect1_json.zip")

CONDITIONS = [("a_defaults", "(a) MuJoCo defaults, true mass"),
              ("b_fit", "(b) CMA-ES: frictions & center of mass (600 worlds)"),
              ("c_fit_contact", "(c) as (b) + contact settings (605 worlds)"),
              ("d_measured", "(d) dataset's measured friction, nothing fitted"),
              ("e_editor", "(e) editor from defaults (6 worlds)"),
              ("e1_editor_round1", "(e1) editor from defaults, first round only (1 world)"),
              ("f_editor_measured", "(f) editor from measured friction (6 worlds)"),
              ("g_middle", "(g) middle of the search ranges, nothing fitted"),
              ("no_motion", "reference: the object does not move"),
              ("repeat_floor", "reference: mean of 20 other repeats (repeat floor)"),
              ("c10_gap", "reference: C10's invented contact change (sim vs sim)")]
PAIRS_CMP = [("e_editor", "b_fit"), ("e_editor", "a_defaults"), ("e_editor", "d_measured"),
             ("e_editor", "g_middle"), ("f_editor_measured", "d_measured"),
             ("f_editor_measured", "b_fit")]
FITTED = [("b_fit", "(b) CMA-ES"), ("e_editor", "(e) editor from defaults"),
          ("e1_editor_round1", "(e1) its first round"), ("f_editor_measured", "(f) editor from measured")]
PLAUSIBLE_MM = 10.0


def folds_and_pool(zip_path=ZIP):
    z = mp.PushZip(zip_path)
    skip = mp.unreliable(Path(zip_path).parent)
    return c13.draw_folds(z.names(), skip), ae.push_pool(z, skip)


def score_fold(args):
    """C13's fold (conditions (a) to (d) & references) plus the editor's rows."""
    import torch
    torch.set_num_threads(1)
    index, fold, zip_path, ckpt = args
    out = c13.run_fold((index, fold, zip_path, c13.WORLDS))
    z = mp.PushZip(zip_path)
    train = [z.load(n) for n in fold["train"]]
    test = {n: z.load(n) for n in fold["test"]}
    editor = ae.load(ckpt)
    e = ae.calibrate(editor, train, ae.DEFAULTS)
    f = ae.calibrate(editor, train, ae.MEASURED)
    thetas = {"e_editor": e["theta"], "e1_editor_round1": e["first"],
              "f_editor_measured": f["theta"], "g_middle": ae.MIDDLE}
    for row in out["rows"]:
        push = test[row["name"]]
        for cond, theta in thetas.items():
            body, contact = ae.world(theta)
            row[cond] = c13.final_errors(replay(body, contact, push.tip, [push.tip[-1, 0]])[0], push)
    out["fit"] = {"b_fit": [out["fit_b"][n] for n in ae.NAMES],
                  **{k: [float(v) for v in thetas[k]] for k in ("e_editor", "e1_editor_round1",
                                                                  "f_editor_measured")}}
    out["loss_e"], out["loss_f"] = e["loss"], f["loss"]
    out["worlds_e"], out["worlds_f"] = e["worlds"], f["worlds"]
    return out


def tables(results):
    rows = [r for f in results for r in f["rows"]]
    lines = ["| condition | position, mm: median | mean | % of push travel: median | mean "
             "| angle, deg: median | mean |", "|---|---|---|---|---|---|---|"]
    for key, label in CONDITIONS:
        pos = np.array([r[key][0] for r in rows]) * 1000
        pct = 100 * pos / (1000 * np.array([r["travel"] for r in rows]))
        ang = np.degrees([r[key][1] for r in rows])
        lines.append(f"| {label} | {np.median(pos):.2f} | {pos.mean():.2f} | {np.median(pct):.1f} "
                     f"| {pct.mean():.1f} | {np.median(ang):.2f} | {ang.mean():.2f} |")
    lines += ["", "| first minus second, per-fold means | position, mm | angle, deg |", "|---|---|---|"]
    for a, b in PAIRS_CMP:
        pos = 1000 * np.array([np.mean([r[a][0] - r[b][0] for r in f["rows"]]) for f in results])
        ang = np.degrees([np.mean([r[a][1] - r[b][1] for r in f["rows"]]) for f in results])
        lp, hp = bootstrap_ci(pos, np.mean, seed=c13.SEED, n_boot=c13.N_BOOT)
        la, ha = bootstrap_ci(ang, np.mean, seed=c13.SEED, n_boot=c13.N_BOOT)
        lines.append(f"| {a} minus {b} | {pos.mean():+.2f} [{lp:+.2f}, {hp:+.2f}] "
                     f"| {ang.mean():+.2f} [{la:+.2f}, {ha:+.2f}] |")
    lines += ["", "| fitted, median over folds [min, max] | table friction | pusher friction "
              f"| center of mass from center, mm | folds within {PLAUSIBLE_MM:.0f} mm |",
              "|---|---|---|---|---|"]
    for key, label in FITTED:
        v = np.array([f["fit"][key] for f in results])
        com = 1000 * np.linalg.norm(v[:, 2:], axis=1)
        cells = [f"{np.median(x):.3g} [{x.min():.3g}, {x.max():.3g}]" for x in (v[:, 0], v[:, 1], com)]
        lines.append(f"| {label} | {' | '.join(cells)} | {int((com <= PLAUSIBLE_MM).sum())} of {len(v)} |")
    lines += ["", f"Held-out pushes: {len(rows)} ({len(results)} folds). Worlds per fold: "
              f"(b) {results[0]['worlds_b']}, (c) {results[0]['worlds_c']}, (e) {results[0]['worlds_e']}, "
              f"(f) {results[0]['worlds_f']}."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["time", "smoke", "generate", "train", "score"])
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--processes", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    folds, pool = folds_and_pool(args.zip)

    if args.step == "time":
        ae.generate(200, args.zip, pool, seed=99, workers=1)
        print(f"generation: {(time.time() - t0) / 200:.3f} s per pair on one process "
              f"(incl. reading the zip)")
        z = mp.PushZip(args.zip)
        train = [z.load(n) for n in folds[0]["train"]]
        t = time.time()
        _, _, used = c13.calibrate(train, c13.FIT_B, False, 0, worlds=48)
        print(f"C13 (b): {(time.time() - t) / used:.3f} s per world of {c13.K_TRAIN} pushes")
    elif args.step == "smoke":
        ds = ae.generate(2000, args.zip, pool, seed=98, workers=args.workers)
        print(f"smoke: 2,000 pairs in {time.time() - t0:.0f} s, redrawn {int(ds['redrawn'][0])}")
        model = ae.train_editor(ds, epochs=2)
        path = Path("data/a12/smoke_editor.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        ae.save(model, path)
        z = mp.PushZip(args.zip)
        # The pipeline end to end on simulated pushes only: no real outcome is read.
        tips = [z.load(n).tip for n in folds[0]["train"]]
        print("smoke calibration (simulated pushes):",
              _sim_check(ae.load(path), tips))
    elif args.step == "generate":
        ds = ae.generate(N_PAIRS, args.zip, pool, seed=0, workers=args.workers)
        PAIRS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(PAIRS, **ds)
        print(f"{N_PAIRS:,} pairs in {(time.time() - t0) / 60:.1f} min on {args.workers} processes; "
              f"redrawn {int(ds['redrawn'][0])}")
    elif args.step == "train":
        ds = dict(np.load(PAIRS))
        model = ae.train_editor(ds, epochs=30, seed=0)
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        ae.save(model, CKPT)
        print(f"trained in {(time.time() - t0) / 60:.1f} min -> {CKPT}")
    else:
        with Pool(args.processes) as p:
            results = p.map(score_fold, [(i, f, args.zip, str(CKPT)) for i, f in enumerate(folds)])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"folds": folds, "results": results}, indent=1))
        print(tables(results))
        print(f"\n{(time.time() - t0) / 60:.1f} min on {args.processes} processes")


def _sim_check(editor, tips):
    """A simulated object of known numbers, pushed along real pusher paths."""
    rng = np.random.default_rng(97)
    truth = ae.SPACE.from_unit(rng.uniform(size=4))
    pushes = simulated_pushes(truth, tips)
    got = ae.calibrate(editor, pushes, ae.DEFAULTS)
    return {"truth": np.round(truth, 4).tolist(), "answer": np.round(got["theta"], 4).tolist(),
            "loss": got["loss"]}


def simulated_pushes(theta, tips):
    """mitpush.Push records of a simulated object (numbers theta) pushed along `tips`."""
    out = []
    for tip, pose in zip(tips, ae.poses(theta, tips)):
        t = np.concatenate([[0.0], ae.frames_of(tip)])
        obj = np.column_stack([t, np.vstack([np.zeros(3), pose])])
        out.append(mp.Push("simulated", tip, obj))
    return out


if __name__ == "__main__":
    main()
