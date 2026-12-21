"""Experiment A18: does Part A's editor survive a reality that differs from its simulator?

Until A17 the world playing reality was the simulator that calibration uses.
Here the "real" world differs in what the simulator takes as known
(payoff/mismatch.py: the pusher's mass, damping & friction, the force actually
delivered, contact softness, friction cone, resistance to turning). The
planning & calibrating worlds keep C6's settings.

Two editors, both 300k pairs, a third close, 30 epochs, training noise, one
seed, as in A17:

    clean    A17's editor (checkpoints/c6_editor_300k.pt): reality = simulator
    gap      the same, but each training pair's "real" recording comes from a
             reality drawn from mismatch.TRAIN_RANGES (a fifth exactly the
             simulator)

The target stays the TRUE four numbers, not the ones that best fit the
recording in C6's simulator: the numbers are meant to describe the object.

Rules, fixed before the full run:

1. Simulated objects (payoff/editor.py's test split, the same objects for every
   reality): each reality in mismatch.tests() — the simulator itself, random
   training-range realities, & five held-out ones outside the training ranges.
   2 & 5 test pushes with C6's camera. Both editors on every object, 5 rounds,
   keep best by path fit (6 worlds). CMA-ES on the first --n_cma objects with
   C6's budget for that push count (104 or 304 worlds). Scores: mass median &
   90th percentile & friction median, % of the true value; center of mass, %
   of the side.
2. C6 (18 weighed YCB objects x 30 draws, C6's seeds), starting from defaults,
   for the realities in --c6_realities: open- & closed-loop landing error, with
   paired 95% intervals for gap editor minus clean editor & gap editor minus
   CMA-ES at each budget. The "truth" row plans with the true numbers in C6's
   simulator, so under a mismatch it shows what the mismatch alone costs.

Headline question: on the held-out realities, is the gap editor better than the
clean one (part 1 parameter errors, part 2 paired landing differences), & what
does it give up when reality is the simulator ("same")?

Usage:
    uv run python -m eval.run_sim_gap               # trains the gap editor (~35 min), then scores
    uv run python -m eval.run_sim_gap --no-train    # saved editors only
    uv run python -m eval.run_sim_gap --scale 0.01 --epochs 2 --n 40 --n_cma 4 --draws 1 \\
        --ckpt-dir data/smoke                       # smoke test, a few minutes
"""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from editor.model import load_editor, save_editor
from editor.train import pick_device, train
from envs.noise import training_noise
from eval.answer_keys import ycb_mass
from eval.run_c6_editor import CHECKPOINT as CLEAN_CHECKPOINT, TRAIN_KEYS
from payoff import metrics, mismatch
from payoff.calibrate import CmaCalibrator, Pushes, observe
from payoff.editor import DIMS, SPACE, EditorCalibrator, as_estimate, from_estimate, generate, to_params
from payoff.env import Simulator
from payoff.real_objects import LARGE, SMALL, Row, errors, run_episode

GAP_CHECKPOINT = "c6_editor_gap_300k.pt"
EDITORS = ("clean", "gap")


def get_editor(a, name):
    """Path of a saved editor, training it first if missing."""
    path = os.path.join(a.ckpt_dir, {"clean": CLEAN_CHECKPOINT, "gap": GAP_CHECKPOINT}[name])
    if os.path.exists(path):
        print(f"loaded {path}", flush=True)
        return path
    assert not a.no_train, f"no {path}"
    t0 = time.time()
    ds = generate(int(a.n_train * a.scale), gap=name == "gap")
    assert all(np.isfinite(v).all() for v in ds.values())
    print(f"{name}: generated {len(ds['theta_nom'])} pairs in {time.time() - t0:.0f} s; training on "
          f"{pick_device()}", flush=True)
    editor = train({k: ds[k] for k in TRAIN_KEYS}, SPACE, epochs=a.epochs, verbose=False,
                   augment=training_noise, random_pushes=True, dims=DIMS)
    del ds
    os.makedirs(a.ckpt_dir, exist_ok=True)
    save_editor(editor, path + ".part")
    os.replace(path + ".part", path)
    print(f"saved {path} in {time.time() - t0:.0f} s", flush=True)
    return path


_LOADED = {}


def _editor(path):
    if path not in _LOADED:
        _LOADED[path] = load_editor(path)
    return _LOADED[path]


# --- part 1: simulated objects -------------------------------------------------

def _calibrate(job):
    """Worker: one object under one reality, every method. Returns {method: theta}."""
    i, size, nominal, true, pusher_xy, force_xy, k, test, paths, n_cma = job
    size = tuple(float(s) for s in size)
    sim = Simulator(nthread=1, size=size)
    try:
        reality = mismatch.for_object(test, np.random.default_rng([i, 8]))
        real = sim.model_with(to_params(true, size), reality)
        pushes = observe(sim, real, Pushes(pusher_xy[:k], force_xy[:k]), np.random.default_rng([i, 4]))
        guess = as_estimate(nominal, size)
        out = {f"{name} editor": from_estimate(EditorCalibrator(sim, _editor(path))(guess, pushes), size)
               for name, path in paths.items()}
        if i < n_cma:
            worlds = SMALL[1] if k == SMALL[0] else LARGE[1]
            out["CMA-ES"] = from_estimate(CmaCalibrator(sim, worlds, seed=i)(guess, pushes), size)
        return out
    finally:
        sim.close()


def param_cells(pred, true):
    rel = np.abs(pred[:, :2] / true[:, :2] - 1) * 100
    com = 100 * np.abs(pred[:, 2:] - true[:, 2:]).mean()
    return (f"{np.median(rel[:, 1]):.1f} | {np.percentile(rel[:, 1], 90):.0f} | "
            f"{np.median(rel[:, 0]):.1f} | {com:.1f}")


def simulated(paths, pool, a):
    test = generate(a.n, split="test")
    for k in (SMALL[0], LARGE[0]):
        print(f"\n### Simulated objects, {k} test pushes\n")
        print("Mass median / mass, worst tenth above / friction median, % of the true value; "
              "center of mass, % of the side. CMA-ES & the editor rows marked * are the first "
              f"{a.n_cma} objects only.\n")
        print("| reality | method | objects | mass median | mass, worst tenth above | friction median "
              "| center of mass |\n|---|---|---|---|---|---|---|")
        for name, test_reality in mismatch.tests().items():
            t0 = time.time()
            jobs = [(i, test["size"][i], test["theta_nom"][i], test["theta_real"][i], test["pusher_xy"][i],
                     test["force_xy"][i], k, test_reality, paths, a.n_cma) for i in range(a.n)]
            results = pool.map(_calibrate, jobs, chunksize=4)
            true = test["theta_real"]
            few = min(a.n_cma, a.n)
            lines = [("first guess", a.n, param_cells(test["theta_nom"], true))]
            for e in EDITORS:
                lines.append((f"{e} editor", a.n, param_cells(np.array([r[f"{e} editor"] for r in results]), true)))
            for e in EDITORS:
                lines.append((f"{e} editor *", few, param_cells(
                    np.array([r[f"{e} editor"] for r in results[:few]]), true[:few])))
            lines.append(("CMA-ES *", few, param_cells(np.array([r["CMA-ES"] for r in results[:few]]), true[:few])))
            for method, n, cells in lines:
                print(f"| {name} | {method} | {n} | {cells} |", flush=True)
            print(f"<!-- {name}, {k} pushes: {time.time() - t0:.0f} s -->", flush=True)


# --- part 2: C6 ----------------------------------------------------------------

def c6_rows(paths):
    rows = [Row("truth", "truth"), Row("defaults", "defaults")]
    for label, (k, worlds) in (("2 pushes", SMALL), ("5 pushes", LARGE)):
        rows.append(Row(f"{label}, CMA-ES", "defaults", k, worlds))
        rows += [Row(f"{label}, {e} editor", "defaults", k, editor=paths[e]) for e in EDITORS]
    return tuple(rows)


def _object(job):
    obj, seeds, rows, reality = job
    sim = Simulator(nthread=1, size=obj["size"])
    try:
        return [run_episode(sim, seed, obj, rows, reality=reality) for seed in seeds]
    finally:
        sim.close()


def c6(paths, pool, a):
    objects = [{**o, "size": tuple(sorted(o["dimensions_m"], reverse=True))} for o in ycb_mass.selected()]
    rows = c6_rows(paths)
    cm = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    for name in a.c6_realities:
        reality = mismatch.tests()[name]
        assert reality != "random", "C6 takes a fixed reality"
        jobs = [(o, [1000 * o["id"] + d for d in range(first, min(first + 5, a.draws))], rows, reality)
                for o in objects for first in range(0, a.draws, 5)]
        t0, results = time.time(), []
        for part in pool.imap(_object, jobs):
            results += part
        print(f"\n### C6, reality: {name} ({reality.describe()}), 18 YCB objects x {a.draws} draws, "
              f"from defaults ({(time.time() - t0) / 60:.1f} min)\n")
        print("| planned with | open-loop mean, cm | median | within 2 cm | closed-loop mean, cm | within 2 cm "
              "| mass error, median | worst tenth above | friction error | worlds |\n"
              "|---|---|---|---|---|---|---|---|---|---|")
        for row in rows:
            cells = []
            for mode in ("open", "closed"):
                s = metrics.summarize(errors(results, row.name, mode))
                cells += [cm(s["mean"])] + ([cm(s["median"])] if mode == "open" else []) + [f"{s['success'][0]:.0%}"]
            b = [(e["rows"][row.name]["believed"], e["true"]) for e in results]
            mass = [abs(x["mass"] / t["mass"] - 1) for x, t in b]
            fric = [abs(x["friction"] / t["friction"] - 1) for x, t in b]
            worlds = np.mean([e["rows"][row.name]["worlds"] for e in results])
            cells += [f"{np.median(mass):.0%}", f"{np.percentile(mass, 90):.0%}", f"{np.median(fric):.0%}",
                      f"{worlds:.0f}"]
            print(f"| {row.name} | " + " | ".join(cells) + " |")
        print("\n| first | second | open-loop: first minus second, cm | closed-loop |\n|---|---|---|---|")
        for label in ("2 pushes", "5 pushes"):
            for other in ("clean editor", "CMA-ES"):
                x, y = f"{label}, {other}", f"{label}, gap editor"
                d = [cm(metrics.paired_difference(errors(results, x, m), errors(results, y, m)))
                     for m in ("open", "closed")]
                print(f"| {x} | {y} | {d[0]} | {d[1]} |")
        print("\nOpen-loop mean per object, cm:\n\n| object | " + " | ".join(r.name for r in rows[1:])
              + " |\n|---|" + "---|" * (len(rows) - 1))
        for o in objects:
            mine = [e for e in results if e["object"] == o["scan"]]
            print(f"| {o['name']} | " + " | ".join(f"{100 * errors(mine, r.name, 'open').mean():.1f}"
                                                  for r in rows[1:]) + " |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true", help="only saved editors")
    ap.add_argument("--n_train", type=int, default=300_000)
    ap.add_argument("--scale", type=float, default=1.0, help="shrink the training sets, for a smoke test")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n", type=int, default=1000, help="simulated test objects per reality")
    ap.add_argument("--n_cma", type=int, default=100, help="of which CMA-ES also calibrates")
    ap.add_argument("--draws", type=int, default=30, help="C6 draws per object")
    ap.add_argument("--c6_realities", nargs="*", default=["same", "Part A's pusher", "all four"],
                    choices=[n for n, r in mismatch.tests().items() if r != "random"])
    ap.add_argument("--skip", nargs="*", default=[], choices=["simulated", "c6"])
    ap.add_argument("--ckpt-dir", default="checkpoints")
    a = ap.parse_args()
    paths = {e: get_editor(a, e) for e in EDITORS}
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        if "simulated" not in a.skip:
            simulated(paths, pool, a)
        if "c6" not in a.skip:
            c6(paths, pool, a)


if __name__ == "__main__":
    main()
