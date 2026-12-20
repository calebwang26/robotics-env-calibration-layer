"""Experiment: Part A's editor, retrained in C6's pushing world, against C6's CMA-ES.

1. Simulated objects (payoff/editor.py's distribution, test split): parameter
   error after 2 & after 5 test pushes, with C6's camera (2 mm & 1 degree).
   CMA-ES with C6's budgets (100 & 300 worlds) on the first --n_cma objects.
2. C6 itself on the 18 weighed YCB objects, 30 draws each, the same seeds as
   C6: the planner starts from C6's defaults & calibrates with CMA-ES or the
   editor. The CMA-ES rows are C6's own & should repeat its published numbers.
   Part B's rows are left out: its estimate files are not in the repo.

The editor is trained once & saved in checkpoints/.

Usage:
    uv run python -m eval.run_c6_editor              # ~1 h on a GPU
    uv run python -m eval.run_c6_editor --no-train   # only a saved editor
"""

import argparse
import math
import multiprocessing as mp
import os
import time

import numpy as np

from editor.model import load_editor, save_editor
from editor.train import pick_device, train
from envs.noise import training_noise
from eval.answer_keys import ycb_mass
from payoff import metrics
from payoff.calibrate import CmaCalibrator, Pushes, observe
from payoff.editor import DIMS, SPACE, EditorCalibrator, as_estimate, from_estimate, generate, to_params
from payoff.env import Simulator
from payoff.real_objects import SMALL, LARGE, Row, errors, run_episode

CHECKPOINT = "c6_editor_300k.pt"
TRAIN_KEYS = ("theta_nom", "theta_real", "obs_nom", "obs_real", "actions", "context")


def get_editor(a):
    path = os.path.join(a.ckpt_dir, CHECKPOINT)
    if os.path.exists(path):
        print(f"loaded {path}", flush=True)
        return path
    assert not a.no_train, f"no {path}"
    t0 = time.time()
    ds = generate(int(a.n_train * a.scale))
    assert all(np.isfinite(v).all() for v in ds.values())
    print(f"generated {len(ds['theta_nom'])} pairs in {time.time() - t0:.0f} s; training on "
          f"{pick_device()}", flush=True)
    editor = train({k: ds[k] for k in TRAIN_KEYS}, SPACE, epochs=a.epochs, verbose=False,
                   augment=training_noise, random_pushes=True, dims=DIMS)
    del ds
    os.makedirs(a.ckpt_dir, exist_ok=True)
    save_editor(editor, path + ".part")
    os.replace(path + ".part", path)
    print(f"saved {path} in {time.time() - t0:.0f} s", flush=True)
    return path


# --- part 1: simulated objects -------------------------------------------------

def _calibrate(job):
    """Worker: one object, every method. Returns {method: theta}."""
    i, size, nominal, true, pusher_xy, force_xy, k, path, n_cma = job
    size = tuple(float(s) for s in size)
    sim = Simulator(nthread=1, size=tuple(size))
    try:
        pushes = Pushes(pusher_xy[:k], force_xy[:k])
        pushes = observe(sim, sim.model_with(to_params(true, size)), pushes, np.random.default_rng([i, 4]))
        guess = as_estimate(nominal, size)
        out = {"editor": from_estimate(EditorCalibrator(sim, _editor(path))(guess, pushes), size)}
        if i < n_cma:
            for worlds in (SMALL[1], LARGE[1]):
                out[f"CMA-ES, {worlds} worlds"] = from_estimate(
                    CmaCalibrator(sim, worlds, seed=i)(guess, pushes), size)
        return out
    finally:
        sim.close()


_LOADED = {}


def _editor(path):
    if path not in _LOADED:
        _LOADED[path] = load_editor(path)
    return _LOADED[path]


def param_line(name, pred, true):
    rel = np.abs(pred[:, :2] / true[:, :2] - 1) * 100
    com = 100 * np.abs(pred[:, 2:] - true[:, 2:]).mean()
    print(f"| {name} | {len(true)} | {np.median(rel[:, 1]):.1f} | {np.percentile(rel[:, 1], 90):.1f} "
          f"| {np.median(rel[:, 0]):.1f} | {com:.1f} |", flush=True)


def simulated(path, pool, a):
    test = generate(a.n, split="test")
    for k in (SMALL[0], LARGE[0]):
        jobs = [(i, test["size"][i], test["theta_nom"][i], test["theta_real"][i], test["pusher_xy"][i],
                 test["force_xy"][i], k, path, a.n_cma) for i in range(a.n)]
        results = pool.map(_calibrate, jobs, chunksize=4)
        print(f"\n### Simulated objects, {k} test pushes\n")
        print("| method | objects | mass, median % | mass, worst tenth above % | friction, median % "
              "| center of mass, % of side |\n|---|---|---|---|---|---|")
        param_line("first guess", test["theta_nom"], test["theta_real"])
        for method in results[0]:
            n = sum(method in r for r in results)
            param_line(method, np.array([r[method] for r in results[:n]]), test["theta_real"][:n])
        few = slice(0, min(a.n_cma, a.n))
        param_line("editor, same objects as CMA-ES", np.array([r["editor"] for r in results[few]]),
                   test["theta_real"][few])


# --- part 2: C6 ----------------------------------------------------------------

def c6_rows(path):
    return (Row("truth", "truth"), Row("defaults", "defaults"),
            Row("defaults + small CMA-ES", "defaults", *SMALL),
            Row("defaults + small editor", "defaults", SMALL[0], editor=path),
            Row("defaults + large CMA-ES", "defaults", *LARGE),
            Row("defaults + large editor", "defaults", LARGE[0], editor=path))


def _object(job):
    obj, seeds, rows = job
    sim = Simulator(nthread=1, size=obj["size"])
    try:
        return [run_episode(sim, seed, obj, rows) for seed in seeds]
    finally:
        sim.close()


def c6(path, pool, a):
    objects = [{**o, "size": tuple(sorted(o["dimensions_m"], reverse=True))} for o in ycb_mass.selected()]
    rows = c6_rows(path)
    jobs = [(o, [1000 * o["id"] + d for d in range(first, min(first + 5, a.draws))], rows)
            for o in objects for first in range(0, a.draws, 5)]
    t0, results = time.time(), []
    for part in pool.imap(_object, jobs):
        results += part
    print(f"\n### C6, 18 YCB objects x {a.draws} draws, starting from defaults "
          f"({(time.time() - t0) / 60:.1f} min)\n")
    cm = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    print("| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm "
          "| median | within 2 cm | mass error, median | worst tenth above | friction error "
          "| worlds |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        cells = []
        for mode in ("open", "closed"):
            s = metrics.summarize(errors(results, row.name, mode))
            cells += [cm(s["mean"]), cm(s["median"]), f"{s['success'][0]:.0%}"]
            if mode == "open":
                cells.append(f"{errors(results, row.name, 'open_lost').mean():.0%}")
        b = [(e["rows"][row.name]["believed"], e["true"]) for e in results]
        mass = [abs(x["mass"] / t["mass"] - 1) for x, t in b]
        fric = [abs(x["friction"] / t["friction"] - 1) for x, t in b]
        worlds = np.mean([e["rows"][row.name]["worlds"] for e in results])
        cells += [f"{np.median(mass):.0%}", f"{np.percentile(mass, 90):.0%}", f"{np.median(fric):.0%}",
                  f"{worlds:.0f}"]
        print(f"| {row.name} | " + " | ".join(cells) + " |")
    print("\n| first | second | open-loop: first minus second, cm | closed-loop |\n|---|---|---|---|")
    for x, y in (("defaults + small CMA-ES", "defaults + small editor"),
                 ("defaults + large CMA-ES", "defaults + large editor"),
                 ("defaults + large CMA-ES", "defaults + small editor"),
                 ("defaults + large editor", "truth")):
        d = [cm(metrics.paired_difference(errors(results, x, m), errors(results, y, m)))
             for m in ("open", "closed")]
        print(f"| {x} | {y} | {d[0]} | {d[1]} |")
    print("\nOpen-loop mean per object, cm:\n\n| object | " + " | ".join(r.name for r in rows[1:])
          + " |\n|---|" + "---|" * (len(rows) - 1))
    for o in objects:
        mine = [e for e in results if e["object"] == o["scan"]]
        print(f"| {o['name']} | " + " | ".join(f"{100 * errors(mine, r.name, 'open').mean():.1f}"
                                              for r in rows[1:]) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true", help="only a saved editor")
    ap.add_argument("--n_train", type=int, default=300_000)
    ap.add_argument("--scale", type=float, default=1.0, help="shrink the training set, for a smoke test")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n", type=int, default=1000, help="simulated test objects")
    ap.add_argument("--n_cma", type=int, default=200, help="of which CMA-ES also calibrates")
    ap.add_argument("--draws", type=int, default=30, help="C6 draws per object")
    ap.add_argument("--skip", nargs="*", default=[], choices=["simulated", "c6"])
    ap.add_argument("--ckpt-dir", default="checkpoints")
    a = ap.parse_args()
    path = get_editor(a)
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        if "simulated" not in a.skip:
            simulated(path, pool, a)
        if "c6" not in a.skip:
            c6(path, pool, a)


if __name__ == "__main__":
    main()
