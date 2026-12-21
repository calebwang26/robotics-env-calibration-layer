"""Experiment A19: calibrate the robot once, then each object.

A18 found that a "real" world whose pusher & motor differ from the simulator
(payoff/mismatch.py) takes every object calibration's mass hundreds of percent
off, & that training the editor on such differences only makes it hedge. The
differences belong to the robot, not the object, so here they are fitted ONCE
from a small kit of objects of known mass & size (payoff/robot_cal.py), & the
fitted settings are written into the simulator that plans & calibrates
(`Simulator(reality=...)`). A17's clean editor (checkpoints/c6_editor_300k.pt)
& CMA-ES then calibrate new objects in that corrected simulator.

RULES, fixed before the full run. (Seen before fixing them: single robot
calibrations of kit 0 under the realities below, while choosing the search,
& a smoke run of the whole script at tiny scale. No test object was scored
before the rules were fixed.)

Realities: the simulator itself ("same"), Part A's pusher (0.5 kg, damping 5),
the weak motor (70% of the force) & all four (those, plus soft contact,
sticky turning & the pyramidal cone), as in mismatch.HELD_OUT. The robot
calibration fits only pusher mass, pusher damping & force gain, so under "all
four" the contact, turning & cone differences remain uncorrected on purpose.

0. Robot calibration. R = --repeats kits per reality, kit r drawn from its own
   stream ([r, 19]) & the same in every reality; the K-object kit is its first
   K objects (K = 1, 3, 5). Each object pushed 5 times (sized to its known mass
   & C6's default friction) & recorded with C6's camera. Fit: CMA-ES with
   restarts over the three settings & each object's friction & center of mass
   (payoff.robot_cal.RobotCalibrator, seed r). Reported per reality & K: the
   median over kits of each setting's error, % of the true value, & the share
   of kits whose fit scores at least as well as the truth itself.

1. Simulated objects (payoff/editor.py's test split, --n objects, the same in
   every reality), 2 & 5 test pushes, the real world built with the true
   reality. The planning/calibrating simulator is one of:
       uncorrected   C6's settings (A18's condition)
       robot, K=k    the fitted settings of kit (object number mod R), k = 1, 3, 5
       oracle        the true pusher mass, damping & force gain (other settings C6's)
   Clean editor on every object in every simulator; CMA-ES (C6's budgets) on
   the first --n_cma in uncorrected, robot K=3 & oracle. Scores as in A18: mass
   median & 90th percentile, friction median, % of the true value; center of
   mass, % of the side. Paired 95% intervals (per object) of the mean absolute
   log mass error, exp(...) - 1 in %: each simulator under each reality against
   A17's own accuracy (clean editor, uncorrected, reality "same").

2. C6 (18 weighed YCB objects x --draws, C6's seeds), from defaults. Per
   simulator uncorrected, robot K=3 (kit = draw number mod R) & oracle: truth,
   defaults, 2- & 5-push CMA-ES & clean editor. Robot K=1 & K=5: the editor
   only. Open- & closed-loop landing error. Paired 95% intervals over the 18
   objects for: robot K=3 minus uncorrected, robot K=3 minus oracle (same
   method & pushes), & each robot-calibrated editor row under a reality minus
   A17's accuracy (the clean editor, uncorrected, reality "same", same pushes).

Headline question: under Part A's pusher & the weak motor, does the clean
editor in the robot-calibrated simulator (K=3) get back to A17's accuracy? Read
as "back" if the part 2 open-loop interval against A17 includes 0 (or lies
below it), "partly" if it is shown closer than uncorrected but still shown
worse than A17, "no" otherwise. Part 1's interval answers the same for mass.

One seed throughout (the editor's training, each kit's search). Nothing is
tuned after the full run; a bug fix would be reported.

Usage:
    uv run python -m eval.run_robot_cal                      # ~3 h on 23 processes
    uv run python -m eval.run_robot_cal --repeats 2 --n 24 --n_cma 4 --draws 2 \\
        --kit_budget 20 --out data/robot_cal_smoke          # smoke test
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

from eval.answer_keys import ycb_mass
from eval.run_c6_editor import CHECKPOINT
from payoff import metrics, mismatch
from payoff.calibrate import CmaCalibrator, Pushes, observe
from payoff.editor import EditorCalibrator, as_estimate, from_estimate, generate, to_params
from payoff.env import Simulator
from payoff.real_objects import LARGE, SMALL, Row, errors, run_episode
from payoff.robot_cal import ROBOT, RobotCalibrator, calibration_kit, record_kit, robot_of

REALITIES = ("same", "Part A's pusher", "weak motor", "all four")
KS = (1, 3, 5)
MAIN_K = 3


def reality_of(name):
    return mismatch.tests()[name]


def oracle(reality):
    return robot_of({n: getattr(reality, n) for n in ROBOT})


# --- part 0: robot calibration ---------------------------------------------------

def _fit(job):
    name, r, k, budget = job
    reality = reality_of(name)
    kit = calibration_kit(np.random.default_rng([r, 19]), max(KS))[:k]
    recorded = record_kit(kit, reality, np.random.default_rng([r, 20, k]))
    cal = RobotCalibrator(seed=r, worlds_per_dim=budget)
    t0 = time.time()
    fit = cal.fit(recorded)
    return {"reality": name, "repeat": r, "k": k, "fit": {n: getattr(fit, n) for n in ROBOT},
            "loss": cal.best_loss, "loss_at_truth": cal.loss_at(recorded, reality),
            "runs": cal.losses, "worlds": cal.worlds_used, "seconds": time.time() - t0}


def robot_fits(pool, a):
    path = os.path.join(a.out, "robot_fits.json")
    if os.path.exists(path):
        print(f"loaded {path}", flush=True)
        with open(path) as f:
            fits = json.load(f)
    else:
        jobs = [(n, r, k, a.kit_budget) for k in sorted(KS, reverse=True) for n in REALITIES
                for r in range(a.repeats)]
        t0, fits = time.time(), []
        for out in pool.imap_unordered(_fit, jobs):
            fits.append(out)
            print(f"  fit {len(fits)}/{len(jobs)}: {out['reality']}, K={out['k']}, kit {out['repeat']}: "
                  f"{out['fit']} ({out['seconds']:.0f} s)", flush=True)
        print(f"robot calibrations: {(time.time() - t0) / 60:.1f} min", flush=True)
        with open(path, "w") as f:
            json.dump(fits, f)
    table = {(f["reality"], f["k"], f["repeat"]): robot_of(f["fit"]) for f in fits}
    print("\n### Robot calibration\n\nMedian over kits of each fitted setting's error, % of the true "
          "value [10th, 90th percentile]; share of kits whose fit scores at least as well as the "
          "truth; worlds per fit.\n")
    print("| reality | known objects | pusher mass | pusher damping | force gain | fit >= truth | worlds |\n"
          "|---|---|---|---|---|---|---|")
    for name in REALITIES:
        true = reality_of(name)
        for k in KS:
            mine = [f for f in fits if f["reality"] == name and f["k"] == k]
            cells = []
            for n in ROBOT:
                e = [100 * abs(f["fit"][n] / getattr(true, n) - 1) for f in mine]
                cells.append(f"{np.median(e):.0f} [{np.percentile(e, 10):.0f}, {np.percentile(e, 90):.0f}]")
            good = np.mean([f["loss"] <= f["loss_at_truth"] for f in mine])
            worlds = np.mean([f["worlds"] for f in mine])
            print(f"| {name} | {k} | " + " | ".join(cells) + f" | {good:.0%} | {worlds:.0f} |", flush=True)
    return table


def simulators(name, table, repeat, a):
    """{label: Simulator reality} for one reality & kit."""
    out = {"uncorrected": None}
    for k in KS:
        out[f"robot K={k}"] = table[(name, k, repeat % a.repeats)]
    out["oracle"] = oracle(reality_of(name))
    return out


CMA_SIMS = ("uncorrected", f"robot K={MAIN_K}", "oracle")


# --- part 1: simulated objects ------------------------------------------------------

_EDITOR = {}


def _editor(path):
    if path not in _EDITOR:
        from editor.model import load_editor
        _EDITOR[path] = load_editor(path)
    return _EDITOR[path]


def _calibrate(job):
    """Worker: one object under one reality, every simulator. {simulator: {method: theta}}."""
    i, name, size, nominal, true, pusher_xy, force_xy, k, sims, editor, n_cma = job
    size = tuple(float(s) for s in size)
    reality = reality_of(name)
    plain = Simulator(nthread=1, size=size)
    try:
        real = plain.model_with(to_params(true, size), reality)
        pushes = observe(plain, real, Pushes(pusher_xy[:k], force_xy[:k]), np.random.default_rng([i, 4]))
    finally:
        plain.close()
    guess, out = as_estimate(nominal, size), {}
    for label, own in sims.items():
        sim = Simulator(nthread=1, size=size, reality=own)
        try:
            out[label] = {"editor": from_estimate(EditorCalibrator(sim, _editor(editor))(guess, pushes), size)}
            if i < n_cma and label in CMA_SIMS:
                worlds = SMALL[1] if k == SMALL[0] else LARGE[1]
                out[label]["CMA-ES"] = from_estimate(CmaCalibrator(sim, worlds, seed=i)(guess, pushes), size)
        finally:
            sim.close()
    return out


def param_cells(pred, true):
    rel = np.abs(pred[:, :2] / true[:, :2] - 1) * 100
    com = 100 * np.abs(pred[:, 2:] - true[:, 2:]).mean()
    return (f"{np.median(rel[:, 1]):.1f} | {np.percentile(rel[:, 1], 90):.0f} | "
            f"{np.median(rel[:, 0]):.1f} | {com:.1f}")


def log_mass_error(pred, true):
    return np.abs(np.log(pred[:, 1] / true[:, 1]))


def pct(t):
    """Mean absolute log error (value, low, high) -> '% [low, high]' as exp(.) - 1."""
    f = lambda v: 100 * (math.exp(v) - 1) if v >= 0 else -100 * (math.exp(-v) - 1)
    return f"{f(t[0]):+.1f} [{f(t[1]):+.1f}, {f(t[2]):+.1f}]"


def simulated(table, pool, a, editor):
    test = generate(a.n, split="test")
    true = test["theta_real"]
    few = min(a.n_cma, a.n)
    for k in (SMALL[0], LARGE[0]):
        print(f"\n### Simulated objects, {k} test pushes\n")
        print("Mass median | mass, worst tenth above | friction median, % of the true value; center of "
              f"mass, % of the side. Rows marked * are the first {few} objects only.\n")
        print("| reality | simulator | method | mass median | mass, worst tenth above | friction median "
              "| center of mass |\n|---|---|---|---|---|---|---|")
        per = {}
        for name in REALITIES:
            t0 = time.time()
            jobs = [(i, name, test["size"][i], test["theta_nom"][i], true[i], test["pusher_xy"][i],
                     test["force_xy"][i], k, simulators(name, table, i, a), editor, a.n_cma)
                    for i in range(a.n)]
            results = pool.map(_calibrate, jobs, chunksize=4)
            print(f"| {name} | | first guess | {param_cells(test['theta_nom'], true)} |")
            for label in results[0]:
                pred = np.array([r[label]["editor"] for r in results])
                per[(name, label)] = log_mass_error(pred, true)
                print(f"| {name} | {label} | clean editor | {param_cells(pred, true)} |")
                if label in CMA_SIMS:
                    print(f"| {name} | {label} | clean editor * | {param_cells(pred[:few], true[:few])} |")
                    cma_pred = np.array([r[label]["CMA-ES"] for r in results[:few]])
                    print(f"| {name} | {label} | CMA-ES * | {param_cells(cma_pred, true[:few])} |", flush=True)
            print(f"<!-- {name}, {k} pushes: {time.time() - t0:.0f} s -->", flush=True)
        a17 = per[("same", "uncorrected")]
        print(f"\nClean editor's mean absolute mass error against A17's own ({k} pushes, reality = "
              "simulator, uncorrected), paired over objects, as exp(mean |log error|) - 1 "
              "(positive: worse than A17):\n")
        labels = [l for (n, l) in per if n == "same"]
        print("| reality | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels))
        for name in REALITIES:
            cells = [pct(metrics.paired_difference(per[(name, l)], a17)) for l in labels]
            print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


# --- part 2: C6 ---------------------------------------------------------------------

def c6_rows(editor):
    """{simulator label: rows}; row names start with the label."""
    out = {}
    for label in ("uncorrected", f"robot K={MAIN_K}", "oracle"):
        rows = [Row(f"{label}: truth", "truth"), Row(f"{label}: defaults", "defaults")]
        for pushes, (k, worlds) in (("2 pushes", SMALL), ("5 pushes", LARGE)):
            rows += [Row(f"{label}: {pushes}, CMA-ES", "defaults", k, worlds),
                     Row(f"{label}: {pushes}, editor", "defaults", k, editor=editor)]
        out[label] = tuple(rows)
    for kk in KS:
        if kk != MAIN_K:
            out[f"robot K={kk}"] = tuple(Row(f"robot K={kk}: {p}, editor", "defaults", k, editor=editor)
                                        for p, (k, _) in (("2 pushes", SMALL), ("5 pushes", LARGE)))
    return out


def _object(job):
    obj, draws, name, table_part, rows, repeats = job
    reality, out = reality_of(name), []
    for d in draws:
        seed = 1000 * obj["id"] + d
        episode = None
        for label, label_rows in rows.items():
            own = None if label == "uncorrected" else (
                oracle(reality) if label == "oracle" else table_part[(label, d % repeats)])
            sim = Simulator(nthread=1, size=obj["size"], reality=own)
            try:
                e = run_episode(sim, seed, obj, label_rows, reality=reality)
            finally:
                sim.close()
            if episode is None:
                episode = e
            else:
                episode["rows"].update(e["rows"])
        out.append(episode)
    return out


def c6(table, pool, a, editor):
    objects = [{**o, "size": tuple(sorted(o["dimensions_m"], reverse=True))} for o in ycb_mass.selected()]
    rows = c6_rows(editor)
    all_rows = [r for rs in rows.values() for r in rs]
    cm = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    results = {}
    for name in REALITIES:
        part = {(f"robot K={k}", r): table[(name, k, r)] for k in KS for r in range(a.repeats)}
        jobs = [(o, list(range(first, min(first + 5, a.draws))), name, part, rows, a.repeats)
                for o in objects for first in range(0, a.draws, 5)]
        t0, mine = time.time(), []
        for chunk in pool.imap(_object, jobs):
            mine += chunk
        results[name] = mine
        with open(os.path.join(a.out, "c6.json"), "w") as f:
            json.dump(results, f)
        print(f"\n### C6, reality: {name} ({reality_of(name).describe()}), 18 YCB objects x {a.draws} "
              f"draws, from defaults ({(time.time() - t0) / 60:.1f} min)\n")
        print("| planned with | open-loop mean, cm | median | within 2 cm | closed-loop mean, cm | within 2 cm "
              "| mass error, median | worst tenth above | friction error |\n|---|---|---|---|---|---|---|---|---|")
        for row in all_rows:
            cells = []
            for mode in ("open", "closed"):
                s = metrics.summarize(errors(mine, row.name, mode))
                cells += [cm(s["mean"])] + ([cm(s["median"])] if mode == "open" else []) + [f"{s['success'][0]:.0%}"]
            b = [(e["rows"][row.name]["believed"], e["true"]) for e in mine]
            mass = [abs(x["mass"] / t["mass"] - 1) for x, t in b]
            fric = [abs(x["friction"] / t["friction"] - 1) for x, t in b]
            cells += [f"{np.median(mass):.0%}", f"{np.percentile(mass, 90):.0%}", f"{np.median(fric):.0%}"]
            print(f"| {row.name} | " + " | ".join(cells) + " |", flush=True)
        main = f"robot K={MAIN_K}"
        print("\n| first | second | open-loop: first minus second, cm | closed-loop |\n|---|---|---|---|")
        pairs = []
        for p in ("2 pushes", "5 pushes"):
            for m in ("CMA-ES", "editor"):
                pairs += [(f"{main}: {p}, {m}", f"uncorrected: {p}, {m}"), (f"{main}: {p}, {m}", f"oracle: {p}, {m}")]
        for x, y in pairs:
            d = [cm(metrics.paired_difference(errors(mine, x, m), errors(mine, y, m))) for m in ("open", "closed")]
            print(f"| {x} | {y} | {d[0]} | {d[1]} |", flush=True)
    base = results["same"]
    print("\n### C6: the clean editor against A17's accuracy\n\nOpen- & closed-loop mean landing error minus "
          "that of the clean editor in the uncorrected simulator when reality is the simulator (A17), "
          "same pushes, paired over the 18 objects, cm (positive: worse than A17):\n")
    labels = ["uncorrected"] + [f"robot K={k}" for k in KS] + ["oracle"]
    for p in ("2 pushes", "5 pushes"):
        print(f"\n{p}:\n\n| reality | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels))
        ref = f"uncorrected: {p}, editor"
        for name in REALITIES:
            cells = []
            for l in labels:
                cells.append(" & ".join(cm(metrics.paired_difference(errors(results[name], f"{l}: {p}, editor", m),
                                                                     errors(base, ref, m)))
                                        for m in ("open", "closed")))
            print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10, help="robot calibration kits per reality")
    ap.add_argument("--kit_budget", type=int, default=200, help="CMA-ES worlds per fitted number, per run")
    ap.add_argument("--n", type=int, default=1000, help="simulated test objects per reality")
    ap.add_argument("--n_cma", type=int, default=100)
    ap.add_argument("--draws", type=int, default=30, help="C6 draws per object")
    ap.add_argument("--skip", nargs="*", default=[], choices=["simulated", "c6"])
    ap.add_argument("--editor", default=os.path.join("checkpoints", CHECKPOINT))
    ap.add_argument("--out", default=os.path.join("data", "robot_cal"))
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    assert os.path.exists(a.editor), a.editor
    os.makedirs(a.out, exist_ok=True)
    with mp.get_context("spawn").Pool(a.processes) as pool:
        table = robot_fits(pool, a)
        if "simulated" not in a.skip:
            simulated(table, pool, a, a.editor)
        if "c6" not in a.skip:
            c6(table, pool, a, a.editor)


if __name__ == "__main__":
    main()
