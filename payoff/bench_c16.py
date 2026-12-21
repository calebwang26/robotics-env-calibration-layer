"""C16: keep-start, chosen test pushes & a tested uncertainty, in C6's setting.

Rules, written before any scoring draw: docs/c16_rules.md. The options themselves
are in payoff/active.py & payoff/editor.py. This file runs C6's episodes
(payoff/real_objects.py: 18 YCB objects, Part B's estimates or defaults) with the
options on & off, on the same draws, & prints the tables of RESULTS.md.

    uv run python -m payoff.bench_c16 score --processes 3
    uv run python -m payoff.bench_c16 report

Two worlds:
    same    reality is the simulator that plans & calibrates (C6's easy case)
    robot   reality has Part A's pusher (payoff/mismatch.py) & the simulator was
            corrected by a robot calibration on 3 known objects (A19); the three
            fitted robots are in ROBOTS, episode d uses robot d mod 3

Every calibrated row is named "start + pushes how-pushed, calibrator". Rows of
one start & push mode share their recording; with 5 pushes the first 2 are those
of the 2-push row.
"""

import argparse
import json
import math
import multiprocessing
import os
import time

import numpy as np

from payoff import active, mismatch
from payoff import real_objects as ro
from payoff.calibrate import (NAMES, CmaCalibrator, Pushes, mean_std, search_coordinates)
from payoff.env import Simulator, initial_state
from payoff.experiment import TARGET_YAW, Condition, final_errors, make_belief
from payoff.metrics import bootstrap_ci, paired_difference
from payoff.planner import run_closed_loop, run_open_loop

EDITOR = "checkpoints/c6_editor_300k.pt"
OUT = os.path.join("data", "c16", "results.json")
WORLDS = {2: 100, 5: 300}       # C6's CMA-ES budgets
STARTS = {"same": ("part_b", "defaults"), "robot": ("part_b",)}
START_NAMES = {"part_b": "Part B", "defaults": "defaults"}
# Fitted by payoff.robot_cal.RobotCalibrator (seed k) to 3 known objects pushed 5
# times each by Part A's pusher (true: 0.5 kg, damping 5, gain 1), kits drawn from
# default_rng([7016, k]), recorded with default_rng([7016, k, 1]).
ROBOTS = ({"pusher_mass": 0.4997, "pusher_damping": 5.0049, "force_gain": 1.0001},
          {"pusher_mass": 0.4262, "pusher_damping": 4.9957, "force_gain": 0.9461},
          {"pusher_mass": 0.3033, "pusher_damping": 6.6334, "force_gain": 0.9811})
REALITY = mismatch.HELD_OUT["Part A's pusher"]


def first(pushes, n):
    return Pushes(pushes.pusher_xy[:n], pushes.force_xy[:n], pushes.seen[:n])


def make_pushes(mode, sim, real, estimate, seed, n):
    """(pushes, runs simulated to choose the first k, risks). A run is one push in one world."""
    if mode == "random":
        return ro.recorded_pushes(sim, real, estimate, seed, n), (0,) * n, (math.nan,) * n
    chosen = active.choose_pushes(sim, estimate, n, active.camera(sim, real, seed),
                                  np.random.default_rng([seed, 5]), score=mode == "chosen")
    return chosen.pushes, chosen.worlds, chosen.risk


def numbers(estimate):
    """An estimate in search coordinates: [mean x 4, std x 4]."""
    mean, std = search_coordinates(*mean_std(estimate))
    return [float(v) for v in (*mean, *std)]


def land(sim, real, estimate, seed, target, config, start):
    """Exactly how real_objects.run_episode plans & scores a row."""
    belief, _ = make_belief(sim, Condition("mean planning"), estimate, None, None)
    rng = np.random.default_rng([seed, 1])
    opened, commands = run_open_loop(sim, real, belief, start, target, TARGET_YAW, config, rng)
    closed = run_closed_loop(sim, real, belief, start, target, TARGET_YAW, config, rng,
                             first_commands=commands)
    (o, _, o_lost), (c, _, c_lost) = (final_errors(s, target, sim.size) for s in (opened, closed))
    return {"open": o, "open_lost": o_lost, "closed": c, "closed_lost": c_lost}


def run_episode(sim, seed, obj, world, modes=("random", "chosen"), landings=True):
    true, target = ro.draw_episode(np.random.default_rng([seed, 0]), obj)
    real = sim.model_with(true, REALITY if world == "robot" else None)
    config, still = ro.planner_config(obj["size"]), initial_state(real)
    editor = ro._load_editor(EDITOR)
    out = {"seed": seed, "object": obj["scan"], "world": world, "rows": {}, "pushes": {},
           "true": [math.log(true["friction"]), math.log(true["mass"]), true["com_x"], true["com_y"]]}

    def add(name, estimate, runs=0, seconds=0.0, like=None, **more):
        """like: the row whose numbers this one repeats, so whose landing it shares."""
        row = {"numbers": numbers(estimate), "runs": runs, "seconds": seconds, **more}
        if landings:
            row.update({k: out["rows"][like][k] for k in ("open", "open_lost", "closed", "closed_lost")}
                       if like else land(sim, real, estimate, seed, target, config, still))
        out["rows"][name] = row

    add("truth", ro.starting_estimate("truth", true, obj))
    for start in STARTS[world]:
        estimate, label = ro.starting_estimate(start, true, obj), START_NAMES[start]
        add(f"{label}, no pushes", estimate)
        for mode in modes:
            clock = time.perf_counter()
            pushes, choosing, risk = make_pushes(mode, sim, real, estimate, seed, max(WORLDS))
            per_push = (time.perf_counter() - clock) / max(choosing[-1], 1)
            out["pushes"][f"{label}, {mode}"] = {
                "force": np.linalg.norm(pushes.force_xy, axis=1).tolist(), "risk": list(risk),
                "lost": np.isnan(pushes.seen[:, -1, 0]).tolist(),
                "moved": np.linalg.norm(np.nan_to_num(pushes.seen[:, -1, :2]), axis=1).tolist()}
            for k, worlds in WORLDS.items():
                some, spent = first(pushes, k), choosing[k - 1]
                prefix = f"{label} + {k} {mode}, "
                for name, calibrate in (
                        ("CMA-ES", CmaCalibrator(sim, worlds, seed)),
                        ("editor", active_editor(sim, editor, False)),
                        ("editor, keep-start", active_editor(sim, editor, True))):
                    clock = time.perf_counter()
                    fitted = calibrate(estimate, some)
                    took = time.perf_counter() - clock
                    kept = getattr(calibrate, "kept_start", False)
                    same = name.endswith("keep-start") and not kept
                    more = {"kept": kept}
                    if name.endswith("keep-start") and same:
                        more = {**out["rows"][prefix + "editor"], **more}
                        more = {key: more[key] for key in ("kept", "tested_std", "tested_seconds")}
                    else:
                        clock = time.perf_counter()
                        belief = active.tested_belief(sim, estimate, fitted, some,
                                                      np.random.default_rng([seed, 6]))
                        more["tested_std"] = numbers(active.with_std(fitted, belief, ""))[4:]
                        more["tested_seconds"] = time.perf_counter() - clock
                    add(prefix + name, fitted, spent + k * calibrate.worlds_used,
                        spent * per_push + took, prefix + "editor" if same else None, **more)
    return out


def active_editor(sim, editor, keep_start):
    from payoff.editor import EditorCalibrator
    return EditorCalibrator(sim, editor, keep_start=keep_start)


def run_job(job):
    obj, draw, offset, world, modes, landings = job
    robot = mismatch.Reality(**ROBOTS[draw % len(ROBOTS)]) if world == "robot" else None
    sim = Simulator(nthread=1, size=obj["size"], reality=robot)
    try:
        return run_episode(sim, 1000 * obj["id"] + offset + draw, obj, world, modes, landings)
    finally:
        sim.close()


def run(draws, offset, processes, modes=("random", "chosen"), landings=True, only=None):
    """draws: {world: draws per object}. Seeds as C6's: 1000 x YCB number + offset + draw."""
    jobs = [(obj, d, offset, world, modes, landings) for world, n in draws.items()
            for d in range(n) for obj in ro.load_objects(only)]
    started, results = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for i, e in enumerate(pool.imap(run_job, jobs)):
            results.append(e)
            if (i + 1) % 18 == 0:
                print(f"  {i + 1} of {len(jobs)}, {time.perf_counter() - started:.0f} s", flush=True)
    return results


# --- tables ------------------------------------------------------------------------

def table_of(results, value):
    """value(episode) as [objects, draws], for a bootstrap over objects."""
    return ro.by_object(results, value)


def interval(table, scale=1.0, digits=1, statistic=np.mean):
    low, high = bootstrap_ci(table, statistic)
    return f"{scale * statistic(table):.{digits}f} [{scale * low:.{digits}f}, {scale * high:.{digits}f}]"


def difference(results, a, b, key):
    d = paired_difference(table_of(results, lambda e: e["rows"][a][key]),
                          table_of(results, lambda e: e["rows"][b][key]))
    return f"{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]"


def miss(e, name):
    return np.array(e["rows"][name]["numbers"][:4]) - np.array(e["true"])


def landing_table(results):
    lines = ["| planned with | open-loop mean, cm | median | lost | closed-loop mean, cm | median | lost |",
             "|---|---|---|---|---|---|---|"]
    for name in results[0]["rows"]:
        cells = []
        for m in ("open", "closed"):
            t = table_of(results, lambda e: e["rows"][name][m])
            lost = np.mean([e["rows"][name][m + "_lost"] for e in results])
            cells += [interval(t, 100), f"{100 * np.median(t):.1f}", f"{lost:.0%}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def number_table(results):
    lines = ["| numbers | friction error | mass error | center of mass, mm | runs simulated | seconds |",
             "|---|---|---|---|---|---|"]
    for name in results[0]["rows"]:
        d = np.array([miss(e, name) for e in results])
        size = [f"{np.median(np.expm1(np.abs(d[:, i]))):.0%}" for i in (0, 1)]
        com = 1000 * np.median(np.hypot(d[:, 2], d[:, 3]))
        runs, sec = (np.mean([e["rows"][name][k] for e in results]) for k in ("runs", "seconds"))
        lines.append(f"| {name} | {size[0]} | {size[1]} | {com:.1f} | {runs:.0f} | {sec:.2f} |")
    return "\n".join(lines)


def coverage(results, name, which):
    """[episodes, 4] misses in stds. which: "own" (the calibrator's) or "tested"."""
    std = [e["rows"][name]["numbers"][4:] if which == "own" else e["rows"][name]["tested_std"]
           for e in results]
    return np.abs([miss(e, name) for e in results]) / np.maximum(std, 1e-12)


def coverage_table(results):
    lines = ["| estimate | whose std | " + " | ".join(
        f"{n}: 68% / 95%" for n in ("friction", "mass", "com x", "com y")) +
        " | all four: 68% | 95% | median std (friction, mass) |", "|---|---|" + "---|" * 7]
    for name in results[0]["rows"]:
        if name == "truth":
            continue
        for which in ("own", "tested"):
            if which == "tested" and "tested_std" not in results[0]["rows"][name]:
                continue
            z = coverage(results, name, which)
            cells = [f"{(z[:, i] < 1).mean():.0%} / {(z[:, i] < 1.96).mean():.0%}" for i in range(4)]
            for limit in (1, 1.96):
                hit = iter((z < limit).mean(axis=1))
                cells.append(interval(table_of(results, lambda e: next(hit)), 100, 0))
            std = np.median([e["rows"][name]["numbers"][4:6] if which == "own"
                             else e["rows"][name]["tested_std"][:2] for e in results], axis=0)
            label = "prior" if "no pushes" in name else which
            lines.append(f"| {name} | {label} | " + " | ".join(cells) + f" | {std[0]:.2f}, {std[1]:.2f} |")
    return "\n".join(lines)


def comparison_table(results, pairs):
    lines = ["| first minus second (negative: the first lands closer) | open-loop, cm | closed-loop, cm |",
             "|---|---|---|"]
    for a, b in pairs:
        lines.append(f"| {a} minus {b} | {difference(results, a, b, 'open')} | "
                     f"{difference(results, a, b, 'closed')} |")
    return "\n".join(lines)


def pairs_of(results):
    names = [n for n in results[0]["rows"] if "+" in n]
    pairs = [(n, n.replace("chosen", "random")) for n in names if "chosen" in n]
    pairs += [(n, n.replace(", keep-start", "")) for n in names if "keep-start" in n]
    pairs += [(n, n.replace("Part B", "defaults")) for n in names
              if n.startswith("Part B") and n.replace("Part B", "defaults") in names]
    pairs += [(n, n.replace("editor", "CMA-ES")) for n in names if n.endswith("editor")]
    return pairs


def push_table(results):
    lines = ["| pushes | force, N | moved, cm | left the view |", "|---|---|---|---|"]
    for key in results[0]["pushes"]:
        p = [e["pushes"][key] for e in results]
        lines.append(f"| {key} | {np.median([x['force'] for x in p]):.1f} | "
                     f"{100 * np.median([x['moved'] for x in p]):.1f} | {np.mean([x['lost'] for x in p]):.1%} |")
    return "\n".join(lines)


def report(results):
    for world in dict.fromkeys(e["world"] for e in results):
        some = [e for e in results if e["world"] == world]
        print(f"\n## World: {world}, {len(some)} episodes")
        if "open" in some[0]["rows"]["truth"]:
            print("\n### Landing\n\n" + landing_table(some))
            print("\n### Paired differences\n\n" + comparison_table(some, pairs_of(some)))
        print("\n### Numbers & cost\n\n" + number_table(some))
        print("\n### Coverage\n\n" + coverage_table(some))
        print("\n### The test pushes\n\n" + push_table(some))
        kept = [e["rows"][n]["kept"] for e in some for n in e["rows"] if "keep-start" in n]
        print(f"\nkeep-start kept the start in {np.mean(kept):.1%} of {len(kept)} editor runs")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("score", "report"))
    ap.add_argument("--draws", type=int, default=5, help="per object, reality = simulator")
    ap.add_argument("--robot-draws", type=int, default=3, help="per object, robot-calibrated world")
    ap.add_argument("--offset", type=int, default=900, help="development uses 700")
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--modes", nargs="*", default=["random", "chosen"])
    ap.add_argument("--no-landing", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.step == "score":
        clock = time.perf_counter()
        results = run({"same": a.draws, "robot": a.robot_draws}, a.offset, a.processes,
                      tuple(a.modes), not a.no_landing)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f)
        print(f"{len(results)} episodes, {(time.perf_counter() - clock) / 60:.1f} minutes")
    with open(a.out, encoding="utf-8") as f:
        report(json.load(f))


if __name__ == "__main__":
    main()
