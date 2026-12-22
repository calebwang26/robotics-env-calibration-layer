"""Does a force sensor at the pusher make the object's fitted numbers & the landing better?
(tracker item C21, rules: docs/c21_rules.md)

Benchmark v2's episodes on the 17 sliding objects, in fresh realities shared with C22, with the
robot calibrated by today's default (payoff.robot_id.robot_to_plan_with). The rows differ only in
how the object is calibrated from the same 5 test pushes (payoff/force_cal.py). Every finished
robot fit & episode is appended to a file, so a stopped run picks up where it was.

    uv run python -m payoff.bench_c21 --fits-only --processes 40   # robots, 2.3 GB per process
    uv run python -m payoff.bench_c21 --processes 64               # episodes, tables, decision
    uv run python -m payoff.bench_c21 --report                     # tables of whatever is finished
    uv run python -m payoff.bench_c21 --dev                        # seen realities, no private files
"""

import argparse
import json
import math
import multiprocessing
import os
import platform
import time
from dataclasses import asdict

import mujoco
import numpy as np

from payoff import bench_c18 as c18
from payoff import bench_v2 as b2
from payoff import force_cal as fc
from payoff import metrics
from payoff import real_objects as ro
from payoff.mismatch import Reality
from payoff.scan_world import ScanSim, true_numbers

FOLDER = os.path.join("data", "c21")
RANDOM, NEAR = tuple(range(500, 540)), tuple(range(30, 50))
DRAW = 500  # first episode number; the k-th reality's episodes get DRAW + k: 500 to 559
PUSHES = 5

TRUTH, TODAY, NO_FORCE, GOOD, BAD = "true numbers", "today's fit", "noise units, no force", "good sensor", "bad sensor"
ROWS = (TRUTH, TODAY, NO_FORCE, GOOD, BAD)
MAIN = (NO_FORCE, GOOD)
PAIRS = (MAIN, (TODAY, GOOD), (TODAY, NO_FORCE), (NO_FORCE, BAD), (BAD, GOOD), (GOOD, TRUTH))
SENSORS = {GOOD: fc.GOOD, BAD: fc.BAD}

# Development: C20's fits in realities already seen (the surface stays at C6's).
DEV_FITS = {
    "near 0": (0.09668, 1.064, 0.2957, 0.9387), "near 1": (0.1005, 1.049, 0.3009, 0.9584),
    "near 2": (0.09534, 0.9335, 0.3047, 0.9299), "near 4": (0.103, 0.9824, 0.3015, 1.007),
    "near 5": (0.09409, 0.9803, 0.2999, 1.076), "near 6": (0.107, 0.9359, 0.3027, 0.9234),
    "random 302": (0.08979, 0.8444, 0.2409, 1.012), "random 303": (0.07339, 3.111, 0.5319, 0.8446),
    "random 304": (0.2698, 2.031, 0.3741, 1.006), "random 306": (0.06458, 0.589, 0.3548, 0.8971),
    "random 307": (0.1999, 1.102, 0.3016, 0.9811), "random 308": (0.08268, 2.309, 0.2081, 1.264),
    "random 309": (0.2156, 0.5649, 0.325, 0.8372), "random 310": (0.17, 3.382, 0.2301, 0.9184),
    "random 311": (0.197, 1.35, 0.5855, 0.8383), "random 312": (0.06634, 1.244, 0.3812, 0.964),
    "random 313": (0.06236, 0.8667, 0.5388, 1.281)}
DEV_DRAW = 280


def fresh_names():
    return [f"random {k}" for k in RANDOM] + [f"near {k}" for k in NEAR]


# --- robots ----------------------------------------------------------------------------------
def fit_jobs(kit):
    """C20's fit, exactly as `bench_c18 --search` runs it."""
    return {(n, c18.C20): (n, c18.C20, kit) for n in fresh_names()}


def robots(done):
    """{reality's name: the robot to plan in}: what robot_id.robot_to_plan_with returns, the
    guarded fit with the surface at C6's."""
    return {n: r[f"{c18.C20}, C6's surface"] for n, r in c18.fits_by_reality(done).items() if c18.C20 in r}


# --- objects ---------------------------------------------------------------------------------
def objects_without_estimates():
    """The sliding objects without Part B's private files: only the `defaults` start works."""
    ready = (b2.prepare(o, lie=o["set"] == "C6") for o in b2.scored_objects()[0])
    return [o for o in ready if o["class"] == "slides"]


# --- one episode -------------------------------------------------------------------------------
def episode(job):
    """(object, reality's name, robot, seed, start, rows) -> one line of the results file."""
    obj, name, robot, seed, begin, rows = job
    reality, config = b2.reality_of(name), ro.planner_config(obj["size"])
    sim, real_sim, out = ScanSim(obj, reality=robot), ScanSim(obj), {}
    try:
        friction, target = b2.draw_episode(seed)
        real, true = real_sim.model_with(b2.scan_numbers(obj, friction), reality), true_numbers(obj, friction)
        start = b2.rest_state(real)
        sim.start = sim.seen(start)
        guess = ro.starting_estimate(begin, true, obj)
        pushes = b2.random_pushes(sim, guess, PUSHES, seed)
        for row in rows:
            began, measured, worlds = time.perf_counter(), None, 0
            estimate = ro.starting_estimate("truth", true, obj) if row == TRUTH else guess
            if row != TRUTH:
                seen = fc.record(real_sim, real, reality, start, pushes, seed, SENSORS.get(row))
                fit = b2.cma(sim, b2.Row("", "", pushes=PUSHES), seed) if row == TODAY else fc.ForceCalibrator(sim, seed=seed)
                estimate = fit(guess, seen)
                worlds, measured = fit.worlds_used, getattr(fit, "measured_mass", None)
            believed = {n: p.mean for n, p in estimate.params.items()}
            out[row] = {**land(sim, real_sim, real, start, target, obj, estimate, seed, config),
                        "believed": believed, "measured_mass": measured or believed["mass"], "worlds": worlds,
                        "seconds": time.perf_counter() - began}
    finally:
        sim.close()
        real_sim.close()
    return {"key": [obj["scan"], name], "object": obj["scan"], "class": obj["class"], "set": obj["set"], "seed": seed,
            "reality": name, "true": true, "true_robot": asdict(reality), "robot": asdict(robot),
            "do_nothing": float(np.linalg.norm(target)), "rows": out}


def land(sim, real_sim, real, start, target, obj, estimate, seed, config):
    """Plan from the estimate's means & push in reality: `b2.play_row` told that these are the
    numbers, with no test pushes of its own."""
    numbers = {n: p.mean for n, p in estimate.params.items()}
    played = b2.play_row(sim, real_sim, real, start, target, numbers, obj, b2.Row("", "truth"), seed, config)
    return {m: played[m] for m in ("open", "closed")}


def episode_jobs(objects, names, plan_with, draw, begin):
    """{key: job}: every object meets every reality whose robot is known, once."""
    return {(o["scan"], n): (o, n, plan_with[n], b2.seeds_of(o, draw + i, 1)[0], begin, ROWS)
            for o in objects for i, n in enumerate(names) if n in plan_with}


# --- what is compared ----------------------------------------------------------------------------
def log_error(found, true):
    return abs(math.log(found / true))


def measured_mass_error(e, row):
    """Of the object's real mass, as a kitchen scale would show it."""
    return log_error(e["rows"][row]["measured_mass"], e["true"]["mass"])


def relative_mass_error(e, row):
    """Of the mass that suits the calibrated robot: a robot whose gain (& mass & damping) came out
    5% too high needs an object 5% too heavy."""
    scale = e["robot"]["force_gain"] / e["true_robot"]["force_gain"]
    return log_error(e["rows"][row]["believed"]["mass"], e["true"]["mass"] * scale)


def friction_error(e, row):
    return log_error(e["rows"][row]["believed"]["friction"], e["true"]["friction"])


def weight_error(e, row):
    """Of friction x real mass, what a steady push needs."""
    r, t = e["rows"][row], e["true"]
    return log_error(r["believed"]["friction"] * r["measured_mass"], t["friction"] * t["mass"])


def com_error(e, row):
    """m"""
    b, t = e["rows"][row]["believed"], e["true"]
    return math.hypot(b["com_x"] - t["com_x"], b["com_y"] - t["com_y"])


def landing(mode):
    return lambda e, row: e["rows"][row][mode]["error"]


NUMBERS = {"mass": measured_mass_error, "mass to plan with": relative_mass_error, "friction": friction_error,
           "friction x mass": weight_error, "center of mass": com_error}


def difference(done, group, first, second, error):
    """[objects, realities]: the first row's error minus the second's; positive: the second is better."""
    mine = sorted((e for e in done if e["reality"].startswith(group)), key=lambda e: (e["object"], e["reality"]))
    return ro.by_object(mine, lambda e: error(e, first) - error(e, second))


def verdict(values, level=0.95):
    """From the interval that draws objects & realities anew together (C19's `both`)."""
    low, high = c18.both(values, level)
    return "closer" if low > 0 else "farther" if high < 0 else "not shown"


# --- report --------------------------------------------------------------------------------------
def view(done, group):
    """One group's episodes in the shape payoff.bench_c18's tables read."""
    return b2.view(sorted((e for e in done if e["reality"].startswith(group)),
                          key=lambda e: (e["object"], e["reality"])), "slides")


def number_table(done, group):
    """Median (mean) error of the fitted numbers over episodes, as |ln(found / true)| in %."""
    mine = [e for e in done if e["reality"].startswith(group)]
    lines = ["| fit | " + " | ".join(f"{n}, {'mm' if 'center' in n else '%'}" for n in NUMBERS) + " | mass, worst tenth above, % |",
             "|---|" + "---|" * (len(NUMBERS) + 1)]
    for row in ROWS[1:]:
        cells = []
        for name, error in NUMBERS.items():
            x = np.array([error(e, row) for e in mine]) * (1000 if "center" in name else 100)
            cells.append(f"{np.median(x):.1f} ({x.mean():.1f})")
        worst = np.percentile([100 * measured_mass_error(e, row) for e in mine], 90)
        lines.append(f"| {row} | " + " | ".join(cells) + f" | {worst:.0f} |")
    return "\n".join(lines)


def pair_table(done, group, pairs=PAIRS):
    """First minus second; positive: the second is better. Objects & realities drawn anew together."""
    errors = {**NUMBERS, "landing, open-loop": landing("open"), "landing, closed-loop": landing("closed")}
    lines = ["| first | second | error of | first minus second | 95%, both together | verdict | realities better |",
             "|---|---|---|---|---|---|---|"]
    for a, b in pairs:
        for name, error in errors.items():
            if TRUTH in (a, b) and name in NUMBERS:
                continue
            d = difference(done, group, a, b, error)
            unit, size = ("mm", 1000) if "center" in name else ("cm", 100) if "landing" in name else ("%", 100)
            low, high = c18.both(d, 0.95)
            lines.append(f"| {a} | {b} | {name} | {size * d.mean():.2f} {unit} | [{size * low:.2f}, {size * high:.2f}] | "
                         f"{verdict(d)} | {int((d.mean(axis=0) > 0).sum())} of {d.shape[1]} |")
    return "\n".join(lines)


def robot_table(fits):
    """How far each fitted robot's common scale is off, before the guard."""
    e = {g: [abs(math.log(r["fitted"]["pusher_mass"] / r["true"]["pusher_mass"])) for r in fits if r["key"][0].startswith(g)]
         for g in ("random", "near")}
    return "\n".join(["| robots | fitted | scale error, median | worst |", "|---|---|---|---|"] + [
        f"| {g} | {len(x)} | {100 * np.median(x):.1f}% | {100 * max(x):.1f}% |" for g, x in e.items() if x])


WORTH = 0.01  # m: a landing gain below this would not be worth a sensor


def decide(random, near, mass):
    """The rules' outcome (docs/c21_rules.md). random & near: {pair: [objects, realities] of
    open-loop landing differences} for MAIN & (TODAY, NO_FORCE); mass: the same of the real mass's
    error for MAIN, random realities. Returns (about the force, about the loss)."""
    said, harmed = verdict(random[MAIN]), verdict(near[MAIN]) == "farther"
    if said == "farther" or harmed:
        force = "the force must not be used for planning"
    elif said == "closer":
        force = "the force joins the default calibration wherever a sensor is there"
    else:
        ruled_out = c18.both(random[MAIN], 0.95)[1] < WORTH
        force = "no sensor for landing: a closer landing is not shown, " + (
            "& a gain of 1 cm is ruled out" if ruled_out else "though a gain of 1 cm is not ruled out")
    force += ("; it does make the object's real mass more accurate" if verdict(mass) == "closer"
              else "; a more accurate real mass is not shown")
    switch = verdict(random[TODAY, NO_FORCE]) == "closer" and verdict(near[TODAY, NO_FORCE]) != "farther"
    return force, "the noise-unit loss becomes the default for new work" if switch else "today's loss stays the default"


def report(done, fits):
    if fits:
        print("### Robots\n\n" + robot_table(fits))
    for group in ("random", "near"):
        if not any(e["reality"].startswith(group) for e in done):
            continue
        mine = view(done, group)
        full = len({(e["object"], e["reality"]) for e in mine}) == len({e["object"] for e in mine}) * len({e["reality"] for e in mine})
        print(f"\n### {group}: {len(mine)} episodes\n\nErrors of the fitted numbers, median (mean)\n\n{number_table(done, group)}")
        if full:  # the tables below need every object in every reality
            print("\n" + c18.row_table(mine, [b2.Row(r, "") for r in ROWS]) + "\n\n" + pair_table(done, group))
            print("\nMean open-loop error per reality, cm\n\n" + c18.reality_table(mine, [b2.Row(r, "") for r in ROWS]))
    names = fresh_names()
    wanted = 17 * len(names)
    if len([e for e in done if e["reality"] in names]) < wanted:
        return print(f"\nNo decision: {len(done)} of {wanted} episodes are done.")
    landed = [{p: difference(done, g, *p, landing("open")) for p in (MAIN, (TODAY, NO_FORCE))} for g in ("random", "near")]
    force, loss = decide(*landed, difference(done, "random", *MAIN, measured_mass_error))
    print(f"\n**By the rules.** Force: {force}. Loss: {loss}.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", action="store_true", help="seen realities, saved robots, `defaults` start; decides nothing")
    ap.add_argument("--report", action="store_true", help="no new runs")
    ap.add_argument("--fits-only", action="store_true", help="only calibrate the robots")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                        "VECLIB_MAXIMUM_THREADS")})
    folder = os.path.join(FOLDER, "dev") if a.dev else FOLDER
    fits_file, episodes_file = (os.path.join(folder, f) for f in ("fits.jsonl", "episodes.jsonl"))
    if a.report:
        return report(c18.read(episodes_file), c18.read(fits_file))
    print(f"{platform.platform()}, {os.cpu_count()} cores, {a.processes} processes, mujoco "
          f"{mujoco.__version__}, numpy {np.__version__}", flush=True)
    if a.dev:
        plan_with = {n: Reality(**dict(zip(b2.ROBOT_SETTINGS, f))) for n, f in DEV_FITS.items()}
        jobs = episode_jobs(objects_without_estimates(), list(DEV_FITS), plan_with, DEV_DRAW, "defaults")
        return report(c18.run(episode, jobs, episodes_file, a.processes), [])
    fits = c18.run(c18.fit, fit_jobs(b2.load_kit()), fits_file, a.processes)
    if a.fits_only:
        return print(robot_table(fits))
    objects = [o for o in b2.load_objects() if o["class"] == "slides"]
    jobs = episode_jobs(objects, fresh_names(), robots(fits), DRAW, "part_b")
    report(c18.run(episode, jobs, episodes_file, a.processes), fits)


if __name__ == "__main__":
    main()
