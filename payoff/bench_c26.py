"""Do extra test pushes help most where the calibration looks wrong? (tracker item C26, development
only; the confirmation that has not been run: docs/c26_confirmation.md)

Benchmark v2's episodes, played as in payoff/bench_c22.py. Each episode is played three ways, all
from the same 5 filmed test pushes:

    today           C22's: 300 worlds, today's number of plans
    larger budget   460 worlds, 9 times the plans
    always          the same, then 3 more pushes sized from that fit & a second fit on all 8

The other two arms need no runs of their own, because an episode either gets the extra pushes or
does not:

    self-check      "always" where the warning (payoff/self_check.py) is above the threshold,
                    "larger budget" elsewhere
    random extra    the extra pushes given to the same share of episodes, drawn blindly: its
                    expected landing is (1 - share) x larger budget + share x always, so there is
                    no luck of the draw in it

Random extra minus self-check = the covariance of "was warned" & "gained from more pushes". It is
the comparison that matters: against the larger budget a gain may only say that 8 pushes beat 5.

    uv run python -m payoff.bench_c26 pick --processes 5     # half A: signal & threshold are set here
    uv run python -m payoff.bench_c26 check --processes 5    # half B: everything fixed
    uv run python -m payoff.bench_c26 pick --report
    uv run python -m payoff.bench_c26 confirm --processes 64  # NOT RUN YET: docs/c26_confirmation.md

Robots: C20's 'random 400 to 409' & 'near 10 to 13', with C20's fits. Episode numbers 910 to 943.
Neither C22 nor C25 used any of them (C22: random 302 to 313 & 500 to 539, near 0 to 6 & 30 to 49,
episodes 340 to 356 & 600 to 659; C25: C22's development robots, episodes 800 to 899).
"""

import argparse
import os
import platform
import time
from dataclasses import replace

import mujoco
import numpy as np

from payoff import bench_c18 as c18
from payoff import bench_c22 as c22
from payoff import bench_v2 as b2
from payoff import posterior as po
from payoff import real_objects as ro
from payoff import self_check as sc
from payoff.calibrate import CmaCalibrator
from payoff.mismatch import SAME
from payoff.scan_world import ScanSim, true_numbers

FOLDER = os.path.join("data", "c26")
STARTS = {"defaults": 910, "light": 930}  # first episode number, one per robot
LIGHT = 1 / 3  # "light": the guess's mass is a third of the true one, as Part B's of the padlock
# (pusher mass, damping, pusher friction, motor gain) by C20's search, surface left at C6's
FITS = {
    "near 10": (0.1024, 0.909, 0.3001, 0.8832), "near 11": (0.09418, 0.9727, 0.3006, 1.084),
    "near 12": (0.1097, 0.9616, 0.3007, 1.138), "near 13": (0.1107, 0.9387, 0.3005, 1.118),
    "random 400": (0.05865, 2.289, 0.428, 0.8007), "random 401": (0.3676, 0.7925, 0.2558, 1.195),
    "random 402": (0.144, 1.165, 0.509, 0.9972), "random 403": (0.2983, 1.744, 0.392, 1.036),
    "random 404": (0.165, 2.156, 0.4779, 1.069), "random 405": (0.2747, 0.8456, 0.5097, 0.8817),
    "random 406": (0.2092, 3.138, 0.3396, 1.182), "random 407": (0.1071, 0.6679, 0.2428, 1.157),
    "random 408": (0.3214, 1.494, 0.5705, 1.156), "random 409": (0.2052, 3.826, 0.3451, 0.804)}
HALVES = {"pick": ["near 10", "near 11"] + [f"random {k}" for k in range(400, 405)],
          "check": ["near 12", "near 13"] + [f"random {k}" for k in range(405, 410)]}
SHARE = 0.2      # of the episodes of half A lie above its threshold (the share studied on C22's)
# The pick from half A, committed before half B was run: of the two signals the one with the larger
# main comparison, closed-loop, at half A's 80th percentile (0.501), rounded.
SIGNAL, THRESHOLD = "disagreement", 0.50
PADLOCK = "038_padlock"
MAIN = "random extra - self-check (main)"
# The confirmation: robots no item has used (tests check the names only), fitted on the spot.
FRESH = [f"random {k}" for k in range(540, 580)] + [f"near {k}" for k in range(50, 70)]
FRESH_STARTS = {"defaults": 710, "light": 770}
BASE, ALWAYS = "larger budget", "always"


def starting(begin, true, obj):
    if begin != "light":
        return ro.starting_estimate(begin, true, obj)
    guess = ro.starting_estimate("defaults", true, obj)
    mass = guess.params["mass"]
    scale = LIGHT * true["mass"] / mass.mean
    return replace(guess, params={**guess.params, "mass": replace(mass, mean=scale * mass.mean, std=scale * mass.std)})


def play(job):
    """job = (object, reality, robot to plan with, seed, start). A line for the results file."""
    obj, name, robot, seed, begin = job
    began, config = time.perf_counter(), ro.planner_config(obj["size"])
    sim, real_sim = c22.CountingSim(obj), ScanSim(obj)
    try:
        friction, target = b2.draw_episode(seed)
        true = true_numbers(obj, friction)
        real = real_sim.model_with(b2.scan_numbers(obj, friction), b2.reality_of(name))
        start = b2.rest_state(real)
        sim.start, sim.reality = sim.seen(start), robot
        guess = starting(begin, true, obj)
        pushes, _ = b2.calibration_pushes(sim, real_sim, real, start, guess, b2.Row("", begin, pushes=c22.PUSHES), seed)
        spent, at = {}, 0

        def step(what):
            nonlocal at
            spent[what], at = sim.runs - at, sim.runs

        today = CmaCalibrator(sim, c22.WORLDS, seed)(guess, pushes)
        step("today, fit")
        fit = po.Recorder(sim, sc.WORLDS, seed)
        best = fit(guess, pushes)
        step("fit")
        warning = sc.warnings(fit, best, pushes, seed)
        step("check")
        # The extra pushes have camera errors of their own, away from every other stream.
        better, _ = sc.push_more(sim, guess, best, pushes, lambda p: b2.record(real_sim, real, start, p, 30_000_000 + seed), seed)
        step("second fit")
        rows = {}
        for row, estimate, settings in (("today", today, config), (BASE, best, c22.larger(config)),
                                        (ALWAYS, better, c22.larger(config))):
            numbers = c22.means(estimate)
            rows[row] = {**c22.land(sim, real_sim, real, start, target, obj, po.belief_over(sim, [numbers], numbers), seed, settings),
                         "believed": numbers}
            step(row + ", plans")
        episode = {"seed": seed, "object": obj["scan"], "class": obj["class"], "reality": name, "start": begin, "true": true,
                   "do_nothing": float(np.linalg.norm(target)), "warning": warning, "rows": rows, "spent": spent}
        return {"key": [obj["scan"], name, begin], "episodes": [episode], "seconds": time.perf_counter() - began,
                "peak_mb": c22.peak_mb()}
    finally:
        sim.close()
        real_sim.close()


def make_jobs(objects, half, robots=None):
    """robots: {name: robot to plan with} of the confirmation."""
    if robots is None:
        everyone = {n: replace(SAME, **dict(zip(b2.ROBOT_SETTINGS, fit))) for n, fit in FITS.items()}
        names, starts = HALVES[half], STARTS
    else:
        everyone, names, starts = robots, FRESH, FRESH_STARTS
    order = list(everyone) if robots is None else FRESH
    return {(o["scan"], n, s): (o, n, everyone[n], b2.seeds_of(o, first + order.index(n), 1)[0], s)
            for n in names for s, first in starts.items() for o in objects}


# --- report ------------------------------------------------------------------------------------
class Table:
    """The episodes as arrays [objects, robots, starts]; errors in cm (lost counts 1 m)."""

    def __init__(self, found, starts=tuple(STARTS)):
        self.objects, self.robots = (sorted({e[k] for e in found}) for k in ("object", "reality"))
        at = {(e["object"], e["reality"], e["start"]): e for e in found}
        self.found = [[[at[o, r, s] for s in starts] for r in self.robots] for o in self.objects]

    def of(self, value):
        return np.array([[[value(e) for e in line] for line in plane] for plane in self.found], dtype=float)

    def error(self, row, mode):
        return self.of(lambda e: 100 * e["rows"][row][mode]["error"])

    def wrong(self, row):
        return self.of(lambda e: sc.log_distance(e["rows"][row]["believed"], e["true"]))

    def warned(self, signal, threshold):
        return self.of(lambda e: e["warning"][signal] > threshold)


def resampled(statistic, *arrays, n=4000):
    """(value, low, high): 95% bootstrap over objects & robots drawn anew together.
    statistic(mean) gets a function that averages any of the arrays with the draw's weights."""
    rng, (o, r, _) = np.random.default_rng(0), arrays[0].shape
    flat = [a.mean(axis=2) for a in arrays]
    value = statistic(*(a.mean() for a in flat))
    rows, columns = (rng.multinomial(k, np.full(k, 1 / k), n) / k for k in (o, r))
    draws = statistic(*(((rows @ a) * columns).sum(axis=1) for a in flat))
    return (value, *np.percentile(draws, [2.5, 97.5]))


def differences(table, warned, mode):
    """{comparison: (value, low, high)}, cm; positive: the second lands closer."""
    base, always, today = (table.error(r, mode) for r in (BASE, ALWAYS, "today"))
    gain, one = base - always, lambda a: a
    share = warned.mean(axis=(1, 2), keepdims=True)  # per object
    return {
        MAIN: resampled(lambda wg, w, g: wg - w * g, warned * gain, warned, gain),
        # the same number of extra pushes for each object as the self-check gave it
        "random extra within each object - self-check": resampled(one, (warned - share) * gain),
        "larger budget - self-check": resampled(one, warned * gain),
        "larger budget - always": resampled(one, gain),
        "self-check - always": resampled(one, (1 - warned) * gain),
        "today - larger budget": resampled(one, today - base)}


def auc(score, bad):
    """Chance that a bad episode scores above another one (ties count half)."""
    a, b = score[bad][:, None], score[~bad][None]
    return float(((a > b) + 0.5 * (a == b)).mean()) if bad.any() and not bad.all() else float("nan")


def within(score, bad):
    """The same, comparing only episodes of one object (first axis)."""
    parts = [(auc(s, b), b.sum() * (~b).sum()) for s, b in zip(score, bad) if b.any() and not b.all()]
    return float(sum(a * n for a, n in parts) / sum(n for _, n in parts)) if parts else float("nan")


def spent(e):
    """Simulated pushes of each arm, where it does & does not make the extra pushes."""
    s = e["spent"]
    plain = s["fit"] + s[BASE + ", plans"]
    more = s["fit"] + s["second fit"] + s[ALWAYS + ", plans"]
    return s["today, fit"] + s["today, plans"], plain, more, s["check"]


def decide(main, against_base):
    """The confirmation's outcome from two closed-loop (value, low, high)."""
    if main[1] > 0 and against_base[1] > 0:
        return "the self-check works: extra pushes help more after a warning than spread blindly"
    if main[2] < 0:
        return "the self-check picks the wrong episodes"
    return "not shown; the self-check stays off"


def report(found, signal, threshold, title):
    t = Table(found)
    warned = t.warned(signal, threshold)
    share = warned.mean()
    print(f"\n## {title}: {len(found)} episodes, {len(t.objects)} objects x {len(t.robots)} robots x {len(STARTS)} starts\n\n"
          f"Warning: {signal} > {threshold:.3f}, {share:.1%} of episodes, {sc.EXTRA * share:.2f} extra pushes on average\n")
    today, plain, more, check = np.moveaxis(np.array([[[spent(e) for e in x] for x in y] for y in t.found]), -1, 0)
    cost = {"today": today, BASE: plain, "self-check": np.where(warned, more, plain) + check,
            "random extra": (1 - share) * plain + share * more, ALWAYS: more}
    print("| arm | open-loop, cm | closed-loop, cm | lost, closed | extra pushes | simulated pushes |\n|" + "---|" * 6)
    for arm, w in (("today", 0), (BASE, 0), ("self-check", warned), ("random extra", share), (ALWAYS, 1)):
        a, b = ("today", "today") if arm == "today" else (BASE, ALWAYS)
        mix = lambda f: ((1 - w) * f(a) + w * f(b))  # noqa: E731, B023
        cells = ["{:.2f} [{:.2f}, {:.2f}]".format(*resampled(lambda x: x, mix(lambda r: t.error(r, m)))) for m in ("open", "closed")]  # noqa: B023
        lost = mix(lambda r: t.of(lambda e: e["rows"][r]["closed"]["lost"])).sum()  # noqa: B023
        print(f"| {arm} | {cells[0]} | {cells[1]} | {lost:.1f} | {sc.EXTRA * np.mean(w):.2f} | {cost[arm].mean():,.0f} |")
    for who, keep in (("all objects", None), ("without the padlock", PADLOCK)):
        some = Table([e for e in found if e["object"] != keep])
        w = some.warned(signal, threshold)
        shown = {m: differences(some, w, m) for m in ("open", "closed")}
        print(f"\n| {who}: first minus second, cm | open-loop [95%] | closed-loop [95%] |\n|---|---|---|")
        for k in shown["open"]:
            print(f"| {k} | " + " | ".join("{:.2f} [{:.2f}, {:.2f}]".format(*shown[m][k]) for m in shown) + " |")
    print("\n| warned? | episodes | number error before | after more pushes | closed-loop before | after | landed closer |\n|" + "---|" * 7)
    miss, after = t.error(BASE, "closed"), t.error(ALWAYS, "closed")
    e0, e1 = t.wrong(BASE), t.wrong(ALWAYS)
    for word, i in (("yes", warned > 0), ("no", warned == 0)):
        if i.any():
            print(f"| {word} | {i.sum()} | {e0[i].mean():.3f} | {e1[i].mean():.3f} | {miss[i].mean():.2f} | {after[i].mean():.2f} | {(after < miss)[i].mean():.0%} |")
    print("\n| signal | AUC, worst 5% closed-loop | within objects | without the padlock | within, without | caught above the threshold share |\n|" + "---|" * 6)
    scores = {**{s: t.of(lambda e: e["warning"][s]) for s in sc.SIGNALS}, "true number error (not observable)": e0}  # noqa: B023
    other = np.array([o != PADLOCK for o in t.objects])
    for name, s in scores.items():
        bad = miss >= np.quantile(miss, 0.95)
        rest = miss[other] >= np.quantile(miss[other], 0.95)
        top = s > np.quantile(s, 1 - share)
        print(f"| {name} | {auc(s, bad):.2f} | {within(s, bad):.2f} | {auc(s[other], rest):.2f} | {within(s[other], rest):.2f} | {(top & bad).sum()} of {bad.sum()} |")
    print("\n| object | warned | number error, larger budget | always | closed-loop: larger budget | self-check | random extra | always |\n|" + "---|" * 8)
    for i, o in enumerate(t.objects):
        w = warned[i]
        print(f"| {o} | {w.mean():.0%} | {e0[i].mean():.2f} | {e1[i].mean():.2f} | {miss[i].mean():.2f} | {np.where(w, after[i], miss[i]).mean():.2f} | "
              f"{((1 - share) * miss[i] + share * after[i]).mean():.2f} | {after[i].mean():.2f} |")
    for s in STARTS:
        mine = Table([e for e in found if e["start"] == s], (s,))
        d = differences(mine, mine.warned(signal, threshold), "closed")
        print(f"\nStart {s}: closed-loop, larger budget {mine.error(BASE, 'closed').mean():.2f} cm; "
              + "; ".join("{} {:.2f} [{:.2f}, {:.2f}]".format(k, *d[k]) for k in list(d)[:4]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("half", choices=[*HALVES, "confirm"])
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--only", nargs="+", help="these objects only (smoke runs)")
    ap.add_argument("--robots", type=int, help="the first few robots only (smoke runs)")
    ap.add_argument("--report", action="store_true", help="no new runs")
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    path = os.path.join(FOLDER, f"{a.half}.jsonl")
    if a.report:
        done = c18.read(path)
    else:
        print(f"{platform.platform()}, {os.cpu_count()} cores, {a.processes} processes, mujoco "
              f"{mujoco.__version__}, numpy {np.__version__}", flush=True)
        fresh = c22.fresh_robots(FRESH, a.processes, os.path.join(FOLDER, "fits.jsonl")) if a.half == "confirm" else None
        jobs = make_jobs([o for o in c22.dev_objects() if not a.only or o["scan"] in a.only], a.half, fresh)
        jobs = {k: j for k, j in jobs.items() if k[1] in (HALVES.get(a.half) or FRESH)[:a.robots]}
        done = c18.run(play, jobs, path, a.processes)
    print(f"{sum(r['seconds'] for r in done) / 60:.0f} core-minutes, {np.mean([r['seconds'] for r in done]):.0f} s per episode")
    found = [e for r in done for e in r["episodes"]]
    # Only robots that have met every object from every start.
    count = len({(e["object"], e["start"]) for e in found})
    found = [e for e in found if sum(x["reality"] == e["reality"] for x in found) == count]
    picks = [(SIGNAL, THRESHOLD)] if THRESHOLD is not None else [
        (s, float(np.quantile([e["warning"][s] for e in found], 1 - SHARE))) for s in sc.SIGNALS]
    for signal, threshold in picks:
        report(found, signal, threshold, f"half {a.half}")
    if a.half == "confirm":
        if len(found) < c22.N_OBJECTS * len(FRESH) * len(FRESH_STARTS):
            return print("\nNo decision: some episodes are missing.")
        t = Table(found)
        d = differences(t, t.warned(SIGNAL, THRESHOLD), "closed")
        print(f"\n**By the rules: {decide(d[MAIN], d['larger budget - self-check'])}.**")


if __name__ == "__main__":
    main()
