"""Do pushes land closer when planned over all object numbers that explain the test pushes,
instead of over the best guess? (tracker item C22, rules: docs/c22_rules.md)

Benchmark v2's episodes (payoff/bench_v2.py: objects, camera, 5 random test pushes, planner,
scores). All rows of an episode share the test pushes & their films:

    truth          the true object numbers: what is left if calibration were perfect
    today          CMA-ES's single best guess, 300 worlds
    larger budget  the same, given as many simulated pushes as the set costs: CMA-ES gets
                   the sampler's worlds, the planner 9 times the plans
    independent    8 worlds with the set's values of each number, dealt out at random:
                   the same spread without the correlations
    set            8 worlds that explain the films (payoff/posterior.py)

Development also has "center" (the set's middle as a single guess) & "set, worst quarter".
Each finished robot fit & episode is appended to a file, so a stopped run picks up where it was.

    uv run python -m payoff.bench_c22 --dev                      # development, no private data
    uv run python -m payoff.bench_c22 --dev --coverage 1 3 5     # how often the truth is inside
    uv run python -m payoff.bench_c22 --fits-only --processes 24 # the fresh robots' fits
    uv run python -m payoff.bench_c22 --processes 64             # the fresh run & the decision
    uv run python -m payoff.bench_c22 --report                   # tables of whatever is finished
"""

import argparse
import multiprocessing
import os
import platform
import time
from dataclasses import replace

import mujoco
import numpy as np

from payoff import bench_c18 as c18
from payoff import bench_v2 as b2
from payoff import metrics
from payoff import posterior as po
from payoff import real_objects as ro
from payoff.calibrate import NAMES, start_state
from payoff.experiment import TARGET_YAW
from payoff.env import LOST_DISTANCE
from payoff.mismatch import SAME
from payoff.planner import execute, plan
from payoff.scan_world import ScanSim, true_numbers

try:
    import resource
except ImportError:  # Windows
    resource = None

FOLDER = os.path.join("data", "c22")
SHARED_FITS = os.path.join("data", "c21", "fits.jsonl")  # C21 uses the same fresh robots
WORLDS, PUSHES = 300, 5            # C6's large calibration, as "Part B + 5 CMA-ES"
SAMPLER_WORLDS = po.PER_ROUND * po.ROUNDS
ROWS = ("truth", "today", "larger budget", "independent", "set")
DEV_ROWS = (*ROWS, "center", "set, worst quarter")
WORST = 0.25

# --- the design ----------------------------------------------------------------------------
FRESH = tuple(f"random {k}" for k in range(500, 540)) + tuple(f"near {k}" for k in range(30, 50))
FRESH_DRAW, DEV_DRAW = 600, 340    # first episode number; one per reality
N_OBJECTS = 17
# Development: robots of C19 with fits by C20's search (surface left at C6's), & episode
# numbers no benchmark has used. (pusher mass, damping, pusher friction, motor gain)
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


def dev_robots():
    return {name: replace(SAME, **dict(zip(b2.ROBOT_SETTINGS, fit))) for name, fit in DEV_FITS.items()}


def dev_objects():
    """The 17 that slide, without Part B's estimates (private): development starts from the
    `defaults` estimate."""
    ready = (b2.prepare(o, lie=o["set"] == "C6") for o in b2.scored_objects()[0])
    return [o for o in ready if o["class"] == "slides"]


# --- one episode ------------------------------------------------------------------------------
class CountingSim(ScanSim):
    """Counts the simulated pushes, so that budgets are compared as spent, not as planned."""
    runs = 0

    def push(self, models, states, *args, **kwargs):
        self.runs += len(states)
        return super().push(models, states, *args, **kwargs)


def land(sim, real_sim, real, start, target, obj, belief, seed, config):
    """Plan with `belief` & push in reality, open & closed loop: the second half of
    bench_v2.play_row, which can only plan from a single guess (a test holds the two equal)."""
    rng = np.random.default_rng([seed, 1])
    commands, _ = plan(sim, belief, start_state(sim), target, TARGET_YAW, config, rng)
    ended, _, moving = b2.settle(real, execute(real_sim, real, start, commands))
    opened, state = b2.outcome(ended, moving, target), start
    for k in range(config.n_pushes):
        if k:
            now = b2.outcome(state, moving, target)
            if now["distance"] >= LOST_DISTANCE or (now["over"] and obj["class"] != "rolls"):
                break
            commands, _ = plan(sim, belief, sim.seen(state), target, TARGET_YAW, config, rng,
                               n_pushes=config.n_pushes - k)
        state, _, moving = b2.settle(real, execute(real_sim, real, state, commands[:1]))
    return {"open": opened, "closed": b2.outcome(state, moving, target)}


def means(estimate):
    return {n: estimate.params[n].mean for n in NAMES}


def larger(config):
    """The planner's settings with (N_WORLDS + 1) times the plans: 3 times as many per round &
    3 times the rounds. The set plans in 8 worlds & in its center, which aims."""
    assert po.N_WORLDS + 1 == 9
    return replace(config, population=3 * config.population, iterations=3 * config.iterations)


def play(job):
    """One object in one reality: job = (object, reality's name, robot to plan with, seed,
    start "defaults" or "part_b", rows). A line for the results file."""
    obj, name, robot, seed, begin, rows = job
    began, config = time.perf_counter(), ro.planner_config(obj["size"])
    sim, real_sim = CountingSim(obj), ScanSim(obj)
    try:
        friction, target = b2.draw_episode(seed)
        true = true_numbers(obj, friction)
        real = real_sim.model_with(b2.scan_numbers(obj, friction), b2.reality_of(name))
        start = b2.rest_state(real)
        sim.start, sim.reality = sim.seen(start), robot
        estimate = ro.starting_estimate(begin, true, obj)
        pushes, _ = b2.calibration_pushes(sim, real_sim, real, start, estimate,
                                          b2.Row("", begin, pushes=PUSHES), seed)
        fit = po.Recorder(sim, WORLDS, seed)
        best = means(fit(estimate, pushes))
        fit_runs = sim.runs
        cloud = po.plausible(fit.units, fit.losses, fit.scorer(pushes), np.random.default_rng([seed, 7]))
        cloud_runs = sim.runs
        units = po.pick(cloud, po.N_WORLDS, np.random.default_rng([seed, 8]))
        mixed = po.independent(units, np.random.default_rng([seed, 9]))
        center = fit.to_params(cloud.moments()[0])
        single = lambda numbers: po.belief_over(sim, [numbers], numbers)  # noqa: E731
        several = lambda us, worst=1.0: po.belief_over(sim, [fit.to_params(u) for u in us], center, worst)  # noqa: E731
        out = {}
        for row in rows:
            before, spent, settings = sim.runs, 0, config
            if row == "truth":
                numbers = true
            elif row == "today":
                numbers, spent = best, fit_runs
            elif row == "larger budget":
                numbers, settings = means(po.CmaCalibrator(sim, WORLDS + SAMPLER_WORLDS, seed)(estimate, pushes)), larger(config)
            else:
                numbers, spent = center, cloud_runs
            belief = {"independent": lambda: several(mixed), "set": lambda: several(units),
                      "set, worst quarter": lambda: several(units, WORST)}.get(row, lambda: single(numbers))()
            out[row] = {**land(sim, real_sim, real, start, target, obj, belief, seed, settings),
                        "believed": numbers, "worlds": 0}
            out[row]["runs"] = sim.runs - before + spent
        rank, spread = cloud.ranks(fit.to_units(true)), cloud.moments()
        away = fit.to_units(true) - spread[0]
        std = np.sqrt(np.diag(spread[1]))
        episode = {"seed": seed, "object": obj["scan"], "class": obj["class"], "set": obj["set"], "reality": name,
                   "true": true, "do_nothing": float(np.linalg.norm(target)), "rows": out,
                   "cloud": {"ranks": rank.tolist(), "std": (std * fit.span).tolist(), "ess": cloud.ess, "power": cloud.power,
                             "distance2": float(away @ np.linalg.solve(spread[1] + 1e-12 * np.eye(4), away)),
                             "correlation": float(spread[1][0, 1] / (std[0] * std[1] + 1e-15))}}
        return {"key": [obj["scan"], name], "episodes": [episode], "seconds": time.perf_counter() - began,
                "peak_mb": peak_mb()}
    finally:
        sim.close()
        real_sim.close()


def peak_mb():
    """Most memory this process has used, MB on Linux; not measured on Windows."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else float("nan")


def cover(job):
    """The cloud only, at several WIDEN: job = (object, reality, robot, seed, factors)."""
    obj, name, robot, seed, factors = job
    sim, real_sim = CountingSim(obj), ScanSim(obj)
    try:
        friction, _ = b2.draw_episode(seed)
        true = true_numbers(obj, friction)
        real = real_sim.model_with(b2.scan_numbers(obj, friction), b2.reality_of(name))
        start = b2.rest_state(real)
        sim.start, sim.reality = sim.seen(start), robot
        estimate = ro.starting_estimate("defaults", true, obj)
        pushes, _ = b2.calibration_pushes(sim, real_sim, real, start, estimate, b2.Row("", "", pushes=PUSHES), seed)
        fit, found = po.Recorder(sim, WORLDS, seed), {}
        fit(estimate, pushes)
        for f in factors:
            cloud = po.plausible(fit.units, fit.losses, fit.scorer(pushes), np.random.default_rng([seed, 7]), f)
            centre, cov = cloud.moments()
            away = fit.to_units(true) - centre
            found[f] = {"ranks": cloud.ranks(fit.to_units(true)).tolist(), "power": cloud.power, "ess": cloud.ess,
                        "std": (np.sqrt(np.diag(cov)) * fit.span).tolist(),
                        "distance2": float(away @ np.linalg.solve(cov + 1e-12 * np.eye(4), away))}
        return found
    finally:
        sim.close()
        real_sim.close()


# --- the robots ----------------------------------------------------------------------------------
def fresh_robots(names, processes, path=None):
    """{reality: robot to plan with} by robot_id.robot_to_plan_with's recipe (C20's search, the
    guard, the surface back at C6's): from C21's file where it has them, else fitted here."""
    path = path or os.path.join(FOLDER, "fits.jsonl")
    done = [r for r in c18.read(SHARED_FITS) + c18.read(path) if r["key"][1] == c18.C20]
    have = {r["key"][0] for r in done}
    missing = [n for n in names if n not in have]
    if missing and processes:
        kit = b2.load_kit()
        # A fit needs about 2.3 GB (C20): never start more than fit into 85% of the memory.
        room = int(0.85 * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2.5e9)
        jobs = {(n, c18.C20): (n, c18.C20, kit) for n in missing}
        done += c18.run(c18.fit, jobs, path, max(1, min(processes, room)))
    robots = c18.fits_by_reality(done)
    return {n: robots[n][f"{c18.C20}, C6's surface"] for n in names if n in robots}


# --- report & decision -------------------------------------------------------------------------------
MAIN = ("larger budget", "set")
PAIRS = (MAIN, ("today", "set"), ("independent", "set"), ("today", "larger budget"), ("set", "truth"))
DEV_PAIRS = (*PAIRS, ("today", "center"), ("center", "set"), ("set", "set, worst quarter"))


def coverage(ranks, distance2):
    """(share of true numbers inside the 68% range, inside the 95% range, [4] & [4] per number,
    share of episodes whose four numbers are together inside the 68% & 95% ellipsoid)."""
    away = np.abs(np.asarray(ranks) - 0.5)
    in68, in95 = away <= 0.34, away <= 0.475
    d = np.asarray(distance2)  # chi-squared with 4 degrees of freedom: 4.70 & 9.49
    return in68.mean(), in95.mean(), in68.mean(axis=0), in95.mean(axis=0), (d < 4.70).mean(), (d < 9.49).mean()


def coverage_line(name, clouds):
    a68, a95, each68, each95, all68, all95 = coverage([c["ranks"] for c in clouds], [c["distance2"] for c in clouds])
    each = " | ".join(f"{100 * x:.0f} / {100 * y:.0f}" for x, y in zip(each68, each95))
    std = np.median([c["std"] for c in clouds], axis=0)
    return (f"| {name} | {100 * a68:.0f} / {100 * a95:.0f} | {each} | {100 * all68:.0f} / {100 * all95:.0f} | "
            f"{std[0]:.3f}, {std[1]:.3f}, {1000 * std[2]:.1f} mm, {1000 * std[3]:.1f} mm | "
            f"{np.mean([c['power'] < 1 for c in clouds]):.0%} |")


COVERAGE_HEAD = ("| | all numbers, inside 68% / 95% | friction | mass | com x | com y | all four together | "
                 "median std (log, log) | films counted less |\n|---|---|---|---|---|---|---|---|---|")


def row_table(results, rows):
    lines = ["| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean | median | "
             "within 2 cm | lost | simulated pushes |", "|" + "---|" * 10]
    for r in rows:
        cells = []
        for mode in ("open", "closed"):
            e = ro.errors(results, r, mode)
            low, high = c18.both(e, 0.95)
            cells += [f"{100 * e.mean():.1f} [{100 * low:.1f}, {100 * high:.1f}]", f"{100 * np.median(e):.1f}",
                      f"{(e < metrics.SUCCESS_RADIUS).mean():.0%}", f"{int(ro.errors(results, r, mode + '_lost').sum())}"]
        runs = np.mean([e["runs"][r] for e in results])
        lines.append(f"| {r} | " + " | ".join(cells) + f" | {runs:,.0f} |")
    return "\n".join(lines)


def difference(results, pair, mode="open"):
    """[objects, realities]: first minus second, m; positive: the second lands closer."""
    return ro.errors(results, pair[0], mode) - ro.errors(results, pair[1], mode)


def pair_table(results, pairs):
    lines = ["| first minus second, cm | open-loop [95%, objects & realities together] | without lost pairs | median | "
             "realities closer | closed-loop |", "|---|---|---|---|---|---|"]
    for pair in pairs:
        cells = []
        for mode in ("open", "closed"):
            d = difference(results, pair, mode)
            low, high = c18.both(d, 0.95)
            cells.append(f"{100 * d.mean():.2f} [{100 * low:.2f}, {100 * high:.2f}]")
            if mode == "open":
                kept = ~(ro.errors(results, pair[0], "open_lost").astype(bool) | ro.errors(results, pair[1], "open_lost").astype(bool))
                cells += [f"{100 * d[kept].mean():.2f}", f"{100 * np.median(d):.2f}", f"{int((d.mean(axis=0) > 0).sum())} of {d.shape[1]}"]
        lines.append(f"| {pair[0]} - {pair[1]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verdict(d):
    """"closer", "farther" or "not shown", from the 95% interval that draws objects & realities anew together."""
    low, high = c18.both(d, 0.95)
    return "closer" if low > 0 else "farther" if high < 0 else "not shown"


def decide(random, near):
    """The rules' outcome. random & near: {pair: verdict} of the open-loop landing."""
    if random[MAIN] == "farther" or near[MAIN] == "farther":
        return "the single guess stays; planning over the set lands farther"
    if random[MAIN] != "closer":
        return "the single guess stays; a gain from planning over the set is not shown"
    if random["today", "set"] != "closer":
        return "the single guess stays; the set beats the larger budget but is not shown to beat today's planner"
    if random["independent", "set"] == "closer":
        return "plan over the set when all pushes are planned up front; its correlations are part of the gain"
    return "plan over the set when all pushes are planned up front; that its correlations matter is not shown"


def report(done, rows, pairs, n_jobs=None):
    """Prints every table; with n_jobs also the decision, once all jobs are there."""
    found = sorted((e for r in done for e in r["episodes"]), key=lambda e: (e["object"], e["reality"]))
    verdicts = {}
    for group in ("random", "near"):
        mine = [e for e in found if e["reality"].startswith(group)]
        # A table needs every object in every reality: leave out realities that are not finished.
        objects = {e["object"] for e in mine}
        full = {n for n in {e["reality"] for e in mine} if len({e["object"] for e in mine if e["reality"] == n}) == len(objects)}
        mine = [e for e in mine if e["reality"] in full]
        if not mine:
            continue
        shown = [{**v, "runs": {n: e["rows"][n]["runs"] for n in rows}} for v, e in zip(b2.view(mine, "slides"), mine)]
        print(f"\n### {group}: {len(mine)} episodes, {len(objects)} objects x {len(full)} realities\n\n{row_table(shown, rows)}\n\n"
              f"{pair_table(shown, pairs)}\n\n{COVERAGE_HEAD}\n{coverage_line('set', [e['cloud'] for e in mine])}\n")
        print("Median correlation of friction & mass "
              f"{np.median([e['cloud']['correlation'] for e in mine]):.2f}; median error of the numbers planned with (friction, mass): "
              + "; ".join(f"{r} " + ", ".join(f"{np.median([abs(np.log(e['rows'][r]['believed'][n] / e['true'][n])) for e in mine]):.1%}"
                                             for n in ("friction", "mass")) for r in rows if r in ("today", "larger budget", "set")))
        verdicts[group] = {p: verdict(difference(shown, p)) for p in pairs}
    if done:
        print(f"\n{sum(r['seconds'] for r in done) / 60:.0f} core-minutes, at most {max(r['peak_mb'] for r in done):.0f} MB per process")
    if n_jobs is None:
        return
    if len(done) < n_jobs or len(verdicts) < 2:
        return print(f"\nNo decision: {len(done)} of {n_jobs} episodes are done.")
    print("\n### Verdicts, open-loop\n")
    for group, those in verdicts.items():
        for (a, b), v in those.items():
            print(f"- {group}: {a} -> {b}: {v}{' (main)' if (a, b) == MAIN and group == 'random' else ''}")
    print(f"\n**By the rules: {decide(verdicts['random'], verdicts['near'])}.**")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", action="store_true", help="development realities, from the defaults estimate")
    ap.add_argument("--coverage", nargs="+", type=float, help="with --dev: the cloud alone at these WIDEN")
    ap.add_argument("--every", type=int, default=1, help="with --dev: only every n-th episode or, in landings, reality")
    ap.add_argument("--fits-only", action="store_true")
    ap.add_argument("--report", action="store_true", help="no new runs")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    names, rows, pairs = (tuple(DEV_FITS), DEV_ROWS, DEV_PAIRS) if a.dev else (FRESH, ROWS, PAIRS)
    path = os.path.join(FOLDER, "dev_episodes.jsonl" if a.dev else "episodes.jsonl")
    if a.report:
        return report(c18.read(path), rows, pairs, None if a.dev else N_OBJECTS * len(FRESH))
    print(f"{platform.platform()}, {os.cpu_count()} cores, {a.processes} processes, mujoco "
          f"{mujoco.__version__}, numpy {np.__version__}", flush=True)
    robots = dev_robots() if a.dev else fresh_robots(names, a.processes)
    if a.fits_only:
        return print(f"{len(robots)} robots fitted")
    objects = dev_objects() if a.dev else [o for o in b2.load_objects() if o["class"] == "slides"]
    seeds = {(o["scan"], n): b2.seeds_of(o, (DEV_DRAW if a.dev else FRESH_DRAW) + i, 1)[0]
             for o in objects for i, n in enumerate(names)}
    if a.coverage:
        jobs = [(o, n, robots[n], seeds[o["scan"], n], a.coverage) for i, n in enumerate(names)
                for j, o in enumerate(objects) if (i + j) % a.every == 0]
        with multiprocessing.get_context("spawn").Pool(a.processes) as pool:
            found = pool.map(cover, jobs, chunksize=1)
        print(f"{len(found)} episodes\n\n{COVERAGE_HEAD}")
        for f in a.coverage:
            for group in ("random", "near"):
                print(coverage_line(f"{group}, WIDEN {f:g}", [r[f] for r, j in zip(found, jobs) if j[1].startswith(group)]))
        return
    jobs = {(o["scan"], n): (o, n, robots[n], seeds[o["scan"], n], "defaults" if a.dev else "part_b", rows)
            for i, n in enumerate(names) if i % a.every == 0 for o in objects}
    done = c18.run(play, jobs, path, a.processes)
    report(done, rows, pairs, None if a.dev else len(jobs))


if __name__ == "__main__":
    main()
