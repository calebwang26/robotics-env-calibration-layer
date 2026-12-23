"""Does calibration that keeps learning land pushes closer? (tracker C25, rules: docs/c25_confirmation.md)

Benchmark v2's episodes, played as in payoff/bench_c22.py, with payoff/online.py's switches as
rows. Every row gets 5 test pushes with the same directions & camera errors.

    uv run python -m payoff.bench_c25 numbers --every 6             # development: number errors only
    uv run python -m payoff.bench_c25 landings --starts defaults    # development: landings
    uv run python -m payoff.bench_c25 priors --every 3 --starts defaults light good
    uv run python -m payoff.bench_c25 confirm --processes 64        # the pick on new episodes, & its verdict
    uv run python -m payoff.bench_c25 confirm --report              # the same from what is finished

Rules of the last: docs/c25_confirmation.md. Every finished episode is appended to a file under
data/c25, so a stopped run picks up where it was.
"""

import argparse
import math
import os
import platform
import time
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from payoff import bench_c18 as c18
from payoff import bench_c22 as c22
from payoff import bench_v2 as b2
from payoff import online
from payoff import posterior as po
from payoff import real_objects as ro
from payoff.calibrate import Pushes, start_state
from payoff.env import LOST_DISTANCE
from payoff.experiment import TARGET_YAW
from payoff.planner import execute, plan
from payoff.scan_world import ScanSim, true_numbers

FOLDER = os.path.join("data", "c25")
DEV_DRAW = 800  # first development episode number; 800 to 899 are C25's


@dataclass(frozen=True)
class Recipe:
    """One row. stages, worlds, loss, polish: online.calibrate_in_stages. learn: worlds of the fit
    after each task push but the last (0 = none), with the local refinement if `refine`. plans: (times as many plans per round, times
    the rounds)."""
    stages: tuple = (5,)
    worlds: tuple = (300,)
    loss: str = "path"
    polish: bool = False
    learn: int = 0
    refine: bool = False
    plans: tuple = (1, 1)

    def fit(self):
        return self.stages, self.worlds, self.loss, self.polish


NUMBERS = {
    "today": Recipe(),
    "noise": Recipe(loss="noise"),
    "path 460": Recipe(worlds=(460,)),
    "noise 460": Recipe(worlds=(460,), loss="noise"),
    "noise polish 460": Recipe(worlds=(460,), loss="noise", polish=True),
    "2+3 path": Recipe((2, 3), (200, 380)),
    "2+3 noise": Recipe((2, 3), (200, 380), "noise"),
    "1+1+3 path": Recipe((1, 1, 3), (150, 150, 370)),
    "1+1+3 noise": Recipe((1, 1, 3), (150, 150, 370), "noise"),
    "1+1+1+1+1 noise": Recipe((1, 1, 1, 1, 1), (100, 100, 100, 100, 260), "noise"),
    "1+1+3 noise polish": Recipe((1, 1, 3), (150, 150, 370), "noise", True),
}
PRIORS = {
    "path 460": Recipe(worlds=(460,)),
    "noise 460": Recipe(worlds=(460,), loss="noise"),
    "prior 460": Recipe(worlds=(460,), loss="prior"),
    "2+3 prior": Recipe((2, 3), (200, 380), "prior"),
    "1+1+3 prior": Recipe((1, 1, 3), (150, 150, 370), "prior"),
    "1+4 prior": Recipe((1, 4), (150, 430), "prior"),
}

S3, W3 = (1, 1, 3), (150, 150, 370)
LANDINGS = {
    "truth": Recipe(),
    "today": Recipe(),
    "worlds": Recipe(worlds=(460,)),
    "plans x4": Recipe(plans=(2, 2)),
    "plans x9": Recipe(plans=(3, 3)),
    "worlds, plans x9": Recipe(worlds=(460,), plans=(3, 3)),
    "worlds, learn": Recipe(worlds=(460,), learn=64),
    "worlds, learn refined": Recipe(worlds=(460,), learn=64, refine=True),
    "noise": Recipe(worlds=(460,), loss="noise"),
    "noise, learn": Recipe(worlds=(460,), loss="noise", learn=64),
    "noise, learn refined": Recipe(worlds=(460,), loss="noise", learn=64, refine=True),
    "noise, 1+1+3": Recipe(S3, W3, "noise"),
    "noise, 1+1+3, learn": Recipe(S3, W3, "noise", learn=64),
    "noise, 1+1+3, learn refined": Recipe(S3, W3, "noise", learn=64, refine=True),
    "1+1+3": Recipe(S3, W3),
}


def starting(begin, true, obj):
    """real_objects' "truth", "defaults" & "part_b", & made-up starts whose mass error is known:
    "heavy" (3 times too heavy), "light" (3 times too light) & "good" (the true mass & friction);
    their stds & the rest are the defaults'."""
    if begin not in ("heavy", "light", "good"):
        return ro.starting_estimate(begin, true, obj)
    estimate = ro.starting_estimate("defaults", true, obj)
    values = {"mass": true["mass"] * {"heavy": 3.0, "light": 1 / 3, "good": 1.0}[begin]}
    if begin == "good":
        values["friction"] = true["friction"]
    params = dict(estimate.params)
    for n, v in values.items():
        params[n] = replace(params[n], mean=v, std=params[n].std * v / params[n].mean)
    return replace(estimate, params=params)


class Episode:
    """One object in one reality: the hidden world, & all the robot may ask of it."""

    def __init__(self, obj, name, robot, seed):
        self.obj, self.seed = obj, seed
        self.sim, self.real_sim = c22.CountingSim(obj), ScanSim(obj)
        friction, self.target = b2.draw_episode(seed)
        self.true = true_numbers(obj, friction)
        self.real = self.real_sim.model_with(b2.scan_numbers(obj, friction), b2.reality_of(name))
        self.start = b2.rest_state(self.real)
        self.sim.start, self.sim.reality = self.sim.seen(self.start), robot

    def close(self):
        self.sim.close()
        self.real_sim.close()

    def test_pushes(self, pushes, first, total=5):
        """Make & film test pushes `first`, `first` + 1, ... The camera's errors are those that
        push number k has when all `total` are filmed in one go, so rows differ in the pushes only."""
        n = len(pushes.force_xy)
        at = np.clip(np.arange(total) - first, 0, n - 1)
        filmed = b2.record(self.real_sim, self.real, self.start, Pushes(pushes.pusher_xy[at], pushes.force_xy[at]), self.seed)
        return replace(pushes, seen=filmed.seen[first:first + n])

    def task_film(self, state, command, k):
        """The film of task push k, made from `state`, with its own camera errors; its start is
        what the look before the push showed."""
        push = Pushes(command[0][None], command[1][None])
        filmed = b2.record(self.real_sim, self.real, state, push, 20_000_000 + 10 * self.seed + k)
        return online.films(self.sim, filmed, self.sim.seen(state))


def belief_of(sim, estimate):
    numbers = c22.means(estimate)
    return po.belief_over(sim, [numbers], numbers)


def land(ep, guess, estimate, done, recipe, config):
    """bench_c22.land, with one more fit after every task push but the last if the recipe learns.
    Open loop never looks, so it cannot learn."""
    sim, real, target = ep.sim, ep.real, ep.target
    rng, belief = np.random.default_rng([ep.seed, 1]), belief_of(sim, estimate)
    commands, _ = plan(sim, belief, start_state(sim), target, TARGET_YAW, config, rng)
    ended, _, moving = b2.settle(real, execute(ep.real_sim, real, ep.start, commands))
    out, state = {"open": b2.outcome(ended, moving, target)}, ep.start
    for k in range(config.n_pushes):
        if k:
            now = b2.outcome(state, moving, target)
            if now["distance"] >= LOST_DISTANCE or (now["over"] and ep.obj["class"] != "rolls"):
                break
            if recipe.learn:
                estimate, done = online.keep_learning(sim, estimate, done, film, recipe.learn, ep.seed,
                                                      recipe.loss, guess, recipe.refine)
                belief = belief_of(sim, estimate)
            commands, _ = plan(sim, belief, sim.seen(state), target, TARGET_YAW, config, rng,
                               n_pushes=config.n_pushes - k)
        if recipe.learn and k + 1 < config.n_pushes:
            film = ep.task_film(state, commands[0], k)
        state, _, moving = b2.settle(real, execute(ep.real_sim, real, state, commands[:1]))
    return {**out, "closed": b2.outcome(state, moving, target), "learned": c22.means(estimate)}


def calibrated(ep, begin, recipe):
    """(estimate, films, simulated pushes) of a recipe's test pushes."""
    before, estimate = ep.sim.runs, starting(begin, ep.true, ep.obj)
    estimate, done = online.calibrate_in_stages(ep.sim, estimate, recipe.stages, recipe.worlds, ep.test_pushes,
                                                ep.seed, recipe.loss, recipe.polish)
    return estimate, done, ep.sim.runs - before


def play(job):
    """job = (object, reality, robot, seed, start, {row: Recipe}, land?)."""
    obj, name, robot, seed, begin, recipes, landing = job
    began, base = time.perf_counter(), ro.planner_config(obj["size"])
    ep, fits, rows = Episode(obj, name, robot, seed), {}, {}
    try:
        first = c22.means(starting(begin, ep.true, obj))
        for row, recipe in recipes.items():
            if row == "truth":  # the true numbers, no fit: only `plans` counts
                fit = (ro.starting_estimate("truth", ep.true, obj), None, 0)
            else:
                if recipe.fit() not in fits:
                    fits[recipe.fit()] = calibrated(ep, begin, recipe)
                fit = fits[recipe.fit()]
            estimate, done, runs = fit
            rows[row] = {"believed": c22.means(estimate), "runs": runs}
            if landing:
                before = ep.sim.runs
                config = replace(base, population=recipe.plans[0] * base.population, iterations=recipe.plans[1] * base.iterations)
                rows[row].update(land(ep, starting(begin, ep.true, obj), estimate, done, recipe, config))
                rows[row]["runs"] += ep.sim.runs - before
        episode = {"seed": seed, "object": obj["scan"], "class": obj["class"], "reality": name, "start": begin,
                   "true": ep.true, "first": first, "do_nothing": float(np.linalg.norm(ep.target)), "rows": rows}
        return {"key": [obj["scan"], name, seed, begin], "episodes": [episode],
                "seconds": time.perf_counter() - began, "peak_mb": c22.peak_mb()}
    finally:
        ep.close()


def number_error(believed, true):
    """|log error| of mass + of friction."""
    return sum(abs(math.log(believed[n] / true[n])) for n in ("mass", "friction"))


def numbers_table(found, rows):
    lines = ["| row | mean error, mass + friction (log) | median | mass alone | above 0.7 | com, mm | pushes simulated |", "|" + "---|" * 7]
    for r in rows:
        e = np.array([number_error(x["rows"][r]["believed"], x["true"]) for x in found])
        m = np.array([abs(math.log(x["rows"][r]["believed"]["mass"] / x["true"]["mass"])) for x in found])
        c = [math.hypot(*(x["rows"][r]["believed"][n] - x["true"][n] for n in ("com_x", "com_y"))) for x in found]
        lines.append(f"| {r} | {e.mean():.3f} +- {e.std() / len(e) ** 0.5:.3f} | {np.median(e):.3f} | {m.mean():.3f} | {(e > 0.7).mean():.1%} "
                     f"| {1000 * np.mean(c):.1f} | {np.mean([x['rows'][r]['runs'] for x in found]):,.0f} |")
    return "\n".join(lines)


def landing_table(found, rows, against):
    """Means & differences to the row `against`, cm; positive: this row lands closer."""
    lines = [f"| row | open | closed | lost, closed | {against} minus row, open | closed | after learning, mass + friction |", "|" + "---|" * 7]
    error = lambda r, mode: np.array([100 * x["rows"][r][mode]["error"] for x in found])  # noqa: E731
    for r in rows:
        cells = [f"{error(r, m).mean():.2f}" for m in ("open", "closed")] + [str(sum(x["rows"][r]["closed"]["lost"] for x in found))]
        for m in ("open", "closed"):
            d = error(against, m) - error(r, m)
            cells.append(f"{d.mean():.2f} +- {1.96 * d.std() / len(d) ** 0.5:.2f}")
        cells.append(f"{np.mean([number_error(x['rows'][r]['learned'], x['true']) for x in found]):.3f}")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --- the confirmation (docs/c25_confirmation.md) ------------------------------------------------
BASE, PICK = "same cost", "pick"
X9 = (3, 3)
CONFIRM = {
    "truth": Recipe(plans=X9),  # its numbers are the true ones, see `play`
    "today": Recipe(),
    "worlds": Recipe(worlds=(545,)),
    "plans x9": Recipe(plans=X9),
    BASE: Recipe(worlds=(545,), plans=X9),  # 545: the pick's fits & its refit, 2,744 pushes
    "pick, no learning": Recipe((1, 4), (150, 430), "prior", plans=X9),
    PICK: Recipe((1, 4), (150, 430), "prior", learn=64, refine=True, plans=X9),
}
CONFIRM_DRAWS = {"defaults": 4, "light": 2, "good": 2}  # draw 0 was development's
PAIRS = ((BASE, PICK), ("pick, no learning", PICK), (BASE, "pick, no learning"), ("today", "plans x9"),
         ("today", "worlds"), ("plans x9", BASE), ("today", PICK), (PICK, "truth"))


def cells(found, value):
    """[objects, realities] of value(episode), averaged over the draws."""
    objects, names = (sorted({e[k] for e in found}) for k in ("object", "reality"))
    total, count = np.zeros((2, len(objects), len(names)))
    for e in found:
        at = objects.index(e["object"]), names.index(e["reality"])
        total[at] += value(e)
        count[at] += 1
    assert count.min() > 0 and count.min() == count.max(), "some episodes are missing"
    return total / count


def compare(found, pair, mode):
    """[objects, realities] of first minus second, m; positive: the second lands closer."""
    return cells(found, lambda e: e["rows"][pair[0]][mode]["error"] - e["rows"][pair[1]][mode]["error"])


def confirm_table(found):
    lines = ["| first -> second, first minus second, cm | open [95%] | | closed [95%] | |", "|---|---|---|---|---|"]
    for pair in PAIRS:
        out = []
        for mode in ("open", "closed"):
            d = compare(found, pair, mode)
            low, high = c18.both(d, 0.95)
            out += [f"{100 * d.mean():.2f} [{100 * low:.2f}, {100 * high:.2f}]", c22.verdict(d)]
        lines.append(f"| {pair[0]} -> {pair[1]} | " + " | ".join(out) + " |")
    return "\n".join(lines)


def conclude(verdicts):
    """verdicts: {(start, pair): closed-loop verdict}. (does the pick repeat, do the plans)."""
    return tuple(verdicts["defaults", pair] == "closer" and verdicts["good", pair] != "farther"
                 for pair in ((BASE, PICK), ("today", "plans x9")))


def confirm_report(found, complete):
    for s in CONFIRM_DRAWS:
        mine = [e for e in found if e["start"] == s]
        if mine:
            print(f"\n### {s}: {len(mine)} episodes\n\n{landing_table(mine, CONFIRM, BASE)}\n\n{numbers_table(mine, CONFIRM)}")
            if complete:
                print("\n" + confirm_table(mine))
    if not complete:
        return print("\nNo verdict: some episodes are missing.")
    verdicts = {(s, p): c22.verdict(compare([e for e in found if e["start"] == s], p, "closed"))
                for s in CONFIRM_DRAWS for p in PAIRS}
    pick, plans = conclude(verdicts)
    print(f"\n**By the rules: the pick {'repeats' if pick else 'does NOT repeat'}; 9 times the plans {'repeat' if plans else 'do NOT repeat'}.**")


# --- running ---------------------------------------------------------------------------------------
SETS = {"numbers": (NUMBERS, False), "priors": (PRIORS, False), "landings": (LANDINGS, True), "confirm": (CONFIRM, True)}


def dev_jobs(objects, recipes, starts, draws, landing, every=1):
    """{key: job} on development's robots. draws: which ones, by number."""
    robots, out = c22.dev_robots(), {}
    for d in draws:
        for i, n in enumerate(robots):
            for j, o in enumerate(objects):
                if (i + j + d) % every:
                    continue
                seed = b2.seeds_of(o, DEV_DRAW + d * len(robots) + i, 1)[0]
                for s in starts:
                    out[o["scan"], n, seed, s] = (o, n, robots[n], seed, s, recipes, landing)
    return out


def confirm_jobs(objects):
    out = {}
    for s, n in CONFIRM_DRAWS.items():
        out.update(dev_jobs(objects, CONFIRM, (s,), range(1, 1 + n), True))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set", choices=SETS)
    ap.add_argument("--starts", nargs="+", default=["defaults", "heavy", "light", "good"], help="not for confirm")
    ap.add_argument("--every", type=int, default=1, help="only every n-th episode; not for confirm")
    ap.add_argument("--report", action="store_true", help="no new runs")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    rows, landing = SETS[a.set]
    path = os.path.join(FOLDER, f"dev_{a.set}.jsonl")
    if a.report:
        done = c18.read(path)
    else:
        print(f"{platform.platform()}, {os.cpu_count()} cores, {a.processes} processes, mujoco "
              f"{mujoco.__version__}, numpy {np.__version__}", flush=True)
        objects = c22.dev_objects()
        jobs = confirm_jobs(objects) if a.set == "confirm" else dev_jobs(objects, rows, a.starts, (0,), landing, a.every)
        done = c18.run(play, jobs, path, a.processes)
    found = [e for r in done for e in r["episodes"]]
    if done:
        print(f"{sum(r['seconds'] for r in done) / 60:.0f} core-minutes, at most {max(r['peak_mb'] for r in done):.0f} MB per process")
    if a.set == "confirm":
        return confirm_report(found, len(done) == c22.N_OBJECTS * len(c22.DEV_FITS) * sum(CONFIRM_DRAWS.values()))
    for s in a.starts:
        mine = [e for e in found if e["start"] == s]
        if mine:
            print(f"\n### {s}: {len(mine)} episodes\n\n{numbers_table(mine, rows)}")
            if landing:
                print("\n" + landing_table(mine, rows, "today"))


if __name__ == "__main__":
    main()
