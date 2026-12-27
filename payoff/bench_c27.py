"""C25's pick, unchanged, from Part B's own guesses on robots never used (tracker C27, rules:
docs/c27_rules.md).

Everything that plays an episode is payoff/bench_c25.py's (`play` & the rows of its CONFIRM);
the robots are fitted by payoff/bench_c22.py's `fresh_robots` (C20's search, its guard, the surface
put back). New here: which robots & episode numbers, the tables & the decision.

    uv run --locked python -m payoff.bench_c27 --processes 64   # robot fits, episodes, decision
    uv run --locked python -m payoff.bench_c27 --report         # the same tables, no new runs
    uv run --locked python -m payoff.bench_c27 --smoke          # every step once, on used robots

Every finished fit & episode is appended to a file under data/c27, so the same command picks up a
stopped run. Needs data/bench_v1/meshes, data/bench_v1/part_b & data/payoff/part_b_ycb.
"""

import argparse
import math
import os
import platform
import time

import mujoco
import numpy as np

from payoff import bench_c18 as c18
from payoff import bench_c22 as c22
from payoff import bench_c25 as c25
from payoff import bench_v2 as b2

FOLDER = os.path.join("data", "c27")
ROBOTS = tuple(f"random {k}" for k in range(540, 580)) + tuple(f"near {k}" for k in range(50, 70))
# Episode numbers no item has used or reserved: 7 per object & robot, one for each of the 60 robots.
FREE = (*range(30, 100), *range(152, 200), *range(265, 280), *range(312, 340), *range(357, 400),
        *range(414, 500), *range(560, 600), *range(660, 700), *range(944, 1000))
DRAWS = 7
MAIN = (c25.BASE, c25.PICK)
FIRST_ROWS = ("truth", "today", *MAIN)  # draw 0; the other draws play only the two that decide
BAD = 1.5                               # a first mass guess this many times off is called bad
PADLOCK = "038_padlock"
SMOKE = {"robots": ("random 400", "near 10"), "objects": ("024_bowl", "029_plate"), "numbers": range(4)}


def episode_jobs(objects, robots, fitted, numbers, draws):
    """{key: job}, draw by draw: a stopped run holds whole draws. Every row is C25's own recipe."""
    out = {}
    for d in range(draws):
        rows = {n: c25.CONFIRM[n] for n in (FIRST_ROWS if d == 0 else MAIN)}
        for i, name in enumerate(robots):
            for o in objects:
                seed = b2.seeds_of(o, numbers[d * len(robots) + i], 1)[0]
                out[o["scan"], name, seed, "part_b"] = (o, name, fitted[name], seed, "part_b", rows, True)
    return out


def factor(e):
    """How many times too heavy the first guess of the mass was."""
    return e["first"]["mass"] / e["true"]["mass"]


def line(name, found):
    """Same cost minus pick over these episodes, open & closed loop."""
    if not found:
        return f"| {name} | 0 | - | - | - |"
    out = []
    for mode in ("open", "closed"):
        d = c25.compare(found, MAIN, mode)
        low, high = c18.both(d, 0.95)
        out.append(f"{100 * d.mean():.2f} [{100 * low:.2f}, {100 * high:.2f}]")
    d = [100 * (e["rows"][MAIN[0]]["closed"]["error"] - e["rows"][MAIN[1]]["closed"]["error"]) for e in found]
    return f"| {name} | {len(found)} | " + " | ".join(out) + f" | {np.median(d):.2f} |"


def comparison(found):
    """The main comparison, then the same in parts. Only the first line & the near robots decide."""
    group = lambda kind: [e for e in found if e["reality"].startswith(kind)]  # noqa: E731
    lines = [f"| {MAIN[0]} minus {MAIN[1]}, cm | episodes | open [95%] | closed [95%] | closed, median |", "|---|---|---|---|---|",
             line("**all robots (main)**", found), line("near robots (no harm)", group("near")), line("random robots", group("random")),
             line("without the padlock", [e for e in found if e["object"] != PADLOCK]),
             line(f"objects guessed {BAD}x too light or worse", [e for e in found if factor(e) <= 1 / BAD]),
             line("objects guessed nearly right", [e for e in found if 1 / BAD < factor(e) < BAD]),
             line(f"objects guessed {BAD}x too heavy or worse", [e for e in found if factor(e) >= BAD])]
    return "\n".join(lines)


def by_guess(found):
    """Friction is drawn per episode, so how bad the whole first guess was differs within an object."""
    bad = np.array([c25.number_error(e["first"], e["true"]) for e in found])
    gain = np.array([100 * (e["rows"][MAIN[0]]["closed"]["error"] - e["rows"][MAIN[1]]["closed"]["error"]) for e in found])
    lines = ["| error of the first guess, mass + friction (log) | episodes | closed, cm (+- 1.96 standard errors) |", "|---|---|---|"]
    edges = np.quantile(bad, [0, 0.25, 0.5, 0.75, 1])
    for k in range(4):
        mine = gain[(bad >= edges[k]) & ((bad < edges[k + 1]) | (k == 3))]
        if len(mine):
            lines.append(f"| {edges[k]:.2f} to {edges[k + 1]:.2f} | {len(mine)} | {mine.mean():.2f} +- {1.96 * mine.std() / len(mine) ** 0.5:.2f} |")
    return "\n".join(lines)


def by_object(found):
    lines = [f"| object | guess / true mass | {MAIN[0]}, closed cm (lost) | {MAIN[1]} (lost) | difference |", "|---|---|---|---|---|"]
    for o in sorted({e["object"] for e in found}):
        mine = [e for e in found if e["object"] == o]
        mean = [100 * np.mean([e["rows"][r]["closed"]["error"] for e in mine]) for r in MAIN]
        lost = [sum(e["rows"][r]["closed"]["lost"] for e in mine) for r in MAIN]
        lines.append(f"| {o} | {factor(mine[0]):.2f} | {mean[0]:.2f} ({lost[0]}) | {mean[1]:.2f} ({lost[1]}) | {mean[0] - mean[1]:.2f} |")
    return "\n".join(lines)


def medians(found, rows):
    lines = ["| row | open, median cm | closed, median | lost, open | lost, closed |", "|---|---|---|---|---|"]
    for r in rows:
        cells = [f"{100 * np.median([e['rows'][r][m]['error'] for e in found]):.2f}" for m in ("open", "closed")]
        cells += [str(sum(e["rows"][r][m]["lost"] for e in found)) for m in ("open", "closed")]
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def decide(every, near):
    """The rules' outcome from two closed-loop verdicts of the main comparison: all robots & near ones."""
    if near == "farther":
        return "nothing is adopted: the pick lands farther on nearly right robots"
    return {"closer": "the pick becomes the default for new work that starts from Part B's guesses & looks between pushes",
            "farther": "nothing is adopted: the pick lands farther from Part B's guesses",
            "not shown": "nothing is adopted: a gain from Part B's guesses is not shown"}[every]


def report(found, complete):
    if not found:
        return print("No episodes yet.")
    first = [e for e in found if "truth" in e["rows"]]
    print(f"\n### The two rows that decide: {len(found)} episodes\n\n{c25.landing_table(found, MAIN, MAIN[0])}\n\n{medians(found, MAIN)}\n\n"
          f"{c25.numbers_table(found, MAIN)}\n\n### All rows, first draw: {len(first)} episodes\n\n{c25.landing_table(first, FIRST_ROWS, MAIN[0])}\n\n"
          f"{medians(first, FIRST_ROWS)}\n\n{c25.numbers_table(first, FIRST_ROWS)}\n\n### By object\n\n{by_object(found)}\n\n### By first guess\n\n{by_guess(found)}")
    if not complete:
        return print("\nNo decision: some episodes are missing.")
    print(f"\n### The comparison\n\n{comparison(found)}")
    verdicts = [c22.verdict(c25.compare(mine, MAIN, "closed")) for mine in
                (found, [e for e in found if e["reality"].startswith("near")])]
    print(f"\nAll robots: {verdicts[0]}. Near robots: {verdicts[1]}.\n\n**By the rules: {decide(*verdicts)}.**")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true", help="no new runs")
    ap.add_argument("--smoke", action="store_true", help="2 used robots, 2 objects, 2 draws, its own folder; decides nothing")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    folder = os.path.join(FOLDER, "smoke") if a.smoke else FOLDER
    robots, numbers, draws = (SMOKE["robots"], SMOKE["numbers"], 2) if a.smoke else (ROBOTS, FREE, DRAWS)
    n_objects, path = len(SMOKE["objects"]) if a.smoke else c22.N_OBJECTS, os.path.join(folder, "episodes.jsonl")
    if a.report:
        done = c18.read(path)
    else:
        began = time.perf_counter()
        print(f"{platform.platform()}, {os.cpu_count()} cores, {a.processes} processes, mujoco {mujoco.__version__}, "
              f"numpy {np.__version__}", flush=True)
        # Loaded before the fits, so a missing file stops the run before it costs anything.
        objects = [o for o in b2.load_objects(SMOKE["objects"] if a.smoke else None) if o["class"] == "slides"]
        assert len(objects) == n_objects, f"{len(objects)} sliding objects, not {n_objects}"
        fitted = c22.fresh_robots(robots, a.processes, os.path.join(folder, "fits.jsonl"))
        print(f"{len(fitted)} robots fitted, {(time.perf_counter() - began) / 60:.1f} minutes", flush=True)
        done = c18.run(c25.play, episode_jobs(objects, robots, fitted, numbers, draws), path, a.processes)
        print(f"{(time.perf_counter() - began) / 60:.1f} minutes in all")
    if done:
        memory = max((r["peak_mb"] for r in done), default=math.nan)
        print(f"{sum(r['seconds'] for r in done) / 60:.0f} core-minutes, at most {memory:.0f} MB per process")
    report([e for r in done for e in r["episodes"]], len(done) == n_objects * len(robots) * draws)
    if a.smoke:
        print("\nSmoke run: the line above decides nothing.")


if __name__ == "__main__":
    main()
