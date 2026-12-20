"""Does a better search, on the same budget, make calibration pay off? (tracker item C8)

C7 found that with 2 test pushes (104 simulated worlds) CMA-ES stops far from
its own best answer: in 32 of 32 episodes checked, the true numbers scored
better on its objective than what it returned. It also never scores its own
starting point, so a good Part B start can be lost. The fix (`polish=True` on
either calibrator, `CmaCalibrator.polished` in `payoff/calibrate.py`): score the
start first, keep the best point seen anywhere, & spend the end of the budget on
a pattern search around it. Same number of simulated worlds as without it.

    uv run python -m payoff.search_fix --check   # the cheap check on C7's episodes
    uv run python -m payoff.search_fix           # the experiment (rules below)

RULES, fixed & committed before the full run.

Seen before fixing them: the unit tests; the cheap check below (C7's 32
diagnostic episodes: seeds 1000 x YCB number + 500 + 0 to 7 of the sugar box,
master chef can, tuna fish can & bleach cleanser, Part B + 2 pushes); & a
timing run of 1 draw per object on seeds + 2900, never used again, filtered
for its timing line only.

The fix's design & split WERE CHOSEN ON THAT CHECK, nowhere else. Tried: a
pattern search along CMA-ES's final axes with refinement shares 0.2, 0.35,
0.5, 0.7 & 0.9 (never once at least as good as the truth on its own
objective: 0 of 32 at every share, fit & MAP); then Levenberg-Marquardt with
shares 0.35, 0.6 & 0.8 & slope-probe steps of 0.02, 0.1, 0.3 & 1.0 of CMA-ES's
final spread. Kept: Levenberg-Marquardt, share 0.6, probe step 0.3
(`POLISH_SHARE`, `FD_STEP` in `payoff/calibrate.py`). On the check (2 pushes,
104 worlds, Part B start), objective at the answer minus at the truth,
median [quartiles]; "<= truth" counts answers at least as good as the truth:

    plain fit, fix off   0 of 32 <= truth   2.0e-5 [5.1e-6, 5.1e-5]   mass error 26%
    plain fit, fix on    0 of 32            2.6e-6 [1.1e-6, 7.3e-6]   16%
    MAP, fix off         0 of 32            251 nats [88, 735]        22% (C7's numbers)
    MAP, fix on          1 of 32            32 nats [5, 106]          13%

So the fix closes most (about 8x) of the gap but seldom all of it.

Budget split (exactly the worlds the plain search spends; `budget()`):
    2 pushes: 104 = 1 start + 40 CMA-ES (5 generations of 8) + 63 refinement
    5 pushes: 304 = 1 start + 120 CMA-ES (15 generations) + 183 refinement
(CMA-ES gets whole generations from 40% of the 103 or 303 after the start.)

Design. C7's, unchanged except for what is named here: the same 18 YCB
objects, Part B estimates, defaults, draw distributions, planner, task &
scores; the same 2-push & 5-push budgets. NEW seeds: 1000 x YCB number + 2000
+ draw (C6 used + 0 to 29, C7 + 500 to 529 & a timing run at + 900). DRAWS
= 15 draws per object (270 episodes, half of C7's), set from the timing run
(18 episodes in 1.8 minutes on 7 processes, so 30 draws would take about 45).

Rows (19): truth; defaults & Part B uncalibrated; & {defaults, Part B} x
{2 pushes, 5 pushes} x {plain fit, MAP} x {fix off, fix on}. Within an episode
every row sees the same draw, test-push directions & camera noise; rows with
the same start & push count see exactly the same recording.

Main question, open-loop final distance, paired by episode, 95% bootstrap
intervals over the 18 OBJECTS (`payoff/metrics.py`), for each calibrator
(plain fit & MAP) with 2 pushes:
    (a) does Part B + fix beat Part B without it?
    (b) does Part B + fix beat defaults + fix?
"Beats" = the interval of (other minus Part B + fix) lies above 0. Reported
next to them: the same at 5 pushes; defaults with against without the fix;
plain fit + fix against MAP + fix from Part B; closed-loop beside every
open-loop number. Mass error, median before & after every row, for all 18
objects & split by C6's rule (Part B's mass within a factor of 1.3 of the
scale, "good": C6/C7 saw 7% -> about 20% with 2 pushes).

Which calibrator should be the default (not changed here): if, with the fix,
one of plain fit & MAP beats the other from Part B with 2 pushes (interval
excluding 0) & is not worse at 5 pushes (interval not below 0), say so;
otherwise, no clear default.

Known limits, stated now: reality is the same simulator calibration uses (no
model mismatch); Part B's search was tuned on these YCB objects; friction &
center of mass are drawn, not measured; the fix was chosen on 32 episodes of
4 objects, with 2 pushes only.

One run, at most about 30 minutes on the M1 Pro. Nothing is tuned after
seeing it; a bug fix would be reported.
"""

import argparse
import json
import multiprocessing
import os
import time

import numpy as np

from payoff import real_objects as ro
from payoff.env import Simulator

DRAWS = 15          # set from the timing run, see RULES
SEED_OFFSET = 2000  # C6 used 0 to 29, C7 500 to 529 & 900

ROWS = (ro.Row("truth", "truth"), ro.Row("defaults", "defaults"), ro.Row("Part B", "part_b")) + tuple(
    ro.Row(f"{label} + {size} {method_label}{' + fix' if fix else ''}", start, *budget, method, fix)
    for size, budget in (("small", ro.SMALL), ("large", ro.LARGE))
    for start, label in (("defaults", "defaults"), ("part_b", "Part B"))
    for method, method_label in (("fit", "fit"), ("map", "MAP"))
    for fix in (False, True))
COMPARISONS = tuple(pair for size in ("small", "large") for m in ("fit", "MAP") for pair in (
    (f"Part B + {size} {m}", f"Part B + {size} {m} + fix"),
    (f"defaults + {size} {m} + fix", f"Part B + {size} {m} + fix"),
    (f"defaults + {size} {m}", f"defaults + {size} {m} + fix"))) + tuple(
    (f"Part B + {size} fit + fix", f"Part B + {size} MAP + fix") for size in ("small", "large"))
MAIN = tuple(pair for m in ("fit", "MAP") for pair in (
    (f"Part B + small {m}", f"Part B + small {m} + fix"),
    (f"defaults + small {m} + fix", f"Part B + small {m} + fix")))


def mass_table(results, objects):
    """Median mass error per row: all objects, Part B's mass good, bad."""
    good = {o["scan"] for o in objects if ro.is_good(o)}
    groups = {"all": results, "good": [e for e in results if e["object"] in good],
              "bad": [e for e in results if e["object"] not in good]}
    by_scan = {o["scan"]: o for o in objects}

    def err(e, row):
        if row.pushes == 0:
            mass = ro.starting_estimate(row.start, e["true"], by_scan[e["object"]]).params["mass"].mean
        else:
            mass = e["rows"][row.name]["believed"]["mass"]
        return abs(mass / e["true"]["mass"] - 1)
    lines = [f"| numbers | all {len(objects)} | Part B's mass good ({len(good)}) | "
             f"bad ({len(objects) - len(good)}) |", "|---|---|---|---|"]
    for row in ROWS[1:]:
        cells = [f"{np.median([err(e, row) for e in g]):.0%}" if g else "-" for g in groups.values()]
        lines.append(f"| {row.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(results, objects):
    print("\n### Final distance from the target\n\n" + ro.error_table(results, ROWS))
    print("\n### Paired differences\n\n" + ro.difference_table(results, COMPARISONS))
    print("\n### Parameter error\n\n" + ro.parameter_table(results, ROWS[1:]))
    print("\n### Mass error, median\n\n" + mass_table(results, objects))
    good = [o["scan"] for o in objects if ro.is_good(o)]
    some = [e for e in results if e["object"] in good]
    print(f"\n### Part B's mass good: {len(good)} objects\n\n"
          + ro.difference_table(some, MAIN))


# --- the cheap check, on C7's diagnostic episodes ------------------------------

CHECK_OBJECTS = ("004_sugar_box", "002_master_chef_can", "007_tuna_fish_can",
                 "021_bleach_cleanser")
CHECK_DRAWS, CHECK_SEED_OFFSET = 8, 500  # C7's seeds: the episodes its check looked at


def check_object(job):
    """For each episode & calibrator setting: objective at the answer minus at the truth."""
    obj, seeds, settings = job
    sim = Simulator(nthread=1, size=obj["size"])
    out = []
    try:
        for seed in seeds:
            true, _ = ro.draw_episode(np.random.default_rng([seed, 0]), obj)
            start = obj["part_b"]
            pushes = ro.recorded_pushes(sim, sim.model_with(true), start, seed, ro.SMALL[0])
            for method, share in settings:
                row = ro.Row("", "part_b", *ro.SMALL, method, polish=share is not None)
                cal = ro.make_calibrator(sim, row, seed)
                if share is not None:
                    cal.polish_share = share
                answer = cal(start, pushes)
                loss = cal.objective(start, pushes)
                found = {n: answer.params[n].mean for n in true}
                at = cal.score([cal.to_units(found), cal.to_units(true)], loss, pushes)
                out.append({"seed": seed, "object": obj["scan"], "method": method,
                            "share": share, "gap": float(at[0] - at[1]),
                            "worlds": cal.worlds_used,
                            "mass_error": abs(found["mass"] / true["mass"] - 1)})
    finally:
        sim.close()
    return out


def run_check(shares, processes):
    objects = ro.load_objects(CHECK_OBJECTS)
    settings = [(m, s) for m in ("fit", "map") for s in (None, *shares)]
    jobs = [(o, [1000 * o["id"] + CHECK_SEED_OFFSET + d for d in range(CHECK_DRAWS)], settings)
            for o in objects]
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        rows = [r for part in pool.map(check_object, jobs) for r in part]
    print("| calibrator | fix (refinement share) | answer at least as good as truth | "
          "median gap, objective units | quartiles | median mass error | worlds |")
    print("|---|---|---|---|---|---|---|")
    for method, share in settings:
        mine = [r for r in rows if r["method"] == method and r["share"] == share]
        gap = np.array([r["gap"] for r in mine])
        q1, q2, q3 = np.percentile(gap, [25, 50, 75])
        print(f"| {method} | {'off' if share is None else share} | {(gap <= 0).sum()} of "
              f"{len(gap)} | {q2:.4g} | {q1:.4g} to {q3:.4g} | "
              f"{np.median([r['mass_error'] for r in mine]):.0%} | "
              f"{sorted({r['worlds'] for r in mine})} |")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="the cheap check on C7's episodes")
    ap.add_argument("--shares", type=float, nargs="*", default=[0.6])
    ap.add_argument("--only", nargs="*", help="just these objects (scan folder names)")
    ap.add_argument("--draws", type=int, default=DRAWS, help="draws per object")
    ap.add_argument("--seed-offset", type=int, default=SEED_OFFSET)
    ap.add_argument("--out", default="data/payoff/search_fix_results.json")
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    started = time.perf_counter()
    if a.check:
        run_check(a.shares, a.processes)
        print(f"{(time.perf_counter() - started) / 60:.1f} minutes")
        return
    objects = ro.load_objects(a.only)
    results = ro.run_experiment(objects, a.draws, a.processes, ROWS, a.seed_offset)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"{len(objects)} objects x {a.draws} draws, {(time.perf_counter() - started) / 60:.1f} "
          f"minutes; raw results in {a.out}")
    report(results, objects)


if __name__ == "__main__":
    main()
