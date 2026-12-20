"""Calibration with the estimate as a prior, against plain fitting (tracker item C7).

C6 (`payoff/real_objects.py`) calibrated by plain fitting: CMA-ES scored only
how well simulated motion matched the recorded pushes. With 2 test pushes,
Part B masses that were already good got worse (median error 7% -> 21%).
`MapCalibrator` (`payoff/calibrate.py`) scores the negative log posterior
instead: the camera's own noise model for the data, the starting estimate's
mean & std for the prior, & no weighting constant.

    uv run python -m payoff.prior_vs_fit     # needs C6's Part B estimates (README)

RULES, fixed & committed before the full run. (Seen before fixing them: the
unit tests; Part B's mass coverage table below, which uses no episode; & a
timing run of 1 draw per object (18 episodes, seeds + 900, never used again):
0.8 minutes, so DRAWS stays 30 (about 24 minutes). Filtering that run's output
for the timing line by mistake also showed its median mass-error lines. Nothing
was changed after that run.)

Design. C6's, unchanged except for what is named here: the same 18 YCB
objects, Part B estimates, defaults, draw distributions (friction uniform in
0.2 to 0.8, center of mass with a std of 7% of the side cut at 25%, target 15
to 35 cm away), planner, task & scores. NEW seeds: 1000 x YCB number + 500 +
draw, so no episode is one C6 reported (C6 used + 0 to 29). DRAWS draws per
object.

Rows: {defaults, Part B} x {small budget: 2 pushes, about 100 worlds; large
budget: 5 pushes, about 300 worlds} x {plain fit (C6's CmaCalibrator), MAP
(MapCalibrator)}: 8 rows. Within an episode every row sees the same draw,
the same test-push directions & the same camera noise; pushes are sized from
the starting estimate, as in C6, so fit & MAP from the same start see exactly
the same recording. Uncalibrated rows are not rerun (C6 has them); their
parameter errors are computed from the starting estimates.

Main question, open-loop final distance, paired by episode, 95% bootstrap
intervals over the 18 OBJECTS: with 2 pushes, does Part B + MAP beat
    (a) Part B + plain fit, &
    (b) defaults + MAP?
"Beats" = the interval of (other minus Part B + MAP) lies above 0. Same
comparisons at 5 pushes, & defaults + fit against defaults + MAP, reported
next to them. Closed-loop is reported beside every open-loop number.

Part B's mass coverage, reported first because it decides whether a prior can
help: for each object, is the scale's mass within 1 & 2 std of Part B's, both
as Part B states it (linear mean & std) & as the prior sees it (log scale)?

Does the prior hurt when Part B's mass was bad? (Coverage, seen already: 17
of 18 scale masses lie inside 2 log-std, 16 inside 1; only the master chef can
lies outside 2. Part B's stds are mostly about half the mean, i.e. wide.) Split A: objects whose scale
mass lies OUTSIDE 2 std of Part B's on the prior's log scale (the std was too
narrow for the error) against the rest. Split B: C6's split (mass within a
factor of 1.3 of the scale). For each, Part B + fit minus Part B + MAP at both
budgets, & median mass error before & after.

The answer's std stays C6's honest note (the search's final spread, not a
tested uncertainty); it is not scored.

Known limits, stated now: reality is the same simulator calibration uses; Part
B's search was tuned on these YCB objects; a prior is only as good as Part B's
stds; friction & center of mass are drawn, not measured.

One run, at most about 30 minutes on the M1 Pro. Nothing is tuned after
seeing it; a bug fix would be reported.
"""

import argparse
import json
import math
import os
import time

import numpy as np

from payoff import real_objects as ro
from payoff.calibrate import search_coordinates

DRAWS = 30         # set from the timing run, see RULES
SEED_OFFSET = 500  # C6 used 0 to 29

SMALL, LARGE = (2, 100), (5, 300)
ROWS = tuple(ro.Row(f"{label} + {size} {method_label}", start, *budget, method)
             for size, budget in (("small", SMALL), ("large", LARGE))
             for start, label in (("defaults", "defaults"), ("part_b", "Part B"))
             for method, method_label in (("fit", "fit"), ("map", "MAP")))
COMPARISONS = tuple(pair for size in ("small", "large") for pair in (
    (f"Part B + {size} fit", f"Part B + {size} MAP"),
    (f"defaults + {size} MAP", f"Part B + {size} MAP"),
    (f"defaults + {size} fit", f"defaults + {size} MAP")))


def mass_z(obj):
    """How many of Part B's stds the scale's mass lies from Part B's mean:
    (linear, as stated; log scale, as the prior sees it)."""
    m = obj["part_b"].params["mass"]
    mean, std = search_coordinates([1.0, m.mean], [0.0, m.std])  # [friction, mass]
    log_mean, log_std = mean[1], std[1]
    true = obj["mass_kg"]
    return abs(true - m.mean) / m.std, abs(math.log(true) - log_mean) / log_std


def coverage_table(objects):
    lines = ["| object | scale, g | Part B, g | std, g | z linear | z log |",
             "|---|---|---|---|---|---|"]
    zs = []
    for obj in objects:
        m, (lin, log) = obj["part_b"].params["mass"], mass_z(obj)
        zs.append((lin, log))
        lines.append(f"| {obj['name']} | {1000 * obj['mass_kg']:.0f} | {1000 * m.mean:.0f} | "
                     f"{1000 * m.std:.0f} | {lin:.1f} | {log:.1f} |")
    zs = np.array(zs)
    for k in (1, 2):
        lines.append(f"| **inside {k} std** | | | | {(zs[:, 0] <= k).sum()} of {len(zs)} | "
                     f"{(zs[:, 1] <= k).sum()} of {len(zs)} |")
    return "\n".join(lines)


def mass_errors(results, objects):
    """Median mass error before (the starting estimate) & after each row."""
    by_scan = {o["scan"]: o for o in objects}
    before = {}
    for start, label in (("defaults", "defaults"), ("part_b", "Part B")):
        before[label] = np.median([
            abs(ro.starting_estimate(start, e["true"], by_scan[e["object"]]).params["mass"].mean
                / e["true"]["mass"] - 1) for e in results])
    after = {r.name: np.median([abs(e["rows"][r.name]["believed"]["mass"] / e["true"]["mass"] - 1)
                                for e in results]) for r in ROWS}
    return before, after


def report(results, objects):
    print("\n### Part B's mass coverage\n\n" + coverage_table(objects))
    print("\n### Final distance from the target\n\n" + ro.error_table(results, ROWS))
    print("\n### Paired differences\n\n" + ro.difference_table(results, COMPARISONS))
    print("\n### Parameter error after calibration\n\n" + ro.parameter_table(results, ROWS))
    before, _ = mass_errors(results, objects)
    print("\nMedian mass error before calibration: " +
          ", ".join(f"{k} {v:.0%}" for k, v in before.items()))
    splits = {
        "A. scale mass outside 2 log-std of Part B's": lambda o: mass_z(o)[1] > 2,
        "A. scale mass inside 2 log-std": lambda o: mass_z(o)[1] <= 2,
        "B. Part B's mass bad (beyond a factor of 1.3)": lambda o: not ro.is_good(o),
        "B. Part B's mass good": ro.is_good}
    for title, keep in splits.items():
        names = [o["scan"] for o in objects if keep(o)]
        some = [e for e in results if e["object"] in names]
        if not some:
            print(f"\n### {title}: no objects")
            continue
        before, after = mass_errors(some, [o for o in objects if o["scan"] in names])
        print(f"\n### {title}: {len(names)} objects ({', '.join(names)})\n\n"
              f"{ro.difference_table(some, COMPARISONS)}\n\nMedian mass error: before "
              + ", ".join(f"{k} {v:.0%}" for k, v in before.items()) + "; after "
              + ", ".join(f"{k} {v:.0%}" for k, v in after.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", help="just these objects (scan folder names)")
    ap.add_argument("--draws", type=int, default=DRAWS, help="draws per object")
    ap.add_argument("--seed-offset", type=int, default=SEED_OFFSET)
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="data/payoff/prior_vs_fit_results.json")
    a = ap.parse_args(argv)
    objects, started = ro.load_objects(a.only), time.perf_counter()
    results = ro.run_experiment(objects, a.draws, a.processes, ROWS, a.seed_offset)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"{len(objects)} objects x {a.draws} draws, {(time.perf_counter() - started) / 60:.1f} "
          f"minutes; raw results in {a.out}")
    report(results, objects)


if __name__ == "__main__":
    main()
