"""Run the payoff experiment & print its tables: uv run python -m payoff.run

The full run (200 episodes, 17 conditions) takes about 16 minutes on an M1 Pro
with 7 processes. `--episodes 20` gives a rough picture in under 2 minutes.
The tables are printed as Markdown, ready to paste into RESULTS.md, & the raw
per-episode numbers are saved as JSON (under data/, which git ignores).
"""

import argparse
import json
import os
import time

import numpy as np

from payoff import metrics
from payoff.experiment import CONDITIONS, N_SAMPLED_WORLDS, run_experiment
from payoff.planner import PlannerConfig

# (worse, better) pairs compared episode by episode. Each line of the second
# table is mean error of the first minus mean error of the second.
COMPARISONS = (
    ("defaults only", "true parameters (upper bound)"),
    ("defaults only", "estimate: mass x3, friction +-0.2"),
    ("defaults only", "estimate: mass x1.5, friction +-0.2"),
    ("defaults only", "estimate: mass x1.1, friction +-0.05"),
    ("estimate: mass x3, friction +-0.2", "estimate: mass x1.5, friction +-0.2"),
    ("estimate: mass x1.5, friction +-0.2", "estimate: mass x1.1, friction +-0.05"),
    ("estimate: mass x1.1, friction +-0.05", "true parameters (upper bound)"),
    ("defaults only", "uncertainty-aware: defaults only"),
    ("estimate: mass x1.1, friction +-0.05", "uncertainty-aware: mass x1.1, friction +-0.05"),
    ("estimate: mass x1.5, friction +-0.2", "uncertainty-aware: mass x1.5, friction +-0.2"),
    ("estimate: mass x3, friction +-0.2", "uncertainty-aware: mass x3, friction +-0.2"),
    ("uncertainty-aware: mass x3, friction +-0.2",
     "uncertainty-aware, log-scale mass: mass x3, friction +-0.2"),
    ("only mass wrong, x3", "only mass wrong, x3, planned with the median"),
    ("only mass wrong, x1.1", "true parameters (upper bound)"),
    ("only mass wrong, x1.5", "true parameters (upper bound)"),
    ("only mass wrong, x3", "true parameters (upper bound)"),
    ("only friction wrong, +-0.05", "true parameters (upper bound)"),
    ("only friction wrong, +-0.2", "true parameters (upper bound)"),
    ("only center of mass wrong (assumed centered)", "true parameters (upper bound)"),
)


def column(results, name, key):
    """One number per episode for one condition, e.g. key="open_pos"."""
    return np.array([r["conditions"][name][key] for r in results], dtype=float)


def _cm(triple):
    value, low, high = triple
    return f"{100 * value:.1f} [{100 * low:.1f}, {100 * high:.1f}]"


def _percent(triple):
    value, low, high = triple
    return f"{100 * value:.0f}% [{100 * low:.0f}, {100 * high:.0f}]"


def results_table(results, mode):
    """Markdown table of one execution mode ("open" or "closed"), a row per condition."""
    lines = ["| planning world built from | mean error, cm | median error, cm | "
             "within 2 cm | lost | median turn error, deg |",
             "|---|---|---|---|---|---|"]
    names = list(results[0]["conditions"])
    for name in names:
        s = metrics.summarize(column(results, name, f"{mode}_pos"))
        lost = column(results, name, f"{mode}_lost").mean()
        yaw = np.degrees(np.median(column(results, name, f"{mode}_yaw")))
        lines.append(f"| {name} | {_cm(s['mean'])} | {_cm(s['median'])} | "
                     f"{_percent(s['success'])} | {100 * lost:.0f}% | {yaw:.1f} |")
    nothing = np.array([r["do_nothing"] for r in results])
    lines.append(f"| (not pushing at all) | {100 * nothing.mean():.1f} | "
                 f"{100 * np.median(nothing):.1f} | 0% | 0% | 0.0 |")
    return "\n".join(lines)


def comparison_table(results):
    """Markdown table of paired differences in mean error, both execution modes."""
    names = set(results[0]["conditions"])
    lines = ["| first | second | open-loop: first minus second, cm | "
             "closed-loop: first minus second, cm |", "|---|---|---|---|"]
    for a, b in COMPARISONS:
        if a not in names or b not in names:
            continue
        cells = [_cm(metrics.paired_difference(column(results, a, f"{mode}_pos"),
                                               column(results, b, f"{mode}_pos")))
                 for mode in ("open", "closed")]
        lines.append(f"| {a} | {b} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def clipping_note(results):
    """How often the Gaussian sampler produced an impossible value, per condition."""
    lines = []
    for name in results[0]["conditions"]:
        clipped = column(results, name, "clipped")
        if clipped.sum():
            lines.append(f"- {name}: {clipped.mean():.2f} clipped draws per episode "
                         f"(of {4 * N_SAMPLED_WORLDS} drawn)")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the C3 payoff experiment.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--population", type=int, default=PlannerConfig.population)
    parser.add_argument("--iterations", type=int, default=PlannerConfig.iterations)
    parser.add_argument("--out", default="data/payoff/results.json",
                        help="where to save the raw results ('' = don't save)")
    args = parser.parse_args(argv)

    config = PlannerConfig(population=args.population, iterations=args.iterations)
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    started = time.perf_counter()

    def progress(done, total):
        if done % 10 == 0 or done == total:
            print(f"  {done}/{total} episodes, {time.perf_counter() - started:.0f} s", flush=True)

    print(f"{args.episodes} episodes x {len(CONDITIONS)} conditions on "
          f"{args.processes} processes", flush=True)
    results = run_experiment(seeds, CONDITIONS, config, processes=args.processes,
                             progress=progress)
    minutes = (time.perf_counter() - started) / 60

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"episodes": args.episodes, "first_seed": args.first_seed,
                       "population": config.population, "iterations": config.iterations,
                       "n_pushes": config.n_pushes, "results": results}, f)
        print(f"raw results saved to {args.out}")

    print(f"\nTook {minutes:.1f} minutes. Brackets are 95% bootstrap confidence intervals.\n")
    print("### Open-loop (both pushes planned up front)\n")
    print(results_table(results, "open"))
    print("\n### Closed-loop (second push re-planned after looking)\n")
    print(results_table(results, "closed"))
    print("\n### Paired differences in mean error\n")
    print(comparison_table(results))
    print("\n### Impossible values drawn by the Gaussian sampler\n")
    print(clipping_note(results) or "none")


if __name__ == "__main__":
    main()
