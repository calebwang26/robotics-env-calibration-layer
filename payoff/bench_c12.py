"""C12: Benchmark v1 with the planner & both calibrators given the scanned shape.

Rules: docs/c12_rules.md. Reality, objects, draws, seeds & metrics are Benchmark
v1's (payoff/bench_v1.py, docs/bench_v1_rules.md). Every C10 row is run again as
it was (the planner, CMA-ES & the C6 editor in the box world) & next to it the same
row "scan-aware": planned & calibrated in payoff/scan_world.py's ScanSim (the
object's scan with the planner's contact settings), with CMA-ES unchanged & the
editor trained on scans (payoff/scan_editor.py).

    uv run python -m payoff.bench_c12 --draws 2 --only 025_mug   # timing
    uv run python -m payoff.bench_c12                            # the run
"""

import argparse
import json
import math
import multiprocessing
import os
import time
from dataclasses import replace

import numpy as np

from payoff import bench_v1 as bv
from payoff import real_objects as ro
from payoff.env import Simulator
from payoff.experiment import TARGET_DISTANCE
from payoff.planner import PlannerConfig
from payoff.scan_editor import CHECKPOINT as SCAN_EDITOR
from payoff.scan_world import ScanSim, true_numbers

DATA = os.path.join("data", "c12")
SCAN = ", scan-aware"


def is_scan(row):
    return row.name.endswith(SCAN)


def make_rows(box_editor=bv.EDITOR, scan_editor=SCAN_EDITOR):
    """C10's 15 rows, each followed by its scan-aware twin."""
    rows = []
    for row in bv.make_rows(box_editor):
        rows += [row, replace(row, name=row.name + SCAN, editor=scan_editor if row.editor else "")]
    return tuple(rows)


ROWS = make_rows()
COMPARISONS = (tuple((r.name, r.name + SCAN) for r in bv.ROWS)          # box vs scan-aware, each row
               + tuple((a + SCAN, b + SCAN) for a, b in bv.COMPARISONS))  # C10's, among scan-aware rows

# The first run (master agent, 2026-12-21): CMA-ES only, no editor rows, so no training is needed.
CMA_ROWS = tuple(r for r in ROWS if not r.editor)
CMA_COMPARISONS = tuple((a, b) for a, b in COMPARISONS if "editor" not in a + b)


def run_episode(sim, scan_sim, real_sim, start, seed, obj, rows=ROWS, config=PlannerConfig()):
    """Every row on one draw of one object; C10's random streams (bench_v1.run_episode)."""
    rng = np.random.default_rng([seed, 0])
    friction = float(rng.uniform(*bv.FRICTION_DRAW))
    distance, direction = rng.uniform(*TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
    target = distance * np.array([math.cos(direction), math.sin(direction)])
    real = real_sim.model_with(friction)
    box = (sim, bv.true_numbers(obj, friction), obj, ro.planner_config(obj["size"], config))
    size = tuple(obj["scan_size"])
    scan_obj = {**obj, "size": size, "part_b": ro.on_table(obj["part_b"].params, size)}
    scan = (scan_sim, true_numbers(obj, friction), scan_obj, ro.planner_config(size, config))
    out = {"seed": seed, "object": obj["scan"], "true": box[1], "true_scan": scan[1],
           "do_nothing": float(np.linalg.norm(target)), "rows": {}}
    for row in rows:
        world, true, o, cfg = scan if is_scan(row) else box
        out["rows"][row.name] = bv.play_row(world, real_sim, real, start, target, true, o, row, seed, cfg)
    return out


def run_object(job):
    obj, seeds, rows = job
    sim, scan_sim, real_sim = Simulator(nthread=1, size=obj["size"]), ScanSim(obj), bv.RealSim(obj)
    try:
        start, _, _ = real_sim.rest()
        scan_sim.start = scan_sim.seen(start)  # the scan-aware planner sees reality's resting pose
        return [run_episode(sim, scan_sim, real_sim, start, seed, obj, rows) for seed in seeds]
    finally:
        for s in (sim, scan_sim, real_sim):
            s.close()


def run_experiment(objects, draws, processes=1, rows=ROWS):
    """C10's job layout & seeds (YCB number x 1000 + draw)."""
    chunk = 5
    jobs = [(obj, [1000 * obj["id"] + d for d in range(first, min(first + chunk, draws))], rows)
            for obj in objects for first in range(0, draws, chunk)]
    started, results = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for i, episodes in enumerate(pool.imap(run_object, jobs)):
            results += episodes
            print(f"  {len(results)} episodes, {time.perf_counter() - started:.0f} s", flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--processes", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(DATA, "robot_results.json"))
    ap.add_argument("--cma-only", action="store_true", help="no editor rows (CMA_ROWS)")
    a = ap.parse_args(argv)
    rows, comparisons = (CMA_ROWS, CMA_COMPARISONS) if a.cma_only else (ROWS, COMPARISONS)
    objects, started = bv.load_objects(a.only), time.perf_counter()
    results = run_experiment(objects, a.draws, a.processes, rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"{len(objects)} objects x {a.draws} draws, {(time.perf_counter() - started) / 60:.1f} "
          f"minutes; raw results in {a.out}")
    bv.report(results, objects, rows, comparisons)


if __name__ == "__main__":
    main()
