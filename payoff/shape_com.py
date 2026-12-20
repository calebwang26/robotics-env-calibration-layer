"""C3 rerun for B23: what does a shape-based center of mass buy when pushing?

The first C3 slice (`payoff.experiment`) drew the box's true center of mass
uniformly within a quarter of its size, & found that assuming it centered
cost about 10 cm. That range was a guess. Here the offsets are real ones:

Each episode takes one real object from XDen-1K (the 150 report-half objects
whose scan mesh was scored in B23) & gives the pushing box that object's
center of mass, as a fraction of its size:

    truth     the X-ray-derived center of mass (derived from an X-ray
              reconstruction, not measured)
    shape     the centroid of the object's scan mesh (the B23 prediction)
    center    the bounding-box center (today's default)

The object's longest side is mapped to the box's 12 cm side & its middle
side to the 8 cm side: an object lying flat has those two in the plane of
the table. The third axis is not used (the pushing world is flat). The box
itself, its inertia, the pusher & the planner are exactly those of the first
slice; only where the center of mass comes from changes.

Rules fixed before the run:
    - 300 episodes (seeds 0 to 299): every object twice, each time with a
      new mass, friction & target drawn as in the first slice.
    - Conditions as listed in CONDITIONS, all planned with one world built
      from the estimates' means, as in the first slice's main rows.
    - Reported: mean & median final error & share within 2 cm, open- &
      closed-loop, with bootstrap intervals; & the paired difference
      "center minus shape" in both settings.

Needs data/b23/xden_records.json & data/b23/xden_results.json, written by
`python -m physest.geometry.xden_check` (the meshes are not needed again).

Run:  uv run python -m payoff.shape_com
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from estimates import ObjectEstimate, ParamEstimate
from payoff import metrics
from payoff.env import BOX_ID, BOX_SIZE, Simulator, initial_state
from payoff.experiment import (TARGET_YAW, Condition, final_errors, make_belief,
                               make_estimate, sample_episode)
from payoff.planner import PlannerConfig, run_closed_loop, run_open_loop
from payoff.run import _cm, column, results_table
from physest.geometry import spread
from physest.geometry.estimate import SOURCE
from scenes.builder import COM_MAX_FRACTION

RECORDS = "data/b23/xden_records.json"
RESULTS = "data/b23/xden_results.json"


@dataclass(frozen=True)
class ShapeCondition:
    """One row of the rerun.

    com       "true", "center" (box center, the default) or "shape" (B23)
    mass      None = known exactly; a number f = off by a typical factor f
    friction  None = known exactly; a number = off by that std
    """

    name: str
    com: str
    mass: object = None
    friction: object = None


CONDITIONS = (
    ShapeCondition("true parameters (upper bound)", "true"),
    ShapeCondition("center of mass: box center (default); mass & friction true", "center"),
    ShapeCondition("center of mass: from shape (B23); mass & friction true", "shape"),
    ShapeCondition("center of mass: true; mass x1.5, friction +-0.2", "true", 1.5, 0.2),
    ShapeCondition("center of mass: box center (default); mass x1.5, friction +-0.2",
                   "center", 1.5, 0.2),
    ShapeCondition("center of mass: from shape (B23); mass x1.5, friction +-0.2",
                   "shape", 1.5, 0.2),
)

COMPARISONS = (
    (CONDITIONS[1].name, CONDITIONS[2].name),
    (CONDITIONS[4].name, CONDITIONS[5].name),
    (CONDITIONS[1].name, CONDITIONS[0].name),
    (CONDITIONS[2].name, CONDITIONS[0].name),
)


def load_objects(records_path=RECORDS, results_path=RESULTS):
    """The real objects: per object, the true & shape-based center of mass as
    fractions of the side, for its longest & middle sides.

    Returns a list of {"id", "category", "true": (fx, fy), "shape": (fx, fy)},
    in id order. Fractions are measured from the scan mesh's bounding-box
    center, which is what "center" stands for.
    """
    with open(records_path, encoding="utf-8") as f:
        records = {r["id"]: r for r in json.load(f)}
    with open(results_path, encoding="utf-8") as f:
        rows = json.load(f)["results"]["meshes"]["rows"]
    objects = []
    for row in sorted(rows, key=lambda r: int(r["id"])):
        if row["size_mismatch"]:
            continue
        objects.append(object_fractions(records[row["id"]], row))
    return objects


def object_fractions(record, row):
    """One object's entry for `load_objects`; see there."""
    size = np.array(row["mesh_size_m"])
    box_center = np.array(row["com_mesh_box"])
    order = np.argsort(-size)[:2]                      # longest side, then the middle one
    true = (np.array(record["com_xray"]) - box_center) / size
    shape = (np.array(row["com_mesh"]) - box_center) / size
    return {"id": record["id"], "category": record["category"],
            "true": tuple(float(v) for v in true[order]),
            "shape": tuple(float(v) for v in shape[order])}


def offsets_m(fractions):
    """Fractions of the side -> (com_x, com_y) in meters on the pushing box,
    kept inside the range the scene builder allows."""
    limit = COM_MAX_FRACTION / 2
    return tuple(float(np.clip(f, -limit, limit)) * side
                 for f, side in zip(fractions, BOX_SIZE[:2]))


def make_shape_estimate(condition, true, luck, obj):
    """What the planner is told. Mass & friction as in the first slice; the
    center of mass from the condition's source."""
    base = Condition(condition.name, mass=condition.mass, friction=condition.friction,
                     com=None if condition.com == "true" else "default")
    estimate, mass_log = make_estimate(base, true, luck)
    if condition.com != "shape":
        return estimate, mass_log
    params = dict(estimate.params)
    fractions = spread.com_std_fractions(BOX_SIZE)
    for name, value, side, fraction in zip(("com_x", "com_y"), offsets_m(obj["shape"]),
                                           BOX_SIZE[:2], fractions):
        params[name] = ParamEstimate(value, fraction * side, "m", SOURCE,
                                     note=f"geometry: scan-mesh centroid of XDen-1K "
                                          f"object {obj['id']}, scaled to this box")
    return ObjectEstimate(id=BOX_ID, dimensions_m=BOX_SIZE, params=params), mass_log


def run_episode(sim, seed, objects, conditions=CONDITIONS, config=PlannerConfig()):
    """Every condition on one episode. Same layout of results as
    `payoff.experiment.run_episode`, so the same tables can print it."""
    true, target, luck = sample_episode(np.random.default_rng([seed, 0]))
    obj = objects[seed % len(objects)]
    true["com_x"], true["com_y"] = offsets_m(obj["true"])
    real = sim.model_with(true)
    start = initial_state(real)
    out = {"seed": seed, "object": obj["id"], "category": obj["category"], "true": true,
           "target": target.tolist(), "do_nothing": float(np.linalg.norm(target)),
           "conditions": {}}
    mean_planning = Condition("mean planning")
    for condition in conditions:
        plan_rng = np.random.default_rng([seed, 1])
        belief_rng = np.random.default_rng([seed, 2])
        estimate, mass_log = make_shape_estimate(condition, true, luck, obj)
        belief, _ = make_belief(sim, mean_planning, estimate, mass_log, belief_rng)
        open_state, commands = run_open_loop(sim, real, belief, start, target, TARGET_YAW,
                                             config, plan_rng)
        closed_state = run_closed_loop(sim, real, belief, start, target, TARGET_YAW,
                                       config, plan_rng, first_commands=commands)
        open_pos, open_yaw, open_lost = final_errors(open_state, target)
        closed_pos, closed_yaw, closed_lost = final_errors(closed_state, target)
        out["conditions"][condition.name] = {
            "open_pos": open_pos, "open_yaw": open_yaw, "open_lost": open_lost,
            "closed_pos": closed_pos, "closed_yaw": closed_yaw, "closed_lost": closed_lost,
            "believed": {n: estimate.params[n].mean for n in estimate.params},
        }
    return out


# --- running many episodes on several CPU cores ------------------------------

_worker = {}


def _init_worker(objects, conditions, config):
    _worker.update(sim=Simulator(nthread=1), objects=objects, conditions=conditions,
                   config=config)


def _work(seed):
    return run_episode(_worker["sim"], seed, _worker["objects"], _worker["conditions"],
                       _worker["config"])


def run_experiment(seeds, objects, conditions=CONDITIONS, config=PlannerConfig(),
                   processes=1, progress=None):
    """Episode dicts in seed order. The numbers do not depend on `processes`."""
    seeds = list(seeds)
    results = []
    if processes <= 1:
        _init_worker(objects, conditions, config)
        for i, seed in enumerate(seeds):
            results.append(_work(seed))
            if progress:
                progress(i + 1, len(seeds))
        _worker.pop("sim").close()
        return results
    import multiprocessing
    with multiprocessing.get_context("spawn").Pool(
            processes, initializer=_init_worker,
            initargs=(objects, conditions, config)) as pool:
        for i, result in enumerate(pool.imap(_work, seeds)):
            results.append(result)
            if progress:
                progress(i + 1, len(seeds))
    return results


# --- printing ----------------------------------------------------------------

def offsets_summary(objects):
    """How big the real offsets are, next to the first slice's made-up range."""
    true = np.abs(np.array([o["true"] for o in objects]))
    left = np.abs(np.array([o["true"] for o in objects]) - np.array([o["shape"] for o in objects]))
    lines = ["| center-of-mass offset, as a share of the side | median | mean | "
             "root mean square |", "|---|---|---|---|"]
    for name, values in (("real objects, from the box center (X-ray-derived)", true),
                         ("real objects, left over after the shape prediction", left)):
        lines.append(f"| {name} | {100 * np.median(values):.1f}% | {100 * values.mean():.1f}% | "
                     f"{100 * np.sqrt((values ** 2).mean()):.1f}% |")
    # Uniform within +-25% of the side: median 12.5%, mean 12.5%, rms 25/sqrt(3).
    lines.append(f"| first C3 slice (uniform within a quarter of the side) | 12.5% | 12.5% | "
                 f"{25 / math.sqrt(3):.1f}% |")
    return "\n".join(lines)


def comparison_table(results):
    lines = ["| first | second | open-loop: first minus second, cm | "
             "closed-loop: first minus second, cm |", "|---|---|---|---|"]
    for a, b in COMPARISONS:
        cells = [_cm(metrics.paired_difference(column(results, a, f"{mode}_pos"),
                                               column(results, b, f"{mode}_pos")))
                 for mode in ("open", "closed")]
        lines.append(f"| {a} | {b} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default="data/payoff/shape_com_results.json")
    args = parser.parse_args(argv)

    objects = load_objects()
    config = PlannerConfig()
    started = time.perf_counter()

    def progress(done, total):
        if done % 20 == 0 or done == total:
            print(f"  {done}/{total} episodes, {time.perf_counter() - started:.0f} s", flush=True)

    print(f"{args.episodes} episodes x {len(CONDITIONS)} conditions, {len(objects)} real "
          f"objects, {args.processes} processes", flush=True)
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    results = run_experiment(seeds, objects, CONDITIONS, config, args.processes, progress)
    minutes = (time.perf_counter() - started) / 60
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"episodes": args.episodes, "first_seed": args.first_seed,
                       "objects": len(objects), "results": results}, f)
        print(f"raw results saved to {args.out}")
    print(f"\nTook {minutes:.1f} minutes. Brackets are 95% bootstrap confidence intervals. "
          f"The true center of mass is X-ray-derived, not measured.\n")
    print(offsets_summary(objects))
    print("\n### Open-loop (both pushes planned up front)\n")
    print(results_table(results, "open"))
    print("\n### Closed-loop (second push re-planned after looking)\n")
    print(results_table(results, "closed"))
    print("\n### Paired differences in mean error\n")
    print(comparison_table(results))


if __name__ == "__main__":
    main()
