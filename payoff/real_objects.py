"""The whole pipeline in one experiment (tracker item C6).

    photos of a real product -> Part B's estimate -> a few test pushes &
    calibration (Part A's job) -> a push plan -> how close the object lands

Question: for real objects, does Part B's real estimate, then calibration by
pushing, make a push planned in simulation land closer than defaults do?

    uv run python -m payoff.real_objects --replay     # once: Part B from its cache, free
    uv run python -m payoff.real_objects              # the experiment
    uv run python -m payoff.real_objects --editor checkpoints/c6_editor_300k.pt
                                                      # also with Part A's editor

RULES, fixed before the full run. (Seen before fixing them: a smoke run of 4
draws on 3 objects, the sugar box, power drill & large marker. It checked that
the code works; no setting was changed after it.)

What is real & what is not. Only each object's MASS & SIZE are measurements
(YCB, Calli et al. 2015). The "real" world is a simulated BOX with that mass &
size, lying on its largest face; cans & markers do not roll. Nobody measured
friction or the center of mass, so the true values are DRAWN: friction uniform
in 0.2 to 0.8 (as in C3), center of mass from a bell curve around the middle
with a std of 7% of the side (the spread B23 found in real X-rayed objects),
cut off at 25%.

Objects. All 18 included rows of eval/answer_keys/ycb_products.csv, 30 draws
each: 540 episodes. A draw is one friction, center of mass & target (15 to 35
cm away), the same for every condition, with the same planner randomness.

Part B. Its real pipeline, replayed from cached answers. Where search gives no
mass, its learned-estimator fallback answers. Its means are used as they are.

Conditions. ROWS below: the truth, the defaults of C3 (0.65 kg, friction 0.38,
centered, whatever the object's size), Part B, & the last two each followed by
calibration with a small budget (2 pushes, about 100 simulated worlds) & a
large one (5 pushes, about 300). Test pushes are sized from the estimate at
hand & the search starts there. The camera sees the box's position with 2 mm &
its angle with 1 degree of noise. Calibration happens in the same simulator
that plays reality, so there is no model mismatch: an EASY case.

Scores. Distance from the target after two pushes, lost boxes counted as 1 m,
as in C3. Open-loop (both pushes planned up front) is the main score;
closed-loop (second push re-planned) is reported next to it.

Main comparisons, paired by episode, open-loop:
    A. defaults against Part B: does Part B help when you cannot push first?
    B. defaults + calibration against Part B + calibration, for each budget:
       does Part B add anything once you can?
Intervals are 95% bootstrap intervals over the 18 OBJECTS, since draws of one
object are not independent evidence. One that includes 0 means "no difference
shown".

Splits. Objects whose Part B mass is within a factor of 1.3 of the scale
("good") against the rest ("bad"); & everything again without the two markers,
whose 8 & 16 g lie far outside what C3's default was made for (0.1 to 2 kg), so
that they alone cannot decide comparison A.

Known bias. Part B's search was tuned on these very YCB objects, so it looks
better here than it would on new ones.

One run. Nothing is tuned after seeing it; a bug fix would be reported.
"""

import argparse
import json
import math
import multiprocessing
import os
import time
from dataclasses import dataclass, replace

import numpy as np

from estimates import ObjectEstimate, ParamEstimate, load, save
from eval.answer_keys import ycb_mass
from payoff import metrics
from payoff.calibrate import CmaCalibrator, MapCalibrator, footprint, observe, plan_pushes
from payoff.env import BOX_ID, BOX_SIZE, Simulator, initial_state
from payoff.median import centred_on_median
from payoff.experiment import (TARGET_DISTANCE, TARGET_YAW, Condition, final_errors, make_belief,
                               make_estimate)
from payoff.planner import PlannerConfig, run_closed_loop, run_open_loop
from physest.estimator.estimate import center_of_mass_default

ESTIMATE_DIR = os.path.join("data", "payoff", "part_b_ycb")
FRICTION_DRAW = (0.2, 0.8)       # uniform, as in C3
COM_STD, COM_LIMIT = 0.07, 0.25  # share of the side: bell curve, cut off at the limit
GOOD_MASS = 1.3                  # Part B's mass is "good" if within this factor of the scale


@dataclass(frozen=True)
class Row:
    """One condition: what the planner starts from ("truth", "defaults" or
    "part_b"), the calibration budget (test pushes, simulated worlds), if any,
    & the calibrator: "fit" (C6's plain fit) or "map" (C7's prior-weighted).
    polish=True switches on C8's fix (start scored, local refinement, same
    budget; see `CmaCalibrator.polished`).
    editor: a checkpoint of Part A's editor (payoff/editor.py) to calibrate with
    instead; then `method`, `worlds` & `polish` are not used."""

    name: str
    start: str
    pushes: int = 0
    worlds: int = 0
    method: str = "fit"
    polish: bool = False
    editor: str = ""


SMALL, LARGE = (2, 100), (5, 300)
ROWS = (
    Row("truth", "truth"),
    Row("defaults", "defaults"),
    Row("Part B", "part_b"),
    Row("defaults + small calibration", "defaults", *SMALL),
    Row("Part B + small calibration", "part_b", *SMALL),
    Row("defaults + large calibration", "defaults", *LARGE),
    Row("Part B + large calibration", "part_b", *LARGE),
)


# --- step 1: Part B's estimates, replayed from its cache -----------------------

class NoPaidCalls:
    """Stands in for the API client. The cache is asked first, so this is only
    reached on a cache miss, & then it refuses instead of spending money. The
    pipeline survives a failed call, so `refused` is how a miss is noticed."""

    refused = 0

    @property
    def messages(self):
        self.refused += 1
        raise RuntimeError("not in the cache, & this experiment makes no paid API calls")


def replay_part_b(objects, checkpoints, data_dir=os.path.join("data", "ycb"), out=ESTIMATE_DIR):
    """Run the real Part B pipeline on each object's photos, every API answer
    coming from the cache, & save one estimate file per object."""
    from physest.search import pipeline
    from physest.search.cache import Cache
    from physest.search.types import ObjectQuery

    os.makedirs(out, exist_ok=True)
    for obj in objects:
        folder = os.path.join(data_dir, "photos", obj["scan"])
        client = NoPaidCalls()
        photos = sorted(f for f in os.listdir(folder) if ycb_mass.parse_photo_name(f))
        query = ObjectQuery(id=obj["scan"], dimensions_m=obj["dimensions_m"],
                            image_paths=tuple(os.path.join(folder, f) for f in photos))
        estimate, trace = pipeline.run_pipeline(
            query, blocked_domains=ycb_mass.BLOCKED_DOMAINS, client=client,
            cache=Cache(os.path.join(data_dir, "search_cache")),
            estimator_checkpoints=checkpoints, vision=False)   # replays make no API call (C1 is off)
        if client.refused or "mass" not in estimate.params:
            raise RuntimeError(f"{obj['scan']}: not a clean replay: {trace.errors} "
                               f"{trace.fallback}")
        save(estimate, os.path.join(out, obj["scan"] + ".json"))
        mass, friction = estimate.params["mass"], estimate.params["friction"]
        print(f"| {obj['name']} | {1000 * obj['mass_kg']:.0f} | {1000 * mass.mean:.0f} ± "
              f"{1000 * mass.std:.0f} | {mass.source} | {friction.mean:.2f} ± {friction.std:.2f} | "
              f"{friction.source} |", flush=True)


def load_objects(only=None, folder=ESTIMATE_DIR):
    """The weighed YCB objects, each with Part B's estimate. They lie on their
    largest face: longest side along x, shortest side up."""
    objects = []
    for obj in ycb_mass.selected():
        if only and obj["scan"] not in only:
            continue
        estimate = load(os.path.join(folder, obj["scan"] + ".json"))
        size = tuple(sorted(obj["dimensions_m"], reverse=True))
        objects.append({**obj, "size": size, "part_b": on_table(estimate.params, size)})
    return objects


def on_table(params, size):
    """Mass & friction from `params` in a record for the pushing box. The center
    of mass is the shared centered default, which is what Part B writes too."""
    return ObjectEstimate(id=BOX_ID, dimensions_m=size, params={
        "mass": params["mass"], "friction": params["friction"], **center_of_mass_default(size)})


# --- step 2: one episode -------------------------------------------------------

def draw_episode(rng, obj):
    """The object's true physics & a target. Mass is the one real measurement."""
    com = np.clip(COM_STD * rng.standard_normal(2), -COM_LIMIT, COM_LIMIT) * obj["size"][:2]
    true = {"friction": float(rng.uniform(*FRICTION_DRAW)), "mass": obj["mass_kg"],
            "com_x": float(com[0]), "com_y": float(com[1])}
    distance, direction = rng.uniform(*TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
    return true, distance * np.array([math.cos(direction), math.sin(direction)])


def starting_estimate(start, true, obj):
    """What is believed before any test push. Part B's mass & friction are given
    as the middle of their lognormals (C11), not the mean; see payoff/median.py."""
    if start == "part_b":
        return centred_on_median(obj["part_b"])
    if start == "defaults":
        nothing = Condition("", mass="default", friction="default", com="default")
        return on_table(make_estimate(nothing, true, None)[0].params, obj["size"])
    units = {"friction": "dimensionless", "mass": "kg", "com_x": "m", "com_y": "m"}
    return ObjectEstimate(id=BOX_ID, dimensions_m=obj["size"], params={
        n: ParamEstimate(v, 0.0, units[n], "measured") for n, v in true.items()})


def make_calibrator(sim, row, seed):
    """The one place that picks the calibration method: CMA-ES's plain or
    prior-weighted fit (with C8's fix if the row asks), or Part A's trained
    editor when the row names one."""
    if row.editor:
        from payoff.editor import EditorCalibrator
        return EditorCalibrator(sim, _load_editor(row.editor))
    return {"fit": CmaCalibrator, "map": MapCalibrator}[row.method](sim, row.worlds, seed,
                                                                    polish=row.polish)


_EDITORS = {}


def _load_editor(path):
    """Once per process."""
    if path not in _EDITORS:
        from editor.model import load_editor
        _EDITORS[path] = load_editor(path)
    return _EDITORS[path]


def planner_config(size, base=PlannerConfig()):
    """C3's planner, with the sideways offset scaled to the object's footprint
    (C3's limits were set for its own 12 x 8 cm box)."""
    scale = footprint(size) / footprint(BOX_SIZE)
    return replace(base, offset=tuple(scale * v for v in base.offset))


def recorded_pushes(sim, real, estimate, seed, n):
    """The n test pushes of episode `seed`, sized from `estimate`, done in the
    real world & recorded. One random stream per push, so that push 1 & 2 do
    not depend on the budget."""
    chosen = [plan_pushes(sim, estimate, 1, np.random.default_rng([seed, 3, k])) for k in range(n)]
    pushes = replace(chosen[0], pusher_xy=np.concatenate([p.pusher_xy for p in chosen]),
                     force_xy=np.concatenate([p.force_xy for p in chosen]))
    return observe(sim, real, pushes, np.random.default_rng([seed, 4]))


def run_episode(sim, seed, obj, rows=ROWS, config=PlannerConfig(), reality=None):
    """Every condition on one draw of one object. Returns a plain dict.

    Separate random streams, each restarted for every condition: the draw, the
    planner, the test pushes (the small budget's pushes have the same
    directions as the first of the large one's) & the camera noise.

    reality (payoff.mismatch.Reality): how the real world differs from the
    simulator the planner & calibration use (A18). None: it doesn't.
    """
    true, target = draw_episode(np.random.default_rng([seed, 0]), obj)
    real, config = sim.model_with(true, reality), planner_config(obj["size"], config)
    start = initial_state(real)
    out = {"seed": seed, "object": obj["scan"], "true": true,
           "do_nothing": float(np.linalg.norm(target)), "rows": {}}
    for row in rows:
        estimate, worlds_used = starting_estimate(row.start, true, obj), 0
        if row.pushes:
            pushes = recorded_pushes(sim, real, estimate, seed, row.pushes)
            calibrate = make_calibrator(sim, row, seed)
            estimate = calibrate(estimate, pushes)
            worlds_used = getattr(calibrate, "worlds_used", 0)
        belief, _ = make_belief(sim, Condition("mean planning"), estimate, None, None)
        plan_rng = np.random.default_rng([seed, 1])
        opened, commands = run_open_loop(sim, real, belief, start, target, TARGET_YAW, config,
                                         plan_rng)
        closed = run_closed_loop(sim, real, belief, start, target, TARGET_YAW, config, plan_rng,
                                 first_commands=commands)
        open_pos, _, open_lost = final_errors(opened, target, obj["size"])
        closed_pos, _, closed_lost = final_errors(closed, target, obj["size"])
        out["rows"][row.name] = {
            "open": open_pos, "open_lost": open_lost, "closed": closed_pos,
            "closed_lost": closed_lost, "worlds": worlds_used,
            "believed": {n: p.mean for n, p in estimate.params.items()}}
    return out


def run_object(job):
    """All draws of one object. One process does one object at a time, because
    the simulator is built for one box size."""
    obj, seeds, rows = job
    sim = Simulator(nthread=1, size=obj["size"])
    try:
        return [run_episode(sim, seed, obj, rows) for seed in seeds]
    finally:
        sim.close()


def run_experiment(objects, draws, processes=1, rows=ROWS, seed_offset=0):
    """Episode dicts, object by object. Seeds are the object's YCB number x 1000
    + seed_offset + the draw's number, so adding objects or draws changes no
    other episode. Objects are handed out a few draws at a time to keep every
    core busy."""
    chunk = 5
    jobs = [(obj, [1000 * obj["id"] + seed_offset + d
                   for d in range(first, min(first + chunk, draws))], rows)
            for obj in objects for first in range(0, draws, chunk)]
    started, results = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for i, episodes in enumerate(pool.imap(run_object, jobs)):
            results += episodes
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"  {len(results)} episodes, {time.perf_counter() - started:.0f} s",
                      flush=True)
    return results


# --- step 3: tables ------------------------------------------------------------

def by_object(results, value):
    """value(episode) as [objects, draws]. The bootstrap in payoff/metrics.py
    resamples rows, so with this layout it resamples whole objects."""
    table = {}
    for e in results:
        table.setdefault(e["object"], []).append(value(e))
    return np.array(list(table.values()), dtype=float)


def errors(results, name, mode):
    return by_object(results, lambda e: e["rows"][name][mode])


def _cm(triple):
    return f"{100 * triple[0]:.1f} [{100 * triple[1]:.1f}, {100 * triple[2]:.1f}]"


def error_table(results, rows=ROWS):
    lines = ["| planned with | open-loop mean, cm | median | within 2 cm | lost "
             "| closed-loop mean, cm | median | within 2 cm | lost |", "|---|" + "---|" * 8]
    for row in rows:
        cells = []
        for mode in ("open", "closed"):
            s = metrics.summarize(errors(results, row.name, mode))
            lost = errors(results, row.name, mode + "_lost").mean()
            cells += [_cm(s["mean"]), _cm(s["median"]), f"{s['success'][0]:.0%}", f"{lost:.0%}"]
        lines.append(f"| {row.name} | " + " | ".join(cells) + " |")
    still = by_object(results, lambda e: e["do_nothing"])
    lines.append(f"| (not pushing at all) | {100 * still.mean():.1f} | {100 * np.median(still):.1f} "
                 f"| 0% | 0% | {100 * still.mean():.1f} | {100 * np.median(still):.1f} | 0% | 0% |")
    return "\n".join(lines)


COMPARISONS = (("defaults", "Part B"),
               ("defaults + small calibration", "Part B + small calibration"),
               ("defaults + large calibration", "Part B + large calibration"),
               ("defaults", "Part B + small calibration"),
               ("Part B", "Part B + small calibration"),
               ("Part B + small calibration", "Part B + large calibration"),
               ("Part B + large calibration", "truth"))


def difference_table(results, comparisons=COMPARISONS):
    lines = ["| first | second | open-loop: first minus second, cm | closed-loop |",
             "|---|---|---|---|"]
    for a, b in comparisons:
        cells = [_cm(metrics.paired_difference(errors(results, a, m), errors(results, b, m)))
                 for m in ("open", "closed")]
        lines.append(f"| {a} | {b} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def parameter_table(results, rows=ROWS[1:]):
    """How wrong the numbers handed to the planner are: median over episodes."""
    lines = ["| numbers | mass error | mass, worst tenth above | friction error "
             "| center of mass, mm | worlds simulated |", "|---|---|---|---|---|---|"]
    for row in rows:
        believed = [(e["rows"][row.name]["believed"], e["true"]) for e in results]
        mass = [abs(b["mass"] / t["mass"] - 1) for b, t in believed]
        friction = [abs(b["friction"] / t["friction"] - 1) for b, t in believed]
        com = [math.hypot(b["com_x"] - t["com_x"], b["com_y"] - t["com_y"]) for b, t in believed]
        worlds = np.mean([e["rows"][row.name]["worlds"] for e in results])
        lines.append(f"| {row.name} | {np.median(mass):.0%} | {np.percentile(mass, 90):.0%} | "
                     f"{np.median(friction):.0%} | {1000 * np.median(com):.1f} | {worlds:.0f} |")
    return "\n".join(lines)


def object_table(results, objects, rows=ROWS):
    """Mean open-loop error per object, cm."""
    lines = ["| object | measured, g | Part B, g | " + " | ".join(r.name for r in rows) + " |",
             "|---|---|---|" + "---|" * len(rows)]
    for obj in objects:
        mine = [e for e in results if e["object"] == obj["scan"]]
        cells = " | ".join(f"{100 * errors(mine, r.name, 'open').mean():.1f}" for r in rows)
        lines.append(f"| {obj['name']} | {1000 * obj['mass_kg']:.0f} | "
                     f"{1000 * obj['part_b'].params['mass'].mean:.0f} | {cells} |")
    return "\n".join(lines)


def is_good(obj):
    factor = obj["part_b"].params["mass"].mean / obj["mass_kg"]
    return max(factor, 1 / factor) <= GOOD_MASS


def with_editor(path, rows=ROWS, comparisons=COMPARISONS):
    """C6's rows plus the same calibrated rows done by Part A's editor
    (payoff/editor.py), & the comparisons of each with its CMA-ES twin."""
    extra = tuple(replace(r, name=r.name.replace("calibration", "editor"), editor=path)
                  for r in rows if r.pushes)
    pairs = tuple((r.name, e.name) for r, e in zip([r for r in rows if r.pushes], extra))
    return rows + extra, comparisons + pairs


def report(results, objects, rows=ROWS, comparisons=COMPARISONS):
    print("\n### Final distance from the target\n\n" + error_table(results, rows))
    print("\n### Paired differences\n\n" + difference_table(results, comparisons))
    print("\n### Parameter error\n\n" + parameter_table(results, rows[1:]))
    splits = {"Part B's mass is good": [o["scan"] for o in objects if is_good(o)],
              "Part B's mass is bad": [o["scan"] for o in objects if not is_good(o)],
              "Without the markers": [o["scan"] for o in objects if "marker" not in o["scan"]]}
    for title, names in splits.items():
        some = [e for e in results if e["object"] in names]
        if some:
            print(f"\n### {title}: {len(names)} objects "
                  f"({', '.join(names)})\n\n{error_table(some, rows)}\n\n"
                  f"{difference_table(some, COMPARISONS[:3])}\n\n{parameter_table(some, rows[1:])}")
    print("\n### Open-loop, per object\n\n" + object_table(results, objects, rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", action="store_true", help="make Part B's estimates from its cache")
    ap.add_argument("--checkpoints", default="checkpoints/physest_estimator_abo_image2mass",
                    help="--replay: folder with the learned estimator's heads")
    ap.add_argument("--only", nargs="*", help="just these objects (scan folder names)")
    ap.add_argument("--draws", type=int, default=30, help="draws per object")
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="data/payoff/real_objects_results.json")
    ap.add_argument("--editor", help="also calibrate with Part A's editor from this checkpoint "
                    "(train one with `python -m eval.run_c6_editor`)")
    a = ap.parse_args(argv)
    if a.replay:
        replay_part_b([o for o in ycb_mass.selected() if not a.only or o["scan"] in a.only],
                      a.checkpoints)
        return
    objects, started = load_objects(a.only), time.perf_counter()
    rows, comparisons = with_editor(a.editor) if a.editor else (ROWS, COMPARISONS)
    results = run_experiment(objects, a.draws, a.processes, rows)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"{len(objects)} objects x {a.draws} draws, {(time.perf_counter() - started) / 60:.1f} "
          f"minutes; raw results in {a.out}")
    report(results, objects, rows, comparisons)


if __name__ == "__main__":
    main()
