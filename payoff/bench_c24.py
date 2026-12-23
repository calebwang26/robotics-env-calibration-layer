"""The pilot of the training experiment: which simulated world should a push policy practise in?
(tracker item C24, rules: docs/c24_rules.md, the learner: payoff/train_push.py)

Seven arms train the same small network, with the same observations, in different worlds; all are
tested in the same simulated "reality" on the same targets. This pilot only decides whether a full
run is worth its cost. It is far too small to say which arm is better.

The steps, each of which keeps what is finished, so a stopped run goes on where it was:

    prepare   objects, robot fits, & per object & reality ("pair") 5 test pushes & their calibration
    train     one file of snapshots per policy, one process each. Practice never touches reality
    score     every snapshot in reality, & the planner on the same targets
    report    tables & the gates of docs/c24_rules.md

    uv run --locked python -m payoff.bench_c24 budget  --processes 64   # times it, says what it will cost
    uv run --locked python -m payoff.bench_c24 prepare --processes 64
    uv run --locked python -m payoff.bench_c24 train   --processes 64
    uv run --locked python -m payoff.bench_c24 score   --processes 64
    uv run --locked python -m payoff.bench_c24 report
"""

import argparse
import heapq
import json
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from estimates import ParamEstimate
from payoff import bench_c18 as c18
from payoff import bench_v2 as b2
from payoff import real_objects as ro
from payoff import train_push as tp
from payoff.env import BOX_QUAT, BOX_XY, LOST_DISTANCE, yaw_of
from payoff.experiment import TARGET_YAW, Condition, make_belief
from payoff.metrics import SUCCESS_RADIUS
from payoff.mismatch import SAME, Reality
from payoff.planner import plan, wrap_angle
from payoff.scan_world import ScanSim, true_numbers

FOLDER = os.path.join("data", "c24", "pilot")

# --- the design, fixed in docs/c24_rules.md ----------------------------------------------------------
OBJECTS = ("003_cracker_box", "007_tuna_fish_can", "033_spatula", "035_power_drill", "038_padlock",
           "061_foam_brick")
REALITIES = ("random 303", "random 304", "random 309", "random 313")
SEEDS = (0, 1)
DRAW = 700               # first episode number: one per reality; no earlier item used 700 or more but 900
N_TARGETS = 100
PUSHES = 1_000_000       # practice pushes per policy
WIDE_FACTOR = 5          # arms 3 & 4 get this many times more
ROBOT = f"{c18.C20}, C6's surface"  # C20's fit, guarded, surface put back: the default for new work


@dataclass(frozen=True)
class Arm:
    name: str
    per_reality: bool = False  # trained once per object & reality, or once per object
    factor: int = 1
    tests: bool = False        # sees the 5 test pushes


DEFAULT, GUESS, WIDE, WIDE_TESTS, POINT, NARROW, TRUE = ARMS = (
    Arm("1 default"), Arm("2 Part B guess"), Arm("3 wide", factor=WIDE_FACTOR),
    Arm("4 wide + test pushes", factor=WIDE_FACTOR, tests=True), Arm("5 calibrated point", True),
    Arm("6 calibrated narrow", True), Arm("7 true physics", True))
PLANNERS = {"planner, arm 5's numbers": "calibrated", "planner, true physics": "true"}
# Half-budget twins, for gate 3: an arm that needed all its pushes does clearly worse with half.
HALF_ARMS, HALF_REALITY = (WIDE, WIDE_TESTS, TRUE), REALITIES[0]

# --- the gates ---------------------------------------------------------------------------------------
GATE_PLANNER, GATE_DEFAULT, GATE_ROOM, FUTILE = 0.10, 0.20, 0.10, 0.10
GATE_FLAT, GATE_COST = 0.03, 1.0        # share of targets; core-hours per million practice pushes
LEVELS = (0.25, 0.5, 0.75)

# --- money ---------------------------------------------------------------------------------------------
DOLLARS_PER_HOUR, CORES, CAP = 2.55, 64, 15.0


# --- files -----------------------------------------------------------------------------------------------
def in_folder(*parts):
    return os.path.join(FOLDER, *parts)


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(value, f)
    os.replace(path + ".part", path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def objects_file():
    """{scan: {"object": what bench_v2.load_objects gives, "guess": Part B's estimate as numbers}}.
    Written once, because every process would otherwise rewrite the same posed meshes."""
    path = in_folder("objects.json")
    if not os.path.exists(path):
        found = {}
        for o in b2.load_objects(OBJECTS):
            if o["class"] != "slides":
                raise RuntimeError(f"{o['scan']} does not slide")
            guess = o.pop("part_b")
            found[o["scan"]] = {"object": o, "guess": {n: asdict(p) for n, p in guess.params.items()}}
        write_json(path, found)
    return read_json(path)


def with_guess(entry):
    """The object as bench_v2 has it, Part B's estimate included."""
    o = dict(entry["object"])
    return {**o, "part_b": ro.on_table({n: ParamEstimate(**p) for n, p in entry["guess"].items()}, tuple(o["size"]))}


def shape_only(obj):
    """What practice may know of the object: its scanned shape. The true mass & the sideways center
    of mass are taken out; the inertia is kept per kg, as one density gives it."""
    return {**{k: obj[k] for k in ("scan", "size", "scan_size", "footprint", "mesh")}, "mass_kg": 1.0,
            "com": [0.0, 0.0, obj["com"][2]], "inertia": (np.array(obj["inertia"]) / obj["mass_kg"]).tolist()}


# --- prepare: one pair's test pushes & calibration -----------------------------------------------------------
def pair_seed(obj, reality):
    return b2.seeds_of(obj, DRAW + REALITIES.index(reality), 1)[0]


def means(estimate):
    return {n: float(estimate.params[n].mean) for n in ("friction", "mass", "com_x", "com_y")}


def prepare_pair(job):
    """Reality is touched here & when scoring, nowhere else: 5 test pushes, filmed as in Benchmark
    v2, then CMA-ES with C16's tested std in the world with the fitted robot."""
    scan, entry, name, fitted, seed = job
    obj, reality = with_guess(entry), b2.reality_of(name)
    friction, _ = b2.draw_episode(seed)
    sim, real_sim = ScanSim(obj, reality=Reality(**fitted)), ScanSim(obj)
    try:
        real = real_sim.model_with(b2.scan_numbers(obj, friction), reality)
        start = b2.rest_state(real)
        sim.start = sim.seen(start)
        guess = ro.starting_estimate("part_b", None, obj)
        row = b2.Row("", "part_b", pushes=tp.N_TEST, calibrator="CMA-ES, tested std")
        pushes, _ = b2.calibration_pushes(sim, real_sim, real, start, guess, row, seed)
        found = b2.CALIBRATORS[row.calibrator](sim, row, seed)(guess, pushes)
        tests = tp.describe_pushes(sim.start[BOX_XY], pushes.pusher_xy[None], pushes.force_xy[None], pushes.seen[None],
                                   sim.size)
        targets = tp.draw_targets(N_TARGETS, np.random.default_rng([seed, 24]))
        return {"key": [scan, name], "seed": seed, "start": start.tolist(), "targets": targets.tolist(),
                "true": true_numbers(obj, friction), "reality": asdict(reality), "robot": fitted,
                "calibrated": means(found), "std": {n: float(found.params[n].std) for n in means(found)},
                "tests": tests[0].tolist()}
    finally:
        sim.close(), real_sim.close()


def prepare(processes):
    objects, fits_path = objects_file(), in_folder("fits.jsonl")
    need = [n for n in REALITIES if (n, c18.C20) not in {tuple(r["key"]) for r in c18.read(fits_path)}]
    kit = b2.load_kit() if need else None
    fits = c18.run(c18.fit_new, {(n, c18.C20): (n, c18.C20, kit) for n in REALITIES}, fits_path, processes)
    robots = c18.fits_by_reality(fits)
    c18.run(prepare_pair, {(s, n): (s, e, n, asdict(robots[n][ROBOT]), pair_seed(e["object"], n)) for s, e in objects.items() for n in REALITIES},
            in_folder("pairs.jsonl"), processes)


def pairs():
    return {tuple(r["key"]): r for r in c18.read(in_folder("pairs.jsonl"))}


# --- train ------------------------------------------------------------------------------------------------------
def practice_spec(arm, guess_obj, pair=None):
    """The world an arm practises in. Only arm 7 reads the truth; arms 1 to 4 get no pair at all."""
    if arm in (WIDE, WIDE_TESTS):
        return {"kind": "wide"}
    if arm in (DEFAULT, GUESS):
        start = "defaults" if arm == DEFAULT else "part_b"
        return tp.point_spec(means(ro.starting_estimate(start, {}, guess_obj)), asdict(SAME))
    if arm == TRUE:
        return tp.point_spec(pair["true"], pair["reality"])
    spec = tp.point_spec(pair["calibrated"], pair["robot"])
    return spec if arm == POINT else {**spec, "kind": "narrow", "std": pair["std"]}


@dataclass(frozen=True)
class Job:
    arm: Arm
    scan: str
    reality: str  # "" for arms trained once per object
    seed: int
    half: bool = False

    @property
    def pushes(self):
        return PUSHES * self.arm.factor // (2 if self.half else 1)

    @property
    def path(self):
        where = self.reality.replace(" ", "") or "all"
        return in_folder("policies", f"{self.arm.name[0]}_{self.scan}_{where}_s{self.seed}{'_half' if self.half else ''}.pt")


def train_jobs():
    """Every policy, the longest first so that no core waits for one at the end."""
    jobs = [Job(arm, scan, reality, seed) for arm in ARMS for scan in OBJECTS
            for reality in (REALITIES if arm.per_reality else ("",)) for seed in SEEDS]
    jobs += [Job(arm, scan, HALF_REALITY if arm.per_reality else "", SEEDS[0], True) for arm in HALF_ARMS for scan in OBJECTS]
    return sorted(jobs, key=lambda j: -j.pushes * (1.3 if j.arm.tests else 1))


def practice_inputs(job, objects, found):
    """(shape, spec, guess for arm 4's test pushes): all a training process is given."""
    obj = with_guess(objects[job.scan])
    pair = found[job.scan, job.reality] if job.arm.per_reality else None
    return shape_only(obj), practice_spec(job.arm, obj, pair), \
        ro.starting_estimate("part_b", None, obj) if job.arm.tests else None


def train_one(work):
    job, path, (shape, spec, guess), stop_after = work
    out = tp.train(shape, spec, job.pushes, job.seed, path, guess, stop_after=stop_after)
    return {"arm": job.arm.name, "path": path, "pushes": out["pushes"], "seconds": out["seconds"],
            "test_pushes": out.get("test_pushes", 0)}


def pool(processes):
    """One policy per process: each worker does one job & ends, which also frees its memory."""
    return multiprocessing.get_context("spawn").Pool(processes, maxtasksperchild=1)


def train(processes):
    objects, found = objects_file(), pairs()
    todo = [j for j in train_jobs() if not is_done(j.path)]
    work, started = [(j, j.path, practice_inputs(j, objects, found), None) for j in todo], time.perf_counter()
    if work:
        with pool(min(processes, len(work))) as p:
            for i, r in enumerate(p.imap_unordered(train_one, work, chunksize=1)):
                print(f"  {i + 1} of {len(work)}, {time.perf_counter() - started:.0f} s: {os.path.basename(r['path'])}, "
                      f"{1e3 * r['seconds'] / r['pushes']:.2f} ms per push", flush=True)


def is_done(path):
    if not os.path.exists(path):
        return False
    import torch
    return torch.load(path, weights_only=False)["done"]


# --- score --------------------------------------------------------------------------------------------------------
class RealPair:
    """One pair's reality: the object with its true numbers, at rest, & the targets."""

    def __init__(self, entry, pair):
        self.obj, self.pair = with_guess(entry), pair
        self.sim = ScanSim(self.obj)
        self.model = self.sim.model_with(b2.scan_numbers(self.obj, pair["true"]["friction"]), Reality(**pair["reality"]))
        self.start, self.targets = np.array(pair["start"]), np.array(pair["targets"])


def score_policy(work):
    """All snapshots of one policy in one reality: [snapshots, targets] of final distances."""
    import torch
    torch.set_num_threads(1)
    job, path, reality, entry, pair = work
    real, saved = RealPair(entry, pair), torch.load(path, weights_only=False)
    tests = np.array(pair["tests"], np.float32) if job.arm.tests else None
    try:
        distances = [tp.score(tp.load_policy(w), real.sim, real.model, real.start, real.targets, pair["seed"], tests).tolist()
                     for w in saved["policies"]]
    finally:
        real.sim.close()
    return {"key": [os.path.basename(path), reality], "arm": job.arm.name, "scan": job.scan, "reality": reality,
            "seed": job.seed, "half": job.half, "distances": distances, "curve": saved["curve"],
            "pushes": saved["pushes"], "test_pushes": saved["test_pushes"], "seconds": saved["seconds"]}


def planned(sim, believed, real_sim, real, start, targets, seed, obj):
    """The planner on the policies' terms: 3 pushes, the same noisy look before each, the hand moved
    along the line until it touches, & no wish to keep the object's angle (yaw_weight 0: the
    policies have none). Its world: `sim` with the numbers `believed`. Returns final distances."""
    estimate = ro.starting_estimate("truth", believed, obj)  # "truth": take these numbers as they are
    belief, _ = make_belief(sim, Condition("mean planning"), estimate, None, None)
    config = replace(ro.planner_config(obj["size"]), n_pushes=tp.N_PUSHES, yaw_weight=0.0)
    e = tp.Episodes(real_sim, real, start, targets, np.random.default_rng([26, seed]), tp.at_rest)
    rngs = [np.random.default_rng([seed, 27, i]) for i in range(len(targets))]
    for k in range(tp.N_PUSHES):
        point, force = np.zeros((len(targets), 2)), np.ones((len(targets), 2))
        for i in np.flatnonzero(~e.lost):
            commands, _ = plan(sim, belief, seen_state(sim, e, i), targets[i], TARGET_YAW, config, rngs[i],
                               n_pushes=tp.N_PUSHES - k)
            point[i], force[i] = commands[0]
        size = np.linalg.norm(force, axis=1)
        e.shove(point, force / size[:, None], size)
    return e.distance()


def seen_state(sim, episodes, i):
    """Episode i's object as the noisy look has it: its x, y & angle, resting as it really does."""
    state = sim.seen(episodes.states[i])
    state[BOX_XY] = episodes.xy[i]
    off = float(wrap_angle(episodes.yaw[i] - yaw_of(state[BOX_QUAT]))) / 2
    w, x, y, z = state[BOX_QUAT]
    c, s = np.cos(off), np.sin(off)
    state[BOX_QUAT] = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
    return state


def score_planner(work):
    name, entry, pair = work
    real, true = RealPair(entry, pair), PLANNERS[name] == "true"
    sim = ScanSim(real.obj, reality=Reality(**pair["reality" if true else "robot"]))
    try:
        far = planned(sim, pair["true" if true else "calibrated"], real.sim, real.model, real.start, real.targets,
                      pair["seed"], real.obj)
    finally:
        sim.close(), real.sim.close()
    return {"key": [name, *pair["key"]], "arm": name, "scan": pair["key"][0], "reality": pair["key"][1], "seed": 0,
            "half": False, "distances": [far.tolist()]}


def score(processes):
    objects, found = objects_file(), pairs()
    ready = [j for j in train_jobs() if is_done(j.path)]
    c18.run(score_planner, {(n, *k): (n, objects[k[0]], p) for n in PLANNERS for k, p in found.items()},
            in_folder("planner.jsonl"), processes)
    c18.run(score_policy, {(os.path.basename(j.path), r): (j, j.path, r, objects[j.scan], found[j.scan, r]) for j in ready
                           for r in ([j.reality] if j.arm.per_reality else REALITIES)}, in_folder("scores.jsonl"), processes)


# --- report ----------------------------------------------------------------------------------------------------------
def success(distances):
    return float((np.array(distances) < SUCCESS_RADIUS).mean())


def pair_means(rows, value):
    """{arm: {pair: value averaged over seeds}}, full-budget runs only."""
    out = {}
    for r in rows:
        if not r["half"]:
            out.setdefault(r["arm"], {}).setdefault((r["scan"], r["reality"]), []).append(value(r))
    return {arm: {k: float(np.mean(v)) for k, v in by.items()} for arm, by in out.items()}


def average(by_pair):
    return float(np.mean(list(by_pair.values())))


def flatness(rows, arm):
    """Two signs that an arm still needed more practice, both in the world it practised in:
    success gained over the last fifth of the pushes, & full budget minus half budget."""
    once = {r["key"][0]: r for r in rows if r["arm"] == arm.name}  # a shared policy is scored 4 times
    full = {k: r for k, r in once.items() if not r["half"]}
    late = [r["curve"][-1]["success"] - r["curve"][round(0.8 * len(r["curve"])) - 1]["success"] for r in full.values()]
    halves = []
    for r in (r for r in once.values() if r["half"]):
        twin = full.get(r["key"][0].replace("_half", ""))
        if twin:
            halves.append(twin["curve"][-1]["success"] - r["curve"][-1]["success"])
    return float(np.mean(late)), float(np.mean(halves)) if halves else None


def gates(final, flat, cost):
    """final: {arm: success averaged over pairs}; flat: {arm name: (late gain, full minus half)};
    cost: core-hours per million practice pushes. Returns ({gate: passed}, stopped for futility)."""
    flat_ok = all(late <= GATE_FLAT and (half is None or half <= GATE_FLAT) for late, half in flat.values())
    eps = 1e-9
    return {
        "1. arm 7 within 10 points of the planner with the same true physics":
            final[TRUE.name] >= final["planner, true physics"] - GATE_PLANNER - eps,
        "2. arm 7 beats arm 1 by at least 20 points": final[TRUE.name] - final[DEFAULT.name] >= GATE_DEFAULT - eps,
        "3. learning curves are flat": flat_ok,
        "4. at most 1 core-hour per million pushes": cost <= GATE_COST,
        "5. arm 7 beats arm 3 by at least 10 points": final[TRUE.name] - final[WIDE.name] >= GATE_ROOM - eps,
    }, final[NARROW.name] < final[WIDE.name] - FUTILE - eps


def pushes_to_reach(rows, arm, level):
    """(median pushes, policies that got there, all): the first snapshot whose REAL success is at
    least `level`. The median counts a policy that never got there as infinite."""
    mine = [r for r in rows if r["arm"] == arm.name and not r["half"]]
    first = [next((p["pushes"] for p, d in zip(r["curve"], r["distances"]) if success(d) >= level), np.inf) for r in mine]
    return float(np.median(first)), int(np.isfinite(first).sum()), len(first)


def report(rows, planners):
    everything = rows + planners
    expected = sum(1 if j.arm.per_reality else len(REALITIES) for j in train_jobs())
    names = [a.name for a in ARMS] + list(PLANNERS)
    ends = {what: pair_means(everything, f) for what, f in {
        "success": lambda r: success(r["distances"][-1]),
        "lost": lambda r: float((np.array(r["distances"][-1]) >= LOST_DISTANCE).mean()),
        "mean": lambda r: 100 * float(np.mean(r["distances"][-1])),
        "median": lambda r: 100 * float(np.median(r["distances"][-1]))}.items()}
    print(f"{len(rows)} of {expected} policy scores, {len(planners)} of {len(PLANNERS) * len(OBJECTS) * len(REALITIES)} "
          "planner scores. A pilot: no difference below is a finding.\n")
    print("| trained in | within 2 cm | lost | mean, cm | median, cm | seeds apart, points |\n|---|---|---|---|---|---|")
    for n in names:
        if n not in ends["success"]:
            continue
        by_seed = {}
        for r in everything:
            if r["arm"] == n and not r["half"]:
                by_seed.setdefault((r["scan"], r["reality"]), []).append(success(r["distances"][-1]))
        apart = np.mean([max(v) - min(v) for v in by_seed.values()])
        print(f"| {n} | {average(ends['success'][n]):.0%} | {average(ends['lost'][n]):.1%} | {average(ends['mean'][n]):.1f} | "
              f"{average(ends['median'][n]):.1f} | {'-' if n in PLANNERS else f'{100 * apart:.0f}'} |")
    have = [n for n in names if n in ends["success"]]
    for title, axis, keys in (("object", 0, OBJECTS), ("reality", 1, REALITIES)):
        print(f"\nWithin 2 cm, per {title}\n\n| {title} | " + " | ".join(have) + " |\n|---|" + "---|" * len(have))
        for k in keys:
            cells = [[v for pair, v in ends["success"][n].items() if pair[axis] == k] for n in have]
            print(f"| {k} | " + " | ".join(f"{np.mean(c):.0%}" if c else "-" for c in cells) + " |")
    print("\nPractice pushes until a policy first lands that share of REAL targets within 2 cm: median, thousands "
          "(policies that got there)\n\n| trained in | " + " | ".join(f"{v:.0%}" for v in LEVELS) + " |\n|---|" + "---|" * len(LEVELS))
    learned = [a for a in ARMS if a.name in ends["success"]]
    for a in learned:
        cells = [pushes_to_reach(rows, a, v) for v in LEVELS]
        print(f"| {a.name} | " + " | ".join(f"{'never' if m == np.inf else f'{m / 1000:.0f}'} ({k} of {n})" for m, k, n in cells) + " |")
    print("\nLearning curves: within 2 cm in reality (& lost) after a share of the practice\n\n| trained in | "
          + " | ".join(f"{(i + 1) / tp.SNAPSHOTS:.0%}" for i in range(0, tp.SNAPSHOTS, 3)) + " | 100% |\n|---|" + "---|" * 8)
    for a in learned:
        curve = np.array([[[success(d), np.mean(np.array(d) >= LOST_DISTANCE)] for d in r["distances"]]
                          for r in rows if r["arm"] == a.name and not r["half"]]).mean(axis=0)
        print(f"| {a.name} | " + " | ".join(f"{curve[i][0]:.0%} ({curve[i][1]:.0%})" for i in (*range(0, len(curve), 3), -1)) + " |")
    if len(rows) < expected or len(planners) < len(PLANNERS) * len(OBJECTS) * len(REALITIES):
        return print("\nNo decision: runs are missing.")
    final, flat = {n: average(v) for n, v in ends["success"].items()}, {a.name: flatness(rows, a) for a in ARMS}
    print("\n| trained in | success gained in the last fifth, practice world | full minus half budget |\n|---|---|---|")
    for n, (late, half) in flat.items():
        print(f"| {n} | {100 * late:.1f} points | {'-' if half is None else f'{100 * half:.1f} points'} |")
    once = {r["key"][0]: r for r in rows}.values()
    cost = sum(r["seconds"] for r in once) / 3600 / (sum(r["pushes"] for r in once) / 1e6)
    passed, futile = gates(final, flat, cost)
    print(f"\nCost: {cost:.2f} core-hours per million practice pushes, {sum(r['seconds'] for r in once) / 3600:.0f} core-hours.\n")
    for gate, ok in passed.items():
        print(f"- {gate}: {'pass' if ok else 'FAIL'}")
    print(f"- futility (arm 6 trails arm 3 by over 10 points): {'STOP' if futile else 'no'}")
    print(f"\n**By the rules: {'a full run may be proposed' if all(passed.values()) and not futile else 'no full run as planned'}.**")


# --- budget --------------------------------------------------------------------------------------------------------------
def finish_time(lengths, cores):
    """When the last job ends if each free core takes the next one from the list."""
    busy = [0.0] * cores
    for t in lengths:
        heapq.heappush(busy, heapq.heappop(busy) + t)
    return max(busy)


OTHER_SECONDS = {"robot fit": 900.0, "pair": 30.0, "planner": 400.0, "snapshot": 5.0}  # one process each, generous
CHECKS = 1.02  # the learning curves' own episodes, which a short timing does not reach


def estimate(seconds_per_push, cores=CORES):
    """The pilot's cost from {arm name: measured s per practice push, everything included}."""
    jobs = train_jobs()
    lengths = [j.pushes * seconds_per_push[j.arm.name] * CHECKS for j in jobs]
    n_pairs = len(OBJECTS) * len(REALITIES)
    scores = [tp.SNAPSHOTS * OTHER_SECONDS["snapshot"]] * sum(1 if j.arm.per_reality else len(REALITIES) for j in jobs)
    steps = {"prepare": [OTHER_SECONDS["robot fit"]] * len(REALITIES), "pairs": [OTHER_SECONDS["pair"]] * n_pairs,
             "train": lengths, "planner": [OTHER_SECONDS["planner"]] * n_pairs * len(PLANNERS), "score": scores}
    hours = {k: finish_time(v, cores) / 3600 for k, v in steps.items()}
    return {"policies": len(jobs), "pushes": sum(j.pushes for j in jobs), "core_hours": sum(map(sum, steps.values())) / 3600,
            "hours": hours, "dollars": sum(hours.values()) * DOLLARS_PER_HOUR}


def budget(processes, seconds, cores):
    """Times `processes` short practice runs at once, as the real run would, on made-up pairs: no
    result is printed or kept. Arms 1, 2, 5 & 7 cost the same per push (one world)."""
    objects = objects_file()
    kinds = (WIDE, WIDE_TESTS, NARROW, TRUE)
    work = []
    for i in range(max(processes, len(kinds))):
        scan, arm = OBJECTS[(i // len(kinds)) % len(OBJECTS)], kinds[i % len(kinds)]
        middle = {"friction": 0.4, "mass": 0.3, "com_x": 0.0, "com_y": 0.0}
        made_up = {"true": middle, "calibrated": middle, "std": {"friction": 0.05, "mass": 0.05, "com_x": 0.003, "com_y": 0.003},
                   "robot": asdict(SAME), "reality": asdict(b2.ROBOT_ONLY)}
        job = Job(arm, scan, REALITIES[0] if arm.per_reality else "", 0)
        work.append((job, None, practice_inputs(job, objects, {(scan, REALITIES[0]): made_up}), seconds))
    with pool(processes) as p:
        done = p.map(train_one, work, chunksize=1)
    found = {}
    for r in done:
        found.setdefault(r["arm"], []).append(r["seconds"] / r["pushes"])
    per_push = {a: float(np.mean(v)) for a, v in found.items()}
    per_push.update({a.name: per_push[TRUE.name] for a in (DEFAULT, GUESS, POINT)})
    print("| arm | ms per practice push | core-hours per million |\n|---|---|---|")
    for a in ARMS:
        print(f"| {a.name} | {1e3 * per_push[a.name]:.2f} | {per_push[a.name] / 3.6e-3:.2f} |")
    e = estimate(per_push, cores)
    print(f"\n{e['policies']} policies, {e['pushes'] / 1e6:.0f} million pushes, {e['core_hours']:.0f} core-hours; on {cores} cores "
          + ", ".join(f"{k} {h:.2f} h" for k, h in e["hours"].items())
          + f": {sum(e['hours'].values()):.1f} h, ${e['dollars']:.2f} at ${DOLLARS_PER_HOUR} per hour "
          f"({'within' if e['dollars'] <= CAP else 'OVER'} the ${CAP:.0f} cap; start-up & copying come on top)")
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("budget", "prepare", "train", "score", "report"))
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=60, help="budget: length of each timed run")
    ap.add_argument("--cores", type=int, default=CORES, help="budget: cores of the machine that will run it")
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    if a.step == "budget":
        budget(a.processes, a.seconds, a.cores)
    elif a.step == "report":
        report(c18.read(in_folder("scores.jsonl")), c18.read(in_folder("planner.jsonl")))
    else:
        {"prepare": prepare, "train": train, "score": score}[a.step](a.processes)


if __name__ == "__main__":
    main()
