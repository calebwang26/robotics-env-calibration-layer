"""C30, step 1: is the experiment of docs/c30_rules.md possible, & what does it cost? Nothing here is a scored
run: no box of the experiment is pushed. The pushes below use C6's old YCB objects.

    uv sync --group slide
    uv run --group slide python -m payoff.bench_c30 objects       # which boxes, & how good Part B's saved guesses are
    uv run --group slide python -m payoff.bench_c30 sensitivity   # what a wrong weight, friction or center costs (4 min)
    uv run --group slide python -m payoff.bench_c30 room          # how far each arm gets after 1, 2 & 3 pushes, no training
    uv run --group slide python -m payoff.bench_c30 engines       # do MuJoCo & Drake agree on the same shoves? (1 min)
    uv run --group slide python -m payoff.bench_c30 speed         # milliseconds per shove, one core
    uv run --group slide python -m payoff.bench_c30 cost          # hours & dollars, from the speeds measured

Needs local, uncommitted data: data/b8 & data/b36 (saved guesses), data/idpp_friction, data/payoff/part_b_ycb.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from estimates import ObjectEstimate, ParamEstimate
from eval.answer_keys import friction as fk
from payoff import real_objects as ro
from payoff.calibrate import NOISE_XY, NOISE_YAW, MapCalibrator, Pushes, box_paths, observe, path_loss
from payoff.env import BOX_QUAT, BOX_XY, LOST_DISTANCE, Simulator, initial_state, pusher_start, yaw_of
from payoff.median import lognormal_median
from payoff.metrics import SUCCESS_RADIUS
from payoff.planner import Belief, G, plan
from physest.datasets import idpp

LIST = os.path.join("docs", "c30_objects.csv")
DEFAULT = {"mass": 0.45, "friction": 0.327, "com_x": 0.0, "com_y": 0.0}   # medians: C3's mass, Part B's friction
COM_STD, COM_LIMIT = ro.COM_STD, ro.COM_LIMIT                              # B23's spread, share of the side


# --- the objects ----------------------------------------------------------------------------------------
# The first of these words in the vision model's saved description says what kind of package it is.
KIND = re.compile(r"\b(box|carton|boxed|book|notebook|hardcover|paperback|case|bag|pouch|sachet|bottle|tube|jar|can|envelope|"
                  r"blister|canister|tub|mailer|roll|packet|polybag|clamshell|hang)\b")
BOXES = ("box", "carton", "boxed")
MIN_HEIGHT, MIN_MASS = 0.015, 0.05   # m, kg: a thinner or lighter box hardly loads the 100 g pusher
PILOT, SPLIT_SEED = 8, 30


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def saved_descriptions(folder=os.path.join("data", "b8", "api_cache", "b8_A0")):
    """{(sides as asked, kg answered): the vision model's words on parts & materials}, from B8's saved answers."""
    out = {}
    for path in glob.glob(os.path.join(folder, "*.json")):
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        try:
            answer = json.loads("".join(b.get("text", "") for b in record["response"]["content"]))
        except (ValueError, KeyError):
            continue   # cut off; asked again with a longer limit
        sides = re.search(r"box is ([\d.]+) x ([\d.]+) x ([\d.]+) cm", json.dumps(record["inputs"])).groups()
        out[sides, answer["mass_kg"]] = answer["parts_and_materials"]
    return out


def boxes():
    """B8's shop products that are boxes, with listed weight & Part B's saved guess (median & log std), in the
    order the experiment takes them: the first PILOT are the pilot's."""
    with open(os.path.join("data", "b8", "stow_labels.json"), encoding="utf-8") as f:
        sides = {o["id"]: o["dims"] for o in json.load(f)}
    words, out = saved_descriptions(), []
    for r in lines(os.path.join("data", "b8", "results.jsonl")):
        if r["set"] != "stow":
            continue
        d = sides[r["id"]]
        text = words.get((tuple(f"{100 * x:.1f}" for x in d), r["guess"]["A"][0][0]), "")
        kind = KIND.search(text.lower())
        size = tuple(sorted(d, reverse=True))
        if kind and kind.group(1) in BOXES and size[2] >= MIN_HEIGHT and r["true"] >= MIN_MASS:
            guess, low, high = r["combined"]["A"][0]
            out.append({"id": r["id"], "size": size, "mass": r["true"], "guess": guess,
                        "log_std": math.log(high / low) / 2})
    out.sort(key=lambda o: o["id"])
    return [out[i] for i in np.random.default_rng(SPLIT_SEED).permutation(len(out))]


def friction_pairs():
    """IDPP's 28 object & surface pairs, by measured kinetic friction (spring scale): [{"pair", "true", "guess", "log_std"}].
    guess (median) & log_std: the material table's answer when it is told the materials of both sides, as
    eval/answer_keys/friction_mapping.csv names them. A side the table has no entry for is left out; if both
    are missing it gives its wide default. Nothing is corrected, though the answers are too high on average."""
    mapping, out = fk.load_mapping(), []
    for (thing, surface), mu in idpp.pairs(idpp.load(os.path.join("data", "idpp_friction"))).items():
        found = fk.score_one(fk.Measurement("idpp", thing, surface, mu, "kinetic"), mapping)
        said = found.case or found.baseline
        out.append({"pair": f"{thing} on {surface}", "true": mu, "guess": lognormal_median(said.mean, said.std),
                    "log_std": math.sqrt(math.log1p((said.std / said.mean) ** 2)), "mean": said.mean})
    return sorted(out, key=lambda p: (p["true"], p["pair"]))


def measured_friction():
    return [p["true"] for p in friction_pairs()]


def objects():
    found = boxes()
    with open(LIST, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["order", "part", "id"])
        out.writerows([i, "pilot" if i < PILOT else "full", o["id"]] for i, o in enumerate(found))
    true = np.log([o["mass"] for o in found])
    volume = np.log([math.prod(o["size"]) for o in found])
    std = np.array([o["log_std"] for o in found])
    print(f"{len(found)} boxes; weight {math.exp(true.min()):.2f} to {math.exp(true.max()):.2f} kg, median {math.exp(np.median(true)):.2f}")
    print("| what the weight is taken to be | mean abs log error | median factor off | within 1.5x |\n|---|---|---|---|")
    typical = volume + np.median(true - volume)
    for name, said in (("Part B's saved guess", np.log([o["guess"] for o in found])),
                       ("one default, 0.45 kg", np.full(len(found), math.log(DEFAULT["mass"]))),
                       ("size x one density (these boxes' own median)", typical)):
        off = np.abs(said - true)
        print(f"| {name} | {off.mean():.3f} | {math.exp(np.median(off)):.2f} | {(off < math.log(1.5)).mean():.0%} |")
    off = np.log([o["guess"] for o in found]) - true
    print(f"Part B: bias {off.mean():+.2f} (log), stated log std {np.median(std):.2f} (median), truth inside it {(np.abs(off) < std).mean():.0%}")
    pairs = friction_pairs()
    mu, table = np.log([p["true"] for p in pairs]), np.log([p["guess"] for p in pairs])
    print(f"friction: {len(pairs)} measured pairs, {math.exp(mu.min()):.3f} to {math.exp(mu.max()):.3f}, median {math.exp(np.median(mu)):.3f}")
    print("| friction guess | mean abs log error | too high by |\n|---|---|---|")
    for name, said in (("table, materials known, its mean", np.log([p["mean"] for p in pairs])), ("the same, its median (what practice uses)", table),
                       ("default, mean 0.38", np.full(len(mu), math.log(0.38))), ("default, median 0.327", np.full(len(mu), math.log(DEFAULT["friction"])))):
        print(f"| {name} | {np.abs(said - mu).mean():.2f} | {math.exp((said - mu).mean()):.2f}x |")


# --- what each wrong number costs ---------------------------------------------------------------------------
DEV = ("003_cracker_box", "004_sugar_box", "008_pudding_box", "009_gelatin_box", "010_potted_meat_can", "021_bleach_cleanser",
       "076_timer", "077_rubiks_cube", "038_padlock", "007_tuna_fish_can")


def draw(obj, seed, frictions):
    """The dev box's true numbers & a target. Friction: one of IDPP's measured values."""
    rng = np.random.default_rng([30, seed])
    com = np.clip(COM_STD * rng.standard_normal(2), -COM_LIMIT, COM_LIMIT) * obj["size"][:2]
    true = {"friction": float(rng.choice(frictions)), "mass": obj["mass_kg"], "com_x": float(com[0]), "com_y": float(com[1])}
    far, way = rng.uniform(*ro.TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
    return true, far * np.array([math.cos(way), math.sin(way)])


def beliefs(true, off, sign):
    """{row: what the planner believes}. off: a real Part B weight guess / truth, from a product of another set."""
    centre = {"com_x": 0.0, "com_y": 0.0}
    k = 1.5 ** sign
    return {"truth": true,
            "weight x or / 1.5": {**true, "mass": true["mass"] * k},
            "friction x or / 1.5": {**true, "friction": true["friction"] * k},
            "center of mass x 1.5": {**true, "com_x": 1.5 * true["com_x"], "com_y": 1.5 * true["com_y"]},
            "center of mass assumed in the middle": {**true, **centre},
            "weight as Part B's real misses": {**true, "mass": true["mass"] * off},
            "friction as Part B's default": {**true, "friction": DEFAULT["friction"]},
            "all three as Part B": {"mass": true["mass"] * off, "friction": DEFAULT["friction"], **centre},
            "one default for all": DEFAULT}


CLOSED = ("truth", "weight x or / 1.5", "friction x or / 1.5", "all three as Part B")


def land(sim, real, believed, target, seed, n_pushes):
    """Distance from the target after n pushes, each planned anew from where the box is."""
    model = sim.model_with(believed)
    belief = Belief(model, (model,), believed["mass"] * G, believed["friction"])
    config = replace(ro.planner_config(sim.size), n_pushes=n_pushes, yaw_weight=0.0)
    state, rng = initial_state(real), np.random.default_rng([31, seed])
    for k in range(n_pushes):
        (point, force), *_ = plan(sim, belief, state, target, 0.0, config, rng, n_pushes=n_pushes - k)[0]
        state = sim.push(real, state[None], point[None], force[None])[0]
        if not np.isfinite(state).all():
            return LOST_DISTANCE
        state[10:] = 0.0
    return min(LOST_DISTANCE, float(np.linalg.norm(state[BOX_XY] - target)))


def dev_object(job):
    scan, draws, closed_draws = job
    obj, = ro.load_objects([scan])
    frictions = measured_friction()
    misses = [r["size_new"][0] / r["true"] for r in lines(os.path.join("data", "b36", "results.jsonl")) if r["set"] == "arc"]
    sim, out = Simulator(1, obj["size"]), []
    for i in range(draws):
        seed = 100 * obj["id"] + i
        true, target = draw(obj, seed, frictions)
        real = sim.model_with(true)
        rows = beliefs(true, misses[seed % len(misses)], 1 if i % 2 else -1)
        out.append({("1 push", n): land(sim, real, b, target, seed, 1) for n, b in rows.items()})
        if i < closed_draws:
            out[-1].update({("3 pushes", n): land(sim, real, rows[n], target, seed, 3) for n in CLOSED})
    sim.close()
    return out


def sensitivity(pool, draws=8, closed_draws=2):
    episodes = [e for part in pool.map(dev_object, [(s, draws, closed_draws) for s in DEV]) for e in part]
    print("| pushes | the planner is wrong about | median miss, cm | mean, cm | within 2 cm | within 5 cm |\n|---|---|---|---|---|---|")
    for key in dict.fromkeys(k for e in episodes for k in e):
        d = np.array([e[key] for e in episodes if key in e])
        print(f"| {key[0]} ({len(d)}) | {key[1]} | {100 * np.median(d):.1f} | {100 * d.mean():.1f} | {(d < SUCCESS_RADIUS).mean():.0%} | {(d < 0.05).mean():.0%} |")


# --- room: how far can each arm get, without training? ----------------------------------------------------------
# A stand-in for a trained policy that uses its earlier pushes well: before each push it keeps those of its arm's
# worlds that explain what the earlier pushes did, & takes the push that does best over them on average.
FRICTION_LOG_STD = 0.55              # Part B's default, as a lognormal (mean 0.38, std 0.224)
FLAT = (0.03, 3.0)                   # kg: one range for all objects
DENSITY = (313.0, 0.92)              # kg/m^3 of the bounding box & log std: B36's 88 products, not the test's boxes
WORLDS, KEEP, LOOK = 384, 8, 0.01    # worlds drawn, worlds planned in, m by which an outcome may be off
ARMS = ("2 randomized", "2b randomized, knows the size", "3 search only", "4 randomized + test pushes", "5 calibrated", "6 true numbers")
TEST_FORCES = (1.0, 2.0, 4.0, 8.0, 16.0)   # N; the same five test pushes for every box, 72 degrees apart
NARROW = 0.10                        # arm 5's spread around its fit, log scale; center of mass: 2% of the side


def cloud(mass, mass_std, friction, friction_std, com, com_std, sides, rng):
    z, limit = rng.standard_normal((WORLDS, 4)), COM_LIMIT * np.array(sides)
    middle = np.clip(com + com_std * z[:, 2:] * sides, -limit, limit)
    rows = np.c_[np.clip(friction * np.exp(friction_std * z[:, 0]), 0.08, 1.2), np.clip(mass * np.exp(mass_std * z[:, 1]), 0.01, 5), middle]
    return [dict(zip(("friction", "mass", "com_x", "com_y"), map(float, row))) for row in rows]


def prior(arm, size, guess, log_std, pair, rng):
    """The worlds an arm knows before any push (arms 2, 2b, 3 & 4)."""
    known = {"3": (guess, log_std, pair["guess"], pair["log_std"])}.get(
        arm[0], (math.prod(size) * DENSITY[0], DENSITY[1], DEFAULT["friction"], FRICTION_LOG_STD))
    worlds = cloud(*known, 0.0, COM_STD, size[:2], rng)
    if arm[:2] in ("2 ", "4 "):
        for w, kg in zip(worlds, np.exp(rng.uniform(*np.log(FLAT), WORLDS))):
            w["mass"] = float(kg)
    return worlds


class Reality:
    """The box with its true numbers, in either engine. Pushes start & end at rest."""

    def __init__(self, engine, sim, true):
        self.engine, self.sim, self.model = engine, sim, sim.model_with(true)
        if engine == "Drake":
            from payoff.shove_drake import DrakeShove
            self.world = DrakeShove(sim.size, true)

    def state(self, pose=(0.0, 0.0, 0.0)):
        return initial_state(self.model, pose[:2], pose[2])

    def push(self, state, point, force):
        if self.engine == "Drake":
            x, y, turn, tilt = self.world.push((*state[BOX_XY], float(yaw_of(state[BOX_QUAT]))), point, force, settle=True)
            return self.state((x, y, turn)) if tilt < 0.5 else np.full_like(state, np.nan)
        end = self.sim.push(self.model, state[None], point[None], force[None])[0]
        end[10:] = 0.0
        return end

    def film(self, pushes, rng):
        """What the camera sees of the test pushes, as payoff.calibrate.observe records them."""
        if self.engine != "Drake":
            return observe(self.sim, self.model, pushes, rng)
        path = np.array([self.world.push((0, 0, 0), p, f, film=0.04) for p, f in zip(pushes.pusher_xy, pushes.force_xy)])[..., :3]
        seen = np.logical_and.accumulate(np.linalg.norm(path[..., :2], axis=-1) < LOST_DISTANCE, axis=1)
        return replace(pushes, seen=np.where(seen[..., None], path + rng.standard_normal(path.shape) * [NOISE_XY, NOISE_XY, NOISE_YAW], np.nan))


def test_pushes(sim):
    way = 0.4 + 2 * math.pi / 5 * np.arange(5)
    along = np.stack([np.cos(way), np.sin(way)], 1)
    off = np.array([0.15, -0.15, 0.1, -0.1, 0.15]) * math.sqrt(sim.size[0] * sim.size[1])
    start = np.tile(initial_state(sim.base), (5, 1))
    return Pushes(pusher_start(start, along, off, sim.size), np.array(TEST_FORCES)[:, None] * along)


def fitted(sim, film, seed):
    """Arm 5's fit (payoff/calibrate.py, MAP), from arm 4's ranges: it knows nothing arm 4 doesn't."""
    as_std = lambda s: math.sqrt(math.expm1(s * s))  # noqa: E731  a log std as a share of the median
    kg = math.sqrt(FLAT[0] * FLAT[1])
    said = {"mass": (kg, kg * as_std(math.log(FLAT[1] / FLAT[0]) / math.sqrt(12)), "kg"),
            "friction": (DEFAULT["friction"], DEFAULT["friction"] * as_std(FRICTION_LOG_STD), "dimensionless"),
            "com_x": (0.0, COM_STD * sim.size[0], "m"), "com_y": (0.0, COM_STD * sim.size[1], "m")}
    start = ObjectEstimate(id="box", dimensions_m=sim.size, params={n: ParamEstimate(m, s, u, "default") for n, (m, s, u) in said.items()})
    found = MapCalibrator(sim, 300, seed)(start, film).params
    return {n: p.mean for n, p in found.items()}


def play_arm(reality, arm, guess, log_std, pair, true, target, film, seed):
    """Distance after each of 3 pushes."""
    sim, rng = reality.sim, np.random.default_rng([33, seed])
    config = replace(ro.planner_config(sim.size), n_pushes=1, yaw_weight=0.0, population=32, iterations=3)
    if arm[0] == "6":
        worlds = [true]
    elif arm[0] == "5":
        f = fitted(sim, film, seed)
        worlds = cloud(f["mass"], NARROW, f["friction"], NARROW, np.array([f["com_x"], f["com_y"]]), 0.02, sim.size[:2], rng)
    else:
        worlds = prior(arm, sim.size, guess, log_std, pair, rng)
    n, models = len(worlds), [sim.model_with(w) for w in worlds]
    # How badly each world explains what was seen; the film counts like one look per push.
    loss = path_loss_sum(box_paths(sim, models, film), film.seen) if arm[0] == "4" else np.zeros(n)
    state, out = reality.state(), []
    for _ in range(3):
        chance = np.exp(-(loss - loss.min()))
        keep = rng.choice(n, KEEP, p=chance / chance.sum()) if n > 1 else [0]
        chosen = [worlds[i] for i in keep]
        middle = {k: float(np.exp(np.mean(np.log([w[k] for w in chosen])))) for k in ("mass", "friction")}
        belief = Belief(models[keep[0]], tuple(models[i] for i in keep), middle["mass"] * G, middle["friction"])
        (point, force), = plan(sim, belief, state, target, 0.0, config, rng, n_pushes=1)[0]
        end = reality.push(state, point, force)
        far = float(np.linalg.norm(end[BOX_XY] - target))
        out.append(far if far < LOST_DISTANCE else LOST_DISTANCE)   # NaN counts as lost
        if out[-1] >= LOST_DISTANCE:
            return out + [LOST_DISTANCE] * (3 - len(out))
        if n > 1 and len(out) < 3:
            many = lambda x: np.tile(x, (n, 1))  # noqa: E731
            loss = loss + path_loss_sum(pose(sim.push(models, many(state), many(point), many(force)))[:, None, None], pose(end[None])[None])
        state = end
    return out


def pose(states):
    return np.c_[states[:, BOX_XY], yaw_of(states[:, BOX_QUAT])]


def path_loss_sum(paths, seen):
    """[worlds]: squared miss of each push, averaged over its frames, in units of LOOK."""
    return sum(path_loss(paths[:, k:k + 1], seen[k:k + 1]) for k in range(len(seen)) if np.isfinite(seen[k]).any()) / (2 * LOOK ** 2)


ROOM = os.path.join("data", "c30_room")   # one file per object & engine, so a stopped check goes on


def room_object(job):
    engine, scan, draws = job
    path = os.path.join(ROOM, f"{engine}_{scan}.json")
    if not os.path.exists(path):
        obj, = ro.load_objects([scan])
        pairs, sim, out = friction_pairs(), Simulator(1, obj["size"]), []
        misses = [r for r in lines(os.path.join("data", "b36", "results.jsonl")) if r["set"] == "arc"]
        for i in range(draws):
            seed = 100 * obj["id"] + 50 + i
            pair = pairs[seed % len(pairs)]
            true, target = draw(obj, seed, [pair["true"]])
            miss = misses[seed % len(misses)]
            guess, log_std = true["mass"] * miss["size_new"][0] / miss["true"], math.log(miss["size_new"][2] / miss["size_new"][1]) / 2
            reality = Reality(engine, sim, true)
            film = reality.film(test_pushes(sim), np.random.default_rng([34, seed]))
            out.append([play_arm(reality, a, guess, log_std, pair, true, target, film, seed) for a in ARMS])
        sim.close()
        os.makedirs(ROOM, exist_ok=True)
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f)
        os.replace(path + ".part", path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


CEILING, AHEAD = 0.60, 0.25   # the rule for the number of pushes (docs/c30_rules.md, "Changed"), applied in Drake


def room(pool, draws=6):
    jobs = [(e, s, draws) for e in ("Drake", "MuJoCo") for s in DEV]
    parts = list(pool.map(room_object, jobs))
    pick = np.random.default_rng(0).integers(0, len(DEV), (4000, len(DEV)))
    for engine in ("Drake", "MuJoCo"):
        d = np.array([p for p, j in zip(parts, jobs) if j[0] == engine])   # [objects, episodes, arms, pushes]
        hit = (d < SUCCESS_RADIUS).mean(1)                                  # [objects, arms, pushes]

        def cell(x):   # [objects] -> points with a 95% interval, objects drawn anew
            return "{:.0f} [{:.0f}, {:.0f}]".format(100 * x.mean(), *np.percentile(100 * x[pick].mean(1), [2.5, 97.5]))
        print(f"\n{engine}, {d.shape[0] * d.shape[1]} episodes, % within 2 cm\n| arm | 1 push | 2 pushes | 3 pushes | median miss after 1, 2, 3, cm |\n|---|---|---|---|---|")
        for i, arm in enumerate(ARMS):
            print(f"| {arm} | " + " | ".join(cell(hit[:, i, k]) for k in range(3)) + " | " + ", ".join(f"{100 * np.median(d[:, :, i, k]):.1f}" for k in range(3)) + " |")
        for a, b in ((5, 0), (2, 0), (2, 1), (4, 3)):
            print(f"| {ARMS[a]} minus {ARMS[b]} | " + " | ".join(cell(hit[:, a, k] - hit[:, b, k]) for k in range(3)) + " | |")
        best = hit.mean(0)
        good = [k + 1 for k in range(3) if best[5, k] >= CEILING and best[5, k] - best[0, k] >= AHEAD]
        print(f"pushes that pass the rule in {engine}: {good or 'none'}")


# --- the two engines ------------------------------------------------------------------------------------------
def random_shoves(size, true, n, rng):
    """Shoves sized to the box's true numbers, up to a quarter of the footprint off-center (as calibration's)."""
    way, off = rng.uniform(-math.pi, math.pi, n), rng.uniform(-0.25, 0.25, n) * math.sqrt(size[0] * size[1])
    along = np.stack([np.cos(way), np.sin(way)], 1)
    force = true["mass"] * G * true["friction"] + (true["mass"] + 0.1) * G * rng.uniform(0.1, 0.6, n)
    return along, off, force[:, None] * along


def engine_pair(job):
    from payoff.shove_drake import DrakeShove
    scan, n = job
    obj, = ro.load_objects([scan])
    rng, size = np.random.default_rng([32, obj["id"]]), obj["size"]
    true, _ = draw(obj, 100 * obj["id"], measured_friction())
    sim = Simulator(1, size)
    start = np.tile(initial_state(sim.model_with(true)), (n, 1))
    along, off, force = random_shoves(size, true, n, rng)
    point = pusher_start(start, along, off, size)
    drake = DrakeShove(size, true)
    there = np.array([drake.push((0, 0, 0), p, f) for p, f in zip(point, force)])
    out = {}
    for wrong in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4):
        end = sim.push(sim.model_with({**true, "friction": true["friction"] * wrong}), start, point, force)
        out[wrong] = np.linalg.norm(end[:, BOX_XY] - there[:, :2], axis=1).tolist()
    turned = np.abs(there[:, 2] - yaw_of(sim.push(sim.model_with(true), start, point, force)[:, BOX_QUAT]))
    sim.close()
    return out, np.linalg.norm(there[:, :2], axis=1).tolist(), turned.tolist()


def engines(pool, n=20):
    parts = list(pool.map(engine_pair, [(s, n) for s in DEV]))
    moved = np.concatenate([p[1] for p in parts])
    print(f"{len(moved)} shoves; Drake moves the box {100 * np.median(moved):.1f} cm in the median")
    print("| MuJoCo's friction / Drake's | apart, median cm | 90% under | over 10 cm |\n|---|---|---|---|")
    for wrong in parts[0][0]:
        d = np.concatenate([p[0][wrong] for p in parts])
        print(f"| {wrong} | {100 * np.median(d):.1f} | {100 * np.percentile(d, 90):.1f} | {(d > 0.1).mean():.0%} |")


# --- cost -----------------------------------------------------------------------------------------------------
# ms per practice push & core, learning included: C24's own training on a c8g.16xlarge with 64 processes, by kind of
# arm (its scans are not lighter than boxes). Drake: `speed` on the Mac, times 1.5 for a slower, full machine.
MS = {"one world": 1.6, "many worlds": 1.75, "many worlds + test pushes": 2.05}
B, LONG = 250_000, 1_000_000         # practice pushes: arms with one or nearly one world; arms with many
PLAN = [("1 uncalibrated", "one world", B), ("2 randomized", "many worlds", LONG), ("3 search only", "many worlds", LONG),
        ("4 randomized + test pushes", "many worlds + test pushes", LONG), ("5 calibrated", "one world", B),
        ("6 ceiling", "one world", B), ("2b randomized, knows the size", "many worlds", LONG)]
STARTS, TARGETS, CORES, DOLLARS = 1_000_000, 100, 64, 2.55


def speed():
    from payoff.shove_drake import DrakeShove
    true = {"friction": 0.2, "mass": 0.41, "com_x": 0.01, "com_y": 0.0}
    size, n = (0.21, 0.158, 0.06), 40
    sim, rng = Simulator(1, size), np.random.default_rng(0)
    model = sim.model_with(true)
    start = np.tile(initial_state(model), (n, 1))
    along, off, force = random_shoves(size, true, n, rng)
    point = pusher_start(start, along, off, size)
    clock = time.perf_counter()
    for _ in range(5):
        sim.push(model, start, point, force)
    print(f"MuJoCo {1e3 * (time.perf_counter() - clock) / n / 5:.2f} ms per shove")
    drake, clock = DrakeShove(size, true), time.perf_counter()
    for p, f in zip(point, force):
        drake.push((0, 0, 0), p, f, settle=True)
    print(f"Drake {1e3 * (time.perf_counter() - clock) / n:.0f} ms per shove, waiting for rest")


def cost(pushes, drake_ms=140.0):
    """pushes: per episode. Practice is counted in pushes & every test goes on to 3, so it hardly matters here."""
    print("| | boxes x seeds | trainings | core-hours | hours | dollars |\n|---|---|---|---|---|---|")
    total = 0.0
    for name, n, seeds, check in (("pilot", 8, 3, 500), ("full", 64, 3, 100)):
        extra = pushes * (6 * 100 + 4 * check)                    # the points of a learning curve
        one = lambda kind, amount: MS[kind] * (amount + extra)  # noqa: E731
        practice = n * seeds * sum(one(kind, amount) for _, kind, amount in PLAN) + seeds * one("many worlds", STARTS)
        jobs, scores = n * seeds * len(PLAN), n * seeds * (len(PLAN) + 1)
        if name == "pilot":   # weight 1.5x off, the control box, & arm 4 with another box's test pushes
            practice += n * seeds * one("one world", B) + seeds * (one("one world", B) + one("many worlds", LONG))
            jobs, scores = jobs + n * seeds + 2 * seeds, scores + 2 * n * seeds
        core_hours = (practice + scores * TARGETS * 3 * (drake_ms + 1.6)) / 3.6e6
        # A starting policy, then the last training, leave cores idle; 0.4 h for setup, tests & speed check, once.
        hours = core_hours / CORES + (MS["many worlds + test pushes"] * LONG + MS["many worlds"] * STARTS) / 3.6e6 + 0.4 * (name == "pilot")
        total += hours * DOLLARS
        print(f"| {name} | {n} x {seeds} | {jobs} | {core_hours:.0f} | {hours:.1f} | {hours * DOLLARS:.2f} |")
    print(f"together ${total:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("objects", "sensitivity", "room", "engines", "speed", "cost"))
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--pushes", type=int, default=2, help="per episode, for `cost`")
    a = ap.parse_args()
    if a.what == "cost":
        return cost(a.pushes)
    if a.what in ("objects", "speed"):
        return {"objects": objects, "speed": speed}[a.what]()
    began = time.perf_counter()
    with ProcessPoolExecutor(a.processes) as pool:
        {"sensitivity": sensitivity, "room": room, "engines": engines}[a.what](pool)
    print(f"{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
