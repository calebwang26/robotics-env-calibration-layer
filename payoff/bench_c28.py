"""Is "shove & slide" a fair test of the calibration layer? (tracker C28, rules: docs/c28_rules.md)

The pushers are in payoff/shove.py. Here: the boxes & targets, what each row believes, the search
for a shove, the two rows that see test shoves, & the rules' verdicts.

    uv run python -m payoff.bench_c28 --dev --processes 16     # 10 boxes that are never scored
    uv run python -m payoff.bench_c28 --processes 20           # THE scored run, once
    uv run python -m payoff.bench_c28 --extend --processes 20  # the one extension, if rule 2 asks
    uv run python -m payoff.bench_c28 --report [--dev]         # the tables, no new runs

One job is one box with one pusher. Finished jobs are appended to a file under data/c28, so the
same command picks up a stopped run.
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from estimates import ObjectEstimate, ParamEstimate
from payoff import posterior as po
from payoff import shove as sh
from payoff.active import error_std
from payoff.calibrate import (LOST_DISTANCE, NAMES, NOISE_XY, NOISE_YAW, UNITS, MapCalibrator,
                              path_residuals)
from payoff.metrics import bootstrap_ci
from payoff.planner import wrap_angle

FOLDER = os.path.join("data", "c28")
SEED = 28
BOXES, DEV, EXTENSION = range(100), range(1000, 1010), range(100, 200)
TARGETS = 4
CANDIDATES = ("arm", "spring")

# the rules' numbers
NEAR, TURNED = 0.02, math.radians(15)
LOOK = np.array([0.002, 0.002, math.radians(1)])      # sd of a look at the box
SHOVE_NOISE = np.array([0.03, math.radians(1), 0.001])  # sd of strength (share), angle, offset (m)
OFF, CLOSE, CLOSE_CENTER = 1.5, 1.1, 0.05
SPREAD, SPREAD_CENTER, WORLDS = 0.4, 0.14, 16
TESTS, SETS = 5, 500
WIDEN = 8.0             # C22's factor on the film's errors (3 there), set anew by `coverage`; both rows with tests
SIGNS = ((1, 1), (-1, -1), (1, -1), (-1, 1))          # mass & friction: up or down, by target
POPULATION, ROUNDS, ELITE = 64, 4, 8                  # C3's search
N_BOOT = 4000

# Where shoves may point & start (not in the rules, fixed before the scored run). The arm sits at
# x = -0.25 m; its hand passes in front of it, so shoves go along +y, turned at most this far
# towards (first) or away from the arm. The same for every pusher.
FAN = (math.radians(75), math.radians(130))
OFFSET = 0.03                                          # m, drawn offsets; the search may use OFFSET_MAX
OFFSET_MAX = 0.035
TURN_MAX = 1.0                                         # rad from the line box -> target

BLIND = ("truth", "mass wrong", "friction wrong", "center wrong", "all wrong", "all close", "randomized")
WITH_TESTS = ("fitted", "randomized + tests")
TWICE = ("truth", "all wrong", "all close", "randomized")   # also played with two shoves


def rows_of(kind):
    return BLIND + (WITH_TESTS if kind in CANDIDATES else ())


def rng_of(box, *what):
    """A random stream for one purpose, the same whatever else is run."""
    return np.random.default_rng([SEED, box, *what])


# --- boxes, targets ----------------------------------------------------------------------------------

def draw_box(box):
    """(size, true numbers) of a box, by the rules' table."""
    rng = rng_of(box, 0)
    while True:
        size = np.array([*rng.uniform(0.08, 0.14, 2), rng.uniform(0.04, 0.06)])
        mass = math.exp(rng.uniform(math.log(0.05), math.log(0.4)))
        friction = rng.uniform(0.15, 0.45)
        center = rng.uniform(-0.25, 0.25, 2)
        if np.abs(center).max() >= 0.10 and mass * friction * sh.G <= 1.0:
            return size, dict(zip(NAMES, (friction, mass, *(center * size[:2]))))


def random_shoves(kind, size, n, rng):
    """n random (start pose [n, 3], angle, offset, strength)."""
    pose = np.column_stack([np.zeros((n, 2)), rng.uniform(-np.pi, np.pi, n)])
    low, high = sh.STRENGTH[kind]
    return (pose, rng.uniform(*FAN, n), rng.uniform(-OFFSET, OFFSET, n),
            np.exp(rng.uniform(math.log(low), math.log(high), n)))


def draw_targets(sim, true, box, n=TARGETS, batch=64, most=40):
    """n of {start, target, shove}, each reached by a shove with the true numbers & no noise."""
    rng, model, out = rng_of(box, 1, sh.KINDS.index(sim.kind)), sim.model_with(true), []
    tried = 0
    for _ in range(most):
        pose, angle, offset, strength = random_shoves(sim.kind, sim.size, batch, rng)
        cmd = np.concatenate([sh.command(pose[i], angle[i:i + 1], offset[i:i + 1], strength[i:i + 1],
                                         sim.size) for i in range(batch)])
        states, _ = sim.run(model, pose, cmd)
        end, fine = sim.ends(states, cmd)
        moved = np.linalg.norm(end[:, :2], axis=1)
        # The whole turn, not its remainder: a box that spun once is not one that did not turn.
        with np.errstate(invalid="ignore"):
            yaw = np.unwrap(sim.poses_of(states, cmd)[..., 2], axis=1)
        turned = np.abs(yaw[:, -1] - yaw[:, 0])
        good = fine & (moved >= 0.10) & (moved <= 0.22) & (turned <= math.radians(45))
        if sim.kind != "path":
            at = sim.let_go(states, cmd)
            with_hand = np.linalg.norm(sim.poses_of(states, cmd)[np.arange(batch), at, :2], axis=1)
            good &= (at >= 0) & (moved - with_hand >= moved / 2)
        for i in np.flatnonzero(good):
            tried_here = tried + i + 1
            out.append({"start": pose[i], "target": end[i], "tried": int(tried_here),
                        "shove": (angle[i], offset[i], strength[i])})
            if len(out) == n:
                return out
        tried += batch
    raise RuntimeError(f"no {n} targets for box {box} with {sim.kind}")


# --- what is scored & what the planner aims for ---------------------------------------------------

def misses(pose, target):
    distance = np.linalg.norm(pose[..., :2] - target[:2], axis=-1)
    return distance, np.abs(wrap_angle(pose[..., 2] - target[2]))


def succeeded(pose, fine, target):
    distance, angle = misses(pose, target)
    return fine & (distance < NEAR) & (angle < TURNED)


def aim(pose, fine, target):
    """The planner's cost: the success rule made smooth. A lost box counts as 1 m off."""
    distance, angle = misses(pose, target)
    with np.errstate(invalid="ignore"):
        worst = np.maximum(distance / NEAR, angle / TURNED)
        lost = ~np.isfinite(worst) | (distance > LOST_DISTANCE)
    worst = np.where(lost, LOST_DISTANCE / NEAR, worst)
    return np.log1p(np.where(fine, worst, np.maximum(worst, LOST_DISTANCE / NEAR)))


# --- the search for a shove -------------------------------------------------------------------------

def plan(sim, models, seen, target, rng, population=POPULATION, fan=True):
    """The shove (angle, offset, strength) with the lowest mean aim over `models`, by C3's search,
    & that aim. `fan`: keep to the directions the targets are drawn from, with 15 degrees to
    spare; a second shove may go anywhere."""
    low, high = np.log(sh.STRENGTH[sim.kind])
    to = target[:2] - seen[:2]
    ahead = math.atan2(to[1], to[0])
    start = np.array([[0.0, 0.3, -TURN_MAX, TURN_MAX], [0.0, 0.015, -OFFSET_MAX, OFFSET_MAX],
                      [(low + high) / 2, (high - low) / 4, low, high]])
    if fan:
        spare = math.radians(15)
        start[0, 2:] = np.clip(start[0, 2:], FAN[0] - spare - ahead, FAN[1] + spare - ahead)
    mean, spread, floor = start[:, 0], start[:, 1], 0.05 * start[:, 1]
    elite = population * ELITE // POPULATION
    best = (np.inf, None)
    for _ in range(ROUNDS):
        x = np.clip(mean + spread * rng.standard_normal((population, 3)), start[:, 2], start[:, 3])
        x[0] = np.clip(mean, start[:, 2], start[:, 3])
        shoves = np.column_stack([ahead + x[:, 0], x[:, 1], np.exp(x[:, 2])])
        cmd = sh.command(seen, *shoves.T, sim.size)
        cost = np.zeros(population)
        for model in models:
            cost += aim(*sim.shove(model, seen, cmd), target)
        order = np.argsort(cost, kind="stable")
        if cost[order[0]] < best[0]:
            best = cost[order[0]], shoves[order[0]]
        chosen = x[order[:elite]]
        mean, spread = chosen.mean(axis=0), np.maximum(chosen.std(axis=0), floor)
    return best[1], best[0] / len(models)


def disturbed(shove, z, times=1.0):
    """The shove that really happens: strength, angle & offset off by z (standard normals)."""
    angle, offset, strength = np.asarray(shove, dtype=float).T
    e = times * SHOVE_NOISE * z
    return angle + e[..., 1], offset + e[..., 2], strength * (1 + e[..., 0])


# --- what each row believes -------------------------------------------------------------------------

def beliefs(true, size, target, rng, off=OFF, close=CLOSE, close_center=CLOSE_CENTER, center_off=1.0):
    """{row: list of worlds}. With off = close = 1 & no center errors every row but "randomized"
    is the truth exactly."""
    up_mass, up_friction = SIGNS[target]
    x, y = true["com_x"], true["com_y"]
    middle = {"com_x": (1 - center_off) * x, "com_y": (1 - center_off) * y}
    mass, friction = {"mass": true["mass"] * off ** up_mass}, {"friction": true["friction"] * off ** up_friction}
    wrong = {**true, **mass, **friction, **middle}
    way = rng.uniform(-np.pi, np.pi)
    near = {"mass": true["mass"] * close ** up_mass, "friction": true["friction"] * close ** up_friction,
            "com_x": x + close_center * size[0] * math.cos(way),
            "com_y": y + close_center * size[1] * math.sin(way)}
    z = rng.standard_normal((WORLDS, 4))
    return {"truth": [true], "mass wrong": [{**true, **mass}], "friction wrong": [{**true, **friction}],
            "center wrong": [{**true, **middle}], "all wrong": [wrong], "all close": [near],
            "randomized": [around(wrong, size, v) for v in z]}


def around(center, size, z):
    """A world `z` spreads away from `center`, inside the ranges the calibrators search."""
    side = 0.44 * np.asarray(size[:2])
    return {"friction": float(np.clip(center["friction"] * math.exp(SPREAD * z[0]), 0.1, 1.2)),
            "mass": float(center["mass"] * math.exp(SPREAD * z[1])),
            "com_x": float(np.clip(center["com_x"] + SPREAD_CENTER * size[0] * z[2], -side[0], side[0])),
            "com_y": float(np.clip(center["com_y"] + SPREAD_CENTER * size[1] * z[3], -side[1], side[1]))}


def guess_of(center, size):
    """The same start for both rows with test shoves: "all wrong" & how unsure it is."""
    share = math.sqrt(math.expm1(SPREAD ** 2))     # the std that is SPREAD on a log scale
    std = {"friction": share * center["friction"], "mass": share * center["mass"],
           "com_x": SPREAD_CENTER * size[0], "com_y": SPREAD_CENTER * size[1]}
    return ObjectEstimate(id="box", dimensions_m=tuple(size), params={
        n: ParamEstimate(center[n], std[n], UNITS[n], "default") for n in NAMES})


# --- the two rows that see test shoves --------------------------------------------------------------

def draw_tests(sim, model, box, target):
    """5 random shoves in the true world with all the noise, as {poses, commands, seen}: where
    the box was seen before each, what was asked for & the film."""
    rng = rng_of(box, 2, sh.KINDS.index(sim.kind), target)
    pose, angle, offset, strength = random_shoves(sim.kind, sim.size, TESTS, rng)
    looked = pose + LOOK * rng.standard_normal(pose.shape)
    asked = np.concatenate([sh.command(looked[i], angle[i:i + 1], offset[i:i + 1], strength[i:i + 1],
                                       sim.size) for i in range(TESTS)])
    z = rng.standard_normal((TESTS, 3))
    real = np.concatenate([sh.command(looked[i], *(v[None] for v in disturbed(
        (angle[i], offset[i], strength[i]), z[i])), sim.size) for i in range(TESTS)])
    film = sim.film(model, pose, real)
    with np.errstate(invalid="ignore"):
        inside = np.logical_and.accumulate(np.linalg.norm(film[..., :2], axis=-1) < LOST_DISTANCE, axis=1)
    seen = film + rng.standard_normal(film.shape) * [NOISE_XY, NOISE_XY, NOISE_YAW]
    return {"poses": looked, "commands": asked, "seen": np.where(inside[..., None], seen, np.nan)}


class Fit(MapCalibrator):
    """C7's calibrator (C8's search) on test shoves. It keeps every world it tried for C22's cloud.

    Both rows must assume the same errors in the film (the gap raised on the rules' pull request),
    so the fit uses C22's: camera noise & 10% of how far the box had moved, all widened by
    WIDEN. The 10% stands for what the camera does not see: that the shove itself was
    not quite as asked."""

    def __init__(self, sim, worlds, seed=0):
        super().__init__(sim, worlds, seed, polish=True)
        self.units, self.losses = [], []

    def paths(self, units, tests):
        units = np.atleast_2d(units)
        models = [self.sim.model_with(self.to_params(u)) for u in units for _ in range(TESTS)]
        film = self.sim.film(models, np.tile(tests["poses"], (len(units), 1)),
                             np.tile(tests["commands"], (len(units), 1)))
        return film.reshape(len(units), TESTS, -1, 3)

    def film_loss(self, paths, tests):
        return po.film_nll(paths, tests["seen"], self.sim.size) / WIDEN ** 2

    def objective(self, estimate, tests):
        prior = self.prior(estimate)

        def loss(units, paths):
            out = self.film_loss(paths, tests) + self.prior_nll(units, prior)
            self.units += list(np.atleast_2d(units))
            self.losses += list(out)
            return out
        return loss

    def residuals(self, estimate, tests):
        mean, std = self.prior(estimate)
        weight = 1 / (WIDEN * error_std(tests["seen"], self.sim.size, po.MODEL_SHARE))

        def resid(units, paths):
            data = path_residuals(paths, tests["seen"], np.nan_to_num(weight),
                                  LOST_DISTANCE / NOISE_XY / WIDEN)
            z = (self.low + np.atleast_2d(units) * self.span - mean) / std
            return np.concatenate([data, z], axis=1) / np.sqrt(2)
        return resid

    def answer(self, estimate, tests):
        """The one best set of numbers, as a plain dict."""
        class Seen:                      # the calibrator only asks how many pushes there were
            force_xy = tests["commands"]
            seen = tests["seen"]
            __getitem__ = staticmethod(tests.__getitem__)
        out = self(estimate, Seen())
        return {n: out.params[n].mean for n in NAMES}


def fitted(sim, guess, tests, seed):
    return Fit(sim, SETS, seed).answer(guess, tests)


def cloud(sim, guess, tests, seed):
    """C22's set of worlds that explain the test shoves, with the starting guess weighed in: (16
    worlds, the Cloud, the Fit). SETS sets of numbers in all: a fit first, then the sampler."""
    extra = po.PER_ROUND * po.ROUNDS
    fit = Fit(sim, SETS - extra, seed)
    fit.answer(guess, tests)
    prior, rng = fit.prior(guess), np.random.default_rng([SEED, seed, 9])
    # `plausible` divides by WIDEN^2 itself; `film_loss` & the guess are at full weight already.
    nll = lambda u: WIDEN ** 2 * (fit.film_loss(fit.paths(u, tests), tests) + fit.prior_nll(u, prior))
    found = po.plausible(np.array(fit.units), WIDEN ** 2 * np.array(fit.losses), nll, rng, WIDEN)
    return [fit.to_params(u) for u in po.pick(found, WORLDS, rng)], found, fit


# --- one box with one pusher --------------------------------------------------------------------------

def play(sim, model, shove, seen, start, target, z, times):
    """Do a planned shove in the true world: {hit, distance, angle, lost, end}."""
    angle, offset, strength = disturbed(shove, z, times)
    cmd = sh.command(seen, np.array([angle]), np.array([offset]), np.array([strength]), sim.size)
    states, control = sim.run(model, start, cmd)
    end, fine = sim.ends(states, cmd)
    distance, turn = misses(end, target)
    lost = not (fine[0] and distance[0] <= LOST_DISTANCE)
    out = {"hit": bool(succeeded(end, fine, target)[0]),
           "distance": LOST_DISTANCE if lost else float(distance[0]),
           "angle": math.pi if lost else float(turn[0]), "lost": lost, "end": end[0]}
    if sim.kind == "arm":     # how much of the way to full speed & past the box a motor was at its limit
        torque, speed, full = sim.torques(states, control)
        busy = sim.times[:-1] < strength / sh.RUN_UP + (sh.CLEAR + sh.FOLLOW) / strength
        out["at_limit"] = float(full[0][busy].any(axis=1).mean())
    return out


def one_box(job):
    """Every row of one box with one pusher."""
    box, kind = job
    began = time.time()
    size, true = draw_box(box)
    sim = sh.ShoveSim(kind, size)
    model = sim.model_with(true)
    k, episodes, spent = sh.KINDS.index(kind), [], {}
    for t, goal in enumerate(draw_targets(sim, true, box)):
        start, target = goal["start"], goal["target"]
        noise = rng_of(box, 3, k, t).standard_normal((2, 6))        # a look & a shove, twice
        seen = start + LOOK * noise[0, :3]
        worlds = beliefs(true, size, t, rng_of(box, 4, k, t))
        rows, extra = {}, {}
        if kind in CANDIDATES:
            tests = draw_tests(sim, model, box, t)
            guess = guess_of(worlds["all wrong"][0], size)
            clock = time.time()
            one = fitted(sim, guess, tests, t)
            worlds["fitted"] = [one]
            worlds["randomized + tests"], found, fit = cloud(sim, guess, tests, t)
            spent["tests"] = spent.get("tests", 0) + time.time() - clock
            extra = {"fitted": one, "ess": found.ess, "power": found.power,
                     "ranks": found.ranks(fit.to_units(true)).tolist()}
        for row in rows_of(kind):
            clock = time.time()
            models = [sim.model_with(w) for w in worlds[row]]
            population = POPULATION * (WORLDS if row == "fitted" else 1)
            shove, hoped = plan(sim, models, seen, target, rng_of(box, 5, k, t), population)
            now = {"shove": shove.tolist(), "hoped": float(hoped)}
            for name, times in (("", 1.0), ("still ", 0.0), ("twice ", 2.0)):
                got = play(sim, model, shove, seen, start, target, noise[0, 3:], times)
                end = got.pop("end")
                now.update({name + key: v for key, v in got.items()})
                if not name:
                    after = end
            if row in TWICE and kind in CANDIDATES:
                now.update(second(sim, model, models, now, after, target, noise[1], rng_of(box, 6, k, t)))
            rows[row] = now
            spent[row] = spent.get(row, 0) + time.time() - clock
        episodes.append({"target": t, "tried": goal["tried"], "rows": rows, **extra})
    sim.close()
    return {"box": box, "kind": kind, "size": size.tolist(), "true": true, "episodes": episodes,
            "seconds": time.time() - began, "spent": spent, "shoves": sim.simulated}


def second(sim, model, models, first, after, target, z, rng):
    """Look again & shove once more, unless leaving the box alone promises more."""
    if first["lost"]:
        return {"two hit": False, "two distance": LOST_DISTANCE}
    seen = after + LOOK * z[:3]
    shove, hoped = plan(sim, models, seen, target, rng, fan=False)
    if hoped >= aim(seen[None], np.array([True]), target)[0]:
        return {"two hit": first["hit"], "two distance": first["distance"]}
    got = play(sim, model, shove, seen, after, target, z[3:], 1.0)
    return {"two hit": got["hit"], "two distance": got["distance"]}


# --- the rules' verdicts ------------------------------------------------------------------------------------

def table(results, kind, row, key="hit"):
    """[boxes, 4] of one number for one pusher & row."""
    return np.array([[float(e["rows"][row][key]) for e in r["episodes"]] for r in results if r["kind"] == kind])


def gain(results, kind, a, b, key="hit"):
    """Row a minus row b in points, with the interval over boxes: (points, low, high)."""
    each = 100 * (table(results, kind, a, key) - table(results, kind, b, key)).mean(axis=1)
    return float(each.mean()), *bootstrap_ci(each, np.mean, 0, N_BOOT)


def verdict(drop):
    value, low, high = drop
    if value >= 15 and low > 5:
        return "matters"
    return "does not matter" if high < 10 else "unclear"


def judge(results, kind):
    """The rules for one pusher: every number, & what it means."""
    drops = {n: gain(results, kind, "truth", n + " wrong") for n in ("mass", "friction", "center")}
    out = {"truth": 100 * table(results, kind, "truth").mean(),
           "drops": drops, "verdicts": {n: verdict(d) for n, d in drops.items()},
           "rule 3": gain(results, kind, "all close", "all wrong"),
           "rule 4": gain(results, kind, "all close", "randomized")}
    if kind in CANDIDATES:
        out["method"] = gain(results, kind, "fitted", "randomized + tests")
        ok = (out["truth"] >= 70, out["rule 3"][0] >= 20 and out["rule 3"][1] > 10,
              out["rule 4"][0] >= 10 and out["rule 4"][1] > 0)
        v = out["verdicts"]
        out["ok"] = dict(zip(("rule 1", "rule 3", "rule 4"), map(bool, ok)))
        out["passes"] = all(ok) and v["friction"] == v["center"] == "matters"
        out["full pass"] = out["passes"] and v["mass"] == "matters"
        out["method holds up"] = out["method"][1] > -10
    return out


def setup_works(judged):
    """Rule 0."""
    force, path = judged["force"]["verdicts"], judged["path"]["verdicts"]
    return force["mass"] == force["friction"] == "matters" and path["mass"] == "does not matter"


def decide(judged):
    """The first line of the rules' table that fits."""
    if not setup_works(judged):
        return "no verdict: rule 0 failed, something is wrong with the setup"
    arm, spring = judged["arm"], judged["spring"]
    if arm["full pass"]:
        return "P1 full pass: use the plain arm, go on to the training experiment in simulation"
    if spring["full pass"]:
        return "P2 full pass: use the spring, after checking that one can be built"
    if arm["passes"] or spring["passes"]:
        return f"{'P1' if arm['passes'] else 'P2'} passes, but not for mass: use it, claim friction & center of mass only"
    return "neither passes: don't train on this task & don't buy an arm for it"


def points(v):
    return f"{v[0]:6.1f} [{v[1]:.1f}, {v[2]:.1f}]"


def report(results):
    judged = {}
    for kind in sh.KINDS:
        mine = [r for r in results if r["kind"] == kind]
        if not mine:
            continue
        judged[kind] = j = judge(results, kind)
        print(f"\n== {kind}: {len(mine)} boxes, {TARGETS} targets each ==")
        print("row                  success  no noise  twice   two shoves  median cm / deg   lost")
        for row in rows_of(kind):
            share = lambda key: 100 * table(mine, kind, row, key).mean()
            two = f"{share('two hit'):6.1f}" if row in TWICE and kind in CANDIDATES else "     -"
            print(f"{row:20s} {share('hit'):6.1f}   {share('still hit'):6.1f}  {share('twice hit'):6.1f}   {two}"
                  f"      {100 * np.median(table(mine, kind, row, 'distance')):5.1f} /"
                  f" {math.degrees(np.median(table(mine, kind, row, 'angle'))):5.1f}   {share('lost'):5.1f}")
        for n, d in j["drops"].items():
            print(f"  {n:9s} drop {points(d)}: {j['verdicts'][n]}")
        print(f"  all close - all wrong  {points(j['rule 3'])}\n  all close - randomized {points(j['rule 4'])}")
        heavy = np.array([r["true"]["mass"] for r in mine]) > math.sqrt(0.05 * 0.4)
        for name, which in (("light", ~heavy), ("heavy", heavy)):
            if which.any():
                part = [r for r, w in zip(mine, which) if w]
                print(f"  {name} boxes ({len(part)}): drops " + ", ".join(
                    f"{n} {100 * (table(part, kind, 'truth') - table(part, kind, n + ' wrong')).mean():.1f}"
                    for n in j["drops"]))
        same = [f"{row} {100 * table(mine, kind, row)[:, :2].mean():.1f} / {100 * table(mine, kind, row)[:, 2:].mean():.1f}"
                for row in ("all wrong", "all close")]
        print("  mass & friction wrong the same way / opposite ways: " + ", ".join(same))
        if kind in CANDIDATES:
            print(f"  fitted - randomized + tests {points(j['method'])}: "
                  f"{'one best guess holds up' if j['method holds up'] else 'not shown to hold up'}")
            off = np.array([[abs(math.log(e["fitted"][n] / r["true"][n])) for n in ("friction", "mass")]
                            + [abs(e["fitted"][c] - r["true"][c]) / s for c, s in zip(("com_x", "com_y"), r["size"])]
                            for r in mine for e in r["episodes"]])
            m = np.median(off, axis=0)
            print(f"  fitted is off by (median): friction {100 * math.expm1(m[0]):.1f}%, mass {100 * math.expm1(m[1]):.1f}%, "
                  f"center {100 * m[2]:.1f} / {100 * m[3]:.1f}% of the side")
            ranks = np.array([e["ranks"] for r in mine for e in r["episodes"]])
            print("  truth inside the cloud's middle 80% (friction, mass, center x, y): "
                  + ", ".join(f"{100 * v:.0f}%" for v in ((ranks > 0.1) & (ranks < 0.9)).mean(axis=0)))
            print(f"  rules: {j['ok']}, passes {j['passes']}, full pass {j['full pass']}")
        if kind == "arm":
            print(f"  a motor at its limit for {100 * table(mine, kind, 'truth', 'at_limit').mean():.0f}% of the sweep")
        print(f"  {sum(r['seconds'] for r in mine) / len(mine):.0f} s & {sum(r['shoves'] for r in mine) / len(mine):.0f} "
              "simulated shoves a box")
    if len(judged) == len(sh.KINDS):
        print(f"\nRule 0 (the setup works): {setup_works(judged)}\nDecision: {decide(judged)}")
    return judged


# --- how wide the film's errors must be -----------------------------------------------------------------

def ranks_with(job):
    """Where the truth lies in the cloud of each target's test shoves, at one WIDEN: [4, 4]."""
    global WIDEN
    box, kind, WIDEN = job
    size, true = draw_box(box)
    sim, k, out = sh.ShoveSim(kind, size), sh.KINDS.index(kind), []
    for t in range(TARGETS):
        wrong = beliefs(true, size, t, rng_of(box, 4, k, t))["all wrong"][0]
        _, found, fit = cloud(sim, guess_of(wrong, size), draw_tests(sim, sim.model_with(true), box, t), t)
        out.append(found.ranks(fit.to_units(true)))
    sim.close()
    return job, np.array(out)


def coverage(widths, processes):
    """C22's way to set WIDEN, on the development boxes: how often the middle 80% of the cloud holds
    the truth. The width nearest 80% over both pushers & all 4 numbers is used, for both rows. No
    success rate is looked at."""
    jobs = [(b, k, w) for w in widths for k in CANDIDATES for b in DEV]
    with ProcessPoolExecutor(processes) as pool:
        got = list(pool.map(ranks_with, jobs))
    for w in widths:
        shares = []
        for kind in CANDIDATES:
            ranks = np.concatenate([r for (_, k, v), r in got if k == kind and v == w])
            shares.append(100 * ((ranks > 0.1) & (ranks < 0.9)).mean(axis=0))
            print(f"widen {w:g}, {kind:6s}: friction, mass, center x, y " + ", ".join(f"{s:.0f}%" for s in shares[-1]))
        print(f"widen {w:g}, all: {np.mean(shares):.0f}%", flush=True)


# --- running ------------------------------------------------------------------------------------------------

def plain(x):
    return x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return sorted((json.loads(line) for line in f), key=lambda r: (r["box"], r["kind"]))


def run(path, boxes, processes, kinds=sh.KINDS):
    done = {(r["box"], r["kind"]) for r in load(path)}
    # The longest jobs first, so that no core waits for one at the end.
    jobs = [(b, k) for k in sorted(kinds, key=("arm", "path", "spring", "force").index) for b in boxes if (b, k) not in done]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    began = time.time()
    with ProcessPoolExecutor(processes) as pool, open(path, "a") as f:
        for i, task in enumerate(as_completed([pool.submit(one_box, j) for j in jobs]), 1):
            f.write(json.dumps(task.result(), default=plain) + "\n")
            f.flush()
            if i % max(1, len(jobs) // 20) == 0:
                print(f"{i} of {len(jobs)} jobs, {(time.time() - began) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dev", action="store_true")
    p.add_argument("--extend", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--processes", type=int, default=16)
    p.add_argument("--coverage", type=float, nargs="+", metavar="WIDEN")
    p.add_argument("--kinds", nargs="+", default=sh.KINDS, choices=sh.KINDS)
    args = p.parse_args()
    if args.coverage:
        return coverage(args.coverage, args.processes)
    path = os.path.join(FOLDER, "dev.jsonl" if args.dev else "scored.jsonl")
    if not args.report:
        run(path, DEV if args.dev else EXTENSION if args.extend else BOXES, args.processes, args.kinds)
    report(load(path))


if __name__ == "__main__":
    main()
