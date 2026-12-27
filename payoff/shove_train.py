"""C30's learner: a small policy that shoves one box to a target (docs/c30_rules.md).

C24's learner & network (payoff/train_push.py) are used as they are. What is new here:

    BoxSim       C3's plain-box world with the few names C24's code expects of a scan
    draw         a practice spec -> numbers. Every arm is one such spec, so arms differ in nothing else
    BoxEpisodes  C24's episodes with a chosen number of pushes & the box's three sides as inputs
    DrakeBox     the Drake reality behind the same interface, so the same episodes run in both engines
    train        practice from scratch on many sizes (the starting policy) or on one box (every arm)
    score        a policy in one reality

A spec: {"mass": [kind, a, b], "friction": [kind, a, b], "com": [x, y, std]}. kind "even": log-uniform from a
to b; "bell": lognormal with median a & log std b (0 = exactly a). com: shares of the box's sides.
"""

import math
import time

import mujoco
import numpy as np
import torch

from estimates import ObjectEstimate, ParamEstimate
from payoff import train_push as tp
from payoff.bench_c30 import COM_STD, DEFAULT, FLAT, FRICTION_LOG_STD, test_pushes
from payoff.calibrate import OBSERVE_EVERY, MapCalibrator
from payoff.env import BOX_ID, BOX_QUAT, BOX_XY, N_STATE, Simulator, box_error, initial_state, make_model
from payoff.metrics import SUCCESS_RADIUS
from payoff.real_objects import COM_LIMIT, TARGET_DISTANCE

FRICTION_LIMITS, MASS_LIMITS = (0.05, 1.2), (0.01, 6.0)
PRACTICE_DISTANCE = (0.05, 0.35)   # m. Tests use TARGET_DISTANCE; shorter ones are for a second try (report only)
SIZES = 3
BANK, RENEW = 4096, 32             # arm 4: worlds whose test pushes are filmed, & how many are new each round
START_SIZES = 16                   # boxes the starting policy practises on at once


# --- worlds -------------------------------------------------------------------------------------------------
class BoxSim(Simulator):
    def __init__(self, size):
        super().__init__(1, tuple(size))
        self.body, self.geom = self.base.body(BOX_ID).id, self.base.geom(BOX_ID).id
        self.start, self.data = initial_state(self.base), mujoco.MjData(self.base)
        x, y, z = self.size
        self.unit_inertia = np.array([y * y + z * z, x * x + z * z, x * x + y * y]) / 12
        self.made = []

    def error(self, states, target_xy):
        return box_error(states, target_xy, self.size)

    def worlds(self, numbers):
        """Models with these numbers, valid until the next call. Existing models are overwritten, which is faster
        than model_with & gives the same world (tests/test_shove_train.py)."""
        while len(self.made) < len(numbers):
            self.made.append(self.model_with(numbers[len(self.made)]))
        for model, p in zip(self.made, numbers):
            model.body_mass[self.body] = p["mass"]
            model.body_inertia[self.body] = self.unit_inertia * p["mass"]
            model.body_ipos[self.body] = [p["com_x"], p["com_y"], 0.0]
            model.geom_friction[self.geom, 0] = p["friction"]
            mujoco.mj_setConst(model, self.data)
            model.stat.meaninertia = model.dof_M0.mean()
            model.stat.meanmass = model.body_mass[1:].mean()
        return self.made[:len(numbers)]


def draw(spec, size, n, rng):
    """n worlds' numbers from a spec."""
    def log_values(kind, a, b):
        x = rng.uniform(math.log(a), math.log(b), n) if kind == "even" else math.log(a) + b * rng.standard_normal(n)
        return np.exp(x)
    mass = np.clip(log_values(*spec["mass"]), *MASS_LIMITS)
    friction = np.clip(log_values(*spec["friction"]), *FRICTION_LIMITS)
    x, y, std = spec["com"]
    com = np.clip(np.array([x, y]) + std * rng.standard_normal((n, 2)), -COM_LIMIT, COM_LIMIT) * size[:2]
    return [{"friction": float(f), "mass": float(m), "com_x": float(cx), "com_y": float(cy)}
            for f, m, (cx, cy) in zip(friction, mass, com)]


def exact(numbers, size):
    """The spec of one world only."""
    return {"mass": ["bell", numbers["mass"], 0.0], "friction": ["bell", numbers["friction"], 0.0],
            "com": [numbers["com_x"] / size[0], numbers["com_y"] / size[1], 0.0]}


class DrakeBox:
    """A box with its true numbers in Drake, in the shape tp.Episodes & the camera expect of a simulator."""

    def __init__(self, size, numbers):
        from payoff.shove_drake import DrakeShove
        self.size, self.world = tuple(size), DrakeShove(tuple(size), numbers)
        self.base = make_model(self.size)   # only for the pose at rest, which the test pushes start from
        self.start = initial_state(self.base)

    def error(self, states, target_xy):
        return box_error(states, target_xy, self.size)

    def close(self):
        pass

    def state(self, seen, flat=True):
        """flat: a box that lies tilted has tipped over & counts as lost. A film only shows where it is."""
        x, y, turn, tilt = seen
        out = np.zeros(N_STATE)
        out[BOX_XY], out[3], out[BOX_QUAT] = [x, y], self.size[2] / 2, [math.cos(turn / 2), 0, 0, math.sin(turn / 2)]
        return out if tilt < 0.1 or not flat else np.full(N_STATE, np.nan)

    def push(self, models, states, pusher_xy, force_xy, whole_path=False):
        out = []
        for s, p, f in zip(states, pusher_xy, force_xy):
            at = (*s[BOX_XY], float(tp.yaw_of(s[BOX_QUAT])))
            got = self.world.push(at, p, f, settle=not whole_path, film=0.04 if whole_path else 0.0)
            out.append([self.state(g, flat=False) for g in got] if whole_path else self.state(got))
        return np.array(out)


# --- the test pushes ------------------------------------------------------------------------------------------
def film(sim, models, n, rng):
    """The five test pushes in n worlds, as the camera sees them: [n, 5, 25, 3]. models: one, or 5 per world."""
    push = test_pushes(sim)
    many = lambda x: np.tile(x, (n, 1))  # noqa: E731
    start = np.tile(sim.start, (5 * n, 1))
    path = sim.push(models, start, many(push.pusher_xy), many(push.force_xy), whole_path=True)
    if not isinstance(sim, DrakeBox):   # Drake's path has the camera's 25 frames already
        path = path[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    return tp.noisy_film(path, rng).reshape(n, 5, -1, 3)


def film_inputs(sim, seen):
    """What arm 4's policy reads: [n, tp.TEST_DIM]."""
    push, n = test_pushes(sim), len(seen)
    many = lambda x: np.tile(x, (n, 1, 1))  # noqa: E731
    return tp.describe_pushes(np.zeros(2), many(push.pusher_xy), many(push.force_xy), seen, sim.size)


class Bank:
    """Worlds with their filmed test pushes; a few are replaced each round."""

    def __init__(self, sim, spec, rng, size=BANK):
        self.sim, self.spec, self.next, self.size = sim, spec, 0, size
        self.numbers, self.seen = self.make(size, rng)

    def make(self, n, rng, at_once=64):
        numbers, seen = draw(self.spec, self.sim.size, n, rng), []
        for k in range(0, n, at_once):
            some = numbers[k:k + at_once]
            models = [m for m in self.sim.worlds(some) for _ in range(5)]
            seen.append(film_inputs(self.sim, film(self.sim, models, len(some), rng)))
        return numbers, np.concatenate(seen)

    def take(self, n, rng):
        new = min(RENEW, self.size)
        numbers, seen = self.make(new, rng)
        for i, p, s in zip((self.next + np.arange(new)) % self.size, numbers, seen):
            self.numbers[i], self.seen[i] = p, s
        self.next = (self.next + new) % self.size
        pick = rng.integers(0, self.size, n)
        return [self.numbers[i] for i in pick], self.seen[pick]


# --- arm 5's fit ------------------------------------------------------------------------------------------------
SCREEN, STARTS, TRIES = 1000, 4, 300


class FitFrom(MapCalibrator):
    """C7's fit with C8's polish, searching from a given point (`at`, in search units) with small first steps."""
    at = None

    def start(self, estimate):
        return self.at, np.full(4, 0.04)


def fit(sim, pushes, seed, screen=SCREEN, starts=STARTS, tries=TRIES):
    """Weight, friction & center of mass from the filmed test pushes. One search often gets stuck, as hard shoves
    end very differently for nearly the same numbers. So: score `screen` worlds drawn from arm 4's ranges, search on from the best
    `starts`, keep the one that explains the films best. It knows nothing arm 4 doesn't."""
    as_share = lambda s: math.sqrt(math.expm1(s * s))  # noqa: E731  a log std as a share of the median
    kg, wide = math.sqrt(FLAT[0] * FLAT[1]), math.log(FLAT[1] / FLAT[0]) / math.sqrt(12)
    said = {"mass": (kg, kg * as_share(wide), "kg"),
            "friction": (DEFAULT["friction"], DEFAULT["friction"] * as_share(FRICTION_LOG_STD), "dimensionless"),
            "com_x": (0.0, COM_STD * sim.size[0], "m"), "com_y": (0.0, COM_STD * sim.size[1], "m")}
    know = ObjectEstimate(id="box", dimensions_m=sim.size, params={n: ParamEstimate(m, s, u, "default") for n, (m, s, u) in said.items()})
    first = FitFrom(sim, tries, seed)
    (mean, std), loss = first.prior(know), first.objective(know, pushes)
    units = np.clip((mean + std * np.random.default_rng([3003, seed]).standard_normal((screen, 4)) - first.low) / first.span, 0.01, 0.99)
    scores = np.concatenate([first.score(u, loss, pushes) for u in np.array_split(units, math.ceil(screen / 64))])
    best = None
    for k, i in enumerate(np.argsort(scores)[:starts]):
        search = FitFrom(sim, tries, 100 * seed + k, polish=True)
        search.at = units[i]
        found = search(know, pushes)
        if best is None or search.best_loss < best[0]:
            best = search.best_loss, {n: p.mean for n, p in found.params.items()}
    return best[1]


# --- episodes -------------------------------------------------------------------------------------------------
class BoxEpisodes(tp.Episodes):
    """Episodes of `pushes` pushes. To the network the last push always looks like C24's last."""

    def __init__(self, sim, models, start, targets, rng, pushes, settle=None, tests=None):
        super().__init__(sim, models, start, targets, rng, settle, tests)
        self.k = tp.N_PUSHES - pushes

    def step(self, actions):
        along, offset, force = self.commands(actions)
        self.shove(self.xy + offset[:, None] * np.stack([-along[:, 1], along[:, 0]], 1), along, force)
        self.latest = self.remember(along, offset, force)
        if self.k < tp.N_PUSHES:
            self.past[:, self.k - 1] = self.latest

    def one_more(self, remembers):
        """Allow one push beyond the plan (report only). The network sees a last push & remembers only the latest."""
        self.k, self.past[:] = tp.N_PUSHES - 1, 0.0
        if remembers:
            self.past[:, -1] = self.latest

    def observation(self):
        sides = np.tile(np.log(np.array(self.sim.size) / 0.1).astype(np.float32), (len(self.states), 1))
        seen = super().observation()
        return np.concatenate([seen[:, :tp.OBS_DIM], sides, seen[:, tp.OBS_DIM:]], 1)


def targets(n, rng, distance=TARGET_DISTANCE):
    far, way = rng.uniform(*distance, n), rng.uniform(-math.pi, math.pi, n)
    return far[:, None] * np.stack([np.cos(way), np.sin(way)], 1)


def play(sim, spec, act, n, pushes, rng, bank=None, distance=PRACTICE_DISTANCE):
    """n practice episodes: obs, actions, log-probabilities, alive [n, pushes, ...] & distances [n, pushes + 1]."""
    numbers, tests = bank.take(n, rng) if bank else (draw(spec, sim.size, n, rng), None)
    e = BoxEpisodes(sim, sim.worlds(numbers), sim.start, targets(n, rng, distance), rng, pushes, None, tests)
    rows, distances = [], [e.distance()]
    for _ in range(pushes):
        alive, obs = ~e.lost, e.observation()
        actions, log_prob = act(obs)
        e.step(actions.astype(float))
        distances.append(e.distance())
        rows.append((obs, actions, log_prob, alive))
    return [np.stack(x, 1) for x in (*zip(*rows), distances)]


# --- training -------------------------------------------------------------------------------------------------
def start_sizes(rng):
    """Made-up boxes for the starting policy, over the range of shop boxes."""
    long = rng.uniform(0.08, 0.36, START_SIZES)
    middle = long * rng.uniform(0.35, 1.0, START_SIZES)
    return [(float(a), float(b), float(c)) for a, b, c in zip(long, middle, middle * rng.uniform(0.15, 1.0, START_SIZES)) for c in [max(c, 0.015)]]


def widened(weights, n_in):
    """A network's weights for more inputs: the new ones count for nothing at first."""
    out = {k: v.clone() for k, v in weights.items()}
    for k, v in out.items():
        if k.endswith("0.weight") and v.shape[1] < n_in:
            out[k] = torch.cat([v, torch.zeros(len(v), n_in - v.shape[1])], 1)
    return out


SETTINGS = tp.Settings()
AGAIN_STD = (0.15, 0.15, 0.2)      # how randomly an already trained policy starts to try again


def train(size, spec, pushes_total, seed, pushes, start=None, films=False, checks=10, check_episodes=100, last_episodes=None,
          bank_size=BANK, settings=SETTINGS):
    """Practise in `spec`'s worlds. size None: the starting policy, on many made-up sizes. Returns {"weights", "critic",
    "curve": [(pushes, share within 2 cm in practice)], "seconds"}. last_episodes: of each of the last four checks."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng, tries = np.random.default_rng([3000, seed]), torch.Generator().manual_seed(seed)
    sims = [BoxSim(s) for s in (start_sizes(rng) if size is None else [size])]
    bank = Bank(sims[0], spec, rng, bank_size) if films else None
    n_obs = tp.OBS_DIM + SIZES + (tp.TEST_DIM if films else 0)
    policy, critic = tp.Policy(n_obs, settings), tp.layers(n_obs, settings.hidden, 1, 1.0)
    if start is not None:
        policy.load_state_dict(widened(start["weights"], n_obs)), critic.load_state_dict(widened(start["critic"], n_obs))
        policy.log_std.data[:] = torch.log(torch.tensor(AGAIN_STD))
    optimizer = torch.optim.Adam([*policy.parameters(), *critic.parameters()], lr=settings.rate, eps=1e-5)
    rounds, clock, curve = max(checks, round(pushes_total / (settings.episodes * pushes))), time.perf_counter(), []
    marks = {round(rounds * (i + 1) / checks): i for i in range(checks)}
    each = settings.episodes // len(sims)

    def many(act, n, r, distance):
        parts = [play(s, spec, act, n, pushes, r, bank, distance) for s in sims]
        return [np.concatenate(x) for x in zip(*parts)]

    for k in range(rounds):
        for group in optimizer.param_groups:
            group["lr"] = settings.rate * (1 - (1 - tp.RATE_END) * k / rounds)
        obs, actions, log_prob, alive, distances = many(lambda o: policy.act(o, tries), each, rng, PRACTICE_DISTANCE)
        values = tp.value_of(distances)
        returns = (values[:, -1:] - values[:, :-1]).astype(np.float32)
        tp.ppo(policy, critic, optimizer, [x.reshape(-1, *x.shape[2:]) for x in (obs, actions, log_prob, returns, alive)],
               settings, tries)
        if k + 1 in marks:
            n = last_episodes if last_episodes and marks[k + 1] >= checks - 4 else check_episodes
            check = many(policy.act, max(1, n // len(sims)), np.random.default_rng([3001, seed]), TARGET_DISTANCE)[-1]
            curve.append(((k + 1) * settings.episodes * pushes, float((check[:, -1] < SUCCESS_RADIUS).mean())))
    for s in sims:
        s.close()
    return {"weights": policy.state_dict(), "critic": critic.state_dict(), "curve": curve, "seconds": time.perf_counter() - clock}


# --- the test -------------------------------------------------------------------------------------------------
def reality(engine, size, numbers):
    """(simulator, model, function that waits for rest) of a true box."""
    if engine == "drake":
        return DrakeBox(size, numbers), None, lambda model, state: state   # its push waits already
    sim = BoxSim(size)
    return sim, sim.model_with(numbers), tp.at_rest


def score(weights, engine, size, numbers, goals, seed, pushes, extra=0, films=None):
    """Distances [n, 1 + extra]: after the planned pushes, & after each extra one (report only). No random moves.
    films: arm 4's inputs [tp.TEST_DIM]. The looks' noise depends on `seed` only, so all arms get the same."""
    torch.set_num_threads(1)
    sim, model, rest = reality(engine, size, numbers)
    policy = tp.load_policy(weights)
    e = BoxEpisodes(sim, model, sim.start, goals, np.random.default_rng([3002, seed]), pushes, rest,
                    None if films is None else np.tile(films, (len(goals), 1)))
    for _ in range(pushes):
        e.step(policy.act(e.observation())[0].astype(float))
    out = [e.distance()]
    for _ in range(extra):
        e.one_more(pushes > 1)
        e.step(policy.act(e.observation())[0].astype(float))
        out.append(e.distance())
    sim.close()
    return np.stack(out, 1)
