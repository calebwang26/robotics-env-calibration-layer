"""Training a small push policy by trial & error (tracker item C24, the pilot of C23's plan).

The planner (payoff/planner.py) searches again for every push. Here a small network LEARNS to
push instead: it slides one object to a target in 3 pushes, looking after each, many hundred
thousand times in a simulated world. The question behind it (payoff/bench_c24.py) is which
simulated world it should practise in.

The pieces, in the order they are used:

    World specs   plain dicts that say where to practise: one fixed world ("point"), a small
                  cloud around a calibrated one ("narrow") or almost anything ("wide")
    WorldPool     turns drawn numbers into MuJoCo worlds quickly
    Episodes      a batch of pushing episodes. The SAME class runs practice & the "real" test, so
                  a policy sees & does exactly the same things in both
    Policy, ppo   the network & PPO (proximal policy optimization, Schulman et al. 2017): try
                  slightly random pushes, make the ones that did better than expected more likely,
                  but change the network only a little per round
    train         rounds of practice & PPO, with snapshots; a stopped run picks up where it was

What the policy sees (OBS_DIM numbers, the same for every arm): where the target is, from a noisy
look at the object (2 mm & 1 degree); how many pushes are left; & its earlier pushes with what
they did. With test pushes (arm 4) it also sees 5 calibration pushes & their films.

What it does: push angle (from the line to the target), sideways offset, & RAW FORCE in newtons on
a log scale, FORCE_RANGE for every object & arm. The planner's "drive" is not used: it
multiplies in the believed mass & friction, so it would tell the policy physics.

The reward is only how much closer the object came, measured in the world practised in.
"""

import math
import os
import time
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import nn

from payoff import bench_v2 as b2
from payoff import mismatch
from payoff.calibrate import FRICTION_RANGE, MASS_RANGE, NOISE_XY, NOISE_YAW, footprint, plan_pushes
from payoff.env import (BOX_QUAT, BOX_XY, LOST_DISTANCE, MAX_FORCE, N_STATE, pusher_start, yaw_of)
from payoff.experiment import TARGET_DISTANCE
from payoff.metrics import SUCCESS_RADIUS
from payoff.mismatch import Reality
from payoff.planner import PlannerConfig, wrap_angle
from payoff.real_objects import planner_config
from payoff.scan_world import ScanSim
from scenes.builder import COM_MAX_FRACTION

N_PUSHES = 3
FORCE_RANGE = (0.05, MAX_FORCE)      # N; from "moves nothing" to the cap, for every object & arm
MAX_TURN = PlannerConfig().turn[3]   # rad, as the planner's
VELOCITY = slice(10, N_STATE)        # the state's speeds

# --- the wide ranges (arms 3 & 4), fixed in docs/c24_rules.md ------------------------------------
# Drawn evenly on a log scale; the center of mass evenly, as a share of the object's side. The
# robot's are Benchmark v2's RANGES (which every test reality is drawn from), made about 20% wider
# at both ends. The object's know nothing but that it fits on a table: one range for all objects.
WIDE_OBJECT = {"mass": (0.02, 1.5), "friction": (0.15, 1.0)}
WIDE_COM = 0.25
WIDE_ROBOT = {"pusher_mass": (0.04, 0.5), "pusher_damping": (0.4, 5.0), "pusher_friction": (0.16, 0.75),
              "force_gain": (0.6, 1.5), "contact_time": (0.01, 0.055), "spin_friction": (0.0008, 0.012)}

# --- test pushes as arm 4 sees them ---------------------------------------------------------------
N_TEST = 5
FILM_FRAMES = (2, 4, 7, 12, 24)      # of the film's 25 (0.04 s apart): during, at the end of & after the push

# --- observation ----------------------------------------------------------------------------------
LENGTH = 0.2                         # m, the unit distances are given in
PAST = 11                            # numbers per earlier push
OBS_DIM = 6 + N_PUSHES + PAST * (N_PUSHES - 1)
TEST_DIM = N_TEST * (4 + 3 * len(FILM_FRAMES))


# --- worlds ---------------------------------------------------------------------------------------
def point_spec(params, robot):
    return {"kind": "point", "params": params, "robot": robot}


def draw_worlds(spec, sizes, n, rng):
    """n worlds from a spec: [(the object's four numbers, Reality)]. sizes: the object's x & y side."""
    if spec["kind"] == "point":
        return [(spec["params"], Reality(**spec["robot"]))] * n
    lim = COM_MAX_FRACTION * np.asarray(sizes[:2]) / 2
    if spec["kind"] == "narrow":
        # C16's tested std, number by number: friction & mass lognormal, the center of mass normal.
        # A calibrated answer is a middle, so it is the lognormal's median.
        mean, std, robot = spec["params"], spec["std"], Reality(**spec["robot"])
        z, out = rng.standard_normal((n, 4)), []
        for row in z:
            p = {}
            for name, v, (lo, hi) in (("friction", row[0], FRICTION_RANGE), ("mass", row[1], MASS_RANGE)):
                spread = math.sqrt(math.log1p((std[name] / mean[name]) ** 2))
                p[name] = float(np.clip(mean[name] * math.exp(spread * v), lo, hi))
            for i, name in enumerate(("com_x", "com_y")):
                p[name] = float(np.clip(mean[name] + std[name] * row[2 + i], -lim[i], lim[i]))
            out.append((p, robot))
        return out
    def log_uniform(ranges):
        low, high = np.log(np.array(list(ranges.values()))).T
        return [dict(zip(ranges, (float(v) for v in row))) for row in np.exp(rng.uniform(low, high, (n, len(low))))]
    com = rng.uniform(-WIDE_COM, WIDE_COM, (n, 2)) * np.asarray(sizes[:2])
    return [({**o, "com_x": float(c[0]), "com_y": float(c[1])}, Reality(**r))
            for o, c, r in zip(log_uniform(WIDE_OBJECT), com, log_uniform(WIDE_ROBOT))]


class WorldPool:
    """A few MuJoCo models that are overwritten with new numbers. A scan's model is 3 MB, so a
    copy per episode (ScanSim.model_with) costs as much time as a push & a lot of memory; writing
    the same numbers into an existing one gives the same world (tests/test_train_push.py)."""

    def __init__(self, sim, size):
        self.sim, self.models = sim, []
        self.size, self.data = size, mujoco.MjData(sim.base)

    def fill(self, worlds):
        """Models for up to `size` worlds, valid until the next fill."""
        for k, (params, robot) in enumerate(worlds):
            if k >= len(self.models) or robot == mismatch.SAME:  # `apply` writes nothing for SAME
                self.models[k:k + 1] = [self.sim.model_with(params, robot)]
            else:
                self.write(self.models[k], params, robot)
        return self.models[:len(worlds)]

    def write(self, model, params, robot):
        """ScanSim.model_with, into an existing model."""
        sim, b = self.sim, self.sim.body
        mismatch.apply(model, robot)
        model.body_mass[b] = params["mass"]
        model.body_inertia[b] = sim.unit_inertia * params["mass"]
        model.body_ipos[b] = [params["com_x"], params["com_y"], sim.com_z]
        model.geom_friction[sim.geom, 0] = params["friction"]
        mujoco.mj_setConst(model, self.data)
        model.stat.meaninertia = model.dof_M0.mean()
        model.stat.meanmass = model.body_mass[1:].mean()


# --- test pushes ------------------------------------------------------------------------------------
def describe_pushes(start_xy, pusher_xy, force_xy, seen, size):
    """What arm 4 sees of its test pushes: [n, N_TEST, ...] commands & films -> [n, TEST_DIM].
    Per push: its direction (2), offset & log force, then where the object was in FILM_FRAMES
    (along & beside the push, & its turn). A frame the camera missed counts as LOST_DISTANCE away."""
    force = np.linalg.norm(force_xy, axis=-1, keepdims=True)
    along = force_xy / force
    side = np.stack([-along[..., 1], along[..., 0]], -1)
    offset = ((pusher_xy - start_xy) * side).sum(-1, keepdims=True) / footprint(size)
    film = seen[..., FILM_FRAMES, :]
    xy = film[..., :2] - start_xy
    where = np.stack([(xy * along[..., None, :]).sum(-1), (xy * side[..., None, :]).sum(-1)], -1) / LENGTH
    where = np.where(np.isfinite(where), where, [LOST_DISTANCE / LENGTH, 0.0])
    turn = np.nan_to_num(film[..., 2:])
    parts = [along, 4 * offset, force_unit(force), np.concatenate([where, turn], -1).reshape(*force.shape[:-1], -1)]
    return np.concatenate(parts, -1).reshape(len(force), -1).astype(np.float32)


def force_unit(newtons):
    """Newtons -> [-1, 1] over FORCE_RANGE on a log scale."""
    low, high = np.log(FORCE_RANGE)
    return 2 * (np.log(np.maximum(newtons, 1e-9)) - low) / (high - low) - 1


def newtons(unit):
    low, high = np.log(FORCE_RANGE)
    return np.exp(low + (np.clip(unit, -1, 1) + 1) / 2 * (high - low))


class TestPushBank:
    """Arm 4 practises on worlds whose 5 test pushes it has seen. Simulating 5 pushes per
    3-push episode would nearly triple the cost, so a bank of worlds & their films is kept & a few
    worlds are replaced every round. The pushes are drawn exactly as the real calibration's
    (bench_v2.random_pushes), sized from the same Part B guess."""

    __test__ = False
    SIZE, RENEW = 4096, 64

    def __init__(self, sim, spec, guess, pool):
        self.sim, self.spec, self.guess, self.pool = sim, spec, guess, pool
        self.worlds, self.seen, self.next, self.pushes = [], np.zeros((0, TEST_DIM), np.float32), 0, 0

    def film(self, n, rng):
        worlds, seen = draw_worlds(self.spec, self.sim.size, n, rng), []
        for k in range(0, n, self.pool.size):
            some = worlds[k:k + self.pool.size]
            models = [m for m in self.pool.fill(some) for _ in range(N_TEST)]
            push = plan_pushes(self.sim, self.guess, len(models), rng)
            path = self.sim.push(models, np.tile(self.sim.start, (len(models), 1)), push.pusher_xy, push.force_xy,
                                 whole_path=True)[:, b2.OBSERVE_EVERY - 1::b2.OBSERVE_EVERY]
            seen.append(describe_pushes(self.sim.start[BOX_XY], *(a.reshape(-1, N_TEST, *a.shape[1:]) for a in (
                push.pusher_xy, push.force_xy, noisy_film(path, rng))), self.sim.size))
        self.pushes += n * N_TEST
        return worlds, np.concatenate(seen)

    def fill(self, rng):
        """The first SIZE worlds. Takes about half a minute, once per policy."""
        self.worlds, self.seen = self.film(self.SIZE, rng)

    def draw(self, n, rng):
        """n worlds with what was seen of them, after replacing the RENEW oldest."""
        worlds, seen = self.film(self.RENEW, rng)
        at = (self.next + np.arange(self.RENEW)) % self.SIZE
        for i, w in zip(at, worlds):
            self.worlds[i] = w
        self.seen[at] = seen
        self.next = (self.next + self.RENEW) % self.SIZE
        pick = rng.integers(0, self.SIZE, n)
        return [self.worlds[i] for i in pick], self.seen[pick]


def noisy_film(path, rng):
    """True states [m, frames, N_STATE] -> what Benchmark v2's camera sees [m, frames, 3], NaN from
    where the object left its view (bench_v2.record, with noise from `rng`)."""
    xy, yaw = path[..., BOX_XY], yaw_of(path[..., BOX_QUAT])
    with np.errstate(invalid="ignore"):
        visible = np.logical_and.accumulate(np.linalg.norm(xy, axis=-1) < LOST_DISTANCE, axis=1)
    unit = np.array([NOISE_XY, NOISE_XY, NOISE_YAW])
    noise = unit * (rng.standard_normal((*yaw.shape, 3)) + rng.standard_normal((len(yaw), 1, 3)))
    return np.where(visible[..., None], np.concatenate([xy, yaw[..., None]], -1) + noise, np.nan)


# --- episodes -----------------------------------------------------------------------------------------
def draw_targets(n, rng):
    distance, way = rng.uniform(*TARGET_DISTANCE, n), rng.uniform(-math.pi, math.pi, n)
    return distance[:, None] * np.stack([np.cos(way), np.sin(way)], 1)


def turned(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)


class Episodes:
    """n episodes side by side, one row each.

    models    one world, or one per row
    settle    None: the object counts as at rest 1 s after each push (practice, as the planner).
              A function state -> state at rest: wait for it (the real test, bench_v2.settle)
    tests     [n, TEST_DIM] what was seen of the test pushes, or None

    Only `look`'s noisy pose enters `observation`. The true state is used for the physics, for the
    score & to put the pusher down: the hand moves along the chosen line until it touches."""

    def __init__(self, sim, models, start, targets, rng, settle=None, tests=None):
        n = len(targets)
        self.sim, self.models, self.targets, self.rng = sim, models, targets, rng
        self.settle, self.tests = settle, tests
        self.states = np.tile(start, (n, 1))
        self.k, self.past = 0, np.zeros((n, N_PUSHES - 1, PAST))
        self.lost = np.zeros(n, bool)
        self.max_offset = planner_config(sim.size).offset[3]
        self.look()

    def look(self):
        noise = self.rng.standard_normal((len(self.states), 3)) * [NOISE_XY, NOISE_XY, NOISE_YAW]
        with np.errstate(invalid="ignore"):
            self.xy = np.nan_to_num(self.states[:, BOX_XY]) + noise[:, :2]
            self.yaw = np.nan_to_num(yaw_of(self.states[:, BOX_QUAT])) + noise[:, 2]

    def distance(self):
        """True distance to the target, m; LOST_DISTANCE if lost (as bench_v2.outcome)."""
        return np.where(self.lost, LOST_DISTANCE, self.sim.error(self.states, self.targets))

    def observation(self):
        to = self.targets - self.xy
        far = np.linalg.norm(to, axis=1)
        self.bearing = np.arctan2(to[:, 1], to[:, 0])
        rel = self.bearing - self.yaw  # which side of the object faces the target
        left = np.zeros((len(to), N_PUSHES))
        left[:, min(self.k, N_PUSHES - 1)] = 1.0
        now = np.stack([far * np.cos(rel) / LENGTH, far * np.sin(rel) / LENGTH, far / LENGTH, np.cos(rel), np.sin(rel),
                        np.log(far / LENGTH + 0.02)], 1)
        parts = [now, left, self.past.reshape(len(to), -1)] + ([] if self.tests is None else [self.tests])
        return np.clip(np.concatenate(parts, 1), -10, 10).astype(np.float32)

    def commands(self, actions):
        """Actions [n, 3] in about [-1, 1] -> (push direction [n, 2], offset m, force N)."""
        a = np.clip(actions, -1, 1)
        angle = self.bearing + MAX_TURN * a[:, 0]
        return np.stack([np.cos(angle), np.sin(angle)], 1), self.max_offset * a[:, 1], newtons(a[:, 2])

    def step(self, actions):
        along, offset, force = self.commands(actions)
        self.shove(self.xy + offset[:, None] * np.stack([-along[:, 1], along[:, 0]], 1), along, force)
        if self.k < N_PUSHES:  # remember it for the next push
            self.past[:, self.k - 1] = self.remember(along, offset, force)

    def shove(self, point, along, force):
        """Push along the line through `point`: touch the object, push, wait, look."""
        side = np.stack([-along[:, 1], along[:, 0]], 1)
        go = np.flatnonzero(~self.lost)
        self.before = self.xy, self.yaw
        if len(go):
            state = self.states[go]
            offset = ((point[go] - state[:, BOX_XY]) * side[go]).sum(1)
            pusher = pusher_start(state, along[go], offset, self.sim.size)
            models = [self.models[i] for i in go] if isinstance(self.models, list) else self.models
            end = self.sim.push(models, state, pusher, force[go, None] * along[go])
            if self.settle is None:
                end[:, VELOCITY] = 0.0
            else:
                end = np.stack([self.settle(models[i] if isinstance(models, list) else models, s)
                                for i, s in enumerate(end)])
            self.states[go] = end
            self.lost[go] = self.sim.error(end, self.targets[go]) >= LOST_DISTANCE
        self.k += 1
        self.look()

    def remember(self, along, offset, force):
        """A push & what it did, relative to the push's direction & as the camera saw it."""
        xy, yaw = self.before
        angle = np.arctan2(along[:, 1], along[:, 0])
        moved = turned(self.xy - xy, -angle) / LENGTH
        spun, rel = wrap_angle(self.yaw - yaw), angle - yaw
        return np.stack([np.cos(rel), np.sin(rel), 4 * offset / footprint(self.sim.size), force_unit(force), *moved.T,
                         np.linalg.norm(moved, axis=1), np.log(np.linalg.norm(moved, axis=1) + 0.02),
                         np.sin(spun), np.cos(spun), np.ones(len(xy))], 1)


def value_of(distance):
    """How good it is to be this far from the target. A push's reward is the gain in this, so an
    episode's rewards add up to value(end) - value(start). The first part asks for "closer" from
    anywhere, the second for precision near the target; it is about SUCCESS_RADIUS wide."""
    return -4.0 * distance + 2.0 * np.exp(-distance / (1.5 * SUCCESS_RADIUS))


# --- the network & PPO ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """PPO's knobs, the same for every arm."""
    episodes: int = 512       # per round
    hidden: int = 128
    rate: float = 1e-3        # learning rate; falls in a straight line to RATE_END of it
    epochs: int = 10
    minibatch: int = 256
    clip: float = 0.2
    max_kl: float = 0.03      # stop a round's updates once the policy has changed this much
    std: tuple = (0.3, 0.3, 0.4)  # how randomly it tries at first, per action
    chunk: int = 64           # episodes simulated at once when each has its own world
    entropy: float = 0.0      # a bonus for staying random (C30's dev runs only; 0 changes nothing)


RATE_END = 0.05
MIN_LOG_STD = math.log(0.005)


def layers(n_in, hidden, n_out, last):
    out = []
    for a, b, gain in ((n_in, hidden, math.sqrt(2)), (hidden, hidden, math.sqrt(2)), (hidden, n_out, last)):
        linear = nn.Linear(a, b)
        nn.init.orthogonal_(linear.weight, gain)
        nn.init.zeros_(linear.bias)
        out += [linear, nn.Tanh()]
    return nn.Sequential(*out[:-1])


class Policy(nn.Module):
    """Observation -> the middle of a bell curve per action. Its width is learned per push."""

    def __init__(self, n_obs, settings=Settings()):
        super().__init__()
        self.mean = layers(n_obs, settings.hidden, 3, 0.01)
        self.log_std = nn.Parameter(torch.log(torch.tensor(settings.std)).repeat(N_PUSHES, 1))

    def forward(self, obs):
        width = self.log_std.clamp(min=MIN_LOG_STD)[obs[:, 6:6 + N_PUSHES].argmax(1)]
        return torch.distributions.Normal(self.mean(obs), width.exp())

    @torch.no_grad()
    def act(self, obs, generator=None):
        """The middle of the curve, or a random draw if a generator is given."""
        d = self(torch.as_tensor(obs))
        a = d.mean if generator is None else d.mean + d.stddev * torch.randn(d.mean.shape, generator=generator)
        return a.numpy(), d.log_prob(a).sum(1).numpy()


def ppo(policy, critic, optimizer, batch, settings, generator):
    """One round of learning from one batch of pushes: obs, actions, log-probabilities, returns.
    `advantage` = how much better the rest of an episode went than the critic expected."""
    obs, actions, old, returns, alive = (torch.as_tensor(b) for b in batch)
    obs, actions, old, returns = obs[alive], actions[alive], old[alive], returns[alive]
    with torch.no_grad():
        advantage = returns - critic(obs)[:, 0]
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    for _ in range(settings.epochs):
        kls = []
        for i in torch.randperm(len(obs), generator=generator).split(settings.minibatch):
            chances = policy(obs[i])
            log_prob = chances.log_prob(actions[i]).sum(1)
            ratio = (log_prob - old[i]).exp()
            gain = torch.minimum(ratio * advantage[i], ratio.clamp(1 - settings.clip, 1 + settings.clip) * advantage[i])
            loss = -gain.mean() + 0.5 * (critic(obs[i])[:, 0] - returns[i]).pow(2).mean()
            if settings.entropy:
                loss = loss - settings.entropy * chances.entropy().sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 1.0)
            optimizer.step()
            kls.append(float((ratio - 1 - (log_prob - old[i])).detach().mean()))
        if np.mean(kls) > settings.max_kl:
            break


# --- practice -----------------------------------------------------------------------------------------------
class Practice:
    """Everything one policy practises on: the object's shape, its world spec & (arm 4) the guess
    its test pushes are sized with. It gets nothing else, so it cannot see the true physics."""

    def __init__(self, shape, spec, guess=None, settings=Settings()):
        self.sim, self.spec, self.settings = ScanSim(shape), spec, settings
        self.pool = WorldPool(self.sim, settings.chunk)
        self.one = self.pool.sim.model_with(*draw_worlds(spec, self.sim.size, 1, None)[0]) if spec["kind"] == "point" else None
        # Every arm practises from the same start: the shape at rest in the planner's own world.
        self.sim.start = b2.rest_state(self.sim.model_with({"friction": 0.5, "mass": 0.3, "com_x": 0.0, "com_y": 0.0},
                                                           mismatch.SAME))
        self.bank = TestPushBank(self.sim, spec, guess, self.pool) if guess is not None else None
        self.n_obs = OBS_DIM + (TEST_DIM if self.bank else 0)

    def close(self):
        self.sim.close()

    def play(self, act, n, rng):
        """n episodes with act(obs) -> (actions, log-probabilities). Returns arrays [n, pushes, ...]:
        obs, actions, log-probabilities, distances after each push (& before the first), & whether
        each push was made (not after a loss)."""
        worlds, tests = ([None] * n, None) if self.one is not None else \
            self.bank.draw(n, rng) if self.bank else (draw_worlds(self.spec, self.sim.size, n, rng), None)
        size, done = n if self.one is not None else self.pool.size, []
        for i in range(0, n, size):
            some = worlds[i:i + size]
            models = self.one if self.one is not None else self.pool.fill(some)
            e = Episodes(self.sim, models, self.sim.start, draw_targets(len(some), rng), rng,
                         tests=None if tests is None else tests[i:i + size])
            rows, distances = [], [e.distance()]
            for _ in range(N_PUSHES):
                alive, obs = ~e.lost, e.observation()
                actions, log_prob = act(obs)
                e.step(actions.astype(float))
                distances.append(e.distance())
                rows.append((obs, actions, log_prob, alive))
            done.append([np.stack(x, 1) for x in (*zip(*rows), distances)])
        return [np.concatenate(x) for x in zip(*done)]


def curve_point(distances):
    """An episode's score: where the object ended."""
    end = distances[:, -1]
    return {"success": float((end < SUCCESS_RADIUS).mean()), "lost": float((end >= LOST_DISTANCE).mean()),
            "mean": float(end.mean()), "median": float(np.median(end))}


CHECK = 200     # episodes per point of the learning curve, in the practice world, without random tries
SNAPSHOTS = 20  # evenly over the pushes


def train(shape, spec, pushes, seed, path=None, guess=None, settings=Settings(), snapshots=SNAPSHOTS, stop_after=None):
    """Practise for `pushes` pushes. Returns {"curve", "policies", ...}: one entry per snapshot, each
    with the pushes made so far, its score in the PRACTICE world & the network's weights. With a
    path it is saved at every snapshot & a stopped run goes on from the last one, with the same
    result as an unbroken one. stop_after: seconds, for timing."""
    torch.set_num_threads(1)
    practice = Practice(shape, spec, guess, settings)
    try:
        torch.manual_seed(seed)
        policy, critic = Policy(practice.n_obs, settings), layers(practice.n_obs, settings.hidden, 1, 1.0)
        optimizer = torch.optim.Adam([*policy.parameters(), *critic.parameters()], lr=settings.rate, eps=1e-5)
        rng, tries = np.random.default_rng([24, seed]), torch.Generator().manual_seed(seed)
        out = {"pushes": 0, "round": 0, "seconds": 0.0, "curve": [], "policies": [], "done": False}
        rounds = max(1, round(pushes / (settings.episodes * N_PUSHES)))
        if path and os.path.exists(path):
            out = torch.load(path, weights_only=False)
            if out["done"]:
                return out
            state = out.pop("state")
            policy.load_state_dict(state["policy"]), critic.load_state_dict(state["critic"])
            optimizer.load_state_dict(state["optimizer"]), tries.set_state(state["tries"])
            rng.bit_generator.state = state["rng"]
            if practice.bank:
                for name, v in state["bank"].items():
                    setattr(practice.bank, name, v)
        elif practice.bank:
            practice.bank.fill(rng)  # before the clock starts, so a short timing is not mostly this
        marks = {round(rounds * (i + 1) / snapshots) for i in range(snapshots)}
        began, before = time.perf_counter(), out["seconds"]
        while out["round"] < rounds:
            for group in optimizer.param_groups:
                group["lr"] = settings.rate * (1 - (1 - RATE_END) * out["round"] / rounds)
            obs, actions, log_prob, alive, distances = practice.play(lambda o: policy.act(o, tries), settings.episodes, rng)
            values = value_of(distances)
            returns = (values[:, -1:] - values[:, :-1]).astype(np.float32)  # rewards still to come
            ppo(policy, critic, optimizer, [x.reshape(-1, *x.shape[2:]) for x in (obs, actions, log_prob, returns, alive)],
                settings, tries)
            out["round"] += 1
            out["pushes"] += int(alive.sum())
            out["seconds"] = before + time.perf_counter() - began
            if out["round"] in marks:
                check = practice.play(policy.act, CHECK, np.random.default_rng([25, seed]))[-1] if practice.bank is None \
                    else practice.play(policy.act, CHECK, rng)[-1]
                out["curve"].append({"pushes": out["pushes"], **curve_point(check),
                                     "std": policy.log_std.detach().exp().tolist()})
                out["policies"].append({k: v.clone() for k, v in policy.state_dict().items()})
                out["test_pushes"] = practice.bank.pushes if practice.bank else 0
                out["done"] = out["round"] >= rounds
                if path:
                    save(out, path, policy, critic, optimizer, rng, tries, practice.bank)
            if stop_after and out["seconds"] > stop_after:
                break
        return out
    finally:
        practice.close()


def save(out, path, policy, critic, optimizer, rng, tries, bank):
    """In one move, so that a stopped run never leaves half a file."""
    state = {} if out["done"] else {"state": {
        "policy": policy.state_dict(), "critic": critic.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": rng.bit_generator.state, "tries": tries.get_state(),
        "bank": {k: getattr(bank, k) for k in ("worlds", "seen", "next", "pushes")} if bank else None}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({**out, **state}, path + ".part")
    os.replace(path + ".part", path)


def load_policy(weights, settings=Settings()):
    policy = Policy(weights["mean.0.weight"].shape[1], settings)
    policy.load_state_dict(weights)
    return policy


# --- the test ------------------------------------------------------------------------------------------------
def at_rest(model, state):
    return b2.settle(model, state)[0]


def score(policy, sim, model, start, targets, seed, tests=None):
    """The policy in one (real) world, no random tries, waiting for rest after each push. Returns the
    final distances [n] m. The looks' noise depends on `seed` only, so all policies get the same."""
    e = Episodes(sim, model, start, targets, np.random.default_rng([26, seed]), at_rest,
                 None if tests is None else np.tile(tests, (len(targets), 1)))
    for _ in range(N_PUSHES):
        e.step(policy.act(e.observation())[0].astype(float))
    return e.distance()
