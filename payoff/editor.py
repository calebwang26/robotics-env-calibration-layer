"""Part A's editor in C6's pushing world.

The editor of `editor/model.py` was trained in `envs/push_box.py`, whose pusher,
friction cone & test pushes differ from C6's (`payoff/env.py`, `payoff/calibrate.py`),
& whose box is always 12 x 8 x 6 cm. There it fails: its first mass estimate is
62% off where it is 4% off in its own scene. So this file trains it again in
C6's world, with C6's own test pushes:

    objects      sizes like YCB's (5 to 28 cm long, down to 8 mm thin), density
                 50 to 4,000 kg/m^3 (mass 3 g to 10 kg), friction 0.1 to 1.2,
                 center of mass within 30% of each side from the middle
    first guess  C6's defaults (a fifth of the objects) or a guess with the
                 errors Part B makes (envs/setup.py, PART_B "mixed_b17"); a third
                 of the pairs instead get a close guess, as in self-correction
    pushes       payoff.calibrate.plan_pushes, sized to the first guess: 5 per
                 object, of which training keeps the first 1 to 5
    recording    the box's x, y & angle every 0.04 s for 1 s, & whether it is
                 still in view. Camera noise is added during training.

The center of mass is learned as a share of each side, so the editor's numbers
mean the same for every size; the object's size is an input.

`EditorCalibrator` has the same inputs & output as `CmaCalibrator`, so C6 can
use either (`payoff/real_objects.py`, Row.editor).
"""

import math
import multiprocessing as mp
import os
from dataclasses import dataclass, replace

import numpy as np

from estimates import ObjectEstimate, ParamEstimate
from payoff import mismatch
from payoff.calibrate import NAMES, OBSERVE_EVERY, box_paths, path_loss, plan_pushes
from payoff.env import BOX_ID, LOST_DISTANCE, MAX_FORCE, PUSH_SECONDS, PUSH_TOTAL_SECONDS, Simulator

N_PUSH = 5
N_FRAMES = 25   # 1 s every 0.04 s: PUSH_TOTAL_SECONDS / (OBSERVE_EVERY * timestep)
OBS_DIM = 5     # box x, y, sin(angle), cos(angle), in view (1) or not (0)
ACT_DIM = 5     # push direction x, y & strength while the force is on; pusher start x, y
CTX_DIM = 3     # log of the object's three sides
DIMS = dict(obs_dim=OBS_DIM, act_dim=ACT_DIM, n_steps=N_FRAMES, n_push=N_PUSH, ctx_dim=CTX_DIM)
TIMESTEP = 0.005  # payoff/env.py's, through scenes/builder.py
FORCE_FRAMES = round(PUSH_SECONDS / (OBSERVE_EVERY * TIMESTEP))  # frames with the force on
assert N_FRAMES == round(PUSH_TOTAL_SECONDS / (OBSERVE_EVERY * TIMESTEP))

DEFAULTS = {"mass": 0.65, "friction": 0.38}  # C6's "defaults" (payoff/experiment.py)
DEFAULT_SHARE = 0.2
CLOSE_SHARE = 1 / 3
COM_TRUE = 0.3  # the true center of mass is within this share of each side


@dataclass(frozen=True)
class C6Space:
    """The editor's four numbers & their scaling: friction, mass, & the center of
    mass as a share of each side. Ranges are those of CmaCalibrator."""

    friction_low: float = 0.1
    friction_high: float = 1.2
    mass_low: float = 0.003
    mass_high: float = 10.0
    com_limit: float = 0.45  # COM_MAX_FRACTION / 2: the scene builder's limit

    @property
    def low(self):
        return np.array([self.friction_low, self.mass_low, -self.com_limit, -self.com_limit])

    @property
    def high(self):
        return np.array([self.friction_high, self.mass_high, self.com_limit, self.com_limit])

    log_params = (0, 1)

    def to_unit(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        u = (theta - self.low) / (self.high - self.low)
        for i in self.log_params:
            u[..., i] = np.log(theta[..., i] / self.low[i]) / np.log(self.high[i] / self.low[i])
        return u

    def from_unit(self, u):
        u = np.asarray(u, dtype=np.float64)
        theta = self.low + u * (self.high - self.low)
        for i in self.log_params:
            theta[..., i] = self.low[i] * (self.high[i] / self.low[i]) ** u[..., i]
        return theta

    def clip(self, theta):
        return np.clip(theta, self.low, self.high)


SPACE = C6Space()


def to_params(theta, size):
    """[friction, mass, com_x share, com_y share] -> the scene's parameter dict."""
    f, m, cx, cy = (float(v) for v in theta)
    return {"friction": f, "mass": m, "com_x": cx * size[0], "com_y": cy * size[1]}


def from_estimate(estimate, size):
    """An estimate's means as the editor's four numbers, inside its ranges."""
    p = estimate.params
    return SPACE.clip([p["friction"].mean, p["mass"].mean,
                       p["com_x"].mean / size[0], p["com_y"].mean / size[1]])


def as_estimate(theta, size, std=None, note="default"):
    std = np.zeros(4) if std is None else std
    units = ("dimensionless", "kg", "m", "m")
    scale = (1, 1, size[0], size[1])
    return ObjectEstimate(id=BOX_ID, dimensions_m=tuple(float(s) for s in size), params={
        n: ParamEstimate(float(v * k), float(s * k), u, "default" if note == "default" else "calibration",
                         note=None if note == "default" else note)
        for n, v, s, k, u in zip(NAMES, theta, std, scale, units)})


def sample_object(rng):
    """(size [3], true theta [4]) of a random object lying on its largest face."""
    length = math.exp(rng.uniform(math.log(0.05), math.log(0.28)))
    width = max(length * math.exp(rng.uniform(math.log(0.06), 0.0)), 0.008)
    height = max(width * math.exp(rng.uniform(math.log(0.25), 0.0)), 0.008)
    size = (length, width, min(height, width))
    density = math.exp(rng.uniform(math.log(50.0), math.log(4000.0)))
    mass = float(np.clip(density * np.prod(size), SPACE.mass_low, SPACE.mass_high))
    friction = math.exp(rng.uniform(math.log(SPACE.friction_low), math.log(SPACE.friction_high)))
    com = rng.uniform(-COM_TRUE, COM_TRUE, 2)
    return np.array(size), np.array([friction, mass, *com])


def first_guess(rng, theta):
    """What is believed before any test push: C6's defaults, or Part B's kind of error."""
    from envs.setup import PART_B
    kinds = PART_B["mixed_b17"]
    b = kinds[rng.integers(len(kinds))]
    use_defaults, noise = rng.uniform() < DEFAULT_SHARE, rng.normal(size=2)
    if use_defaults:
        guess = [DEFAULTS["friction"], DEFAULTS["mass"], 0.0, 0.0]
    else:
        friction = math.exp(b.fric_at_1 + b.fric_slope * math.log(theta[0]) + b.fric_std * noise[1])
        guess = [friction, theta[1] * math.exp(b.mass_bias + b.mass_std * noise[0]), 0.0, 0.0]
    return SPACE.clip(guess)


def close_guess(rng, theta):
    """Near the truth: off by 0.01 to 0.15 of each range, as in envs/setup.py."""
    spread = math.exp(rng.uniform(math.log(0.01), math.log(0.15)))
    return SPACE.from_unit(np.clip(SPACE.to_unit(theta) + spread * rng.normal(size=4), 0, 1))


def recording(pose):
    """Box poses [..., frames, 3] (NaN once out of view) -> obs [..., frames, 5].
    Frames out of view repeat the last pose seen & are flagged 0."""
    pose = np.asarray(pose, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(pose).all(-1) & (np.linalg.norm(pose[..., :2], axis=-1) < LOST_DISTANCE)
    visible = np.logical_and.accumulate(inside, axis=-1)  # once out, out for good
    seen = visible.sum(-1)
    last = np.minimum(np.arange(pose.shape[-2]), np.maximum(seen - 1, 0)[..., None])
    held = np.take_along_axis(np.nan_to_num(pose), last[..., None], axis=-2)
    held[seen == 0] = 0.0  # never seen: nothing to hold
    return np.concatenate([held[..., :2], np.sin(held[..., 2:]), np.cos(held[..., 2:]),
                           visible[..., None]], -1).astype(np.float32)


def push_features(pushes):
    """The commands as editor actions [k, frames, 5]."""
    force = pushes.force_xy * np.minimum(1.0, MAX_FORCE / np.maximum(
        np.linalg.norm(pushes.force_xy, axis=1, keepdims=True), 1e-9))
    size = np.linalg.norm(force, axis=1)
    out = np.zeros((len(force), N_FRAMES, ACT_DIM), dtype=np.float32)
    out[:, :FORCE_FRAMES, :2] = (force / np.maximum(size, 1e-9)[:, None])[:, None]
    out[:, :FORCE_FRAMES, 2] = (np.log(np.maximum(size, 1e-3)) / 3)[:, None]
    out[:, :, 3:] = 5 * pushes.pusher_xy[:, None]
    return out


def context(size):
    return np.log(np.asarray(size, dtype=np.float32) / 0.1)


def context_of(sim):
    """The editor's context in this world: the box's size, or a scan world's own
    (payoff/scan_world.py, `ScanSim.editor_context`: size & shape, C12)."""
    own = getattr(sim, "editor_context", None)
    return context(sim.size) if own is None else np.asarray(own, dtype=np.float32)


def pad(x, n=N_PUSH):
    """Pushes [k, ...] -> [n, ...] with zeros after the last."""
    out = np.zeros((n, *x.shape[1:]), dtype=np.float32)
    out[:len(x)] = x
    return out


SPLITS = {"train": 0, "test": 1}
CHUNK = 500


def make_pairs(args):
    """Worker: n pairs from their own random stream. gap=True records the "real"
    paths in a reality drawn from payoff.mismatch's training ranges (A18), from a
    stream of its own, so the objects, guesses & pushes are those of gap=False."""
    split, seed, job, n, gap = args
    rng = np.random.default_rng([SPLITS[split], seed, job, 6])
    gap_rng = np.random.default_rng([SPLITS[split], seed, job, 7])
    keys = ("theta_nom", "theta_real", "size", "obs_nom", "obs_real", "actions", "pusher_xy", "force_xy")
    out = {k: [] for k in keys}
    for _ in range(n):
        size, theta = sample_object(rng)
        guess = first_guess(rng, theta)
        sim = Simulator(nthread=1, size=tuple(size))
        try:
            pushes = plan_pushes(sim, as_estimate(guess, size), N_PUSH, rng)
            nominal = close_guess(rng, theta) if rng.uniform() < CLOSE_SHARE else guess
            reality = mismatch.sample(gap_rng) if gap else None
            models = [sim.model_with(to_params(nominal, size)), sim.model_with(to_params(theta, size), reality)]
            paths = box_paths(sim, models, pushes)
        finally:
            sim.close()
        for k, v in zip(keys, (nominal, theta, size, recording(paths[0]), recording(paths[1]),
                               push_features(pushes), pushes.pusher_xy, pushes.force_xy)):
            out[k].append(v)
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}


def generate(n, seed=0, split="train", workers=None, gap=False):
    """Same (n, seed, split, gap) gives the same pairs on any machine. Recordings
    are noise-free; add noise with envs.noise. gap=True: the "real" recordings come
    from a world that differs from the simulator (payoff/mismatch.py, A18)."""
    jobs = [(split, seed, j, CHUNK, gap) for j in range(math.ceil(n / CHUNK))]
    workers = min(workers or os.cpu_count(), len(jobs))
    if workers == 1:
        parts = [make_pairs(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(make_pairs, jobs)
    ds = {k: np.concatenate([p[k] for p in parts])[:n] for k in parts[0]}
    ds["context"] = context(ds["size"])
    return ds


class EditorCalibrator:
    """calibrate(estimate, pushes) -> estimate, with Part A's editor.

    Predict from the estimate, simulate the test pushes with the prediction,
    predict again from that comparison, `rounds` times. Keeps the round whose
    simulation is closest to the recording (payoff.calibrate.path_loss), which
    needs no ground truth. Simulates rounds + 1 worlds, each through every push.

    keep_start=True (C16) lets the starting estimate compete too: its simulation is
    the first one made anyway, so this costs nothing, & the answer can then never
    fit the recording worse than the start did. If the start wins, the estimate's
    own means & stds come back (inside the editor's ranges). `kept_start` says so.
    Off by default, which is C6's behaviour.
    """

    def __init__(self, sim, editor, rounds=5, keep_start=False):
        import torch
        torch.set_num_threads(1)  # C6 runs one process per core
        self.sim, self.editor, self.rounds = sim, editor, rounds
        self.keep_start, self.kept_start = keep_start, False
        self.worlds_used = 0

    def __call__(self, estimate, pushes):
        size, k = self.sim.size, len(pushes.force_xy)
        cur = from_estimate(estimate, size)
        base = {"obs_real": pad(recording(pushes.seen))[None], "actions": pad(push_features(pushes))[None],
                "context": context_of(self.sim)[None], "push_mask": (np.arange(N_PUSH) < k)[None]}
        best, best_loss, best_std = None, np.inf, None
        paths = box_paths(self.sim, [self.sim.model_with(to_params(cur, size))], pushes)
        if self.keep_start:
            best, best_loss = cur, path_loss(paths, pushes.seen)[0]
        for _ in range(self.rounds):
            ds = {**base, "obs_nom": pad(recording(paths[0]))[None], "theta_nom": cur[None].astype(np.float32)}
            unit, unit_std = self.editor.predict_unit(ds)
            cur = SPACE.from_unit(np.clip(unit[0], 0, 1))
            paths = box_paths(self.sim, [self.sim.model_with(to_params(cur, size))], pushes)
            loss = path_loss(paths, pushes.seen)[0]
            if loss < best_loss:
                best, best_loss, best_std = cur, loss, unit_std[0]
        self.worlds_used = self.rounds + 1
        self.kept_start = best_std is None
        if self.kept_start:
            std = np.array([estimate.params[n].std for n in NAMES]) / [1, 1, size[0], size[1]]
            note = (f"the starting estimate: no round of Part A's editor on {k} pushes fitted "
                    "better; std is the starting estimate's own")
            return replace(estimate, params={**estimate.params, **as_estimate(best, size, std, note).params})
        std = best_std * (SPACE.high - SPACE.low)
        for i in SPACE.log_params:
            std[i] = best_std[i] * best[i] * math.log(SPACE.high[i] / SPACE.low[i])
        note = f"Part A's editor on {k} pushes, best of {self.rounds} rounds; std is the editor's own"
        calibrated = as_estimate(best, size, std, note)
        return replace(estimate, params={**estimate.params, **calibrated.params})
