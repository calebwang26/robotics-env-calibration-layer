"""Editors & rivals for the simulated gantry rig (tracker item A22).

Rules: `docs/a22_rules.md`; the rig: `payoff/gantry.py`. Four editors with
`editor/model.py` unchanged: E0 reads camera & commanded path only; E80, E320 &
E1000 also read the force, sampled that many times a second.

Choices the rules leave open:

    inputs       x & y in decimeters, angle in radians, commanded tip x & y in mm,
                 force as asinh(F / 0.05 N) / 5: forces run from 0.05 to over 20 N, &
                 this keeps the small ones readable
    failed push  a push that tips the box or blows up, in the true or the first-guess
                 world, is redrawn alone; after MAX_REDRAWS in a row the object is
                 redrawn as well. In a calibrator's own simulated worlds nothing can
                 be redrawn: a pose that is not a number reads as the start pose
    CMA-ES       starts from the same first guess as the editors, step 0.3 of each
                 range, 16 worlds a generation
    hand formula uses frames that lie wholly in the steady or the speeding-up part;
                 force while speeding up minus steady force = (mass + tip) x a. With no
                 speeding-up frames, mass is the middle of its range, & friction is still
                 the steady force over that mass; with no steady ones both are the middle
"""

import math
import multiprocessing as mp
import os

import numpy as np

from payoff import gantry as g
from payoff.editor import C6Space, context, to_params

SPACE = C6Space(friction_low=0.1, friction_high=1.2, mass_low=0.05, mass_high=1.0, com_limit=0.2)
MIDDLE = SPACE.from_unit(np.full(4, 0.5))
EDITORS = {"E0": None, "E80": 80, "E320": 320, "E1000": 1000}  # readings a second

N_PUSH = 5
SIDES, HEIGHT = (0.04, 0.15), (0.03, 0.08)   # m
SPEED = (0.05, 0.2)                          # m/s
ACCEL = (0.5, 3.0)                           # m/s^2
OFFSET_SHARE = 0.4                           # of the box's y side
YAW = math.radians(20)
CLOSE_SHARE = 1 / 3
CLOSE_SPREAD = (0.01, 0.15)

POSE_NOISE = np.array([0.001, 0.001, math.radians(1)])  # m, m, rad, per frame
FORCE_NOISE = 0.02     # N per reading
FORCE_ZERO = 0.02      # N per push
FORCE_SCALE = 0.01     # per calibration
LOSS_CAP = 100.0

POSE_SCALE = np.array([10.0, 10.0, 1.0])
ACT_SCALE = 1000.0
FORCE_KNEE, FORCE_DIV = 0.05, 5.0

ROUNDS = 5
CMA_WORLDS, CMA_POP, CMA_STEP = 608, 16, 0.3
GRAVITY = 9.81
CHUNK = 500
MAX_REDRAWS = 20


def dims(rate):
    return dict(obs_dim=3 if rate is None else 4, act_dim=2, n_steps=g.N_FRAMES,
                n_push=N_PUSH, ctx_dim=3)


# ---- drawing -----------------------------------------------------------------------

def sample_size(rng):
    return np.array([*rng.uniform(*SIDES, 2), rng.uniform(*HEIGHT)])


def sample_pushes(rng, size, n, accel):
    return g.Pushes(rng.uniform(*SPEED, n), rng.uniform(-1, 1, n) * OFFSET_SHARE * size[1],
                    rng.uniform(-YAW, YAW, n), accel)


def first_guess(rng, truth_unit):
    if rng.uniform() < CLOSE_SHARE:
        spread = math.exp(rng.uniform(*np.log(CLOSE_SPREAD)))
        return np.clip(truth_unit + spread * rng.normal(size=4), 0, 1)
    return rng.uniform(size=4)


def good_pushes(rng, sim, size, n, accel, worlds):
    """n pushes that work in every one of `worlds` [(params, reality)]. Returns
    (pushes, [recording frames per world], redrawn), pushes None if it gave up."""
    pushes = sample_pushes(rng, size, n, accel)
    recs = [sim.record(p, pushes, r) for p, r in worlds]
    frames, redrawn = [r.frames for r in recs], 0
    bad = ~np.all([r.ok for r in recs], axis=0)
    for _ in range(MAX_REDRAWS):
        if not bad.any():
            return pushes, frames, redrawn
        idx = np.flatnonzero(bad)
        redrawn += len(idx)
        new = sample_pushes(rng, size, len(idx), accel)
        for name in ("speed", "offset", "yaw"):
            getattr(pushes, name)[idx] = getattr(new, name)
        recs = [sim.record(p, new, r) for p, r in worlds]
        for f, r in zip(frames, recs):
            f[idx] = r.frames
        bad[idx] = ~np.all([r.ok for r in recs], axis=0)
    return None, None, redrawn


def add_noise(rng, frames):
    """Camera & sensor noise on noise-free frames [k, N_FRAMES, N_CHANNELS] of one calibration."""
    out = np.array(frames, dtype=float)
    out[..., g.POSE] += POSE_NOISE * rng.normal(size=out[..., g.POSE].shape)
    scale = 1 + FORCE_SCALE * rng.normal()
    zero = FORCE_ZERO * rng.normal(size=(len(out), 1))
    for rate, c in g.FORCE.items():
        per_frame = FORCE_NOISE / np.sqrt(g.readings_per_frame(rate))
        out[..., c] = scale * out[..., c] + zero + per_frame * rng.normal(size=out.shape[:2])
    return out


# ---- what the editors read -------------------------------------------------------------

def channels(rate):
    return [0, 1, 2] if rate is None else [0, 1, 2, g.FORCE[rate]]


def observed(frames, rate):
    """Frames [..., N_CHANNELS] in m, rad & N -> the editor's inputs [..., 3 or 4]."""
    x = np.nan_to_num(np.asarray(frames, dtype=float)[..., channels(rate)], posinf=0.0, neginf=0.0)
    x[..., :3] *= POSE_SCALE
    if rate is not None:
        x[..., 3] = np.arcsinh(x[..., 3] / FORCE_KNEE) / FORCE_DIV
    return x.astype(np.float32)


def actions(size, pushes):
    """The commanded tip x & y at each frame [k, N_FRAMES, 2], in mm."""
    out = np.zeros((len(pushes), g.N_FRAMES, 2), dtype=np.float32)
    for i, (v, o, y) in enumerate(zip(pushes.speed, pushes.offset, pushes.yaw)):
        out[i, :, 0] = ACT_SCALE * (g.touching_x(size, o, y) + g.carriage(g.frame_times(), v, pushes.accel)[0])
        out[i, :, 1] = ACT_SCALE * o
    return out


def training_noise(rate):
    """The rules' noise for editor.train, new every batch, on the editor's scaled inputs."""
    import torch
    count = None if rate is None else g.readings_per_frame(rate)

    def noise(obs):
        like = dict(dtype=obs.dtype, device=obs.device)
        b, k = obs.shape[:2]
        pose = obs[..., :3] + torch.as_tensor(POSE_NOISE * POSE_SCALE, **like) * torch.randn_like(obs[..., :3])
        if rate is None:
            return pose
        force = torch.sinh(obs[..., 3] * FORCE_DIV) * FORCE_KNEE
        per_frame = torch.as_tensor(FORCE_NOISE / np.sqrt(count), **like)
        force = (force * (1 + FORCE_SCALE * torch.randn(b, 1, 1, **like))
                 + FORCE_ZERO * torch.randn(b, k, 1, **like) + per_frame * torch.randn_like(force))
        return torch.cat([pose, (torch.asinh(force / FORCE_KNEE) / FORCE_DIV)[..., None]], -1)

    return noise


# ---- training pairs --------------------------------------------------------------------

KEYS = ("theta_nom", "theta_real", "size", "nom", "real", "actions")


def make_pairs(args):
    """Worker: n noise-free pairs from their own random stream."""
    seed, job, n, timestep = args
    rng = np.random.default_rng([0, seed, job, 22])
    out, redrawn, dropped = {k: [] for k in KEYS}, 0, 0
    while len(out["size"]) < n:
        size, truth_u = sample_size(rng), rng.uniform(size=4)
        nominal, truth = SPACE.from_unit(first_guess(rng, truth_u)), SPACE.from_unit(truth_u)
        accel = math.exp(rng.uniform(*np.log(ACCEL)))
        sim = g.Gantry(size, timestep)
        try:
            pushes, frames, bad = good_pushes(rng, sim, size, N_PUSH, accel, [
                (to_params(nominal, size), g.SAME), (to_params(truth, size), g.SAME)])
        finally:
            sim.close()
        redrawn += bad
        if pushes is None:
            dropped += 1
            continue
        for k, v in zip(KEYS, (nominal, truth, size, *frames, actions(size, pushes))):
            out[k].append(v)
    ds = {k: np.array(v, dtype=np.float32) for k, v in out.items()}
    return {**ds, "redrawn": np.array([redrawn]), "dropped": np.array([dropped])}


def generate(n, seed=0, workers=22, timestep=g.TIMESTEP):
    """Same (n, seed, timestep) gives the same pairs for any number of workers."""
    jobs = [(seed, j, min(CHUNK, n - j * CHUNK), timestep) for j in range(math.ceil(n / CHUNK))]
    workers = min(workers or os.cpu_count(), len(jobs))
    if workers == 1:
        parts = [make_pairs(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(make_pairs, jobs, chunksize=1)
    ds = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    return {**ds, **{k: sum(int(p[k][0]) for p in parts) for k in ("redrawn", "dropped")}}


def train_editor(ds, rate, epochs=30, seed=0, verbose=True):
    from editor.train import train
    raw = {"theta_nom": ds["theta_nom"], "theta_real": ds["theta_real"], "actions": ds["actions"],
           "obs_nom": observed(ds["nom"], rate), "obs_real": observed(ds["real"], rate),
           "context": context(ds["size"])}
    return train(raw, setup=SPACE, epochs=epochs, batch=256, lr=3e-4, seed=seed, verbose=verbose,
                 augment=training_noise(rate), random_pushes=True, dims=dims(rate))


# ---- calibrating -----------------------------------------------------------------------

def loss_of(frames, real, rate):
    """The rules' loss: squared residuals over their noise, each capped at LOSS_CAP,
    summed over what is measured & averaged over frames & pushes."""
    noise = np.array([*POSE_NOISE] + ([] if rate is None else [FORCE_NOISE]))
    c = channels(rate)
    with np.errstate(over="ignore", invalid="ignore"):
        sq = ((np.asarray(frames)[..., c] - np.asarray(real)[..., c]) / noise) ** 2
    return float(np.minimum(np.nan_to_num(sq, nan=LOSS_CAP, posinf=LOSS_CAP), LOSS_CAP).sum(-1).mean())


def simulate(sim, theta, pushes):
    return sim.record(to_params(theta, sim.size), pushes).frames


def calibrate(editor, rate, sim, pushes, real, start, rounds=ROUNDS):
    """Self-correction from `start` on the noisy recording `real`; keeps the round
    that fits it best. Simulates rounds + 1 worlds."""
    base = {"obs_real": observed(real, rate)[None], "actions": actions(sim.size, pushes)[None],
            "context": context(sim.size)[None]}
    cur, best, best_loss = SPACE.clip(start), None, np.inf
    frames = simulate(sim, cur, pushes)
    for _ in range(rounds):
        unit, _ = editor.predict_unit({**base, "obs_nom": observed(frames, rate)[None],
                                       "theta_nom": cur[None].astype(np.float32)})
        cur = SPACE.from_unit(np.clip(unit[0], 0, 1))
        frames = simulate(sim, cur, pushes)
        loss = loss_of(frames, real, rate)
        if best is None or loss < best_loss:
            best, best_loss = cur, loss
    return best


def cma_es(sim, pushes, real, start, rate=80, seed=0, worlds=CMA_WORLDS):
    import cma
    es = cma.CMAEvolutionStrategy(SPACE.to_unit(SPACE.clip(start)), CMA_STEP, {
        "bounds": [0, 1], "seed": seed + 1, "verbose": -9, "popsize": CMA_POP, "maxfevals": worlds})
    while not es.stop():
        units = es.ask()
        es.tell(units, [loss_of(simulate(sim, SPACE.from_unit(u), pushes), real, rate) for u in units])
    return SPACE.from_unit(np.clip(es.result.xbest, 0, 1))


def hand_formula(pushes, real, rate=80):
    """Mass & friction without a simulator. Returns (theta, had steady frames, had
    speeding-up frames)."""
    end = g.frame_times()
    start = end - g.FRAME
    steady, extra = [], []
    force = np.asarray(real)[..., g.FORCE[rate]]
    for f, speed in zip(force, pushes.speed):
        v = min(speed, math.sqrt(pushes.accel * g.TRAVEL))
        ramp = v / pushes.accel
        cruise_end = g.TRAVEL / v
        s = f[(start >= ramp) & (end <= cruise_end)]
        steady.extend(s)
        if len(s):
            extra.extend(f[end <= ramp] - s.mean())
    friction, mass = MIDDLE[:2]
    if extra:
        mass = np.clip(np.mean(extra) / pushes.accel - g.TIP_MASS, SPACE.mass_low, SPACE.mass_high)
    if steady:
        friction = np.mean(steady) / (mass * GRAVITY)
    return SPACE.clip([friction, mass, 0.0, 0.0]), bool(steady), bool(extra)
