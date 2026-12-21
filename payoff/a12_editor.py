"""Part A's editor in C13's replay scene: real MIT Push pushes (A12).

Rules: `docs/a12_rules.md` (committed before any training or scoring).

C13 (`payoff/bench_c13.py`) replays MIT Push's real pushes of rect1 on plywood
in MuJoCo (`envs/planar_replay.py`), with a pusher that follows the robot's
recorded path. This file trains `editor/model.py` (unchanged code) for that
scene & calibrates with it:

    numbers      C13's four (`bench_c13.FIT_B`): object-table friction &
                 pusher-object friction (0.05 to 1.5, log scale), center of mass
                 x & y (within +-40.5 mm). The mass is known (837 g)
    reads        per push & frame (C13's 10 frames): the object's x & y in cm &
                 angle in 0.1 rad, the pusher's x & y in mm, all in the object's
                 start frame. Only rescaled so the inputs are around 1
    training     true numbers drawn evenly over the search box; first guess
                 MuJoCo's defaults (a fifth), close to the truth (a third) or
                 drawn like the truth; 5 recorded pusher paths of random side-0
                 push types (the robot's commands only, never a recorded outcome);
                 both worlds replayed; camera noise added to the "real" one
    calibrating  5 rounds of self-correction, keep the round that fits the
                 training pushes best (C13's loss): 6 simulated worlds

A17's force-driven editor cannot be used in this position-controlled scene, so
this is a new editor with the same model code & recipe.
"""

import math
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace

import numpy as np

from envs.planar_replay import replay
from payoff import bench_c13 as c13
from physest.datasets import mitpush as mp

SPEC = c13.FIT_B
NAMES = [s[0] for s in SPEC]       # table_friction, pusher_friction, com_x, com_y
N_PUSH = c13.K_TRAIN               # 5
N_FRAMES = c13.N_FRAMES            # 10
OBS_SCALE = np.array([100.0, 100.0, 10.0])  # m, m, rad -> cm, cm, 0.1 rad
ACT_SCALE = 1000.0                 # pusher m -> mm (the model divides actions by 20)
DIMS = dict(obs_dim=3, act_dim=2, n_steps=N_FRAMES, n_push=N_PUSH, ctx_dim=0)

DEFAULT_SHARE = 1 / 5
CLOSE_SHARE = 1 / 3
NOISE_MAX = np.array([0.05, 0.05, math.radians(0.5) * 10])  # 0.5 mm & 0.5 deg, in OBS units
ROUNDS = 5
CHUNK = 500


@dataclass(frozen=True)
class ReplaySpace:
    """The editor's four numbers & their scaling: `bench_c13.FIT_B`'s ranges, log
    for the two frictions. Same interface as envs.setup.Setup & payoff.editor.C6Space."""

    @property
    def low(self):
        return np.array([s[1] for s in SPEC])

    @property
    def high(self):
        return np.array([s[2] for s in SPEC])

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


SPACE = ReplaySpace()
DEFAULTS = np.array([c13.DEFAULTS[n] for n in NAMES])                        # (a)/(b)'s start
MEASURED = np.array([c13.MEASURED["table_friction"], c13.MEASURED["pusher_friction"], 0.0, 0.0])
MIDDLE = SPACE.from_unit(np.array([0.5, 0.5, 0.5, 0.5]))                     # (g)


def params(theta):
    return dict(zip(NAMES, (float(v) for v in theta)))


_cone = "pyramidal"  # the calibrators' friction cone, C13's; see calibrator_cone


@contextmanager
def calibrator_cone(cone):
    """Within this block, every calibrator's simulator uses this friction cone (A21's rerun)."""
    global _cone
    before, _cone = _cone, cone
    try:
        yield
    finally:
        _cone = before


def world(theta):
    """theta [4] -> (Body, Contact), as condition (b)'s worlds."""
    body, contact = c13.world(params(theta), False)
    return body, replace(contact, cone=_cone)


def poses(theta, tips):
    """Object poses [k, N_FRAMES, 3] (m, m, rad) of the pushes `tips` (recorded
    pusher paths) in the world of theta, at C13's frames. NaN if blown up."""
    body, contact = world(theta)
    return np.stack([safe_replay(body, contact, tip, frames_of(tip)) for tip in tips])


def safe_replay(body, contact, tip, frames):
    """planar_replay.replay, but a MuJoCo engine error (e.g. "Could not allocate
    memory" when a world's contacts overflow MuJoCo's arena) counts as blown up:
    NaN rows. Crash fix found while generating pairs (stated in RESULTS.md)."""
    try:
        return replay(body, contact, tip, frames)
    except ValueError as err:
        if "engine error" not in str(err):
            raise
        return np.full((len(frames), 3), np.nan)


def frames_of(tip):
    return tip[-1, 0] * np.arange(1, N_FRAMES + 1) / N_FRAMES


def observed(pose):
    """Poses [..., N_FRAMES, 3] -> editor observations; a blown-up pose reads as
    the object not moving."""
    return (np.nan_to_num(np.asarray(pose, dtype=np.float64)) * OBS_SCALE).astype(np.float32)


def actions(tip):
    """The pusher's x, y at each frame [N_FRAMES, 2], in mm."""
    fr = frames_of(tip)
    xy = np.stack([np.interp(fr, tip[:, 0], tip[:, k]) for k in (1, 2)], axis=1)
    return (xy * ACT_SCALE).astype(np.float32)


def loss_of(pose, real):
    """C13's training loss (bench_c13.path_loss) from simulated & real poses
    [k, N_FRAMES, 3]."""
    diff = np.asarray(pose, dtype=float) - real
    diff[..., 2] *= c13.YAW_WEIGHT
    sq = np.nan_to_num((diff ** 2).sum(axis=-1), nan=c13.LOSS_CAP ** 2)
    return float(np.mean(np.minimum(sq, c13.LOSS_CAP ** 2)))


# ---- training pairs ----------------------------------------------------------------

def push_pool(z, skip):
    """The fixed subset's pool: side-0 push types (minus flagged files), each a
    sorted list of its repeats' names. Same grouping as bench_c13.draw_folds."""
    types = {}
    for n in z.names():
        if mp.parse_name(n)["side"] == 0 and n not in skip:
            types.setdefault(mp.push_type(n), []).append(n)
    return [sorted(types[k]) for k in sorted(types)]


def first_guess(rng, truth_unit):
    """Unit-space nominal: defaults (a fifth), close to the truth (a third), or random."""
    u = rng.uniform()
    if u < DEFAULT_SHARE:
        return SPACE.to_unit(DEFAULTS)
    if u < DEFAULT_SHARE + CLOSE_SHARE:
        spread = math.exp(rng.uniform(math.log(0.01), math.log(0.15)))
        return np.clip(truth_unit + spread * rng.normal(size=4), 0, 1)
    return rng.uniform(size=4)


class TipCache:
    """Recorded pusher paths, read from the zip once each (outcomes are never kept)."""

    def __init__(self, zip_path):
        self.z, self.tips = mp.PushZip(zip_path), {}

    def __call__(self, name):
        if name not in self.tips:
            self.tips[name] = self.z.load(name).tip
        return self.tips[name]


def make_pairs(args):
    """Worker: n pairs from their own random stream [seed, job]."""
    seed, job, n, zip_path, pool = args
    rng = np.random.default_rng([seed, job, 12])
    tips = TipCache(zip_path)
    out = {k: [] for k in ("theta_nom", "theta_real", "obs_nom", "obs_real", "actions")}
    redrawn = 0
    while len(out["theta_nom"]) < n:
        truth_u = rng.uniform(size=4)
        nom_u = first_guess(rng, truth_u)
        chosen = rng.choice(len(pool), N_PUSH, replace=False)
        push_tips = [tips(pool[i][rng.integers(len(pool[i]))]) for i in chosen]
        truth, nominal = SPACE.from_unit(truth_u), SPACE.from_unit(nom_u)
        real, nom = poses(truth, push_tips), poses(nominal, push_tips)
        if not (np.all(np.isfinite(real)) and np.all(np.isfinite(nom))):
            redrawn += 1
            continue
        for k, v in zip(out, (nominal, truth, observed(nom), observed(real),
                              np.stack([actions(t) for t in push_tips]))):
            out[k].append(v)
    ds = {k: np.array(v, dtype=np.float32) for k, v in out.items()}
    ds["redrawn"] = np.array([redrawn])
    return ds


def generate(n, zip_path, pool, seed=0, workers=None):
    """Same (n, seed, pool) gives the same pairs on any machine."""
    import multiprocessing
    jobs = [(seed, j, min(CHUNK, n - j * CHUNK), zip_path, pool) for j in range(math.ceil(n / CHUNK))]
    workers = min(workers or os.cpu_count(), len(jobs))
    if workers == 1:
        parts = [make_pairs(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as p:
            parts = p.map(make_pairs, jobs)
    ds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "redrawn"}
    ds["redrawn"] = np.array([sum(int(p["redrawn"][0]) for p in parts)])
    return ds


def training_noise(obs):
    """For editor.train: per pair a noise size evenly 0 to the maximum (0.5 mm &
    0.5 degrees), then Gaussian noise on every frame. New noise every batch."""
    import torch
    size = torch.rand(obs.shape[0], 1, 1, 1, device=obs.device)
    scale = torch.as_tensor(NOISE_MAX, dtype=obs.dtype, device=obs.device)
    return obs + size * scale * torch.randn_like(obs)


def train_editor(ds, epochs=30, seed=0, verbose=True):
    from editor.train import train
    keep = ("theta_nom", "theta_real", "obs_nom", "obs_real", "actions")
    return train({k: ds[k] for k in keep}, setup=SPACE, epochs=epochs, seed=seed, verbose=verbose,
                 augment=training_noise, random_pushes=True, dims=DIMS)


def save(model, path):
    import torch
    torch.save({"space": "ReplaySpace", "setup": asdict(SPACE), "dims": model.dims,
                "weights": model.state_dict()}, path)


def load(path):
    import torch
    from editor.model import Editor
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["space"] == "ReplaySpace", path
    model = Editor(SPACE, **ckpt["dims"])
    model.load_state_dict(ckpt["weights"])
    return model.eval()


# ---- calibrating ---------------------------------------------------------------------

def calibrate(editor, pushes, start, rounds=ROUNDS):
    """Self-correction from `start` [4] on recorded pushes (mitpush.Push). Returns
    {"theta": best [4], "loss": its fit, "first": round 1's answer, "worlds": rounds + 1}."""
    tips = [p.tip for p in pushes]
    real_pose = np.stack([p.object_at(frames_of(p.tip)) for p in pushes])
    base = {"obs_real": observed(real_pose)[None],
            "actions": np.stack([actions(t) for t in tips])[None]}
    cur = SPACE.clip(np.asarray(start, dtype=float))
    pose = poses(cur, tips)
    best, best_loss, first = None, np.inf, None
    for _ in range(rounds):
        ds = {**base, "obs_nom": observed(pose)[None], "theta_nom": cur[None].astype(np.float32)}
        unit, _ = editor.predict_unit(ds)
        cur = SPACE.from_unit(np.clip(unit[0], 0, 1))
        first = cur if first is None else first
        pose = poses(cur, tips)
        loss = loss_of(pose, real_pose)
        if loss < best_loss:
            best, best_loss = cur, loss
    return {"theta": best, "loss": best_loss, "first": first, "worlds": rounds + 1}
