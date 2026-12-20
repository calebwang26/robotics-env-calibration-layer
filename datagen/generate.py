"""Generate paired trajectories: a nominal sim & a "fake real" sim.

Each sample: draw two parameter sets (theta_nom, theta_real), run the SAME
pushes in both, & save both trajectories. The label the editor must learn is
delta = theta_real - theta_nom, which we know because we made the fake-real world.

Uses plain CPU MuJoCo across all cores. On a CUDA machine this is where MuJoCo
Warp (GPU) would slot in once we need 100k+ pairs or bigger scenes.

Usage: uv run python -m datagen.generate --n 20000 --out data/train.npz
"""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from envs.push_box import make_model, rollout
from envs.setup import NARROW, PRESETS


CHUNK = 500  # pairs per job. Fixed, so the data never depends on the core count.
SPLITS = {"train": 0, "test": 1}  # separate random streams, so they can't overlap


def make_pairs(args):
    """Worker: generate n pairs from its own random stream."""
    split, seed, job, n, setup, real = args
    rng = np.random.default_rng([SPLITS[split], seed, job])
    model, data = make_model()
    nominal = real_world = (model, data)
    out = {k: [] for k in ["theta_nom", "theta_real", "actions", "obs_nom", "obs_real"]}
    if setup.shapes:
        shape_rng = np.random.default_rng([SPLITS[split], seed, job, 1])
        out.update(shape_nom=[], shape_real=[])
    for _ in range(n):
        theta_nom, theta_real, start, actions = setup.sample_pair(rng, real)
        if setup.shapes:
            shape_nom, shape_real = setup.sample_shapes(shape_rng)
            out["shape_nom"].append(shape_nom.to_row())
            out["shape_real"].append(shape_real.to_row())
            real_world = make_model(shape_real)
            nominal = real_world if shape_nom == shape_real else make_model(shape_nom)
        out["theta_nom"].append(theta_nom)
        out["theta_real"].append(theta_real)
        out["actions"].append(actions)
        out["obs_nom"].append(rollout(*nominal, theta_nom, start, actions))
        out["obs_real"].append(rollout(*real_world, theta_real, start, actions))
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}


def generate(n, seed=0, split="train", workers=None, setup=NARROW, real=None):
    """Same (n, seed, split, setup, real) gives the same data on any machine.
    real: see Setup.sample_pair."""
    jobs = [(split, seed, j, CHUNK, setup, real) for j in range(int(np.ceil(n / CHUNK)))]
    workers = min(workers or os.cpu_count(), len(jobs))
    if workers == 1:
        parts = [make_pairs(j) for j in jobs]
    else:
        with mp.Pool(workers) as pool:
            parts = pool.map(make_pairs, jobs)
    return {k: np.concatenate([p[k] for p in parts])[:n] for k in parts[0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/train.npz")
    ap.add_argument("--setup", choices=PRESETS, default="narrow", help="see envs/setup.py")
    a = ap.parse_args()
    t0 = time.time()
    ds = generate(a.n, a.seed, setup=PRESETS[a.setup])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, setup=a.setup, **ds)
    print(f"saved {a.n} pairs to {a.out} in {time.time() - t0:.1f}s")
    for k, v in ds.items():
        print(f"  {k:11s} {v.shape}")
