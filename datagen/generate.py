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

from envs.push_box import make_model, rollout, sample_pushes, sample_theta


CHUNK = 500  # pairs per job. Fixed, so the data never depends on the core count.
SPLITS = {"train": 0, "test": 1}  # separate random streams, so they can't overlap


def make_pairs(args):
    """Worker: generate n pairs from its own random stream."""
    split, seed, job, n = args
    rng = np.random.default_rng([SPLITS[split], seed, job])
    model, data = make_model()
    out = {k: [] for k in ["theta_nom", "theta_real", "actions", "obs_nom", "obs_real"]}
    for _ in range(n):
        theta_nom, theta_real = sample_theta(rng), sample_theta(rng)
        start, actions = sample_pushes(rng)
        out["theta_nom"].append(theta_nom)
        out["theta_real"].append(theta_real)
        out["actions"].append(actions)
        out["obs_nom"].append(rollout(model, data, theta_nom, start, actions))
        out["obs_real"].append(rollout(model, data, theta_real, start, actions))
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}


def generate(n, seed=0, split="train", workers=None):
    """Same (n, seed, split) gives the same data on any machine."""
    jobs = [(split, seed, j, CHUNK) for j in range(int(np.ceil(n / CHUNK)))]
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
    a = ap.parse_args()
    t0 = time.time()
    ds = generate(a.n, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **ds)
    print(f"saved {a.n} pairs to {a.out} in {time.time() - t0:.1f}s")
    for k, v in ds.items():
        print(f"  {k:11s} {v.shape}")
