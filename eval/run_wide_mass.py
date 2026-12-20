"""Experiment: can one editor handle 0.05 to 10 kg, & which change matters?

Trains editors that differ by one change at a time & tests all of them on the
same objects (masses spread evenly on a log scale from 0.05 to 10 kg).

Metrics, per mass band:
    mass      median error as % of the object's own mass
    friction, com   mean error as % of the parameter's range
    new push  re-simulate with the predicted parameters under pushes the editor
              never saw (the same ones for every method) & measure how far the
              box is from where it really went (cm, averaged over time)

Usage: uv run python -m eval.run_wide_mass
"""

import argparse
import time
from dataclasses import replace

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.train import pick_device, train
from envs.push_box import make_model, rollout, sample_pushes
from envs.setup import MASS, NARROW, WIDE, scale_to_weight

WIDE_OLD_PUSH = replace(WIDE, scale_pushes=False)
VARIANTS = [  # name, setup, training pairs
    ("current editor", NARROW, 20000),
    ("+ rough mass guess", replace(NARROW, guess_std=WIDE.guess_std), 20000),
    ("+ wide range", replace(WIDE_OLD_PUSH, log_mass=False), 20000),
    ("+ log mass", WIDE_OLD_PUSH, 20000),
    ("+ scaled pushes", WIDE, 20000),
    ("+ 100k pairs", WIDE, 100000),
]
BANDS = [(0.05, 0.2), (0.2, 2.0), (2.0, 10.0)]
MIN_MASS = 0.01  # a linear-scale editor can predict a negative mass


def new_push_error_cm(pred, true, envs, low=NARROW.low, high=NARROW.high):
    """low/high: the range friction & com are clipped to before re-simulating."""
    model, data = make_model()
    errs = []
    for i in envs:
        rng = np.random.default_rng([99, int(i)])
        start, actions = sample_pushes(rng)
        actions = scale_to_weight(rng, actions, true[i, MASS])
        # Friction & com are kept in range, as in run_phase1; mass isn't, since
        # being out of range is what this experiment is about.
        theta = np.clip(pred[i], low, high)
        theta[MASS] = max(pred[i, MASS], MIN_MASS)
        a, b = (rollout(model, data, t, start, actions)[..., :2] for t in (theta, true[i]))
        errs.append(100 * np.linalg.norm(a - b, axis=-1).mean())
    return np.mean(errs)


def score(pred, true, envs, n_push):
    """[mass %, friction %, com %, new-push cm] on the given environments."""
    rel = np.abs(np.maximum(pred[envs, MASS], MIN_MASS) / true[envs, MASS] - 1)
    other = 100 * np.abs(pred[envs] - true[envs]).mean(0) / (NARROW.high - NARROW.low)
    return np.array([100 * np.median(rel), other[0], other[2:].mean(),
                     new_push_error_cm(pred, true, envs[:n_push])])


def row(name, scores):
    """scores: [seed, band, metric]. Shows the mean, & the spread if there is one."""
    m, half = scores.mean(0), (scores.max(0) - scores.min(0)) / 2
    cells = []
    for b in range(len(BANDS)):
        for k in range(4):
            spread = f" ±{half[b, k]:.1f}" if len(scores) > 1 else ""
            cells.append(f"{m[b, k]:.1f}{spread}")
    print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


def header(title):
    print(f"\n{title}\n")
    print("| method | " + " | ".join(f"{lo:g}-{hi:g} kg: {m}" for lo, hi in BANDS
                                     for m in ("mass", "friction", "com", "new push cm")) + " |")
    print("|---|" + "---|" * (4 * len(BANDS)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3, help="training runs per variant")
    ap.add_argument("--n", type=int, default=3000, help="test objects")
    ap.add_argument("--n_push", type=int, default=200, help="objects per band for new-push error")
    ap.add_argument("--n_cma", type=int, default=20, help="objects per band for CMA-ES")
    a = ap.parse_args()

    header(f"Editors ({a.seeds} training seeds, ± half the spread between them)")
    for k, (name, setup, n_train) in enumerate(VARIANTS):
        test = generate(a.n, split="test", setup=setup, real=WIDE)
        true = test["theta_real"]
        bands = [np.flatnonzero((true[:, MASS] >= lo) & (true[:, MASS] < hi)) for lo, hi in BANDS]
        if k == 0:
            cma_envs = [b[:a.n_cma] for b in bands]
        ds = generate(n_train, setup=setup)
        scores, calib = [], []
        t0 = time.time()
        for seed in range(a.seeds):
            editor = train(ds, setup, seed=seed, verbose=False)
            device = pick_device()
            pred, _ = editor.predict_theta(test, device)
            scores.append([score(pred, true, b, a.n_push) for b in bands])
            unit, std = editor.predict_unit(test, device)
            inside = np.abs(unit - setup.to_unit(true)) <= std
            calib.append([100 * inside[b].mean() for b in bands])
        row(name, np.array(scores))
        print(f"<!-- truth within 1 std (ideal 68%), per band: {np.mean(calib, 0).round(0)}; "
              f"{time.time() - t0:.0f} s -->", flush=True)
    guess = test["theta_nom"]
    row("the rough guess itself", np.array([[score(guess, true, b, a.n_push) for b in bands]]))

    header(f"CMA-ES (~300 simulations each, {a.n_cma} objects per band)")
    model, data = make_model()
    for name, setup in (("CMA-ES, old pushes", WIDE_OLD_PUSH), ("CMA-ES, scaled pushes", WIDE)):
        test = generate(a.n, split="test", setup=setup, real=WIDE)
        pred = np.full_like(true, np.nan)
        for i in np.concatenate(cma_envs):
            pred[i], _ = cmaes_sysid(model, data, test["obs_nom"][i, :, 0, 4:6], test["actions"][i],
                                     test["obs_real"][i], seed=int(i), setup=setup)
        row(name, np.array([[score(pred, true, b, a.n_cma) for b in cma_envs]]))


if __name__ == "__main__":
    main()
