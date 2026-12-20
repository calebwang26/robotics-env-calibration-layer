"""Experiment: widen friction from 0.2-1.0 to 0.1-1.2, the dry range of Part B's
material table. Every editor trains on 100k pairs for 30 epochs, & all are
tested on the same objects (friction spread evenly on a log scale).

Metrics, per friction band:
    friction, mass  median error as % of the object's own value
    com             mean error as % of range
    new push        box-path error (cm) under pushes the editor never saw

Usage: uv run python -m eval.run_wide_friction
"""

import argparse
import os
from dataclasses import replace

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.model import save_editor
from editor.train import pick_device, train
from envs.push_box import make_model
from envs.setup import FRICTION, MASS, NARROW, WIDE, WIDE_FRICTION
from eval.run_wide_mass import MIN_MASS, new_push_error_cm

NO_GUESS = replace(WIDE_FRICTION, friction_guess_std=None)
VARIANTS = [  # name, setup
    ("wide mass only (friction 0.2 to 1.0)", WIDE),
    ("+ friction 0.1 to 1.2", replace(NO_GUESS, log_friction=False)),
    ("+ log-scale friction", NO_GUESS),
    ("+ rough friction guess", WIDE_FRICTION),
]
BANDS = [(0.1, 0.2), (0.2, 1.0), (1.0, 1.2)]
LOW, HIGH = WIDE_FRICTION.low, WIDE_FRICTION.high


def score(pred, true, envs, n_push):
    rel = lambda i, floor: 100 * np.median(np.abs(np.maximum(pred[envs, i], floor) / true[envs, i] - 1))
    com = 100 * (np.abs(pred[envs, 2:] - true[envs, 2:]) / (NARROW.high - NARROW.low)[2:]).mean()
    return [rel(FRICTION, 0.01), rel(MASS, MIN_MASS), com,
            new_push_error_cm(pred, true, envs[:n_push], LOW, HIGH)]


def table(title, rows):
    print(f"\n{title}\n")
    print("| method | " + " | ".join(f"friction {lo:g}-{hi:g}: {m}" for lo, hi in BANDS
                                     for m in ("friction", "mass", "com", "new push cm")) + " |")
    print("|---|" + "---|" * (4 * len(BANDS)))
    for name, cells in rows:
        print(f"| {name} | " + " | ".join(f"{c:.1f}" for b in cells for c in b) + " |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n_train", type=int, default=100000)
    ap.add_argument("--n_cma", type=int, default=30, help="objects per band for CMA-ES")
    a = ap.parse_args()
    os.makedirs("checkpoints", exist_ok=True)

    rows = []
    for k, (name, setup) in enumerate(VARIANTS):
        test = generate(a.n, split="test", setup=setup, real=WIDE_FRICTION)
        true = test["theta_real"]
        bands = [np.flatnonzero((true[:, FRICTION] >= lo) & (true[:, FRICTION] < hi)) for lo, hi in BANDS]
        editor = train(generate(a.n_train, setup=setup), setup, verbose=False)
        save_editor(editor, f"checkpoints/friction_variant{k}.pt")
        device = pick_device()
        pred = editor.predict_theta(test, device)[0]
        unit, std = editor.predict_unit(test, device)
        inside = (np.abs(unit - setup.to_unit(true)) <= std)
        rows.append((name, [score(pred, true, b, 200) for b in bands]))
        table(f"after {name}", rows[-1:])
        print(f"<!-- truth within 1 std, friction & mass, per band: "
              f"{[(round(100 * inside[b, 0].mean()), round(100 * inside[b, 1].mean())) for b in bands]} -->", flush=True)
        if k == 0:
            cma_envs = [b[:a.n_cma] for b in bands]
            reference = true
    guess = test["theta_nom"]
    rows.append(("the rough guesses themselves (last variant's)", [score(guess, true, b, 200) for b in bands]))
    assert np.array_equal(reference, true)
    table("All editors, 3000 test objects", rows)

    model, data = make_model()
    test = generate(a.n, split="test", setup=WIDE_FRICTION)
    cma = np.full_like(true, np.nan)
    for i in np.concatenate(cma_envs):
        cma[i], _ = cmaes_sysid(model, data, test["obs_nom"][i, :, 0, 4:6], test["actions"][i],
                                test["obs_real"][i], seed=int(i), setup=WIDE_FRICTION)
    table(f"CMA-ES, ~300 simulations, {a.n_cma} objects per band",
          [("CMA-ES", [score(cma, true, b, a.n_cma) for b in cma_envs])])


if __name__ == "__main__":
    main()
