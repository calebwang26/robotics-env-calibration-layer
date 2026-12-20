"""Experiment: does the editor improve if it can check its own answer?

Self-correction: predict the parameters, re-simulate the same pushes with that
prediction, hand the new comparison back to the editor, repeat. Each round
costs one extra simulation. The editor was NOT trained for this: its training
pairs are mostly far apart.

"keep best" looks at every answer so far & keeps the one whose simulation is
closest to the real recording. That uses only what we could measure on a real
object, never the true parameters.

Also compared: a CMA-ES search started from the editor's answer against one
started from the middle of the range, at equal simulation budgets.

Usage: uv run python -m eval.run_self_correct --ckpt checkpoints/narrow.pt
"""

import argparse

import cma
import numpy as np

from baselines.cmaes_sysid import traj_loss
from datagen.generate import generate
from editor.model import load_editor
from envs.push_box import PARAM_NAMES, make_model, rollout
from eval.run_wide_mass import new_push_error_cm

ROUNDS = 10
SHOW = (1, 2, 3, 5, 10)
BUDGETS = (30, 100, 300)


def search(loss, setup, x0, std, budget, seed):
    """CMA-ES from x0 (unit coordinates) with a starting spread per parameter."""
    es = cma.CMAEvolutionStrategy(np.clip(x0, 0.01, 0.99), 1.0, {
        "bounds": [0, 1], "CMA_stds": np.clip(std, 0.01, 0.3), "maxfevals": budget,
        "seed": seed + 1, "verbose": -9})
    while not es.stop():
        candidates = es.ask()
        es.tell(candidates, [loss(setup.from_unit(c)) for c in candidates])
    return setup.from_unit(es.result.xbest), es.result.evaluations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/narrow.pt")
    ap.add_argument("--n", type=int, default=200, help="test objects")
    a = ap.parse_args()

    editor = load_editor(a.ckpt)
    setup = editor.setup
    ds = generate(a.n, split="test", setup=setup)
    true, envs = ds["theta_real"], np.arange(a.n)
    model, data = make_model()

    def simulate(i, theta):
        return rollout(model, data, theta, ds["obs_real"][i, :, 0, 4:6], ds["actions"][i])

    def mismatch(i, theta):
        return traj_loss(simulate(i, theta), ds["obs_real"][i])

    print("| method | simulations | " + " | ".join(PARAM_NAMES)
          + " | mean | traj err (cm) | new push err (cm) |")
    print("|---|" + "---|" * (len(PARAM_NAMES) + 4))

    def row(name, sims, pred):
        err = 100 * np.abs(pred - true).mean(0) / (setup.high - setup.low)
        fit = np.mean([100 * np.linalg.norm(simulate(i, pred[i])[..., :2]
                       - ds["obs_real"][i][..., :2], axis=-1).mean() for i in envs])
        print(f"| {name} | {sims:.0f} | " + " | ".join(f"{e:.1f}" for e in err)
              + f" | {err.mean():.1f} | {fit:.2f} | {new_push_error_cm(pred, true, envs):.2f} |",
              flush=True)

    # ---- self-correction. The first nominal simulation counts as one.
    cur = dict(ds)
    best, best_loss = None, np.full(a.n, np.inf)
    for r in range(1, ROUNDS + 1):
        unit, std = editor.predict_unit(cur)
        if r == 1:
            first_unit, first_std = unit, std
        pred = setup.from_unit(np.clip(unit, 0, 1))
        obs = np.array([simulate(i, pred[i]) for i in envs])
        loss = np.array([traj_loss(obs[i], ds["obs_real"][i]) for i in envs])
        best = pred.copy() if best is None else np.where((loss < best_loss)[:, None], pred, best)
        best_loss = np.minimum(best_loss, loss)
        if r in SHOW:
            row(f"editor, round {r}", r, pred)
            if r > 1:
                row(f"editor, {r} rounds, keep best", r + 1, best)
        cur = {**ds, "theta_nom": pred.astype(np.float32), "obs_nom": obs.astype(np.float32)}

    # ---- search
    for budget in BUDGETS:
        for name, x0, std in (("middle of range", np.full_like(first_unit, 0.5),
                               np.full_like(first_std, 0.3)),
                              ("editor's answer", first_unit, first_std)):
            out = [search(lambda th: mismatch(i, th), setup, x0[i], std[i], budget, int(i))
                   for i in envs]
            row(f"CMA-ES from {name}", np.mean([o[1] for o in out]),
                np.array([o[0] for o in out]))


if __name__ == "__main__":
    main()
