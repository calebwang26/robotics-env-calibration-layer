"""Phase 1 scoreboard: editor vs baselines on fresh test environments.

Two metrics:
  parameter error   |theta_pred - theta_real|, as % of each parameter's range
  trajectory error  re-simulate with theta_pred & measure how far the box is
                    from where it really went (cm, averaged over time)

Usage: uv run python -m eval.run_phase1 --ckpt checkpoints/editor.pt
"""

import argparse
import time

import numpy as np
import torch

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.model import Editor
from envs.push_box import PARAM_HIGH, PARAM_LOW, PARAM_NAMES, make_model, rollout

SPAN = PARAM_HIGH - PARAM_LOW


def traj_error_cm(model, data, thetas, ds, idx):
    """Mean box-position error (cm) after re-simulating with the predicted theta."""
    errs = []
    for theta, i in zip(thetas, idx):
        start = ds["obs_nom"][i, :, 0, 4:6]  # pusher start = pusher position at step 0
        obs = rollout(model, data, theta, start, ds["actions"][i])
        errs.append(np.linalg.norm(obs[..., :2] - ds["obs_real"][i][..., :2], axis=-1).mean())
    return 100 * np.mean(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/editor.pt")
    ap.add_argument("--n", type=int, default=1000, help="test environments")
    ap.add_argument("--n_traj", type=int, default=200, help="envs used for trajectory error")
    ap.add_argument("--n_cma", type=int, default=30, help="envs CMA-ES runs on (it is slow)")
    a = ap.parse_args()

    ds = generate(a.n, seed=999)  # seed never used for training data
    model, data = make_model()
    rng = np.random.default_rng(0)
    true = ds["theta_real"]

    editor = Editor()
    editor.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    t0 = time.time()
    theta_editor, std_editor = editor.predict_theta(ds)
    editor_ms = 1000 * (time.time() - t0) / a.n

    cma_idx = np.arange(a.n_cma)
    t0 = time.time()
    theta_cma = np.array([
        cmaes_sysid(model, data, ds["obs_nom"][i, :, 0, 4:6], ds["actions"][i],
                    ds["obs_real"][i], seed=i)[0] for i in cma_idx])
    cma_ms = 1000 * (time.time() - t0) / a.n_cma

    idx = np.arange(a.n_traj)
    methods = [  # name, predictions, env indices they cover, time per env
        ("no edit (keep nominal)", ds["theta_nom"], np.arange(a.n), 0.0),
        ("mean prior (range center)", np.tile((PARAM_LOW + PARAM_HIGH) / 2, (a.n, 1)), np.arange(a.n), 0.0),
        ("random guess", rng.uniform(PARAM_LOW, PARAM_HIGH, size=true.shape), np.arange(a.n), 0.0),
        ("CMA-ES per env (300 sims)", theta_cma, cma_idx, cma_ms),
        ("editor (ours, 1 forward pass)", theta_editor, np.arange(a.n), editor_ms),
    ]

    print(f"\nTest: {a.n} fresh environments, in-distribution shapes (box only)\n")
    print("| method | " + " | ".join(PARAM_NAMES) + " | mean | traj err (cm) | ms / env | n envs |")
    print("|---|" + "---|" * (len(PARAM_NAMES) + 4))
    for name, pred, where, ms in methods:
        err = 100 * np.abs(pred - true[where]).mean(0) / SPAN
        sub = where[where < a.n_traj] if len(where) > a.n_traj else where
        tr = traj_error_cm(model, data, pred[:len(sub)], ds, sub)
        cells = " | ".join(f"{e:.1f}" for e in err)
        print(f"| {name} | {cells} | {err.mean():.1f} | {tr:.2f} | {ms:.1f} | {len(where)} |")
    print("\nParameter columns: mean absolute error as % of that parameter's range.")

    # Calibration: if the editor's uncertainty is honest, the truth should fall
    # within +-1 std about 68% of the time.
    inside = (np.abs(theta_editor - true) <= std_editor).mean(0)
    print("Editor calibration (truth within 1 std; ideal 68%): "
          + ", ".join(f"{n} {100 * v:.0f}%" for n, v in zip(PARAM_NAMES, inside)))


if __name__ == "__main__":
    main()
