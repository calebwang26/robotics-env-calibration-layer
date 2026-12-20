"""Phase 1 scoreboard: editor vs baselines on fresh test environments.

Two metrics:
  parameter error   |theta_pred - theta_real|, as % of each parameter's range
  trajectory error  re-simulate with theta_pred & measure how far the box is
                    from where it really went (cm, averaged over time)

Two tables, because CMA-ES is too slow to run everywhere:
  A  the cheap methods on all test environments
  B  every method, including CMA-ES, on the same small subset

Usage: uv run python -m eval.run_phase1 --ckpt checkpoints/editor.pt
"""

import argparse
import time

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.model import load_editor
from envs.push_box import PARAM_HIGH, PARAM_LOW, PARAM_NAMES, make_model, rollout
from envs.setup import NARROW

SPAN = PARAM_HIGH - PARAM_LOW


def pusher_start(ds, i):
    return ds["obs_nom"][i, :, 0, 4:6]  # pusher position at step 0 of each push


def traj_error_cm(model, data, pred, ds, envs):
    """Mean box-position error (cm) after re-simulating env i with pred[i]."""
    errs = []
    for i in envs:
        theta = np.clip(pred[i], PARAM_LOW, PARAM_HIGH)
        obs = rollout(model, data, theta, pusher_start(ds, i), ds["actions"][i])
        errs.append(np.linalg.norm(obs[..., :2] - ds["obs_real"][i][..., :2], axis=-1).mean())
    return 100 * np.mean(errs)


def print_table(title, rows, true, model, data, ds, param_envs, traj_envs):
    """rows: (name, pred [n, 4] indexed by env id, time-per-env string)."""
    print(f"\n{title}")
    print(f"(parameter error on {len(param_envs)} envs, trajectory error on {len(traj_envs)} envs)\n")
    print("| method | " + " | ".join(PARAM_NAMES) + " | mean | traj err (cm) | time / env |")
    print("|---|" + "---|" * (len(PARAM_NAMES) + 3))
    for name, pred, per_env in rows:
        err = 100 * np.abs(pred[param_envs] - true[param_envs]).mean(0) / SPAN
        tr = traj_error_cm(model, data, pred, ds, traj_envs)
        cells = " | ".join(f"{e:.1f}" for e in err)
        print(f"| {name} | {cells} | {err.mean():.1f} | {tr:.2f} | {per_env} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/editor.pt")
    ap.add_argument("--n", type=int, default=1000, help="test environments")
    ap.add_argument("--n_traj", type=int, default=200, help="envs used for trajectory error")
    ap.add_argument("--n_cma", type=int, default=30, help="envs CMA-ES runs on (it is slow)")
    a = ap.parse_args()
    a.n_traj, a.n_cma = min(a.n_traj, a.n), min(a.n_cma, a.n)

    ds = generate(a.n, seed=0, split="test")  # a random stream training can't reach
    model, data = make_model()
    rng = np.random.default_rng(0)
    true = ds["theta_real"]
    all_envs, traj_envs, cma_envs = np.arange(a.n), np.arange(a.n_traj), np.arange(a.n_cma)

    editor = load_editor(a.ckpt)
    assert editor.setup == NARROW, "this scoreboard is for the narrow setup; see eval.run_wide_mass"
    theta_editor, std_editor = editor.predict_theta(ds)
    # Time the editor one environment at a time, the same way CMA-ES is timed.
    one = {k: v[:1] for k, v in ds.items()}
    t0 = time.time()
    for _ in range(20):
        editor.predict_theta(one)
    editor_time = f"{1000 * (time.time() - t0) / 20:.0f} ms"

    # CMA-ES predictions live in a full-size array so row i always means env i.
    theta_cma = np.full_like(true, np.nan)
    sims = []
    t0 = time.time()
    for i in cma_envs:
        theta_cma[i], n_sims = cmaes_sysid(model, data, pusher_start(ds, i), ds["actions"][i],
                                           ds["obs_real"][i], seed=int(i))
        sims.append(n_sims)
    cma_time = f"{(time.time() - t0) / max(len(cma_envs), 1):.1f} s"

    cheap = [
        ("no edit (keep nominal)", ds["theta_nom"], "0"),
        ("mean prior (range center)", np.tile((PARAM_LOW + PARAM_HIGH) / 2, (a.n, 1)), "0"),
        ("random guess", rng.uniform(PARAM_LOW, PARAM_HIGH, size=true.shape), "0"),
        ("editor (1 forward pass)", theta_editor, editor_time),
    ]
    print_table(f"Table A: all {a.n} test environments (box only, in-distribution)",
                cheap, true, model, data, ds, all_envs, traj_envs)
    if len(cma_envs):
        cma_row = (f"CMA-ES per env (~{np.mean(sims):.0f} sims)", theta_cma, cma_time)
        print_table(f"Table B: every method on the same {a.n_cma} environments",
                    cheap + [cma_row], true, model, data, ds, cma_envs, cma_envs)
    print("\nParameter columns: mean absolute error as % of that parameter's range.")
    print("Time / env: one environment at a time on CPU.")

    # Calibration: if the editor's uncertainty is honest, the truth should fall
    # within +-1 std about 68% of the time.
    inside = (np.abs(theta_editor - true) <= std_editor).mean(0)
    print("Editor calibration (truth within 1 std; ideal 68%): "
          + ", ".join(f"{n} {100 * v:.0f}%" for n, v in zip(PARAM_NAMES, inside)))


if __name__ == "__main__":
    main()
