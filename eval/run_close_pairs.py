"""Experiment: can self-correction keep improving if the editor is trained on
close pairs, & how much does more data add on its own?

Self-correction: predict, re-simulate the same pushes with the prediction, give
the editor that new comparison, repeat. "Keep best" keeps the round whose
simulation is closest to the recording, which needs no ground truth. On the
first editor it levelled off after about 3 rounds, probably because it had
rarely seen a guess that was already close.

Editors (all on Part B's current guesses, 30 epochs):
    100k        the --setup part_b editor (reused from run_part_b_guesses)
    100k_close  the same, with a third of the pairs close (--setup part_b_close)
    300k        three times the data
    300k_close  both
Each is tested with self-correction on the same objects, under catalog &
everyday guesses separately.

Editors are saved in checkpoints/ & reused, so the run can be resumed.

Usage:
    uv run python -m eval.run_close_pairs              # ~1 h on a GPU
    uv run python -m eval.run_close_pairs --no-train   # only saved editors; CPU is fine
"""

import argparse
import multiprocessing as mp
import os
import time
from dataclasses import replace

import numpy as np

from baselines.cmaes_sysid import traj_loss
from datagen.generate import generate
from editor.model import load_editor, save_editor
from editor.train import pick_device, train
from envs.push_box import make_model, rollout
from envs.setup import MASS, PART_B_CLOSE, PART_B_GUESSES
from envs.shapes import from_row
from eval.run_wide_friction import score
from eval.run_wide_mass import MIN_MASS

EDITORS = {  # name: (setup, training pairs, checkpoint)
    "100k": (PART_B_GUESSES, 100_000, "guess_mixed_b17.pt"),
    "100k_close": (PART_B_CLOSE, 100_000, "close_100k_close.pt"),
    "300k": (PART_B_GUESSES, 300_000, "close_300k.pt"),
    "300k_close": (PART_B_CLOSE, 300_000, "close_300k_close.pt"),
}
TEST = {"catalog": replace(PART_B_GUESSES, part_b="catalog_b16"),
        "everyday": replace(PART_B_GUESSES, part_b="everyday_b17")}
SHOW = (1, 2, 3, 5)


def get_editor(name, a, editors=EDITORS, augment=None):
    setup, n, file = editors[name]
    path = os.path.join(a.ckpt_dir, file)
    if os.path.exists(path):
        editor = load_editor(path)
        assert editor.setup == setup, f"{path} was trained for another setup; delete it"
        print(f"loaded {path}", flush=True)
        return editor
    if a.no_train:
        print(f"skipping '{name}': no {path}", flush=True)
        return None
    t0 = time.time()
    ds = generate(int(n * a.scale), setup=setup)
    assert all(np.isfinite(v).all() for v in ds.values())
    print(f"training '{name}' on {pick_device()}, {len(ds['theta_nom'])} pairs", flush=True)
    editor = train(ds, setup, epochs=a.epochs, verbose=False, augment=augment)
    del ds
    os.makedirs(a.ckpt_dir, exist_ok=True)
    save_editor(editor, path + ".part")
    os.replace(path + ".part", path)  # so a half-written file is never loaded
    print(f"saved {path} in {time.time() - t0:.0f} s", flush=True)
    return editor


def _simulate(job):
    """Worker: re-simulate the recorded pushes for a block of objects."""
    thetas, starts, actions, shapes = job
    worlds = [make_model()] * len(thetas) if shapes is None else [make_model(from_row(s)) for s in shapes]
    return np.array([rollout(*w, t, s, act) for w, t, s, act in zip(worlds, thetas, starts, actions)],
                    dtype=np.float32)


def simulate(pool, theta, test):
    """The pushes of `test` with physics theta, on its nominal shapes if it has them."""
    shapes = test.get("shape_nom")
    blocks = np.array_split(np.arange(len(theta)), min(64, len(theta)))
    jobs = [(theta[b], test["obs_real"][b, :, 0, 4:6], test["actions"][b],
             None if shapes is None else shapes[b]) for b in blocks]
    return np.concatenate(pool.map(_simulate, jobs))


def line(name, pred, true, fit_cm, n_push):
    envs = np.arange(len(true))
    fric, mass, com, push = score(pred, true, envs, n_push)
    rel = 100 * np.abs(np.maximum(pred[:, MASS], MIN_MASS) / true[:, MASS] - 1)
    cells = (mass, np.percentile(rel, 90), fric, com, push, fit_cm)
    print(f"| {name} | " + " | ".join(f"{c:.1f}" if i < 5 else f"{c:.2f}" for i, c in enumerate(cells))
          + " |", flush=True)


def self_correct(editor, test, pool, device, a, report=line):
    true = test["theta_real"]
    path = test.get("obs_clean", test["obs_real"])  # only for reporting the fit
    cur, best, best_loss = dict(test), None, np.full(len(true), np.inf)
    for r in range(1, max(a.rounds) + 1):
        unit, _ = editor.predict_unit(cur, device)
        pred = editor.setup.from_unit(np.clip(unit, 0, 1))
        obs = simulate(pool, pred, test)
        loss = np.array([traj_loss(o, real) for o, real in zip(obs, test["obs_real"])])
        fit = 100 * np.linalg.norm(obs[..., :2] - path[..., :2], axis=-1).mean((1, 2))
        better = loss < best_loss
        best = pred.copy() if best is None else np.where(better[:, None], pred, best)
        best_fit = fit.copy() if r == 1 else np.where(better, fit, best_fit)
        best_loss = np.minimum(best_loss, loss)
        if r in a.rounds:
            report(f"round {r}" + (", keep best" if r > 1 else ""), best, true, best_fit.mean(), a.n_push)
        cur = {**test, "theta_nom": pred.astype(np.float32), "obs_nom": obs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true", help="only score editors already saved")
    ap.add_argument("--n", type=int, default=1000, help="test objects per kind of guess")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink training sets, for a smoke test")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n_push", type=int, default=300, help="objects for new-push error")
    ap.add_argument("--rounds", nargs="+", type=int, default=list(SHOW), help="rounds to report")
    ap.add_argument("--editors", nargs="+", choices=EDITORS, default=list(EDITORS))
    ap.add_argument("--ckpt-dir", default="checkpoints")
    a = ap.parse_args()
    device = pick_device()
    print(f"device: {device}", flush=True)

    editors = {k: get_editor(k, a) for k in a.editors}  # train first, while the CPU is free
    tests = {k: generate(a.n, split="test", setup=s) for k, s in TEST.items()}
    with mp.Pool() as pool:
        for kind, test in tests.items():
            print(f"\nTested with '{kind}' guesses, {a.n} objects\n")
            print("| editor & round | mass, median | mass, worst tenth above | friction, median "
                  "| com % of range | new push cm | recording fit cm |")
            print("|---|---|---|---|---|---|---|")
            for name, editor in editors.items():
                if editor is None:
                    continue
                print(f"| **{name}** | | | | | | |")
                self_correct(editor, test, pool, device, a)


if __name__ == "__main__":
    main()
