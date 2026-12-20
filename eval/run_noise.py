"""Experiment: how much of the editor's accuracy survives a real camera?

The "real" recordings get fake camera noise (envs/noise.py): jitter in every
frame, & in the last test also an offset that is constant within a push.
2 mm & 1 degree is the noise Part C uses.

Methods, all on the same noisy recordings:
    clean    the 300k close-pair editor of run_close_pairs, never shown noise
    noisy    the same, trained with a different amount of noise on every object
    CMA-ES   300 simulations per object, on the first --n_cma objects
Both editors use self-correction. "Keep best" compares with the noisy
recording, all that a real robot has. "Path fit" compares with the true path,
so it shows whether a method follows the box or the noise.

Usage:
    uv run python -m eval.run_noise              # ~60 min: 23 min training on a GPU, then scoring
    uv run python -m eval.run_noise --no-train   # only saved editors; CPU, ~12 min
"""

import argparse
import multiprocessing as mp

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.train import pick_device
from envs.noise import add_noise, training_noise
from envs.push_box import make_model
from envs.setup import PART_B_CLOSE, WIDE_FRICTION
from eval.run_close_pairs import EDITORS, TEST, get_editor, line, self_correct, simulate

NOISY = {"noisy": (PART_B_CLOSE, 300_000, "noisy_300k_close.pt")}
LEVELS = {  # name: (jitter mm, offset mm)
    "no noise": (0, 0),
    "1 mm & 0.5 deg": (1, 0),
    "2 mm & 1 deg": (2, 0),
    "5 mm & 2.5 deg": (5, 0),
    "10 mm & 5 deg": (10, 0),
    "2 mm & 1 deg, plus an equal offset per push": (2, 2),
}


def _search(job):
    """Worker: CMA-ES on one object. It starts mid-range, so it ignores the guess."""
    i, start, actions, obs = job
    model, data = make_model()
    return cmaes_sysid(model, data, start, actions, obs, seed=i, setup=WIDE_FRICTION)[0]


def cma_row(test, pool, a):
    few = {k: v[:a.n_cma] for k, v in test.items()}
    jobs = [(i, few["obs_real"][i, :, 0, 4:6], few["actions"][i], few["obs_real"][i])
            for i in range(a.n_cma)]
    pred = np.array(pool.map(_search, jobs, chunksize=1))
    gap = simulate(pool, pred, few)[..., :2] - few["obs_clean"][..., :2]
    line(f"CMA-ES, {a.n_cma} objects", pred, few["theta_real"],
         100 * np.linalg.norm(gap, axis=-1).mean(), a.n_push)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true", help="only score editors already saved")
    ap.add_argument("--n", type=int, default=1000, help="test objects per kind of guess")
    ap.add_argument("--n_cma", type=int, default=200, help="objects for CMA-ES; 0 to skip")
    ap.add_argument("--n_push", type=int, default=300, help="objects for new-push error")
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 5, 10], help="rounds to report")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink training sets, for a smoke test")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    a = ap.parse_args()
    device = pick_device()
    print(f"device: {device}", flush=True)

    editors = {"clean": get_editor("300k_close", a, EDITORS),
               "noisy": get_editor("noisy", a, NOISY, training_noise)}
    with mp.Pool() as pool:
        for kind, setup in TEST.items():
            test = generate(a.n, split="test", setup=setup)
            test["obs_clean"] = test["obs_real"]
            for level, (jitter, offset) in LEVELS.items():
                test["obs_real"] = add_noise(test["obs_clean"], jitter, offset)
                print(f"\n'{kind}' guesses, {level}\n")
                print("| editor & round | mass, median | mass, worst tenth above | friction, median "
                      "| com % of range | new push cm | path fit cm |")
                print("|---|---|---|---|---|---|---|")
                for name, editor in editors.items():
                    if editor is not None:
                        print(f"| **{name}** | | | | | | |")
                        self_correct(editor, test, pool, device, a)
                if a.n_cma:
                    cma_row(test, pool, a)


if __name__ == "__main__":
    main()
