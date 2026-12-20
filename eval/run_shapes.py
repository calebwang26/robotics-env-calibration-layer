"""Experiment (A6): does the editor work on shapes it never practiced on, & what
if the simulator is given the wrong shape?

Editors, all 300k pairs with a third close, 30 epochs & training noise:
    box only      only ever saw the original 12 x 8 cm box (reused from run_noise)
    varied        boxes & cylinders of many sizes, always the right shape in the
                  simulator (--setup shapes)
    varied+wrong  the same objects & pushes, but in half of the pairs the simulator
                  has a mistaken shape (--setup shapes_wrong)
No editor has seen an L-shape.

Each is tested on the original box & on boxes, cylinders & L-shapes of random
sizes, with the simulator having
    right shape   exactly the real one
    size off      each side wrong by about 10%
    outline box   the box the object just fits in, as scenes/builder.py does
& with CMA-ES (300 simulations, the first --n_cma objects) for comparison. The
real recordings have 2 mm & 1 degree of camera noise, Part C's level.

"New push" predicts pushes not used for calibration: the simulator with its own
shape & the estimated numbers, against the real object.

Usage:
    uv run python -m eval.run_shapes              # ~1 h on a GPU, mostly training
    uv run python -m eval.run_shapes --no-train   # only saved editors
"""

import argparse
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.train import pick_device
from envs.noise import add_noise, training_noise
from envs.push_box import make_model, rollout, sample_pushes
from envs.setup import FRICTION, MASS, PART_B_CLOSE, SHAPES, SHAPES_WRONG, WIDE_FRICTION, scale_to_weight
from envs.shapes import Shape, from_row, wrong_size
from eval.run_close_pairs import TEST, get_editor, self_correct, simulate

EDITORS = {
    "box only": (PART_B_CLOSE, 300_000, "noisy_300k_close.pt"),
    "varied": (SHAPES, 300_000, "shapes_300k.pt"),
    "varied+wrong": (SHAPES_WRONG, 300_000, "shapes_wrong_300k.pt"),
}
ORIGINAL = Shape("box", 0.06, 0.04)
OBJECTS = {"original box": (), "boxes": ("box",), "cylinders": ("cylinder",), "L-shapes": ("ell",)}
TIPPED = 15  # degrees


def assumptions(shapes):
    """The shapes the simulator is given, one list per test condition."""
    rng = np.random.default_rng(606)
    out = {"right shape": shapes, "size off": [wrong_size(rng, s) for s in shapes]}
    if shapes[0].kind != "box":
        out["outline box"] = [s.outline_box() for s in shapes]
    return out


def rows(shapes):
    return np.array([s.to_row() for s in shapes], np.float32)


def _tilt(job):
    theta, start, actions, shape = job
    return rollout(*make_model(from_row(shape)), theta, start, actions, with_tilt=True)[1]


def _search(job):
    i, start, actions, obs, shape = job
    model, data = make_model(from_row(shape))
    return cmaes_sysid(model, data, start, actions, obs, seed=i, setup=WIDE_FRICTION)[0]


def new_pushes(true):
    """One fresh set of pushes per object, the same for every method."""
    starts, actions = [], []
    for i, theta in enumerate(true):
        rng = np.random.default_rng([99, i])
        start, act = sample_pushes(rng)
        starts.append(start)
        actions.append(scale_to_weight(rng, act, theta[MASS]))
    obs = np.zeros((*np.shape(actions)[:3], 6))
    obs[:, :, 0, 4:6] = starts  # simulate() reads the starting points from here
    return {"obs_real": obs, "actions": np.array(actions)}


def make_reporter(pool, test, new, new_real, tipped):
    def report(name, pred, true, fit_cm, _):
        n = len(true)
        rel = 100 * np.abs(pred / np.where(true == 0, 1, true) - 1)
        com = 100 * (np.abs(pred - true)[:, 2:] / (SHAPES.high - SHAPES.low)[2:]).mean()
        few = {"obs_real": new["obs_real"][:n], "actions": new["actions"][:n],
               "shape_nom": test["shape_nom"][:n]}
        gap = simulate(pool, pred, few)[..., :2] - new_real[:n, ..., :2]
        push = 100 * np.linalg.norm(gap, axis=-1).mean((1, 2))
        ok = ~tipped[:n]
        print(f"| {name} | {np.median(rel[:, MASS]):.1f} | {np.percentile(rel[:, MASS], 90):.1f} "
              f"| {np.percentile(rel[ok, MASS], 90):.1f} | {np.median(rel[:, FRICTION]):.1f} "
              f"| {com:.1f} | {np.median(push):.2f} | {push.mean():.2f} | {fit_cm:.2f} |", flush=True)
    return report


def cma_row(pool, test, report, a):
    n = min(a.n_cma, a.n)
    few = {k: v[:n] for k, v in test.items()}
    jobs = [(i, few["obs_real"][i, :, 0, 4:6], few["actions"][i], few["obs_real"][i],
             few["shape_nom"][i]) for i in range(n)]
    pred = np.array(pool.map(_search, jobs, chunksize=1))
    gap = simulate(pool, pred, few)[..., :2] - few["obs_clean"][..., :2]
    report(f"CMA-ES, {n} objects", pred, few["theta_real"],
           100 * np.linalg.norm(gap, axis=-1).mean(), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true", help="only score editors already saved")
    ap.add_argument("--n", type=int, default=1000, help="test objects per kind")
    ap.add_argument("--n_cma", type=int, default=200, help="objects for CMA-ES; 0 to skip")
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 5], help="rounds to report")
    ap.add_argument("--guesses", nargs="+", choices=TEST, default=list(TEST))
    ap.add_argument("--noise_mm", type=float, default=2.0)
    ap.add_argument("--scale", type=float, default=1.0, help="shrink training sets, for a smoke test")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    a = ap.parse_args()
    a.n_push = None  # self_correct passes it on; unused here
    device = pick_device()
    print(f"device: {device}", flush=True)
    editors = {k: get_editor(k, a, EDITORS, training_noise) for k in EDITORS}

    with mp.Pool() as pool:
        for guess in a.guesses:
            for objects, kinds in OBJECTS.items():
                base = generate(a.n, split="test", setup=replace(TEST[guess], shapes=kinds))
                base.setdefault("shape_real", rows([ORIGINAL] * a.n))
                base["obs_clean"] = base["obs_real"]
                base["obs_real"] = add_noise(base["obs_clean"], a.noise_mm)
                true, real = base["theta_real"], {"shape_nom": base["shape_real"]}
                start = base["obs_real"][:, :, 0, 4:6]
                tilt = np.array(pool.map(_tilt, zip(true, start, base["actions"], base["shape_real"])))
                new = new_pushes(true)
                new_real = simulate(pool, true, {**new, **real})
                print(f"\n## {objects}, '{guess}' guesses\n\ntipped by {TIPPED} degrees or more: "
                      f"{100 * (tilt > TIPPED).mean():.1f}% of pushes, "
                      f"{100 * (tilt > TIPPED).any(1).mean():.1f}% of objects")
                for assumed, shapes in assumptions([from_row(s) for s in base["shape_real"]]).items():
                    test = {**base, "shape_nom": rows(shapes)}
                    test["obs_nom"] = simulate(pool, test["theta_nom"], test)
                    report = make_reporter(pool, test, new, new_real, (tilt > TIPPED).any(1))
                    print(f"\n{objects}, '{guess}' guesses, simulator has: {assumed}\n")
                    print("| editor & round | mass, median | mass, worst tenth above | same, never tipped "
                          "| friction, median | com % of range | new push cm, median | mean | path fit cm |")
                    print("|---|---|---|---|---|---|---|---|---|")
                    report("true numbers", true, true, float("nan"), None)
                    for name, editor in editors.items():
                        if editor is not None:
                            print(f"| **{name}** | | | | | | | | |")
                            self_correct(editor, test, pool, device, a, report)
                    if a.n_cma:
                        cma_row(pool, test, report, a)


if __name__ == "__main__":
    main()
