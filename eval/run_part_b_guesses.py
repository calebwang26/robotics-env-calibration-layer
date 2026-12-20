"""Experiment: how well does calibration work from the guesses Part B really
makes, instead of the kind ones assumed so far (within a factor of 1.6)?

A guess matters twice: the editor starts from it, & push force is scaled to it,
so a bad mass guess also means badly sized pushes.

Editors, all 100k pairs & 30 epochs:
    assumed   trained on the kind guesses (the wide_friction setup)
    catalog   trained on Part B's errors for unfamiliar catalog products
    mixed     trained half on those, half on its errors for everyday objects
    mixed_b17 the same, with the errors measured after B16 & B17 part 2
Each is tested on the same real objects under all three kinds of guess (see
PART_B in envs/setup.py for where the numbers come from).

Trained editors are saved in checkpoints/ & reused, so the run can be stopped &
started again; only the training in progress is lost. Delete them to retrain.

Usage:
    uv run python -m eval.run_part_b_guesses               # ~20 min on a GPU
    uv run python -m eval.run_part_b_guesses --no-train    # only saved editors; CPU is fine
"""

import argparse
import os
import time
from dataclasses import replace

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.model import load_editor, save_editor
from editor.train import pick_device, train
from envs.push_box import make_model
from envs.setup import FRICTION, MASS, PART_B_GUESSES, WIDE_FRICTION
from eval.run_wide_friction import score
from eval.run_wide_mass import MIN_MASS

CATALOG = replace(PART_B_GUESSES, part_b="catalog")
EVERYDAY = replace(PART_B_GUESSES, part_b="everyday")
TRAIN = {"assumed": WIDE_FRICTION, "catalog": CATALOG,
         "mixed": replace(PART_B_GUESSES, part_b="mixed"), "mixed_b17": PART_B_GUESSES}
TEST = {"assumed": WIDE_FRICTION, "catalog": CATALOG, "everyday": EVERYDAY,
        # Part B's errors after B16 & B17 part 2, which landed while this ran.
        "catalog_b16": replace(PART_B_GUESSES, part_b="catalog_b16"),
        "everyday_b17": replace(PART_B_GUESSES, part_b="everyday_b17")}


def get_editor(name, setup, a):
    """Load the saved editor, or train & save it. None if it may not be trained."""
    path = os.path.join(a.ckpt_dir, f"guess_{name}.pt")
    if os.path.exists(path):
        editor = load_editor(path)
        assert editor.setup == setup, f"{path} was trained for another setup; delete it"
        print(f"loaded {path}", flush=True)
        return editor
    if a.no_train:
        print(f"skipping '{name}': no {path}", flush=True)
        return None
    t0 = time.time()
    ds = generate(a.n_train, setup=setup)
    far = np.abs(ds["obs_real"][..., :2]).max((1, 2, 3))
    assert all(np.isfinite(v).all() for v in ds.values())
    print(f"training '{name}' on {pick_device()}; box travels up to {np.percentile(far, 99):.1f} m "
          f"(99th percentile), {far.max():.1f} m (max)", flush=True)
    editor = train(ds, setup, epochs=a.epochs, verbose=False)
    os.makedirs(a.ckpt_dir, exist_ok=True)
    save_editor(editor, path + ".part")
    os.replace(path + ".part", path)  # so a half-written file is never loaded
    print(f"saved {path} in {time.time() - t0:.0f} s", flush=True)
    return editor


def line(name, pred, true, envs, n_push, setup=None, unit=None, std=None):
    fric, mass, com, push = score(pred, true, envs, n_push)
    rel = 100 * np.abs(np.maximum(pred[envs, MASS], MIN_MASS) / true[envs, MASS] - 1)
    cells = [mass, np.percentile(rel, 90), fric, com, push]
    text = " | ".join(f"{c:.1f}" for c in cells)
    honest = "-"
    if unit is not None:
        inside = np.abs(unit - setup.to_unit(true))[envs] <= std[envs]
        honest = " / ".join(f"{100 * inside[:, i].mean():.0f}%" for i in (MASS, FRICTION))
    print(f"| {name} | {text} | {honest} |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true", help="only score editors already saved")
    ap.add_argument("--n", type=int, default=3000, help="test objects")
    ap.add_argument("--n_train", type=int, default=100000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n_push", type=int, default=400, help="objects for new-push error")
    ap.add_argument("--n_cma", type=int, default=60, help="objects for CMA-ES")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--tests", nargs="+", choices=TEST, default=list(TEST), help="which guesses to test with")
    a = ap.parse_args()
    print(f"device: {pick_device()}", flush=True)

    editors = {k: get_editor(k, s, a) for k, s in TRAIN.items()}
    editors = {k: e for k, e in editors.items() if e is not None}
    device, reference = pick_device(), None
    for kind in a.tests:
        setup = TEST[kind]
        test = generate(a.n, split="test", setup=setup)
        true = test["theta_real"]
        assert reference is None or np.array_equal(reference, true)  # same real objects
        reference, envs = true, np.arange(a.n)
        print(f"\nTested with '{kind}' guesses, {a.n} objects\n")
        print("| method | mass, median | mass, worst tenth above | friction, median | com % of range "
              "| new push cm | truth within 1 std: mass / friction (ideal 68%) |")
        print("|---|---|---|---|---|---|---|")
        line("the guess itself", test["theta_nom"], true, envs, a.n_push)
        for name, editor in editors.items():
            unit, std = editor.predict_unit(test, device)
            line(f"editor trained on {name}", editor.setup.from_unit(unit), true, envs, a.n_push,
                 editor.setup, unit, std)
        few = envs[:a.n_cma]
        model, data = make_model()
        cma = np.full_like(true, np.nan)
        for i in few:
            cma[i], _ = cmaes_sysid(model, data, test["obs_nom"][i, :, 0, 4:6], test["actions"][i],
                                    test["obs_real"][i], seed=int(i), setup=WIDE_FRICTION)
        if a.n_cma:
            line(f"CMA-ES, {a.n_cma} objects", cma, true, few, a.n_cma)


if __name__ == "__main__":
    main()
