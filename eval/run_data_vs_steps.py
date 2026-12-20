"""Follow-up to run_wide_mass: is the gain at 100k pairs from more data, or just
from the 5x more training steps that come with it? Trains both for the same
number of steps, saves them, & scores them & CMA-ES on identical objects.

Usage: uv run python -m eval.run_data_vs_steps
"""

import os

import numpy as np

from baselines.cmaes_sysid import cmaes_sysid
from datagen.generate import generate
from editor.model import save_editor
from editor.train import pick_device, train
from envs.push_box import make_model
from envs.setup import MASS, WIDE
from eval.run_wide_mass import BANDS, header, row, score

N_CMA = 60  # objects per mass band


def main():
    os.makedirs("checkpoints", exist_ok=True)
    test = generate(3000, split="test", setup=WIDE)
    true = test["theta_real"]
    bands = [np.flatnonzero((true[:, MASS] >= lo) & (true[:, MASS] < hi)) for lo, hi in BANDS]
    preds = {}
    for name, n, epochs in (("20k pairs, 150 epochs", 20000, 150), ("100k pairs, 30 epochs", 100000, 30)):
        editor = train(generate(n, setup=WIDE), WIDE, epochs=epochs, verbose=False)
        save_editor(editor, f"checkpoints/wide_{n // 1000}k.pt")
        preds[name] = editor.predict_theta(test, pick_device())[0]
    header("Same number of training steps, all test objects")
    for name, pred in preds.items():
        row(name, np.array([[score(pred, true, b, 200) for b in bands]]))

    model, data = make_model()
    few = [b[:N_CMA] for b in bands]
    cma = np.full_like(true, np.nan)
    for i in np.concatenate(few):
        cma[i], _ = cmaes_sysid(model, data, test["obs_nom"][i, :, 0, 4:6], test["actions"][i],
                                test["obs_real"][i], seed=int(i), setup=WIDE)
    header(f"Editors & CMA-ES on the same {N_CMA} objects per band")
    for name, pred in {**preds, "CMA-ES, ~300 simulations": cma}.items():
        row(name, np.array([[score(pred, true, b, N_CMA) for b in few]]))


if __name__ == "__main__":
    main()
