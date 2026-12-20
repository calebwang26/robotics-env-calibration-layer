"""Train the editor with plain supervised learning on the generated pairs.

Usage: uv run python -m editor.train --data data/train.npz --epochs 30
"""

import argparse
import os
import time

import numpy as np
import torch

from editor.model import Editor, gaussian_nll, save_editor
from envs.setup import NARROW, PRESETS


def pick_device():
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA GPU
    if torch.backends.mps.is_available():
        return "mps"  # Apple-silicon GPU
    return "cpu"


def train(raw, setup=NARROW, epochs=30, batch=256, lr=3e-4, seed=0, verbose=True,
          augment=None, random_pushes=False, dims=None):
    """Train an editor on a dict of arrays from datagen.generate. Returns it.
    augment: applied to each batch of "real" recordings, e.g. envs.noise.training_noise.
    random_pushes: each training example keeps only its first 1 to all pushes, so
    one editor serves any number of test pushes. Validation uses them all."""
    device = pick_device()
    ds = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in raw.items()}
    n = len(ds["theta_nom"])
    n_val = max(n // 20, 1)  # hold out 5% to watch for overfitting
    n_train = n - n_val
    assert n_train >= batch, "dataset is smaller than one batch"
    if verbose:
        print(f"device={device}  train={n_train}  val={n_val}")

    torch.manual_seed(seed)
    model = Editor(setup, **(dims or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * (n_train // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total_steps, pct_start=0.05)
    target_all = model.normalize_delta(ds["theta_nom"], ds["theta_real"])

    def run(idx):
        real = ds["obs_real"][idx]
        mask = None
        if random_pushes and model.training:
            n_push = real.shape[1]
            keep = torch.randint(1, n_push + 1, (len(idx), 1), device=device)
            mask = torch.arange(n_push, device=device)[None] < keep
        mean, logvar = model(ds["obs_nom"][idx], augment(real) if augment else real,
                             ds["actions"][idx], ds["theta_nom"][idx],
                             ds["context"][idx] if "context" in ds else None, mask)
        target = target_all[idx]
        return gaussian_nll(mean, logvar, target), (mean - target).abs().mean(0)

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train - batch + 1, batch):
            loss, _ = run(perm[i:i + batch])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            parts = [run(i) for i in torch.arange(n_train, n, device=device).split(1000)]
        val_loss = torch.stack([p[0] for p in parts]).mean()
        val_mae = torch.stack([p[1] for p in parts]).mean(0)
        mae = " ".join(f"{100 * v:5.1f}" for v in val_mae.tolist())
        if verbose:
            print(f"epoch {epoch + 1:3d}  train_nll {loss.item():6.3f}  val_nll {val_loss.item():6.3f}"
                  f"  val_err %range [fric mass comx comy] {mae}  {time.time() - t0:5.0f}s", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--out", default="checkpoints/editor.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    raw = dict(np.load(a.data))
    setup = PRESETS[str(raw.pop("setup"))]
    model = train(raw, setup, a.epochs, a.batch, a.lr, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_editor(model, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
