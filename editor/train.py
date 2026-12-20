"""Train the editor with plain supervised learning on the generated pairs.

Usage: uv run python -m editor.train --data data/train.npz --epochs 30
"""

import argparse
import os
import time

import numpy as np
import torch

from editor.model import Editor, gaussian_nll, normalize_delta


def pick_device():
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA GPU
    if torch.backends.mps.is_available():
        return "mps"  # Apple-silicon GPU
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--out", default="checkpoints/editor.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()

    device = pick_device()
    raw = np.load(a.data)
    ds = {k: torch.as_tensor(raw[k], dtype=torch.float32, device=device) for k in raw.files}
    n = len(ds["theta_nom"])
    n_val = max(n // 20, 1)  # hold out 5% to watch for overfitting
    n_train = n - n_val
    assert n_train >= a.batch, "dataset is smaller than one batch"
    print(f"device={device}  train={n_train}  val={n_val}")

    torch.manual_seed(0)
    model = Editor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total_steps = a.epochs * (n_train // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total_steps, pct_start=0.05)

    def run(idx):
        mean, logvar = model(ds["obs_nom"][idx], ds["obs_real"][idx],
                             ds["actions"][idx], ds["theta_nom"][idx])
        target = normalize_delta(ds["theta_nom"][idx], ds["theta_real"][idx])
        return gaussian_nll(mean, logvar, target), (mean - target).abs().mean(0)

    t0 = time.time()
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train - a.batch + 1, a.batch):
            loss, _ = run(perm[i:i + a.batch])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            val_loss, val_mae = run(torch.arange(n_train, n, device=device))
        mae = " ".join(f"{100 * v:5.1f}" for v in val_mae.tolist())
        print(f"epoch {epoch + 1:3d}  train_nll {loss.item():6.3f}  val_nll {val_loss.item():6.3f}"
              f"  val_err %range [fric mass comx comy] {mae}  {time.time() - t0:5.0f}s", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
