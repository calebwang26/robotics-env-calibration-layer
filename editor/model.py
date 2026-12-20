"""The simulation editor: a small transformer that reads a (nominal, real)
trajectory pair & predicts how to edit the simulator's parameters.

Input : one token per recorded time step (nominal obs, real obs, their
        difference, action) plus one token holding the nominal parameters.
Output: a Gaussian over delta = theta_real - theta_nom, i.e. a mean & a
        log-variance per parameter. The variance is the editor saying how
        sure it is, which later layers use.
"""

import numpy as np
import torch
import torch.nn as nn

from envs.push_box import ACT_DIM, N_PUSH, OBS_DIM, PARAM_HIGH, PARAM_LOW, T

N_PARAM = len(PARAM_LOW)
_RANGE = torch.tensor(PARAM_HIGH - PARAM_LOW, dtype=torch.float32)
_MID = torch.tensor((PARAM_HIGH + PARAM_LOW) / 2, dtype=torch.float32)


def normalize_delta(theta_nom, theta_real):
    """Scale delta by each parameter's range so all 4 targets live in [-1, 1].
    Without this, mass (range 1.8) would dominate the loss over CoM (range 0.06)."""
    return (theta_real - theta_nom) / _RANGE.to(theta_nom.device)


class Editor(nn.Module):
    def __init__(self, d_model=128, n_layers=4, n_heads=4):
        super().__init__()
        self.step_in = nn.Linear(3 * OBS_DIM + ACT_DIM, d_model)
        self.theta_in = nn.Linear(N_PARAM, d_model)
        # Transformers have no built-in sense of order, so we add learned
        # "which time step" & "which push" vectors to every token.
        self.time_emb = nn.Embedding(T, d_model)
        self.push_emb = nn.Embedding(N_PUSH, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2 * N_PARAM)  # mean & log-variance

    def forward(self, obs_nom, obs_real, actions, theta_nom):
        """obs_* [B, P, T, 6], actions [B, P, T, 2], theta_nom [B, 4].
        Returns mean & logvar of the normalized delta, each [B, 4]."""
        B, P, Tn, _ = obs_nom.shape
        dev = obs_nom.device
        # Rough rescaling so all inputs are around size 1.
        steps = torch.cat([obs_nom * 3, obs_real * 3, (obs_real - obs_nom) * 10,
                           actions / 20], dim=-1)
        x = self.step_in(steps)
        x = x + self.time_emb(torch.arange(Tn, device=dev))[None, None]
        x = x + self.push_emb(torch.arange(P, device=dev))[None, :, None]
        x = x.reshape(B, P * Tn, -1)
        theta_tok = self.theta_in((theta_nom - _MID.to(dev)) / _RANGE.to(dev) * 2)
        x = torch.cat([theta_tok[:, None], x], dim=1)
        # The theta token attends to every step; we read the answer from it.
        summary = self.norm(self.encoder(x)[:, 0])
        mean, logvar = self.head(summary).chunk(2, dim=-1)
        return mean, logvar.clamp(-12, 4)

    @torch.no_grad()
    def predict_theta(self, ds, device="cpu", batch=512):
        """ds: dict of numpy arrays. Returns predicted theta_real & its std,
        both in physical units."""
        self.eval().to(device)
        means, stds = [], []
        for i in range(0, len(ds["theta_nom"]), batch):
            b = {k: torch.as_tensor(ds[k][i:i + batch], dtype=torch.float32, device=device)
                 for k in ["obs_nom", "obs_real", "actions", "theta_nom"]}
            mean, logvar = self(b["obs_nom"], b["obs_real"], b["actions"], b["theta_nom"])
            r = _RANGE.to(device)
            means.append((b["theta_nom"] + mean * r).cpu().numpy())
            stds.append(((0.5 * logvar).exp() * r).cpu().numpy())
        theta = np.clip(np.concatenate(means), PARAM_LOW, PARAM_HIGH)
        return theta, np.concatenate(stds)


def gaussian_nll(mean, logvar, target):
    """Negative log-likelihood of target under N(mean, exp(logvar)).
    Being wrong is punished less if the model admitted high variance, but
    claiming high variance everywhere costs the logvar term."""
    return 0.5 * (logvar + (target - mean) ** 2 / logvar.exp()).mean()
