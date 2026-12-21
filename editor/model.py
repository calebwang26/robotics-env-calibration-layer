"""The simulation editor: a small transformer that reads a (nominal, real)
trajectory pair & predicts how to edit the simulator's parameters.

Input : one token per recorded time step (nominal obs, real obs, their
        difference, action) plus one token holding the nominal parameters.
Output: a Gaussian over delta = theta_real - theta_nom, i.e. a mean & a
        log-variance per parameter. The variance is the editor saying how
        sure it is, which later layers use.
"""

from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn

from envs.push_box import ACT_DIM, N_PUSH, OBS_DIM, PARAM_NAMES, T
from envs.setup import NARROW, Setup

N_PARAM = len(PARAM_NAMES)


class Editor(nn.Module):
    def __init__(self, setup=NARROW, d_model=128, n_layers=4, n_heads=4, obs_dim=OBS_DIM,
                 act_dim=ACT_DIM, n_steps=T, n_push=N_PUSH, ctx_dim=0):
        """The defaults are the push_box scene's. ctx_dim > 0 adds a context vector
        (e.g. the object's size) to the parameter token."""
        super().__init__()
        self.setup = setup  # parameter ranges & scaling this editor is trained for
        self.dims = dict(obs_dim=obs_dim, act_dim=act_dim, n_steps=n_steps, n_push=n_push,
                         ctx_dim=ctx_dim)
        self.step_in = nn.Linear(3 * obs_dim + act_dim, d_model)
        self.theta_in = nn.Linear(N_PARAM, d_model)
        if ctx_dim:
            self.ctx_in = nn.Linear(ctx_dim, d_model)
        # Transformers have no built-in sense of order, so we add learned
        # "which time step" & "which push" vectors to every token.
        self.time_emb = nn.Embedding(n_steps, d_model)
        self.push_emb = nn.Embedding(n_push, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2 * N_PARAM)  # mean & log-variance

    def normalize_delta(self, theta_nom, theta_real):
        """The training target: delta in units of each parameter's range, so all 4
        live in [-1, 1]. Without this, mass (range 1.8) would dominate the loss
        over CoM (range 0.06)."""
        return self._unit(theta_real) - self._unit(theta_nom)

    def _unit(self, theta):
        """Setup.to_unit, for torch tensors."""
        u = self.setup.to_unit(theta.cpu().numpy())
        return torch.as_tensor(u, dtype=torch.float32, device=theta.device)

    def forward(self, obs_nom, obs_real, actions, theta_nom, context=None, push_mask=None):
        """obs_* [B, P, T, 6], actions [B, P, T, 2], theta_nom [B, 4]; context
        [B, ctx_dim]; push_mask [B, P], False for pushes that were not made.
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
        theta_tok = self.theta_in(2 * self._unit(theta_nom) - 1)
        if context is not None:
            theta_tok = theta_tok + self.ctx_in(context)
        x = torch.cat([theta_tok[:, None], x], dim=1)
        ignore = None
        if push_mask is not None:  # True = ignore; the theta token is always kept
            steps_off = ~push_mask.bool()[:, :, None].expand(B, P, Tn).reshape(B, P * Tn)
            ignore = torch.cat([torch.zeros_like(steps_off[:, :1]), steps_off], dim=1)
        # The theta token attends to every step; we read the answer from it.
        summary = self.norm(self.encoder(x, src_key_padding_mask=ignore)[:, 0])
        mean, logvar = self.head(summary).chunk(2, dim=-1)
        return mean, logvar.clamp(-12, 4)

    @torch.no_grad()
    def predict_unit(self, ds, device="cpu", batch=512):
        """ds: dict of numpy arrays. Returns predicted theta_real & its std in
        Setup.to_unit coordinates. Not clipped to the parameter ranges."""
        self.eval().to(device)
        means, stds = [], []
        for i in range(0, len(ds["theta_nom"]), batch):
            b = {k: torch.as_tensor(ds[k][i:i + batch], dtype=torch.float32, device=device)
                 for k in ["obs_nom", "obs_real", "actions", "theta_nom", "context", "push_mask"]
                 if k in ds}
            mean, logvar = self(b["obs_nom"], b["obs_real"], b["actions"], b["theta_nom"],
                                b.get("context"), b.get("push_mask"))
            means.append((self._unit(b["theta_nom"]) + mean).cpu().numpy())
            stds.append((0.5 * logvar).exp().cpu().numpy())
        return np.concatenate(means), np.concatenate(stds)

    def predict_theta(self, ds, device="cpu", batch=512):
        """Same, in physical units."""
        unit, unit_std = self.predict_unit(ds, device, batch)
        theta = self.setup.from_unit(unit)
        std = unit_std * (self.setup.high - self.setup.low)
        for i in self.setup.log_params:
            # A std of 0.1 in log(mass) means about 10% of the mass.
            std[:, i] = unit_std[:, i] * theta[:, i] * np.log(self.setup.high[i] / self.setup.low[i])
        return theta, std


def save_editor(model, path):
    """The setup is stored with the weights: without it they mean nothing."""
    torch.save({"setup": asdict(model.setup), "space": type(model.setup).__name__,
                "dims": model.dims, "weights": model.state_dict()}, path)


def load_editor(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("space") == "C6Space":
        from payoff.editor import C6Space  # C6's pushing world, see payoff/editor.py
        setup = C6Space(**ckpt["setup"])
    else:
        setup = Setup(**ckpt["setup"])
    model = Editor(setup, **ckpt.get("dims", {}))
    model.load_state_dict(ckpt["weights"])
    return model


def gaussian_nll(mean, logvar, target):
    """Negative log-likelihood of target under N(mean, exp(logvar)).
    Being wrong is punished less if the model admitted high variance, but
    claiming high variance everywhere costs the logvar term."""
    return 0.5 * (logvar + (target - mean) ** 2 / logvar.exp()).mean()
