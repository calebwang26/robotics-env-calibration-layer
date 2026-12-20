"""Fake camera noise for the "real" recordings.

Two kinds of error, both on the box's measured position & angle:
    jitter   new in every frame. Averages out over a recording.
    offset   the same for a whole push, e.g. a badly calibrated camera. Doesn't.
Sizes are standard deviations in mm. The angle error goes along with them at
DEG_PER_MM, so 2 mm means 2 mm & 1 degree, the noise Part C uses.

The pusher stays exact: a robot knows where its own hand is.
"""

import numpy as np
import torch

DEG_PER_MM = 0.5
TRAIN_JITTER_MM, TRAIN_OFFSET_MM = 10.0, 5.0  # the most an editor sees in training


def _apply(obs, err, xp):
    """err [..., 3]: errors in x (m), y (m) & yaw (radians). Columns after the
    first four (the pusher, or a visibility flag) are left as they are."""
    s, c, ds, dc = obs[..., 2], obs[..., 3], xp.sin(err[..., 2]), xp.cos(err[..., 2])
    box = xp.stack([obs[..., 0] + err[..., 0], obs[..., 1] + err[..., 1],
                    s * dc + c * ds, c * dc - s * ds], -1)
    return xp.concatenate([box, obs[..., 4:]], -1)


def add_noise(obs, jitter_mm=0.0, offset_mm=0.0, seed=0):
    """obs [objects, pushes, steps, 6] -> a noisy copy. The same seed gives the
    same errors at every size, only scaled, so levels can be compared."""
    rng = np.random.default_rng([77, seed])
    n, p, t, _ = obs.shape
    jitter, offset = rng.normal(size=(n, p, t, 3)), rng.normal(size=(n, p, 1, 3))
    err = (jitter_mm * jitter + offset_mm * offset) * _unit_sizes()
    return _apply(obs, err, np).astype(np.float32)


def training_noise(obs):
    """For editor.train: new noise for every batch. Each object gets its own
    sizes, from none up to the maximum & more often small than large, so one
    editor learns to handle any camera."""
    n, p, t, _ = obs.shape
    draw = lambda *shape: torch.randn(*shape, 3, device=obs.device)
    size = lambda most: most * torch.rand(n, 1, 1, 1, device=obs.device) ** 2
    err = size(TRAIN_JITTER_MM) * draw(n, p, t) + size(TRAIN_OFFSET_MM) * draw(n, p, 1)
    return _apply(obs, err * torch.as_tensor(_unit_sizes(), dtype=obs.dtype, device=obs.device), torch)


def _unit_sizes():
    """x, y & yaw errors for a size of 1 mm."""
    return np.array([1e-3, 1e-3, np.deg2rad(DEG_PER_MM)])
