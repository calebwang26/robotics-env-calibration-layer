import numpy as np
import torch

from envs.noise import TRAIN_JITTER_MM, add_noise, training_noise


def _recording(n=200, pushes=3, steps=30):
    yaw = np.random.default_rng(0).uniform(-3, 3, (n, pushes, steps))
    xy = np.random.default_rng(1).uniform(-1, 1, (n, pushes, steps, 4))
    return np.concatenate([xy[..., :2], np.sin(yaw)[..., None], np.cos(yaw)[..., None],
                           xy[..., 2:]], -1).astype(np.float32)


def _yaw_error(a, b):
    d = np.arctan2(a[..., 2], a[..., 3]) - np.arctan2(b[..., 2], b[..., 3])
    return np.rad2deg((d + np.pi) % (2 * np.pi) - np.pi)


def test_jitter_has_the_stated_size_and_spares_the_pusher():
    obs = _recording()
    out = add_noise(obs, jitter_mm=2)
    assert abs(1000 * (out - obs)[..., :2].std() - 2) < 0.1
    assert abs(_yaw_error(out, obs).std() - 1) < 0.05
    assert np.allclose(out[..., 2] ** 2 + out[..., 3] ** 2, 1, atol=1e-5)
    assert np.array_equal(out[..., 4:], obs[..., 4:])


def test_offset_is_constant_within_a_push():
    obs = _recording()
    err = (add_noise(obs, offset_mm=2) - obs)[..., :2]
    assert err.std(2).max() < 1e-5
    assert abs(1000 * err[:, :, 0].std() - 2) < 0.2


def test_no_noise_changes_nothing_and_the_seed_repeats():
    obs = _recording()
    assert np.allclose(add_noise(obs), obs, atol=1e-6)
    assert np.array_equal(add_noise(obs, 2, 2), add_noise(obs, 2, 2))


def test_training_noise_varies_between_objects_within_its_limits():
    obs = _recording()
    out = training_noise(torch.as_tensor(obs)).numpy()
    err = 1000 * (out - obs)[..., :2]
    jitter = (err - err.mean(2, keepdims=True)).std((1, 2, 3))
    assert jitter.min() < 0.5 and 7 < jitter.max() < 1.2 * TRAIN_JITTER_MM
    assert np.array_equal(out[..., 4:], obs[..., 4:])
