"""A12: the editor in C13's replay scene. No MIT Push data needed: synthetic pusher paths."""

import numpy as np
import pytest

from payoff import a12_editor as ae
from payoff import bench_a12 as ba
from payoff import bench_c13 as c13
from physest.datasets import mitpush as mp


def straight_tip(y=0.0, angle=0.0, start=-0.050, length=0.010, speed=0.020, rate=250):
    """A 1 cm straight push toward +x from just outside rect1's side at x = -45 mm."""
    t = np.arange(0, length / speed + 1e-9, 1 / rate)
    d = speed * t
    return np.column_stack([t, start + d * np.cos(angle), y + d * np.sin(angle)])


def test_space_round_trip_and_ranges():
    theta = np.array([[0.3, 0.25, 0.01, -0.02], [0.05, 1.5, -0.0405, 0.0405]])
    np.testing.assert_allclose(ae.SPACE.from_unit(ae.SPACE.to_unit(theta)), theta, rtol=1e-12)
    np.testing.assert_allclose(ae.SPACE.to_unit(theta[1]), [0, 1, 0, 1], atol=1e-12)
    assert ae.SPACE.log_params == (0, 1)
    np.testing.assert_allclose(ae.MIDDLE[:2], np.sqrt(0.05 * 1.5))
    np.testing.assert_allclose(ae.MIDDLE[2:], 0, atol=1e-12)


def test_loss_matches_c13_path_loss():
    tips = [straight_tip(0.0), straight_tip(0.02, 0.3)]
    truth = np.array([0.3, 0.25, 0.0, 0.0])
    other = np.array([0.8, 0.5, 0.01, -0.01])
    pushes = ba.simulated_pushes(truth, tips)
    real = np.stack([p.object_at(ae.frames_of(p.tip)) for p in pushes])
    ours = ae.loss_of(ae.poses(other, tips), real)
    theirs = c13.path_loss(*ae.world(other), pushes)
    assert ours == pytest.approx(theirs, rel=1e-9)
    assert ae.loss_of(ae.poses(truth, tips), real) == pytest.approx(0, abs=1e-12)


def test_observations_and_actions_shapes_and_units():
    tip = straight_tip()
    pose = ae.poses(np.array([0.3, 0.25, 0, 0]), [tip])
    assert pose.shape == (1, ae.N_FRAMES, 3)
    obs = ae.observed(pose)
    np.testing.assert_allclose(obs, pose * [100, 100, 10], rtol=1e-6)
    act = ae.actions(tip)
    assert act.shape == (ae.N_FRAMES, 2)
    assert act[-1, 0] == pytest.approx(-40.0, abs=0.01)  # mm: -50 mm + 10 mm
    nan = np.full((1, ae.N_FRAMES, 3), np.nan)
    assert np.all(ae.observed(nan) == 0)


def test_first_guess_branches():
    class Rng:
        """uniform() returns `first` on its first call, then 0.5; normal() returns 1."""
        def __init__(self, first):
            self.calls, self.first = 0, first

        def uniform(self, low=0.0, high=1.0, size=None):
            self.calls += 1
            if size is not None:
                return np.full(size, 0.9)
            return self.first if self.calls == 1 else low + 0.5 * (high - low)

        def normal(self, size=None):
            return np.ones(size)

    truth = np.full(4, 0.5)
    np.testing.assert_allclose(ae.first_guess(Rng(0.19), truth), ae.SPACE.to_unit(ae.DEFAULTS))
    close = ae.first_guess(Rng(0.5), truth)          # 1/5 <= u < 1/5 + 1/3
    spread = np.exp(0.5 * (np.log(0.01) + np.log(0.15)))
    np.testing.assert_allclose(close, truth + spread)
    np.testing.assert_allclose(ae.first_guess(Rng(0.6), truth), 0.9)  # random


def test_make_pairs_uses_only_commands(monkeypatch):
    """Pairs come from pusher paths alone; the zip's recorded object motion is never read."""
    tips = {f"p{i}": straight_tip(0.004 * i - 0.02) for i in range(10)}

    class FakeCache:
        def __init__(self, zip_path):
            pass

        def __call__(self, name):
            return tips[name]

    monkeypatch.setattr(ae, "TipCache", FakeCache)
    pool = [[n] for n in tips]
    a = ae.make_pairs((0, 0, 6, "unused.zip", pool))
    b = ae.make_pairs((0, 0, 6, "unused.zip", pool))
    assert a["obs_real"].shape == (6, ae.N_PUSH, ae.N_FRAMES, 3)
    assert a["actions"].shape == (6, ae.N_PUSH, ae.N_FRAMES, 2)
    for k in ("theta_nom", "theta_real", "obs_real"):
        np.testing.assert_array_equal(a[k], b[k])  # same seed, same pairs
    assert np.all(a["theta_real"] >= ae.SPACE.low - 1e-6) and np.all(a["theta_real"] <= ae.SPACE.high + 1e-6)
    assert np.abs(a["obs_real"]).max() > 0.05  # the object moved


def test_editor_trains_and_calibrates_end_to_end():
    import torch
    from editor.model import Editor
    torch.manual_seed(0)
    model = Editor(ae.SPACE, d_model=16, n_layers=1, n_heads=2, **ae.DIMS)
    tips = [straight_tip(0.004 * i - 0.008) for i in range(5)]
    pushes = ba.simulated_pushes(np.array([0.3, 0.25, 0.005, 0.0]), tips)
    out = ae.calibrate(model, pushes, ae.DEFAULTS, rounds=2)
    assert out["worlds"] == 3
    assert np.all(out["theta"] >= ae.SPACE.low - 1e-9) and np.all(out["theta"] <= ae.SPACE.high + 1e-9)
    assert np.isfinite(out["loss"])


def test_save_load_round_trip(tmp_path):
    import torch
    from editor.model import Editor
    model = Editor(ae.SPACE, **ae.DIMS)
    ae.save(model, tmp_path / "e.pt")
    back = ae.load(tmp_path / "e.pt")
    for k, v in model.state_dict().items():
        assert torch.equal(v, back.state_dict()[k])


def test_training_noise_size():
    import torch
    torch.manual_seed(0)
    obs = torch.zeros(4000, 5, 10, 3)
    noisy = ae.training_noise(obs)
    std = noisy.std(dim=(0, 1, 2)).numpy()
    # size ~ U(0, 1) times max: overall std = max / sqrt(3)
    np.testing.assert_allclose(std, ae.NOISE_MAX / np.sqrt(3), rtol=0.05)


def test_engine_error_counts_as_blown_up(monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("Error: engine error: Could not allocate memory")
    monkeypatch.setattr(ae, "replay", boom)
    pose = ae.poses(np.array([0.3, 0.25, 0, 0]), [straight_tip()])
    assert np.all(np.isnan(pose))

    def other(*args, **kwargs):
        raise ValueError("something else")
    monkeypatch.setattr(ae, "replay", other)
    with pytest.raises(ValueError):
        ae.poses(np.array([0.3, 0.25, 0, 0]), [straight_tip()])
