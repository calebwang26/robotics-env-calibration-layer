"""A20: friction fixed at a guess, center of mass calibrated. No MIT Push data needed."""

import numpy as np

from payoff import a12_editor as ae
from payoff import bench_a12 as ba
from payoff import bench_a20 as a20
from tests.test_a12 import straight_tip


def test_particles_keep_friction_at_the_guess():
    for g, fr in a20.GUESSES.items():
        unit, theta = a20.particles(g)
        assert unit.shape == (256, 2)
        np.testing.assert_allclose(theta[:, :2], np.tile(fr, (256, 1)))
        assert np.abs(theta[:, 2:]).max() <= a20.COM + 1e-12
    np.testing.assert_allclose(a20.GUESSES["measured"], [0.24, 0.25])


def test_cma_and_editor_keep_friction_fixed():
    import torch
    from editor.model import Editor
    torch.manual_seed(0)
    tips = [straight_tip(0.004 * i - 0.008) for i in range(3)]
    pushes = ba.simulated_pushes(np.array([0.24, 0.25, 0.01, -0.005]), tips)
    theta, used = a20.cma_com(pushes, "measured", 0, worlds=24)
    np.testing.assert_allclose(theta[:2], [0.24, 0.25])
    assert used >= 24
    model = Editor(ae.SPACE, d_model=16, n_layers=1, n_heads=2, **ae.DIMS)
    got = a20.editor_com(model, pushes, "middle", rounds=2)
    np.testing.assert_allclose(got[:2], a20.GUESSES["middle"])
    assert np.abs(got[2:]).max() <= a20.COM + 1e-9
