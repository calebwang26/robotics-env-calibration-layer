"""Tests for envs/shapes.py & for shapes in the push scene & data generator."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from datagen.generate import generate
from envs.push_box import make_model, rollout, set_params
from envs.setup import PART_B_CLOSE, SHAPES, SHAPES_WRONG
from envs.shapes import KINDS, MAX_REACH, Shape, ell, from_row, sample_shape, wrong_shape, wrong_size

BOX = Shape("box", 0.06, 0.04)


def test_box_shape_is_the_original_scene():
    _, theta, start, actions = PART_B_CLOSE.sample_pair(np.random.default_rng(0))
    a = rollout(*make_model(), theta, start, actions)
    b = rollout(*make_model(BOX), theta, start, actions)
    assert np.abs(a - b).max() < 1e-3  # the original's inertia is rounded


def test_ell_geometry():
    s = ell(0.06, 0.04, 0.04)  # a 12 x 4 cm bar & a 4 x 4 cm foot
    (_, bar, bar_size), (_, foot, foot_size) = s.parts()
    assert np.allclose(bar_size[:2], (0.06, 0.02)) and np.allclose(foot_size[:2], (0.02, 0.02))
    assert np.allclose(3 * np.array(bar) + np.array(foot), 0, atol=1e-6)  # centered on its area
    assert np.allclose((s.x, s.y), (0.01, 0.01))
    # Parallel-axis rule by hand, about the vertical axis.
    izz = 0.75 * ((0.06**2 + 0.02**2) / 3 + 2 * 0.01**2) + 0.25 * (2 * 0.02**2 / 3 + 2 * 0.03**2)
    assert np.isclose(s.unit_inertia()[2], izz)


def test_unit_inertia_ignores_where_the_shape_sits():
    moved = replace(BOX, x=0.01, y=-0.02)
    assert np.allclose(BOX.unit_inertia(), moved.unit_inertia())
    r = Shape("cylinder", 0.05, 0.05)
    assert np.isclose(r.unit_inertia()[2], 0.05**2 / 2)


@pytest.mark.parametrize("kind", KINDS)
def test_sampled_and_mistaken_shapes_leave_room_for_the_pusher(kind):
    rng = np.random.default_rng(0)
    for _ in range(500):
        s = sample_shape(rng, (kind,))
        for t in (s, s.outline_box(), wrong_size(rng, s), wrong_shape(rng, s)):
            if t != s.outline_box() or kind != "cylinder":  # its corners stick out further
                assert t.reach() <= MAX_REACH + 1e-3
            assert t.reach() < 0.095
            assert from_row(np.float32(t.to_row())) == t
            assert (t.x, t.y) == (s.x, s.y)  # still the same tracked point


@pytest.mark.parametrize("kind", KINDS)
def test_shapes_rest_flat_and_friction_reaches_every_part(kind):
    rng = np.random.default_rng(1)
    for _ in range(10):
        model, data = make_model(sample_shape(rng, (kind,)))
        set_params(model, data, [0.7, 2.0, 0.01, -0.01])
        pairs = [model.pair(i) for i in range(model.npair)]
        assert all(p.friction[0] == (0.7 if "table" in p.name else 0.3) for p in pairs)
        data.qpos[7] = 1.0  # pusher out of the way
        for _ in range(200):
            mujoco.mj_step(model, data)
        assert np.abs(data.qpos[[0, 1, 4, 5]]).max() < 1e-3


def test_tilt_is_reported_without_changing_the_recording():
    model, data = make_model()
    _, theta, start, actions = PART_B_CLOSE.sample_pair(np.random.default_rng(0))
    obs, tilt = rollout(model, data, theta, start, actions, with_tilt=True)
    assert np.array_equal(obs, rollout(model, data, theta, start, actions))
    assert tilt.shape == (len(start),) and (tilt >= 0).all()


def test_shape_setups_keep_the_objects_and_pushes():
    base, right, wrong = (generate(60, split="test", workers=1, setup=s)
                          for s in (PART_B_CLOSE, SHAPES, SHAPES_WRONG))
    for k in ("theta_nom", "theta_real", "actions"):
        assert np.array_equal(base[k], right[k]) and np.array_equal(base[k], wrong[k])
    assert np.array_equal(right["shape_nom"], right["shape_real"])
    assert np.array_equal(right["obs_real"], wrong["obs_real"])
    mistaken = (wrong["shape_nom"] != wrong["shape_real"]).any(1)
    assert 15 < mistaken.sum() < 45
    assert set(right["shape_real"][:, 0]) == {0, 1}  # no L-shapes in training
    assert all(np.isfinite(v).all() for v in wrong.values())
