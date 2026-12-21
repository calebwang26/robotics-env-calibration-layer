"""A21: off-center center of mass on real pusher paths. No MIT Push data needed."""

import numpy as np

from payoff import bench_a21 as a21
from tests.test_a12 import straight_tip


def test_true_com_off_center_and_fixed():
    for fold in range(20):
        c = a21.true_com(fold)
        assert 0.010 <= np.linalg.norm(c) <= 0.035
        np.testing.assert_array_equal(c, a21.true_com(fold))
    np.testing.assert_allclose(a21.truth(3)[:2], [0.24, 0.25])


def test_gap_reality_changes_contact_only_there():
    th = a21.truth(0)
    _, same = a21.reality_world(th, "same")
    _, gap = a21.reality_world(th, "gap")
    assert same.pusher_friction == 0.25 and same.condim == 3 and same.cone == "pyramidal"
    assert gap.pusher_friction == 0.5 and gap.condim == 4 and gap.torsional == 0.005 and gap.cone == "elliptic"


def test_recordings_noisy_reproducible_and_move_differently_with_com():
    tip = straight_tip(0.01)
    a = a21.recorded(a21.truth(0), "same", [tip], np.random.default_rng(1))[0]
    b = a21.recorded(a21.truth(0), "same", [tip], np.random.default_rng(1))[0]
    np.testing.assert_array_equal(a.obj, b.obj)
    centered = np.array([0.24, 0.25, 0.0, 0.0])
    p1 = a21.reality_pose(centered, "same", tip, [tip[-1, 0]])[0]
    p2 = a21.reality_pose(np.array([0.24, 0.25, 0.03, 0.0]), "same", tip, [tip[-1, 0]])[0]
    assert abs(p1[2] - p2[2]) > 1e-3   # an off-center mass turns the block differently
