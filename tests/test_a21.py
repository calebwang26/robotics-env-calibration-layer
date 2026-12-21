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


def test_rerun_has_c10s_cones():
    """C10 plans elliptic against a pyramidal reality (bench_c13.C10_WORLDS)."""
    from payoff import bench_c13 as c13
    planner, real = (w[1] for w in c13.C10_WORLDS)
    _, gap = a21.reality_world(a21.truth(0), "gap_c10")
    assert a21.CAL_CONE["gap_c10"] == planner.cone == "elliptic"
    assert (gap.cone, gap.condim, gap.torsional, gap.pusher_friction) == \
        (real.cone, real.condim, real.torsional, real.pusher_friction)
    assert a21.reality_world(a21.truth(0), "same_c10")[1].cone == "elliptic"


def test_calibrator_cone_reaches_every_replay_and_is_restored(monkeypatch):
    from payoff import a12_editor as ae
    from payoff import bench_a20 as a20
    from payoff import bench_c13 as c13
    seen, real_replay = set(), c13.replay

    def spy(body, contact, *args, **kwargs):
        seen.add(contact.cone)
        return real_replay(body, contact, *args, **kwargs)
    monkeypatch.setattr(c13, "replay", spy)
    monkeypatch.setattr(ae, "replay", spy)
    tip = straight_tip(0.01)
    pushes = a21.recorded(a21.truth(0), "same_c10", [tip], np.random.default_rng(1))
    seen.clear()
    with ae.calibrator_cone("elliptic"):
        a20.cma_com(pushes, "measured", 0, worlds=6)
        a21.particle_com(pushes, "measured")
        a21.final_error(a21.truth(0), np.zeros(3), tip)
    assert seen == {"elliptic"}
    assert ae.world(a21.truth(0))[1].cone == "pyramidal"
