"""Tests for C13: the MIT Push reader, the replay simulator & the benchmark's pieces.
Tiny synthetic pushes only: no data downloaded, no network.

Run with: uv run python -m pytest tests/test_c13.py
"""

import json
import math
import zipfile

import numpy as np
import pytest

from envs.planar_replay import Body, Contact, replay, scene_xml
from payoff import bench_c13 as bc
from physest.datasets import mitpush as mp

NAME = "motion_surface=plywood_shape=rect1_a=0_v=20_i=0.000_s=0.500_t=0.000_rep=0007.json"
BODY = Body((0.09, 0.09), 0.013, 0.837)


def straight_push(start=(0.0, 0.05), end=(0.0, 0.04), seconds=0.5, n=50):
    """Pusher path in the object's start frame: time, x, y."""
    t = np.linspace(0, seconds, n)
    return np.column_stack([t, np.linspace(start[0], end[0], n), np.linspace(start[1], end[1], n)])


def record(object_start=(0.4, 0.1, math.pi / 2)):
    """A JSON-like push in the robot frame: the object starts rotated by 90 degrees,
    the pusher touches its side & moves 1 cm along the object's -y."""
    x0, y0, th = object_start
    c, s = math.cos(th), math.sin(th)

    def robot(x, y):
        return x0 + c * x - s * y, y0 + s * x + c * y
    tip = [[100.0 + k * 0.1, *robot(0.0, 0.05 - 0.001 * k), 0.0] for k in range(11)]
    tip.insert(3, list(tip[3]))  # a repeated row, as in the raw files
    obj = [[99.99 + k * 0.1, *robot(0.0, -0.0005 * k), th + 0.01 * k] for k in range(12)]
    return {"tip_pose": tip, "object_pose": obj, "ft_wrench": [[100.0, 0.0, 0.0, 0.0]]}


def test_parse_name_and_push_type():
    p = mp.parse_name(NAME)
    assert p == {"surface": "plywood", "shape": "rect1", "a": 0.0, "v": 20.0, "side": 0,
                 "s": 0.5, "t": 0.0, "rep": 7}
    assert mp.push_type(NAME) == mp.push_type(NAME.replace("0007", "0042"))
    with pytest.raises(ValueError):
        mp.parse_name("something_else.json")


def test_load_push_moves_into_object_start_frame():
    push = mp.load_push(record())
    assert push.tip.shape == (11, 3)  # the repeated row is dropped
    assert push.tip[0, 0] == 0.0
    np.testing.assert_allclose(push.tip[0, 1:], [0.0, 0.05], atol=2e-4)
    np.testing.assert_allclose(push.tip[-1, 1:], [0.0, 0.04], atol=2e-4)
    assert push.travel() == pytest.approx(0.01, abs=1e-6)
    final = push.final()  # object at the pusher's last time (1.0 s)
    np.testing.assert_allclose(final[:2], [0.0, -0.005], atol=3e-4)
    assert final[2] == pytest.approx(0.1, abs=0.002)


def test_push_zip_reads_a_tiny_archive(tmp_path):
    path = tmp_path / "tiny.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("rect1_json/" + NAME, json.dumps(record()))
    pz = mp.PushZip(path)
    assert pz.names() == [NAME]
    assert pz.load(NAME).tip.shape == (11, 3)
    (tmp_path / "unreliable_files.txt").write_text(NAME + "\n")
    assert mp.unreliable(tmp_path) == {NAME}
    assert mp.unreliable(tmp_path / "missing") == set()


def test_scene_uses_mujoco_defaults():
    xml = scene_xml(BODY, Contact())
    assert 'condim="3"' in xml and 'friction="1.0 1.0 0.005 0.0001 0.0001"' in xml
    assert 'solref="0.02 1.0"' in xml and 'timestep="0.002"' in xml


def test_replay_no_contact_leaves_object_still():
    tip = straight_push(start=(0.0, 0.08), end=(0.0, 0.09))  # moving away
    out = replay(BODY, Contact(), tip, [0.25, 0.5])
    assert np.abs(out).max() < 1e-4


def test_replay_centre_push_moves_straight():
    tip = straight_push(start=(0.0, 0.0498), end=(0.0, 0.0398))  # 1 cm into side 0's middle
    out = replay(BODY, Contact(table_friction=0.24, pusher_friction=0.25), tip, [0.5])[0]
    assert out[1] == pytest.approx(-0.01, abs=0.002)
    assert abs(out[0]) < 0.001 and abs(out[2]) < math.radians(1)


def test_final_errors_counts_blow_up_as_no_motion():
    push = mp.load_push(record())
    pos, ang = bc.final_errors(np.array([np.nan, 0, 0]), push)
    assert pos == pytest.approx(np.linalg.norm(push.final()[:2]))
    assert ang == pytest.approx(abs(push.final()[2]))
    assert bc.final_errors(push.final(), push) == (0.0, 0.0)


def test_unit_round_trip_and_defaults_start():
    for spec in (bc.FIT_B, bc.FIT_C):
        params = bc.to_params(np.full(len(spec), 0.3), spec)
        np.testing.assert_allclose(bc.to_unit(params, spec), 0.3)
        unit = bc.to_unit(bc.DEFAULTS, spec)
        assert np.all((unit >= 0.01) & (unit <= 0.99))
    body, contact = bc.world({}, False)
    assert contact == Contact() and body.mass == 0.837
    _, contact = bc.world({}, True)
    assert contact.condim == 6 and contact.solref == (0.02, 1.0)


def test_draw_folds_is_fixed_and_keeps_train_and_test_apart():
    names = [f"motion_surface=plywood_shape=rect1_a=0_v=20_i={side}.000_s={s / 10:.3f}"
             f"_t={t / 10:.3f}_rep={r:04d}.json"
             for side in (0, 1) for s in range(11) for t in range(-5, 6) for r in range(3)]
    skip = {names[0]}
    folds = bc.draw_folds(names, skip)
    assert folds == bc.draw_folds(names, skip) and len(folds) == bc.N_FOLDS
    for fold in folds:
        assert len(fold["train"]) == bc.K_TRAIN and len(fold["test"]) == bc.N_TEST
        kinds = [mp.push_type(n) for n in fold["train"] + fold["test"]]
        assert len(set(kinds)) == len(kinds)
        for n in fold["train"] + fold["test"]:
            assert mp.parse_name(n)["side"] == 0 and n not in skip
        for pick, others in zip(fold["test"], fold["floor"]):
            assert pick not in others and len(others) <= 2
            assert {mp.push_type(o) for o in others} <= {mp.push_type(pick)}


def test_calibrate_runs_on_a_tiny_budget():
    tip = straight_push(start=(0.02, 0.0498), end=(0.02, 0.0398))
    truth = replay(BODY, Contact(table_friction=0.3, pusher_friction=0.3), tip,
                   np.linspace(0, 0.5, 11))
    push = mp.Push("synthetic", tip, np.column_stack([np.linspace(0, 0.5, 11), truth]))
    for spec, contact_fit in ((bc.FIT_B, False), (bc.FIT_C, True)):
        params, loss, used = bc.calibrate([push], spec, contact_fit, seed=0, worlds=8)
        assert set(params) == {name for name, *_ in spec}
        assert used >= 8 and loss < bc.LOSS_CAP ** 2
