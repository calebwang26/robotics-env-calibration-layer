"""A26: the pretend rig with many small errors. Nothing here is a result."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import bench_a26 as b
from payoff import gantry as g
from payoff import rehearsal as r
from payoff.editor import to_params
from tests.test_a25 import ckpt  # noqa: F401  (fixture: untrained editors)

DT = 0.001


def drawn(seed=0):
    rng = np.random.default_rng(seed)
    return r.draw_rig(rng), r.draw_box(rng), r.draw_pushes(rng, ae.N_PUSH)


def quiet(sizes, seed=0, accel=1.0, **changes):
    """Noise-free (true pushes, measured pushes, frames), with luck or box changed."""
    rig, box, luck = drawn(seed)
    luck = replace(luck, **changes)
    sim = r.RealRig(box.size, DT)
    try:
        pushes, frames, _ = r.record(sim, np.random.default_rng(9), rig, box, luck, sizes, accel, noise=False)
    finally:
        sim.close()
    return ae.sample_pushes(np.random.default_rng(9), box.size, ae.N_PUSH, accel), pushes, frames


def test_conditions_are_the_rules():
    assert len(b.CONDITIONS) == 26 and len(b.CELLS) == 34 and len(r.GROUPS) == 9
    assert b.CONDITIONS["clean"] == r.every(0) and b.CONDITIONS["expected"] == r.every(1)
    assert b.CONDITIONS["only path start"] == r.Sizes(path=1)
    assert b.CONDITIONS["all but box"] == replace(r.every(1), box=0)
    assert b.CONDITIONS["vibration 0.3 N"].vibration == pytest.approx(3)
    assert not b.CONDITIONS["not told"].told
    rig = drawn()[0]
    assert r.believed(rig, r.every(0)) == r.believed(rig, b.CONDITIONS["not told"]) == g.SAME
    told = r.believed(rig, r.every(1))
    assert abs(told.stiffness / rig.stiffness - 1) <= 0.2 and abs(told.pusher_friction / rig.pusher_friction - 1) <= 0.2
    assert told.torsional == 0


def test_clean_is_a22s_rig():
    true, measured, frames = quiet(r.Sizes())
    box = drawn()[1]
    sim = g.Gantry(box.size, DT)
    old = sim.record(to_params(box.truth, box.size), true).frames
    sim.close()
    for name in ("speed", "offset", "yaw"):
        np.testing.assert_allclose(getattr(measured, name), getattr(true, name), atol=1e-12)
    use = [0, 1, 2, g.FORCE[320]]
    np.testing.assert_allclose(frames[..., use], old[..., use], atol=1e-6)
    # The 80 made from the 320 is nearly the 80 read directly.
    assert np.abs(frames[..., g.FORCE[80]] - old[..., g.FORCE[80]])[:, 2:].max() < 0.1


def test_noise_is_a22s():
    rig, box, luck = drawn()
    t = np.arange(0, g.RECORD_SECONDS + DT / 2, DT)
    pushes = ae.sample_pushes(np.random.default_rng(0), box.size, 5, 1.0)
    pose, force = np.zeros((5, len(t), 3)), np.ones((5, len(t)))
    out = np.array([r.measure(t, pose, force, DT, rig, box, pushes, replace(luck, noise_seed=s), r.Sizes())[1]
                    for s in range(200)])
    np.testing.assert_allclose(out[..., g.POSE].std((0, 1, 2)), ae.POSE_NOISE, rtol=0.03)
    f = out[..., g.FORCE[320]]
    within = (f - f.mean(-1, keepdims=True)).std()
    assert within == pytest.approx(ae.FORCE_NOISE / math.sqrt(12), rel=0.05)
    assert f.mean((1, 2)).std() == pytest.approx(math.hypot(ae.FORCE_SCALE, ae.FORCE_ZERO / math.sqrt(5)), rel=0.15)


def test_signs_of_the_clocks():
    """A ramp makes each shift readable: late frames show more, a delayed force less."""
    rig, box, luck = drawn()
    rig = replace(rig, u_delay=1.0)
    luck = replace(luck, path=np.ones(5), delay=np.zeros(5))
    t = np.arange(0, g.RECORD_SECONDS + DT / 2, DT)
    pushes = ae.sample_pushes(np.random.default_rng(0), box.size, 5, 1.0)
    pose, force = np.zeros((5, len(t), 3)), np.tile(t, (5, 1))
    pose[..., 0] = t
    look = lambda s: r.measure(t, pose, force, DT, rig, box, pushes, luck, s, noise=False)[1][:, 5:30]
    clean, late, delayed = look(r.Sizes()), look(r.Sizes(path=1)), look(r.Sizes(timing=1))
    for c in (0, g.FORCE[320], g.FORCE[80]):
        np.testing.assert_allclose(late[..., c] - clean[..., c], 0.003, atol=1e-9)
    np.testing.assert_allclose(delayed[..., g.FORCE[320]] - clean[..., g.FORCE[320]], -0.001, atol=1e-9)
    np.testing.assert_allclose(delayed[..., 0], clean[..., 0], atol=1e-12)


def test_smoothing_keeps_the_mean():
    x = np.zeros((1, 101))
    x[0, 50] = 1
    y = r.smooth(x, 0.010, DT)
    assert y.shape == x.shape and y.sum() == pytest.approx(1) and y[0, 45] == pytest.approx(1 / 11)
    assert (y @ np.arange(101))[0] == pytest.approx(50)
    np.testing.assert_allclose(r.smooth(np.ones((1, 30)), 0.01, DT), 1)


def test_a_crooked_marker_is_consistent():
    """The lab sees a turned, shifted box: its start agrees with its pushes."""
    true, measured, frames = quiet(r.Sizes(camera=1), placed=np.zeros((5, 3)))
    box = drawn()[1]
    turn = math.radians(0.5) * box.marker[2]
    np.testing.assert_allclose(measured.yaw - true.yaw, turn, atol=1e-12)
    np.testing.assert_allclose(frames[:, 0, :2], 0, atol=1e-3)
    np.testing.assert_allclose(frames[:, 0, 2], measured.yaw, atol=0.02)
    assert (np.abs(measured.offset - true.offset) < 0.004).all()


def test_box_of_shell_and_contents():
    _, box, _ = drawn()
    box = replace(box, truth=np.array([0.3, 0.5, 0.0, 0.0]))
    # The same total, whichever way it is split, if both parts are uniform blocks.
    com_z, inertia = r.shell_and_contents(box)
    assert -box.size[2] / 2 < com_z < 0 and r.possible(com_z, inertia, box.size)
    assert "com_z" not in r.true_params(box, 0)
    for seed in range(200):
        _, box, _ = drawn(seed)
        for amount in (0.5, 1, 2):
            p = r.true_params(box, amount)   # the scene refuses impossible ones
            ixx, iyy, izz = (p[f"inertia_{a}"] for a in ("xx", "yy", "zz"))
            assert min(ixx, iyy, izz) > 0 and 2 * max(ixx, iyy, izz) < ixx + iyy + izz
        assert box.truth[1] * (9.81 * box.truth[0] + 3) <= 8


@pytest.mark.parametrize("group", r.GROUPS)
def test_every_group_does_something(group):
    _, _, clean = quiet(r.Sizes())
    _, _, frames = quiet(replace(r.Sizes(), **{group: 1.0}))
    assert np.isfinite(frames[..., [0, 1, 2, g.FORCE[320], g.FORCE[80]]]).all()
    assert np.abs(frames - clean)[..., [0, 1, 2, g.FORCE[320]]].max() > 1e-4


def test_double_runs_on_many_boxes():
    for seed in range(8):
        assert quiet(r.every(2), seed, accel=3.0)[1] is not None


def test_end_to_end(ckpt):  # noqa: F811
    """One box through every cell; copies of it stand in for the others in the tables."""
    real = b.score_box((1, 1, ckpt, DT, b.CELLS, 16))
    assert len(real) == 34 and all(set(b.EDITORS) <= set(c["rows"]) for c in real)
    assert sum("CMA-ES" in c["rows"] for c in real) == 2
    assert b.score_box((1, 1, ckpt, DT, b.CELLS[:2], 16)) == real[:2]
    cells = [dict(c, rig=rig, box=box) for rig in (0, 1) for box in (0, 1) for c in real]
    text = b.tables(json.loads(json.dumps(cells)))
    assert "(vi) retrain" in text and "nan" not in text


def fake(errors, bad_rigs=0, cma=0.02):
    rng, cells = np.random.default_rng(0), []
    for cond, accel in b.CELLS:
        for rig in range(25):
            for box in range(20):
                truth = np.array([0.5, 0.5, 0, 0])
                e = errors.get(cond, 0.02) if rig >= bad_rigs else 0.3
                make = lambda e: (lambda t: {"theta": t.tolist(), **a22.errors(t, truth, (.1, .1, .05))})(
                    truth * (1 + e * rng.uniform(0.9, 1.1)))
                rows = {x: make(e) for x in (*b.EDITORS, "hand formula")}
                if box < 4:
                    rows["CMA-ES"] = make(cma)
                cells.append({"rig": rig, "box": box, "condition": cond, "accel": accel, "truth": truth.tolist(),
                              "redrawn": 0, "rows": rows})
    return b.Results(cells)


def test_verdicts():
    res = fake({"clean": 0.01, "double": 0.2, "vibration 1 N": 0.2, "expected": 0.08, "all but path start": 0.03,
                **{f"all but {n}": 0.08 for x, n in b.NAMES.items() if x != "path"}})
    assert b.ready(res, "E320", 1.0) == "yes" and b.ready(res, "E320", 1.0, "double") == "no"
    assert b.costs_most(res, "E320")[0] == "path" and b.vibration_allowed(res, "E320") == 0.3
    assert b.box_counts(res, "E320")[20] == 1 and b.retrain(res).startswith("not needed")
    lucky = fake({}, bad_rigs=6)
    assert b.ready(lucky, "E320", 1.0) == "partly" and lucky.rigs_good("expected", 1.0, "E320") == 19
    worse = fake({"expected": 0.05, **{f"all but {n}": 0.08 for n in b.NAMES.values()}})
    assert b.costs_most(worse, "E320")[0] is None
    failed = {"expected": 0.2}
    assert b.retrain(fake(failed)).startswith("yes") and b.retrain(fake(failed, cma=0.2)).startswith("no")


def test_told_start():
    """Told a touching start it is the plain simulator; told a gap, the box moves later."""
    from payoff import bench_a26_start as s
    from payoff.bench_a23 import Believed
    rig, box, luck = drawn()
    rig = replace(rig, torsional=0.0)
    pushes = ae.sample_pushes(np.random.default_rng(9), box.size, ae.N_PUSH, 1.0)
    real, sim = r.RealRig(box.size, DT), g.Gantry(box.size, DT)
    params = to_params(box.truth, box.size)
    plain = Believed(sim, g.Reality(pusher_friction=rig.pusher_friction, stiffness=rig.stiffness)).record(params, pushes)
    at = lambda mm: s.Told(real, rig, box, replace(luck, start=np.full(5, mm / 1000))).record(params, pushes).frames
    use = [0, 1, 2, g.FORCE[320]]
    np.testing.assert_allclose(at(0.0)[..., use], plain.frames[..., use], atol=1e-6)
    assert (at(-0.3)[:, 5, 0] < plain.frames[:, 5, 0]).all()
    real.close(), sim.close()
