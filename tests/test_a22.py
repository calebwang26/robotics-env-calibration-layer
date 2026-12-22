"""A22: the simulated gantry rig, its editors & its benchmark. Nothing here is a result."""

import math

import numpy as np
import pytest

from payoff import a22_editor as ae
from payoff import bench_a22 as ba
from payoff import gantry as g
from payoff.editor import to_params

SIZE = (0.10, 0.08, 0.05)


def pushes(speed=(0.1,), offset=0.0, yaw=0.0, accel=1.0):
    speed = np.array(speed, dtype=float)
    return g.Pushes(speed, np.full(len(speed), offset), np.full(len(speed), yaw), accel)


def params(friction=0.4, mass=0.4, com_x=0.0, com_y=0.0):
    return {"friction": friction, "mass": mass, "com_x": com_x, "com_y": com_y}


@pytest.fixture
def sim():
    s = g.Gantry(SIZE)
    yield s
    s.close()


@pytest.mark.parametrize("speed, accel", [(0.2, 0.5), (0.05, 3.0), (0.5, 0.5)])
def test_carriage_profile(speed, accel):
    t = np.linspace(-0.1, 5, 200_001)
    x, v = g.carriage(t, speed, accel)
    assert x[0] == 0 and v[0] == 0 and v[-1] == 0
    assert x[-1] == pytest.approx(g.TRAVEL)
    assert v.max() == pytest.approx(min(speed, math.sqrt(accel * g.TRAVEL)), rel=1e-3)
    np.testing.assert_allclose(np.gradient(x, t), v, atol=1e-4)
    assert np.abs(np.gradient(v, t)).max() <= accel * 1.001


@pytest.mark.parametrize("offset, yaw", [(0, 0), (0.03, 0.3), (-0.032, -0.35), (0.032, -0.35)])
def test_push_starts_just_touching(sim, offset, yaw):
    x = g.touching_x(SIZE, offset, yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.abs([c * x + s * offset, -s * x + c * offset]) - np.array(SIZE[:2]) / 2
    assert math.hypot(*np.maximum(local, 0)) == pytest.approx(g.TIP_RADIUS, abs=1e-9)
    t, pose, force, ok = sim.trace(params(), pushes(offset=offset, yaw=yaw))
    assert t[0] == pytest.approx(0) and ok[0]
    np.testing.assert_allclose(pose[0, 0], [0, 0, yaw], atol=1e-4)  # it did not move while settling
    assert abs(force[0, 0]) < 0.01


@pytest.mark.parametrize("friction, mass", [(0.2, 0.1), (0.3, 0.5), (0.8, 0.8)])
def test_steady_force_is_friction_times_weight(sim, friction, mass):
    t, pose, force, ok = sim.trace(params(friction, mass), pushes())
    steady = force[0, (t > 0.5) & (t < 0.95)].mean()
    assert ok[0]
    assert steady == pytest.approx(friction * mass * 9.81, rel=0.05)
    assert pose[0, -1, 0] == pytest.approx(g.TRAVEL, abs=0.003)


@pytest.mark.parametrize("tip_friction, low, high", [(0.001, 0.97, 1.05), (0.3, 1.08, 1.25)])
def test_extra_force_while_speeding_up_gives_the_mass(sim, tip_friction, low, high):
    """Force less friction x weight, over the acceleration, is the mass moved. With the
    rig's tip friction it reads high: the tip also presses the box down on the table."""
    friction, mass = 0.2, 0.6
    t, pose, force, _ = sim.trace(params(friction, mass), pushes((0.2,), accel=0.5),
                                  g.Reality(pusher_friction=tip_friction))
    speed = np.gradient(pose[0, :, 0], t)
    i, j = np.searchsorted(t, [0.2, 0.35])
    impulse = np.trapezoid(force[0, i:j + 1], t[i:j + 1]) - friction * mass * 9.81 * (t[j] - t[i])
    gained = np.mean(speed[j - 5:j + 6]) - np.mean(speed[i - 5:i + 6])
    assert low < impulse / gained / (mass + g.TIP_MASS) < high


def test_realities_change_what_they_name(sim):
    p = params(0.3, 0.5)
    base, both = sim.model_with(p), sim.model_with(p, g.REALITIES["both"])
    joint = both.joint("tip_x")
    assert both.jnt_stiffness[joint.id] == 2500 and base.jnt_stiffness[joint.id] == 5000
    assert both.dof_damping[joint.dofadr[0]] == pytest.approx(2 * math.sqrt(2500 * 0.02))
    assert both.pair_friction[0, 0] == 0.5 and base.pair_friction[0, 0] == 0.3
    assert both.opt.cone != base.opt.cone
    box = both.geom("box").id
    assert both.geom_condim[box] == 4 and base.geom_condim[box] == 3
    assert both.geom_friction[box, 1] == 0.005
    # Force scale alone is a pure factor.
    a = sim.record(p, pushes()).frames
    b = sim.record(p, pushes(), g.Reality(force_scale=1.03)).frames
    np.testing.assert_allclose(b[..., 3:], 1.03 * a[..., 3:])
    np.testing.assert_array_equal(b[..., :3], a[..., :3])


def test_sensor_frames():
    t = np.arange(0, g.RECORD_SECONDS + 1e-9, g.TIMESTEP)
    for rate, per_frame in ((80, 3), (320, 12), (1000, 37.5)):
        count = g.readings_per_frame(rate)
        assert count.sum() == rate * g.RECORD_SECONDS and count.mean() == per_frame
        np.testing.assert_allclose(g.sensor_frames(t, np.full(len(t), 2.0), rate), 2.0)
        late = g.sensor_frames(t, t, rate, delay=0.010)
        np.testing.assert_allclose((g.sensor_frames(t, t, rate) - late)[1:], 0.010, atol=1e-9)
    # 80 a second: readings at 12.5, 25 & 37.5 ms make the first frame.
    assert g.sensor_frames(t, t, 80)[0] == pytest.approx(0.025)


def test_space_and_editor_inputs(sim):
    u = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0.3, 0.6, 0.2, 0.9]])
    np.testing.assert_allclose(ae.SPACE.to_unit(ae.SPACE.from_unit(u)), u, atol=1e-12)
    np.testing.assert_allclose(ae.SPACE.from_unit(u[1]), [1.2, 1.0, 0.2, 0.2])
    p = pushes((0.1, 0.2), offset=0.01)
    frames = sim.record(params(), p).frames
    assert ae.observed(frames, None).shape == (2, 40, 3)
    obs = ae.observed(frames, 320)
    assert obs.shape == (2, 40, 4)
    np.testing.assert_allclose(np.sinh(obs[..., 3] * 5) * 0.05, frames[..., g.FORCE[320]], atol=1e-4)
    act = ae.actions(SIZE, p)
    np.testing.assert_allclose(act[0, -1], [1000 * (g.TRAVEL - 0.055), 10], atol=0.01)


def test_noise_sizes_agree_with_the_rules():
    import torch
    torch.manual_seed(0)
    zeros = np.zeros((6000, 5, g.N_FRAMES, g.N_CHANNELS))
    rng = np.random.default_rng(0)
    one = np.stack([ae.add_noise(rng, z) for z in zeros[:1500]])
    for rate in (80, 1000):
        want = math.sqrt(0.02 ** 2 + np.mean(0.02 ** 2 / g.readings_per_frame(rate)))
        noisy = ae.training_noise(rate)(torch.zeros(6000, 5, g.N_FRAMES, 4)).numpy()
        assert (np.sinh(noisy[..., 3] * 5) * 0.05).std() == pytest.approx(want, rel=0.03)
        assert one[..., g.FORCE[rate]].std() == pytest.approx(want, rel=0.03)
        np.testing.assert_allclose(noisy[..., :3].std((0, 1, 2)), ae.POSE_NOISE * ae.POSE_SCALE, rtol=0.03)
    np.testing.assert_allclose(one[..., :3].std((0, 1, 2)), ae.POSE_NOISE, rtol=0.03)
    # The scale error is shared by a whole calibration.
    big = ae.training_noise(80)(torch.full((4000, 2, g.N_FRAMES, 4), math.asinh(10 / 0.05) / 5)).numpy()
    force = np.sinh(big[..., 3] * 5) * 0.05
    assert force.mean((1, 2)).std() == pytest.approx(0.1, rel=0.1)
    assert ae.training_noise(None)(torch.zeros(2, 5, g.N_FRAMES, 3)).shape == (2, 5, g.N_FRAMES, 3)


def test_failed_pushes_are_redrawn_alone():
    class Fake:
        """Fails every push slower than 0.1 m/s; frames hold the push's speed."""
        def record(self, p, pushes, reality):
            frames = np.repeat(pushes.speed[:, None, None], g.N_FRAMES, 1)
            return g.Recording(frames, pushes.speed >= 0.1)
    got, frames, redrawn = ae.good_pushes(np.random.default_rng(3), Fake(), SIZE, 5, 1.0, [({}, g.SAME)])
    first = ae.sample_pushes(np.random.default_rng(3), SIZE, 5, 1.0).speed
    kept = first >= 0.1
    assert redrawn >= (~kept).sum() > 0 and np.all(got.speed >= 0.1)
    np.testing.assert_array_equal(got.speed[kept], first[kept])
    np.testing.assert_array_equal(frames[0][:, 0, 0], got.speed)


def test_pairs_repeat_and_stay_in_range():
    a, b = ae.make_pairs((7, 0, 3, g.TIMESTEP)), ae.make_pairs((7, 0, 3, g.TIMESTEP))
    for k in ae.KEYS:
        np.testing.assert_array_equal(a[k], b[k])
    assert a["real"].shape == (3, 5, 40, 6) and a["actions"].shape == (3, 5, 40, 2)
    for k in ("theta_nom", "theta_real"):
        assert np.all(a[k] >= ae.SPACE.low - 1e-6) and np.all(a[k] <= ae.SPACE.high + 1e-6)


def test_loss():
    real = np.zeros((2, g.N_FRAMES, g.N_CHANNELS))
    off = real.copy()
    off[..., 0], off[..., g.FORCE[80]] = 0.002, 0.06  # 2 & 3 noise sizes
    assert ae.loss_of(off, real, None) == pytest.approx(4)
    assert ae.loss_of(off, real, 80) == pytest.approx(13)
    assert ae.loss_of(off, real, 320) == pytest.approx(4)
    off[..., 0] = np.nan
    assert ae.loss_of(off, real, None) == 100


def test_hand_formula_on_an_ideal_recording():
    p = pushes((0.2, 0.15), accel=0.5)
    friction, mass = 0.3, 0.5
    end, real = g.frame_times(), np.zeros((2, g.N_FRAMES, g.N_CHANNELS))
    for i, v in enumerate(p.speed):
        real[i, :, 3] = friction * mass * 9.81 + (mass + g.TIP_MASS) * 0.5 * (end <= v / 0.5)
    theta, steady, extra = ae.hand_formula(p, real)
    assert steady and extra
    np.testing.assert_allclose(theta, [friction, mass, 0, 0], rtol=1e-9)
    # 3 m/s^2 & slow: no frame lies wholly in the ramp, so mass falls back to the middle.
    theta, steady, extra = ae.hand_formula(pushes((0.05, 0.05), accel=3.0), real)
    assert steady and not extra and theta[1] == pytest.approx(ae.MIDDLE[1])


def test_cma_finds_a_noise_free_product(sim):
    truth, p = np.array([0.3, 0.4, 0.0, 0.0]), pushes((0.1, 0.2), accel=0.5)
    real = ae.simulate(sim, truth, p)
    got = ae.cma_es(sim, p, real, ae.MIDDLE, worlds=160)
    assert got[0] * got[1] == pytest.approx(0.12, rel=0.1)


def test_score_and_tables_run_end_to_end(tmp_path, monkeypatch):
    """Random, untrained editors: the plumbing only."""
    monkeypatch.setattr(ba, "ACCELS", (3.0,))
    monkeypatch.setattr(ba, "N_HELD_OUT", 2)
    from editor.model import Editor, load_editor, save_editor
    for name, rate in ae.EDITORS.items():
        save_editor(Editor(ae.SPACE, **ae.dims(rate)), tmp_path / f"{name}.pt")
    loaded = load_editor(tmp_path / "E80.pt")
    assert loaded.setup == ae.SPACE
    cells = [c for i in (0, 1) for c in ba.score_object((i, str(tmp_path / "{}.pt"), 0.001, 16))]
    assert len(cells) == 2 * 4
    for c in cells:
        want = set(ba.ROWS) - (set() if c["reality"] in ba.CMA_REALITIES else {"CMA-ES"})
        assert set(c["rows"]) == want
        assert c["rows"]["middle"]["theta"] == ae.MIDDLE.tolist()
    text = ba.tables(cells)
    assert "**both, 3 m/s^2** (2 of 2 objects" in text and "nan [" not in text


def test_one_run_only(tmp_path):
    (tmp_path / "pairs.npz").write_text("x")
    with pytest.raises(SystemExit):
        ba.fresh(tmp_path / "pairs.npz")
