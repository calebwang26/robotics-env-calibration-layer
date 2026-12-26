"""A pretend real rig with many small errors at once (tracker item A26). SIMULATED.

Rules: `docs/a26_rules.md` (committed before this code). It is A22's gantry
(`payoff/gantry.py`) seen the way a real one would be: `record` returns only what
the lab would have, the measured pushes & the frames built from the camera's &
load cell's recordings. Every error is drawn as a share of its range first & given
its size by `Sizes`, so conditions differ in sizes only, never in luck.

Choices the rules leave open:

    time       a frame the lab labels t (since the carriage's start, as it believes)
               was taken at t + e; a reading labelled t shows the force of t + e - delay
    vibration  added before the amplifier's smoothing, which therefore removes part of it
    80 a second  each reading is five of the 320's, weighted 1/2 1 1 1 1/2, so that it
               is centered on its own time
    box        at twice the size, a departure from uniform that no real body could
               have is shrunk until it is possible
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, fields, replace

import mujoco
import numpy as np

from payoff import a22_editor as ae
from payoff import gantry as g
from payoff.editor import to_params
from payoff.env import BOX_ID, yaw_of

RATE = 320                    # readings a second
WALL = 0.002                  # m, the printed shell's
CAMERA_FPS = 30.0
VIBRATION = 0.1               # N at size 1
FORCE_LIMIT, HIGHEST_ACCEL = 8.0, 3.0   # N, m/s^2


@dataclass(frozen=True)
class Sizes:
    """Size of each group of errors: 0 = absent, 1 = the rules' "expected"."""
    timing: float = 0.0
    path: float = 0.0
    scale: float = 0.0
    vibration: float = 0.0
    contact: float = 0.0
    table: float = 0.0
    start: float = 0.0
    box: float = 0.0
    camera: float = 0.0
    told: bool = True         # spring & pusher friction measured & given to the simulator


GROUPS = tuple(f.name for f in fields(Sizes) if f.name != "told")


def every(size):
    return Sizes(**{name: float(size) for name in GROUPS})


@dataclass(frozen=True)
class RigDraw:
    """One rig. Fields called u_ are even in -1 to 1."""
    u_delay: float
    smoothing: float          # s
    u_scale: float
    stiffness: float          # N/m, true
    pusher_friction: float    # true
    u_told: np.ndarray        # [2] errors of the two above
    torsional: float          # m
    weaker: float             # share of friction missing across the push
    u_tilt: np.ndarray        # [2]
    u_distance: float


def draw_rig(rng):
    u = lambda *shape: rng.uniform(-1, 1, *shape)
    return RigDraw(u(), rng.uniform(0.003, 0.012), u(), math.exp(rng.uniform(*np.log([2500, 10000]))),
                   rng.uniform(0.15, 0.5), u(2), rng.uniform(0, 0.005), rng.uniform(0, 0.15), u(2), u())


@dataclass(frozen=True)
class BoxDraw:
    size: np.ndarray
    truth: np.ndarray         # friction, mass, center of mass (shares), as A22
    guess: np.ndarray
    shell: float              # share of the mass
    floor: float              # contents' share of the inner floor, each way
    fill: float               # & of the inner height
    marker: np.ndarray        # [3] standard normal: x, y, angle


def draw_box(rng):
    while True:
        size, unit = ae.sample_size(rng), rng.uniform(size=4)
        truth = ae.SPACE.from_unit(unit)
        if truth[1] * (truth[0] * ae.GRAVITY + HIGHEST_ACCEL) <= FORCE_LIMIT:
            break
    return BoxDraw(size, truth, ae.SPACE.from_unit(rng.uniform(size=4)), rng.uniform(0.1, 0.5),
                   math.sqrt(rng.uniform(0.5, 1.0)), rng.uniform(0.3, 0.9), rng.normal(size=3))


@dataclass(frozen=True)
class PushDraw:
    """[k] each: one calibration's luck, the same in every condition."""
    delay: np.ndarray
    path: np.ndarray
    hz: np.ndarray            # [k, 3]
    phase: np.ndarray         # [k, 3]
    friction: np.ndarray
    start: np.ndarray         # m, + = past touching
    camera_phase: np.ndarray  # s
    placed: np.ndarray        # [k, 3]
    noise_seed: int


def draw_pushes(rng, k):
    return PushDraw(rng.normal(size=k), rng.normal(size=k), rng.uniform(40, 400, (k, 3)),
                    rng.uniform(0, 2 * math.pi, (k, 3)), rng.normal(size=k), rng.uniform(-0.3e-3, 0.04e-3, k),
                    rng.uniform(0, 1 / CAMERA_FPS, k), rng.normal(size=(k, 3)), int(rng.integers(2 ** 31)))


# ---- the box -------------------------------------------------------------------------------

def solid(mass, size):
    """Inertia of a uniform block about its center, [xx, yy, zz]."""
    x, y, z = np.square(size)
    return mass / 12 * np.array([y + z, x + z, x + y])


def moved(mass, by):
    """What the parallel axis theorem adds when the axis is `by` away."""
    x, y, z = np.square(by)
    return mass * np.array([y + z, x + z, x + y])


def shell_and_contents(draw):
    """(height of the center of mass over mid-height, inertia about the center of mass,
    [xx, yy, zz]). The products of inertia, small here, are left out."""
    size, mass = draw.size, draw.truth[1]
    com = draw.truth[2:] * size[:2]
    inner = size - 2 * WALL
    outer_v, inner_v = np.prod(size), np.prod(inner)
    m_shell, m_in = draw.shell * mass, (1 - draw.shell) * mass
    shell = (solid(outer_v, size) - solid(inner_v, inner)) * m_shell / (outer_v - inner_v)
    shift = com / (1 - draw.shell)
    # Off-center contents must be narrower to stay inside.
    share = np.clip(1 - 2 * np.abs(shift) / inner[:2], 0.1, draw.floor)
    slab = np.array([*share * inner[:2], draw.fill * inner[2]])
    z_in = (slab[2] - inner[2]) / 2
    com_z = z_in * m_in / mass
    center = np.array([*com, com_z])
    inertia = (shell + moved(m_shell, -center)
               + solid(m_in, slab) + moved(m_in, np.array([*shift, z_in]) - center))
    return com_z, inertia


def possible(com_z, inertia, size):
    return (inertia > 0).all() and 2 * inertia.max() < inertia.sum() and abs(com_z) < 0.45 * size[2]


def true_params(draw, amount):
    """The scene's numbers for the box; `amount` 0 = uniform, 1 = shell & contents."""
    params = to_params(draw.truth, draw.size)
    if amount == 0:
        return params
    com_z, inertia = shell_and_contents(draw)
    uniform = solid(draw.truth[1], draw.size)
    while not possible(amount * com_z, uniform + amount * (inertia - uniform), draw.size):
        amount *= 0.9
    ixx, iyy, izz = uniform + amount * (inertia - uniform)
    return {**params, "com_z": amount * com_z, "inertia_xx": ixx, "inertia_yy": iyy, "inertia_zz": izz}


# ---- the rig -------------------------------------------------------------------------------

def smooth(force, width, dt):
    """Running mean over `width` seconds, centered; the ends repeat."""
    n = 2 * round(width / dt / 2) + 1
    pad = np.pad(force, ((0, 0), (n // 2 + 1, n // 2)), mode="edge")
    total = np.cumsum(pad, axis=1)
    return (total[:, n:] - total[:, :-n]) / n


class RealRig(g.Gantry):
    """The gantry with a box & table contact pair, which can depend on direction
    (as `payoff.bench_a25_repair.Rig`) & resist turning."""

    def __init__(self, size, timestep=g.TIMESTEP):
        super().__init__(size, timestep)
        root = ET.fromstring(g.rig_xml(self.size, timestep))
        ET.SubElement(root.find("contact"), "pair", name=f"{BOX_ID}:table", geom1="table", geom2=BOX_ID,
                      condim="3")
        self.base = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self._data = [mujoco.MjData(self.base)]

    def _model(self, params, friction, reality, rig, sizes):
        model = self.model_with({**params, "friction": friction}, replace(reality, torsional=0.0))
        pair = model.pair(f"{BOX_ID}:table").id
        model.pair_friction[pair, 0] *= 1 - sizes.table * rig.weaker   # across the push
        if reality.torsional > 0:
            model.pair_dim[pair] = 4
            model.pair_friction[pair, 2] = reality.torsional
        tilt = np.radians(0.2 * sizes.table * rig.u_tilt)
        down = np.array([*np.sin(tilt), -1.0])
        model.opt.gravity[:] = ae.GRAVITY * down / np.linalg.norm(down)
        return model

    def run(self, rig, box, pushes, luck, sizes):
        """As `Gantry.trace`, with this rig's physics: times, box pose, true force, ok."""
        reality = g.SAME if sizes.contact == 0 else g.Reality(
            rig.pusher_friction, sizes.contact * rig.torsional, "elliptic", rig.stiffness)
        params = true_params(box, sizes.box)
        friction = box.truth[0] * np.maximum(1 + 0.05 * sizes.table * luck.friction, 0.5)
        models = [self._model(params, f, reality, rig, sizes) for f in friction]
        t = self.dt * np.arange(-self.n_settle, self.n_steps + 1)
        starts = np.array([g.touching_x(self.size, o, y) for o, y in zip(pushes.offset, pushes.yaw)])
        starts = starts + sizes.start * luck.start
        path = np.stack([g.carriage(t, v, pushes.accel) for v in pushes.speed])
        goal, goal_v = path[:, 0] + starts[:, None], path[:, 1]
        k, c = reality.stiffness, g.damping_of(reality.stiffness)
        states = np.stack([self._start(m, *row) for m, *row in zip(models, starts, pushes.offset, pushes.yaw)])
        out, _ = self._rollout.rollout(models, self._data, states, (k * goal + c * goal_v)[:, :-1, None])
        out = np.concatenate([states[:, None], out], axis=1)[:, self.n_settle:]
        goal, goal_v = goal[:, self.n_settle:], goal_v[:, self.n_settle:]
        qpos, quat = out[..., 1:9], out[..., 4:8]
        force = k * (goal - qpos[..., 7]) + c * (goal_v - out[..., 15])
        upright = 1 - 2 * (quat[..., 1] ** 2 + quat[..., 2] ** 2)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(out).all((1, 2)) & (upright > math.cos(g.TIP_OVER)).all(1)
        pose = np.stack([qpos[..., 0], qpos[..., 1] + pushes.offset[:, None],
                         np.unwrap(yaw_of(quat), axis=1)], axis=-1)
        return t[self.n_settle:], pose, force, ok


def believed(rig, sizes):
    """The contact & spring the calibrator's simulator is given."""
    if sizes.contact == 0 or not sizes.told:
        return g.SAME
    wrong = 1 + 0.2 * sizes.contact * rig.u_told
    return g.Reality(pusher_friction=rig.pusher_friction * wrong[0], stiffness=rig.stiffness * wrong[1])


def at(t, times, values):
    """values [n] or [n, c] at `times`; before the push & after it, the ends."""
    values = np.asarray(values)
    if values.ndim == 1:
        return np.interp(times, t, values)
    return np.stack([np.interp(times, t, v) for v in values.T], axis=-1)


_READINGS = np.arange(-2, round(g.RECORD_SECONDS * RATE) + 4)   # numbered so that n is at n / RATE
_FIVE = np.array([0.5, 1, 1, 1, 0.5]) / 4


def per_frame(readings):
    """Readings numbered as _READINGS -> {rate: mean in each frame}, as the editors expect."""
    first = -_READINGS[0]
    n = np.arange(1, round(g.RECORD_SECONDS * RATE) + 1)
    frame, count = g.frame_of_reading(RATE), g.readings_per_frame(RATE)
    out = {RATE: np.bincount(frame, readings[first + n], g.N_FRAMES) / count}
    slow = np.convolve(readings, _FIVE, mode="same")[first + n[3::4]]
    out[80] = np.bincount(g.frame_of_reading(80), slow, g.N_FRAMES) / g.readings_per_frame(80)
    return out


def measure(t, pose, force, dt, rig, box, pushes, luck, sizes, noise=True):
    """What the lab has: (measured pushes, frames [k, N_FRAMES, N_CHANNELS]). The
    1,000-a-second channel is not used & holds NaN."""
    k = len(pushes)
    rng = np.random.default_rng(luck.noise_seed)
    on = 1.0 if noise else 0.0
    wobble = VIBRATION * sizes.vibration / 3 * np.sin(
        2 * math.pi * luck.hz[..., None] * t + luck.phase[..., None]).sum(1)
    force = force + wobble
    if sizes.timing > 0:
        force = smooth(force, sizes.timing * rig.smoothing, dt)
    late = 0.003 * sizes.path * luck.path
    delay = sizes.timing * (0.001 * rig.u_delay + 0.0005 * luck.delay)
    gain = (1 + 0.02 * sizes.scale * rig.u_scale) * (1 + on * ae.FORCE_SCALE * rng.normal())
    zero = on * ae.FORCE_ZERO * rng.normal(size=k)

    cam = sizes.camera
    stretch = 1 + 0.005 * cam * rig.u_distance
    off = cam * 0.0005 * box.marker[:2]
    turned = cam * math.radians(0.5) * box.marker[2]
    placed = cam * luck.placed * np.array([0.0002, 0.0002, math.radians(0.2)])
    grid = g.frame_times()
    frames = np.full((k, g.N_FRAMES, g.N_CHANNELS), np.nan)
    offset, yaw = np.empty(k), np.empty(k)
    for i in range(k):
        c, s = np.cos(pose[i, :, 2]), np.sin(pose[i, :, 2])
        marker = pose[i, :, :2] + np.stack([c * off[0] - s * off[1], s * off[0] + c * off[1]], -1)
        c0, s0 = math.cos(pushes.yaw[i]), math.sin(pushes.yaw[i])
        begin = np.array([c0 * off[0] - s0 * off[1], s0 * off[0] + c0 * off[1]])
        seen = np.column_stack([stretch * (marker - begin) - placed[i, :2], pose[i, :, 2] + turned])
        offset[i] = stretch * (pushes.offset[i] - begin[1]) - placed[i, 1]
        yaw[i] = pushes.yaw[i] + turned + placed[i, 2]
        jitter = lambda n: on * ae.POSE_NOISE * rng.normal(size=(n, 3))
        if cam > 0:
            shots = luck.camera_phase[i] + np.arange(-2, math.ceil(g.RECORD_SECONDS * CAMERA_FPS) + 2) / CAMERA_FPS
            frames[i, :, g.POSE] = at(shots, grid, at(t, shots + late[i], seen) + jitter(len(shots)))
        else:
            frames[i, :, g.POSE] = (at(t, grid + late[i], seen) + jitter(len(grid)))
        value = at(t, _READINGS / RATE + late[i] - delay[i], force[i])
        value = gain * value + zero[i] + on * ae.FORCE_NOISE * rng.normal(size=len(value))
        for rate, v in per_frame(value).items():
            frames[i, :, g.FORCE[rate]] = v
    return g.Pushes(pushes.speed, offset, yaw, pushes.accel), frames


def record(sim, rng, rig, box, luck, sizes, accel, noise=True):
    """One calibration's pushes in this world: (measured pushes, frames, redrawn). Pushes
    that tip the box or blow up are redrawn from `rng`, with the same luck."""
    pushes = ae.sample_pushes(rng, box.size, ae.N_PUSH, accel)
    redrawn = 0
    for _ in range(ae.MAX_REDRAWS):
        t, pose, force, ok = sim.run(rig, box, pushes, luck, sizes)
        if ok.all():
            return (*measure(t, pose, force, sim.dt, rig, box, pushes, luck, sizes, noise), redrawn)
        bad = np.flatnonzero(~ok)
        redrawn += len(bad)
        new = ae.sample_pushes(rng, box.size, len(bad), accel)
        for name in ("speed", "offset", "yaw"):
            getattr(pushes, name)[bad] = getattr(new, name)
    return None, None, redrawn
