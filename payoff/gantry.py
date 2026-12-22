"""A simulated gantry rig with a force sensor (tracker item A22).

Rules: `docs/a22_rules.md`. The planned real rig is a laser engraver whose
carriage pushes an object along a commanded path, with a load cell between the
carriage & the pusher. This is that rig in MuJoCo:

    carriage   follows the commanded path exactly: speed up at `accel`, cruise at
               `speed`, stop at `accel`, 10 cm in all, always along +x
    tip        20 g, joined to the carriage by a spring & damper along x (load cell,
               mount & belt); it cannot move sideways or up
    sensor     the spring & damper's force, read 80, 320 or 1,000 times a second; a
               frame's force is the mean of the readings since the frame before
    object     the scene builder's box on its table (`scenes/builder.py`)

Two choices the rules leave open: the rod is modelled by a ball of its radius at
the contact height, so it touches the object at exactly that height; & the tip's
contact is stiffer than MuJoCo's default (TIP_SOLREF).

One push starts with the tip just touching the object. Coordinates: the object's
center starts at the origin, turned by the push's `yaw`, & the tip travels along
the line y = `offset`.
"""

import copy
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from payoff.env import BOX_ID, box_scene, set_box_params, yaw_of
from scenes.builder import scene_xml

# s; 0.001 failed the rules' check (`payoff.bench_a22 timestep`). Turned or off-center
# pushes do not settle at any step tried, down to 0.0000625: the box rattles on its
# four corners, & which of them carries it decides how it turns.
TIMESTEP = 0.0005
SETTLE = 0.2              # s the box rests on the table before the push
RECORD_SECONDS = 1.5
N_FRAMES = 40
FRAME = RECORD_SECONDS / N_FRAMES  # 37.5 ms

TRAVEL = 0.10             # m
TIP_RADIUS = 0.005        # m
TIP_HEIGHT = 0.010        # m above the table, where the tip touches
TIP_MASS = 0.020          # kg
STIFFNESS = 5000.0        # N/m along the push axis
TIP_FRICTION = 0.3        # tip against object
# With MuJoCo's default softness (0.02 s) a tip this light would sink about 10 mm
# into the object under 10 N. This makes the contact stiffer than the rig's spring.
TIP_SOLREF = (0.004, 1.0)

RATES = (80, 320, 1000)   # sensor readings a second
TIP_OVER = math.radians(30)

# Columns of `Recording.frames`
POSE = slice(0, 3)        # x, y (m) & angle (rad)
FORCE = {rate: 3 + i for i, rate in enumerate(RATES)}  # N
N_CHANNELS = 3 + len(RATES)


@dataclass(frozen=True)
class Reality:
    """What differs from the calibrators' simulator; the defaults are that simulator."""
    pusher_friction: float = TIP_FRICTION
    torsional: float = 0.0       # m, table friction against turning; 0 = none (condim 3)
    cone: str = "elliptic"
    stiffness: float = STIFFNESS
    force_scale: float = 1.0
    force_delay: float = 0.0     # s the force clock runs behind the camera's


SAME = Reality()
_CONTACT = dict(pusher_friction=0.5, torsional=0.005, cone="pyramidal")          # C10's change
_RIG = dict(stiffness=2500.0, force_scale=1.03, force_delay=0.010)
REALITIES = {"same": SAME, "contact gap": Reality(**_CONTACT), "rig faults": Reality(**_RIG),
             "both": Reality(**_CONTACT, **_RIG)}


@dataclass(frozen=True)
class Pushes:
    """k pushes of one calibration."""
    speed: np.ndarray    # [k] m/s
    offset: np.ndarray   # [k] m, the tip's line, to the left of the object's center
    yaw: np.ndarray      # [k] rad, the object's start angle
    accel: float         # m/s^2, one per calibration

    def __len__(self):
        return len(self.speed)

    def take(self, idx):
        return Pushes(self.speed[idx], self.offset[idx], self.yaw[idx], self.accel)


@dataclass(frozen=True)
class Recording:
    frames: np.ndarray   # [k, N_FRAMES, N_CHANNELS], noise-free
    ok: np.ndarray       # [k] False if the box tipped past 30 degrees or the run blew up


def frame_times():
    return FRAME * np.arange(1, N_FRAMES + 1)


def carriage(t, speed, accel, travel=TRAVEL):
    """Distance travelled & speed of the carriage at times t [n]: a trapezoid
    speed profile, or a triangle if `speed` cannot be reached."""
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    v = min(float(speed), math.sqrt(accel * travel))
    ramp = v / accel
    end = travel / v + ramp
    left = np.maximum(end - t, 0.0)
    x = np.where(t < ramp, 0.5 * accel * t ** 2,
                 np.where(t < end - ramp, v * (t - ramp / 2), travel - 0.5 * accel * left ** 2))
    return x, np.minimum(v, np.minimum(accel * t, accel * left))


def touching_x(size, offset, yaw):
    """The tip's start x: moving along y = offset towards +x, where the tip first
    touches a box centered at the origin & turned by yaw."""
    half = np.array(size[:2]) / 2
    c, s = math.cos(yaw), math.sin(yaw)

    def gap(x):
        local = np.abs([c * x + s * offset, -s * x + c * offset]) - half
        return math.hypot(*np.maximum(local, 0.0)) - TIP_RADIUS

    far, near = -(math.hypot(*half) + 2 * TIP_RADIUS), 0.0
    if gap(near) >= 0:
        raise ValueError(f"a tip at offset {offset} misses the box's center line")
    # The box is convex, so along this half-line the gap changes sign once.
    for _ in range(50):
        mid = (far + near) / 2
        far, near = (mid, near) if gap(mid) >= 0 else (far, mid)
    return far


def damping_of(stiffness):
    return 2 * math.sqrt(stiffness * TIP_MASS)  # critical


def rig_xml(size, timestep=TIMESTEP):
    root = ET.fromstring(scene_xml(box_scene(tuple(size)), table_friction="priority"))
    root.find("option").set("timestep", repr(timestep))
    tip = ET.SubElement(root.find("worldbody"), "body", name="tip", pos=f"0 0 {TIP_HEIGHT}")
    ET.SubElement(tip, "joint", name="tip_x", type="slide", axis="1 0 0",
                  stiffness=repr(STIFFNESS), damping=repr(damping_of(STIFFNESS)))
    ET.SubElement(tip, "geom", name="tip", type="sphere", size=repr(TIP_RADIUS), mass=repr(TIP_MASS),
                  contype="0", conaffinity="0")
    f = TIP_FRICTION
    ET.SubElement(ET.SubElement(root, "contact"), "pair", name="tip_box", geom1="tip", geom2=BOX_ID,
                  condim="3", friction=f"{f} {f} 0.005 0.0001 0.0001",
                  solref=f"{TIP_SOLREF[0]} {TIP_SOLREF[1]}")
    # The joint's spring pulls to x = 0; the motor adds stiffness * (carriage x) +
    # damping * (carriage speed), which moves the spring's rest point along the path.
    ET.SubElement(ET.SubElement(root, "actuator"), "motor", joint="tip_x")
    return ET.tostring(root, encoding="unicode")


def _ignore_warning(message):
    pass


class Gantry:
    """The rig with one box size. `record(params, pushes, reality)` runs pushes."""

    def __init__(self, size, timestep=TIMESTEP):
        mujoco.set_mju_user_warning(_ignore_warning)  # blown-up runs are counted instead
        self.size, self.dt = tuple(float(s) for s in size), timestep
        self.base = mujoco.MjModel.from_xml_string(rig_xml(self.size, timestep))
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self.n_settle = round(SETTLE / timestep)
        self.n_steps = round(RECORD_SECONDS / timestep)
        self._rollout = rollout.Rollout(nthread=1)
        self._data = [mujoco.MjData(self.base)]

    def model_with(self, params, reality=SAME):
        model = copy.copy(self.base)
        model.dof_damping[model.joint("tip_x").dofadr[0]] = damping_of(reality.stiffness)
        model.jnt_stiffness[model.joint("tip_x").id] = reality.stiffness
        f = reality.pusher_friction
        model.pair_friction[model.pair("tip_box").id, :2] = f
        if reality.torsional > 0:
            box = model.geom(BOX_ID).id
            model.geom_condim[box] = 4
            model.geom_friction[box, 1] = reality.torsional
        model.opt.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
                          "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[reality.cone]
        set_box_params(model, params)
        return model

    def _start(self, model, start_x, offset, yaw):
        data = mujoco.MjData(model)
        # The tip's line is y = 0 in MuJoCo, so the box sits at -offset.
        data.qpos[:] = [0.0, -offset, self.size[2] / 2, math.cos(yaw / 2), 0.0, 0.0,
                        math.sin(yaw / 2), start_x]
        kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        state = np.zeros(mujoco.mj_stateSize(model, kind))
        mujoco.mj_getState(model, data, state, kind)
        return state

    def trace(self, params, pushes, reality=SAME):
        """Every time step of each push: times [n], box pose [k, n, 3], sensor
        force [k, n] & ok [k]. Time 0 is when the carriage starts."""
        model = self.model_with(params, reality)
        t = self.dt * np.arange(-self.n_settle, self.n_steps + 1)
        starts = [touching_x(self.size, o, y) for o, y in zip(pushes.offset, pushes.yaw)]
        path = np.stack([carriage(t, v, pushes.accel) for v in pushes.speed])  # [k, 2, n]
        goal, goal_v = path[:, 0] + np.array(starts)[:, None], path[:, 1]
        k, c = reality.stiffness, damping_of(reality.stiffness)
        states = np.stack([self._start(model, *row) for row in zip(starts, pushes.offset, pushes.yaw)])
        control = (k * goal + c * goal_v)[:, :-1, None]
        out, _ = self._rollout.rollout([model] * len(pushes), self._data, states, control)
        out = np.concatenate([states[:, None], out], axis=1)[:, self.n_settle:]
        goal, goal_v = goal[:, self.n_settle:], goal_v[:, self.n_settle:]
        qpos, tip_v = out[..., 1:9], out[..., 15]
        force = k * (goal - qpos[..., 7]) + c * (goal_v - tip_v)
        quat = qpos[..., 3:7]
        upright = 1 - 2 * (quat[..., 1] ** 2 + quat[..., 2] ** 2)  # cosine of the tilt
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(out).all((1, 2)) & (upright > math.cos(TIP_OVER)).all(1)
        pose = np.stack([qpos[..., 0], qpos[..., 1] + np.asarray(pushes.offset)[:, None],
                         np.unwrap(yaw_of(quat), axis=1)], axis=-1)
        return t[self.n_settle:], pose, force, ok

    def record(self, params, pushes, reality=SAME):
        t, pose, force, ok = self.trace(params, pushes, reality)
        frames = np.zeros((len(pushes), N_FRAMES, N_CHANNELS))
        for i in range(len(pushes)):
            for j in range(3):
                frames[i, :, j] = np.interp(frame_times(), t, pose[i, :, j])
            for rate in RATES:
                frames[i, :, FORCE[rate]] = reality.force_scale * sensor_frames(
                    t, force[i], rate, reality.force_delay)
        return Recording(frames, ok)

    def close(self):
        self._rollout.close()


def reading_times(rate):
    return np.arange(1, round(RECORD_SECONDS * rate) + 1) / rate


def frame_of_reading(rate):
    """Which camera frame each reading belongs to: those after the last frame, up to this one."""
    return np.clip(np.ceil(reading_times(rate) / FRAME - 1e-9).astype(int) - 1, 0, N_FRAMES - 1)


def readings_per_frame(rate):
    return np.bincount(frame_of_reading(rate), minlength=N_FRAMES)


def sensor_frames(t, force, rate, delay=0.0):
    """Mean of the noise-free readings in each camera frame [N_FRAMES]. A sensor whose
    clock runs `delay` behind shows the force of that much earlier (0 before the push)."""
    value = np.interp(reading_times(rate) - delay, t, force, left=0.0)
    return np.bincount(frame_of_reading(rate), value, N_FRAMES) / readings_per_frame(rate)
