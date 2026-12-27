"""One shove, then the box slides on alone: four pushers (tracker C28, rules: docs/c28_rules.md).

    arm     P1: an SO-101 sweeps its hand along a line & stops
    spring  P2: a spring-loaded nose is let go
    force   P3: C24's pusher, a chosen force for 0.2 s (control)
    path    P4: a hand that follows its path exactly at 5 cm/s (control)

A command is (x, y, angle, strength): where the middle of the nose is when it should first touch
the box, which way it goes, & how hard. Strength is hand speed (m/s), spring compression (m),
force (N) or the distance travelled after touching (m).

Every pusher touches the box with the same round nose, 2 cm above the table, so that direction &
sideways offset mean the same for all four. Nothing else of a pusher can touch the box or table.

The arm. Joints, masses & rotor inertia are the official model's (ARM below). Its motor limits are
not: torque falls in a straight line from STALL at rest to 0 at NO_LOAD. A motor whose voltage is
limited does exactly that: torque = (limited command) - (STALL / NO_LOAD) x speed. So the
servo's output is capped at STALL & the second part is joint damping. The official model's own
damping (0.6) stands for the same loss & is left out, or it would be counted twice.
When a motor brakes, the same formula gives more than STALL; it only happens after the box has
left or while the hand slows down.
"""

import copy
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from mujoco import rollout

from payoff.env import (BOX_ID, PUSHER_BOX_FRICTION, PUSHER_DAMPING, PUSHER_MASS, box_scene,
                        set_box_params, yaw_of)
from scenes.builder import scene_xml

G = 9.81
KINDS = ("arm", "spring", "force", "path")
NOSE = 0.015            # m, radius of the round nose
NOSE_HEIGHT = 0.02      # m, its middle above the table
STEP = 0.0025           # s, simulation step
FRAME = 0.04            # s between camera frames, as in payoff/calibrate.py
CONTACT = "0.006 1"     # nose against box: contact time (s) & damping ratio. MuJoCo's default of
                        # 0.02 s would let the nose sink in about 1 cm at 1 m/s
SECONDS = {"arm": 1.6, "spring": 1.4, "force": 1.4, "path": 5.8}   # simulated per shove
STRENGTH = {"arm": (0.3, 1.25), "spring": (0.01, 0.06), "force": (0.3, 6.0), "path": (0.05, 0.25)}
GAP = 0.005             # m left between nose & box before a shove that starts from rest

STALL = 1.91            # Nm at rest (Feetech, 7.4 V)
NO_LOAD = 5.4           # rad/s at no torque
ARM_REACH = 0.25        # m from the arm's turning axis to the box
RUN_UP, BRAKE = 5.0, 8.0          # m/s^2 of the hand's path before & after the shove
CLEAR, FOLLOW = 0.01, 0.03        # m at full speed before & after the expected first touch

SPRING, SPRING_MASS, SPRING_LOSS = 80.0, 0.03, 0.1     # N/m, kg, N per m/s
FORCE_SECONDS = 0.2
PATH_SPEED, PATH_MASS = 0.05, 100.0                     # so heavy that no box can slow it

TIPPED = math.radians(30)
RESTING = 0.01          # m/s: slower than this counts as at rest

# From SO101/so101_new_calib.xml (TheRobotStudio/SO-ARM100, Apache 2.0): every link's place &
# inertia, without meshes. The wrist's roll & the jaw are held still, so they are not joints here.
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
_JOINT = (f'type="hinge" axis="0 0 1" armature="0.028" frictionloss="0.052" '
          f'damping="{STALL / NO_LOAD}"')
ARM = f"""
<body name="shoulder" pos="{-ARM_REACH} 0 0.0624" quat="0 0 -1 0">
 <joint name="shoulder_pan" {_JOINT}/>
 <inertial pos="-0.0307604 -1.66727e-05 -0.0252713" mass="0.100006" fullinertia="8.3759e-05 8.10403e-05 2.39783e-05 7.55525e-08 -1.16342e-06 1.54663e-07"/>
 <body name="upper_arm" pos="-0.0303992 -0.0182778 -0.0542" quat="0.5 -0.5 -0.5 -0.5">
  <joint name="shoulder_lift" {_JOINT}/>
  <inertial pos="-0.0898471 -0.00838224 0.0184089" mass="0.103" fullinertia="4.08002e-05 0.000147318 0.000142487 -1.97819e-05 -4.03016e-08 8.97326e-09"/>
  <body name="lower_arm" pos="-0.11257 -0.028 0" quat="0.707107 0 0 0.707107">
   <joint name="elbow_flex" {_JOINT}/>
   <inertial pos="-0.0980701 0.00324376 0.0182831" mass="0.104" fullinertia="2.87438e-05 0.000159844 0.00014529 7.41152e-06 1.26409e-06 -4.90188e-08"/>
   <body name="wrist" pos="-0.1349 0.0052 0" quat="0.707107 0 0 -0.707107">
    <joint name="wrist_flex" {_JOINT}/>
    <inertial pos="-0.000103312 -0.0386143 0.0281156" mass="0.079" fullinertia="3.68263e-05 2.5391e-05 2.1e-05 1.7893e-08 -5.28128e-08 3.6412e-06"/>
    <body name="gripper" pos="0 -0.0611 0.0181" quat="0.0172091 -0.0172091 0.706897 0.706897">
     <inertial pos="0.000213627 0.000245138 -0.025187" mass="0.087" fullinertia="2.75087e-05 4.33657e-05 3.45059e-05 -3.35241e-07 -5.7352e-06 -5.17847e-08"/>
     <body name="jaw" pos="0.0202 0.0188 -0.0234" quat="0.707107 0.707107 0 0">
      <inertial pos="-0.00157495 -0.0300244 0.0192755" mass="0.012" fullinertia="6.61427e-06 1.89032e-06 5.28738e-06 -3.19807e-07 -5.90717e-09 -1.09945e-07"/>
     </body>
     <geom name="nose" type="sphere" size="{NOSE}" pos="-0.0079 -0.000218121 -0.0981274" mass="0.01" contype="0" conaffinity="0"/>
    </body>
   </body>
  </body>
 </body>
</body>"""
SERVO = f'kp="998.22" kv="2.731" forcerange="{-STALL} {STALL}"'


def world_xml(kind, size):
    """The scene builder's box on a table, plus one pusher."""
    root = ET.fromstring(scene_xml(box_scene(size), table_friction="priority"))
    root.find("option").attrib.update(timestep=str(STEP), integrator="implicitfast")
    world, actuator = root.find("worldbody"), ET.SubElement(root, "actuator")
    if kind == "arm":
        ET.SubElement(root, "compiler", angle="radian")
        world.append(ET.fromstring(ARM))
        for joint in JOINTS:
            actuator.append(ET.fromstring(f'<position name="{joint}" joint="{joint}" {SERVO}/>'))
    else:
        mass, damping = {"spring": (SPRING_MASS, SPRING_LOSS), "force": (PUSHER_MASS, PUSHER_DAMPING),
                         "path": (PATH_MASS, 0.0)}[kind]
        body = ET.SubElement(world, "body", name="pusher", pos=f"0 0 {NOSE_HEIGHT}")
        # The nose goes along its own x. C24's pusher may also be turned aside; the others are guided.
        for name, axis in (("along", "1 0 0"), ("aside", "0 1 0"))[:2 if kind == "force" else 1]:
            ET.SubElement(body, "joint", name=name, type="slide", axis=axis, damping=str(damping))
        ET.SubElement(body, "geom", name="nose", type="sphere", size=str(NOSE), mass=str(mass),
                      contype="0", conaffinity="0")
        motor = {"spring": f'<position joint="along" kp="{SPRING}"/>', "force": '<motor joint="along"/>',
                 "path": f'<velocity joint="along" kv="{PATH_MASS / 0.001}"/>'}[kind]
        actuator.append(ET.fromstring(motor))
    f = PUSHER_BOX_FRICTION
    ET.SubElement(ET.SubElement(root, "contact"), "pair", geom1="nose", geom2=BOX_ID, condim="3",
                  friction=f"{f} {f} 0.005 0.0001 0.0001", solref=CONTACT)
    return ET.tostring(root, encoding="unicode")


# --- the arm's geometry --------------------------------------------------------------------------

class ArmGeometry:
    """Where the nose is for given joint angles, & the angles for a given place. Read off the
    built model, so it cannot disagree with it. Seen from the side the arm is three links in a
    plane; the turning axis swings that plane around."""

    def __init__(self, model):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        lift, elbow, wrist = (data.xanchor[model.joint(j).id] for j in JOINTS[1:])
        nose = data.geom_xpos[model.geom("nose").id]
        self.axis = data.xanchor[model.joint("shoulder_pan").id][:2].copy()
        self.signs = np.array([np.sign(data.xaxis[model.joint("shoulder_pan").id][2]),
                               *(-np.sign(data.xaxis[model.joint(j).id][1]) for j in JOINTS[1:])])
        flat = lambda p: complex(p[0] - self.axis[0], p[2])   # the plane as complex numbers
        self.base = flat(lift)
        self.links = (flat(elbow) - flat(lift), flat(wrist) - flat(elbow), flat(nose) - flat(wrist))
        self.aside = float(nose[1])       # the nose is a hair out of the plane

    def nose(self, q):
        """Joint angles [..., 4] -> the nose's x, y, z."""
        pan, a, b, c = np.moveaxis(np.asarray(q) * self.signs, -1, 0)
        side = self.base + np.exp(1j * a) * (self.links[0] + np.exp(1j * b) * (
            self.links[1] + np.exp(1j * c) * self.links[2]))
        flat = (side.real + 1j * self.aside) * np.exp(1j * pan)
        return np.stack([flat.real + self.axis[0], flat.imag + self.axis[1], side.imag], axis=-1)

    def reach(self, xy):
        """Places [..., 2] -> joint angles [..., 4] with the nose at NOSE_HEIGHT, elbow up. The
        hand points down steeply when close & flatly when far. Out of reach: as near as it gets."""
        x, y = np.asarray(xy)[..., 0] - self.axis[0], np.asarray(xy)[..., 1] - self.axis[1]
        out = np.sqrt(np.maximum(x * x + y * y - self.aside ** 2, 1e-4))
        pan = np.arctan2(y, x) - np.arctan2(self.aside, out)
        down = np.radians(np.interp(out, [0.15, 0.38], [80.0, 25.0]))
        l1, l2, l3 = self.links
        hand = abs(l3) * np.exp(-1j * down)
        to_wrist = out + 1j * NOSE_HEIGHT - hand - self.base
        d = np.abs(to_wrist)
        inner = np.clip((d * d + abs(l1) ** 2 - abs(l2) ** 2) / (2 * d * abs(l1)), -1, 1)
        first = np.angle(to_wrist) + np.arccos(inner)
        rest = to_wrist - abs(l1) * np.exp(1j * first)
        second, third = np.angle(rest), np.angle(hand)
        a = first - np.angle(l1)
        b = second - np.angle(l2) - a
        c = third - np.angle(l3) - a - b
        turn = lambda v: (v + np.pi) % (2 * np.pi) - np.pi
        return np.stack([pan, turn(a), turn(b), turn(c)], axis=-1) * self.signs


def sweep(speed, times):
    """How far the hand should be past the expected first touch, [n, times]: speed up at RUN_UP,
    go at `speed` from CLEAR before to FOLLOW after it, slow down at BRAKE."""
    v = np.asarray(speed, dtype=float)[:, None]
    up, even, down = v / RUN_UP, (CLEAR + FOLLOW) / v, v / BRAKE
    t = np.asarray(times)[None, :]
    t1, t2, t3 = np.minimum(t, up), np.clip(t - up, 0, even), np.clip(t - up - even, 0, down)
    return (-(v * up / 2 + CLEAR) + RUN_UP * t1 ** 2 / 2 + v * t2 + v * t3 - BRAKE * t3 ** 2 / 2)


# --- geometry of a shove ---------------------------------------------------------------------------

def gap_to_box(points, poses, size):
    """Free space between a nose at points [..., 2] & boxes at poses [..., 3] (x, y, yaw)."""
    rel = points - poses[..., :2]
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    local = np.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], axis=-1)
    beyond = np.abs(local) - np.asarray(size[:2]) / 2
    outside = np.linalg.norm(np.maximum(beyond, 0), axis=-1)
    return outside + np.minimum(beyond.max(axis=-1), 0) - NOSE


def first_touch(origin, angle, poses, size):
    """Walk from far behind `origin` [n, 2] along `angle` [n] until the nose touches the box:
    the distance from `origin`, [n] (negative = before it). A line that misses gives 0."""
    along = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    at = np.full(len(origin), -0.4)
    for _ in range(60):    # the free space is always a safe step
        at = np.minimum(at + np.maximum(gap_to_box(origin + at[:, None] * along, poses, size), 0), 0.4)
    touched = gap_to_box(origin + at[:, None] * along, poses, size) < 1e-4
    return np.where(touched, at, 0.0)


def command(seen, angle, offset, strength, size):
    """Commands [n, 4] for shoves along `angle` on a line `offset` m to the left of the middle of
    boxes seen at `seen` [n, 3]."""
    seen = np.broadcast_to(seen, (len(angle), 3))
    side = np.stack([-np.sin(angle), np.cos(angle)], axis=-1)
    line = seen[:, :2] + offset[:, None] * side
    at = first_touch(line, angle, seen, size)
    place = line + at[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    return np.column_stack([place, angle, strength])


# --- simulating ---------------------------------------------------------------------------------------

def _quiet(message):
    pass


class ShoveSim:
    """Simulates shoves of one box size with one pusher, many at once.

    The arm stays where it is. The other pushers stand along x & the box is turned to match, which
    is the same thing seen from the pusher: friction does not depend on direction here (the
    scene's friction cone is round)."""

    def __init__(self, kind, size, nthread=1, step=STEP):
        mujoco.set_mju_user_warning(_quiet)   # blown-up runs are counted, not printed
        self.kind, self.size, self.nthread = kind, tuple(float(v) for v in size), nthread
        self.base = mujoco.MjModel.from_xml_string(world_xml(kind, self.size))
        self.base.opt.timestep = step
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self.steps = round(SECONDS[kind] / step)
        self.times = np.arange(self.steps) * step
        self.frame = round(FRAME / step)
        self.arm = ArmGeometry(self.base) if kind == "arm" else None
        self._rollout = rollout.Rollout(nthread=nthread)
        self._datas = [mujoco.MjData(self.base) for _ in range(nthread)]
        self.simulated = 0

    def model_with(self, params):
        model = copy.copy(self.base)
        set_box_params(model, params)
        return model

    def _controls(self, commands, touch):
        """(first joint positions, controls [n, steps, motors]). `touch`: how far before the
        commanded place the nose has to start so as not to begin inside the box."""
        n, strength = len(commands), commands[:, 3]
        if self.kind == "arm":
            along = np.stack([np.cos(commands[:, 2]), np.sin(commands[:, 2])], axis=-1)
            s = sweep(strength, np.append(self.times, 0.0))   # the last one: where it starts
            q = self.arm.reach(commands[:, None, :2] + s[..., None] * along[:, None, :])
            return q[:, -1], q[:, :-1]
        start = np.minimum(-GAP, touch)[:, None]
        control = np.zeros((n, self.steps, 1))
        if self.kind == "spring":      # let go at `start`, relaxed `strength` further on
            control[:] = (start + strength[:, None])[:, None]
        elif self.kind == "force":
            control[:, :round(FORCE_SECONDS / self.base.opt.timestep)] = strength[:, None, None]
        else:
            going = self.times[None] < (strength[:, None] - start) / PATH_SPEED
            control[..., 0] = PATH_SPEED * going
        return (np.column_stack([start, np.zeros(n)]) if self.kind == "force" else start), control

    def run(self, models, poses, commands):
        """States after every step, [n, steps, nstate], & the controls. Boxes start at rest at
        poses [n, 3]; models: one, or one per shove."""
        commands = np.atleast_2d(commands)
        n = len(commands)
        poses = np.broadcast_to(np.asarray(poses, dtype=float), (n, 3))
        touch = None if self.kind == "arm" else first_touch(
            commands[:, :2], commands[:, 2], poses, self.size)
        q0, control = self._controls(commands, touch)
        local = poses if self.kind == "arm" else self._turn(poses, commands, -1)
        state = np.zeros((n, 1 + self.base.nq + self.base.nv))
        state[:, 1:3], state[:, 3] = local[:, :2], self.size[2] / 2
        state[:, 4], state[:, 7] = np.cos(local[:, 2] / 2), np.sin(local[:, 2] / 2)
        state[:, 8:8 + q0.shape[1]] = q0
        models = list(models) if isinstance(models, (list, tuple)) else [models] * n
        out, _ = self._rollout.rollout(models, self._datas, state, control)
        self.simulated += n
        return out, control

    def _turn(self, poses, commands, way):
        """Between the table & the frame of the pushers that stand along x (way -1: into it)."""
        angle = commands[:, 2].reshape((-1,) + (1,) * (poses.ndim - 2))
        place = commands[:, :2].reshape((-1,) + (1,) * (poses.ndim - 2) + (2,))
        c, s = np.cos(way * angle), np.sin(way * angle)
        xy = poses[..., :2] - (place if way < 0 else 0)
        out = np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1],
                        poses[..., 2] + way * angle], axis=-1)
        if way > 0:
            out[..., :2] += place
        return out

    def poses_of(self, states, commands):
        """The box's x, y & yaw on the table from states [n, ..., nstate]."""
        pose = np.concatenate([states[..., 1:3], yaw_of(states[..., 4:8])[..., None]], axis=-1)
        return pose if self.kind == "arm" else self._turn(pose, np.atleast_2d(commands), 1)

    def film(self, models, poses, commands):
        """The box's path as a perfect camera sees it, [n, frames, 3]."""
        out, _ = self.run(models, poses, commands)
        return self.poses_of(out[:, self.frame - 1::self.frame], commands)

    def shove(self, models, poses, commands):
        """Where each box ends: (pose [n, 3], fine [n]). Not fine: tipped over, still moving or
        blown up."""
        out, _ = self.run(models, poses, commands)
        return self.ends(out, commands)

    def ends(self, out, commands):
        last, nq = out[:, -1], self.base.nq
        with np.errstate(invalid="ignore"):
            upright = 1 - 2 * (last[:, 5] ** 2 + last[:, 6] ** 2)    # the cosine of its tilt
            slow = np.linalg.norm(last[:, 1 + nq:3 + nq], axis=1) < RESTING
            fine = np.isfinite(last).all(axis=1) & (upright > math.cos(TIPPED)) & slow
        return self.poses_of(last, commands), fine

    def nose_path(self, out, commands):
        """The nose's x, y on the table, [n, steps, 2]."""
        q = out[..., 8:1 + self.base.nq]
        if self.kind == "arm":
            return self.arm.nose(q)[..., :2]
        flat = np.zeros((*q.shape[:2], 3))
        flat[..., :q.shape[-1]] = q
        return self._turn(flat, np.atleast_2d(commands), 1)[..., :2]

    def let_go(self, out, commands):
        """The step after which the nose no longer touches the box, [n] (-1: never touched)."""
        pose = self.poses_of(out, commands)
        near = gap_to_box(self.nose_path(out, commands), pose, self.size) < 1e-4
        return np.where(near.any(axis=1), near.shape[1] - 1 - np.argmax(near[:, ::-1], axis=1), -1)

    def torques(self, out, control):
        """What each of the arm's motors gives, [n, steps - 1, 4], & its speed then. From the states
        before each step, so the implicit integrator's small correction is not in it."""
        nq = self.base.nq
        q, speed = out[:, :-1, 8:1 + nq], out[:, :-1, 1 + nq + 6:]
        servo = np.clip(998.22 * (control[:, 1:] - q) - 2.731 * speed, -STALL, STALL)
        return servo - STALL / NO_LOAD * speed, speed, np.abs(servo) >= STALL

    def close(self):
        self._rollout.close()
