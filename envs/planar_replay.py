"""Replay a recorded planar push in MuJoCo (C13).

A flat box (the real object's footprint & thickness) rests on a table; a
kinematic round pusher (a mocap body: it goes exactly where the robot went,
whatever the contact forces) follows the recorded pusher path. What comes out
is the object's simulated x, y & angle over time, to compare with what Vicon saw.

Everything about contact is a `Contact`; its defaults are MuJoCo's own
(friction 1, torsional 0.005, rolling 0.0001, solref 0.02 1, solimp
0.9 0.95 0.001 0.5 2, condim 3, pyramidal cone), so `Contact()` is "nothing known". Timestep
0.002 s & the Euler integrator are MuJoCo's defaults too.

Unlike `envs/push_box.py` (a force-driven pusher, for learning), the pusher
here is position-driven like the real robot's, so the object's mass matters
little in these slow pushes & friction, center of mass & contact behaviour
decide where it ends.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

SETTLE = 0.2  # s the object rests (pusher at its first point) before the replay starts


@dataclass(frozen=True)
class Contact:
    table_friction: float = 1.0      # object-table sliding
    pusher_friction: float = 1.0     # pusher-object sliding
    torsional: float = 0.005         # object-table, m (used only if condim >= 4)
    rolling: float = 0.0001          # object-table, m (used only if condim == 6)
    solref: tuple = (0.02, 1.0)      # object-table softness: time constant s, damping ratio
    solimp: tuple = (0.9, 0.95, 0.001, 0.5, 2.0)
    condim: int = 3                  # object-table contact dimensions (3, 4 or 6)
    cone: str = "pyramidal"          # friction cone (MuJoCo's default)


@dataclass(frozen=True)
class Body:
    size: tuple          # footprint (x, y), m
    thickness: float     # m
    mass: float          # kg
    com: tuple = (0.0, 0.0)  # center of mass from the footprint's center, m
    pusher_radius: float = 0.00475


def scene_xml(body, contact, timestep=0.002):
    hx, hy, hz = body.size[0] / 2, body.size[1] / 2, body.thickness / 2
    ix = body.mass * (body.size[1] ** 2 + body.thickness ** 2) / 12
    iy = body.mass * (body.size[0] ** 2 + body.thickness ** 2) / 12
    iz = body.mass * (body.size[0] ** 2 + body.size[1] ** 2) / 12
    c = contact
    fr = f"{c.table_friction} {c.table_friction} {c.torsional} {c.rolling} {c.rolling}"
    pf = f"{c.pusher_friction} {c.pusher_friction} 0.005 0.0001 0.0001"
    return f"""
<mujoco model="planar_replay">
  <option timestep="{timestep}" cone="{c.cone}"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="table" type="plane" size="0 0 1"/>
    <body name="obj" pos="0 0 {hz}">
      <freejoint/>
      <inertial pos="{body.com[0]} {body.com[1]} 0" mass="{body.mass}" diaginertia="{ix} {iy} {iz}"/>
      <geom name="obj" type="box" size="{hx} {hy} {hz}"/>
    </body>
    <body name="pusher" mocap="true" pos="0 0 {body.thickness / 2 + 0.002}">
      <geom name="pusher" type="cylinder" size="{body.pusher_radius} {body.thickness / 2}"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="obj" geom2="table" condim="{c.condim}" friction="{fr}"
          solref="{c.solref[0]} {c.solref[1]}" solimp="{' '.join(map(str, c.solimp))}"/>
    <pair geom1="pusher" geom2="obj" condim="3" friction="{pf}"/>
  </contact>
</mujoco>"""


def yaw(quat):
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def replay(body, contact, tip, frames, timestep=0.002):
    """Push the object along the recorded pusher path `tip` [n, 3] (time s, x, y,
    in the object's start frame). Returns the object's x, y & angle (unwrapped)
    at each of `frames` (times s, within the push), [len(frames), 3]; NaN rows
    if the simulation blew up."""
    model = mujoco.MjModel.from_xml_string(scene_xml(body, contact, timestep))
    data = mujoco.MjData(model)
    z = body.thickness / 2 + 0.002
    data.mocap_pos[0] = [tip[0, 1], tip[0, 2], z]
    for _ in range(int(round(SETTLE / timestep))):
        mujoco.mj_step(model, data)
    start = data.qpos[:2].copy()
    frames = np.asarray(frames, dtype=float)
    out = np.full((len(frames), 3), np.nan)
    times = np.arange(0.0, tip[-1, 0] + timestep / 2, timestep)
    xs, ys = np.interp(times, tip[:, 0], tip[:, 1]), np.interp(times, tip[:, 0], tip[:, 2])
    angle, last, k = 0.0, 0.0, 0
    for j, t in enumerate(times):
        data.mocap_pos[0] = [xs[j], ys[j], z]
        mujoco.mj_step(model, data)
        a = yaw(data.qpos[3:7])
        angle += (a - last + np.pi) % (2 * np.pi) - np.pi
        last = a
        while k < len(frames) and frames[k] <= t + timestep / 2:
            out[k] = [*(data.qpos[:2] - start), angle]
            k += 1
        if not np.all(np.isfinite(data.qpos)) or abs(data.qpos[2]) > 1:
            return np.full((len(frames), 3), np.nan)
    out[k:] = [*(data.qpos[:2] - start), angle]
    return out
