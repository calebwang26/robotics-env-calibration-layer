"""Push-box scene: a floating pusher shoves one box across a table.
make_model can also swap the box for another shape (envs/shapes.py); the code
still calls it "box".

The box has 4 hidden physics parameters (theta):
    friction  sliding friction between box & table
    mass      box mass in kg
    com_x/y   center-of-mass offset from the box's geometric center, in m

The pusher is driven by *forces* (not positions). That matters: with a
position-controlled pusher the box just follows it, so mass would be
invisible in the trajectory. With a force, acceleration depends on mass,
& the coasting distance after the push depends on friction.
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PARAM_NAMES = ["friction", "mass", "com_x", "com_y"]
PARAM_LOW = np.array([0.2, 0.2, -0.03, -0.02])
PARAM_HIGH = np.array([1.0, 2.0, 0.03, 0.02])

N_PUSH = 3  # probing pushes per sample (box is reset between pushes)
T = 30  # recorded steps per push
SUBSTEPS = 8  # physics steps per recorded step (8 * 0.005 s = 0.04 s)
OBS_DIM = 6  # box x, box y, sin(yaw), cos(yaw), pusher x, pusher y
ACT_DIM = 2  # pusher force x, y in newtons

XML = """
<mujoco model="push_box">
  <!-- Euler on purpose: implicitfast blew up for light boxes with a shifted
       center of mass (260 of 300 test rollouts went unstable). -->
  <option timestep="0.005" integrator="Euler"/>
  <!-- Turn off automatic collisions; only the explicit pairs below collide. -->
  <default><geom contype="0" conaffinity="0"/></default>
  <!-- What set_params multiplies by the mass. -->
  <custom><numeric name="unit_inertia" data="0.000833 0.0015 0.001733"/></custom>
  <worldbody>
    <geom name="table" type="plane" size="0 0 1"/>
    <body name="box" pos="0 0 0.03">
      <freejoint name="box_free"/>
      <!-- pos is nonzero on purpose: with pos="0 0 0" MuJoCo marks the body
           "simple" & silently ignores later center-of-mass changes. -->
      <inertial pos="0.001 0 0" mass="1" diaginertia="0.000833 0.0015 0.001733"/>
      <geom name="box" type="box" size="0.06 0.04 0.03"/>
    </body>
    <body name="pusher" pos="0 0 0.015">
      <joint name="px" type="slide" axis="1 0 0" damping="5"/>
      <joint name="py" type="slide" axis="0 1 0" damping="5"/>
      <geom name="pusher" type="cylinder" size="0.015 0.01" mass="0.5"/>
    </body>
  </worldbody>
  <contact>
    <pair name="box_table" geom1="box" geom2="table" condim="3"
          friction="0.5 0.5 0.005 0.0001 0.0001"/>
    <pair name="pusher_box" geom1="pusher" geom2="box" condim="3"
          friction="0.3 0.3 0.005 0.0001 0.0001"/>
  </contact>
  <actuator>
    <motor joint="px" ctrlrange="-300 300"/>
    <motor joint="py" ctrlrange="-300 300"/>
  </actuator>
</mujoco>
"""


def _scene_xml(shape):
    """XML with the box replaced by the parts of an envs.shapes.Shape."""
    root = ET.fromstring(XML)
    inertia = " ".join(map(str, shape.unit_inertia()))
    root.find("custom/numeric").set("data", inertia)
    body, contact = root.find("worldbody/body[@name='box']"), root.find("contact")
    body.find("inertial").set("diaginertia", inertia)
    body.remove(body.find("geom"))
    pairs = list(contact)
    for pair in pairs:
        contact.remove(pair)
    for i, (kind, (x, y), size) in enumerate(shape.parts()):
        ET.SubElement(body, "geom", name=f"box{i}", type=kind, pos=f"{x} {y} 0",
                      size=" ".join(map(str, size)))
        for pair in pairs:
            names = {k: f"box{i}" for k in ("geom1", "geom2") if pair.get(k) == "box"}
            ET.SubElement(contact, "pair", {**pair.attrib, **names, "name": f"{pair.get('name')}{i}"})
    return ET.tostring(root, encoding="unicode")


def make_model(shape=None):
    """Build the scene. Returns (model, data): model = constants, data = state.
    shape: an envs.shapes.Shape; None is the original 12 x 8 x 6 cm box."""
    model = mujoco.MjModel.from_xml_string(XML if shape is None else _scene_xml(shape))
    return model, mujoco.MjData(model)


def set_params(model, data, theta):
    """Write theta = [friction, mass, com_x, com_y] into the MuJoCo model."""
    friction, mass, com_x, com_y = theta
    box = model.body("box").id
    for pair in range(model.npair):  # an L-shape has one per part
        if model.pair(pair).name.startswith("box_table"):
            model.pair_friction[pair, :2] = friction
    model.body_mass[box] = mass
    model.body_inertia[box] = model.numeric("unit_inertia").data * mass
    model.body_ipos[box] = [com_x, com_y, 0.0]
    # MuJoCo caches numbers derived from mass (used to scale contact forces).
    # Recompute them, or contacts keep behaving as if the box weighed 1 kg.
    mujoco.mj_setConst(model, data)


def sample_theta(rng, n=None):
    """Draw parameters uniformly from the allowed ranges."""
    size = (len(PARAM_LOW),) if n is None else (n, len(PARAM_LOW))
    return rng.uniform(PARAM_LOW, PARAM_HIGH, size=size)


def sample_pushes(rng, n_push=N_PUSH):
    """Random probing pushes.

    Each push starts the pusher 11 cm from the box at a random angle, aims at
    a point a little off the box center (so the box also rotates, which reveals
    the center of mass), & applies a constant force for a short time.

    Returns start [n_push, 2] & actions [n_push, T, 2].
    """
    start = np.zeros((n_push, 2))
    actions = np.zeros((n_push, T, ACT_DIM))
    for i in range(n_push):
        angle = rng.uniform(0, 2 * np.pi)
        start[i] = 0.11 * np.array([np.cos(angle), np.sin(angle)])
        offset = rng.uniform(-0.03, 0.03)
        target = offset * np.array([-np.sin(angle), np.cos(angle)])
        direction = (target - start[i]) / np.linalg.norm(target - start[i])
        force = rng.uniform(5.0, 20.0)
        duration = rng.integers(3, 10)  # in recorded steps: 0.12 to 0.36 s
        actions[i, :duration] = force * direction
    return start, actions


def rollout(model, data, theta, start, actions, with_tilt=False):
    """Simulate the pushes with physics theta. Returns obs [n_push, T, OBS_DIM].
    with_tilt: also return the largest tilt in each push, in degrees. The editor
    never sees it; it shows which objects tipped over."""
    set_params(model, data, theta)
    obs = np.zeros((len(start), T, OBS_DIM))
    tilt = np.zeros(len(start))
    for i in range(len(start)):
        mujoco.mj_resetData(model, data)
        data.qpos[7:9] = start[i]  # qpos[0:7] is the box, qpos[7:9] the pusher
        mujoco.mj_forward(model, data)
        for t in range(T):
            w, x, y, z = data.qpos[3:7]
            up = 1 - 2 * (x * x + y * y)  # 1 = upright, 0 = on its side
            tilt[i] = max(tilt[i], np.degrees(np.arccos(np.clip(up, -1, 1))))
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            obs[i, t] = [data.qpos[0], data.qpos[1], np.sin(yaw), np.cos(yaw),
                         data.qpos[7], data.qpos[8]]
            data.ctrl[:] = actions[i, t]
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model, data)
    return (obs, tilt) if with_tilt else obs
