"""The pushing world for the payoff experiment (tracker item C3).

One box on a big table & one pusher: a small puck that slides over the table &
shoves the box. The box comes from the scene builder (`scenes/`), so its mass,
friction & center of mass are set exactly as in every other scene; this file
only adds the pusher & a fast way to simulate many pushes at once.

The same world is built twice per episode: once with the TRUE physics numbers
(the "real" world, which is still a simulation standing in for reality) & once
or more with the numbers the planner believes (the "planning" world).

The pusher, & the choices behind it:

Force-driven. The planner commands a force, not a path. With a path the box
    would just follow the pusher & its mass would hardly matter; with a force
    the box's speed depends on its mass & how far it then coasts depends on
    its friction. This is the same choice as Part A's `envs/push_box.py`, & it
    makes the task sensitive to the physics on purpose. A robot that moves its
    hand along a fixed path would be much less sensitive; see RESULTS.md.

Contact friction. Pusher against box uses an explicit contact pair with a
    fixed friction of 0.3 (the value in push_box). It does not come from the
    object's estimate, which describes the box against the table only, & it is
    the same in the real & the planning world: the planner is never wrong
    about it. The pusher touches nothing but the box (it floats 1 cm above
    the table).

One push = put the pusher down just touching the box, apply a constant force for
    PUSH_SECONDS, then wait until PUSH_TOTAL_SECONDS have passed so the box
    can coast to a stop. Between pushes the pusher is lifted & put down again
    (in the simulation: moved instantly).
"""

import copy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from mujoco import rollout

from estimates import ObjectEstimate, ParamEstimate
from scenes import SceneDescription, SceneObject, TableSpec
from scenes.builder import apply_params, scene_xml

BOX_ID = "box"
BOX_SIZE = (0.12, 0.08, 0.06)  # m; the same box as envs/push_box.py
TABLE_SIZE = (6.0, 6.0)        # m; big enough that nothing reaches the edge

PUSHER_RADIUS = 0.015       # m
PUSHER_HALF_HEIGHT = 0.02   # m
PUSHER_MASS = 0.1           # kg; light, so the force goes into the box, not the pusher
PUSHER_DAMPING = 1.0        # N per (m/s): slows the pusher once the force stops
PUSHER_BOX_FRICTION = 0.3   # fixed & known to the planner, see above
MAX_FORCE = 30.0            # N; the strongest push allowed (payoff's own cap; push_box allows 300 N)

START_GAP = 0.003           # m between pusher & box when the pusher is put down
MAX_START_DISTANCE = 0.13   # m; further than any point of the box is from its center
PUSH_SECONDS = 0.2          # how long the force is applied
PUSH_TOTAL_SECONDS = 1.0    # push + coasting time simulated per push

# A box that ends further than this from where it should be counts as LOST
# (knocked out of the workspace), & its error is recorded as exactly this
# much. A push meant for a 2 kg box sends a 100 g box flying; whether it
# lands 3 m or 30 m away says nothing more, & at such speeds the simulation
# is not trustworthy anyway (it can blow up, which also counts as lost).
LOST_DISTANCE = 1.0         # m

# Columns of the state vectors MuJoCo's batch rollout reads & writes
# (mjSTATE_FULLPHYSICS): time, then positions, then velocities.
BOX_XY = slice(1, 3)        # box center x, y
BOX_QUAT = slice(4, 8)      # box orientation as a quaternion (w, x, y, z)
PUSHER_XY = slice(8, 10)
PUSHER_VEL = slice(16, 18)
N_STATE = 18


def box_scene(size=BOX_SIZE):
    """The scene description: one box of this size at the origin of a big table.

    The estimate inside is a placeholder. Every model built here gets its
    numbers from `set_box_params`, so the placeholder is never simulated.
    """
    placeholder = ObjectEstimate(id=BOX_ID, dimensions_m=size, params={
        "mass": ParamEstimate(1.0, 0.0, "kg", "default"),
        "friction": ParamEstimate(0.5, 0.0, "dimensionless", "default"),
        "com_x": ParamEstimate(0.0, 0.0, "m", "default"),
        "com_y": ParamEstimate(0.0, 0.0, "m", "default"),
    })
    return SceneDescription(objects=[SceneObject(BOX_ID, placeholder)],
                            table=TableSpec(TABLE_SIZE))


def pushing_xml(size=BOX_SIZE):
    """The box scene's XML with the pusher, its motors & its contact pair added."""
    # "priority": the payoff worlds edit the box geom's contact settings, which
    # explicit table pairs would override (scenes/builder.py, "Friction").
    root = ET.fromstring(scene_xml(box_scene(size), table_friction="priority"))
    world = root.find("worldbody")
    # The pusher starts far from the box; every push moves it into place.
    body = ET.SubElement(world, "body", name="pusher", pos=f"0 0 {size[2] / 2}")
    # Two slide joints: the pusher moves in x & y only, at a fixed height.
    ET.SubElement(body, "joint", name="pusher_x", type="slide", axis="1 0 0",
                  damping=str(PUSHER_DAMPING))
    ET.SubElement(body, "joint", name="pusher_y", type="slide", axis="0 1 0",
                  damping=str(PUSHER_DAMPING))
    # contype/conaffinity 0: no automatic collisions. Only the explicit pair
    # below makes contacts, so the pusher touches the box & nothing else.
    ET.SubElement(body, "geom", name="pusher", type="cylinder",
                  size=f"{PUSHER_RADIUS} {PUSHER_HALF_HEIGHT}", mass=str(PUSHER_MASS),
                  contype="0", conaffinity="0", rgba="0.8 0.2 0.2 1")
    contact = ET.SubElement(root, "contact")
    f = PUSHER_BOX_FRICTION
    ET.SubElement(contact, "pair", name="pusher_box", geom1="pusher", geom2=BOX_ID,
                  condim="3", friction=f"{f} {f} 0.005 0.0001 0.0001")
    actuator = ET.SubElement(root, "actuator")
    for joint in ("pusher_x", "pusher_y"):
        ET.SubElement(actuator, "motor", joint=joint, ctrlrange=f"{-MAX_FORCE} {MAX_FORCE}")
    return ET.tostring(root, encoding="unicode")


def make_model(size=BOX_SIZE):
    """Compile the pushing world. Its box still has placeholder physics."""
    model = mujoco.MjModel.from_xml_string(pushing_xml(size))
    # When a simulation blows up, MuJoCo by default quietly puts everything
    # back at the start & carries on, which would look like "the box did not
    # move". Turn that off, so a blown-up run shows as NaN & is counted as lost.
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
    return model


def size_of(model):
    """The full (x, y, z) size of the box in a built pushing world, in meters."""
    return tuple(2 * float(v) for v in model.geom_size[model.geom(BOX_ID).id])


def box_error(states, target_xy, size=BOX_SIZE):
    """Distance of the box from the target, [n] meters, capped at LOST_DISTANCE.

    Blown-up simulations (NaN) & boxes that tipped over or left the table
    come out as LOST_DISTANCE too.
    """
    distance = np.linalg.norm(states[:, BOX_XY] - target_xy, axis=1)
    flat = np.abs(states[:, 3] - size[2] / 2) < 0.005  # column 3 is the box's height
    ok = np.isfinite(states).all(axis=1) & flat & (distance < LOST_DISTANCE)
    return np.where(ok, distance, LOST_DISTANCE)


def set_box_params(model, params):
    """Write {"friction", "mass", "com_x", "com_y"} into a pushing-world model.

    Goes through the scene builder's `apply_params`, the one function that
    knows how to change a built model correctly.
    """
    apply_params(model, mujoco.MjData(model), {BOX_ID: params})


def yaw_of(quat):
    """Rotation about the vertical axis, from quaternions [..., 4] (w, x, y, z)."""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def initial_state(model, box_xy=(0.0, 0.0), box_yaw=0.0):
    """A state vector with the box at rest at the given pose & the pusher parked."""
    data = mujoco.MjData(model)
    data.qpos[0:2] = box_xy
    data.qpos[3:7] = [np.cos(box_yaw / 2), 0.0, 0.0, np.sin(box_yaw / 2)]
    data.qpos[7:9] = [100.0, 100.0]  # parked far away
    state = np.zeros(N_STATE)
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return state


def distance_to_box(states, points_xy, size=BOX_SIZE):
    """Distance from points [n, 2] to the box's footprint (0 inside it).

    The point is moved into the box's own frame, where the footprint is a
    plain rectangle & the nearest point of it is easy to find.
    """
    rel = points_xy - states[:, BOX_XY]
    yaw = yaw_of(states[:, BOX_QUAT])
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=1)
    outside = np.maximum(np.abs(local) - np.array(size[:2]) / 2, 0.0)
    return np.linalg.norm(outside, axis=1)


def pusher_start(states, along, offset, size=BOX_SIZE):
    """Where to put the pusher down so that it just about touches the box.

    The pusher will travel in direction `along` [n, 2] (unit vectors) on a line
    that passes `offset` [n] meters to the left of the box's center. Walk
    backwards along that line from far away towards the box & stop at the last
    spot that still leaves START_GAP between pusher & box. Returns [n, 2].
    """
    side = np.stack([-along[:, 1], along[:, 0]], axis=1)
    line = states[:, BOX_XY] + offset[:, None] * side
    # A long object needs the walk to begin further out than the usual box does.
    reach = max(MAX_START_DISTANCE, float(np.hypot(*size[:2])) / 2 + PUSHER_RADIUS + 0.02)
    back = np.linspace(reach, 0.0, round(reach / 0.002) + 1)  # 2 mm steps, far to near
    clear = np.ones(len(states), dtype=bool)
    chosen = np.full(len(states), reach)
    for t in back:
        gap = distance_to_box(states, line - t * along, size) - PUSHER_RADIUS
        clear &= gap >= START_GAP  # once too close, stay stopped
        chosen = np.where(clear, t, chosen)
    return line - chosen[:, None] * along


def pusher_blocked(states, pusher_xy, size=BOX_SIZE):
    """True where putting the pusher down at pusher_xy would land it on the box.

    states [n, N_STATE], pusher_xy [n, 2] -> [n] booleans: blocked if the
    puck's disc would overlap the box's rectangle.
    """
    return distance_to_box(states, pusher_xy, size) < PUSHER_RADIUS


def _ignore_warning(message):
    pass


_OWN = object()  # model_with's default: the simulator's own `reality`


class Simulator:
    """Runs many pushes at once on several CPU threads.

    MuJoCo's `rollout` module steps a whole batch of simulations in C, which
    is far faster than a Python loop over mj_step. Each rollout may use its
    own model, which is how one batch can cover several possible worlds.
    """

    def __init__(self, nthread=None, size=BOX_SIZE, reality=None):
        # A blown-up run makes MuJoCo print a warning per run; there can be
        # thousands & they are counted as lost anyway, so keep them quiet.
        # (This silences MuJoCo warnings for the whole process.)
        mujoco.set_mju_user_warning(_ignore_warning)
        self.base = make_model(size)
        self.size = tuple(size)
        # The robot settings every world built here gets unless told otherwise
        # (payoff.mismatch.Reality, A19: a simulator corrected by a robot
        # calibration). None keeps C6's settings, exactly as before.
        self.reality = reality
        self.nthread = nthread or 1
        self._rollout = rollout.Rollout(nthread=self.nthread)
        self._datas = [mujoco.MjData(self.base) for _ in range(self.nthread)]
        self.n_push = round(PUSH_SECONDS / self.base.opt.timestep)
        self.n_total = round(PUSH_TOTAL_SECONDS / self.base.opt.timestep)

    def model_with(self, params, reality=_OWN):
        """A separate copy of the world with the given box physics. `reality`
        (payoff.mismatch.Reality) changes what the simulator otherwise takes as
        known, for a "real" world that differs from the planner's; None keeps
        C6's settings; left out, the simulator's own `reality` is used (None
        unless one was given)."""
        if reality is _OWN:
            reality = self.reality
        model = copy.copy(self.base)
        if reality is not None:
            from payoff.mismatch import apply
            apply(model, reality)
        set_box_params(model, params)
        return model

    def blocked(self, states, pusher_xy):
        """Where the pusher's spot is taken by the box; see `pusher_blocked`. A
        world of another shape (payoff/bench_v1.py) overrides this."""
        return pusher_blocked(states, pusher_xy, self.size)

    def push(self, models, states, pusher_xy, force_xy, whole_path=False):
        """Do one push in each of n simulations. Returns the n states after it.

        models     one model, or a list of n (one world per simulation)
        states     [n, N_STATE] states before the push
        pusher_xy  [n, 2] where the pusher is put down
        force_xy   [n, 2] the constant force, in newtons

        A simulation whose pusher would be put down on top of the box is not
        run: the box stays as it was, like a robot that finds its hand's spot
        taken & skips the move.

        whole_path=True returns the state after every time step instead,
        [n, n_total, N_STATE]: what a camera watching the push would see.
        """
        states = np.array(states, dtype=float)
        n = len(states)
        blocked = self.blocked(states, pusher_xy)
        states[:, PUSHER_XY] = pusher_xy
        states[:, PUSHER_VEL] = 0.0
        states[blocked, PUSHER_XY] = [100.0, 100.0]
        control = np.zeros((n, self.n_total, 2))
        # Limit the size of the force, keeping its direction.
        size = np.linalg.norm(force_xy, axis=1, keepdims=True)
        force_xy = force_xy * np.minimum(1.0, MAX_FORCE / np.maximum(size, 1e-9))
        control[:, :self.n_push] = force_xy[:, None, :]
        control[blocked] = 0.0
        if not isinstance(models, (list, tuple)):
            models = [models] * n
        out, _ = self._rollout.rollout(list(models), self._datas, states, control)
        return out if whole_path else out[:, -1, :]

    def close(self):
        self._rollout.close()
