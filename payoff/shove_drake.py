"""C24's shove (payoff/env.py) in Drake, a different physics engine: the "reality" of docs/c30_rules.md.

Same box, same small force-driven pusher, same commands. What differs is how contact is computed: Drake's
solver with stiff contacts & true Coulomb friction, instead of MuJoCo's soft ones.

    box      stands on four small balls, one per corner. A flat face would touch the table at one point in
             Drake; MuJoCo also puts its contacts at a box's four corners, so the support is the same
    pusher   two driven sliders, C3's mass & damping, a motor force instead of a spring
"""

import numpy as np
from pydrake.geometry import Box, CollisionFilterDeclaration, Cylinder, GeometrySet, Sphere
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.multibody.plant import AddMultibodyPlant, CoulombFriction, MultibodyPlantConfig
from pydrake.multibody.tree import PrismaticJoint, SpatialInertia, UnitInertia
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder

from payoff.env import (MAX_FORCE, PUSH_SECONDS, PUSH_TOTAL_SECONDS, PUSHER_BOX_FRICTION, PUSHER_DAMPING,
                        PUSHER_HALF_HEIGHT, PUSHER_MASS, PUSHER_RADIUS)

TIME_STEP = 0.001   # s
# Not "lagged": it takes the normal force from the step before, so a light box at speed was braked by up to 6 times
# the friction its weight allows & stopped after 10 cm instead of 60. "similar" keeps to the limit in every step.
CONTACT = "similar"
PARKED = 50.0       # m; where the pusher waits between pushes
REST_SPEED = 1e-3   # m/s (& 10 times this in rad/s): slower than this counts as at rest
MAX_WAIT = 3.0      # s more, for a box that still slides after a push


class DrakeShove:
    """One box with fixed numbers. params: friction, mass, com_x, com_y, as payoff.env.set_box_params takes."""

    def __init__(self, size, params, time_step=TIME_STEP):
        self.size, self.h = size, time_step
        builder = DiagramBuilder()
        plant, scene = AddMultibodyPlant(MultibodyPlantConfig(
            time_step=time_step, contact_model="point", discrete_contact_approximation=CONTACT), builder)
        self.plant, world = plant, plant.world_body()
        slick = CoulombFriction(params["friction"], params["friction"])
        shove = CoulombFriction(PUSHER_BOX_FRICTION, PUSHER_BOX_FRICTION)
        table = plant.RegisterCollisionGeometry(world, RigidTransform([0, 0, -0.5]), Box(200, 200, 1), "table", slick)
        com = np.array([params["com_x"], params["com_y"], 0.0])
        # Turning inertia per kg: a full box's about its center of mass, moved to the box's middle.
        i = np.diag(np.array([size[1] ** 2 + size[2] ** 2, size[0] ** 2 + size[2] ** 2, size[0] ** 2 + size[1] ** 2]) / 12) \
            + com @ com * np.eye(3) - np.outer(com, com)
        self.box = plant.AddRigidBody("box", SpatialInertia(
            params["mass"], com, UnitInertia(i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2])))
        r = min(0.003, size[2] / 4)
        corners = [plant.RegisterCollisionGeometry(
            self.box, RigidTransform([sx * (size[0] / 2 - r), sy * (size[1] / 2 - r), r - size[2] / 2]), Sphere(r),
            f"corner{sx}{sy}", slick) for sx in (-1, 1) for sy in (-1, 1)]
        side = plant.RegisterCollisionGeometry(self.box, RigidTransform(), Box(*size), "side", shove)
        parent, self.sliders = world, []
        for name, axis, kg in (("x", [1, 0, 0], 1e-6), ("y", [0, 1, 0], PUSHER_MASS)):
            body = plant.AddRigidBody(f"pusher_{name}", SpatialInertia(kg, np.zeros(3), UnitInertia.SolidBox(0.03, 0.03, 0.04)))
            joint = plant.AddJoint(PrismaticJoint(f"pusher_{name}", parent.body_frame(), body.body_frame(), axis,
                                                  damping=PUSHER_DAMPING))
            plant.AddJointActuator(f"motor_{name}", joint)
            self.sliders.append(joint)
            parent = body
        puck = plant.RegisterCollisionGeometry(parent, RigidTransform([0, 0, size[2] / 2]),
                                               Cylinder(PUSHER_RADIUS, 2 * PUSHER_HALF_HEIGHT), "puck", shove)
        plant.Finalize()
        scene.collision_filter_manager().Apply(
            CollisionFilterDeclaration().ExcludeBetween(GeometrySet(puck), GeometrySet([table, *corners]))
            .ExcludeBetween(GeometrySet(side), GeometrySet(table)))
        self.simulator = Simulator(builder.Build())
        self.root = self.simulator.get_mutable_context()
        self.context = plant.GetMyMutableContextFromRoot(self.root)

    def push(self, pose, pusher_xy, force_xy, settle=False, film=0.0):
        """One push from rest. pose: the box's x, y & angle. Returns its x, y, angle & tilt afterwards, or with
        `film`, the time between frames, those four at every frame until PUSH_TOTAL_SECONDS."""
        plant, context = self.plant, self.context
        size = np.linalg.norm(force_xy)
        force = np.asarray(force_xy) * min(1.0, MAX_FORCE / max(size, 1e-9))
        self.root.SetTime(0.0)
        plant.SetVelocities(context, np.zeros(plant.num_velocities()))
        plant.SetFreeBodyPose(context, self.box, RigidTransform(RollPitchYaw(0, 0, pose[2]), [pose[0], pose[1], self.size[2] / 2]))
        for joint, at in zip(self.sliders, pusher_xy):
            joint.set_translation(context, at)
        port = plant.get_actuation_input_port()
        port.FixValue(context, force)
        self.simulator.Initialize()
        frames = [k * film for k in range(1, round(PUSH_TOTAL_SECONDS / film) + 1)] if film else [PUSH_TOTAL_SECONDS]
        seen = []
        for t in sorted({*frames, PUSH_SECONDS}):   # a quarter step late, so rounding never adds or drops a step
            self.simulator.AdvanceTo(t + self.h / 4)
            if t == PUSH_SECONDS:
                port.FixValue(context, np.zeros(2))
            if t in frames:
                seen.append(self.pose())
        if film:
            return np.array(seen)
        end = PUSH_TOTAL_SECONDS + MAX_WAIT
        while settle and self.root.get_time() < end:
            v = plant.EvalBodySpatialVelocityInWorld(context, self.box)
            if np.linalg.norm(v.translational()) < REST_SPEED and np.linalg.norm(v.rotational()) < 10 * REST_SPEED:
                break
            self.simulator.AdvanceTo(self.root.get_time() + 0.1)
        return self.pose()

    def pose(self):
        at = self.plant.EvalBodyPoseInWorld(self.context, self.box)
        turn = RollPitchYaw(at.rotation())
        return np.array([*at.translation()[:2], turn.yaw_angle(), np.arccos(np.clip(at.rotation().matrix()[2, 2], -1, 1))])
