"""C29's slide task in Drake, a different physics engine: the headline "reality" (docs/c29_rules.md).

Same table, puck, hand shape, start, observations & actions as payoff/slide_env.py. What differs is
how motion is computed: Drake's contact solver, with stiff contacts & true Coulomb friction, instead
of MuJoCo's soft ones. Built from scratch; no arm, but a hand on three driven sliders:

    drive     MuJoCo drags its hand by a weld that acts like a critically damped spring with a time
              constant of 0.02 s; the sliders' motors get the same spring & damper
    reach     a stretched arm pulls the hand back. In MuJoCo that depends on the distance from the
              shoulder only, so PULL is a table of it, measured there in free motion
    puck      a ring of small balls under a cylinder. One flat disc on a table would touch at a
              single point & rock. Only the ring touches the table, only the cylinder the hand, so
              the two frictions can differ as they do in MuJoCo (0.1 & 1)
"""

import math

import numpy as np
from pydrake.geometry import Box, CollisionFilterDeclaration, Cylinder, GeometrySet, Sphere
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.multibody.plant import AddMultibodyPlant, CoulombFriction, MultibodyPlantConfig
from pydrake.multibody.tree import PdControllerGains, PrismaticJoint, SpatialInertia, UnitInertia
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder

from payoff.slide_env import (CONTROL_DT, GUESS, HAND_START, HAND_Z, MAX_MOVE, REST_Z, SlideTask)

TIME_STEP = 0.001                     # s. At MuJoCo's 0.002 a puck now & then rocks when hit & stops far too early
RADIUS, HEIGHT = 0.025, 0.04          # the puck
BALL, BALLS = 0.003, 8                # the ring under it
TABLE_CENTER, TABLE = (1.32441906, 0.75018422, 0.2), (1.25, 0.9, 0.4)
FINGERS = (0.027, 0.0298, 0.077)      # both fingers together, as one block
FINGERS_UP = 0.02                     # m, the block's center above the point called "hand"
HAND_FRICTION = 1.0
HAND_MASS = 300.0                     # kg. Large, as MuJoCo's weld hardly gives way to a 2 kg puck
STIFF, DAMP = 2770.0, 105.0           # per kg: a time constant of 0.02 s, critically damped
SHOULDER = np.array([0.486, 0.746])
PULL_AT = np.array([0.56, 0.60, 0.64, 0.68, 0.72, 0.76, 0.80, 0.84, 0.88, 0.92])         # m from the shoulder
PULL = np.array([0.1, 0.4, 1.0, 2.4, 5.3, 8.3, 11.3, 17.0, 25.0, 31.5]) / 1000           # m lost per step
TRACKED = 0.65                        # the hand covers this share of the way to its target in a step


class DrakeSlide(SlideTask):
    def __init__(self, friction=GUESS["friction"], mass=GUESS["mass"], hand_mass=HAND_MASS):
        builder = DiagramBuilder()
        config = MultibodyPlantConfig(time_step=TIME_STEP, contact_model="point",
                                      discrete_contact_approximation="lagged")
        plant, scene = AddMultibodyPlant(config, builder)
        self.plant, world = plant, plant.world_body()
        slick, grippy = CoulombFriction(friction, friction), CoulombFriction(HAND_FRICTION, HAND_FRICTION)
        table = plant.RegisterCollisionGeometry(world, RigidTransform(TABLE_CENTER), Box(*TABLE), "table", slick)
        self.puck = plant.AddRigidBody("puck", SpatialInertia(
            mass, np.zeros(3), UnitInertia.SolidCylinder(RADIUS, HEIGHT, [0, 0, 1])))
        ring = []
        for k in range(BALLS):
            angle, r = 2 * math.pi * k / BALLS, RADIUS - BALL
            at = RigidTransform([r * math.cos(angle), r * math.sin(angle), BALL - HEIGHT / 2])
            ring.append(plant.RegisterCollisionGeometry(self.puck, at, Sphere(BALL), f"ball{k}", slick))
        side = plant.RegisterCollisionGeometry(self.puck, RigidTransform(), Cylinder(RADIUS, HEIGHT), "side", grippy)
        parent, self.sliders = world, []
        for name, axis, kg in zip("xyz", np.eye(3), (1e-3, 1e-3, hand_mass)):
            body = plant.AddRigidBody(f"hand_{name}", SpatialInertia(kg, np.zeros(3), UnitInertia.SolidBox(0.1, 0.1, 0.1)))
            joint = plant.AddJoint(PrismaticJoint(f"slide_{name}", parent.body_frame(), body.body_frame(), axis))
            motor = plant.AddJointActuator(f"motor_{name}", joint)
            motor.set_controller_gains(PdControllerGains(p=STIFF * hand_mass, d=DAMP * hand_mass))
            self.sliders.append(joint)
            parent = body
        fingers = plant.RegisterCollisionGeometry(parent, RigidTransform([0, 0, FINGERS_UP]), Box(*FINGERS), "fingers", grippy)
        plant.Finalize()
        scene.collision_filter_manager().Apply(
            CollisionFilterDeclaration()
            .ExcludeBetween(GeometrySet(fingers), GeometrySet([table, *ring]))
            .ExcludeBetween(GeometrySet(side), GeometrySet(table)))
        self.simulator = Simulator(builder.Build())
        self.root = self.simulator.get_mutable_context()
        self.context = plant.GetMyMutableContextFromRoot(self.root)
        self.instance = parent.model_instance()
        self.weight = np.array([0, 0, hand_mass * 9.81])  # the motors carry the hand
        self.q = [j.position_start() for j in self.sliders]
        self.v = [j.velocity_start() for j in self.sliders]

    def drive_to(self, xy):
        self.plant.get_desired_state_input_port(self.instance).FixValue(self.context, np.array([*xy, HAND_Z, 0, 0, 0]))
        self.plant.get_actuation_input_port(self.instance).FixValue(self.context, self.weight)

    def place(self, puck, target):
        plant, context = self.plant, self.context
        self.root.SetTime(0.0)
        self.steps, self.target = 0, np.array([*target, REST_Z])
        plant.SetVelocities(context, np.zeros(plant.num_velocities()))
        plant.SetFreeBodyPose(context, self.puck, RigidTransform([*puck, REST_Z]))
        for joint, x in zip(self.sliders, (*HAND_START, HAND_Z)):
            joint.set_translation(context, x)
        self.drive_to(HAND_START)
        self.simulator.Initialize()
        return self.observe()

    def hand(self):
        return self.plant.GetPositions(self.context)[self.q]

    def hand_x(self):
        return self.hand()[0]

    def move(self, a):
        hand = self.hand()[:2]
        out = hand - SHOULDER
        far = np.linalg.norm(out)
        self.drive_to(hand + MAX_MOVE * a - np.interp(far, PULL_AT, PULL) / TRACKED * out / far)
        self.steps += 1
        # A quarter time step late, so that rounding never makes it one physics step more or less.
        self.simulator.AdvanceTo(self.steps * CONTROL_DT + TIME_STEP / 4)
        return self.observe()

    def observe(self):
        """The stock observation's 25 numbers in its order & units (speeds are per control step), & the target."""
        plant, context = self.plant, self.context
        hand, hand_v = self.hand(), plant.GetVelocities(context)[self.v] * CONTROL_DT
        pose = plant.EvalBodyPoseInWorld(context, self.puck)
        speed = plant.EvalBodySpatialVelocityInWorld(context, self.puck)
        puck = pose.translation()
        return np.concatenate([hand, puck, puck - hand, np.zeros(2), RollPitchYaw(pose.rotation()).vector(),
                               speed.translational() * CONTROL_DT - hand_v, speed.rotational() * CONTROL_DT,
                               hand_v, np.zeros(2), self.target]).astype(np.float32)
