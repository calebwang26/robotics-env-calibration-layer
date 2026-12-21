"""Reality that differs from the simulator (tracker item A18).

Until now the world playing reality was the very simulator that calibration
uses, so only the four numbers (friction, mass, center of mass) & the camera
could be wrong. A real robot also differs in everything the simulator takes as
known. `Reality` holds those other settings, & `apply` writes them into a copy
of the pushing world (payoff/env.py) before the box's numbers go in. The
planning & calibrating worlds always keep C6's settings (`SAME`); only the
"real" world gets a `Reality`.

The settings, & why each:

    pusher_mass      kg; C6's puck is 0.1. Part A's old scene used 0.5, which
                     alone took the editor's mass error from 4% to 62% (A17)
    pusher_damping   N per (m/s) on the puck's slides; C6's is 1, Part A's 5
    pusher_friction  between puck & box; C6's is 0.3
    force_gain       the force actually delivered per newton commanded: a motor
                     or force sensor that is off
    contact_time     s, how soft the box-table contact is (MuJoCo's solref time
                     constant; C6's is 0.02, the default). Softer sinks more
                     & slides a little differently
    cone             MuJoCo's friction cone: C6 uses "elliptic"; "pyramidal" is
                     the other model of the same friction
    spin_friction    resistance to the box turning on the table (MuJoCo's
                     torsional friction, m). C6 has none (condim 3)

The time step & the integrator are left alone: the recordings are read every
8 steps, so a different step would need its own frame timing.
"""

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from payoff.env import BOX_ID, PUSHER_BOX_FRICTION, PUSHER_DAMPING, PUSHER_MASS

TABLE_GEOM = "table"


@dataclass(frozen=True)
class Reality:
    pusher_mass: float = PUSHER_MASS
    pusher_damping: float = PUSHER_DAMPING
    pusher_friction: float = PUSHER_BOX_FRICTION
    force_gain: float = 1.0
    contact_time: float = 0.02
    cone: str = "elliptic"
    spin_friction: float = 0.0

    def describe(self):
        same = asdict(SAME)
        diff = {k: v for k, v in asdict(self).items() if v != same[k]}
        return ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in diff.items()) or "same as the simulator"


SAME = Reality()


def apply(model, reality):
    """Write `reality` into a compiled pushing world, in place. Call before
    `set_box_params`, whose mj_setConst then refreshes what depends on mass."""
    if reality is None or reality == SAME:
        return model
    pusher = model.body("pusher").id
    scale = reality.pusher_mass / model.body_mass[pusher]
    model.body_mass[pusher] = reality.pusher_mass
    model.body_inertia[pusher] *= scale
    for joint in ("pusher_x", "pusher_y"):
        model.dof_damping[model.joint(joint).dofadr[0]] = reality.pusher_damping
    f = reality.pusher_friction
    model.pair_friction[model.pair("pusher_box").id] = [f, f, 0.005, 0.0001, 0.0001]
    model.actuator_gear[:, 0] = reality.force_gain
    for name in (BOX_ID, TABLE_GEOM):
        g = model.geom(name).id
        model.geom_solref[g, 0] = reality.contact_time
        if reality.spin_friction > 0:
            model.geom_condim[g] = 4
            model.geom_friction[g, 1] = reality.spin_friction
    model.opt.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
                      "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[reality.cone]
    return model


# --- what the editor trains on ---------------------------------------------------

# (low, high), drawn evenly on a log scale. Roughly a factor of 2 to 3 around
# C6's values. Part A's pusher (0.5 kg, damping 5) & everything in HELD_OUT lie
# outside these on purpose.
TRAIN_RANGES = {
    "pusher_mass": (0.05, 0.25),
    "pusher_damping": (0.4, 2.5),
    "pusher_friction": (0.15, 0.6),
    "force_gain": (0.85, 1.15),
    "contact_time": (0.012, 0.035),
    "spin_friction": (0.001, 0.01),
}
SAME_SHARE = 0.2    # of training pairs, reality is exactly the simulator
PYRAMIDAL_SHARE = 0.5
SPIN_SHARE = 0.5    # of the others, the box also resists turning


def sample(rng):
    """A random reality from the training ranges."""
    if rng.uniform() < SAME_SHARE:
        return SAME
    draw = {k: math.exp(rng.uniform(math.log(lo), math.log(hi))) for k, (lo, hi) in TRAIN_RANGES.items()}
    if rng.uniform() >= SPIN_SHARE:
        draw["spin_friction"] = 0.0
    return Reality(**draw, cone="pyramidal" if rng.uniform() < PYRAMIDAL_SHARE else "elliptic")


# --- what it is tested on ---------------------------------------------------------

# Each lies outside TRAIN_RANGES in at least one setting. Fixed before any run.
HELD_OUT = {
    "Part A's pusher": Reality(pusher_mass=0.5, pusher_damping=5.0),
    "weak motor": Reality(force_gain=0.7),
    "soft contact": Reality(contact_time=0.06),
    "sticky turning": Reality(spin_friction=0.03),
    "all four": Reality(pusher_mass=0.5, pusher_damping=5.0, force_gain=0.7, contact_time=0.06,
                        spin_friction=0.03, cone="pyramidal"),
}


def tests():
    """{name: reality or "random"}: the realities every editor is scored on.
    "random" draws a new training-range reality per test object."""
    return {"same": SAME, "random, training ranges": "random", **HELD_OUT}


def for_object(test, rng):
    """The reality of one test object under test `test`."""
    return sample(rng) if test == "random" else test

