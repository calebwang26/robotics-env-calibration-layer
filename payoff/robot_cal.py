"""Calibrate the robot once, from a few objects of known weight (tracker item A19).

A18 found that the differences between reality & the simulator that ruin object
calibration are the robot's own: the pusher's mass & damping & the force the
motor really delivers. They look like a different box mass to every method.
They are also the same for every object, so they can be fitted ONCE, from a
small kit of objects whose mass & size were measured (a scale & a ruler), &
then written into the simulator that plans & calibrates everything after.

    calibration_kit   K known objects: size & mass known, friction & center of
                      mass not (they are drawn, & fitted as nuisances)
    record_kit        push each object a few times in the hidden reality &
                      record it with C6's camera
    RobotCalibrator   fit the robot settings, & each object's friction & center
                      of mass alongside, by CMA-ES on payoff.calibrate.path_loss
                      summed over the kit; returns a payoff.mismatch.Reality

What is fitted (ROBOT): pusher_mass, pusher_damping & force_gain, on a log
scale over ROBOT_RANGE, starting from C6's settings. Everything else in the
Reality stays at C6's value: contact softness, friction cone & turning
resistance are not the robot's, & A18 found they barely matter.

payoff/robot_id.py (C18) is a more accurate fit from more data & the default for new work
(`robot_to_plan_with`, C19); this one is kept as it was.
"""

import math
from dataclasses import dataclass

import cma
import numpy as np

from estimates import ObjectEstimate, ParamEstimate
from payoff import mismatch
from payoff.calibrate import FRICTION_RANGE, box_paths, observe, path_loss, plan_pushes
from payoff.env import BOX_ID, Simulator
from scenes.builder import COM_MAX_FRACTION

ROBOT = ("pusher_mass", "pusher_damping", "force_gain")
ROBOT_RANGE = {"pusher_mass": (0.02, 2.0),      # kg; C6 0.1, Part A 0.5
               "pusher_damping": (0.1, 20.0),   # N per (m/s); C6 1, Part A 5
               "force_gain": (0.3, 2.0)}        # C6 1, the weak motor 0.7
KIT_PUSHES = 5          # test pushes per known object
KIT_SIDES = ((0.10, 0.25), (0.06, 0.15), (0.04, 0.10))  # m, longest, middle, shortest: uniform
KIT_MASS = (0.2, 2.0)   # kg, log-uniform: sturdy objects a lab would weigh
FRICTION_DRAW = (0.2, 0.8)       # as C6 (payoff/real_objects.py)
COM_STD, COM_LIMIT = 0.07, 0.25  # as C6: share of the side
GUESS_FRICTION = 0.38   # C6's default, what the kit's pushes are sized for
WORLDS_PER_DIM = 200    # CMA-ES budget per run: this many candidate settings per fitted number
POPSIZE = 16            # first run's; each restart doubles it
FIRST_STEP = 0.15       # CMA-ES's first step, share of each number's range
RESTARTS = 4            # runs after the first, each from a random robot


@dataclass(frozen=True)
class KnownObject:
    size: tuple          # m, lying on its largest face
    mass: float          # kg, measured
    friction: float      # true, hidden from the calibrator
    com: tuple           # m, true, hidden


def calibration_kit(rng, k):
    """k known objects. Drawing more from the same stream adds objects without
    changing the first ones, so kits of 1, 3 & 5 are nested."""
    kit = []
    for _ in range(k):
        sides = sorted((rng.uniform(*r) for r in KIT_SIDES), reverse=True)
        mass = math.exp(rng.uniform(*np.log(KIT_MASS)))
        friction = rng.uniform(*FRICTION_DRAW)
        com = np.clip(COM_STD * rng.standard_normal(2), -COM_LIMIT, COM_LIMIT) * sides[:2]
        kit.append(KnownObject(tuple(float(s) for s in sides), float(mass), float(friction),
                               tuple(float(c) for c in com)))
    return kit


def known_estimate(obj):
    """What is believed about a kit object: its measured mass, C6's default
    friction, a centered center of mass."""
    p = lambda v, u: ParamEstimate(v, 0.0, u, "measured")
    return ObjectEstimate(id=BOX_ID, dimensions_m=obj.size, params={
        "mass": p(obj.mass, "kg"), "friction": p(GUESS_FRICTION, "dimensionless"),
        "com_x": p(0.0, "m"), "com_y": p(0.0, "m")})


def params_of(obj, friction=None, com=None):
    friction = obj.friction if friction is None else friction
    com = obj.com if com is None else com
    return {"friction": float(friction), "mass": obj.mass, "com_x": float(com[0]), "com_y": float(com[1])}


def record_kit(kit, reality, rng, n_push=KIT_PUSHES):
    """[(object, Pushes)]: each object pushed n_push times in `reality` & recorded."""
    out = []
    for obj in kit:
        sim = Simulator(nthread=1, size=obj.size)
        try:
            pushes = plan_pushes(sim, known_estimate(obj), n_push, rng)
            real = sim.model_with(params_of(obj), reality)
            out.append((obj, observe(sim, real, pushes, rng)))
        finally:
            sim.close()
    return out


def robot_of(values):
    """{setting: value} for ROBOT -> a Reality with C6's other settings."""
    return mismatch.Reality(**{n: float(v) for n, v in values.items()})


class RobotCalibrator:
    """fit(recorded kit) -> Reality, by CMA-ES over the robot's settings & each
    kit object's friction & center of mass (unit cube, log scale for the
    positive ones). The score is path_loss averaged over the kit's objects.
    Budget: WORLDS_PER_DIM candidates per fitted number, in generations of
    POPSIZE; each candidate is simulated through every push of every object."""

    def __init__(self, seed=0, worlds_per_dim=WORLDS_PER_DIM, popsize=POPSIZE, restarts=RESTARTS):
        self.seed, self.worlds_per_dim, self.popsize = seed, worlds_per_dim, popsize
        self.restarts = restarts
        self.low = np.log([ROBOT_RANGE[n][0] for n in ROBOT])
        self.span = np.log([ROBOT_RANGE[n][1] for n in ROBOT]) - self.low
        self.worlds_used = 0
        self.best_loss = math.nan

    def robot(self, unit):
        return dict(zip(ROBOT, np.exp(self.low + np.asarray(unit[:3]) * self.span)))

    def robot_units(self, reality):
        return (np.log([getattr(reality, n) for n in ROBOT]) - self.low) / self.span

    @staticmethod
    def object_ranges(obj):
        com = [COM_MAX_FRACTION * s / 2 for s in obj.size[:2]]
        return (np.array([math.log(FRICTION_RANGE[0]), -com[0], -com[1]]),
                np.array([math.log(FRICTION_RANGE[1]), com[0], com[1]]))

    def object_params(self, obj, unit3):
        lo, hi = self.object_ranges(obj)
        v = lo + np.asarray(unit3) * (hi - lo)
        return params_of(obj, math.exp(v[0]), v[1:])

    def object_units(self, obj, friction, com):
        lo, hi = self.object_ranges(obj)
        return (np.array([math.log(friction), *com]) - lo) / (hi - lo)

    def _paths(self, units, j, obj, pushes, sim):
        models = [sim.model_with(self.object_params(obj, u[3 + 3 * j: 6 + 3 * j]),
                                 robot_of(self.robot(u))) for u in units]
        return box_paths(sim, models, pushes)

    def loss(self, units, recorded, sims):
        """Mean over the kit of path_loss, for a batch of positions [n, 3 + 3K] -> [n]."""
        units = np.atleast_2d(units)
        total = np.zeros(len(units))
        for j, ((obj, pushes), sim) in enumerate(zip(recorded, sims)):
            total += path_loss(self._paths(units, j, obj, pushes, sim), pushes.seen)
        return total / len(recorded)

    def start(self, recorded):
        robot = self.robot_units(mismatch.SAME)
        objects = [self.object_units(obj, GUESS_FRICTION, (0.0, 0.0)) for obj, _ in recorded]
        return np.concatenate([robot, *objects])

    def fit(self, recorded):
        """The fitted robot as a Reality; also sets worlds_used, best_loss,
        losses (each run's best) & objects (each kit object's fitted friction &
        center of mass).

        1 + RESTARTS runs of CMA-ES, keeping the best: the first starts from
        C6's robot, each later one from a robot drawn evenly in the unit cube
        (objects again from the guess) with twice the population of the one
        before (IPOP). A single run stalls in local optima where the box's
        friction & the motor trade off.

        The score is rough near its minimum: moving the gain by 0.2% can
        change it several times over (probably contacts starting & ending a time step earlier
        or later), so a Levenberg-Marquardt polish was tried & found to move
        nothing; it is not used."""
        sims = [Simulator(nthread=1, size=obj.size) for obj, _ in recorded]
        rng = np.random.default_rng([self.seed, 21])
        try:
            x0 = np.clip(self.start(recorded), 0.01, 0.99)
            dims, best, self.losses, self.worlds_used = len(x0), None, [], 0
            for run in range(1 + self.restarts):
                if run:
                    x0[:3] = rng.uniform(0.05, 0.95, 3)
                es = cma.CMAEvolutionStrategy(x0, FIRST_STEP, {
                    "bounds": [0, 1], "seed": self.seed * 100 + run + 1, "verbose": -9,
                    "popsize": self.popsize * 2 ** run, "maxfevals": self.worlds_per_dim * dims})
                while not es.stop():
                    units = es.ask()
                    es.tell(units, self.loss(np.array(units), recorded, sims).tolist())
                self.worlds_used += es.result.evaluations
                self.losses.append(float(es.result.fbest))
                if best is None or es.result.fbest < self.best_loss:
                    best, self.best_loss = np.array(es.result.xbest), float(es.result.fbest)
            self.objects = [self.object_params(obj, best[3 + 3 * j: 6 + 3 * j])
                            for j, (obj, _) in enumerate(recorded)]
            return robot_of(self.robot(best))
        finally:
            for s in sims:
                s.close()

    def loss_at(self, recorded, reality):
        """The score with the TRUE robot & each object's true friction & center of
        mass: below best_loss means the search stopped short of the truth."""
        sims = [Simulator(nthread=1, size=obj.size) for obj, _ in recorded]
        try:
            robot = self.robot_units(reality)
            objects = [self.object_units(obj, obj.friction, obj.com) for obj, _ in recorded]
            return float(self.loss(np.concatenate([robot, *objects]), recorded, sims)[0])
        finally:
            for s in sims:
                s.close()
