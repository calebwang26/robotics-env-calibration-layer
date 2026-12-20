"""Calibration by pushing, for the payoff experiment (tracker item C6).

Three small pieces, used in this order:

    plan_pushes   choose a few test pushes, sized to what is believed so far
    observe       do them in the "real" world & record what a camera would see
    a CALIBRATOR  any function `calibrate(estimate, pushes) -> estimate`

The only calibrator here is `CmaCalibrator`, the same method as Part A's
baseline (`baselines/cmaes_sysid.py`): guess a cloud of parameter sets,
simulate the pushes in a world built from each, keep those whose motion looks
most like the recording, repeat. It is rewritten for this pushing world because
Part A's is tied to its own scene (one box size, another pusher, one simulation
at a time). Part A's trained editor can take its place by having the same two
inputs & the same output; nothing else in the experiment would change.

The pushes follow Part A's rule of sizing force to the ESTIMATED weight, so a
bad mass guess costs twice: the search starts from a bad place, & the pushes
barely move the box or send it flying.
"""

import math
from dataclasses import dataclass, replace

import cma
import numpy as np

from estimates import ParamEstimate
from payoff.env import (BOX_QUAT, BOX_XY, LOST_DISTANCE, PUSHER_MASS, initial_state, pusher_start,
                        yaw_of)
from payoff.planner import G, wrap_angle
from scenes.builder import COM_MAX_FRACTION

NAMES = ("friction", "mass", "com_x", "com_y")
FRICTION_RANGE = (0.1, 1.2)    # the range Part A calibrates over
MASS_RANGE = (0.003, 10.0)     # kg; Part A's reaches down to 0.05, YCB has an 8 g marker
DRIVE_RANGE = (0.3, 0.9)       # push strength beyond friction, in g's (the planner's unit)
OFFSET_FRACTION = 0.25         # pushes miss the center by up to this share of the footprint
OBSERVE_EVERY = 8              # time steps between camera frames: 0.04 s, as in Part A
NOISE_XY = 0.002               # m, std of the camera's position error
NOISE_YAW = math.radians(1.0)  # std of its angle error
YAW_WEIGHT = 0.05              # m per rad, as in Part A's loss
STEP_LIMITS = (0.05, 0.3)      # smallest & largest first search step, as a share of the range


@dataclass(frozen=True)
class Pushes:
    """Test pushes & what was seen. Every push starts with the box at the origin.

    pusher_xy [k, 2] & force_xy [k, 2] are the commands; seen [k, frames, 3] is
    the box's x, y & yaw, NaN once it has left the camera's view.
    """

    pusher_xy: np.ndarray
    force_xy: np.ndarray
    seen: np.ndarray | None = None


def footprint(size):
    """One length for how big the box looks from above, m."""
    return math.sqrt(size[0] * size[1])


def plan_pushes(sim, estimate, n, rng):
    """n pushes in random directions, a little off-center so the box also turns,
    with a force suited to the estimated mass & friction."""
    angle = rng.uniform(-math.pi, math.pi, n)
    offset = rng.uniform(-OFFSET_FRACTION, OFFSET_FRACTION, n) * footprint(sim.size)
    drive = rng.uniform(*DRIVE_RANGE, n)
    along = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    start = np.tile(initial_state(sim.base), (n, 1))
    weight = estimate.params["mass"].mean * G
    force = weight * estimate.params["friction"].mean + (weight + PUSHER_MASS * G) * drive
    return Pushes(pusher_start(start, along, offset, sim.size), force[:, None] * along)


def box_paths(sim, models, pushes):
    """Simulate every push in every world: [worlds, pushes, frames, 3]."""
    w, k = len(models), len(pushes.force_xy)
    start = np.tile(initial_state(sim.base), (w * k, 1))
    path = sim.push([m for m in models for _ in range(k)], start,
                    np.tile(pushes.pusher_xy, (w, 1)), np.tile(pushes.force_xy, (w, 1)),
                    whole_path=True)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    pose = np.concatenate([path[..., BOX_XY], yaw_of(path[..., BOX_QUAT])[..., None]], axis=-1)
    return pose.reshape(w, k, -1, 3)


def observe(sim, real, pushes, rng):
    """Do the pushes in the real world & record them with a noisy camera.

    The camera sees as far as the workspace reaches (LOST_DISTANCE). From the
    frame where the box leaves it, or the simulation blows up, nothing is seen.
    """
    pose = box_paths(sim, [real], pushes)[0]
    noise = rng.standard_normal(pose.shape) * [NOISE_XY, NOISE_XY, NOISE_YAW]
    with np.errstate(invalid="ignore"):
        inside = np.linalg.norm(pose[..., :2], axis=-1) < LOST_DISTANCE  # NaN counts as outside
    visible = np.logical_and.accumulate(inside, axis=1)
    return replace(pushes, seen=np.where(visible[..., None], pose + noise, np.nan))


def path_loss(paths, seen):
    """Mean squared mismatch of each world's paths with the recording, [worlds].
    A frame further off than LOST_DISTANCE, or blown up, counts as that far."""
    diff = paths - seen
    diff[..., 2] = YAW_WEIGHT * wrap_angle(diff[..., 2])
    worst = LOST_DISTANCE ** 2
    squared = np.nan_to_num((diff ** 2).sum(axis=-1), nan=worst, posinf=worst)
    return np.minimum(squared, worst)[:, np.isfinite(seen[..., 0])].mean(axis=1)


class CmaCalibrator:
    """calibrate(estimate, pushes) -> estimate, by CMA-ES.

    The search starts at the estimate's means, & its first step in each
    direction is the estimate's own std (within STEP_LIMITS), so a confident
    estimate is searched close by first. Nothing holds the answer near the
    estimate: only the recorded motion is scored. `worlds` is how many
    parameter sets may be simulated, each of them through every push.
    """

    def __init__(self, sim, worlds, seed=0):
        self.sim, self.worlds, self.seed = sim, worlds, seed
        self.worlds_used = 0
        com = [COM_MAX_FRACTION * side / 2 for side in sim.size[:2]]
        low = [math.log(FRICTION_RANGE[0]), math.log(MASS_RANGE[0]), -com[0], -com[1]]
        high = [math.log(FRICTION_RANGE[1]), math.log(MASS_RANGE[1]), com[0], com[1]]
        self.low, self.span = np.array(low), np.array(high) - np.array(low)

    def to_params(self, unit):
        """Position in the search range [0, 1]^4 -> {"friction", "mass", "com_x", "com_y"}."""
        v = self.low + np.asarray(unit) * self.span
        return dict(zip(NAMES, (float(x) for x in (math.exp(v[0]), math.exp(v[1]), v[2], v[3]))))

    def start(self, estimate):
        """The estimate as a (starting point, first step) pair in the search range."""
        mean = np.array([estimate.params[n].mean for n in NAMES])
        std = np.array([estimate.params[n].std for n in NAMES])
        std[:2] = np.sqrt(np.log1p((std[:2] / mean[:2]) ** 2))  # friction & mass on a log scale
        mean[:2] = np.log(mean[:2])
        return (np.clip((mean - self.low) / self.span, 0.01, 0.99),
                np.clip(std / self.span, *STEP_LIMITS))

    def __call__(self, estimate, pushes):
        centre, step = self.start(estimate)
        # seed + 1 because CMA-ES reads seed 0 as "pick one from the clock".
        es = cma.CMAEvolutionStrategy(centre, 1.0, {
            "bounds": [0, 1], "CMA_stds": step, "maxfevals": self.worlds,
            "seed": self.seed + 1, "verbose": -9})
        while not es.stop():
            units = es.ask()
            models = [self.sim.model_with(self.to_params(u)) for u in units]
            es.tell(units, path_loss(box_paths(self.sim, models, pushes), pushes.seen).tolist())
        self.worlds_used = es.result.evaluations
        best = self.to_params(es.result.xbest)
        # How widely the search still spread when it stopped. Not a tested uncertainty.
        spread = np.asarray(es.result.stds) * self.span * [best["friction"], best["mass"], 1, 1]
        note = f"CMA-ES on {len(pushes.force_xy)} pushes; std is the search's final spread"
        return replace(estimate, params={**estimate.params, **{
            n: ParamEstimate(best[n], float(s), estimate.params[n].units, "calibration", note=note)
            for n, s in zip(NAMES, spread)}})
