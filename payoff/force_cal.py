"""Calibrating an object from the camera AND the force the pusher feels (tracker item C21).

    contact_force   the horizontal force on the object, read off the simulated pusher's motion
    record          test pushes filmed as in Benchmark v2, plus a simulated force sensor
    nll             how badly each simulated world explains a recording, in noise units
    ForceCalibrator C6's CMA-ES search & budget with `nll` as its score

What the sensor adds. Multiply the pusher's mass & damping, the motor gain & the object's mass
all by one factor: every motion stays the same (up to rounding) & only the contact force changes, by that
factor. So the camera alone finds the object's mass RELATIVE to the robot. If the robot
calibration is 5% too heavy, the object comes out 5% too heavy too, & planned pushes still land
well, because planning uses the same robot. The force reading is what reveals the factor.

So the factor is not fitted as a fifth number in the simulator: the predicted force is multiplied
by (1 + e), with e's size known beforehand (the sensor's scale error & the robot calibration's,
ROBOT_SCALE). The planner gets the relative mass (`estimate`), & `measured_mass` is the same with
the robot's part of e put in: the best guess of the mass a kitchen scale would show.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from envs.noise import DEG_PER_MM
from payoff import bench_v1 as bv
from payoff import bench_v2 as b2
from payoff.calibrate import OBSERVE_EVERY, CmaCalibrator, Pushes, start_state
from payoff.env import BOX_QUAT, BOX_XY, MAX_FORCE, PUSHER_VEL, PUSHER_XY, yaw_of
from payoff.mismatch import SAME
from payoff.planner import wrap_angle
from payoff.robot_id import whiten

ROBOT_SCALE = 0.05   # how far off the robot calibration's common scale usually is (C20: 3 to 5%)
CAP = 1e3            # a misfit counts as at most this many noise stds, blown-up worlds as this
SCALE_GRID = np.linspace(-4, 4, 81)  # values of e tried, in stds


@dataclass(frozen=True)
class Sensor:
    """A force sensor's errors, all Gaussian stds."""
    noise: float   # N, per camera frame & direction
    offset: float  # N, one per push & direction: the zero is a little off
    scale: float   # one per episode, a share of the reading


# GOOD: A22's load cell (docs/a22_rules.md on branch a22-gantry-force; its 0.02 N is per sample; here per frame, which is
# more careful). BAD: 5 times worse in everything.
GOOD, BAD = Sensor(0.02, 0.02, 0.01), Sensor(0.1, 0.1, 0.05)


@dataclass(frozen=True)
class Felt(Pushes):
    """Filmed pushes with the sensor's reading: force [k, frames, 2] in N & which sensor it was."""
    force: np.ndarray | None = None
    sensor: Sensor | None = None


# --- the force ---------------------------------------------------------------------------------
def contact_force(sim, path, pushes, robot):
    """[n, steps, 2]: the force of pusher on object, N, from `path` [n, steps, state], pushes [n]
    & each run's robot (one, or a list of n). What the motor gives & neither damping nor the
    pusher's own acceleration uses must go into the object; MuJoCo's Euler step takes the damping
    at the new speed, so this is exact (tested against MuJoCo's own contact forces)."""
    robots = robot if isinstance(robot, (list, tuple)) else [robot] * len(path)
    gain, damping, mass = (np.array([getattr(r or SAME, a) for r in robots])[:, None, None]
                           for a in ("force_gain", "pusher_damping", "pusher_mass"))
    v = path[..., PUSHER_VEL]
    before = np.concatenate([np.zeros_like(v[:, :1]), v[:, :-1]], axis=1)
    size = np.linalg.norm(pushes.force_xy, axis=1, keepdims=True)
    command = pushes.force_xy * np.minimum(1.0, MAX_FORCE / np.maximum(size, 1e-9))
    motor = np.zeros_like(v)
    motor[:, :sim.n_push] = command[:, None]
    motor[np.linalg.norm(path[:, 0, PUSHER_XY], axis=1) > 50] = 0.0  # a skipped push: pusher parked
    return gain * motor - damping * v - mass * (v - before) / sim.base.opt.timestep


def per_frame(values):
    """The mean over each camera frame's time steps: [n, steps, 2] -> [n, frames, 2]."""
    n, steps, d = values.shape
    return values[:, :steps - steps % OBSERVE_EVERY].reshape(n, -1, OBSERVE_EVERY, d).mean(axis=2)


def read_force(true, sensor, seed):
    """What the sensor reports for one episode's true forces [k, frames, 2]. The same seed gives
    the same luck at every sensor quality."""
    rng = np.random.default_rng([21, seed])
    scale, offset, noise = rng.standard_normal(), rng.standard_normal((len(true), 1, 2)), rng.standard_normal(true.shape)
    return (1 + sensor.scale * scale) * true + sensor.offset * offset + sensor.noise * noise


def record(sim, real, reality, start, pushes, seed, sensor=None):
    """Benchmark v2's film of the pushes, & what `sensor` felt. reality: the settings `real` was
    built with (the sensor feels the real force, not the calibrated robot's)."""
    film = b2.record(sim, real, start, pushes, seed)
    if sensor is None:
        return film
    path = sim.push(real, np.tile(start, (len(pushes.force_xy), 1)), pushes.pusher_xy, pushes.force_xy, whole_path=True)
    force = np.nan_to_num(per_frame(contact_force(sim, path, pushes, reality)))
    return Felt(film.pusher_xy, film.force_xy, film.seen, read_force(force, sensor, seed), sensor)


def simulate(sim, models, pushes):
    """Every push in every world, all with `sim`'s own robot: the object's (paths
    [worlds, pushes, frames, 3], forces [worlds, pushes, frames, 2])."""
    w, k = len(models), len(pushes.force_xy)
    every = Pushes(np.tile(pushes.pusher_xy, (w, 1)), np.tile(pushes.force_xy, (w, 1)))
    path = sim.push([m for m in models for _ in range(k)], np.tile(start_state(sim), (w * k, 1)),
                    every.pusher_xy, every.force_xy, whole_path=True)
    force = per_frame(contact_force(sim, path, every, sim.reality))
    seen = path[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    pose = np.concatenate([seen[..., BOX_XY], yaw_of(seen[..., BOX_QUAT])[..., None]], axis=-1)
    return pose.reshape(w, k, -1, 3), force.reshape(w, k, -1, 2)


# --- the score -----------------------------------------------------------------------------------
FORCE_FRAMES, QUIET = 15, 10  # frames: 0.6 s that are summed; the last 0.4 s, which give the zero


def impulse(force):
    """[..., 2] N per frame: the force summed over a push's first FORCE_FRAMES frames, after taking
    off the mean of its QUIET last ones. That removes the sensor's zero offset, & the same is done
    to the prediction in case the pusher still touches.

    Why a sum & not frame by frame: contact starts with a few bounces, whose force is large & lands
    in one frame or the next depending on fractions of a millimeter. Even with the right numbers
    single frames are off by 0.1 to 1 N, while the sum is right to about the sensor's noise."""
    quiet = force[..., -QUIET:, :].mean(axis=-2, keepdims=True)
    return (force[..., :FORCE_FRAMES, :] - quiet).sum(axis=-2)


def misfit(squares, n):
    """Negative log likelihood of n values whose squared misfits, in stated noise stds, sum to
    `squares`, when the noise's true size is unknown but at least about the stated one. Near a good
    fit it is half the sum of squares; far off it grows only like a logarithm, so one push that the
    simulator cannot match does not outvote the rest (as payoff.robot_id's score)."""
    return 0.5 * n * np.log1p(squares / n)


def camera_nll(paths, seen):
    """[worlds]: `misfit` of every push's film, with Benchmark v2's camera noise: one part per
    frame & one shared by the whole push. Frames the camera did not see say nothing."""
    total = np.zeros(len(paths))
    xy = 1e-3 * np.array([bv.NOISE_JITTER_MM, bv.NOISE_OFFSET_MM])
    turn = np.radians(DEG_PER_MM * np.array([bv.NOISE_JITTER_MM, bv.NOISE_OFFSET_MM]))
    for i in range(paths.shape[1]):
        ok = np.isfinite(seen[i, :, 0])
        if ok.any():
            diff = paths[:, i, ok] - seen[i, ok]
            z = np.concatenate([whiten(diff[..., :2], *xy), whiten(wrap_angle(diff[..., 2:]), *turn)], axis=-1)
            z = np.clip(np.nan_to_num(z, nan=CAP, posinf=CAP, neginf=-CAP), -CAP, CAP)
            total += misfit((z ** 2).sum(axis=(1, 2)), z[0].size)
    return total


def force_nll(forces, recording):
    """([worlds] `misfit` of every push's impulse, [worlds] the best e): the prediction may be off
    by one common factor 1 + e, at a cost of half e's squared z-score."""
    sensor = recording.sensor
    std = sensor.noise * math.sqrt(FORCE_FRAMES + FORCE_FRAMES ** 2 / QUIET)
    e = math.hypot(sensor.scale, ROBOT_SCALE) * SCALE_GRID
    felt = impulse(recording.force) / std
    told = np.clip(np.nan_to_num(impulse(forces) / std, nan=1e6, posinf=1e6, neginf=-1e6), -1e6, 1e6)
    off = felt - told[:, None] * (1 + e[:, None, None])       # [worlds, e, pushes, 2]
    squares = np.minimum((off ** 2).sum(axis=-1), CAP ** 2)
    total = misfit(squares, 2).sum(axis=-1) + 0.5 * SCALE_GRID ** 2
    best = total.argmin(axis=1)
    return total[np.arange(len(total)), best], e[best]


def nll(paths, forces, recording):
    """[worlds]: the negative log likelihood of a recording (camera, & force if it has one) under
    each simulated world, in noise units & up to a constant. paths & forces as `simulate` gives
    them: [worlds, pushes, frames, 3] & [worlds, pushes, frames, 2]; forces may be None if the
    recording has none. `recording` is what `record` returns."""
    total = camera_nll(paths, recording.seen)
    if getattr(recording, "force", None) is not None:
        total = total + force_nll(forces, recording)[0]
    return total


class ForceCalibrator(CmaCalibrator):
    """calibrate(estimate, recording) -> estimate: C6's CMA-ES search, start & budget (300 worlds
    for 5 pushes), scored by `nll`. Uses the force if the recording has one. The estimate holds the
    mass to plan with; `measured_mass` is the best guess of the object's real mass (module's top)."""

    method = "CMA-ES on noise-unit misfits"

    def __init__(self, sim, worlds=300, seed=0):
        super().__init__(sim, worlds, seed)

    def paths(self, units, pushes):
        return simulate(self.sim, [self.sim.model_with(self.to_params(u)) for u in units], pushes)

    def objective(self, estimate, pushes):
        return lambda units, simulated: nll(*simulated, pushes)

    def __call__(self, estimate, pushes):
        out = super().__call__(estimate, pushes)
        self.measured_mass = out.params["mass"].mean
        if getattr(pushes, "force", None) is not None:
            best = self.sim.model_with({n: out.params[n].mean for n in ("friction", "mass", "com_x", "com_y")})
            e = force_nll(simulate(self.sim, [best], pushes)[1], pushes)[1][0]  # one more world, not a search step
            self.measured_mass *= 1 + e * ROBOT_SCALE ** 2 / (ROBOT_SCALE ** 2 + pushes.sensor.scale ** 2)
        return out
