"""Calibration by pushing, for the payoff experiment (tracker item C6).

Three small pieces, used in this order:

    plan_pushes   choose a few test pushes, sized to what is believed so far
    observe       do them in the "real" world & record what a camera would see
    a CALIBRATOR  any function `calibrate(estimate, pushes) -> estimate`

Two calibrators, both searched by CMA-ES & selectable (`make_calibrator` in
`payoff/real_objects.py`): `CmaCalibrator` scores only the fit to the
recording (C6); `MapCalibrator` (C7) also weighs in how sure the starting
estimate was, by maximum a posteriori (see its docstring).

`CmaCalibrator` is the same method as Part A's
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
UNITS = {"friction": "dimensionless", "mass": "kg", "com_x": "m", "com_y": "m"}
FRICTION_RANGE = (0.1, 1.2)    # the range Part A calibrates over
MASS_RANGE = (0.003, 10.0)     # kg; Part A's reaches down to 0.05, YCB has an 8 g marker
DRIVE_RANGE = (0.3, 0.9)       # push strength beyond friction, in g's (the planner's unit)
OFFSET_FRACTION = 0.25         # pushes miss the center by up to this share of the footprint
OBSERVE_EVERY = 8              # time steps between camera frames: 0.04 s, as in Part A
NOISE_XY = 0.002               # m, std of the camera's position error
NOISE_YAW = math.radians(1.0)  # std of its angle error
YAW_WEIGHT = 0.05              # m per rad, as in Part A's loss
STEP_LIMITS = (0.05, 0.3)      # smallest & largest first search step, as a share of the range
STD_FLOOR = 1e-3               # MAP prior: a std of 0 ("known exactly") becomes this share of the range
POLISH_SHARE = 0.35            # C8: share of the budget (after the start) left for the local refinement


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


def path_nll(paths, seen):
    """Negative log likelihood of the recording under each world, [worlds], up
    to a constant: the camera's own Gaussian noise (NOISE_XY, NOISE_YAW), summed
    over every frame that was seen, so more frames & pushes weigh more.

    Treated like `path_loss`: frames the camera did not see add nothing; a frame
    whose simulated box blew up, or is off by more than LOST_DISTANCE, counts as
    off by LOST_DISTANCE (a cap that also keeps one wild frame from swamping
    the rest). YAW_WEIGHT is not used: the noise stds already say how much an
    angle error weighs against a position error (NOISE_XY / NOISE_YAW m/rad).
    """
    diff = paths - seen
    diff[..., 2] = wrap_angle(diff[..., 2])
    with np.errstate(invalid="ignore"):
        chi2 = ((diff / [NOISE_XY, NOISE_XY, NOISE_YAW]) ** 2).sum(axis=-1)
    worst = (LOST_DISTANCE / NOISE_XY) ** 2
    chi2 = np.minimum(np.nan_to_num(chi2, nan=worst, posinf=worst), worst)
    return 0.5 * chi2[:, np.isfinite(seen[..., 0])].sum(axis=1)


def mean_std(estimate):
    """Each of NAMES' (mean, std), NaN where the estimate lacks the parameter."""
    pairs = [(estimate.params[n].mean, estimate.params[n].std) if n in estimate.params
             else (math.nan, math.nan) for n in NAMES]
    return np.array(pairs, dtype=float).T


def search_coordinates(mean, std):
    """Mean & std as the search sees them: friction & mass on a log scale (the
    lognormal with that mean & std: log(mean) & sqrt(log(1 + (std/mean)^2))),
    the center of mass in meters. Both arrays are copies."""
    mean, std = np.array(mean, dtype=float), np.array(std, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        std[:2] = np.sqrt(np.log1p((std[:2] / mean[:2]) ** 2))
        mean[:2] = np.log(mean[:2])
    return mean, std


class CmaCalibrator:
    """calibrate(estimate, pushes) -> estimate, by CMA-ES.

    The search starts at the estimate's means, & its first step in each
    direction is the estimate's own std (within STEP_LIMITS), so a confident
    estimate is searched close by first. Nothing holds the answer near the
    estimate: only the recorded motion is scored. `worlds` is how many
    parameter sets may be simulated, each of them through every push.
    """

    def __init__(self, sim, worlds, seed=0, polish=False, polish_share=POLISH_SHARE):
        self.sim, self.worlds, self.seed = sim, worlds, seed
        self.polish, self.polish_share = polish, polish_share
        self.worlds_used = 0
        self.best_loss = math.nan  # objective at the answer (set by the polished search only)
        com = [COM_MAX_FRACTION * side / 2 for side in sim.size[:2]]
        low = [math.log(FRICTION_RANGE[0]), math.log(MASS_RANGE[0]), -com[0], -com[1]]
        high = [math.log(FRICTION_RANGE[1]), math.log(MASS_RANGE[1]), com[0], com[1]]
        self.low, self.span = np.array(low), np.array(high) - np.array(low)

    def to_params(self, unit):
        """Position in the search range [0, 1]^4 -> {"friction", "mass", "com_x", "com_y"}."""
        v = self.low + np.asarray(unit) * self.span
        return dict(zip(NAMES, (float(x) for x in (math.exp(v[0]), math.exp(v[1]), v[2], v[3]))))

    def start(self, estimate):
        """The estimate as a (starting point, first step) pair in the search
        range. A parameter it lacks starts mid-range with the largest step."""
        mean, std = search_coordinates(*mean_std(estimate))
        centre = np.nan_to_num((mean - self.low) / self.span, nan=0.5)
        step = np.nan_to_num(std / self.span, nan=STEP_LIMITS[1])
        return np.clip(centre, 0.01, 0.99), np.clip(step, *STEP_LIMITS)

    def objective(self, estimate, pushes):
        """loss(units [worlds, 4], paths) -> [worlds], lower is better. Here only
        the fit to the recording."""
        return lambda units, paths: path_loss(paths, pushes.seen)

    def to_units(self, params):
        """{"friction", "mass", "com_x", "com_y"} -> position in the search range
        (not clipped, so the truth can be scored even if it lies outside)."""
        v = [math.log(params["friction"]), math.log(params["mass"]), params["com_x"], params["com_y"]]
        return (np.array(v) - self.low) / self.span

    def score(self, units, loss, pushes):
        """The objective for a batch of positions: one simulation per position."""
        models = [self.sim.model_with(self.to_params(u)) for u in units]
        return loss(np.asarray(units), box_paths(self.sim, models, pushes))

    def cma(self, centre, step):
        # seed + 1 because CMA-ES reads seed 0 as "pick one from the clock".
        options = {"bounds": [0, 1], "CMA_stds": step, "seed": self.seed + 1, "verbose": -9}
        if not self.polish:
            options["maxfevals"] = self.worlds
        return cma.CMAEvolutionStrategy(centre, 1.0, options)

    def budget(self):
        """Worlds the plain search spends for `worlds`: CMA-ES finishes the
        generation that passes maxfevals, so whole generations of 8 (4 numbers)
        up to just past it, e.g. 100 -> 104, 300 -> 304. The polished search
        spends exactly this many."""
        popsize = 4 + int(3 * math.log(len(NAMES)))  # CMA-ES's default
        return popsize * (self.worlds // popsize + 1)

    method = "CMA-ES"

    def __call__(self, estimate, pushes):
        centre, step = self.start(estimate)
        loss = self.objective(estimate, pushes)
        if self.polish:
            unit, spread = self.polished(centre, step, loss, pushes)
            how = (f"{self.method} + start & local refinement on {len(pushes.force_xy)} pushes; "
                   "std is the refinement's final step, not a tested uncertainty")
        else:
            es = self.cma(centre, step)
            while not es.stop():
                units = es.ask()
                es.tell(units, self.score(units, loss, pushes).tolist())
            self.worlds_used = es.result.evaluations
            unit, spread = es.result.xbest, np.asarray(es.result.stds)
            how = (f"{self.method} on {len(pushes.force_xy)} pushes; std is the search's final "
                   "spread, not a tested uncertainty")
        best = self.to_params(unit)
        # How widely the search still spread when it stopped. Not a tested uncertainty.
        spread = spread * self.span * [best["friction"], best["mass"], 1, 1]
        return replace(estimate, params={**estimate.params, **{
            n: ParamEstimate(best[n], float(s), UNITS[n], "calibration", note=how)
            for n, s in zip(NAMES, spread)}})

    def polished(self, centre, step, loss, pushes):
        """The C8 fix: (best position, final spread), spending exactly `budget()`
        worlds, the same as the plain search.

        1. Score the start (the estimate's means): 1 world.
        2. CMA-ES as before, in whole generations, with (1 - polish_share) of
           the rest.
        3. Pattern search with what is left: each round is one batch of 8
           worlds, a step forward & back along each axis of CMA-ES's final
           search cloud (its covariance's eigenvectors, as long as 1 std), so
           correlated numbers (mass & friction) move together. If a point
           beats the best, move there; if not, halve the steps. The last round
           takes only as many points as the budget has left.
        The answer is the best point scored in any of the three, start included.
        """
        total, used = self.budget(), 1
        best_unit, best_loss = centre, float(self.score([centre], loss, pushes)[0])
        es = self.cma(centre, step)
        cma_worlds = es.popsize * int((total - 1) * (1 - self.polish_share) // es.popsize)
        while used + es.popsize <= 1 + cma_worlds and not es.stop():
            units = es.ask()
            losses = self.score(units, loss, pushes)
            es.tell(units, losses.tolist())
            used += len(units)
            if losses.min() < best_loss:
                best_unit, best_loss = np.asarray(units[losses.argmin()]), float(losses.min())
        self.cma_worlds = used - 1
        # CMA-ES's final cloud in search-range units: sigma^2 * S C S, where S is
        # the per-number scaling set by CMA_stds (recovered from result.stds).
        c = np.asarray(es.sm.C)
        scale = np.asarray(es.result.stds) / (es.sigma * np.sqrt(np.diag(c)))
        vals, vecs = np.linalg.eigh(es.sigma ** 2 * c * np.outer(scale, scale))
        order = np.argsort(vals)[::-1]
        axes = (vecs * np.sqrt(np.maximum(vals, 0)))[:, order].T  # rows: one step per axis
        while used < total:
            moves = [sign * a for a in axes for sign in (1, -1)][:total - used]
            units = np.clip(best_unit + np.array(moves), 0, 1)
            losses = self.score(units, loss, pushes)
            used += len(units)
            if losses.min() < best_loss:
                best_unit, best_loss = units[losses.argmin()], float(losses.min())
            else:
                axes = axes / 2
        self.worlds_used, self.best_loss = used, best_loss
        return np.asarray(best_unit), np.sqrt((axes ** 2).sum(axis=0))


class MapCalibrator(CmaCalibrator):
    """calibrate(estimate, pushes) -> estimate, by maximum a posteriori (C7).

    The same CMA-ES search, start & budget as `CmaCalibrator`, but it minimizes
    the negative log posterior instead of the plain mismatch:

        path_nll(recording | params)  +  0.5 * sum(((params - prior mean) / prior std)^2)

    The prior is the starting estimate itself: Gaussian in log space for
    friction & mass (as `start` converts them) & in meters for com_x & com_y.
    There is no weighting constant: how much the data counts against the prior
    follows from the camera noise & the estimate's stds alone. A confident
    estimate is held close unless many frames disagree with it; a vague one
    lets the data decide.

    Missing or odd stds: every std is floored at STD_FLOOR of the search range,
    so a std of 0 ("known exactly") pins the parameter in practice without dividing
    by 0. A parameter that is missing, or whose std is not a finite number,
    gets no prior term (no information) & starts mid-range.

    The returned std is still the search's final spread, as for CmaCalibrator:
    not a posterior std, & not tested.
    """

    method = "MAP by CMA-ES"

    def prior(self, estimate):
        """(mean, std) of the prior in search coordinates; std NaN = no prior."""
        mean, std = search_coordinates(*mean_std(estimate))
        known = np.isfinite(mean) & np.isfinite(std)
        return mean, np.where(known, np.maximum(np.nan_to_num(std), STD_FLOOR * self.span), np.nan)

    def prior_nll(self, units, prior):
        """0.5 * sum of squared z-scores against the prior, [worlds]."""
        mean, std = prior
        z = (self.low + np.atleast_2d(units) * self.span - mean) / std
        return 0.5 * np.nansum(z ** 2, axis=1)

    def objective(self, estimate, pushes):
        prior = self.prior(estimate)
        return lambda units, paths: path_nll(paths, pushes.seen) + self.prior_nll(units, prior)
