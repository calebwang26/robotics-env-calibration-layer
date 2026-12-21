"""Choosing test pushes & a tested uncertainty for the payoff world (tracker item C16).

Two options for the calibrators of `payoff/calibrate.py` & `payoff/editor.py`,
both built on one small piece of machinery, a BELIEF: weighted parameter sets
that say how plausible each (friction, mass, center of mass) still is. It starts
from the estimate's own mean & std (lognormal for friction & mass) & is updated
only with recorded pushes. The truth is never an input to anything here.

    choose_pushes   the idea of A8 (`payoff/bench_a8.py`, on MIT Push's real
                    pushes) in this force-driven world. Draw candidate pushes,
                    simulate each in the worlds still plausible, make the one
                    that should leave the least doubt, watch, update, repeat.
    tested_std      replaces a calibrated estimate's stds, which so far were the
                    search's leftover spread, with the belief's spread around the
                    calibrator's answer. The means are left alone.

How a benchmark row switches them on: use `Row` & the two functions below it
(`recorded_pushes`, `make_calibrator`) in place of real_objects' own. With every
option off they return exactly what real_objects' return.

    Row("Part B + 2 chosen pushes, editor", "part_b", 2, editor=path,
        choose=True, keep_start=True, tested=True)

How a world is scored against a recording. The camera's noise alone would make 25
frames per push look like 25 independent proofs, & the simulator's contact
timing is rough on top. So the misfit in camera stds is divided by TEMPER, & each
frame's error std is widened by MODEL_SHARE of how far the box had moved. Both
were set on development draws (docs/c16_rules.md): the pair for the tested std
by a coverage rule, the pair used while choosing pushes by one look.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from payoff import real_objects as ro
from payoff.calibrate import (NAMES, NOISE_XY, NOISE_YAW, OBSERVE_EVERY, STD_FLOOR,
                              CmaCalibrator, Pushes, box_paths, footprint, mean_std, observe,
                              plan_pushes, search_coordinates, start_state)
from payoff.env import BOX_QUAT, BOX_XY, LOST_DISTANCE, yaw_of
from payoff.planner import wrap_angle

GUESS_WIDEN = 3.0     # see `tested_belief`
GUESS_FLOOR = 0.1     # ... at least this many prior stds
TEMPER, MODEL_SHARE = 30.0, 0.1              # while choosing pushes: forgiving, so that 32
                                             # worlds are enough to carry the belief along
TESTED_TEMPER, TESTED_SHARE = 3.0, 0.03      # for the tested std: picked by a rule
CANDIDATES = 12       # pushes considered each time
PARTICLES = 32        # plausible worlds each candidate is simulated in
UPDATE = (32, 3)      # worlds per round & rounds of an update between pushes
FINAL = (32, 5)       # the same for the reported uncertainty
MIN_ESS = 8           # the belief never rests on fewer effective worlds than this
MAX_TILT = math.radians(20)   # a box leaning more than this counts as tipping
MAX_RISK = 0.05       # the largest accepted chance of tipping or leaving the view
WIDEN = 1.2           # each round draws from the last fit, this much wider
WIDE_SHARE = 0.1      # of each round's draws come from the belief before the push


# --- the belief ------------------------------------------------------------------

@dataclass(frozen=True)
class Belief:
    """Weighted parameter sets. z [n, 4] are in prior stds away from the prior
    mean, in search coordinates (log friction, log mass, com_x & com_y in m)."""

    mean: np.ndarray    # the prior's, in search coordinates
    std: np.ndarray
    centre: np.ndarray  # mean & covariance of z, all that is carried to the next push
    cov: np.ndarray
    z: np.ndarray | None = None
    weight: np.ndarray | None = None
    power: float = 1.0  # < 1: the recording had to be counted this much less (see `updated`)
    worlds: int = 0     # simulated so far

    def coordinates(self, z):
        return self.mean + np.asarray(z) * self.std

    def params(self, z):
        v = self.coordinates(z)
        return dict(zip(NAMES, (math.exp(v[0]), math.exp(v[1]), float(v[2]), float(v[3]))))

    def draw(self, rng, n, low, high):
        """n equally likely parameter sets, inside the search range."""
        z = rng.multivariate_normal(self.centre, self.cov, n, method="cholesky")
        return np.clip(z, low, high)


def limits(sim, belief):
    """The calibrators' search range in the belief's units, a hair inside its
    edges so that rounding never puts a center of mass outside the builder's limit."""
    box = CmaCalibrator(sim, 0)
    low, high = box.low + 1e-4 * box.span, box.low + (1 - 1e-4) * box.span
    return (low - belief.mean) / belief.std, (high - belief.mean) / belief.std


def prior_belief(sim, estimate):
    """The estimate as a belief. A missing number starts mid-range & nearly
    unknown; a std of 0 becomes STD_FLOOR of the range, as in MapCalibrator."""
    box = CmaCalibrator(sim, 0)
    mean, std = search_coordinates(*mean_std(estimate))
    mean = np.where(np.isfinite(mean), mean, box.low + box.span / 2)
    std = np.where(np.isfinite(std), np.maximum(np.nan_to_num(std), STD_FLOOR * box.span), box.span / 2)
    return Belief(mean, std, np.zeros(4), np.eye(4))


def error_std(paths, size, share):
    """Std of each frame's x, y & yaw error [..., 3]: the camera's noise & the
    simulator's own error, `share` of the distance moved so far (for the angle:
    that distance over half the footprint)."""
    moved = share * np.linalg.norm(np.nan_to_num(paths[..., :2] - paths[..., :1, :2]), axis=-1)
    return np.stack([np.hypot(NOISE_XY, moved), np.hypot(NOISE_XY, moved),
                     np.hypot(NOISE_YAW, moved / (footprint(size) / 2))], axis=-1)


def misfit(paths, seen, size, temper=None, share=None):
    """Negative log likelihood of the recording in each world, [worlds]. As
    `calibrate.path_nll` (unseen frames add nothing, a wild frame counts as
    LOST_DISTANCE off), which is what temper 1 & share 0 give."""
    temper = TEMPER if temper is None else temper
    std = error_std(seen, size, MODEL_SHARE if share is None else share)
    diff = paths - seen
    diff[..., 2] = wrap_angle(diff[..., 2])
    with np.errstate(invalid="ignore", over="ignore"):
        chi2 = ((diff / std) ** 2).sum(axis=-1)
    worst = (LOST_DISTANCE / std[..., 0]) ** 2
    chi2 = np.minimum(np.where(np.isfinite(chi2), chi2, worst), worst)
    return 0.5 * chi2[:, np.isfinite(seen[..., 0])].sum(axis=1) / temper


def _log_normal(z, centre, cov):
    factor = np.linalg.cholesky(cov)
    d = np.linalg.solve(factor, (z - centre).T)
    return -0.5 * (d ** 2).sum(axis=0) - np.log(np.diag(factor)).sum()


def _normalized(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def _tempered(log_ratio, loss, min_ess):
    """(weights, power): the weights exp(log_ratio - power * loss), with the
    largest power up to 1 that leaves `min_ess` effective worlds."""
    def weights(power):
        return _normalized(log_ratio - power * (loss - loss.min()))
    if 1 / (weights(1.0) ** 2).sum() >= min_ess:
        return weights(1.0), 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        mid = (low + high) / 2 if low else high / 10  # the right power can be tiny
        if 1 / (weights(mid) ** 2).sum() >= min_ess:
            low = mid
        else:
            high = mid
        if low and high / low < 1.01:
            break
    return weights(low), low


def updated(sim, belief, pushes, rng, budget=UPDATE, temper=None, share=None, guess=None):
    """The belief after seeing `pushes`, by adaptive importance sampling.

    Each round draws worlds from a Gaussian (the first: the belief before the
    push), simulates the pushes in them, & weighs EVERY world tried so far by
    prior x likelihood / how often it would be drawn. The next round's Gaussian is
    fitted to those weights. guess: (centre, covariance) of a better place to draw
    the first round from, e.g. a calibrator's answer; it only steers where worlds
    are tried & is divided out again by the weights. If the recording leaves fewer than MIN_ESS effective
    worlds it is counted less (`power` < 1) until enough remain: the belief then
    stays too wide rather than collapsing onto one lucky world.
    """
    n, rounds = budget
    low, high = limits(sim, belief)
    before = (belief.centre, belief.cov)
    fits, zs, losses = [guess or before], [], []
    for r in range(rounds):
        centre, cov = fits[-1]
        z = rng.multivariate_normal(centre, cov, n, method="cholesky")
        if r or guess:
            wide = max(1, round(WIDE_SHARE * n))
            z[:wide] = rng.multivariate_normal(*before, wide, method="cholesky")
        z = np.clip(z, low, high)
        models = [sim.model_with(belief.params(v)) for v in z]
        zs.append(z)
        losses.append(misfit(box_paths(sim, models, pushes), pushes.seen, sim.size, temper, share))
        all_z, loss = np.concatenate(zs), np.concatenate(losses)
        prior = _log_normal(all_z, *before)
        # How often each world would be drawn, over all rounds so far.
        drawn = [np.logaddexp(math.log(1 - WIDE_SHARE) + _log_normal(all_z, *f),
                              math.log(WIDE_SHARE) + prior) for f in fits]
        ratio = prior - np.logaddexp.reduce(drawn, axis=0)
        weight, power = _tempered(ratio, loss, MIN_ESS)
        centre = weight @ all_z
        cov = (weight[:, None] * (all_z - centre)).T @ (all_z - centre) + 1e-6 * np.eye(4)
        fits.append((centre, WIDEN ** 2 * cov))
    return replace(belief, centre=centre, cov=cov, z=all_z, weight=weight, power=power,
                   worlds=belief.worlds + n * rounds)


# --- choosing pushes ---------------------------------------------------------------

def outlook(sim, models, pushes, max_tilt=None):
    """Simulate every push in every world: (paths [worlds, pushes, frames, 3],
    unsafe [worlds, pushes]). Unsafe: the box leans more than max_tilt (default
    MAX_TILT; math.inf allows any, for objects that roll), leaves the camera's
    view, or the simulation blows up."""
    max_tilt = MAX_TILT if max_tilt is None else max_tilt
    # From half a turn on, no lean is too much.
    most = math.sin(max_tilt / 2) if max_tilt < math.pi else math.inf
    w, k = len(models), len(pushes.force_xy)
    start = start_state(sim)
    states = sim.push([m for m in models for _ in range(k)], np.tile(start, (w * k, 1)),
                      np.tile(pushes.pusher_xy, (w, 1)), np.tile(pushes.force_xy, (w, 1)),
                      whole_path=True)
    xy, quat = states[..., BOX_XY], states[..., BOX_QUAT]
    # Lean = how far the turn since the start is from a turn about the vertical.
    w0, x0, y0, z0 = start[BOX_QUAT]
    a, b, c, d = np.moveaxis(quat, -1, 0)
    lean_x = -a * x0 + b * w0 - c * z0 + d * y0
    lean_y = -a * y0 + b * z0 + c * w0 - d * x0
    with np.errstate(invalid="ignore"):
        fine = ((np.hypot(lean_x, lean_y) < most)
                & (np.linalg.norm(xy, axis=-1) < LOST_DISTANCE)).all(axis=1)
    pose = np.concatenate([xy, yaw_of(quat)[..., None]], axis=-1)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    return pose.reshape(w, k, -1, 3), ~fine.reshape(w, k)


def doubt_left(z, paths, cov, size, temper=None, share=None):
    """How much doubt each push should leave, [pushes]: the summed variance of the
    four numbers, in units of the prior's, after seeing it.

    z [n, 4] equally likely worlds, paths [n, pushes, frames, 3] what each would
    show, cov the belief's covariance. The outcomes are fitted by a straight line in
    the four numbers; the slope against the error std says how much a recording
    would teach (a Gaussian update). What the line misses counts as extra noise.
    A8 compares worlds pair by pair instead; here every pair of 32 worlds is told
    apart by almost any push, so that score cannot rank them.
    """
    temper = TEMPER if temper is None else temper
    out = []
    x = z - z.mean(axis=0)
    for k in range(paths.shape[1]):
        p = np.nan_to_num(paths[:, k], nan=LOST_DISTANCE, posinf=LOST_DISTANCE, neginf=-LOST_DISTANCE)
        p = np.concatenate([np.clip(p[..., :2], -LOST_DISTANCE, LOST_DISTANCE),
                            np.unwrap(p[..., 2], axis=1)[..., None]], axis=-1)
        std = np.sqrt((error_std(p, size, MODEL_SHARE if share is None else share) ** 2).mean(axis=0))
        y = ((p - p.mean(axis=0)) / std).reshape(len(z), -1)
        slope = np.linalg.solve(x.T @ x + 1e-6 * np.eye(4), x.T @ y)     # [4, frames * 3]
        rest = ((y - x @ slope) ** 2).sum(axis=0) / max(len(z) - 5, 1)
        teaches = (slope / (temper + rest)) @ slope.T
        out.append(np.trace(np.linalg.inv(np.linalg.inv(cov) + teaches)))
    return np.array(out)


def candidate_pushes(sim, belief, estimate, rng, n=CANDIDATES):
    """n pushes as `plan_pushes` makes them, each sized to another plausible
    weight & friction, so that weak & strong ones are on offer while the mass is in doubt."""
    made = []
    for z in belief.draw(rng, n, *limits(sim, belief)):
        p = belief.params(z)
        sized = replace(estimate, params={**estimate.params, **{
            name: replace(estimate.params[name], mean=p[name]) for name in ("friction", "mass")}})
        made.append(plan_pushes(sim, sized, 1, rng))
    return joined(made)


def joined(pushes):
    seen = None if pushes[0].seen is None else np.concatenate([p.seen for p in pushes])
    return Pushes(np.concatenate([p.pusher_xy for p in pushes]),
                  np.concatenate([p.force_xy for p in pushes]), seen)


@dataclass(frozen=True)
class Chosen:
    pushes: Pushes        # with recordings
    worlds: tuple         # simulated runs of one push in one world, up to each push
    risk: tuple           # believed chance that each chosen push was unsafe


def choose_pushes(sim, estimate, n, act, rng, score=True, temper=None, share=None, max_tilt=None):
    """Choose, make & learn from n pushes, one at a time.

    act(push, k) -> the push with its recording (`Pushes.seen`): the real world, the only
    thing asked about it. The first k of n pushes do not depend on n. score=False
    takes a random safe candidate instead: the control that separates "sized to
    what has been learned" from "chosen". max_tilt: see `outlook`.
    """
    belief, made, used, worlds, risks = prior_belief(sim, estimate), [], 0, [], []
    for k in range(n):
        offered = candidate_pushes(sim, belief, estimate, rng)
        z = belief.draw(rng, PARTICLES, *limits(sim, belief))
        paths, unsafe = outlook(sim, [sim.model_with(belief.params(v)) for v in z], offered, max_tilt)
        used += PARTICLES * len(offered.force_xy)
        risk = unsafe.mean(axis=0)
        safe = np.flatnonzero(risk <= max(MAX_RISK, risk.min()))
        if score:
            left = doubt_left(z, paths[:, safe], belief.cov, sim.size, temper, share)
            best = safe[int(np.argmin(left))]
        else:
            best = safe[int(rng.integers(len(safe)))]
        push = act(Pushes(offered.pusher_xy[[best]], offered.force_xy[[best]]), k)
        made.append(push)
        risks.append(float(risk[best]))
        worlds.append(used)
        if k + 1 < n:
            belief = updated(sim, belief, push, rng, temper=temper, share=share)
            used += UPDATE[0] * UPDATE[1]
    return Chosen(joined(made), tuple(worlds), tuple(risks))


# --- the tested uncertainty -----------------------------------------------------------

def with_std(calibrated, belief, note):
    """`calibrated` with its stds replaced: the root mean square distance of the
    belief's worlds from the calibrator's answer, so an answer away from the
    belief's middle is charged for it. Friction & mass get the std of the lognormal
    with that log spread, which is how `search_coordinates` reads them back."""
    at = search_coordinates(*mean_std(calibrated))[0]
    spread = np.sqrt(belief.weight @ (belief.coordinates(belief.z) - at) ** 2)
    params = dict(calibrated.params)
    for i, name in enumerate(NAMES):
        p = params[name]
        std = p.mean * math.sqrt(math.expm1(min(spread[i], 5.0) ** 2)) if i < 2 else spread[i]
        params[name] = replace(p, std=float(std), note=note)
    return replace(calibrated, params=params)


def tested_belief(sim, estimate, calibrated, pushes, rng, temper=TESTED_TEMPER,
                  share=TESTED_SHARE):
    """The belief after all the pushes, starting from `estimate` as its prior.
    Worlds are first tried around the calibrator's answer, GUESS_WIDEN times
    wider than its own std, so that a sharp answer is not lost between 32 worlds
    spread over the whole prior."""
    prior = prior_belief(sim, estimate)
    mean, std = search_coordinates(*mean_std(calibrated))
    std = np.maximum(GUESS_WIDEN * np.nan_to_num(std) / prior.std, GUESS_FLOOR)
    guess = ((mean - prior.mean) / prior.std, np.diag(np.minimum(std, 1.0) ** 2))
    return updated(sim, prior, pushes, rng, FINAL, temper, share, guess)


class TestedStd:
    """Wraps any calibrator: same means, stds from the belief after all the
    pushes. Costs FINAL's worlds on top, each through every push."""

    __test__ = False  # not a pytest class, despite its name

    def __init__(self, sim, calibrator, seed=0):
        self.sim, self.calibrator, self.seed = sim, calibrator, seed
        self.worlds_used, self.belief = 0, None

    def __call__(self, estimate, pushes):
        calibrated = self.calibrator(estimate, pushes)
        self.belief = tested_belief(self.sim, estimate, calibrated, pushes,
                                    np.random.default_rng([self.seed, 6]))
        self.worlds_used = self.calibrator.worlds_used + self.belief.worlds
        note = (f"{calibrated.params['mass'].note.split('; std')[0]}; std from {self.belief.worlds} "
                "weighted worlds, coverage tested in C16")
        return with_std(calibrated, self.belief, note)


# --- switches for a benchmark row ---------------------------------------------------------

@dataclass(frozen=True)
class Row(ro.Row):
    """real_objects.Row with C16's options, all off by default.
    choose: pick the test pushes as they go; keep_start: the editor may answer
    with its starting estimate; tested: stds from the belief."""

    choose: bool = False
    keep_start: bool = False
    tested: bool = False


def make_calibrator(sim, row, seed):
    calibrate = ro.make_calibrator(sim, row, seed)
    if getattr(row, "keep_start", False):
        calibrate.keep_start = True  # read by EditorCalibrator only
    return TestedStd(sim, calibrate, seed) if getattr(row, "tested", False) else calibrate


def recorded_pushes(sim, real, estimate, seed, n, choose=False, real_sim=None):
    """real_objects.recorded_pushes, or with choose=True the chosen ones. The
    choice & its camera noise have random streams of their own (one per push).
    real_sim: the simulator holding the "real" world, if it is another one."""
    if not choose:
        return ro.recorded_pushes(sim, real, estimate, seed, n)
    return choose_pushes(sim, estimate, n, camera(real_sim or sim, real, seed),
                         np.random.default_rng([seed, 5])).pushes


def camera(sim, real, seed):
    """act(push, k) for `choose_pushes`: make the push in the real world & record it."""
    return lambda push, k: observe(sim, real, push, np.random.default_rng([seed, 4, k]))
