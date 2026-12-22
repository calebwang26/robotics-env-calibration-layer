"""A small set of object numbers that all explain the test pushes (tracker item C22).

Calibration (payoff/calibrate.py) hands the planner ONE guess of mass, friction & center of
mass: the simulated world whose films looked most like the recorded ones. Other worlds explain
the films about as well, & they are not scattered at random: a heavier object with less
friction can move the same way. This file finds a set of such worlds, so that the planner
can look for pushes that work in all of them.

    Recorder        CMA-ES as before (same search, same answer) that also keeps every
                    candidate it simulated & how badly each explains the films
    plausible       candidates -> a weighted cloud of worlds, by importance sampling: try
                    worlds around the good ones, then weigh each by how well it
                    explains the films & by how rarely such a world was tried
    pick            cloud -> n equally likely worlds, their correlations kept
    independent     the control: the same values of each number, dealt out anew, so the
                    spread of each number is the same & the correlations are gone
    belief_over     worlds -> what payoff/planner.py plans with

Any sensor will do. `plausible` never sees a film: it takes a function `nll(units)` that gives
one negative log likelihood per simulated world. `film_nll` is the camera's; a sensor
that adds information adds its own term (C21's force reading).

Units: a world is a position in the calibrators' search range, [0, 1]^4 (log friction, log
mass, com_x, com_y; see CmaCalibrator.to_params). Every position counts as equally
likely before the pushes, which is also what CMA-ES assumes.

How wide. The camera's noise alone would call one world certain & all others impossible: the
planner's simulator is not exactly right, & a slightly wrong robot shifts every push the same
way, which no number of pushes reveals. Two corrections:
    MODEL_SHARE  each frame may also be off by 10% of how far the object had moved (C16's
                 value for choosing pushes, payoff/active.py; not tuned again)
    WIDEN        one factor on top, on the misfit in stds, tuned on development realities
                 so that the ranges hold the truth about as often as they say
                 (docs/c22_rules.md)
"""

from dataclasses import dataclass

import numpy as np

from payoff import active
from payoff.calibrate import CmaCalibrator
from payoff.planner import G, Belief

MODEL_SHARE = 0.1
WIDEN = 1.0
PER_ROUND, ROUNDS = 32, 5   # extra worlds simulated: 160, each through every push
MIN_ESS = 8                 # the cloud never rests on fewer effective worlds than this
START_WIDER = 2.0           # the first round is drawn this much wider than the good candidates
WIDER = 1.3                 # ... & the later ones than the cloud so far
FREEDOM = 5                 # draws have the longer tails of a t distribution
N_WORLDS = 8


# --- how badly a world explains the films -------------------------------------------------

def film_nll(paths, seen, size, share=MODEL_SHARE):
    """Negative log likelihood of the films in each world, [worlds], up to a constant: half the
    squared misfits, each in stds of the camera's noise & the simulator's own error (C16's
    `misfit`, not tempered). paths [worlds, pushes, frames, 3], seen [pushes, frames, 3], size
    the object's. It counts every frame as news of its own, which WIDEN has to make up for."""
    return active.misfit(paths, seen, size, temper=1.0, share=share)


# --- the fit, with its candidates kept --------------------------------------------------------

class Recorder(CmaCalibrator):
    """CmaCalibrator that remembers. After a call: `units` [n, 4] every world simulated &
    `losses` [n] its negative log likelihood. The search, its objective & its answer are
    CmaCalibrator's, to the last bit."""

    def __call__(self, estimate, pushes):
        self._units, self._losses = [], []
        out = super().__call__(estimate, pushes)
        self.units, self.losses = np.concatenate(self._units), np.concatenate(self._losses)
        return out

    def paths(self, units, pushes):
        paths = super().paths(units, pushes)
        self._units.append(np.atleast_2d(units))
        self._losses.append(film_nll(paths, pushes.seen, self.sim.size))
        return paths

    def scorer(self, pushes):
        """nll(units) for `plausible`: simulate the pushes in each world & compare."""
        return lambda units: film_nll(CmaCalibrator.paths(self, units, pushes), pushes.seen, self.sim.size)


# --- the sampler ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cloud:
    """Weighted worlds. units [n, 4], weight [n] (sums to 1)."""
    units: np.ndarray
    weight: np.ndarray
    worlds: int         # simulated for it, on top of the fit's candidates
    power: float = 1.0  # < 1: the films had to count this much less to leave MIN_ESS worlds

    @property
    def ess(self):
        """How many equally weighted worlds the cloud is worth."""
        return float(1 / (self.weight ** 2).sum())

    def moments(self):
        centre = self.weight @ self.units
        away = self.units - centre
        return centre, (self.weight[:, None] * away).T @ away

    def ranks(self, unit):
        """Share of the cloud below `unit` in each number, [4]: the true numbers' ranks are
        spread evenly over [0, 1] if the cloud is honest."""
        below = (self.units < unit) + 0.5 * (self.units == unit)
        return self.weight @ below


def _weights(log_w):
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


def _tempered(log_ratio, losses, least):
    """(weights exp(log_ratio - power * losses), power): the largest power up to 1 that
    leaves `least` effective worlds; if none does, the one that leaves most."""
    losses, best = losses - losses.min(), None
    for power in np.exp(-0.1 * np.arange(150)):
        weight = _weights(log_ratio - power * losses)
        ess = 1 / (weight ** 2).sum()
        if best is None or ess > best[0]:
            best = ess, weight, float(power)
        if ess >= least:
            break
    return best[1:]


def _draw(rng, n, centre, factor):
    """n draws of a t distribution inside [0, 1]^4 (those outside are drawn again)."""
    out = np.empty((0, 4))
    for _ in range(100):
        z = rng.standard_normal((4 * n, 4)) / np.sqrt(rng.chisquare(FREEDOM, (4 * n, 1)) / FREEDOM)
        u = centre + z @ factor.T
        out = np.concatenate([out, u[((u > 1e-4) & (u < 1 - 1e-4)).all(axis=1)]])
        if len(out) >= n:
            return out[:n]
    return np.concatenate([out, np.full((n - len(out), 4), np.clip(centre, 1e-4, 1 - 1e-4))])


def _log_density(u, centre, factor):
    z = np.linalg.solve(factor, (u - centre).T)
    return -0.5 * (FREEDOM + 4) * np.log1p((z ** 2).sum(axis=0) / FREEDOM) - np.log(np.diag(factor)).sum()


def _spread(units, weight, wider):
    """(centre, Cholesky factor of the covariance, `wider` times wider). The floor keeps a
    direction in which all worlds agree from closing completely."""
    centre = weight @ units
    away = units - centre
    cov = (weight[:, None] * away).T @ away + 1e-8 * np.eye(4)
    return centre, wider * np.linalg.cholesky(cov)


def plausible(units, losses, nll, rng, widen=None, per_round=PER_ROUND, rounds=ROUNDS):
    """The cloud of worlds that explain the recording.

    units, losses   worlds a fit has simulated already & their negative log likelihoods.
                    They only say where to look: a search visits good places far more often
                    than fair draws would, so they carry no weight in the cloud.
    nll             nll(units [n, 4]) -> [n], for the extra worlds: per_round x rounds.
    widen           misfits count as if all error stds were this many times larger (WIDEN).
                    For a bell-shaped cloud every number's spread grows by this factor."""
    widen = WIDEN if widen is None else widen
    units, losses = np.asarray(units, dtype=float), np.asarray(losses, dtype=float)

    good, _ = _tempered(np.zeros(len(units)), losses / widen ** 2, MIN_ESS)
    fits, tried, found = [_spread(units, good, START_WIDER)], np.empty((0, 4)), np.empty(0)
    for _ in range(rounds):
        new = _draw(rng, per_round, *fits[-1])
        tried, found = np.concatenate([tried, new]), np.concatenate([found, nll(new)])
        often = np.logaddexp.reduce([_log_density(tried, *f) for f in fits], axis=0)
        weight, power = _tempered(-often, found / widen ** 2, MIN_ESS)
        fits.append(_spread(tried, weight, WIDER))
    return Cloud(tried, weight, per_round * rounds, power)


def pick(cloud, n, rng):
    """n equally likely worlds from the cloud, [n, 4]. The worlds are lined up along the
    direction in which the cloud is longest (in stds of each number) & taken at even
    steps of weight, so a small set still covers the length of the cloud."""
    centre, cov = cloud.moments()
    std = np.sqrt(np.diag(cov)) + 1e-12
    along = np.linalg.eigh(cov / np.outer(std, std))[1][:, -1]
    order = np.argsort((cloud.units - centre) / std @ along, kind="stable")
    steps = (np.arange(n) + rng.uniform()) / n
    at = np.searchsorted(np.cumsum(cloud.weight[order]), steps)
    return cloud.units[order[np.minimum(at, len(order) - 1)]]


def independent(units, rng):
    """The same values of each number, dealt out to the worlds at random: every number keeps
    its spread exactly, but no longer goes along with the others."""
    return np.stack([rng.permutation(column) for column in np.asarray(units).T], axis=1)


# --- planning over it --------------------------------------------------------------------------------

def belief_over(sim, params, centre, worst=1.0):
    """The planner's belief: `params` a list of {"friction", "mass", "com_x", "com_y"}; a plan's
    cost is its average over them, or over the `worst` share of them for that plan. `centre`:
    the numbers forces are sized with & the object's place after the first push is
    predicted from. A single guess, [centre], is simulated once per plan, not twice."""
    reference = sim.model_with(centre)
    return Belief(reference, tuple(reference if p is centre else sim.model_with(p) for p in params), centre["mass"] * G,
                  centre["friction"], worst)
