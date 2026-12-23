"""Calibration that keeps learning: staged test pushes & learning from task pushes (tracker C25).

Today all test pushes are sized from the starting guess, fitted once, & never revisited. A guess
that is far too light makes every push too weak to move the object, & then any heavy
object explains the films. Two switches, both off by default (payoff/calibrate.py & the
benchmarks do not import this file, so nothing of theirs changes):

    stages   push, fit, size the next pushes from the fit, push again: (1, 1, 3) is five
             pushes with two fits in between (`calibrate_in_stages`)
    learn    after each task push the object is looked at anyway: its film joins the
             test pushes' films, the fit is repeated from the last answer with all films,
             & the next push is planned with the new numbers (`land`)

& one for the fit itself (`FilmCalibrator`): `loss` "path" is CmaCalibrator's mean squared distance,
"noise" weighs each frame by the camera's noise & 10% model error (payoff/posterior.py, C22) &
"prior" adds how sure the first guess was.

Where the ideas come from: re-estimating mass & friction during the task from recent pushes,
starting at the previous estimate, is Adaptive-MHE (arXiv 2609.17832); refitting after each push is
in UNO Push (arXiv 2403.13274) & in online learning for planar pushing (arXiv 1910.08181); that
the exploring motion should suit what is known so far is ASID's subject (arXiv 2404.12308). None
of them is reproduced here: this is our own CMA-ES fit, repeated. Choosing the most informative
push is C16's (payoff/active.py) & is not redone.

Everything here gets only what a robot has: its own commands, films (noisy) & the look at
the resting object that the benchmark's closed loop has always had (`sim.seen`).
"""

from dataclasses import dataclass

import numpy as np

from payoff import active
from payoff.calibrate import (LOST_DISTANCE, NOISE_XY, OBSERVE_EVERY, CmaCalibrator, MapCalibrator,
                              Pushes, path_residuals, plan_pushes, start_state)
from payoff.env import BOX_QUAT, BOX_XY, yaw_of
from payoff.posterior import MODEL_SHARE, WIDEN, film_nll


@dataclass(frozen=True)
class Films(Pushes):
    """Pushes that need not start at the same place. start [k, N_STATE]: the state the robot
    believes each push started from (`sim.seen` of the resting object)."""
    start: np.ndarray | None = None


def films(sim, pushes, start=None):
    """Pushes -> Films. start: one state for all of them; None = where the simulator's test
    pushes start (`calibrate.start_state`)."""
    start = start_state(sim) if start is None else start
    return Films(pushes.pusher_xy, pushes.force_xy, pushes.seen, np.tile(start, (len(pushes.force_xy), 1)))


def join(*parts):
    """Several Films as one."""
    return Films(*(np.concatenate([getattr(p, n) for p in parts]) for n in ("pusher_xy", "force_xy", "seen", "start")))


def film_paths(sim, models, pushes):
    """`calibrate.box_paths` with each push starting where it did: [worlds, pushes, frames, 3]."""
    w, k = len(models), len(pushes.force_xy)
    path = sim.push([m for m in models for _ in range(k)], np.tile(pushes.start, (w, 1)),
                    np.tile(pushes.pusher_xy, (w, 1)), np.tile(pushes.force_xy, (w, 1)),
                    whole_path=True)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
    return np.concatenate([path[..., BOX_XY], yaw_of(path[..., BOX_QUAT])[..., None]], -1).reshape(w, k, -1, 3)


class FilmCalibrator(MapCalibrator):
    """CmaCalibrator on Films, with a choice of loss. With loss "path" & all pushes starting at
    the simulator's start it gives CmaCalibrator's answer to the last bit.

    "prior" is "noise" with C22's WIDEN (misfits count as if all error stds were 3 times larger)
    plus `guess`, the estimate held before any push, as a bell-shaped prior (MapCalibrator's
    `prior_nll`): where the films cannot tell, the answer stays near the guess. It is always the
    first guess, never a later fit, because the films behind that fit are scored again."""

    method = "CMA-ES"

    def __init__(self, sim, worlds, seed=0, loss="path", guess=None, **settings):
        super().__init__(sim, worlds, seed, **settings)
        assert loss in ("path", "noise") or (loss == "prior" and guess is not None)
        self.loss, self.guess = loss, guess

    def paths(self, units, pushes):
        return film_paths(self.sim, [self.sim.model_with(self.to_params(u)) for u in units], pushes)

    def objective(self, estimate, pushes):
        if self.loss == "path":
            return CmaCalibrator.objective(self, estimate, pushes)
        if self.loss == "prior":
            prior = self.prior(self.guess)
            return lambda units, paths: (film_nll(paths, pushes.seen, self.sim.size) / WIDEN ** 2
                                         + self.prior_nll(units, prior))
        return lambda units, paths: film_nll(paths, pushes.seen, self.sim.size)

    def residuals(self, estimate, pushes):
        """For the local refinement (`polish`): their sum of squares is the objective, up to caps."""
        if self.loss == "path":
            return CmaCalibrator.residuals(self, estimate, pushes)
        weight, cap = 1 / active.error_std(pushes.seen, self.sim.size, MODEL_SHARE), LOST_DISTANCE / NOISE_XY
        if self.loss == "noise":
            return lambda units, paths: path_residuals(paths, pushes.seen, weight, cap) / np.sqrt(2)
        mean, std = self.prior(self.guess)
        known = np.isfinite(std)

        def resid(units, paths):
            z = ((self.low + np.atleast_2d(units) * self.span - mean) / std)[:, known]
            return np.concatenate([path_residuals(paths, pushes.seen, weight, cap) / WIDEN, z], axis=1) / np.sqrt(2)
        return resid


def next_pushes(sim, estimate, first, n, seed):
    """Test pushes number `first` to `first` + n - 1, sized from `estimate`. Direction, offset &
    drive are those Benchmark v2 draws for that number: only the size of the force differs."""
    chosen = [plan_pushes(sim, estimate, 1, np.random.default_rng([seed, 3, k])) for k in range(first, first + n)]
    return Pushes(np.concatenate([p.pusher_xy for p in chosen]), np.concatenate([p.force_xy for p in chosen]))


def calibrate_in_stages(sim, estimate, stages, worlds, act, seed, loss="path", polish=False):
    """stages (pushes per stage) & worlds (per fit), one each. act(pushes, first) makes them in
    reality & returns them with their films. Each fit uses all films so far & starts at the
    last answer. Returns (estimate, Films); one stage is today's calibration."""
    assert len(stages) == len(worlds)
    done, guess = None, estimate
    for n, w in zip(stages, worlds):
        first = 0 if done is None else len(done.force_xy)
        new = films(sim, act(next_pushes(sim, estimate, first, n, seed), first))
        done = new if done is None else join(done, new)
        estimate = FilmCalibrator(sim, w, seed, loss, guess, polish=polish)(estimate, done)
    return estimate, done


def spent(stages, worlds):
    """Simulated pushes of `calibrate_in_stages`, up to CMA-ES's rounding to whole generations."""
    return int(np.dot(np.cumsum(stages), worlds))


def keep_learning(sim, estimate, done, new, worlds, seed, loss="path", guess=None, polish=False):
    """One more fit after a task push: (estimate, all Films). `new` holds its film & start."""
    done = join(done, new)
    return FilmCalibrator(sim, worlds, seed, loss, guess, polish=polish)(estimate, done), done
