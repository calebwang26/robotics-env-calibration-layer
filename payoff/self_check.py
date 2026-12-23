"""Calibration that notices when it is probably wrong & only then pushes more (tracker item C26).

A few badly calibrated episodes hold most of the landing miss (C22 in RESULTS.md). This file asks
the robot's own data for a warning after the usual test pushes & fit:

    disagreement   |difference in log mass| + |in log friction| between the fit's best world & the
                   middle of the cloud of worlds that explain the films (payoff/posterior.py)
    width          how widely that cloud spreads, std of log mass + std of log friction

If the warning is above a threshold: a few more pushes, sized from the fit (the first ones were
sized from the starting guess), & one more fit on all films. `calibrate` does all of it. It is off
by default (threshold None: today's fit & nothing else), & no other file imports this one.

The two answers behind "disagreement" are not independent searches: the cloud is sampled around
the first CLOUD_FROM worlds of the same fit, on the same films. It compares two ways of reading
the same data, so it cannot see an error they share, such as a wrong robot.

Published relatives (opened for this item): "Poke and Strike" (arXiv 2509.00178) explores until an
ensemble's uncertainty about each property is below a threshold taken from successful simulated
trials; Zhu et al. (arXiv 1710.08893, abstract only) stop identifying a model once it is good enough
for the task. ASID (arXiv 2404.12308) makes one exploration episode & has no such check. Here the
signal comes from an ordinary fit, without training. Nothing of theirs is reproduced.

Nothing here is told the true numbers: the inputs are the starting guess, the commands, the films
& `act`, which makes pushes in the real world & returns them filmed.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from payoff import posterior as po
from payoff.active import joined
from payoff.calibrate import CmaCalibrator, Pushes, plan_pushes

WORLDS = 460       # per fit: C22's larger budget
CLOUD_FROM = 304   # the cloud starts from the fit's first worlds, as many as C22's fit had, so
                   # the signals are the ones studied on C22's episodes
EXTRA = 3          # more pushes after a warning
SIGNALS = ("disagreement", "width")


@dataclass(frozen=True)
class Checked:
    estimate: object        # the calibrated numbers
    pushes: Pushes          # all pushes they rest on, filmed
    warning: dict | None    # {signal: value}; None if the check was off
    extra: int = 0          # pushes made because of the warning


def log_distance(a, b):
    """|difference in log mass| + |in log friction| of two {"mass", "friction", ...}."""
    return sum(abs(math.log(a[n] / b[n])) for n in ("mass", "friction"))


def warnings(fit, best, pushes, seed):
    """{signal: value, higher = more likely wrong}. fit: a posterior.Recorder that has just fitted
    `pushes`; best: its answer. Costs the cloud's 160 worlds, each through every push."""
    cloud = po.plausible(fit.units[:CLOUD_FROM], fit.losses[:CLOUD_FROM], fit.scorer(pushes),
                         np.random.default_rng([seed, 7]))
    centre, cov = cloud.moments()
    std = np.sqrt(np.diag(cov)) * fit.span
    numbers = {n: best.params[n].mean for n in ("mass", "friction")}
    return {"disagreement": log_distance(numbers, fit.to_params(centre)), "width": float(std[0] + std[1])}


def reopened(first, best):
    """Where the second fit starts: the first fit's numbers, as unsure as the starting guess was
    (the same std on the log scale). The fit's own stds are its search's leftover spread, far too
    small to get out of a wrong answer."""
    params = dict(best.params)
    for n in ("mass", "friction", "com_x", "com_y"):
        scale = best.params[n].mean / first.params[n].mean if n in ("mass", "friction") else 1.0
        params[n] = replace(best.params[n], std=first.params[n].std * scale)
    return replace(best, params=params)


def push_more(sim, first, best, pushes, act, seed, worlds=WORLDS, extra=EXTRA):
    """(estimate, all pushes) after `extra` more pushes sized from `best` & a fit on all films."""
    new = act(plan_pushes(sim, best, extra, np.random.default_rng([seed, 11])))
    pushes = joined([pushes, new])
    return CmaCalibrator(sim, worlds, seed)(reopened(first, best), pushes), pushes


def calibrate(sim, estimate, pushes, act, seed, worlds=WORLDS, threshold=None, signal=SIGNALS[0], extra=EXTRA):
    """Fit the filmed `pushes`; if `signal` is above `threshold`, push more & fit again.
    act(pushes) -> the same pushes, made in the real world, with their films."""
    if threshold is None:
        return Checked(CmaCalibrator(sim, worlds, seed)(estimate, pushes), pushes, None)
    fit = po.Recorder(sim, worlds, seed)
    best = fit(estimate, pushes)
    warning = warnings(fit, best, pushes, seed)
    if not warning[signal] > threshold:
        return Checked(best, pushes, warning)
    better, everything = push_more(sim, estimate, best, pushes, act, seed, worlds, extra)
    return Checked(better, everything, warning, extra)
