"""C11: plan & calibrate from the middle of a lognormal estimate, not its mean.

What it is. Part B writes a mass as the mean & std of a lognormal (see
`physest.estimator.estimate.lognormal_mean_std`). For a wide spread the mean
sits far above the median, exp(mu): the bowl's 385 g median is written as a
967 g mean. The planner & the calibrators used `.mean` as "the number", so they
started from a value the estimator itself calls unlikely.

Why it exists. `centred_on_median` re-writes an estimate so that every place
that reads `.mean` (test-push sizing, CMA-ES's start, the editor's start, the
planning world) gets the median instead, while `calibrate.search_coordinates`,
which reads (mean, std) as a lognormal, gets the same log-scale center & spread
as before except that the center is now ln(median). The search's step sizes
are unchanged.

What it connects to. `real_objects.starting_estimate` applies it to Part B's
estimate only; the truth (std 0) & the C3 defaults are never passed through it.
The shared estimate format & `ParamEstimate` are not changed.
"""

import math
from dataclasses import replace

from estimates import ObjectEstimate

# What the calibrators' search treats as log scale (calibrate.search_coordinates).
LOG_NORMAL = ("mass", "friction")


def lognormal_median(mean, std):
    """exp(mu) of the lognormal with this mean & std: mu = ln(mean) - s2 / 2,
    s2 = ln(1 + (std / mean)^2). A zero std (or a non-positive mean) is
    returned unchanged, so exact values stay bit-for-bit what they were."""
    if not (mean > 0 and std > 0):
        return mean
    s2 = math.log1p((std / mean) ** 2)
    return math.exp(math.log(mean) - s2 / 2)


def centred_on_median(estimate, names=LOG_NORMAL):
    """A copy of `estimate` whose mass & friction read as their median.

    mean becomes the median; std is scaled by the same factor, so the log-scale
    spread sqrt(ln(1 + (std / mean)^2)) is exactly what it was. Parameters with
    std 0 are untouched.
    """
    params = dict(estimate.params)
    for name in names:
        p = params.get(name)
        if p is None or not (p.mean > 0 and p.std > 0):
            continue
        median = lognormal_median(p.mean, p.std)
        params[name] = replace(p, mean=median, std=p.std * median / p.mean,
                               note=f"median of the lognormal (was mean {p.mean:.4g}); "
                                    + (p.note or ""))
    return replace(estimate, params=params)
