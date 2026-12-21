"""Masses as lognormals: reading & writing them.

A mass error is a factor ("off by 30%"), not a number of grams, so the
project treats a mass as a lognormal: ln(mass) is a bell curve with centre mu
& width sigma. The shared format stores that curve's MEAN & std in kg
(`physest.estimator.estimate.lognormal_mean_std`), & a reader gets the middle
back with `payoff.median.lognormal_median`. The mean sits above the median by
the factor sqrt(1 + r^2), r = std / mean, so "the page lists 0.86 kg" must be
stored as mean = 0.86 * sqrt(1 + r^2), or every reader sees a lighter object.

`median_and_spread` & `with_median` are the two directions of that rule for the
search layer: to_estimate.py & pipeline.py do their arithmetic on the median
(the listed weight) & a spread in kg, & only then write mean & std.
"""

import dataclasses
import math

from estimates.format import ParamEstimate
from physest.estimator.estimate import lognormal_mean_std


def log_parts(mass):
    """(mu, sigma) of the lognormal with this estimate's mean & std."""
    sigma2 = math.log1p((mass.std / mass.mean) ** 2)
    return math.log(mass.mean) - sigma2 / 2, math.sqrt(sigma2)


def median_and_spread(mass):
    """(median, spread) in kg: the inverse of `mean_and_std`."""
    median = math.exp(log_parts(mass)[0])
    return median, median * mass.std / mass.mean


def mean_and_std(median, spread):
    """(mean, std) of the lognormal with this median, where `spread` / `median`
    is its relative std: mean = median * sqrt(1 + r^2), std = r * mean."""
    return lognormal_mean_std(math.log(median), math.sqrt(math.log1p((spread / median) ** 2)))


def with_median(mass, median, spread, **changes) -> ParamEstimate:
    """A copy of `mass` with this median & spread (& any other field changed)."""
    mean, std = mean_and_std(median, spread)
    return dataclasses.replace(mass, mean=mean, std=std, **changes)


def from_log(mass, mu, sigma, **changes) -> ParamEstimate:
    """A copy of `mass` with this (mu, sigma) (& any other field changed)."""
    mean, std = lognormal_mean_std(mu, sigma)
    return dataclasses.replace(mass, mean=mean, std=std, **changes)


def add_note(mass, text):
    """The estimate's note with one more remark at the end."""
    return "; ".join(n for n in (mass.note, text) if n)
