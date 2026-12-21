"""Combine the mass from a product page with the mass guessed from the photo.

Why this exists: a search mass used to REPLACE the photo guess, but the page
is often about a similar product, not ours. Then neither number is right for
certain, & two imperfect opinions are better than one. `fuse` combines them;
pipeline.py calls it at the very end, with whatever fallback.py returns.

What is done depends on what the search mass is:

  near_match    a similar product's weight: averaged with the photo guess on
                the log scale, each weighted by 1 / variance.
  exact_match,  our own product's weight, or a scale: the value stays. If the
  measured      photo guess strongly contradicts it, the std is widened & the
                note says so.

When two estimates lie further apart than their stated ranges allow, at least
one range is too narrow. The standard repair is a random-effects average: add
a between-source variance tau^2 to both before weighting. It is estimated
here with the method of DerSimonian & Laird, "Meta-analysis in clinical
trials", Controlled Clinical Trials 7 (1986) 177-188. For two values, gap g
apart on the log scale with stds s1 & s2, their formula reduces to

    tau^2 = max(0, (g^2 - s1^2 - s2^2) / 2)

It was preferred to a Birge ratio (which multiplies both variances by one
factor) because our failures are "this page is about another product": an
error that is added, whatever std the page claimed. No constant in this file
was fitted to our test objects.

Masses as lognormals. A mass error is a factor ("off by 30%"), not a number of
grams, so ln(mass) is taken as a bell curve with centre mu & width sigma. The
shared format stores that lognormal's MEAN & std in kg
(`physest.estimator.estimate.lognormal_mean_std`), & a reader gets the middle
back with `payoff.median.lognormal_median`. The mean sits above the median by
the factor sqrt(1 + r^2), r = std / mean, so "the page lists 0.86 kg" must be
stored as mean = 0.86 * sqrt(1 + r^2), or every reader sees a lighter object.
`median_and_spread` & `with_median` are the two directions of that rule for the
rest of the search layer.
"""

import dataclasses
import math

from estimates.format import ParamEstimate
from physest.estimator.estimate import lognormal_mean_std

# When a photo guess "strongly contradicts" an exact match: Cochran's Q for the
# two values above the 95% point of its chi-squared distribution (1 degree of
# freedom), the usual test for "these two do not measure the same thing".
CONTRADICTION_Q = 3.841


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


# ---- combining ---------------------------------------------------------------------
def between_variance(gap, s1, s2):
    """DerSimonian & Laird's tau^2 for two values `gap` apart (see the top)."""
    return max(0.0, (gap ** 2 - s1 ** 2 - s2 ** 2) / 2)


def _describe(mass):
    mu, sigma = log_parts(mass)
    return f"{math.exp(mu):.3g} kg (x/÷ {math.exp(sigma):.2f}, '{mass.source}')"


def fuse(search, photo, problem=""):
    """The search mass combined with the photo estimate.

    search   the ParamEstimate search ended with
    photo    the photo estimate (fallback.learned_mass), or None
    problem  why there is no photo estimate, for the record

    Returns (mass, how): `how` says in words what was done. The result keeps
    search's source label & reference (the shared format has no label for a
    blend); its note names both inputs. `search` itself is returned when there
    is no photo estimate, or only the estimator's wide default (source
    "default": it declined, so it knows nothing about this object).
    """
    if photo is None or not (photo.mean > 0 and photo.std > 0):
        return search, f"search mass unchanged: no photo estimate ({problem or 'unusable'})"
    if photo.source == "default":
        return search, "search mass unchanged: the photo estimate is only a wide default"
    (mu1, s1), (mu2, s2) = log_parts(search), log_parts(photo)
    gap = mu2 - mu1
    tau2 = between_variance(gap, s1, s2)
    both = f"search {_describe(search)}, photo {_describe(photo)}"

    if search.source != "near_match":
        if gap ** 2 <= CONTRADICTION_Q * (s1 ** 2 + s2 ** 2):
            return search, f"search mass unchanged: the photo estimate agrees with it ({both})"
        how = (f"the photo estimate contradicts this mass ({both}); the value is kept & its "
               f"std widened by the between-source spread, {math.sqrt(tau2):.2f} in ln(mass)")
        mass = from_log(search, mu1, math.sqrt(s1 ** 2 + tau2))
    else:
        w1, w2 = 1 / (s1 ** 2 + tau2), 1 / (s2 ** 2 + tau2)
        how = (f"fused with the photo estimate, weight {w2 / (w1 + w2):.0%}: {both}; "
               + (f"they disagree beyond their ranges, so a between-source spread of "
                  f"{math.sqrt(tau2):.2f} in ln(mass) was added to both; " if tau2 else "")
               + "source stays 'near_match', the format has no label for a blend")
        mass = from_log(search, (w1 * mu1 + w2 * mu2) / (w1 + w2), math.sqrt(1 / (w1 + w2)))
    note = add_note(mass, how) + (f". The photo estimate's note: {photo.note}" if photo.note else "")
    return dataclasses.replace(mass, note=note), how
