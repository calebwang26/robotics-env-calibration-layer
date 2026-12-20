"""Make the stated uncertainty honest after training ("post-hoc calibration").

The head outputs a spread, sigma, with every prediction. Whether sigma is
honest can be measured: divide each error by its sigma,

    z = (true - predicted) / sigma        (all in log units)

If sigma is right, the z values have spread 1 & about 68% of them lie between
-1 & 1. If the model is overconfident, sigma is too small & the z values are
spread wider than 1.

The repair used here is the simplest one: multiply every sigma by one number,
`scale`, chosen on held-out data so that the z values get spread 1. The best
guess (mu) is untouched, so accuracy does not change; only the error bars do.

The held-out data must be products the model has NOT seen close copies of
(family-split validation). Fitted on data full of near-duplicates the scale
would come out too small, which is exactly the B7 problem.
"""

import numpy as np


def z_scores(log_true, mu, sigma):
    return (np.asarray(log_true, float) - np.asarray(mu, float)) / np.asarray(sigma, float)


def fit_scale(log_true, mu, sigma):
    """The one number to multiply sigma by: sqrt(mean(z^2)).

    This is the scale that minimises the Gaussian negative log-likelihood on
    the given data, in closed form. Above 1 the model was overconfident, below
    1 it was underconfident.
    """
    return float(np.sqrt(np.mean(z_scores(log_true, mu, sigma) ** 2)))


def fit_coverage_scale(log_true, mu, sigma, target=0.6827):
    """An alternative scale: the one that puts exactly `target` of the held-out
    truths inside the 1-sigma band (the 68th percentile of |z|).

    fit_scale is pulled up by a few very large errors (z is squared); this one
    ignores how large the misses are & just counts them. With bell-shaped
    errors the two agree. When they differ a lot, the errors have heavier tails
    than a bell curve.
    """
    return float(np.quantile(np.abs(z_scores(log_true, mu, sigma)), target))
