"""Error measures for mass estimation, as used on the ABO-500 benchmark.

The four point metrics are the ones NeRF2Physics (CVPR 2024) & PUGS (ICRA 2025)
report, copied from the definitions in NeRF2Physics' evaluation.py so our
numbers can sit next to theirs. p = predicted mass, t = true mass, both in kg:

    ADE   mean |p - t|                 kg; dominated by the heaviest objects
    ALDE  mean |ln p - ln t|           "how many factors of e off", scale-free
    APE   mean |p - t| / t             dominated by overestimates of light objects
    MnRE  mean min(p / t, t / p)       1.0 is perfect, higher is better

Lower is better for the first three. ALDE & MnRE treat "twice too heavy" &
"twice too light" the same, so they are the fairest single numbers.

`coverage` checks the uncertainty instead of the best guess.
"""

import numpy as np


def ade(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.mean(np.abs(pred - true)))


def alde(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.mean(np.abs(np.log(pred) - np.log(true))))


def ape(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.mean(np.abs(pred - true) / true))


def mnre(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.mean(np.minimum(pred / true, true / pred)))


def point_metrics(pred, true):
    """All four at once, as a dict."""
    return {"ADE": ade(pred, true), "ALDE": alde(pred, true),
            "APE": ape(pred, true), "MnRE": mnre(pred, true)}


def coverage(log_true, mu, sigma, n_sigma=1.0):
    """Share of true values inside mu +- n_sigma * sigma (all in log space).

    This is the calibration check. If the model's uncertainty is honest & its
    errors are bell-shaped, about 68% of truths fall within 1 sigma & about
    95% within 1.96 sigma. Much less means overconfident, much more means the
    stated uncertainty is wider than it needs to be.
    """
    log_true, mu, sigma = (np.asarray(a, float) for a in (log_true, mu, sigma))
    return float(np.mean(np.abs(log_true - mu) <= n_sigma * sigma))
