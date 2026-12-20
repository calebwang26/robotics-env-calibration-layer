"""Summary numbers for the payoff experiment, with honest error bars.

Every number here comes with a 95% confidence interval from the bootstrap:
resample the episodes with replacement many times, recompute the number each
time, & report the range that holds the middle 95% of the results. It needs
no assumption about the shape of the errors, which matters because push
errors are far from bell-shaped (mostly small, a few huge).
"""

import numpy as np

SUCCESS_RADIUS = 0.02  # m: an episode succeeds if the box ends within 2 cm of the target
N_BOOTSTRAP = 2000


def bootstrap_ci(values, statistic, seed=0, n_boot=N_BOOTSTRAP):
    """95% confidence interval of statistic(values). Returns (low, high).

    values may be [n] or [n, k]; rows (episodes) are resampled together, so
    a statistic of paired columns keeps its pairing.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = np.array([statistic(values[i]) for i in index])
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(low), float(high)


def summarize(errors_m, seed=0):
    """Mean, median & success rate of final position errors (meters), each
    as (value, ci_low, ci_high)."""
    errors_m = np.asarray(errors_m, dtype=float)
    out = {"n": int(len(errors_m))}
    for name, statistic in (
            ("mean", np.mean), ("median", np.median),
            ("success", lambda e: float(np.mean(e < SUCCESS_RADIUS)))):
        out[name] = (float(statistic(errors_m)), *bootstrap_ci(errors_m, statistic, seed))
    return out


def paired_difference(errors_a, errors_b, seed=0):
    """Mean of (a - b) over the same episodes, as (value, ci_low, ci_high).

    Both conditions ran the same episodes (same box, same target, same planner
    randomness), so the per-episode difference cancels most of the episode-to-
    episode luck & its interval is much tighter than comparing two separate
    means. If the interval excludes 0, the difference is real at the 95% level.
    """
    diff = np.asarray(errors_a, dtype=float) - np.asarray(errors_b, dtype=float)
    return (float(diff.mean()), *bootstrap_ci(diff, np.mean, seed))
