"""Baselines with no learning: guess a typical density.

Any trained model has to beat these to be worth having.

    GlobalMedian   every object gets the median density of the training set
    TypeMedian     every object gets the median density of its product type
                   (CHAIR, LAMP, ...), falling back to the global median for
                   types with too few training examples

Both also give an uncertainty: the spread (standard deviation) of the training
objects' log-densities around that median. So they produce the same kind of
output as the trained models, a center & a spread in log-density, & can be
scored the same way.
"""

import collections

import numpy as np


def _log_density(rows):
    return np.log([r["density_kg_m3"] for r in rows])


def _spread(values, center):
    """Root-mean-square distance from the center: the std around the median."""
    return float(np.sqrt(np.mean((np.asarray(values) - center) ** 2)))


class GlobalMedian:
    name = "global median density"

    def fit(self, rows):
        logs = _log_density(rows)
        self.mu = float(np.median(logs))
        self.sigma = _spread(logs, self.mu)
        return self

    def predict(self, rows):
        """Returns (mu, sigma) arrays for ln(density), one entry per row."""
        return np.full(len(rows), self.mu), np.full(len(rows), self.sigma)


class TypeMedian:
    name = "per-type median density"

    def __init__(self, min_count=5):
        # With fewer examples than this a type's median is too shaky to trust.
        self.min_count = min_count

    def fit(self, rows):
        self.fallback = GlobalMedian().fit(rows)
        by_type = collections.defaultdict(list)
        for r, v in zip(rows, _log_density(rows)):
            by_type[r["product_type"]].append(v)
        self.table = {}
        for ptype, values in by_type.items():
            if len(values) >= self.min_count:
                mu = float(np.median(values))
                self.table[ptype] = (mu, _spread(values, mu))
        return self

    def predict(self, rows):
        default = (self.fallback.mu, self.fallback.sigma)
        pairs = [self.table.get(r["product_type"], default) for r in rows]
        return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
