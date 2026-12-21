"""Know when the estimator is out of its depth, & say so.

The problem (B15, B17): shown a photo unlike anything it was trained on, the
head still answers with a confident number, & outside ABO that number has been
12 times too heavy. A confident wrong answer is worse for Part A than an
honest "I don't know", because Part A trusts narrow estimates.

The check: compare the photo's embedding with every training photo's & keep
the highest cosine similarity (1 = an identical photo exists in training).
ABO products the head never saw score about 0.90 on this; photos of small
objects on a real table score about 0.66 to 0.72.

What is done with it: a weight w between 0 & 1.
    similarity >= high         w = 1   trust the head as it is
    similarity <= low          w = 0   hardly trust it: a range as wide as the prior's
    in between                 w rises in a straight line
`low` & `high` are the similarity below which 1% & 5% of family-held-out ABO
validation photos fall, so about 95% of in-distribution objects are untouched.

The range comes from a blend of the head & a wide prior: with probability w
the head is right, otherwise all we know is the prior. The spread of that
mixture in log units (see blend) also grows when the head & the prior disagree.

The center stays the head's own (Familiarity.widen, B35). Until B35 it moved to
the mixture's mean (Familiarity.adjust, kept because the published tables used
it), i.e. toward one fixed density near 419 kg/m^3 for every strange object,
which turned out to be a worse guess than the head's even there (RESULTS.md, B35).

The wide prior:
    with a size     density anywhere from very light packaged goods to solid
                    metal, times the measured volume. The 95% range runs from
                    the 2.5th percentile of ABO's densities (mass / bounding
                    box) to the densest material in the material table.
                    Neither end is fitted to the datasets we test on.
    without a size  an ASSUMED range for something that sits on a table: 1 g
                    to 20 kg (TABLETOP_MASS_RANGE_KG). This is a statement
                    about what the estimator is used for, not something
                    measured or fitted; change it if the use changes. ABO's
                    own masses would be the wrong prior here: ABO is mostly
                    kilogram-sized products, & the photos that get declined
                    are the ones that do not look like ABO.
"""

import json
import math
import os

import numpy as np

LOW_QUANTILE = 0.01
HIGH_QUANTILE = 0.05
Z95 = 1.96  # a 95% range is +- 1.96 standard deviations of a bell curve
TABLETOP_MASS_RANGE_KG = (0.001, 20.0)  # assumed 95% range without a size; see above


def unit(vectors):
    """Scale each vector to length 1, so a dot product is a cosine similarity."""
    v = np.atleast_2d(np.asarray(vectors, np.float32))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def blend(mu, sigma, prior_mu, prior_sigma, w):
    """Mean & spread of "the head with probability w, the prior otherwise".

    For a mixture of two bell curves the mean is the weighted mean, & the
    variance is the weighted variances plus a term for how far apart the two
    centres are. All in log units. w = 1 returns the head, w = 0 the prior.
    """
    mu, sigma, w = (np.asarray(a, float) for a in (mu, sigma, w))
    mean = w * mu + (1 - w) * prior_mu
    var = w * sigma ** 2 + (1 - w) * prior_sigma ** 2 + w * (1 - w) * (mu - prior_mu) ** 2
    return mean, np.sqrt(var)


def range_prior(low, high):
    """(mu, sigma) in log units of the lognormal whose central 95% runs from
    low to high."""
    return (math.log(low) + math.log(high)) / 2, (math.log(high) - math.log(low)) / (2 * Z95)


class Familiarity:
    """The training photos' embeddings, the two thresholds & the two priors.

    reference      [n, d] unit-length embeddings of the training photos
    low, high      similarity thresholds (see the module docstring)
    density_prior  (mu, sigma) of ln(density in kg/m^3), used with a size
    mass_prior     (mu, sigma) of ln(mass in kg), used without one
    """

    def __init__(self, reference, low, high, density_prior, mass_prior, info=None):
        if not low < high:
            raise ValueError(f"need low < high, got {low} & {high}")
        self.reference = np.asarray(reference, np.float32)
        self.low, self.high = float(low), float(high)
        self.density_prior = tuple(float(x) for x in density_prior)
        self.mass_prior = tuple(float(x) for x in mass_prior)
        self.info = info or {}

    def similarity(self, embeddings, block=2000):
        """Highest cosine similarity to any training photo, one per embedding."""
        q = unit(embeddings)
        return np.concatenate([(q[i:i + block] @ self.reference.T).max(axis=1)
                               for i in range(0, len(q), block)])

    def weight(self, similarity):
        """How much to trust the head: 0 at or below low, 1 at or above high."""
        return np.clip((np.asarray(similarity, float) - self.low) / (self.high - self.low), 0.0, 1.0)

    def adjust(self, mu_log_mass, sigma, similarity, log_volume=None):
        """Blend the head's ln(mass) predictions with the wide prior.

        log_volume given: the prior is on density, so its center for mass is
        the prior density times each object's volume. Not given: the mass prior.
        Returns (mu, sigma, weight). This moves the center too: it is the rule
        behind the tables published before B35. Live estimates use widen().
        """
        w = self.weight(similarity)
        if log_volume is None:
            prior_mu, prior_sigma = self.mass_prior
        else:
            prior_mu, prior_sigma = self.density_prior[0] + np.asarray(log_volume, float), self.density_prior[1]
        mu, sigma = blend(mu_log_mass, sigma, prior_mu, prior_sigma, w)
        return mu, sigma, w

    def widen(self, mu_log_mass, sigma, similarity, log_volume=None):
        """The live rule (B35): adjust()'s spread & weight, but the head's own
        center, untouched. Same arguments & return as adjust."""
        _, wide, w = self.adjust(mu_log_mass, sigma, similarity, log_volume)
        return mu_log_mass, wide, w

    @classmethod
    def build(cls, train_rows, val_rows, embeddings, densest_material,
              mass_range_kg=TABLETOP_MASS_RANGE_KG):
        """Fit the thresholds from how similar held-out validation photos are
        to training photos, & set the priors: density from the lightest
        training products up to densest_material (kg/m^3, the material table's
        densest entry); mass from the assumed range mass_range_kg."""
        reference = unit(np.stack([embeddings[r["item_id"]] for r in train_rows]))
        self = cls(reference, 0.0, 1.0, (0.0, 1.0), (0.0, 1.0))
        sims = self.similarity(np.stack([embeddings[r["item_id"]] for r in val_rows]))
        self.low, self.high = (float(q) for q in np.quantile(sims, [LOW_QUANTILE, HIGH_QUANTILE]))
        density = np.array([r["density_kg_m3"] for r in train_rows])
        lightest = float(np.quantile(density, 0.025))
        self.density_prior = range_prior(lightest, densest_material)
        self.mass_prior = range_prior(*mass_range_kg)
        self.info = {"training_photos": len(train_rows), "validation_photos": len(val_rows),
                     "density_range_kg_m3": [lightest, densest_material],
                     "assumed_mass_range_kg": list(mass_range_kg)}
        return self

    def save(self, prefix):
        """<prefix>.npz (the training embeddings, as float16: about 45 MB for
        ABO) & <prefix>.json (thresholds & priors). Git-ignored like the heads."""
        os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        tmp = prefix + ".part.npz"
        np.savez(tmp, reference=self.reference.astype(np.float16))
        os.replace(tmp, prefix + ".npz")
        with open(prefix + ".json", "w", encoding="utf-8") as f:
            json.dump({"low": self.low, "high": self.high, "density_prior": self.density_prior,
                       "mass_prior": self.mass_prior, "info": self.info}, f, indent=1)

    @classmethod
    def load(cls, prefix):
        with open(prefix + ".json", encoding="utf-8") as f:
            s = json.load(f)
        reference = unit(np.load(prefix + ".npz")["reference"])  # re-normalise after float16 rounding
        return cls(reference, s["low"], s["high"], s["density_prior"], s["mass_prior"], s["info"])
