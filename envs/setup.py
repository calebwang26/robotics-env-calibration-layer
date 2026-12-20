"""What range of objects we calibrate, how we push them, & how parameters are
scaled for learning. One Setup describes all three, so the data generator, the
editor & CMA-ES can't disagree about them.

    NARROW  the original Phase 1 setup: 0.2 to 2 kg, fixed push forces
    WIDE    0.05 to 10 kg, mass on a log scale, push force scaled to a rough
            guess of the object's weight
    WIDE_FRICTION  WIDE, plus friction 0.1 to 1.2 (the dry range of Part B's
            material table) on a log scale, with a rough friction guess as
            nominal. The best variant in eval/run_wide_friction.py
"""

from dataclasses import dataclass, replace

import numpy as np

from envs.push_box import PARAM_HIGH, PARAM_LOW, PARAM_NAMES, sample_pushes, sample_theta
from envs.shapes import KINDS, sample_shape, wrong_shape

MASS = PARAM_NAMES.index("mass")
FRICTION = PARAM_NAMES.index("friction")


@dataclass(frozen=True)
class PartBGuess:
    """How wrong Part B's estimates are, as measured in RESULTS.md (Part B).

    mass_bias, mass_std   ln(guess / true) is a bell curve with this center & spread
    fric_at_1, fric_slope, fric_std
        ln(guess) = fric_at_1 + fric_slope * ln(true) + noise. A slope of 1 would
        follow the truth; the material table's is 0.22, so it answers roughly
        the same thing whatever the true friction is.
    The center-of-mass guess is always 0, the geometric center."""

    mass_bias: float
    mass_std: float
    fric_at_1: float = -0.75  # line fitted to the 28 scored kinetic pairs of
    fric_slope: float = 0.22  # B9 part 1 (IDPP & NeRF2Physics, "Every case")
    fric_std: float = 0.53


# The std is worked out from ALDE, the mean of |ln(guess / true)|, & the bias,
# assuming a bell curve. The real errors have somewhat heavier tails.
PART_B = {
    # B15 tables 3 & 4: unfamiliar ABO products, ALDE 0.44 to 0.55, no clear bias.
    "catalog": (PartBGuess(0.0, 0.63),),
    # B15 part 2: Physics 101, photo + size. ALDE 1.23, 2.6x too heavy on average.
    "everyday": (PartBGuess(0.95, 1.18),),
    # Each object is one or the other, with equal chance.
    "mixed": (PartBGuess(0.0, 0.63), PartBGuess(0.95, 1.18)),
    # After B16 (revised friction table: the same 28 questions put to it) & B17
    # part 2 (the estimator falls back to a wide prior for unfamiliar photos:
    # Physics 101, photo + size, ALDE 1.37, 1.6x too light on average).
    "catalog_b16": (PartBGuess(0.0, 0.63, -0.71, 0.36, 0.49),),
    "everyday_b17": (PartBGuess(-0.49, 1.64, -0.71, 0.36, 0.49),),
    "mixed_b17": (PartBGuess(0.0, 0.63, -0.71, 0.36, 0.49), PartBGuess(-0.49, 1.64, -0.71, 0.36, 0.49)),
}


@dataclass(frozen=True)
class Setup:
    """mass_low/high  range of object masses, in kg
    log_sampling   draw masses evenly on a log scale (as many objects between
                   0.1 & 0.2 kg as between 5 & 10 kg)
    log_mass       let the editor & CMA-ES see log(mass), so an error counts
                   relative to the object's weight
    guess_std      how good the nominal mass is, as the std of log(guess/true):
                   0.5 means usually within a factor of 1.6. It stands in for
                   Part B's estimate. None: nominal mass is unrelated to the truth.
    scale_pushes   scale push force with the nominal mass
    friction_low/high, log_friction, friction_guess_std
                   the same three ideas for friction. Left at their defaults,
                   friction is drawn exactly as in the original setup.
    part_b         a key of PART_B: take the nominal mass, friction & center of
                   mass from Part B's measured errors. Replaces guess_std &
                   friction_guess_std; needs log sampling & a widened friction.
    close_share    this share of pairs gets a nominal guess close to the truth
                   instead, as in a later self-correction round. The pushes are
                   still sized to the first guess, as they are in those rounds.
    shapes         kinds of object (envs.shapes.KINDS), drawn evenly with random
                   sizes. Empty: always the original 12 x 8 cm box.
    wrong_shape_share
                   this share of pairs has a mistaken shape in the nominal
                   simulation, as when the scan or the scene builder is off
    """

    mass_low: float = float(PARAM_LOW[MASS])
    mass_high: float = float(PARAM_HIGH[MASS])
    log_sampling: bool = False
    log_mass: bool = False
    guess_std: float | None = None
    scale_pushes: bool = False
    friction_low: float = float(PARAM_LOW[FRICTION])
    friction_high: float = float(PARAM_HIGH[FRICTION])
    log_friction: bool = False
    friction_guess_std: float | None = None
    part_b: str | None = None
    close_share: float = 0.0
    shapes: tuple[str, ...] = ()
    wrong_shape_share: float = 0.0

    def __post_init__(self):
        if self.part_b is not None:
            assert self.part_b in PART_B, f"part_b must be one of {list(PART_B)}"
            assert self.log_sampling and not self.default_friction
        assert 0.0 <= self.close_share <= 1.0
        assert set(self.shapes) <= set(KINDS), f"shapes must be among {KINDS}"
        assert 0.0 <= self.wrong_shape_share <= 1.0
        assert self.shapes or not self.wrong_shape_share, "wrong shapes need a list of shapes"

    @property
    def low(self):
        out = PARAM_LOW.copy()
        out[MASS], out[FRICTION] = self.mass_low, self.friction_low
        return out

    @property
    def high(self):
        out = PARAM_HIGH.copy()
        out[MASS], out[FRICTION] = self.mass_high, self.friction_high
        return out

    @property
    def log_params(self):
        """Indices of the parameters the editor & CMA-ES see as logarithms."""
        return [i for i, on in ((FRICTION, self.log_friction), (MASS, self.log_mass)) if on]

    @property
    def default_friction(self):
        return (self.friction_low, self.friction_high, self.log_friction,
                self.friction_guess_std) == (PARAM_LOW[FRICTION], PARAM_HIGH[FRICTION], False, None)

    def to_unit(self, theta):
        """Physical parameters [..., 4] -> 0 at the bottom of each range, 1 at the top."""
        theta = np.asarray(theta, dtype=np.float64)
        u = (theta - self.low) / (self.high - self.low)
        for i in self.log_params:
            u[..., i] = np.log(theta[..., i] / self.low[i]) / np.log(self.high[i] / self.low[i])
        return u

    def from_unit(self, u):
        """Inverse of to_unit."""
        u = np.asarray(u, dtype=np.float64)
        theta = self.low + u * (self.high - self.low)
        for i in self.log_params:
            theta[..., i] = self.low[i] * (self.high[i] / self.low[i]) ** u[..., i]
        return theta

    def sample_mass(self, rng):
        if self.log_sampling:
            return np.exp(rng.uniform(np.log(self.mass_low), np.log(self.mass_high)))
        return rng.uniform(self.mass_low, self.mass_high)

    def sample_pair(self, rng, real=None):
        """One training example's inputs: theta_nom, theta_real, push start & actions.

        real: optional Setup to draw the real object's mass from, to test on a
        wider range than the editor was trained on."""
        theta_nom, theta_real = sample_theta(rng), sample_theta(rng)
        start, actions = sample_pushes(rng)
        # The original setup stops here, so its random numbers (& so its data)
        # stay exactly as they were before this file existed.
        if self == NARROW and real is None:
            return theta_nom, theta_real, start, actions
        theta_real[MASS] = (real or self).sample_mass(rng)
        independent, noise = self.sample_mass(rng), rng.normal()  # always draw both
        if self.part_b is not None:
            # `independent` isn't needed as a mass here, so its position in the
            # range picks the kind of object. Drawing a new number instead would
            # shift every later draw, & setups could no longer be compared on
            # identical test objects.
            kinds = PART_B[self.part_b]
            where = np.log(independent / self.mass_low) / np.log(self.mass_high / self.mass_low)
            b = kinds[min(int(where * len(kinds)), len(kinds) - 1)]
            guess = theta_real[MASS] * np.exp(b.mass_bias + b.mass_std * noise)
            theta_nom[MASS] = np.clip(guess, self.mass_low, self.mass_high)
            theta_nom[2:] = 0.0
        elif self.guess_std is None:
            theta_nom[MASS] = independent
        else:
            guess = theta_real[MASS] * np.exp(self.guess_std * noise)
            theta_nom[MASS] = np.clip(guess, self.mass_low, self.mass_high)
        scaled = scale_to_weight(rng, actions, theta_nom[MASS])
        actions = scaled if self.scale_pushes else actions
        # Friction comes last, so setups that leave it alone keep their data.
        if not (self.default_friction and (real is None or real.default_friction)):
            src = real or self
            theta_real[FRICTION] = _log_uniform(rng, src.friction_low, src.friction_high)
            independent, noise = self.sample_friction(rng), rng.normal()
            if self.part_b is not None:
                guess = np.exp(b.fric_at_1 + b.fric_slope * np.log(theta_real[FRICTION])
                               + b.fric_std * noise)
                theta_nom[FRICTION] = np.clip(guess, self.friction_low, self.friction_high)
            elif self.friction_guess_std is None:
                theta_nom[FRICTION] = independent
            else:
                guess = theta_real[FRICTION] * np.exp(self.friction_guess_std * noise)
                theta_nom[FRICTION] = np.clip(guess, self.friction_low, self.friction_high)
        # Last of all & only when asked for, so other setups keep their data.
        if self.close_share and rng.uniform() < self.close_share:
            theta_nom = self.close_guess(rng, theta_real)
        return theta_nom, theta_real, start, actions

    def sample_shapes(self, rng):
        """(nominal, real) shapes for one pair. Give it a random stream of its
        own, so that the same objects & pushes can be compared across shapes."""
        real = sample_shape(rng, self.shapes)
        wrong, mistake = rng.uniform() < self.wrong_shape_share, wrong_shape(rng, real)
        return (mistake if wrong else real), real

    def close_guess(self, rng, theta_real):
        """A guess near theta_real: off by a spread drawn evenly on a log scale
        from 0.01 to 0.15 of each range (in to_unit coordinates). For mass that
        is about 5% to 80% off; for the center of mass 1% to 15% of its range."""
        spread = np.exp(rng.uniform(np.log(0.01), np.log(0.15)))
        u = self.to_unit(theta_real) + spread * rng.normal(size=len(theta_real))
        return self.from_unit(np.clip(u, 0.0, 1.0))

    def sample_friction(self, rng):
        if self.log_friction:
            return _log_uniform(rng, self.friction_low, self.friction_high)
        return rng.uniform(self.friction_low, self.friction_high)


def _log_uniform(rng, low, high):
    """Test & real objects: evenly spread on a log scale, so slippery objects
    (0.1 to 0.2) are as common as in the original range's lower half."""
    return np.exp(rng.uniform(np.log(low), np.log(high)))


def scale_to_weight(rng, actions, mass):
    """Replace each push's force with one suited to an object of this mass.

    Friction resists with at most friction * weight, so a push needs to be of
    the order of the object's weight; the first term gets the pusher itself
    moving. Direction & duration are unchanged."""
    force = rng.uniform(3.0, 8.0, len(actions)) + rng.uniform(0.5, 1.5, len(actions)) * mass * 9.81
    old = np.linalg.norm(actions[:, 0], axis=-1)
    return actions * (force / old)[:, None, None]


NARROW = Setup()
WIDE = Setup(mass_low=0.05, mass_high=10.0, log_sampling=True, log_mass=True,
             guess_std=0.5, scale_pushes=True)
WIDE_FRICTION = Setup(mass_low=0.05, mass_high=10.0, log_sampling=True, log_mass=True,
                      guess_std=0.5, scale_pushes=True, friction_low=0.1, friction_high=1.2,
                      log_friction=True, friction_guess_std=0.5)
# Part B's errors as of B16 & B17 part 2. Change part_b when they are re-measured.
PART_B_GUESSES = replace(WIDE_FRICTION, guess_std=None, friction_guess_std=None, part_b="mixed_b17")
# A third of the pairs close, for self-correction (see eval/run_close_pairs.py).
PART_B_CLOSE = replace(PART_B_GUESSES, close_share=1 / 3)
# Practice on boxes & cylinders of many sizes; L-shapes are kept back for testing.
SHAPES = replace(PART_B_CLOSE, shapes=("box", "cylinder"))
SHAPES_WRONG = replace(SHAPES, wrong_shape_share=0.5)
PRESETS = {"narrow": NARROW, "wide": WIDE, "wide_friction": WIDE_FRICTION,
           "part_b": PART_B_GUESSES, "part_b_close": PART_B_CLOSE,
           "shapes": SHAPES, "shapes_wrong": SHAPES_WRONG}
