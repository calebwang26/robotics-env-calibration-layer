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

from dataclasses import dataclass

import numpy as np

from envs.push_box import PARAM_HIGH, PARAM_LOW, PARAM_NAMES, sample_pushes, sample_theta

MASS = PARAM_NAMES.index("mass")
FRICTION = PARAM_NAMES.index("friction")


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
        if self.guess_std is None:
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
            if self.friction_guess_std is None:
                theta_nom[FRICTION] = independent
            else:
                guess = theta_real[FRICTION] * np.exp(self.friction_guess_std * noise)
                theta_nom[FRICTION] = np.clip(guess, self.friction_low, self.friction_high)
        return theta_nom, theta_real, start, actions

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
PRESETS = {"narrow": NARROW, "wide": WIDE, "wide_friction": WIDE_FRICTION}
