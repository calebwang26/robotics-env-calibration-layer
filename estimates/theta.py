"""Bridge between the shared estimate format & Part A's theta vector.

Part A's simulator (`envs/push_box.py`) works on a plain array
theta = [friction, mass, com_x, com_y] (the order of PARAM_NAMES). These two
helpers convert in both directions:

    to_theta    Part B's estimate -> (mean, std) arrays: the nominal starting
                point for calibration, & how unsure Part B was about it
    from_theta  calibrated (theta, std) arrays -> an updated estimate, so the
                result travels on in the shared format

The parameter order is always taken from PARAM_NAMES, never hard-coded here,
so the two sides can't drift apart.
"""

from dataclasses import replace

import numpy as np

from envs.push_box import PARAM_NAMES
from estimates.format import KNOWN_UNITS, EstimateError, ParamEstimate


def to_theta(est):
    """ObjectEstimate -> (mean [4], std [4]) in PARAM_NAMES order.

    Every theta parameter must be present. Values are passed through as they
    are: they are NOT clipped to the ranges the editor was trained on
    (PARAM_LOW / PARAM_HIGH), so the caller decides what to do with, say, a
    5 kg object.
    """
    missing = [n for n in PARAM_NAMES if n not in est.params]
    if missing:
        raise EstimateError(
            f"object {est.id!r} has no estimate for: {', '.join(missing)}")
    mean = np.array([est.params[n].mean for n in PARAM_NAMES])
    std = np.array([est.params[n].std for n in PARAM_NAMES])
    return mean, std


def from_theta(base, theta, std, source="calibration", reference=None):
    """Write a theta vector into a copy of `base` & return the copy.

    base keeps its id, label, dimensions & any parameters outside theta (for
    example a joint limit); the four theta parameters are replaced & tagged
    with `source`. To start from nothing, pass ObjectEstimate(id="...").
    """
    theta, std = np.asarray(theta, dtype=float), np.asarray(std, dtype=float)
    want = (len(PARAM_NAMES),)
    if theta.shape != want or std.shape != want:
        raise EstimateError(
            f"theta & std must each have shape {want} ({', '.join(PARAM_NAMES)}), "
            f"got {theta.shape} & {std.shape}")
    params = dict(base.params)
    for name, m, s in zip(PARAM_NAMES, theta, std):
        try:
            # float() turns numpy scalars into plain floats, which json can write.
            params[name] = ParamEstimate(float(m), float(s), KNOWN_UNITS[name],
                                         source, reference)
        except EstimateError as e:
            raise EstimateError(f"{name}: {e}") from None
    return replace(base, params=params)
