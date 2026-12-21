import math

import numpy as np
import pytest

from estimates import ObjectEstimate, ParamEstimate
from payoff import real_objects as ro
from payoff.calibrate import search_coordinates
from payoff.median import centred_on_median, lognormal_median
from physest.estimator.estimate import lognormal_mean_std


def make(mass_mean, mass_std, friction=(0.4, 0.2)):
    return ObjectEstimate(id="box", dimensions_m=(0.1, 0.1, 0.05), params={
        "mass": ParamEstimate(mass_mean, mass_std, "kg", "learned_estimator"),
        "friction": ParamEstimate(*friction, "dimensionless", "material_table"),
        "com_x": ParamEstimate(0.01, 0.02, "m", "default"),
        "com_y": ParamEstimate(0.0, 0.02, "m", "default")})


def test_median_inverts_the_estimators_lognormal():
    mean, std = lognormal_mean_std(math.log(0.385), 1.2)
    assert lognormal_median(mean, std) == pytest.approx(0.385)


def test_zero_std_is_returned_exactly():
    assert lognormal_median(0.123, 0.0) == 0.123


def test_search_sees_ln_median_with_the_same_spread():
    mean, std = lognormal_mean_std(math.log(0.385), 1.2)
    old = search_coordinates([0.4, mean], [0.1, std])
    new_est = centred_on_median(make(mean, std, (0.4, 0.1)))
    new = search_coordinates([new_est.params["friction"].mean, new_est.params["mass"].mean],
                             [new_est.params["friction"].std, new_est.params["mass"].std])
    assert new[0][1] == pytest.approx(math.log(0.385))
    assert new[1][1] == pytest.approx(old[1][1])      # mass log-scale spread unchanged
    assert new[1][0] == pytest.approx(old[1][0])      # friction spread unchanged
    assert new[0][1] < old[0][1]


def test_only_mass_and_friction_move_and_exact_values_are_untouched():
    est = centred_on_median(make(0.97, 2.2))
    assert est.params["mass"].mean < 0.97
    assert est.params["com_x"] == make(0.97, 2.2).params["com_x"]
    exact = make(0.5, 0.0, (0.3, 0.0))
    assert centred_on_median(exact) == exact


def test_starting_estimate_applies_only_to_part_b():
    obj = {"size": (0.1, 0.1, 0.05), "part_b": make(0.97, 2.2)}
    true = {"friction": 0.4, "mass": 0.3, "com_x": 0.0, "com_y": 0.0}
    assert ro.starting_estimate("part_b", true, obj).params["mass"].mean < 0.97
    assert ro.starting_estimate("truth", true, obj).params["mass"].mean == 0.3
    assert ro.starting_estimate("defaults", true, obj).params["mass"].mean == pytest.approx(0.65, abs=0.01)
