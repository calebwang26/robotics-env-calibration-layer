"""Combining a search mass with the photo estimate (physest/search/fuse.py)."""

import math

import pytest

from estimates import ParamEstimate
from payoff.median import lognormal_median
from physest.search.fuse import (CONTRADICTION_Q, between_variance, from_log, fuse, log_parts,
                                 median_and_spread, with_median)


def mass(median, sigma, source="near_match", note=None):
    blank = ParamEstimate(1.0, 0.0, "kg", source, "https://shop.example/p", note)
    return from_log(blank, math.log(median), sigma)


def photo(median, sigma, source="learned_estimator"):
    return mass(median, sigma, source, "the photo's note")


def test_the_lognormal_helpers_are_inverses_of_each_other():
    m = mass(0.25, 0.6)
    assert log_parts(m) == pytest.approx((math.log(0.25), 0.6))
    assert lognormal_median(m.mean, m.std) == pytest.approx(0.25)
    middle, spread = median_and_spread(m)
    again = with_median(m, middle, spread)
    assert (again.mean, again.std) == pytest.approx((m.mean, m.std))
    exact = ParamEstimate(0.3, 0.0, "kg", "measured")
    assert median_and_spread(exact) == pytest.approx((0.3, 0.0))


def test_two_that_agree_are_averaged_by_inverse_variance():
    # ln 2 apart, with ranges that allow it: plain inverse-variance weights.
    fused, how = fuse(mass(0.200, 0.4), photo(0.400, 0.8))
    mu, sigma = log_parts(fused)
    assert between_variance(math.log(2), 0.4, 0.8) == 0
    assert mu == pytest.approx(math.log(0.200) + 0.2 * math.log(2))      # weights 0.8 & 0.2
    assert sigma == pytest.approx(math.sqrt(0.4 ** 2 * 0.8))
    assert fused.source == "near_match" and fused.reference == "https://shop.example/p"
    for text in ("0.2 kg", "0.4 kg", "learned_estimator", "the photo's note", "near_match"):
        assert text in fused.note
    assert "fused" in how


def test_a_disagreement_beyond_the_stated_ranges_widens_the_result():
    gap = math.log(4)
    fused, _ = fuse(mass(0.400, 0.2), photo(0.100, 0.3))
    mu, sigma = log_parts(fused)
    # DerSimonian & Laird for two values: tau^2 = (gap^2 - s1^2 - s2^2) / 2.
    tau2 = (gap ** 2 - 0.2 ** 2 - 0.3 ** 2) / 2
    assert between_variance(gap, 0.2, 0.3) == pytest.approx(tau2)
    w1, w2 = 1 / (0.2 ** 2 + tau2), 1 / (0.3 ** 2 + tau2)
    assert mu == pytest.approx((w1 * math.log(0.4) + w2 * math.log(0.1)) / (w1 + w2))
    assert sigma == pytest.approx(math.sqrt(1 / (w1 + w2)))
    assert sigma > 0.3 and math.log(0.1) < mu - sigma / 2 < mu + sigma / 2 < math.log(0.4)


def test_an_exact_mass_keeps_its_value_and_only_a_contradiction_widens_it():
    listed = mass(0.860, 0.05, "exact_match", "as listed")
    same, how = fuse(listed, photo(0.500, 0.9))
    assert same is listed and "agrees" in how
    wide, how = fuse(listed, photo(0.100, 0.4))
    assert (math.log(8.6)) ** 2 > CONTRADICTION_Q * (0.05 ** 2 + 0.4 ** 2)
    mu, sigma = log_parts(wide)
    assert mu == pytest.approx(math.log(0.860)) and wide.source == "exact_match"
    assert sigma == pytest.approx(math.sqrt(0.05 ** 2 + between_variance(math.log(8.6), 0.05, 0.4)))
    assert "contradicts" in wide.note and "as listed" in wide.note and "0.1 kg" in wide.note
    scale = ParamEstimate(0.3, 0.0, "kg", "measured")
    assert fuse(scale, photo(0.31, 0.5))[0] is scale
    assert fuse(scale, photo(3.0, 0.2))[0].std > 0


@pytest.mark.parametrize("other", [None, photo(0.05, 1.5, "default"),
                                   ParamEstimate(0.0, 0.1, "kg", "learned_estimator")])
def test_without_a_usable_photo_estimate_the_search_mass_is_untouched(other):
    near = mass(0.250, 0.5)
    fused, how = fuse(near, other)
    assert fused is near and "unchanged" in how
