"""Container model (tracker item B26): the arithmetic & its uncertainty.

No network, no data files beyond the two small CSVs in physest/containers.
"""

import math

import pytest

from estimates.format import KNOWN_UNITS
from physest.containers import (EMPTY, FULL, UNKNOWN_FILL, ContainerError, Value,
                                com_z_at_fill, lowest_com_fill, mass_at_fill, solve)
from physest.containers import estimate, model


def test_full_bottle_from_volume_contents_and_empty_mass():
    s = solve(net_volume=750e-6, contents="water", mass_empty=0.5, fill_fraction=FULL)
    assert s["net_mass"].mean == pytest.approx(0.749, abs=0.001)
    assert s["mass"].mean == pytest.approx(1.249, abs=0.001)
    assert s.missing == {"com_z": model._NEEDS["com_z"]}  # no height given
    assert not s.warnings


def test_nothing_is_assumed_about_fill():
    # Without a fill level the total mass must stay unknown, not default to full.
    s = solve(net_mass=0.34, mass_empty=0.05)
    assert "mass" not in s.values and "mass" in s.missing
    assert mass_at_fill(s, FULL).mean == pytest.approx(0.39)
    assert mass_at_fill(s, EMPTY).mean == pytest.approx(0.05)
    unknown = mass_at_fill(s, UNKNOWN_FILL)
    assert unknown.mean == pytest.approx(0.05 + 0.17)
    assert unknown.std == pytest.approx(0.34 / math.sqrt(12))


@pytest.mark.parametrize("given, want", [
    # gross & empty known -> contents & fill
    (dict(mass=0.9, mass_empty=0.5, net_mass=0.8), {"contents_mass": 0.4, "fill_fraction": 0.5}),
    # gross & contents known -> the shell
    (dict(mass=0.39, net_mass=0.34, fill_fraction=1.0), {"mass_empty": 0.05}),
    # net mass & volume -> density
    (dict(net_mass=0.92, capacity=1e-3), {"density": 920.0}),
    # net mass & density -> capacity
    (dict(net_mass=0.5, density=1000.0), {"capacity": 5e-4}),
])
def test_solves_for_whatever_is_missing(given, want):
    s = solve(**given)
    for name, value in want.items():
        assert s[name].mean == pytest.approx(value)


def test_uncertainty_adds_in_quadrature_for_independent_inputs():
    s = solve(mass_empty=(0.5, 0.03), net_mass=(0.75, 0.04), fill_fraction=FULL)
    assert s["mass"].std == pytest.approx(0.05)  # sqrt(0.03^2 + 0.04^2)


def test_shared_uncertainty_is_counted_once():
    # shell = 0.2 x net, total = shell + net = 1.2 x net. The doubt about net
    # is shared, so the total's std is 1.2 x net's std, NOT sqrt(0.2^2 + 1).
    s = solve(net_mass=(1.0, 0.1), fill_fraction=FULL,
              allowance=lambda net: (0.2 * net, 0.0, "one fifth"))
    assert s["mass"].mean == pytest.approx(1.2)
    assert s["mass"].std == pytest.approx(0.12, rel=1e-4)


def test_allowance_is_only_a_last_resort():
    calls = []
    def allowance(net):
        calls.append(net)
        return 0.1, 0.01, "allowance"
    s = solve(net_mass=0.3, mass_empty=0.07, fill_fraction=FULL, allowance=allowance)
    assert s["mass_empty"].mean == 0.07 and not calls
    s = solve(net_mass=0.3, fill_fraction=FULL, allowance=allowance)
    assert s["mass_empty"].how == "allowance"
    assert s["mass"].mean == pytest.approx(0.4) and s["mass"].std == pytest.approx(0.01)


def test_allowance_is_asked_with_water_mass_for_a_volume_label():
    seen = []
    def allowance(net):
        seen.append(net)
        return 0.03, 0.0, "x"
    solve(net_volume=500e-6, contents="olive oil", fill_fraction=FULL, allowance=allowance)
    assert seen[0] == pytest.approx(0.5)  # 500 ml as 500 g, not 459 g of oil


def test_contradicting_inputs_are_reported():
    # A 12-pack's weight next to one item's contents.
    s = solve(net_mass=0.34, mass=4.0, mass_empty=0.05, fill_fraction=1.0)
    assert any("disagree" in w for w in s.warnings)
    s = solve(mass=0.2, net_mass=0.34, fill_fraction=1.0)
    assert any("negative" in w for w in s.warnings)


def test_unknown_contents_give_a_warning_not_a_density():
    s = solve(net_volume=1e-3, contents="unobtainium")
    assert "density" in s.missing and any("unobtainium" in w for w in s.warnings)


@pytest.mark.parametrize("bad", [
    dict(net_mass=-1), dict(capacity=0), dict(fill_fraction=1.2),
    dict(capacity=1e-3, net_volume=1e-3), dict(net_mass=float("nan")),
])
def test_bad_input_raises(bad):
    with pytest.raises(ContainerError):
        solve(**bad)


def test_center_of_mass_is_central_when_empty_or_full_and_low_in_between():
    s = solve(mass_empty=0.1, net_mass=0.9, height=0.2)
    assert com_z_at_fill(s, 0.0).mean == pytest.approx(0.0)
    assert com_z_at_fill(s, 1.0).mean == pytest.approx(0.0)
    half = com_z_at_fill(s, 0.5).mean
    # shell 0.1 kg at 0.10 m, contents 0.45 kg at 0.05 m -> 0.0591 m; minus 0.10
    assert half == pytest.approx((0.1 * 0.1 + 0.45 * 0.05) / 0.55 - 0.1)
    assert half < 0


def test_lowest_center_of_mass_fill_matches_a_scan():
    e, n = 0.1, 0.9
    best = min((model.com_z_offset(e, f * n, f, 1.0), f) for f in
               [i / 10000 for i in range(10001)])[1]
    assert lowest_com_fill(e, n) == pytest.approx(best, abs=1e-3)


def test_com_z_carries_uncertainty_from_the_fill():
    s = solve(mass_empty=0.1, net_mass=0.9, height=0.2)
    assert com_z_at_fill(s, (0.5, 0.1)).std > 0
    assert com_z_at_fill(s, 0.5).std == 0


def test_shared_estimate_uses_the_reserved_names_and_units():
    s = solve(net_volume=500e-6, contents="water", fill_fraction=FULL, height=0.2,
              allowance=lambda net: (0.03, 0.01, "allowance for a plastic bottle"))
    params = estimate.to_params(s, "exact_match", reference="https://example.com/p")
    assert set(params) == {"mass", "mass_empty", "capacity", "fill_fraction", "com_z"}
    for name, p in params.items():
        assert p.units == KNOWN_UNITS[name]
    # Given on the page -> the page's source; resting on a table -> a table value.
    assert params["capacity"].source == "exact_match"
    assert params["mass_empty"].source == "material_table"
    assert params["mass"].source == "material_table"
    assert "fao.org" in params["mass"].reference
    obj = estimate.to_object_estimate("bottle", s, "exact_match")
    assert obj.params["mass"].mean == pytest.approx(0.5295, abs=1e-3)


def test_value_rejects_bad_numbers():
    with pytest.raises(ContainerError):
        Value(1.0, -0.1)
    with pytest.raises(ContainerError):
        Value(True)
