"""Tests for scenes/restitution.py (tracker item B25): the mapping from a
coefficient of restitution to MuJoCo contact settings, checked by actually
dropping things in the simulator. No network, a few seconds in total."""

import math

import pytest

from scenes.restitution import (
    GRAVITY,
    MAX_RESTITUTION,
    MIN_RESTITUTION,
    bounce_contact,
    contact_time_factor,
    damping_ratio_for,
    drop_test,
    predicted_restitution,
    restitution_of,
)

FINE = dict(timestep=1e-4, contact_time=2e-3)   # a well-resolved, short contact


# --- the formula ---------------------------------------------------------------

def test_formula_end_points():
    assert restitution_of(0.0) == 1.0                              # no damper: perfect bounce
    assert restitution_of(1.0) == pytest.approx(math.exp(-2))      # "critical" still bounces
    assert contact_time_factor(0.0) == pytest.approx(math.pi)      # half an oscillation


def test_formula_falls_steadily_and_is_continuous_at_critical_damping():
    zetas = [i / 50 for i in range(0, 200)]
    values = [restitution_of(z) for z in zetas]
    assert all(a > b for a, b in zip(values, values[1:]))
    assert restitution_of(1 - 1e-6) == pytest.approx(restitution_of(1 + 1e-6), abs=1e-5)


def test_formula_differs_from_the_textbook_half_cycle_one():
    # The half-cycle formula assumes the contact can pull. For zeta = 0.59 it
    # says 0.10; a contact that only pushes gives 0.25.
    zeta = 0.5912
    assert math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2)) == pytest.approx(0.10, abs=0.002)
    assert restitution_of(zeta) == pytest.approx(0.253, abs=0.002)


@pytest.mark.parametrize("e", [0.02, 0.1, 0.135, 0.3, 0.5, 0.7, 0.9, 0.99])
def test_inverse_round_trips(e):
    assert restitution_of(damping_ratio_for(e)) == pytest.approx(e, abs=1e-9)


@pytest.mark.parametrize("bad", [0.0, 0.01, 1.0, 1.2, -0.3])
def test_out_of_range_restitution_is_refused(bad):
    with pytest.raises(ValueError, match="restitution must be between"):
        damping_ratio_for(bad)
    assert MIN_RESTITUTION == 0.02 and MAX_RESTITUTION == 0.99


# --- the settings --------------------------------------------------------------

def test_settings_are_in_mujoco_direct_format_with_constant_impedance():
    c = bounce_contact(0.5, timestep=0.001)
    assert c.solref[0] < 0 and c.solref[1] < 0
    assert c.solimp[0] == c.solimp[1] == c.impedance
    assert c.contact_time == pytest.approx(0.010)                  # 10 steps by default
    assert c.damping == pytest.approx(2 * c.damping_ratio * math.sqrt(c.stiffness))
    assert set(c.attributes()) == {"solref", "solimp"}
    assert c.resting_penetration() == pytest.approx(0.05 * GRAVITY / c.stiffness)


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="timestep"):
        bounce_contact(0.5, timestep=0)
    with pytest.raises(ValueError, match="under 2 time steps"):
        bounce_contact(0.5, timestep=0.005, contact_time=0.006)
    with pytest.raises(ValueError, match="impedance"):
        bounce_contact(0.5, timestep=0.001, impedance=1.0)
    with pytest.raises(ValueError, match="impact_speed"):
        bounce_contact(0.5, timestep=0.001, impact_speed=0)


def test_prediction_without_gravity_is_the_formula():
    for e in (0.1, 0.5, 0.9):
        c = bounce_contact(e, **FINE)
        assert predicted_restitution(c, 1.0, gravity=0.0) == pytest.approx(e, abs=0.002)


def test_gravity_costs_bounce_and_more_so_for_slow_long_contacts():
    slow = bounce_contact(0.3, timestep=0.005)                     # 50 ms contact
    assert predicted_restitution(slow, 2.4) < 0.3
    assert predicted_restitution(slow, 0.5) < predicted_restitution(slow, 2.4)


def test_speed_correction_restores_the_target_in_the_prediction():
    c = bounce_contact(0.3, timestep=0.002, impact_speed=2.0)
    assert predicted_restitution(c, 2.0) == pytest.approx(0.3, abs=0.003)
    assert c.restitution == 0.3


def test_slow_impacts_need_more_correction_than_fast_ones():
    slow = bounce_contact(0.2, timestep=0.005, impact_speed=0.3)
    fast = bounce_contact(0.2, timestep=0.005, impact_speed=2.4)
    assert slow.damping_ratio < fast.damping_ratio < damping_ratio_for(0.2)


# --- verified in MuJoCo --------------------------------------------------------

@pytest.mark.parametrize("e", [0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
def test_drop_in_mujoco_matches_the_target(e):
    result = drop_test(bounce_contact(e, **FINE), drop_height=0.30, timestep=1e-4)
    assert result["e_height"] == pytest.approx(e, abs=0.03)
    assert result["e_speed"] == pytest.approx(result["e_height"], abs=0.02)
    assert result["contact_steps"] >= 15


def test_mujoco_bounce_does_not_depend_on_mass():
    c = bounce_contact(0.5, **FINE)
    got = [drop_test(c, 0.30, 1e-4, mass=m)["e_height"] for m in (0.001, 0.1, 10.0)]
    assert max(got) - min(got) < 1e-3


def test_settings_on_the_geom_with_priority_match_an_explicit_pair():
    c = bounce_contact(0.5, **FINE)
    pair = drop_test(c, 0.30, 1e-4, use_pair=True)["e_height"]
    geom = drop_test(c, 0.30, 1e-4, use_pair=False)["e_height"]
    assert geom == pytest.approx(pair, abs=1e-3)


def test_box_landing_flat_bounces_like_the_sphere_but_tilted_does_not():
    c = bounce_contact(0.5, **FINE)
    flat = drop_test(c, 0.30, 1e-4, shape="box")["e_height"]
    tilted = drop_test(c, 0.30, 1e-4, shape="box", tilt_deg=20)["e_height"]
    assert flat == pytest.approx(0.5, abs=0.03)
    assert tilted < 0.4                      # the corner hit turns falling speed into spin


def test_too_few_steps_per_contact_is_visibly_wrong():
    # Documented failure: 2 steps per contact loses about 0.2 of a 0.5 target.
    v = math.sqrt(2 * GRAVITY * 0.30)
    c = bounce_contact(0.5, timestep=1e-3, steps_per_contact=2, impact_speed=v)
    assert abs(drop_test(c, 0.30, 1e-3)["e_height"] - 0.5) > 0.1


def test_scene_builder_time_step_needs_the_speed_correction():
    # At 5 ms (the scene builder's step) the plain mapping loses a low bounce
    # entirely; with the speed correction it comes back to within 0.08.
    v = math.sqrt(2 * GRAVITY * 0.30)
    plain = drop_test(bounce_contact(0.2, timestep=0.005), 0.30, 0.005)["e_height"]
    fixed = drop_test(bounce_contact(0.2, timestep=0.005, impact_speed=v), 0.30, 0.005)["e_height"]
    assert plain < 0.05
    assert fixed == pytest.approx(0.2, abs=0.08)
