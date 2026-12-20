"""Tests for the C3 rerun with real center-of-mass offsets (tracker item B23).
No dataset needed: the "real objects" here are made up.

Run with: uv run python -m pytest tests/test_payoff_shape_com.py
"""

import numpy as np
import pytest

from payoff import shape_com
from payoff.env import BOX_SIZE, Simulator
from payoff.planner import PlannerConfig
from physest.geometry import spread

TINY = PlannerConfig(population=24, iterations=3, n_elite=5)
OBJECTS = [
    {"id": "1", "category": "Hammer", "true": (0.20, 0.01), "shape": (0.05, 0.0)},
    {"id": "2", "category": "Cup", "true": (0.01, -0.02), "shape": (0.01, -0.02)},
]


@pytest.fixture(scope="module")
def sim():
    simulator = Simulator(nthread=1)
    yield simulator
    simulator.close()


def test_fractions_use_the_longest_then_the_middle_side():
    # Sides 2, 10 & 6 cm: the 10 cm side (y) maps to the box's x, the 6 cm
    # side (z) to the box's y. Offsets are measured from the mesh's box center.
    record = {"id": "9", "category": "Spoon", "com_xray": [0.001, 0.012, -0.004]}
    row = {"mesh_size_m": [0.02, 0.10, 0.06], "com_mesh_box": [0.0, 0.002, 0.002],
           "com_mesh": [0.0, 0.007, 0.002], "size_mismatch": False}
    obj = shape_com.object_fractions(record, row)
    assert obj["true"] == pytest.approx(((0.012 - 0.002) / 0.10, (-0.004 - 0.002) / 0.06))
    assert obj["shape"] == pytest.approx(((0.007 - 0.002) / 0.10, 0.0))
    assert obj["id"] == "9" and obj["category"] == "Spoon"


def test_offsets_scale_to_the_box_and_stay_inside_it():
    assert shape_com.offsets_m((0.1, -0.25)) == pytest.approx((0.012, -0.02))
    # Beyond 45% of the side the scene builder would refuse the value.
    assert shape_com.offsets_m((0.9, 0.0))[0] == pytest.approx(0.45 * BOX_SIZE[0])


def test_estimate_takes_the_center_of_mass_from_the_named_source():
    true = {"mass": 0.5, "friction": 0.4, "com_x": 0.024, "com_y": 0.0008}
    luck = {"mass": 0.3, "friction": -0.5}
    by_com = {c.com: c for c in shape_com.CONDITIONS[:3]}
    est, mass_log = shape_com.make_shape_estimate(by_com["true"], true, luck, OBJECTS[0])
    assert est.params["com_x"].mean == 0.024 and est.params["mass"].mean == 0.5
    assert mass_log is None
    est, _ = shape_com.make_shape_estimate(by_com["center"], true, luck, OBJECTS[0])
    assert est.params["com_x"].mean == 0.0 and est.params["com_x"].source == "default"
    est, _ = shape_com.make_shape_estimate(by_com["shape"], true, luck, OBJECTS[0])
    assert est.params["com_x"].mean == pytest.approx(0.05 * 0.12)
    assert est.params["com_x"].std == pytest.approx(spread.COM_STD_FRACTION_LONGEST * 0.12)
    assert est.params["com_y"].std == pytest.approx(spread.COM_STD_FRACTION_OTHER * 0.08)
    assert est.params["com_x"].note.startswith("geometry:")
    # The in-context rows get the same wrong mass whatever the center of mass.
    wrong = [shape_com.make_shape_estimate(c, true, luck, OBJECTS[0])[0].params["mass"].mean
             for c in shape_com.CONDITIONS[3:]]
    assert wrong[0] == wrong[1] == wrong[2] != 0.5


def test_episode_uses_the_real_objects_offset_and_is_repeatable(sim):
    a = shape_com.run_episode(sim, 0, OBJECTS, config=TINY)
    b = shape_com.run_episode(sim, 0, OBJECTS, config=TINY)
    assert a == b
    assert a["object"] == "1" and a["true"]["com_x"] == pytest.approx(0.20 * 0.12)
    assert shape_com.run_episode(sim, 1, OBJECTS, config=TINY)["object"] == "2"
    assert set(a["conditions"]) == {c.name for c in shape_com.CONDITIONS}
    believed = a["conditions"][shape_com.CONDITIONS[2].name]["believed"]
    assert believed["com_x"] == pytest.approx(0.05 * 0.12)


def test_a_perfect_shape_prediction_scores_exactly_like_the_truth(sim):
    # Object 2's shape prediction equals its truth, so with mass & friction
    # known the "shape" row must plan & land exactly as the "true" row does.
    r = shape_com.run_episode(sim, 1, OBJECTS, config=TINY)["conditions"]
    true, shape = r[shape_com.CONDITIONS[0].name], r[shape_com.CONDITIONS[2].name]
    assert shape["open_pos"] == true["open_pos"] and shape["closed_pos"] == true["closed_pos"]


def test_tables_print_from_made_up_results(sim):
    results = shape_com.run_experiment(range(2), OBJECTS, config=TINY)
    assert [r["seed"] for r in results] == [0, 1]
    text = shape_com.comparison_table(results)
    assert text.count("\n") == 1 + len(shape_com.COMPARISONS)
    summary = shape_com.offsets_summary(OBJECTS)
    assert "X-ray-derived" in summary and "14.4%" in summary
