"""C30, step 1: the Drake shove agrees with MuJoCo's on an easy push, & the box rule reads as documented."""

import numpy as np
import pytest

from payoff.bench_c30 import BOXES, KIND, beliefs, test_pushes as five_pushes
from payoff.env import BOX_QUAT, BOX_XY, Simulator, initial_state, pusher_start, yaw_of

SIZE = (0.2, 0.12, 0.06)


def shove(params, force):
    drake = pytest.importorskip("payoff.shove_drake", reason="needs the slide group", exc_type=ImportError)
    sim = Simulator(1, SIZE)
    start = initial_state(sim.model_with(params))[None]
    point = pusher_start(start, np.array([[1.0, 0.0]]), np.zeros(1), SIZE)
    push = np.array([[force, 0.0]])
    here = sim.push(sim.model_with(params), start, point, push)[0]
    here = np.array([*here[BOX_XY], yaw_of(here[BOX_QUAT])])
    sim.close()
    there = drake.DrakeShove(SIZE, params).push((0, 0, 0), point[0], push[0], settle=True)
    return here, there


def test_both_engines_agree_on_a_straight_shove_and_weight_matters():
    middle = {"friction": 0.2, "com_x": 0.0, "com_y": 0.0}
    light, light_there = shove({**middle, "mass": 0.4}, 3.0)
    heavy, heavy_there = shove({**middle, "mass": 0.6}, 3.0)
    assert 0.1 < light[0] < 0.4
    assert np.linalg.norm(light[:2] - light_there[:2]) < 0.02 and np.linalg.norm(heavy[:2] - heavy_there[:2]) < 0.02
    assert light[0] > 1.5 * heavy[0] and light_there[0] > 1.5 * heavy_there[0]


def test_drake_box_with_an_off_center_weight_turns_the_same_way():
    here, there = shove({"friction": 0.2, "mass": 0.4, "com_x": 0.0, "com_y": 0.015}, 3.0)
    assert there[2] > 0.1        # the force passes to the right of the weight, so the box turns left
    assert abs(here[2] - there[2]) < 0.1
    assert np.linalg.norm(here[:2] - there[:2]) < 0.02


def test_the_first_package_word_decides():
    first = lambda words: KIND.search(words).group(1)  # noqa: E731
    assert first("thin printed cardboard retail box with a plastic bag inside") in BOXES
    assert first("plastic bag holding a small box") not in BOXES
    assert KIND.search("corrugated cardboard only") is None


def test_only_the_named_number_is_wrong():
    true = {"friction": 0.2, "mass": 0.4, "com_x": 0.01, "com_y": 0.0}
    rows = beliefs(true, 2.0, 1)
    assert rows["weight x or / 1.5"] == {**true, "mass": pytest.approx(0.6)}
    assert rows["friction x or / 1.5"] == {**true, "friction": pytest.approx(0.3)}
    assert rows["weight as Part B's real misses"] == {**true, "mass": 0.8}


def test_drake_never_brakes_harder_than_friction_allows():
    """A light box shoved hard. With Drake's "lagged" contact this one stopped after 10 cm instead of 60."""
    DrakeShove = pytest.importorskip("payoff.shove_drake", reason="needs the slide group", exc_type=ImportError).DrakeShove
    size, true = (0.085, 0.08, 0.04), {"friction": 0.236, "mass": 0.102, "com_x": 0.0014, "com_y": 0.0105}
    sim, drake = Simulator(1, size), DrakeShove(size, true)
    push = five_pushes(sim)
    beyond = []

    def watch(_):
        found = drake.plant.get_contact_results_output_port().Eval(drake.context)
        for i in range(found.num_point_pair_contacts()):
            c = found.point_pair_contact_info(i)
            if "world" in [drake.plant.get_body(b).name() for b in (c.bodyA_index(), c.bodyB_index())]:
                x, y, z = c.contact_force()
                beyond.append(np.hypot(x, y) - true["friction"] * abs(z))
    drake.simulator.set_monitor(watch)
    start = np.tile(initial_state(sim.base), (3, 1))
    there = np.array([drake.push((0, 0, 0), p, f)[:2] for p, f in zip(push.pusher_xy[:3], push.force_xy[:3])])
    here = sim.push(sim.model_with(true), start, push.pusher_xy[:3], push.force_xy[:3])[:, 1:3]
    assert len(beyond) > 1000 and max(beyond) < 0.05   # N
    assert np.linalg.norm(there - here, axis=1).max() < 0.05 and np.linalg.norm(there[2]) > 0.3
