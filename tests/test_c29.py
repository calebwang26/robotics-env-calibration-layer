"""C29's slide task, second engine & learner. Skipped unless the optional packages are installed:
uv run --group slide python -m pytest tests/test_c29.py"""

import math
import pickle

import numpy as np
import pytest

pytest.importorskip("gymnasium_robotics", reason="needs `uv sync --group slide`")
pytest.importorskip("pydrake", reason="needs `uv sync --group slide` (no Windows package)")

from payoff import slide_drake  # noqa: E402
from payoff.slide_drake import DrakeSlide  # noqa: E402
from payoff.slide_env import (FENCE, FILM_DIM, GUESS, HAND_START, OBS_DIM, PUCK, STEPS, TARGET,  # noqa: E402
                              TARGET_X, TEST_PUSHES, MujocoSlide, draw_task, film, hit)
from payoff.slide_train import SPREAD, Agent, Worlds, film_numbers, fit, score, train  # noqa: E402

G = 9.81
STRAIGHT = ((0.1, 0.0), 0.0, 1.0, 4)


@pytest.fixture(scope="module")
def mujoco_world():
    return MujocoSlide()


@pytest.fixture(scope="module")
def drake_world():
    return DrakeSlide()


@pytest.fixture(scope="module")
def worlds(mujoco_world, drake_world):
    return {"mujoco": mujoco_world, "drake": drake_world}


def slide(world, plan=STRAIGHT):
    return float(np.linalg.norm(hit(world, *plan, total=STEPS)[-1, PUCK][:2] - HAND_START - plan[0]))


def braking(world):
    """The free puck's loss of speed after a hit, m/s^2."""
    x = hit(world, *STRAIGHT, total=STEPS)[:, 3]
    v = np.diff(x) / 0.04
    late = np.flatnonzero((v > 0.15) & (np.arange(len(v)) > 5))
    return float(-np.polyfit(late * 0.04, v[late], 1)[0])


def test_same_start_in_both_engines(worlds):
    a, b = worlds["mujoco"].reset(11), worlds["drake"].reset(11)
    assert a.shape == b.shape == (OBS_DIM,)
    assert np.abs(a - b).max() < 0.006  # the arm is not perfectly still when an episode starts
    puck, target = draw_task(11)
    np.testing.assert_allclose(a[PUCK][:2], puck, atol=1e-4)
    np.testing.assert_allclose(b[TARGET][:2], target, atol=1e-6)
    assert TARGET_X[0] <= target[0] <= TARGET_X[1]


def test_free_puck_brakes_by_the_friction_formula():
    for make in (MujocoSlide, DrakeSlide):
        for friction in (0.08, 0.15):
            assert braking(make(friction)) == pytest.approx(friction * G, rel=0.06), make.__name__


def test_the_hand_moves_alike_in_free_space(worlds):
    """Puck out of the way; also at arm's length, where the arm pulls back."""
    paths = {}
    for name, world in worlds.items():
        world.place([1.0, 1.1], [1.4, 0.75])
        paths[name] = np.array([world.step([0.8, -0.5] if t < 12 else [0, 0.3])[:2] for t in range(20)])
    assert np.abs(paths["mujoco"] - paths["drake"]).max() < 0.02


def test_the_fence_holds(worlds):
    for world in worlds.values():
        world.place([1.0, 1.1], [1.4, 0.75])
        assert max(world.step([1, 0])[0] for _ in range(25)) < FENCE + 0.01


def test_setting_numbers_does_not_disturb_the_hand():
    """mj_setConst alone would shift the weld that drags it."""
    a, b = MujocoSlide(), MujocoSlide()
    b.set_numbers(0.2, 5.0)
    b.set_numbers(**GUESS)
    np.testing.assert_array_equal(hit(a, *STRAIGHT, total=20), hit(b, *STRAIGHT, total=20))
    assert b.model.dof_M0[b.model.body_dofadr[b.body]] == pytest.approx(2.0)


def test_friction_matters_far_more_than_mass():
    """On a full-speed hit, where mass shows most: 2.5 cm in MuJoCo."""
    for make in (MujocoSlide, DrakeSlide):
        base = slide(make())
        by_friction, by_mass = base - slide(make(0.15)), abs(slide(make(mass=3.0)) - base)
        assert by_friction > 0.08 and by_mass < by_friction / 3


def test_friction_in_drake_never_exceeds_its_limit():
    """At every physics step & every contact, during the hit too. Drake's "lagged" setting breaks this during hits,
    though not while the puck slides freely."""
    friction = 0.0667
    world = DrakeSlide(friction, 1.4)
    contacts, fingers, worst = world.plant.get_contact_results_output_port(), world.sliders[-1].child_body().index(), {}

    def look(_):
        found = contacts.Eval(world.context)
        for i in range(found.num_point_pair_contacts()):
            c = found.point_pair_contact_info(i)
            force, normal = c.contact_force(), c.point_pair().nhat_BA_W
            press = abs(force @ normal)
            by_hand = fingers in (c.bodyA_index(), c.bodyB_index())
            limit = (1.0 if by_hand else friction) * press
            if press > 1e-3:
                share = np.linalg.norm(force - (force @ normal) * normal) / limit
                worst[by_hand] = max(share, worst.get(by_hand, 0))

    world.simulator.set_monitor(look)
    hit(world, *STRAIGHT, total=STEPS)
    hit(world, (0.09, -0.03), -math.atan2(3, 9), 1.0, 6, total=STEPS)
    assert set(worst) == {False, True} and max(worst.values()) < 1.001


def test_drake_hits_barely_depend_on_the_time_step(monkeypatch):
    """The test pushes end where a 4 times finer step puts them, & the puck doesn't rock. In 225 hits on five pucks
    the error against a step 8 times finer was 0.7 cm (median) & at most 5.9 cm."""
    ends = []
    for step in (slide_drake.TIME_STEP, slide_drake.TIME_STEP / 4):
        monkeypatch.setattr(slide_drake, "TIME_STEP", step)
        world = DrakeSlide()
        paths = np.array([hit(world, *push, total=STEPS) for push in TEST_PUSHES])
        assert np.abs(paths[:, :, 11:13]).max() < 0.03  # rad
        ends.append(paths[:, -1, PUCK][:, :2])
    apart = np.linalg.norm(ends[0] - ends[1], axis=1)
    assert np.median(apart) < 0.02 and apart.max() < 0.04


def test_fit_finds_friction_and_contact(mujoco_world):
    found = fit(film(MujocoSlide(0.14, 1.4, 0.009), np.random.default_rng(3)), mujoco_world)
    mujoco_world.set_numbers(**GUESS)
    assert found["friction"] == pytest.approx(0.14, rel=0.1)
    assert found["contact"] == pytest.approx(0.009, rel=0.25)


def test_arm_3_starts_out_acting_like_the_starting_policy():
    plain = Agent()
    reading = Agent(films=True).load(plain.nets.state_dict())
    obs, films = np.random.default_rng(0).normal(size=(5, OBS_DIM)).astype(np.float32), np.ones((5, FILM_DIM), np.float32)
    np.testing.assert_allclose(plain.act(obs), reading.act(obs, films), atol=1e-6)


@pytest.mark.parametrize("films", [False, True])
def test_a_short_training_repeats_exactly(films, monkeypatch):
    monkeypatch.setattr("payoff.slide_train.FIRST_FILMS", 2)
    monkeypatch.setattr("payoff.slide_train.WARM_UP", 2)
    runs = [train(Worlds(spread=("even", SPREAD), films=films), 300, 1, checks=1, check_episodes=2) for _ in range(2)]
    assert runs[0]["updates"] > 0
    for k, v in runs[0]["weights"].items():
        assert (v == runs[1]["weights"][k]).all()
    agent = Agent(films).load(runs[0]["weights"])
    seen = film_numbers(np.zeros((5, 9, 2))) if films else None
    assert score(agent, DrakeSlide(), 1, films=seen).shape == (1,)


def test_a_simulator_sent_to_another_process_stays_the_same():
    """gymnasium's own way of copying brings back the stock scene, without any message."""
    world = MujocoSlide(0.15, 1.4, 0.008)
    ends = [hit(w, (0.1, 0), 0.0, 1.0, 3, total=STEPS)[-1, PUCK] for w in (world, pickle.loads(pickle.dumps(world)))]
    np.testing.assert_array_equal(*ends)
