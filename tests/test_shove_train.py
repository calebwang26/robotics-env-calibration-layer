"""C30's learner (payoff/shove_train.py): the worlds, the inputs & the two engines behind one interface."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pydrake")

from payoff import shove_train as st  # noqa: E402
from payoff import train_push as tp  # noqa: E402
from payoff.env import BOX_XY, yaw_of, BOX_QUAT  # noqa: E402

SIZE = (0.2, 0.14, 0.07)
TRUE = {"friction": 0.25, "mass": 0.6, "com_x": 0.01, "com_y": -0.008}
WIDE = {"mass": ["even", 0.03, 3.0], "friction": ["bell", 0.327, 0.55], "com": [0.0, 0.0, 0.07]}
DEFAULT = {"mass": ["bell", 0.45, 0.0], "friction": ["bell", 0.327, 0.0], "com": [0.0, 0.0, 0.0]}


def test_an_overwritten_world_is_the_same_as_a_new_one():
    sim = st.BoxSim(SIZE)
    sim.worlds([{"friction": 0.9, "mass": 2.0, "com_x": 0.0, "com_y": 0.0}])
    old, new = sim.worlds([TRUE])[0], sim.model_with(TRUE)
    push = st.test_pushes(sim)
    start = np.tile(sim.start, (5, 1))
    ends = [sim.push(m, start, push.pusher_xy, push.force_xy) for m in (old, new)]
    np.testing.assert_allclose(*ends, atol=1e-9)
    assert np.abs(ends[0][:, BOX_XY]).max() > 0.01   # the box did move


def test_draws_follow_the_spec():
    rng = np.random.default_rng(0)
    w = st.draw({"mass": ["bell", 0.5, 0.4], "friction": ["even", 0.1, 0.4], "com": [0.05, 0.0, 0.03]}, SIZE, 4000, rng)
    mass, friction, x = (np.array([p[k] for p in w]) for k in ("mass", "friction", "com_x"))
    assert np.median(mass) == pytest.approx(0.5, rel=0.04) and np.log(mass).std() == pytest.approx(0.4, rel=0.05)
    assert friction.min() >= 0.1 and friction.max() <= 0.4 and np.median(friction) == pytest.approx(0.2, rel=0.05)
    assert x.mean() == pytest.approx(0.05 * SIZE[0], rel=0.1)
    assert st.draw(st.exact(TRUE, SIZE), SIZE, 1, rng)[0] == pytest.approx(TRUE)


def test_more_inputs_change_nothing_at_first():
    n = tp.OBS_DIM + st.SIZES
    weights = tp.Policy(n).state_dict()
    wide = tp.load_policy(st.widened(weights, n + tp.TEST_DIM))
    obs = np.random.default_rng(0).normal(size=(5, n + tp.TEST_DIM)).astype(np.float32)
    np.testing.assert_allclose(wide.act(obs)[0], tp.load_policy(weights).act(obs[:, :n])[0], atol=1e-6)


@pytest.mark.parametrize("pushes", [1, 2, 3])
def test_training_is_repeatable_and_both_engines_can_score(pushes):
    start = st.train(None, DEFAULT, 512 * pushes, 1, pushes, checks=1, check_episodes=16)
    made = [st.train(SIZE, WIDE, 512 * pushes, 1, pushes, start, films=True, checks=1, check_episodes=4, bank_size=64) for _ in range(2)]
    for k, v in made[0]["weights"].items():
        assert (v == made[1]["weights"][k]).all()
    goals = st.targets(3, np.random.default_rng(0))
    film = np.zeros(tp.TEST_DIM, np.float32)
    for engine in ("drake", "mujoco"):
        d = st.score(made[0]["weights"], engine, SIZE, TRUE, goals, 5, pushes, 3 - pushes, film)
        assert d.shape == (3, 4 - pushes) and np.isfinite(d).all()
        again = st.score(made[0]["weights"], engine, SIZE, TRUE, goals, 5, pushes, 0, film)
        np.testing.assert_allclose(again[:, 0], d[:, 0], atol=1e-9)


def test_the_film_is_the_same_kind_of_thing_in_both_engines():
    films = {}
    for engine in ("drake", "mujoco"):
        sim, model, _ = st.reality(engine, SIZE, TRUE)
        films[engine] = st.film(sim, model, 1, np.random.default_rng(0))[0]
        assert films[engine].shape == (5, 25, 3)
    apart = np.linalg.norm(films["drake"][:, -1, :2] - films["mujoco"][:, -1, :2], axis=1)
    moved = np.linalg.norm(films["mujoco"][:, -1, :2], axis=1)
    assert moved.max() > 0.05 and np.median(apart) < 0.03


def test_a_tipped_box_is_lost():
    box = st.DrakeBox(SIZE, TRUE)
    assert np.isnan(box.state((0.1, 0.0, 0.3, 1.0))).all()
    fine = box.state((0.1, 0.2, 0.3, 0.0))
    assert fine[BOX_XY] == pytest.approx([0.1, 0.2]) and yaw_of(fine[BOX_QUAT]) == pytest.approx(0.3)


def test_the_fit_does_not_get_stuck():
    """A Rubik's cube, for which a single search ended at 1.8 times the weight."""
    size, true = (0.057, 0.057, 0.057), {"friction": 0.25, "mass": 0.094, "com_x": -0.0096, "com_y": 0.004}
    sim = st.BoxSim(size)
    seen = st.film(sim, sim.model_with(true), 1, np.random.default_rng(7))[0]
    found = st.fit(sim, replace(st.test_pushes(sim), seen=seen), 7)
    assert found["mass"] == pytest.approx(true["mass"], rel=0.15)
    assert found["mass"] * found["friction"] == pytest.approx(true["mass"] * true["friction"], rel=0.15)
