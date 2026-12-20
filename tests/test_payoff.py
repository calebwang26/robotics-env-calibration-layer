"""Tests for the payoff experiment (tracker item C3). Tiny settings, no network.

Run with: uv run python -m pytest tests/test_payoff.py
"""

import math

import mujoco
import numpy as np
import pytest

from payoff import metrics
from payoff.env import (BOX_QUAT, BOX_SIZE, BOX_XY, LOST_DISTANCE, MAX_FORCE, N_STATE,
                        PUSHER_BOX_FRICTION, PUSHER_RADIUS, PUSHER_XY, START_GAP, Simulator,
                        box_error, distance_to_box, initial_state, pusher_blocked, pusher_start,
                        yaw_of)
from payoff.experiment import (CONDITIONS, DEFAULT_MASS_MEDIAN, TRUE_PRIOR, Condition,
                               make_belief, make_estimate, mass_sigma, run_episode,
                               run_experiment, sample_episode)
from payoff.planner import (G, Belief, PlannerConfig, commands_from, cost_of, evaluate, execute,
                            plan, run_closed_loop, run_open_loop, wrap_angle)
from payoff.run import comparison_table, main, results_table

TINY = PlannerConfig(population=24, iterations=3, n_elite=5)
BOX = {"friction": 0.4, "mass": 0.5, "com_x": 0.0, "com_y": 0.0}


@pytest.fixture(scope="module")
def sim():
    simulator = Simulator(nthread=1)
    yield simulator
    simulator.close()


def belief_for(sim, params):
    model = sim.model_with(params)
    return Belief(model, (model,), params["mass"] * G, params["friction"])


def push_once(sim, params, force=(4.0, 0.0), yaw=0.0):
    """Push a box at the origin from behind (-x side). Returns the state after."""
    model = sim.model_with(params)
    state = initial_state(model, box_yaw=yaw)[None, :]
    along = np.array([[1.0, 0.0]])
    start = pusher_start(state, along, np.zeros(1))
    return sim.push(model, state, start, np.array([force]))[0]


# --- the pushing world -------------------------------------------------------

def test_world_has_the_requested_box_and_a_pusher_with_its_own_friction(sim):
    params = {"friction": 0.37, "mass": 1.3, "com_x": 0.02, "com_y": -0.01}
    model = sim.model_with(params)
    box = model.body("box").id
    assert model.body_mass[box] == 1.3
    assert list(model.body_ipos[box]) == [0.02, -0.01, 0.0]
    assert model.geom_friction[model.geom("box").id, 0] == 0.37
    # The base model is untouched: each world is its own copy.
    assert sim.base.body_mass[box] == 1.0

    # Put the pusher into the box's side & the box on the table: the two
    # contacts must use their own friction values.
    data = mujoco.MjData(model)
    data.qpos[7:9] = [-0.06 - PUSHER_RADIUS + 0.001, 0.0]
    data.qpos[2] -= 1e-4  # press the box a hair into the table so they touch
    mujoco.mj_forward(model, data)
    seen = {}
    for c in data.contact:
        names = frozenset((model.geom(int(c.geom1)).name, model.geom(int(c.geom2)).name))
        seen.setdefault(names, set()).add(float(c.friction[0]))
    assert seen[frozenset(("pusher", "box"))] == {PUSHER_BOX_FRICTION}
    assert seen[frozenset(("table", "box"))] == {0.37}
    assert frozenset(("pusher", "table")) not in seen  # the pusher floats


def test_state_columns_are_where_the_code_says(sim):
    model = sim.model_with(BOX)
    state = initial_state(model, box_xy=(0.3, -0.2), box_yaw=0.7)
    assert len(state) == N_STATE
    assert list(state[BOX_XY]) == [0.3, -0.2]
    assert state[3] == pytest.approx(BOX_SIZE[2] / 2)
    assert yaw_of(state[BOX_QUAT]) == pytest.approx(0.7)
    assert list(state[PUSHER_XY]) == [100.0, 100.0]


def test_pusher_is_put_down_just_touching_the_box_at_any_angle(sim):
    rng = np.random.default_rng(0)
    n = 500
    model = sim.model_with(BOX)
    states = np.tile(initial_state(model), (n, 1))
    states[:, BOX_XY] = rng.uniform(-0.5, 0.5, (n, 2))
    yaw = rng.uniform(-np.pi, np.pi, n)
    states[:, BOX_QUAT] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], axis=1)
    angle = rng.uniform(-np.pi, np.pi, n)
    along = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    start = pusher_start(states, along, rng.uniform(-0.035, 0.035, n))
    gap = distance_to_box(states, start) - PUSHER_RADIUS
    assert np.all(gap >= START_GAP - 1e-12)       # never overlapping
    assert np.all(gap < START_GAP + 0.0045)        # & never far away
    assert not pusher_blocked(states, start).any()
    # Moving on along the push direction runs into the box.
    assert pusher_blocked(states, start + 0.02 * along).all()


def test_push_moves_the_box_the_way_it_is_pushed(sim):
    state = push_once(sim, BOX)
    assert state[BOX_XY][0] > 0.03 and abs(state[BOX_XY][1]) < 1e-6
    assert np.abs(state[10:16]).max() < 1e-3  # the box has come to rest
    assert abs(yaw_of(state[BOX_QUAT])) < 1e-6


def test_mass_friction_and_center_of_mass_all_change_the_outcome(sim):
    base = push_once(sim, BOX)[BOX_XY][0]
    assert push_once(sim, {**BOX, "mass": 1.0})[BOX_XY][0] < 0.5 * base
    assert push_once(sim, {**BOX, "friction": 0.6})[BOX_XY][0] < 0.7 * base
    left = yaw_of(push_once(sim, {**BOX, "com_y": 0.015})[BOX_QUAT])
    right = yaw_of(push_once(sim, {**BOX, "com_y": -0.015})[BOX_QUAT])
    assert left > 0.05 and right == pytest.approx(-left, rel=1e-6)


def test_batch_equals_one_by_one_and_can_mix_worlds(sim):
    worlds = [sim.model_with({**BOX, "mass": m}) for m in (0.3, 0.5, 1.0)]
    state = initial_state(worlds[0])
    states = np.tile(state, (3, 1))
    start = pusher_start(states, np.tile([1.0, 0.0], (3, 1)), np.array([0.0, 0.01, -0.01]))
    force = np.array([[4.0, 0.0], [5.0, 0.5], [6.0, -0.5]])
    together = sim.push(worlds, states, start, force)
    for i in range(3):
        alone = sim.push(worlds[i], states[i:i + 1], start[i:i + 1], force[i:i + 1])[0]
        assert np.array_equal(together[i], alone)
    # Same push in three worlds gives three different outcomes.
    same = sim.push(worlds, states, start[:1].repeat(3, 0), force[:1].repeat(3, 0))
    assert same[0, 1] > same[1, 1] > same[2, 1] > 0


def test_force_is_limited_in_size_not_direction(sim):
    huge = push_once(sim, {**BOX, "mass": 2.0}, force=(3000.0, 0.0))
    limit = push_once(sim, {**BOX, "mass": 2.0}, force=(MAX_FORCE, 0.0))
    assert np.array_equal(huge, limit)


def test_a_blocked_pusher_skips_the_push(sim):
    model = sim.model_with(BOX)
    state = initial_state(model)[None, :]
    on_the_box = np.array([[0.02, 0.0]])
    assert pusher_blocked(state, on_the_box)[0]
    after = sim.push(model, state, on_the_box, np.array([[10.0, 0.0]]))[0]
    assert after[BOX_XY] == pytest.approx([0.0, 0.0], abs=1e-6)


def test_lost_boxes_get_the_capped_error(sim):
    model = sim.model_with(BOX)
    state = initial_state(model)
    target = np.array([0.1, 0.0])
    far, tipped, broken = state.copy(), state.copy(), state.copy()
    far[BOX_XY] = [3.0, 0.0]
    tipped[3] = 0.06
    broken[5] = np.nan
    errors = box_error(np.stack([state, far, tipped, broken]), target)
    assert errors == pytest.approx([0.1, LOST_DISTANCE, LOST_DISTANCE, LOST_DISTANCE])
    # A violent push on a feather-light box really does lose it, without
    # MuJoCo quietly putting it back at the start.
    flung = push_once(sim, {**BOX, "mass": 0.002}, force=(MAX_FORCE, 0.0))
    assert box_error(flung[None, :], target)[0] == LOST_DISTANCE


# --- the planner -------------------------------------------------------------

def test_commands_aim_at_the_target_from_behind_the_box(sim):
    belief = belief_for(sim, BOX)
    state = initial_state(belief.reference, box_xy=(0.1, 0.1))[None, :]
    target = np.array([0.1, 0.4])  # straight "up" from the box
    pusher_xy, force = commands_from(np.array([[0.0, 0.0, 0.5]]), state, target, belief)
    assert pusher_xy[0, 0] == pytest.approx(0.1) and pusher_xy[0, 1] < 0.1 - 0.04
    weight = BOX["mass"] * G
    assert force[0] == pytest.approx([0.0, weight * 0.4 + (weight + 0.1 * G) * 0.5], abs=1e-9)
    # A sideways offset moves the pusher to the left of the push line (-x here).
    shifted, _ = commands_from(np.array([[0.0, 0.02, 0.5]]), state, target, belief)
    assert shifted[0, 0] == pytest.approx(0.1 - 0.02)


def test_cost_is_distance_plus_weighted_turn(sim):
    model = sim.model_with(BOX)
    state = initial_state(model, box_xy=(0.3, 0.0), box_yaw=0.2)[None, :]
    assert cost_of(state, np.array([0.0, 0.0]), 0.0, 0.05)[0] == pytest.approx(0.3 + 0.05 * 0.2)
    assert wrap_angle(3 * np.pi / 2) == pytest.approx(-np.pi / 2)


def test_with_the_true_model_the_plan_works_exactly_as_predicted(sim):
    # Planning world = real world: what the planner predicts is what happens.
    true = {"friction": 0.5, "mass": 0.8, "com_x": 0.02, "com_y": -0.01}
    belief = belief_for(sim, true)
    real = sim.model_with(true)
    state, target = initial_state(real), np.array([0.2, 0.1])
    commands, predicted = plan(sim, belief, state, target, 0.0, TINY, np.random.default_rng(0))
    assert len(commands) == 2
    final = execute(sim, real, state, commands)
    assert cost_of(final[None, :], target, 0.0, TINY.yaw_weight)[0] == pytest.approx(predicted)
    assert np.linalg.norm(final[BOX_XY] - target) < 0.03  # & even a tiny search gets close
    # Same seed, same plan.
    again, _ = plan(sim, belief, state, target, 0.0, TINY, np.random.default_rng(0))
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
               for a, b in zip(commands, again))


def test_a_wrong_model_does_worse_than_the_true_one(sim):
    errors = {"true": [], "wrong": []}
    for seed in range(6):
        true, target, _ = sample_episode(np.random.default_rng([seed, 0]))
        real = sim.model_with(true)
        state = initial_state(real)
        for name, believed in (("true", true), ("wrong", {**true, "mass": 2.5 * true["mass"]})):
            final, _ = run_open_loop(sim, real, belief_for(sim, believed), state, target, 0.0,
                                     TINY, np.random.default_rng(seed))
            errors[name].append(box_error(final[None, :], target)[0])
    assert np.mean(errors["true"]) < 0.03
    assert np.mean(errors["wrong"]) > 3 * np.mean(errors["true"])


def test_closed_loop_reuses_the_first_push_and_replans_the_second(sim):
    true = {"friction": 0.5, "mass": 0.4, "com_x": 0.0, "com_y": 0.0}
    believed = {**true, "mass": 0.6}
    real, belief = sim.model_with(true), belief_for(sim, believed)
    state, target = initial_state(real), np.array([0.25, 0.0])
    open_final, commands = run_open_loop(sim, real, belief, state, target, 0.0, TINY,
                                         np.random.default_rng(1))
    after_first = execute(sim, real, state, commands[:1])
    closed = run_closed_loop(sim, real, belief, state, target, 0.0, TINY,
                             np.random.default_rng(2), first_commands=commands)
    # The second push was planned from where the box really was after the first.
    replanned, _ = plan(sim, belief, after_first, target, 0.0, TINY,
                        np.random.default_rng(2), n_pushes=1)
    assert np.array_equal(closed, execute(sim, real, after_first, replanned))
    assert not np.array_equal(closed, open_final)


def test_uncertainty_aware_cost_is_the_average_over_the_sampled_worlds(sim):
    reference = sim.model_with(BOX)
    worlds = tuple(sim.model_with({**BOX, "mass": m}) for m in (0.3, 0.9))
    belief = Belief(reference, worlds, BOX["mass"] * G, BOX["friction"])
    state, target = initial_state(reference), np.array([0.2, 0.05])
    plans = np.random.default_rng(0).uniform([-0.3, -0.02, 0.2], [0.3, 0.02, 1.0], (5, 2, 3))
    cost, commands = evaluate(sim, belief, state, target, 0.0, plans, TINY)
    # By hand: the same commands (aimed using the reference world's
    # predictions), executed in each sampled world.
    by_hand = np.zeros(5)
    for world in worlds:
        for i in range(5):
            final = execute(sim, world, state, [(p[i], f[i]) for p, f in commands])
            by_hand[i] += cost_of(final[None, :], target, 0.0, TINY.yaw_weight)[0] / 2
    assert cost == pytest.approx(by_hand, rel=1e-12)
    # & the commands are those of ordinary planning in the reference world.
    _, plain = evaluate(sim, Belief(reference, (reference,), belief.weight, belief.friction),
                        state, target, 0.0, plans, TINY)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(commands, plain))


# --- beliefs & episodes ------------------------------------------------------

def test_episodes_are_drawn_from_the_stated_prior():
    draws = [sample_episode(np.random.default_rng([s, 0])) for s in range(400)]
    for name, (low, high) in TRUE_PRIOR.items():
        values = np.array([d[0][name] for d in draws])
        assert values.min() >= low and values.max() <= high
    log_mass = np.log([d[0]["mass"] for d in draws])
    assert np.exp(log_mass.mean()) == pytest.approx(DEFAULT_MASS_MEDIAN, rel=0.1)
    distance = np.array([np.linalg.norm(d[1]) for d in draws])
    assert distance.min() >= 0.15 and distance.max() <= 0.35
    assert sample_episode(np.random.default_rng([3, 0]))[0] == draws[3][0]


def test_true_condition_believes_exactly_the_truth():
    true, _, luck = sample_episode(np.random.default_rng([0, 0]))
    estimate, mass_log = make_estimate(CONDITIONS[0], true, luck)
    assert mass_log is None
    for name, value in true.items():
        assert estimate.params[name].mean == value and estimate.params[name].std == 0.0


def test_mass_error_levels_match_their_factor():
    # "Off by a typical factor f" means: mean |ln estimate - ln true| = ln f.
    true = {"friction": 0.5, "mass": 0.7, "com_x": 0.01, "com_y": 0.0}
    rng = np.random.default_rng(0)
    for factor in (1.1, 1.5, 3.0):
        condition = Condition("x", mass=factor)
        log_errors = []
        for _ in range(4000):
            luck = {"mass": float(rng.standard_normal()), "friction": 0.0}
            estimate, (mu, sigma) = make_estimate(condition, true, luck)
            log_errors.append(mu - math.log(true["mass"]))
            # Written the way Part B writes it: the lognormal's mean, above the median.
            assert estimate.params["mass"].mean == pytest.approx(math.exp(mu + sigma**2 / 2))
            assert estimate.params["friction"].mean == true["friction"]  # untouched
        assert np.exp(np.mean(np.abs(log_errors))) == pytest.approx(factor, rel=0.03)
    assert mass_sigma(1.5) == pytest.approx(math.log(1.5) * math.sqrt(math.pi / 2))


def test_friction_error_default_and_center_of_mass_default():
    true = {"friction": 0.5, "mass": 0.7, "com_x": 0.02, "com_y": -0.01}
    luck = {"mass": 0.0, "friction": 1.0}
    estimate, _ = make_estimate(Condition("x", friction=0.2, com="default"), true, luck)
    assert estimate.params["friction"].mean == pytest.approx(0.7)
    assert estimate.params["friction"].std == 0.2
    assert estimate.params["com_x"].mean == 0.0 and estimate.params["com_x"].std > 0.01
    assert estimate.params["mass"].mean == 0.7  # untouched
    defaults, mass_log = make_estimate(CONDITIONS[1], true, luck)
    assert math.exp(mass_log[0]) == pytest.approx(DEFAULT_MASS_MEDIAN)
    assert defaults.params["friction"].source == "default"
    # The defaults do not depend on the truth at all.
    other, _ = make_estimate(CONDITIONS[1], {**true, "mass": 1.9, "friction": 0.21}, luck)
    assert other == defaults


def test_beliefs_for_each_planning_mode(sim):
    true = {"friction": 0.5, "mass": 0.7, "com_x": 0.02, "com_y": -0.01}
    luck = {"mass": 0.5, "friction": -0.5}
    box = sim.base.body("box").id

    def belief(planning, rng_seed=0):
        condition = Condition("x", mass=3.0, friction=0.2, com="default", planning=planning)
        estimate, mass_log = make_estimate(condition, true, luck)
        b, clipped = make_belief(sim, condition, estimate, mass_log,
                                 np.random.default_rng(rng_seed), n_worlds=40)
        return b, clipped, estimate, mass_log

    mean, clipped, estimate, mass_log = belief("mean")
    assert mean.models == (mean.reference,) and clipped == 0
    assert mean.reference.body_mass[box] == estimate.params["mass"].mean
    assert mean.weight == pytest.approx(estimate.params["mass"].mean * G)

    median, _, _, _ = belief("median")
    assert median.reference.body_mass[box] == pytest.approx(math.exp(mass_log[0]))
    assert median.reference.body_mass[box] < mean.reference.body_mass[box]

    sampled, clipped, _, _ = belief("sample")
    masses = np.array([m.body_mass[box] for m in sampled.models])
    assert len(masses) == 40 and len(set(masses)) > 20
    assert sampled.reference.body_mass[box] == mean.reference.body_mass[box]
    # A bell curve this wide puts many draws below zero mass; the scene
    # builder clips them to its 1 gram floor & says so.
    assert clipped > 0 and (masses == masses.min()).sum() > 3 and masses.min() == 1e-3

    logged, _, _, _ = belief("sample_log")
    log_masses = np.array([m.body_mass[box] for m in logged.models])
    assert log_masses.min() > 0.01  # never at the floor
    assert np.median(log_masses) == pytest.approx(math.exp(mass_log[0]), rel=0.6)
    # A log-scale draw below the builder's 1 gram floor is raised to it
    # instead of being refused (this once stopped a full run).
    tiny = Condition("x", mass=3.0, planning="sample_log")
    estimate, _ = make_estimate(tiny, true, luck)
    floor, _ = make_belief(sim, tiny, estimate, (math.log(1e-5), 0.1),
                           np.random.default_rng(0), n_worlds=3)
    assert [m.body_mass[box] for m in floor.models] == [1e-3] * 3
    # Same seed, same worlds.
    again, _, _, _ = belief("sample")
    assert [m.body_mass[box] for m in again.models] == list(masses)


SMALL = (CONDITIONS[0], CONDITIONS[1],
         Condition("aware", mass=1.5, friction=0.2, com="default", planning="sample"))


def test_episode_results_are_complete_and_repeatable(sim):
    a = run_episode(sim, 5, SMALL, TINY, n_worlds=2)
    b = run_episode(sim, 5, SMALL, TINY, n_worlds=2)
    assert a == b
    assert a != run_episode(sim, 6, SMALL, TINY, n_worlds=2)
    assert set(a["conditions"]) == {c.name for c in SMALL}
    assert a["do_nothing"] == pytest.approx(np.linalg.norm(a["target"]))
    truth = a["conditions"][SMALL[0].name]
    assert truth["believed"] == pytest.approx(a["true"])
    assert truth["open_pos"] < 0.1 and not truth["open_lost"]  # a tiny search, so not exact
    for row in a["conditions"].values():
        assert 0 <= row["open_pos"] <= LOST_DISTANCE and 0 <= row["closed_pos"] <= LOST_DISTANCE
        assert 0 <= row["open_yaw"] <= math.pi


def test_results_do_not_depend_on_the_number_of_processes():
    one = run_experiment(range(3), SMALL[:2], TINY, n_worlds=2, processes=1)
    two = run_experiment(range(3), SMALL[:2], TINY, n_worlds=2, processes=2)
    assert one == two
    assert [r["seed"] for r in one] == [0, 1, 2]


# --- metrics & the report ----------------------------------------------------

def test_summary_numbers_and_their_intervals():
    errors = np.array([0.01] * 30 + [0.05] * 60 + [1.0] * 10)
    s = metrics.summarize(errors)
    assert s["n"] == 100
    assert s["mean"][0] == pytest.approx(0.133)
    assert s["median"][0] == pytest.approx(0.05)
    assert s["success"][0] == pytest.approx(0.30)
    for key in ("mean", "median", "success"):
        value, low, high = s[key]
        assert low <= value <= high
    assert 0.2 < s["success"][1] < 0.3 < s["success"][2] < 0.4
    assert metrics.summarize(errors) == s  # the bootstrap is seeded


def test_interval_narrows_with_more_episodes_and_covers_the_truth():
    rng = np.random.default_rng(0)
    small = metrics.bootstrap_ci(rng.exponential(0.1, 50), np.mean)
    large = metrics.bootstrap_ci(rng.exponential(0.1, 5000), np.mean)
    assert large[1] - large[0] < 0.3 * (small[1] - small[0])
    assert large[0] < 0.1 < large[1]


def test_paired_difference_sees_what_two_separate_means_cannot():
    rng = np.random.default_rng(0)
    luck = rng.exponential(0.2, 200)       # big episode-to-episode differences
    a, b = luck + 0.01, luck               # a is worse by exactly 1 cm, every episode
    value, low, high = metrics.paired_difference(a, b)
    assert value == pytest.approx(0.01) and low == pytest.approx(0.01)
    assert high == pytest.approx(0.01)
    # The separate means' intervals overlap heavily: unpaired, 1 cm is invisible.
    assert metrics.summarize(a)["mean"][1] < metrics.summarize(b)["mean"][2]


def test_report_tables_have_a_row_per_condition(capsys, tmp_path):
    results = run_experiment(range(2), SMALL[:2], TINY, n_worlds=2)
    table = results_table(results, "open")
    assert table.count("\n") == 2 + 2  # header, rule, 2 conditions, do-nothing row
    assert SMALL[0].name in table and "(not pushing at all)" in table
    compare = comparison_table(results)
    assert "defaults only | true parameters (upper bound)" in compare


def test_condition_names_are_unique_and_comparisons_name_real_conditions():
    from payoff.run import COMPARISONS
    names = [c.name for c in CONDITIONS]
    assert len(set(names)) == len(names) == 17
    for a, b in COMPARISONS:
        assert a in names and b in names
