"""A small model-based push planner (tracker item C3).

The planner cannot touch the real world while it thinks. It has a PLANNING
world (the simulator with the physics numbers it believes) & does this:

    1. make up many candidate plans, each a short sequence of pushes
    2. simulate every candidate in the planning world
    3. keep the best few, make up new candidates near those, & repeat

This is the cross-entropy method (CEM): a search that needs no gradients,
only the ability to try things in simulation. The better the planning world
matches the real one, the better the chosen plan should work when executed
for real; measuring that is the whole experiment.

One push is described by three numbers:
    turn    angle of the push direction, measured from the straight line
            box -> target (0 = push straight at the target), in radians
    offset  how far to the side of the box's center the push line passes, in
            meters. Off-center pushes turn the box; the planner uses this to
            cancel the turning an off-center mass would cause.
    drive   how hard to push: the acceleration, in units of g, left over after
            the friction the planner believes in has been overcome

Those numbers are turned into a COMMAND, which is what actually gets executed:
where to put the pusher down & what force to apply, in table coordinates. The
conversion uses where the planner EXPECTS the box to be. If the real box ends
up somewhere else after the first push, an open-loop second push is aimed at
the wrong spot; that is how a wrong model costs accuracy.
"""

from dataclasses import dataclass

import numpy as np

from payoff.env import (BOX_QUAT, BOX_SIZE, BOX_XY, PUSHER_MASS, box_error, pusher_start,
                        size_of, yaw_of)

G = 9.81
N_PUSH_PARAMS = 3  # turn, offset, drive


@dataclass(frozen=True)
class PlannerConfig:
    """Search settings. The defaults are what the full experiment uses."""

    n_pushes: int = 2        # pushes per episode
    population: int = 64     # candidate plans per round
    iterations: int = 4      # rounds
    n_elite: int = 8         # how many of the best candidates shape the next round
    # Cost = distance to the target (m) + yaw_weight * |turn away from the
    # target orientation| (rad). 0.05 m/rad makes 20 degrees cost 1.7 cm.
    yaw_weight: float = 0.05
    # Starting guess (mean, spread) & hard limits of each push number.
    turn: tuple = (0.0, 0.5, -1.5, 1.5)
    offset: tuple = (0.0, 0.015, -0.035, 0.035)
    drive: tuple = (0.6, 0.4, 0.02, 3.0)
    min_spread_fraction: float = 0.05  # never let a spread shrink below this share of its start


@dataclass(frozen=True)
class Belief:
    """What the planner believes about the box, as worlds to simulate in.

    reference  the model built from the belief's central numbers. It is used
               to predict where the box will be (for aiming later pushes).
    models     the worlds the plan is scored in. For ordinary planning this
               is just [reference]. For planning under uncertainty it is
               several models with numbers sampled from the estimate, & a
               plan's score is its average cost over them.
    weight, friction   the central mass * g & friction, used to scale forces.
    worst      the share of the worlds a plan is scored on, taken where it does worst
               (C22). 1 = all of them, the average.
    """

    reference: object
    models: tuple
    weight: float
    friction: float
    worst: float = 1.0


def wrap_angle(a):
    """Bring angles into [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def cost_of(states, target_xy, target_yaw, yaw_weight, size=BOX_SIZE, error=None):
    """Cost of each state [n, N_STATE]: distance to target + weighted yaw error.
    error(states, target_xy) replaces box_error where a world scores distance its own
    way (C12's scan world, payoff/scan_world.py)."""
    yaw_error = np.abs(wrap_angle(yaw_of(states[:, BOX_QUAT]) - target_yaw))
    yaw_error = np.where(np.isfinite(yaw_error), yaw_error, np.pi)
    distance = box_error(states, target_xy, size) if error is None else error(states, target_xy)
    return distance + yaw_weight * yaw_error


def commands_from(push_params, states, target_xy, belief):
    """Push numbers [n, 3] + expected box states [n, N_STATE] -> commands.

    Returns (pusher_xy [n, 2], force_xy [n, 2]) in table coordinates.
    """
    turn, offset, drive = push_params.T
    to_target = target_xy - states[:, BOX_XY]
    angle = np.arctan2(to_target[:, 1], to_target[:, 0]) + turn
    along = np.stack([np.cos(angle), np.sin(angle)], axis=1)    # push direction
    pusher_xy = pusher_start(states, along, offset, size_of(belief.reference))
    # Enough force to beat the friction the planner believes in, plus `drive`
    # g's of acceleration for box & pusher together.
    force = belief.weight * belief.friction + (belief.weight + PUSHER_MASS * G) * drive
    return pusher_xy, force[:, None] * along


def evaluate(sim, belief, state, target_xy, target_yaw, plans, config):
    """Simulate candidate plans in the planning world(s).

    plans [n, n_pushes, 3]. Returns (cost [n], commands) where commands is a
    list with one (pusher_xy [n, 2], force_xy [n, 2]) per push.
    """
    n, n_pushes, _ = plans.shape
    n_worlds = len(belief.models)
    single = n_worlds == 1 and belief.models[0] is belief.reference
    expected = np.tile(state, (n, 1))  # where the planner expects the box, per plan
    if not single:
        # Every plan is run in every world: world w gets rows w*n ... w*n + n - 1.
        worlds = np.tile(state, (n * n_worlds, 1))
        world_models = [m for m in belief.models for _ in range(n)]
    commands = []
    for k in range(n_pushes):
        pusher_xy, force_xy = commands_from(plans[:, k], expected, target_xy, belief)
        commands.append((pusher_xy, force_xy))
        expected = sim.push(belief.reference, expected, pusher_xy, force_xy)
        if not single:
            worlds = sim.push(world_models, worlds, np.tile(pusher_xy, (n_worlds, 1)),
                              np.tile(force_xy, (n_worlds, 1)))
    if single:
        cost = cost_of(expected, target_xy, target_yaw, config.yaw_weight, sim.size,
                       getattr(sim, "error", None))
        return cost, commands
    cost = cost_of(worlds, target_xy, target_yaw, config.yaw_weight, sim.size,
                       getattr(sim, "error", None))
    cost = cost.reshape(n_worlds, n)
    if belief.worst < 1:
        cost = np.sort(cost, axis=0)[-max(1, round(belief.worst * n_worlds)):]
    return cost.mean(axis=0), commands


def plan(sim, belief, state, target_xy, target_yaw, config, rng, n_pushes=None):
    """Search for the push sequence with the lowest cost in the planning world.

    Returns (commands, predicted_cost): commands is a list of
    (pusher_xy [2], force_xy [2]), one per push, ready to execute.
    """
    n_pushes = n_pushes or config.n_pushes
    start = np.array([config.turn, config.offset, config.drive])  # [3, 4]
    mean = np.tile(start[:, 0], (n_pushes, 1))
    spread = np.tile(start[:, 1], (n_pushes, 1))
    low, high = start[:, 2], start[:, 3]
    floor = config.min_spread_fraction * start[:, 1]
    best_cost, best_commands = np.inf, None
    for _ in range(config.iterations):
        noise = rng.standard_normal((config.population, n_pushes, N_PUSH_PARAMS))
        plans = np.clip(mean + spread * noise, low, high)
        plans[0] = np.clip(mean, low, high)  # always re-test the current best guess
        cost, commands = evaluate(sim, belief, state, target_xy, target_yaw, plans, config)
        order = np.argsort(cost, kind="stable")
        if cost[order[0]] < best_cost:
            i = order[0]
            best_cost = float(cost[i])
            best_commands = [(p[i].copy(), f[i].copy()) for p, f in commands]
        elite = plans[order[:config.n_elite]]
        mean, spread = elite.mean(axis=0), np.maximum(elite.std(axis=0), floor)
    return best_commands, best_cost


def execute(sim, model, state, commands):
    """Carry out commands one after another in one world. Returns the final state."""
    state = np.asarray(state, dtype=float)[None, :]
    for pusher_xy, force_xy in commands:
        state = sim.push(model, state, pusher_xy[None, :], force_xy[None, :])
    return state[0]


def run_open_loop(sim, real_model, belief, state, target_xy, target_yaw, config, rng):
    """Plan every push up front, then execute them all without looking.

    Returns (final real state, the commands), so the closed-loop run can reuse
    the first push.
    """
    commands, _ = plan(sim, belief, state, target_xy, target_yaw, config, rng)
    return execute(sim, real_model, state, commands), commands


def run_closed_loop(sim, real_model, belief, state, target_xy, target_yaw, config, rng,
                    first_commands=None):
    """Push, look where the box really went, plan again from there, repeat.

    The planning world keeps its (possibly wrong) physics numbers; only the
    box's position is corrected by looking. first_commands lets the caller
    pass the open-loop plan, whose first push is the same by construction.
    """
    for k in range(config.n_pushes):
        remaining = config.n_pushes - k
        if k == 0 and first_commands is not None:
            commands = first_commands
        else:
            commands, _ = plan(sim, belief, state, target_xy, target_yaw, config, rng,
                               n_pushes=remaining)
        state = execute(sim, real_model, state, commands[:1])
    return state
