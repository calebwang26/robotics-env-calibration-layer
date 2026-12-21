"""The payoff experiment, first slice (tracker item C3).

Question: does a better physics estimate make behaviour planned in simulation
work better on the "real" object?

One EPISODE:
    1. Draw a box's true physics from a broad prior (TRUE_PRIOR) & a target.
       A world built with those true numbers plays the part of reality. It is
       a simulation standing in for the real world, not the real world.
    2. For each CONDITION, write down what the planner believes about the box
       (an `ObjectEstimate`, the same record Part B produces), build a
       planning world from it with the scene builder, plan two pushes there,
       & execute them in the "real" world.
    3. Record how far the box ended from the target.

Every condition sees the same boxes, targets & planner randomness, so
conditions can be compared episode by episode.
"""

import math
from dataclasses import dataclass

import numpy as np

from estimates import ObjectEstimate, ParamEstimate
from payoff.env import (BOX_ID, BOX_QUAT, BOX_SIZE, LOST_DISTANCE, Simulator, box_error,
                        initial_state, yaw_of)
from payoff.planner import (G, Belief, PlannerConfig, run_closed_loop, run_open_loop,
                            wrap_angle)
from physest.estimator.estimate import center_of_mass_default, lognormal_mean_std
from physest.materials import default_friction
from scenes import SceneDescription, SceneObject
from scenes.builder import MIN_MASS, choose_params

# What "real" boxes look like. Mass is log-uniform (every doubling equally
# likely), the rest uniform. The center-of-mass range is the one Part A
# calibrates over (envs/push_box.py), a quarter of the box's size each way.
TRUE_PRIOR = {
    "mass": (0.1, 2.0),          # kg, log-uniform
    "friction": (0.2, 0.8),      # uniform
    "com_x": (-0.03, 0.03),      # m, uniform
    "com_y": (-0.02, 0.02),      # m, uniform
}
TARGET_DISTANCE = (0.15, 0.35)   # m from the start, in a random direction
TARGET_YAW = 0.0                 # rad: slide the box there without turning it

# The "no information" mass: the middle of the prior on a log scale, with a
# spread as wide as the prior itself. It needs to know the prior, so it is a
# generous default.
DEFAULT_MASS_MEDIAN = math.sqrt(TRUE_PRIOR["mass"][0] * TRUE_PRIOR["mass"][1])
DEFAULT_MASS_SIGMA = math.log(TRUE_PRIOR["mass"][1] / TRUE_PRIOR["mass"][0]) / math.sqrt(12)

N_SAMPLED_WORLDS = 4  # worlds per plan when planning under uncertainty


@dataclass(frozen=True)
class Condition:
    """One way of filling in the planner's beliefs.

    mass      None = the true value; "default" = the no-information default;
              a number f > 1 = the true value off by a typical factor f
    friction  None = true; "default" = Part B's wide default; a number = the
              true value plus an error with that standard deviation
    com       None = true; "default" = centered (what Part B always writes,
              since nothing it has can see inside the object)
    planning  "mean"    one planning world from the estimate's means
              "median"  the same, but mass at its median instead of its mean
              "sample"  several worlds drawn from mean +- std with the scene
                        builder's mode="sample"; the plan minimises the
                        average cost over them
              "sample_log"  the same, but mass drawn on a log scale
    """

    name: str
    mass: object = None
    friction: object = None
    com: object = None
    planning: str = "mean"


def mass_sigma(factor):
    """Log-scale spread giving a mean absolute log error of ln(factor).

    RESULTS.md reports Part B's mass accuracy as "within a factor of F",
    F = e^(mean |ln predicted - ln true|). For a bell curve the mean absolute
    value is spread * sqrt(2 / pi), hence the correction.
    """
    return math.log(factor) * math.sqrt(math.pi / 2)


# The three quality levels, from RESULTS.md Part B: 1.1 = a search hit on the
# exact product, 1.5 = the learned estimator on unfamiliar objects, 3 = a
# constant guess. Friction: 0.05 = the right material, 0.2 = roughly a wrong one.
CONDITIONS = (
    Condition("true parameters (upper bound)"),
    Condition("defaults only", mass="default", friction="default", com="default"),
    Condition("estimate: mass x1.1, friction +-0.05", mass=1.1, friction=0.05, com="default"),
    Condition("estimate: mass x1.5, friction +-0.2", mass=1.5, friction=0.2, com="default"),
    Condition("estimate: mass x3, friction +-0.2", mass=3.0, friction=0.2, com="default"),
    # One wrong parameter at a time, everything else true: which error hurts most?
    Condition("only mass wrong, x1.1", mass=1.1),
    Condition("only mass wrong, x1.5", mass=1.5),
    Condition("only mass wrong, x3", mass=3.0),
    Condition("only friction wrong, +-0.05", friction=0.05),
    Condition("only friction wrong, +-0.2", friction=0.2),
    Condition("only center of mass wrong (assumed centered)", com="default"),
    Condition("only mass wrong, x3, planned with the median", mass=3.0, planning="median"),
    # Planning under uncertainty, same estimates as rows 2 to 5.
    Condition("uncertainty-aware: defaults only", mass="default", friction="default",
              com="default", planning="sample"),
    Condition("uncertainty-aware: mass x1.1, friction +-0.05", mass=1.1, friction=0.05,
              com="default", planning="sample"),
    Condition("uncertainty-aware: mass x1.5, friction +-0.2", mass=1.5, friction=0.2,
              com="default", planning="sample"),
    Condition("uncertainty-aware: mass x3, friction +-0.2", mass=3.0, friction=0.2,
              com="default", planning="sample"),
    Condition("uncertainty-aware, log-scale mass: mass x3, friction +-0.2", mass=3.0,
              friction=0.2, com="default", planning="sample_log"),
)


def sample_episode(rng):
    """Draw one episode: the box's true physics & where it should go."""
    low, high = TRUE_PRIOR["mass"]
    true = {
        "friction": float(rng.uniform(*TRUE_PRIOR["friction"])),
        "mass": float(math.exp(rng.uniform(math.log(low), math.log(high)))),
        "com_x": float(rng.uniform(*TRUE_PRIOR["com_x"])),
        "com_y": float(rng.uniform(*TRUE_PRIOR["com_y"])),
    }
    distance, direction = rng.uniform(*TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
    target = distance * np.array([math.cos(direction), math.sin(direction)])
    # One standard-normal number per parameter, shared by every condition: an
    # estimate "off by x1.5" & one "off by x3" err in the same direction for
    # the same box, only by different amounts.
    luck = {"mass": float(rng.standard_normal()), "friction": float(rng.standard_normal())}
    return true, target, luck


def make_estimate(condition, true, luck):
    """What the planner is told about the box, in the shared estimate format.

    Returns (estimate, mass_log): mass_log is (ln median, log-scale spread) of
    the mass, or None when the mass is known exactly. The estimate format
    stores a plain mean & std, so that pair is kept on the side for the two
    planning modes that need it.
    """
    params, mass_log = {}, None

    if condition.mass is None:
        params["mass"] = ParamEstimate(true["mass"], 0.0, "kg", "measured")
    else:
        if condition.mass == "default":
            mu, sigma, source = math.log(DEFAULT_MASS_MEDIAN), DEFAULT_MASS_SIGMA, "default"
        else:
            sigma = mass_sigma(condition.mass)
            mu, source = math.log(true["mass"]) + sigma * luck["mass"], "learned_estimator"
        # Exactly how Part B writes a mass: the lognormal's mean & std. For a
        # wide spread the mean sits well above the median.
        mean, std = lognormal_mean_std(mu, sigma)
        params["mass"] = ParamEstimate(mean, std, "kg", source)
        mass_log = (mu, sigma)

    if condition.friction is None:
        params["friction"] = ParamEstimate(true["friction"], 0.0, "dimensionless", "measured")
    elif condition.friction == "default":
        params["friction"] = default_friction()
    else:
        guess = true["friction"] + condition.friction * luck["friction"]
        params["friction"] = ParamEstimate(max(guess, 0.05), condition.friction,
                                           "dimensionless", "material_table")

    if condition.com is None:
        params["com_x"] = ParamEstimate(true["com_x"], 0.0, "m", "measured")
        params["com_y"] = ParamEstimate(true["com_y"], 0.0, "m", "measured")
    else:
        params.update(center_of_mass_default(BOX_SIZE))

    return ObjectEstimate(id=BOX_ID, dimensions_m=BOX_SIZE, params=params), mass_log


def make_belief(sim, condition, estimate, mass_log, rng, n_worlds=N_SAMPLED_WORLDS):
    """Estimate -> the planning world(s). Returns (Belief, number of clipped draws).

    The numbers are chosen by the scene builder's `choose_params`, so they
    pass through the same means, sampling & clipping as any built scene.
    """
    scene = SceneDescription(objects=[SceneObject(BOX_ID, estimate)])
    central, _ = choose_params(scene)
    central = central[BOX_ID]
    if condition.planning == "median" and mass_log is not None:
        central = {**central, "mass": math.exp(mass_log[0])}
    reference = sim.model_with(central)
    if condition.planning in ("mean", "median"):
        return Belief(reference, (reference,), central["mass"] * G, central["friction"]), 0

    models, n_clipped = [], 0
    for _ in range(n_worlds):
        overrides = None
        if condition.planning == "sample_log" and mass_log is not None:
            # Draw the mass on a log scale: it can never come out negative.
            # (It can, rarely, come out below the scene builder's 1 gram
            # floor; such a draw is raised to the floor.)
            drawn = math.exp(mass_log[0] + mass_log[1] * float(rng.standard_normal()))
            overrides = {BOX_ID: {"mass": max(drawn, MIN_MASS)}}
        params, clipped = choose_params(scene, mode="sample", rng=rng, overrides=overrides,
                                        draw="gaussian")  # as published (C3)
        n_clipped += len(clipped)
        models.append(sim.model_with(params[BOX_ID]))
    return Belief(reference, tuple(models), central["mass"] * G, central["friction"]), n_clipped


def final_errors(state, target, size=BOX_SIZE):
    """(distance to the target in m, |turn away from the target yaw| in rad, lost).

    A lost box (see LOST_DISTANCE) gets the capped distance & a yaw error of
    half a turn, the worst there is.
    """
    distance = float(box_error(state[None, :], target, size)[0])
    lost = distance >= LOST_DISTANCE
    yaw = math.pi if lost else float(abs(wrap_angle(yaw_of(state[BOX_QUAT]) - TARGET_YAW)))
    return distance, yaw, bool(lost)


def run_episode(sim, seed, conditions=CONDITIONS, config=PlannerConfig(),
                n_worlds=N_SAMPLED_WORLDS):
    """Run every condition on one episode. Returns a plain dict of results.

    Everything random is derived from `seed`, so an episode gives the same
    numbers whenever & wherever it is run.
    """
    true, target, luck = sample_episode(np.random.default_rng([seed, 0]))
    real = sim.model_with(true)
    start = initial_state(real)
    out = {"seed": seed, "true": true, "target": target.tolist(),
           "do_nothing": float(np.linalg.norm(target)), "conditions": {}}
    for condition in conditions:
        # Fresh but identical random streams for every condition: differences
        # between conditions then come from the beliefs alone.
        plan_rng = np.random.default_rng([seed, 1])
        belief_rng = np.random.default_rng([seed, 2])
        estimate, mass_log = make_estimate(condition, true, luck)
        belief, n_clipped = make_belief(sim, condition, estimate, mass_log, belief_rng, n_worlds)
        open_state, commands = run_open_loop(sim, real, belief, start, target, TARGET_YAW,
                                             config, plan_rng)
        closed_state = run_closed_loop(sim, real, belief, start, target, TARGET_YAW,
                                       config, plan_rng, first_commands=commands)
        open_pos, open_yaw, open_lost = final_errors(open_state, target)
        closed_pos, closed_yaw, closed_lost = final_errors(closed_state, target)
        out["conditions"][condition.name] = {
            "open_pos": open_pos, "open_yaw": open_yaw, "open_lost": open_lost,
            "closed_pos": closed_pos, "closed_yaw": closed_yaw, "closed_lost": closed_lost,
            "clipped": n_clipped,
            "believed": {n: estimate.params[n].mean for n in estimate.params},
        }
    return out


# --- running many episodes on several CPU cores ------------------------------

_worker = {}


def _init_worker(conditions, config, n_worlds):
    # Each worker process gets its own single-threaded simulator.
    _worker.update(sim=Simulator(nthread=1), conditions=conditions, config=config,
                   n_worlds=n_worlds)


def _work(seed):
    return run_episode(_worker["sim"], seed, _worker["conditions"], _worker["config"],
                       _worker["n_worlds"])


def run_experiment(seeds, conditions=CONDITIONS, config=PlannerConfig(),
                   n_worlds=N_SAMPLED_WORLDS, processes=1, progress=None):
    """Run the episodes with the given seeds. Returns a list of episode dicts,
    in seed order. The numbers do not depend on `processes`."""
    seeds = list(seeds)
    results = []
    if processes <= 1:
        _init_worker(conditions, config, n_worlds)
        for i, seed in enumerate(seeds):
            results.append(_work(seed))
            if progress:
                progress(i + 1, len(seeds))
        _worker.pop("sim").close()
        return results
    import multiprocessing
    # "spawn" starts clean processes; it is the safe choice with threaded C libraries.
    with multiprocessing.get_context("spawn").Pool(
            processes, initializer=_init_worker, initargs=(conditions, config, n_worlds)) as pool:
        for i, result in enumerate(pool.imap(_work, seeds)):
            results.append(result)
            if progress:
                progress(i + 1, len(seeds))
    return results
