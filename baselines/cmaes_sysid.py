"""Baseline: classic per-environment system identification with CMA-ES.

CMA-ES is a black-box optimizer: it guesses a cloud of parameter sets, runs
the simulator for each, keeps the ones whose trajectories look most like the
real one, & repeats. No learning is reused between environments, so every new
environment pays the full search cost (this is the SimOpt-style setup the
editor is meant to beat on speed).
"""

import cma
import numpy as np

from envs.push_box import PARAM_HIGH, PARAM_LOW, rollout


# Positions are in meters but sin/cos of yaw are order 1, so unweighted they
# would drown out position. 0.05 m turns a yaw error into roughly how far a
# box corner is displaced, putting every term in the same units.
_WEIGHTS = np.array([1, 1, 0.05, 0.05, 1, 1])


def traj_loss(obs_a, obs_b):
    return float(np.mean(((obs_a - obs_b) * _WEIGHTS) ** 2))


def cmaes_sysid(model, data, start, actions, obs_real, budget=300, seed=0):
    """Search for theta whose rollout matches obs_real. Returns (theta, n_sim_calls)."""
    span = PARAM_HIGH - PARAM_LOW

    def loss(u):  # u lives in [0, 1]^4, one unit per parameter range
        return traj_loss(rollout(model, data, PARAM_LOW + u * span, start, actions), obs_real)

    es = cma.CMAEvolutionStrategy(
        [0.5] * 4, 0.3,
        {"bounds": [0, 1], "maxfevals": budget, "seed": seed + 1, "verbose": -9})
    while not es.stop():
        candidates = es.ask()
        es.tell(candidates, [loss(np.array(c)) for c in candidates])
    return PARAM_LOW + np.array(es.result.xbest) * span, es.result.evaluations
