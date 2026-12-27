"""The learner of C29 (docs/c29_rules.md): a small policy for the slide task, trained by trial & error.

    Worlds      where a policy practises: one puck ("point") or a new one every episode ("spread"),
                with or without films of the test pushes in each world (arm 3)
    Agent       the policy, two critics & their slow copies
    train       practise & learn, from nothing (the starting policy) or from given weights (all arms)
    fit         calibration: the friction & mass whose test pushes look most like the recording
    score       success on fixed test episodes, in any world of either engine

The method is TD3 (Fujimoto et al. 2018) with hindsight targets (HER, Andrychowicz et al. 2017): most
stored steps are learned from as if the place where the puck really went had been the target. Without
that, a policy that never hits a target would learn nothing from its misses. C24's PPO is not reused:
its episodes are 3 one-shot pushes, these are 50 steps of steering.
"""

import copy
import math
import time

import cma
import numpy as np
import torch
from torch import nn

from payoff.slide_env import (ACTION_DIM, FILM_DIM, GUESS, HAND_START, OBS_DIM, PUCK, STEPS,
                              SUCCESS_RADIUS, TARGET, MujocoSlide, distance, film)

# Arms 2 & 3: from the guess divided by this to the guess times this, evenly on a log scale.
SPREAD = {"friction": 2.0, "mass": 2.0, "contact": 3.0}
NARROW = 0.10              # arm 5: std of the log of each number
FIT_PRIOR = np.array([0.4, 0.4, 0.8])            # std of the fit's pull to the first guess, log scale
FIT_NOISE = 0.02           # m, how far apart film & simulation may be before it outweighs the pull
FIT_WORLDS = 150           # simulated pucks per fit

HIDDEN, BATCH = 256, 256
UPDATES_PER_STEP = 0.5
RATE, RATE_END = 1e-3, 0.1  # learning rate & the share of it left at the end (falls in a straight line)
DISCOUNT = 0.98
SLOW = 0.01                 # how fast the slow copies follow
NOISE, RANDOM = 0.2, 0.1    # practice: std of the noise on each action; share of fully random actions
HINDSIGHT = 0.8             # share of the learned steps that get a hindsight target
WARM_UP = 100               # episodes before the first update
BUFFER = 1_000_000 // STEPS  # episodes remembered
FIRST_FILMS, FILM_EVERY = 500, 4  # arm 3: filmed pucks at the start; then a new one every 4 episodes

# Brings the observation's numbers to about -1..1: middles & factors.
MIDDLE = np.zeros(OBS_DIM, np.float32)
MIDDLE[[0, 3, 25]], MIDDLE[[1, 4, 26]], MIDDLE[[2, 5, 27]] = 1.2, 0.75, 0.42
FACTOR = np.array([3] * 6 + [5] * 3 + [1] * 5 + [20] * 3 + [1] * 3 + [20] * 3 + [1] * 2 + [5] * 3, np.float32)


def network(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_out))


def film_numbers(seen):
    """Films [..., pushes, frames, 2] -> the numbers a policy reads [..., FILM_DIM]."""
    return ((seen - HAND_START) / 0.2 - [1.5, 0]).reshape(*seen.shape[:-3], FILM_DIM).astype(np.float32)


class Agent:
    def __init__(self, films=False):
        self.n_in = OBS_DIM + (FILM_DIM if films else 0)
        self.nets = nn.ModuleDict({"policy": network(self.n_in, ACTION_DIM),
                                   "critic1": network(self.n_in + ACTION_DIM, 1),
                                   "critic2": network(self.n_in + ACTION_DIM, 1)})

    def load(self, weights):
        """Weights of an agent without films fit one with films: the new inputs get weight 0, so it
        starts out acting exactly the same."""
        weights = {k: v.clone() for k, v in weights.items()}
        for name, own in self.nets.state_dict().items():
            if weights[name].shape != own.shape:
                old, new = weights[name], torch.zeros_like(own)
                new[:, :OBS_DIM] = old[:, :OBS_DIM]
                if old.shape[1] > OBS_DIM:  # a critic: its action inputs come last
                    new[:, -ACTION_DIM:] = old[:, -ACTION_DIM:]
                weights[name] = new
        self.nets.load_state_dict(weights)
        return self

    @staticmethod
    def inputs(obs, films=None):
        x = np.clip((obs - MIDDLE) * FACTOR, -5, 5)
        return torch.from_numpy(x if films is None else np.concatenate([x, films], -1))

    @torch.no_grad()
    def act(self, obs, films=None):
        return torch.tanh(self.nets["policy"](self.inputs(obs, films))).numpy()


# --- where to practise ----------------------------------------------------------------------------
class Worlds:
    """middle: the numbers of GUESS. spread: ("none",), ("even", SPREAD), ("bell", std) or
    ("each", {number: ("even", factor) or ("bell", std)}), all on a log scale.
    engine: "drake" only for arm 6, the ceiling, which practises in the test reality itself."""

    def __init__(self, middle=GUESS, spread=("none",), films=False, engine="mujoco", first_films=FIRST_FILMS):
        self.first_films = first_films
        self.middle, self.spread, self.films = middle, spread, films
        self.bank, self.film_steps = [], 0
        if engine == "drake":
            assert spread[0] == "none" and not films
            from payoff.slide_drake import DrakeSlide
            self.sim = DrakeSlide(middle["friction"], middle["mass"])
        else:
            self.sim = MujocoSlide(**middle)

    def draw(self, rng):
        kind, *size = self.spread
        if kind == "none":
            return dict(self.middle)
        n = len(self.middle)
        if kind == "each":
            how = [size[0][k] for k in self.middle]
            log = [rng.uniform(-1, 1) * math.log(v) if k == "even" else rng.normal(0, v) for k, v in how]
            return {k: v * math.exp(x) for (k, v), x in zip(self.middle.items(), log)}
        log = rng.uniform(-1, 1, n) * np.log([size[0][k] for k in self.middle]) if kind == "even" else rng.normal(0, size[0], n)
        return {k: v * math.exp(x) for (k, v), x in zip(self.middle.items(), log)}

    def add_film(self, rng):
        numbers = self.draw(rng)
        self.sim.set_numbers(**numbers)
        self.bank.append((numbers, film_numbers(film(self.sim, rng))))
        self.film_steps += 5 * 31

    def next(self, rng, episode):
        """Set the simulator to the next episode's puck; returns what is read from its films, or None."""
        if not self.films:
            if self.spread[0] != "none":
                self.sim.set_numbers(**self.draw(rng))
            return None
        while len(self.bank) < self.first_films or episode % FILM_EVERY == 0 and len(self.bank) < self.first_films + episode / FILM_EVERY:
            self.add_film(rng)
        numbers, seen = self.bank[rng.integers(len(self.bank))]
        self.sim.set_numbers(**numbers)
        return seen


# --- learning --------------------------------------------------------------------------------------
def train(worlds, steps, seed, start=None, checks=10, check_episodes=100, updates_per_step=UPDATES_PER_STEP, last_episodes=None):
    """Returns {"weights", "curve": [(steps, success in the practice worlds)], "seconds": {...}}.
    last_episodes: how many episodes the last four checks use, if not check_episodes."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng([2900, seed])
    agent = Agent(worlds.films)
    if start is not None:
        agent.load(start)
    slow = copy.deepcopy(agent.nets).requires_grad_(False)
    nets = agent.nets
    critics = [*nets["critic1"].parameters(), *nets["critic2"].parameters()]
    policy_adam = torch.optim.Adam(nets["policy"].parameters(), RATE)
    critic_adam = torch.optim.Adam(critics, RATE)
    episodes = max(1, steps // STEPS)
    size = min(BUFFER, episodes)
    obs = np.zeros((size, STEPS + 1, OBS_DIM), np.float32)
    acts = np.zeros((size, STEPS, ACTION_DIM), np.float32)
    seen = np.zeros((size, FILM_DIM), np.float32) if worlds.films else None
    marks = {round(episodes * (k + 1) / checks) for k in range(checks)}
    curve, seconds, updates = [], {"practice": 0.0, "learning": 0.0, "checks": 0.0}, 0

    def learn(n):
        nonlocal updates
        e, t = rng.integers(0, n, BATCH), rng.integers(0, STEPS, BATCH)
        now, after, action = obs[e, t], obs[e, t + 1], torch.from_numpy(acts[e, t])
        later = t + 1 + (rng.random(BATCH) * (STEPS - t)).astype(int)  # a later moment of the same episode
        target = np.where(rng.random((BATCH, 1)) < HINDSIGHT, obs[e, later][:, PUCK], now[:, TARGET])
        now[:, TARGET], after[:, TARGET] = target, target
        reward = torch.from_numpy(-(np.linalg.norm(after[:, PUCK] - target, axis=1) > SUCCESS_RADIUS).astype(np.float32))
        films = None if seen is None else seen[e]
        x, y = agent.inputs(now, films), agent.inputs(after, films)
        with torch.no_grad():
            jitter = (0.1 * torch.randn(BATCH, ACTION_DIM)).clamp(-0.2, 0.2)
            z = torch.cat([y, (torch.tanh(slow["policy"](y)) + jitter).clamp(-1, 1)], 1)
            worth = torch.minimum(slow["critic1"](z), slow["critic2"](z))[:, 0]
            goal = (reward + DISCOUNT * worth).clamp(-1 / (1 - DISCOUNT), 0)
        z = torch.cat([x, action], 1)
        loss = sum((nets[c](z)[:, 0] - goal).pow(2).mean() for c in ("critic1", "critic2"))
        critic_adam.zero_grad()
        loss.backward()
        critic_adam.step()
        updates += 1
        if updates % 2 == 0:
            a = torch.tanh(nets["policy"](x))
            loss = -nets["critic1"](torch.cat([x, a], 1)).mean() + 0.25 * a.pow(2).mean()
            policy_adam.zero_grad()
            loss.backward()
            policy_adam.step()
            with torch.no_grad():
                for own, copied in zip(nets.parameters(), slow.parameters()):
                    copied.lerp_(own, SLOW)

    for n in range(episodes):
        clock = time.perf_counter()
        for adam in (policy_adam, critic_adam):
            adam.param_groups[0]["lr"] = RATE * (1 - (1 - RATE_END) * n / episodes)
        films, i = worlds.next(rng, n), n % size
        o = obs[i, 0] = worlds.sim.reset(int(rng.integers(1 << 40)))
        if seen is not None:
            seen[i] = films
        for t in range(STEPS):
            random = rng.random() < RANDOM or (start is None and n < WARM_UP)
            a = rng.uniform(-1, 1, ACTION_DIM) if random else \
                np.clip(agent.act(o, films) + NOISE * rng.standard_normal(ACTION_DIM), -1, 1)
            o = obs[i, t + 1] = worlds.sim.step(a)
            acts[i, t] = a
        seconds["practice"] += time.perf_counter() - clock
        clock = time.perf_counter()
        if n + 1 >= min(WARM_UP, episodes // 2):
            for _ in range(round(STEPS * updates_per_step)):
                learn(min(n + 1, size))
        seconds["learning"] += time.perf_counter() - clock
        if n + 1 in marks:
            clock = time.perf_counter()
            check = np.random.default_rng([2901, seed])  # the same pucks & targets at every check
            good = [play(agent, worlds.sim, int(check.integers(1 << 40)), worlds.next(check, 1)) < SUCCESS_RADIUS
                    for _ in range(check_episodes if last_episodes is None or len(curve) < checks - 4 else last_episodes)]
            curve.append(((n + 1) * STEPS, float(np.mean(good))))
            seconds["checks"] += time.perf_counter() - clock
    return {"weights": {k: v.clone() for k, v in nets.state_dict().items()}, "curve": curve,
            "seconds": seconds, "steps": episodes * STEPS, "updates": updates, "film_steps": worlds.film_steps}


def play(agent, sim, seed, films=None):
    """One episode without random tries. Returns the final distance to the target, m."""
    o = sim.reset(seed)
    for _ in range(STEPS):
        o = sim.step(agent.act(o, films))
    return distance(o)


def score(agent, sim, episodes, first=0, films=None):
    """Final distances on test episodes first, first + 1, ...: the same for every policy & engine.
    Practice draws its seeds from a range so large that it practically never meets one."""
    return np.array([play(agent, sim, first + k, films) for k in range(episodes)])


# --- calibration -----------------------------------------------------------------------------------
def fit(recording, sim=None, worlds=FIT_WORLDS, seed=0):
    """The numbers of GUESS by CMA-ES over their logs, from the first guess. A weak pull to the guess
    keeps a number that the films don't show (mass) from wandering off."""
    sim = sim or MujocoSlide()
    names, middle = list(GUESS), np.log(list(GUESS.values()))

    def loss(x):
        sim.set_numbers(*np.exp(middle + x))
        miss = ((film(sim) - recording) ** 2).sum(-1).mean() / FIT_NOISE ** 2
        return float(len(recording) * miss + ((x / FIT_PRIOR) ** 2).sum())

    # seed + 1: CMA-ES reads seed 0 as "take one from the clock"
    search = cma.CMAEvolutionStrategy([0.0] * len(names), 0.3, {"maxfevals": worlds, "seed": seed + 1, "verbose": -9,
                                                        "bounds": [-1.5, 1.5]})
    search.optimize(loss)
    return dict(zip(names, (float(v) for v in np.exp(middle + search.result.xbest))))
