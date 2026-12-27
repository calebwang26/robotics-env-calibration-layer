"""C29, step 1: is the experiment of docs/c29_rules.md possible, & what does it cost? Nothing here is
a scored run: hidden pucks, arms 0 to 6 on them & the gates come later, if the rules are agreed.

    uv sync --group slide
    uv run --group slide python -m payoff.bench_c29 engines   # do MuJoCo & Drake agree on 40 hits? (1 min)
    uv run --group slide python -m payoff.bench_c29 fits      # does the calibration find the friction? (1 min)
    uv run --group slide python -m payoff.bench_c29 speed     # steps & updates per second, one core (1 min)
    uv run --group slide python -m payoff.bench_c29 smoke     # a starting policy, then short post-training (20 min)
    uv run --group slide python -m payoff.bench_c29 cost      # hours & dollars, from the speeds measured
"""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from payoff.slide_drake import DrakeSlide
from payoff.slide_env import (FILM_DIM, FRAMES, GUESS, HAND_START, PUCK, STEPS, SUCCESS_RADIUS, TEST_PUSHES,
                              MujocoSlide, film, hit)
from payoff.slide_train import (FILM_EVERY, FIRST_FILMS, NARROW, SPREAD, UPDATES_PER_STEP, Agent, Worlds, film_numbers, fit,
                                score, train)

F0, M0 = GUESS["friction"], GUESS["mass"]
FRICTIONS = (0.0667, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.17, 0.19)


# --- engines -----------------------------------------------------------------------------------------
def random_hits(n=40):
    rng, out = np.random.default_rng(1), []
    for _ in range(n):
        way = rng.uniform(-0.5, 0.5)
        out.append(((0.1 * math.cos(way), 0.1 * math.sin(way)), way + rng.uniform(-0.08, 0.08), rng.uniform(0.6, 1), int(rng.integers(3, 6))))
    return out


def slides(job):
    """Where the puck ends after each hit, relative to its start [hits, 2]."""
    engine, friction, mass = job
    world = (MujocoSlide if engine == "mujoco" else DrakeSlide)(friction, mass)
    hits = random_hits()
    return np.array([hit(world, *h, total=STEPS)[-1, PUCK][:2] - HAND_START - h[0] for h in hits])


def engines(pool):
    jobs = [("mujoco", f, M0) for f in FRICTIONS] + [("drake", f, M0) for f in (0.0667, 0.1, 0.15)] + \
           [(e, F0, m) for e in ("mujoco", "drake") for m in (M0 / 1.5, M0 * 1.5)]
    ends = dict(zip(jobs, pool.map(slides, jobs)))
    apart = lambda a, b: 100 * float(np.median(np.linalg.norm(ends[a] - ends[b], axis=1)))  # noqa: E731
    print("| Drake friction | mean slide, Drake / MuJoCo, cm | apart at the same friction, cm (median) | best MuJoCo friction | apart then, cm |\n|---|---|---|---|---|")
    for f in (0.0667, 0.1, 0.15):
        d, same = ("drake", f, M0), ("mujoco", f, M0)
        best = min(FRICTIONS, key=lambda g: apart(d, ("mujoco", g, M0)))
        length = [100 * np.linalg.norm(ends[k], axis=1).mean() for k in (d, same)]
        print(f"| {f} | {length[0]:.1f} / {length[1]:.1f} | {apart(d, same):.1f} | {best} | {apart(d, ('mujoco', best, M0)):.1f} |")
    most = lambda a, b: 100 * float(np.linalg.norm(ends[a] - ends[b], axis=1).max())  # noqa: E731
    for e in ("mujoco", "drake"):
        print(f"{e}, median: moved by friction / 1.5 & x 1.5: {apart((e, F0, M0), (e, 0.0667, M0)):.1f} & {apart((e, F0, M0), (e, 0.15, M0)):.1f} cm; "
              f"by mass / 1.5 & x 1.5: {apart((e, F0, M0), (e, F0, M0 / 1.5)):.2f} & {apart((e, F0, M0), (e, F0, M0 * 1.5)):.2f} cm, "
              f"at most {max(most((e, F0, M0), (e, F0, m)) for m in (M0 / 1.5, M0 * 1.5)):.1f}")


# --- fits --------------------------------------------------------------------------------------------
def one_fit(job):
    engine, friction, mass, contact, seed = job
    world = MujocoSlide(friction, mass, contact) if engine == "mujoco" else DrakeSlide(friction, mass)
    clock = time.perf_counter()
    found = fit(film(world, np.random.default_rng(seed)))
    return found, time.perf_counter() - clock


def fits(pool):
    jobs = [(e, F0 * a, M0 * b, GUESS["contact"] * (b if a < 1.2 else 1 / b), 5) for e in ("mujoco", "drake") for a in (1 / 1.6, 1 / 1.35, 1, 1.35, 1.6) for b in (1 / 1.5, 1.5)]
    print("| reality | true friction | fitted | true mass, kg | fitted | true contact, ms | fitted | seconds |\n|---|---|---|---|---|---|---|---|")
    for (e, f, m, c, _), (found, seconds) in zip(jobs, pool.map(one_fit, jobs)):
        print(f"| {e} | {f:.4f} | {found['friction']:.4f} | {m:.2f} | {found['mass']:.2f} | "
              f"{f'{1000 * c:.1f}' if e == 'mujoco' else 'other physics'} | {1000 * found['contact']:.1f} | {seconds:.0f} |")


# --- speed -------------------------------------------------------------------------------------------
def speeds(_=0):
    out = {}
    for name, world in (("mujoco", MujocoSlide()), ("drake", DrakeSlide())):
        agent, clock = Agent(), time.perf_counter()
        score(agent, world, 40)
        out[name] = 40 * STEPS / (time.perf_counter() - clock)
    for name, films in (("updates", False), ("updates with films", True)):
        worlds = Worlds(films=films)
        worlds.bank = [(GUESS, np.zeros(FILM_DIM, np.float32))] * 500
        made = train(worlds, 6000, 0, checks=1, check_episodes=1)
        out[name] = made["updates"] / made["seconds"]["learning"]
    return out


def speed(pool, processes):
    alone = speeds()
    together = list(pool.map(speeds, range(processes)))
    print(f"| per second & core | 1 process | {processes} processes at once |\n|---|---|---|")
    for k in alone:
        print(f"| {k} | {alone[k]:.0f} | {np.mean([t[k] for t in together]):.0f} |")


# --- smoke -------------------------------------------------------------------------------------------
SMOKE = {"friction": 0.15, "mass": 1.4, "contact": 0.011}  # a made-up puck, not one of the experiment's


def practise(job):
    name, worlds, steps, start = job
    made = train(Worlds(**worlds), steps, 0, start)
    return name, made


def smoke(pool, start_steps, steps):
    """One made-up puck, one seed. Shows that every arm runs, not which is better."""
    _, begun = practise(("start", {}, start_steps, None))
    print("starting policy, stock puck, success in practice:", begun["curve"], flush=True)
    recordings = {"mujoco": film(MujocoSlide(**SMOKE), np.random.default_rng(7)), "drake": film(DrakeSlide(SMOKE["friction"], SMOKE["mass"]), np.random.default_rng(7))}
    found = {e: fit(r) for e, r in recordings.items()}
    print("fitted:", found, flush=True)
    jobs = [("1 uncalibrated", {}, steps, begun["weights"]),
            ("2 randomized", {"spread": ("even", SPREAD)}, steps, begun["weights"]),
            ("3 randomized, sees pushes", {"spread": ("even", SPREAD), "films": True}, steps, begun["weights"]),
            ("4 calibrated to Drake", {"middle": found["drake"]}, steps, begun["weights"]),
            ("5 calibrated to Drake, narrow", {"middle": found["drake"], "spread": ("bell", NARROW)}, steps, begun["weights"]),
            ("6 ceiling, MuJoCo", {"middle": SMOKE}, steps, begun["weights"]),
            ("6 ceiling, Drake", {"middle": SMOKE, "engine": "drake"}, steps, begun["weights"])]
    done = [("0 start", begun), *pool.map(practise, jobs)]
    print("| arm | practice curve | MuJoCo, % | Drake, % | practice s | learning s |\n|---|---|---|---|---|---|")
    for name, made in done:
        films = "sees" in name
        agent = Agent(films).load(made["weights"])
        results = [100 * np.mean(score(agent, world, 100, films=film_numbers(recordings[e]) if films else None) < SUCCESS_RADIUS)
                   for e, world in (("mujoco", MujocoSlide(**SMOKE)), ("drake", DrakeSlide(SMOKE["friction"], SMOKE["mass"])))]
        print(f"| {name} | {' '.join(f'{100 * s:.0f}' for _, s in made['curve'])} | {results[0]:.0f} | {results[1]:.0f} | "
              f"{made['seconds']['practice']:.0f} | {made['seconds']['learning']:.0f} |", flush=True)


# --- cost --------------------------------------------------------------------------------------------
# Per second & core, six processes at once on an M1 Pro (the `speed` command, 2026-12-26).
RATES = {"mujoco": 1430, "drake": 324, "updates": 218, "updates with films": 214}
SLOWER = 2.0            # a guess: how much slower a core of the rented machine may be with 64 busy
CORES, DOLLARS_PER_HOUR, SETUP_HOURS = 64, 2.55, 0.4
START_STEPS, B, LONG = 200_000, 150_000, 4
TEST_EPISODES = 200


def cost(pucks, seeds):
    """Core-hours & dollars for `pucks` (the control included) & `seeds`, both realities."""
    learn, learn_films = UPDATES_PER_STEP / RATES["updates"], UPDATES_PER_STEP / RATES["updates with films"]
    sim, drake = 1 / RATES["mujoco"], 1 / RATES["drake"]
    films = sim * len(TEST_PUSHES) * (FRAMES[-1] + 1) / (FILM_EVERY * STEPS)  # a new filmed puck every few episodes
    jobs = [START_STEPS * (sim + learn)] * seeds                                # the starting policies
    for steps in (B, LONG * B):
        jobs += [steps * (sim + learn)] * seeds                                 # arm 2
        jobs += [steps * (sim + learn_films + films) + FIRST_FILMS * 155 * sim] * seeds  # arm 3
    jobs += [B * (sim + learn)] * seeds                                         # arm 1
    jobs += [B * (sim + learn)] * (pucks * seeds * 5)                           # arms 4 & 5 twice, arm 6 in MuJoCo
    jobs += [B * (drake + learn)] * (pucks * seeds)                             # arm 6 in Drake
    tests = pucks * seeds * TEST_EPISODES * STEPS * (3 + 6) * (sim + drake)     # 0, 1, 2 & 3 (both lengths); 4, 5 & 6
    core_hours = (sum(jobs) + tests) * SLOWER / 3600
    # At worst the longest job starts when all others are done.
    hours = core_hours / CORES + max(jobs) * SLOWER / 3600 + SETUP_HOURS
    return {"trainings": len(jobs), "core-hours": core_hours, "hours": hours, "dollars": hours * DOLLARS_PER_HOUR}


def print_costs():
    print("| | trainings | core-hours | hours on 64 cores | dollars |\n|---|---|---|---|---|")
    for name, pucks, seeds in (("pilot", 9, 3), ("full", 49, 8)):
        c = cost(pucks, seeds)
        print(f"| {name}: {pucks} pucks, {seeds} seeds | {c['trainings']} | {c['core-hours']:.0f} | {c['hours']:.1f} | {c['dollars']:.2f} |")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("engines", "fits", "speed", "smoke", "cost"))
    p.add_argument("--processes", type=int, default=6)
    p.add_argument("--start-steps", type=int, default=150_000)
    p.add_argument("--steps", type=int, default=50_000)
    a = p.parse_args(argv)
    clock = time.perf_counter()
    with ProcessPoolExecutor(a.processes) as pool:
        {"engines": lambda: engines(pool), "fits": lambda: fits(pool), "speed": lambda: speed(pool, a.processes),
         "smoke": lambda: smoke(pool, a.start_steps, a.steps), "cost": print_costs}[a.what]()
    print(f"({time.perf_counter() - clock:.0f} s)")


if __name__ == "__main__":
    main()
