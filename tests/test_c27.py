"""Tests for C27: payoff/bench_c27.py. A synthetic box, no network, no robot fit."""

import inspect
import json

import numpy as np
import pytest

from payoff import bench_c18 as c18
from payoff import bench_c21 as c21
from payoff import bench_c22 as c22
from payoff import bench_c24 as c24
from payoff import bench_c25 as c25
from payoff import bench_c26 as c26
from payoff import bench_c27 as c27
from payoff import bench_v2 as b2
from payoff import online
from payoff import real_objects as ro
from payoff.mismatch import SAME
from payoff.planner import PlannerConfig
from tests.test_bench_v2 import box  # noqa: F401  (a fixture)

OBJECTS = [{"id": k, "scan": f"{k:03d}"} for k in range(1, 18)]


def jobs():
    return c27.episode_jobs(OBJECTS, c27.ROBOTS, dict.fromkeys(c27.ROBOTS), c27.FREE, c27.DRAWS)


def test_robots_and_episode_numbers_are_new():
    used = set(c22.FRESH) | set(c22.DEV_FITS) | set(c24.REALITIES) | {n for h in c26.HALVES.values() for n in h}
    for design in (c18.DEV, c18.HELD_OUT, c18.CONFIRM, c18.SEARCH):
        used |= set(design.names())
    used |= {f"random {k}" for k in c21.RANDOM} | {f"near {k}" for k in c21.NEAR} | set(b2.REALITIES)
    assert len(set(c27.ROBOTS)) == 60 and not used & set(c27.ROBOTS)
    numbers = {*range(30), 100, 101, *range(200, 205), 900}                    # Benchmarks v1 & v2, C7
    for design in (c18.DEV, c18.HELD_OUT, c18.CONFIRM, c18.SEARCH):
        numbers |= set(range(design.draw, design.draw + len(design.names())))
    for first, n in ((c21.DRAW, 60), (c21.DEV_DRAW, 17), (c22.FRESH_DRAW, 60), (c22.DEV_DRAW, 17), (c24.DRAW, 4),
                     (c25.DEV_DRAW, 100), (710, 120), (910, 34)):               # the last two: C26
        numbers |= set(range(first, first + n))
    assert not numbers & set(c27.FREE) and len(set(c27.FREE)) == len(c27.FREE) >= 60 * c27.DRAWS
    seeds = [k[2] for k in jobs()]
    assert len(seeds) == len(set(seeds)) == 17 * 60 * c27.DRAWS


def test_every_row_is_c25s_and_the_first_draw_comes_first():
    all_jobs = list(jobs().values())
    for i, job in enumerate(all_jobs):
        assert job[4] == "part_b" and job[6]
        assert tuple(job[5]) == (c27.FIRST_ROWS if i < 17 * 60 else c27.MAIN)
        assert all(recipe is c25.CONFIRM[name] for name, recipe in job[5].items())
    assert c25.CONFIRM[c25.PICK] == c25.Recipe((1, 4), (150, 430), "prior", False, 64, True, (3, 3))
    assert c25.CONFIRM[c25.BASE] == c25.Recipe((5,), (545,), "path", False, 0, False, (3, 3))


def test_the_fits_use_the_default_recipe_with_its_guard():
    robot = {**{n: getattr(SAME, n) for n in vars(SAME)}, "pusher_mass": 0.2, "contact_time": 0.04}
    guarded = {**robot, "pusher_mass": 0.1}
    fits = c18.fits_by_reality([{"key": ["random 1", c18.C20], "fitted": robot, "guarded": guarded}])["random 1"]
    used = fits[f"{c18.C20}, C6's surface"]
    assert used.pusher_mass == 0.1 and used.contact_time == SAME.contact_time
    assert "C6's surface" in inspect.getsource(c22.fresh_robots)


def test_no_truth_reaches_the_pick(box, monkeypatch):  # noqa: F811
    """Part B's guess & the films are all it gets: with the true numbers it is told replaced by
    nonsense, only the 'truth' row changes."""
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=3))
    small = {n: c25.Recipe(r.stages, (8,) * len(r.stages), r.loss, r.polish, 8 if r.learn else 0, r.refine)
             for n, r in c25.CONFIRM.items() if n in c27.FIRST_ROWS}
    job = (box, "random 100", SAME, 5, "part_b", small, True)
    a = c25.play(job)["episodes"][0]["rows"]
    monkeypatch.setattr(c25, "true_numbers", lambda obj, friction: {"friction": 1.0, "mass": 5.0, "com_x": 0.0, "com_y": 0.0})
    b = c25.play(job)["episodes"][0]["rows"]
    for row in ("today", *c27.MAIN):
        assert a[row] == b[row]
    assert a["truth"]["believed"] != b["truth"]["believed"]
    assert a[c25.PICK]["learned"] != a[c25.PICK]["believed"]
    json.dumps(a)


def test_the_refits_prior_is_part_bs_guess(box, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ro, "planner_config", lambda size: PlannerConfig(population=8, iterations=1, n_elite=3))
    guesses, real = [], online.FilmCalibrator.__init__

    def init(self, sim, worlds, seed=0, loss="path", guess=None, **settings):
        guesses.append(guess)
        real(self, sim, worlds, seed, loss, guess, **settings)
    monkeypatch.setattr(online.FilmCalibrator, "__init__", init)
    c25.play((box, "random 100", SAME, 5, "part_b", {c25.PICK: c25.Recipe((1, 4), (8, 8), "prior", learn=8, refine=True)}, True))
    first = c22.means(ro.starting_estimate("part_b", None, box))
    assert len(guesses) == 3 and all(c22.means(g) == first for g in guesses)


@pytest.mark.parametrize("every, near, adopted", [
    ("closer", "not shown", True), ("closer", "closer", True), ("closer", "farther", False), ("not shown", "closer", False),
    ("not shown", "farther", False), ("farther", "not shown", False)])
def test_the_decision(every, near, adopted):
    assert c27.decide(every, near).startswith("the pick becomes the default") == adopted


def made_up(gain, near_gain):
    rng, found = np.random.default_rng(0), []
    for o in (*[x["scan"] for x in OBJECTS[1:]], c27.PADLOCK):
        for name in c27.ROBOTS[:6] + c27.ROBOTS[-6:]:
            for d in range(2):
                rows = {}
                for r in (c27.FIRST_ROWS if d == 0 else c27.MAIN):
                    error = 0.05 + 0.002 * rng.standard_normal() - (r == c25.PICK) * (near_gain if name.startswith("near") else gain)
                    rows[r] = {**{m: {"error": error, "lost": False} for m in ("open", "closed")}, "runs": 1,
                               **{k: {"mass": 0.1, "friction": 0.5, "com_x": 0.0, "com_y": 0.0} for k in ("believed", "learned")}}
                true = {"mass": 0.1, "friction": float(rng.uniform(0.2, 0.8)), "com_x": 0.0, "com_y": 0.0}
                found.append({"object": o, "reality": name, "true": true, "rows": rows,
                              "first": {**true, "friction": 0.4, "mass": 0.01 if o == c27.PADLOCK else 0.1}})
    return found


def test_the_report_decides_only_when_complete(capsys):
    c27.report(made_up(0.02, 0.0), True)
    out = capsys.readouterr().out
    assert "**By the rules: the pick becomes the default" in out and "| without the padlock | 384 |" in out
    assert "too light or worse | 24 |" in out and "too heavy or worse | 0 |" in out
    c27.report(made_up(0.05, -0.01), True)  # closer over all, farther on the near robots
    assert "By the rules: nothing is adopted: the pick lands farther on nearly right" in capsys.readouterr().out
    c27.report(made_up(0.02, 0.0)[1:], False)
    out = capsys.readouterr().out
    assert "No decision" in out and "By the rules" not in out
