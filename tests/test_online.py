"""Tests for C25: payoff/online.py & payoff/bench_c25.py. A synthetic box, no network."""

import json
from dataclasses import replace

import numpy as np
import pytest

from payoff import bench_c18 as c18
from payoff import bench_c22 as c22
from payoff import bench_c25 as c25
from payoff import bench_v2 as b2
from payoff import online
from payoff import real_objects as ro
from payoff.calibrate import CmaCalibrator, box_paths
from payoff.env import BOX_XY
from payoff.mismatch import SAME
from payoff.planner import PlannerConfig
from tests.test_bench_v2 import box  # noqa: F401  (a fixture)

SMALL = PlannerConfig(population=8, iterations=2, n_elite=3)
LEARNS = c25.Recipe((2, 3), (16, 16), "noise", learn=16)


@pytest.fixture()
def episode(box):  # noqa: F811
    ep = c25.Episode(box, "random 100", SAME, b2.seeds_of(box, 0, 1)[0])
    yield ep
    ep.close()


def moved(ep, x, y, turn):
    """The resting object somewhere else, turned."""
    state = ep.start.copy()
    state[BOX_XY] = x, y
    w, z = np.cos(turn / 2), np.sin(turn / 2)
    a, b, c, d = state[4:8]
    state[4:8] = w * a - z * d, w * b - z * c, w * c + z * b, w * d + z * a
    return state


def test_with_everything_off_it_is_benchmark_v2s_calibration_and_landing(box, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ro, "planner_config", lambda size: SMALL)
    seed = b2.seeds_of(box, 0, 1)[0]
    line = c25.play((box, "random 100", SAME, seed, "part_b", {"today": c25.Recipe(), "truth": c25.Recipe()}, True))
    rows = line["episodes"][0]["rows"]
    old = c22.play((box, "random 100", SAME, seed, "part_b", ("truth", "today")))["episodes"][0]["rows"]
    for row in ("today", "truth"):
        for what in ("open", "closed", "believed", "runs"):
            assert rows[row][what] == old[row][what], (row, what)
    assert rows["today"]["learned"] == rows["today"]["believed"]
    json.dumps(line)


def test_films_from_the_usual_start_change_nothing(episode):
    sim, estimate = episode.sim, c25.starting("part_b", None, episode.obj)
    pushes = episode.test_pushes(online.next_pushes(sim, estimate, 0, 2, 3), 0)
    np.testing.assert_array_equal(online.film_paths(sim, [sim.base], online.films(sim, pushes)), box_paths(sim, [sim.base], pushes))
    a, b = CmaCalibrator(sim, 24, 3)(estimate, pushes), online.FilmCalibrator(sim, 24, 3)(estimate, online.films(sim, pushes))
    assert c22.means(a) == c22.means(b)


def test_each_push_is_simulated_from_where_it_started(episode, monkeypatch):
    """Three films from three places, a camera without errors, & a planning world that is reality:
    the true numbers must reproduce the films exactly, & only from the right starts."""
    monkeypatch.setattr(b2.bv, "NOISE_JITTER_MM", 0.0)
    monkeypatch.setattr(b2.bv, "NOISE_OFFSET_MM", 0.0)
    ep, sim = episode, episode.sim
    sim.reality = b2.reality_of("random 100")
    numbers = b2.scan_numbers(ep.obj, ep.true["friction"])
    world = sim.model_with(numbers)
    parts = []
    for k, state in enumerate((ep.start, moved(ep, 0.2, -0.1, 0.7), moved(ep, -0.15, 0.05, -2.0))):
        at = state[BOX_XY]
        command = at - [0.12, 0.0], np.array([4.0, 0.0])
        parts.append(ep.task_film(state, command, k))
        np.testing.assert_allclose(parts[-1].start[0, BOX_XY], at)
    films = online.join(*parts)
    paths = online.film_paths(sim, [world, world], films)
    assert np.abs(films.seen[:, -1, :2] - films.start[:, BOX_XY]).max() > 0.01  # they did move
    np.testing.assert_allclose(paths[1], films.seen, atol=1e-5)
    wrong = online.film_paths(sim, [world], replace(films, start=np.tile(films.start[0], (3, 1))))[0]
    assert np.abs(wrong[1:] - films.seen[1:])[..., :2].max() > 0.05
    fit = online.FilmCalibrator(sim, 0, loss="noise")
    right = fit.score([fit.to_units(numbers)], fit.objective(None, films), films)
    assert right[0] < 1e-3


@pytest.mark.parametrize("loss", ["noise", "prior"])
def test_the_refinements_residuals_are_the_loss(episode, loss):
    sim, estimate = episode.sim, c25.starting("part_b", None, episode.obj)
    films = online.films(sim, episode.test_pushes(online.next_pushes(sim, estimate, 0, 2, 3), 0))
    fit = online.FilmCalibrator(sim, 0, loss=loss, guess=estimate)
    units = np.array([[0.5, 0.55, 0.5, 0.5], [0.4, 0.6, 0.45, 0.5]])
    paths = fit.paths(units, films)
    loss, resid = fit.objective(None, films)(units, paths.copy()), fit.residuals(None, films)(units, paths.copy())
    np.testing.assert_allclose((resid ** 2).sum(axis=1), loss, rtol=1e-9)


def test_stages_size_the_next_push_from_the_new_estimate_and_keep_its_direction(episode):
    sim, asked = episode.sim, []

    def act(pushes, first):
        asked.append((first, pushes))
        return episode.test_pushes(pushes, first)
    guess = c25.starting("light", episode.true, episode.obj)
    _, done = online.calibrate_in_stages(sim, guess, (1, 1, 3), (16, 16, 16), act, 3, "noise")
    assert [f for f, _ in asked] == [0, 1, 2] and done.seen.shape[0] == 5
    all_at_once = online.next_pushes(sim, guess, 0, 5, 3)
    way = lambda f: f / np.linalg.norm(f, axis=1, keepdims=True)  # noqa: E731
    np.testing.assert_allclose(way(done.force_xy), way(all_at_once.force_xy))
    np.testing.assert_array_equal(done.force_xy[0], all_at_once.force_xy[0])
    assert (np.linalg.norm(done.force_xy[1:], axis=1) != np.linalg.norm(all_at_once.force_xy[1:], axis=1)).all()


def test_staged_films_have_the_same_camera_errors_as_films_made_at_once(episode):
    pushes = online.next_pushes(episode.sim, c25.starting("part_b", None, episode.obj), 0, 5, 3)
    whole = episode.test_pushes(pushes, 0).seen
    cut = [replace(pushes, pusher_xy=pushes.pusher_xy[a:b], force_xy=pushes.force_xy[a:b]) for a, b in ((0, 2), (2, 5))]
    np.testing.assert_array_equal(np.concatenate([episode.test_pushes(cut[0], 0).seen, episode.test_pushes(cut[1], 2).seen]), whole)


def test_no_true_number_reaches_the_estimate(episode, box):  # noqa: F811
    """The same films must give the same numbers, whatever the hidden object is."""
    films, guess = [], c25.starting("defaults", None, episode.obj)

    def act(pushes, first):
        films.append(episode.test_pushes(pushes, first))
        return films[-1]
    a, done = online.calibrate_in_stages(episode.sim, guess, (2, 3), (16, 16), act, 3, "noise")
    # 8 times the mass (& so 8 times the inertia, exactly), other friction, another robot.
    heavier = {**box, "mass_kg": 8 * box["mass_kg"], "inertia": (8 * np.array(box["inertia"])).tolist()}
    other = c25.Episode(heavier, "random 101", SAME, 77)
    try:
        other.sim.start = episode.sim.start
        again = iter(films)
        b, same = online.calibrate_in_stages(other.sim, guess, (2, 3), (16, 16), lambda pushes, first: next(again), 3, "noise")
        assert c22.means(a) == c22.means(b)
        film = episode.task_film(episode.start, (done.pusher_xy[0], done.force_xy[0]), 0)
        c, d = (online.keep_learning(s, a, done, film, 16, 3, "noise", guess)[0] for s in (episode.sim, other.sim))
        assert c22.means(c) == c22.means(d) != c22.means(a)
    finally:
        other.close()


def test_learning_changes_only_what_comes_after_the_look(box, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ro, "planner_config", lambda size: SMALL)
    seed = b2.seeds_of(box, 0, 1)[0]
    rows = c25.play((box, "random 100", SAME, seed, "part_b", {"no": replace(LEARNS, learn=0), "yes": LEARNS}, True))["episodes"][0]["rows"]
    assert rows["yes"]["open"] == rows["no"]["open"] and rows["yes"]["believed"] == rows["no"]["believed"]
    assert rows["yes"]["learned"] != rows["yes"]["believed"] and rows["yes"]["closed"] != rows["no"]["closed"]
    assert rows["yes"]["runs"] - rows["no"]["runs"] == 24 * 6  # 16 worlds end after 3 generations of 8


def test_learning_goes_on_over_more_task_pushes(box, monkeypatch):  # noqa: F811
    """With 3 task pushes the second film starts away from the origin."""
    monkeypatch.setattr(ro, "planner_config", lambda size: replace(SMALL, n_pushes=3))
    seen, real = [], online.keep_learning
    monkeypatch.setattr(online, "keep_learning", lambda sim, e, done, new, *a: seen.append(new) or real(sim, e, done, new, *a))
    c25.play((box, "random 100", SAME, b2.seeds_of(box, 0, 1)[0], "part_b", {"yes": LEARNS}, True))
    assert len(seen) == 2
    assert np.linalg.norm(seen[1].start[0, BOX_XY]) > 0.01
    np.testing.assert_allclose(seen[1].start[0, BOX_XY], seen[1].seen[0, 0, :2], atol=0.02)


def test_a_stopped_run_picks_up_where_it_was(box, tmp_path, monkeypatch):  # noqa: F811
    path = str(tmp_path / "lines.jsonl")
    recipes = {"today": c25.Recipe(worlds=(8,))}
    jobs = {(box["scan"], "random 100", s, "defaults"): (box, "random 100", SAME, s, "defaults", recipes, False) for s in (1, 2)}
    first = dict(list(jobs.items())[:1])
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(c25.play(next(iter(first.values())))) + "\n" + '{"key": ["cut o')
    played = []

    class Pool:  # the real one starts processes, which is slow & hides what they did
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def imap_unordered(self, f, todo): return (played.append(j[3]) or f(j) for j in todo)
    monkeypatch.setattr(c18.multiprocessing, "get_context", lambda kind: type("C", (), {"Pool": Pool}))
    done = c18.run(c25.play, jobs, path, 1)
    assert played == [2] and len(done) == 2


def test_the_confirmation_uses_new_episodes_and_equal_budgets(box):  # noqa: F811
    objects = [{"id": k, "scan": str(k)} for k in range(c22.N_OBJECTS)]
    seen = {k[2] for k in c25.dev_jobs(objects, {}, ("defaults",), (0,), True)}
    jobs = c25.confirm_jobs(objects)
    assert len(jobs) == 17 * 17 * 8 and not seen & {k[2] for k in jobs}
    numbers = {(k[2] - 500) % 1000 for k in jobs}
    assert min(numbers) == 817 and max(numbers) == 884  # C24 uses 700 to 703, a timing run 900
    line = c25.play((box, "random 100", SAME, 5, "part_b", {n: c25.CONFIRM[n] for n in (c25.BASE, c25.PICK)}, False))
    runs = {n: r["runs"] for n, r in line["episodes"][0]["rows"].items()}
    learning = online.FilmCalibrator(c22.CountingSim(box), 64).budget() * 6
    assert runs[c25.BASE] == pytest.approx(runs[c25.PICK] + learning, rel=0.01)
    assert runs[c25.BASE] >= runs[c25.PICK] + learning


def test_the_confirmations_verdict():
    rng, found = np.random.default_rng(0), []
    for s in c25.CONFIRM_DRAWS:
        for o in range(17):
            for r in range(17):
                for _ in range(2):
                    e = {n: {"closed": {"error": 0.03 + 0.005 * rng.standard_normal()}} for n in c25.CONFIRM}
                    e[c25.PICK]["closed"]["error"] -= 0.01
                    found.append({"object": str(o), "reality": str(r), "start": s, "rows": e})
    verdicts = {(s, p): c22.verdict(c25.compare([e for e in found if e["start"] == s], p, "closed"))
                for s in c25.CONFIRM_DRAWS for p in c25.PAIRS}
    assert verdicts["defaults", (c25.BASE, c25.PICK)] == "closer"
    assert c25.conclude(verdicts)[0]
    assert not c25.conclude({**verdicts, ("good", (c25.BASE, c25.PICK)): "farther"})[0]
    assert not c25.conclude({**verdicts, ("defaults", (c25.BASE, c25.PICK)): "not shown"})[0]
    with pytest.raises(AssertionError):
        c25.compare(found[1:], c25.PAIRS[0], "closed")
