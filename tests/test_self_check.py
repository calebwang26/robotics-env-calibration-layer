"""Tests for C26: payoff/self_check.py & the report of payoff/bench_c26.py. Synthetic boxes, no
network, no private data."""

import numpy as np
import pytest

from payoff import bench_c22 as c22
from payoff import bench_c26 as c26
from payoff import bench_v2 as b2
from payoff import posterior as po
from payoff import real_objects as ro
from payoff import self_check as sc
from payoff.calibrate import CmaCalibrator
from payoff.mismatch import SAME
from tests.test_bench_v2 import box  # noqa: F401  (a fixture)

FEW = 24  # worlds per fit: enough to run every step, far too few to calibrate


class World:
    """The planner's side (sim, guess, films) & a camera on a box with this friction & mass."""

    def __init__(self, obj, friction=0.4):
        self.sim, self.real_sim, self.asked = c22.CountingSim(obj), b2.ScanSim(obj), []
        self.real = self.real_sim.model_with(b2.scan_numbers(obj, friction), SAME)
        self.start = b2.rest_state(self.real)
        self.sim.start = self.sim.seen(self.start)
        self.guess = ro.starting_estimate("defaults", None, obj)
        self.pushes, _ = b2.calibration_pushes(self.sim, self.real_sim, self.real, self.start, self.guess,
                                               b2.Row("", "defaults", pushes=2), 5)

    def act(self, pushes):
        self.asked.append(len(pushes.force_xy))
        return b2.record(self.real_sim, self.real, self.start, pushes, 6)

    def close(self):
        self.sim.close()
        self.real_sim.close()


@pytest.fixture(scope="module")
def world(box):  # noqa: F811
    w = World(box)
    yield w
    w.close()


def run(w, **settings):
    w.asked.clear()
    return sc.calibrate(w.sim, w.guess, w.pushes, w.act, 5, worlds=FEW, **settings)


def test_off_and_never_triggered_are_the_plain_fit_exactly(world):
    plain = CmaCalibrator(world.sim, FEW, 5)(world.guess, world.pushes)
    off, never = run(world), run(world, threshold=np.inf)
    assert world.asked == []
    for checked in (off, never):
        assert checked.estimate == plain and checked.extra == 0 and checked.pushes is world.pushes
    assert off.warning is None and set(never.warning) == set(sc.SIGNALS)


@pytest.mark.parametrize("signal", sc.SIGNALS)
def test_a_warning_pushes_more_and_fits_all_films(world, signal):
    checked = run(world, threshold=-1.0, signal=signal, extra=3)
    assert world.asked == [3] and checked.extra == 3
    assert checked.pushes.seen.shape[0] == len(world.pushes.force_xy) + 3
    np.testing.assert_array_equal(checked.pushes.force_xy[:2], world.pushes.force_xy)
    assert checked.estimate != run(world).estimate


def test_the_extra_pushes_are_sized_from_the_fit_not_the_guess(world):
    seen = []

    def act(pushes):
        seen.append(pushes.force_xy)
        return world.act(pushes)
    for scale in (1.0, 3.0):
        best = sc.replace(world.guess, params={**world.guess.params, "mass": sc.replace(
            world.guess.params["mass"], mean=scale * world.guess.params["mass"].mean)})
        sc.push_more(world.sim, world.guess, best, world.pushes, act, 5, worlds=FEW)
    assert (np.linalg.norm(seen[1], axis=1) > 1.5 * np.linalg.norm(seen[0], axis=1)).all()


def test_the_signal_never_reads_the_truth(box, world, monkeypatch):  # noqa: F811
    """Same guess, commands & films, every true number changed: the same warning & answer, to the
    last bit. The benchmark's whole episode is checked, so a leak there would show too."""
    monkeypatch.setattr(sc, "WORLDS", FEW)
    monkeypatch.setattr(c22, "WORLDS", FEW)
    monkeypatch.setattr(sc.push_more, "__defaults__", (FEW, sc.EXTRA))
    monkeypatch.setattr(c22, "land", lambda *a: {m: {"error": 0.0, "lost": False} for m in ("open", "closed")})
    job = (box, "random 400", SAME, b2.seeds_of(box, 0, 1)[0], "defaults")
    right = c26.play(job)["episodes"][0]
    true_numbers = c26.true_numbers
    monkeypatch.setattr(c26, "true_numbers", lambda *a: {n: 2 * v for n, v in true_numbers(*a).items()})
    lied = c26.play(job)["episodes"][0]
    assert lied["true"] != right["true"]
    assert lied["warning"] == right["warning"]
    assert {r: v["believed"] for r, v in lied["rows"].items()} == {r: v["believed"] for r, v in right["rows"].items()}


def test_the_warning_is_c22s_numbers(world):
    """Cloud & disagreement as the C22 benchmark computes them from its shorter fit."""
    long, short = po.Recorder(world.sim, 40, 5), po.Recorder(world.sim, FEW, 5)
    best = long(world.guess, world.pushes)
    short(world.guess, world.pushes)
    n = len(short.units)
    np.testing.assert_array_equal(long.units[:n], short.units)
    cloud = po.plausible(short.units, short.losses, short.scorer(world.pushes), np.random.default_rng([5, 7]))
    old, sc.CLOUD_FROM = sc.CLOUD_FROM, n
    try:
        warning = sc.warnings(long, best, world.pushes, 5)
    finally:
        sc.CLOUD_FROM = old
    assert warning["disagreement"] == sc.log_distance(c22.means(best), long.to_params(cloud.moments()[0]))
    assert CmaCalibrator(world.sim, c22.WORLDS).budget() == sc.CLOUD_FROM


def made_up(gain_when_warned, gain_otherwise):
    """Episodes with known landings: every fourth is warned."""
    found = []
    for i in range(6):
        for j in range(4):
            for s in c26.STARTS:
                warned = (i + j) % 4 == 0
                gain = gain_when_warned if warned else gain_otherwise
                row = lambda e: {"open": {"error": e, "lost": False}, "closed": {"error": e, "lost": False},  # noqa: E731
                                 "believed": {"mass": 1.0, "friction": 0.5}}
                found.append({"object": f"o{i}", "reality": f"r{j}", "start": s, "true": {"mass": 1.0, "friction": 0.4},
                              "warning": {"disagreement": float(warned), "width": 0.1},
                              "spent": {k: 100 for k in ("today, fit", "fit", "check", "second fit", *(f"{r}, plans" for r in ("today", c26.BASE, c26.ALWAYS)))},
                              "rows": {"today": row(0.06), c26.BASE: row(0.05), c26.ALWAYS: row(0.05 - gain)}})
    return found


def test_random_extra_minus_self_check():
    main = c26.MAIN
    for warned_gain, other_gain, expected in ((0.04, 0.0, 3.0 * 0.25), (0.01, 0.01, 0.0), (0.0, 0.04, -3.0 * 0.25)):
        table = c26.Table(made_up(warned_gain, other_gain))
        value, low, high = c26.differences(table, table.warned("disagreement", 0.5), "closed")[main]
        assert value == pytest.approx(expected, abs=1e-9)  # share 1/4: 1/4 x 4 cm - 1/4 x 1/4 x 4 cm
        assert low <= value + 1e-9 and high >= value - 1e-9


def test_the_report_adds_up(capsys):
    c26.report(made_up(0.04, 0.0), "disagreement", 0.5, "made up")
    text = capsys.readouterr().out
    line = lambda arm: next(x for x in text.splitlines() if x.startswith(f"| {arm} |"))  # noqa: E731
    assert "| 4.00 [" in line("self-check") and "| 4.75 [" in line("random extra")  # 5 cm - 1/4 x 4; - 1/4 x 1
    assert "| 0.75 | 325 |" in line("self-check") and "| 0.75 | 225 |" in line("random extra")


def test_a_partial_confirmation_gives_no_decision(monkeypatch, capsys):
    monkeypatch.setattr(c26.c18, "read", lambda path: [{"episodes": made_up(0.04, 0.0), "seconds": 1.0}])
    c26.main(["confirm", "--report"])
    text = capsys.readouterr().out
    assert "No decision" in text and "By the rules" not in text


def test_decision():
    up, zero, down = (1.0, 0.2, 2.0), (0.1, -0.2, 0.5), (-1.0, -2.0, -0.1)
    assert c26.decide(up, up).startswith("the self-check works")
    assert c26.decide(up, zero).startswith("not shown") and c26.decide(zero, up).startswith("not shown")
    assert c26.decide(down, up).startswith("the self-check picks the wrong")


def test_design_keeps_away_from_c22_and_c25():
    assert not set(c26.FITS) & (set(c22.DEV_FITS) | set(c22.FRESH))
    assert not set(c26.HALVES["pick"]) & set(c26.HALVES["check"])
    assert sorted(c26.HALVES["pick"] + c26.HALVES["check"]) == sorted(c26.FITS)
    draws = {first + k for first in c26.STARTS.values() for k in range(len(c26.FITS))}
    assert len(draws) == 2 * len(c26.FITS) and min(draws) >= 910 and max(draws) < 950
    assert not set(c26.FRESH) & (set(c26.FITS) | set(c22.DEV_FITS) | set(c22.FRESH))
    objects = [{"scan": "a", "id": 1}, {"scan": "b", "id": 2}]
    fresh = {j[3] for j in c26.make_jobs(objects, "confirm", {n: SAME for n in c26.FRESH}).values()}
    seen = {j[3] for h in c26.HALVES for j in c26.make_jobs(objects, h).values()}
    assert len(fresh) == 2 * 2 * len(c26.FRESH) and not fresh & seen
