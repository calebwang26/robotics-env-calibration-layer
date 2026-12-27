"""The unattended C29 run (payoff/run_c29.py), end to end with a few steps, two pucks & one seed."""

import json
import math
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium_robotics")
pytest.importorskip("pydrake")

from payoff import run_c29 as r  # noqa: E402

TINY = r.Plan(pucks=2, seeds=1, start_steps=200, steps=200, episodes=2, start_episodes=2, checks=4, check_episodes=1,
              last_episodes=1, start_limit=0.0, fit_worlds=8, first_films=2)
EASY = {"ceiling": -1, "room": -101, "last fifth": 101, "reads": -101, "fit": 99, "good fits": 0, "dollars": 60.0,
        "half-width": 1e9}
SPEEDS = {"mujoco": 1000, "drake": 300, "updates": 200, "updates with films": 200}


def go(folder, stage="auto", hours=5.0, tests=()):
    runner = r.Runner(str(folder), 4, 0.5, hours, TINY, replace(TINY, stage="full"), tests)
    if not runner.folder.has("speed.json"):
        runner.folder.write("speed.json", SPEEDS)
    code = r.finish(runner, stage)
    return code, (folder / "status.txt").read_text().splitlines()[-1]


def results(folder, stage):
    return {str(p.relative_to(folder)): p.stat().st_mtime_ns for p in (folder / stage).rglob("*") if p.is_file()}


def test_every_ending_of_one_run(tmp_path, monkeypatch):
    """Crash twice -> FAILED; go on, a gate fails -> STOPPED; with easy gates -> done report. Finished work is kept."""
    monkeypatch.setenv("C29_TEST_CRASH", "arm5x1_s0_drake_p1.pt:2")
    code, last = go(tmp_path)
    assert code == 1 and last.startswith("FAILED: ") and "arm5x1_s0_drake_p1.pt" in last
    assert (tmp_path / "failures.txt").read_text().count("crashed on purpose") >= 2
    before = results(tmp_path, "pilot")
    assert len(before) > 20

    monkeypatch.setattr(r, "LIMITS", {**EASY, "room": 101})
    code, last = go(tmp_path)
    assert code == 2 and last.startswith("STOPPED by gate 2: ")
    gates = json.loads((tmp_path / "gates.json").read_text())
    assert not gates["all pass"] and set(gates["gates"]) == {*"1234567", *r.NO_STOP}
    assert all({"value", "limit", "pass"} <= set(g) for g in gates["gates"].values())
    assert not (tmp_path / "full").exists()  # nothing of the full run is touched before all gates pass
    after = results(tmp_path, "pilot")
    assert {k: after[k] for k in before} == before

    monkeypatch.setattr(r, "LIMITS", EASY)
    code, last = go(tmp_path)
    assert code == 0 and last == "done report"
    assert results(tmp_path, "pilot") == after
    text = (tmp_path / "report.md").read_text()
    assert "Arm 5 minus arm 3" in text and "Drake, the headline" in text and "MuJoCo with hidden numbers" in text
    assert "buying an arm" in text and "arm 7 minus arm 2" in text and "best case" in text
    guided = [k for k in results(tmp_path, "full") if "/train/arm7" in k]
    assert len(guided) == 3  # once per puck (the control too), not once per reality

    done = results(tmp_path, "full")
    assert go(tmp_path) == (0, "done report") and results(tmp_path, "full") == done

    # the machine is lost & the copy of the folder is incomplete: the same report comes out
    gone = ["start/s0.pt", "record/drake_p0.json", "train/arm5x1_s0_drake_p0.pt", "train/arm3x4_s0.pt", "score/arm5x1_s0_drake_p0.json"]
    cut = ["train/arm7x1_s0_both_p1.pt", "score/arm7x1_s0_mujoco_p1.json", "record/mujoco_p1.json"]
    for name in gone:
        (tmp_path / "full" / name).unlink()
    for name in cut:
        path = tmp_path / "full" / name
        path.write_bytes(path.read_bytes()[:-20])
    (tmp_path / "report.md").unlink()
    assert go(tmp_path) == (0, "done report") and (tmp_path / "report.md").read_text() == text
    redone = {k for k, v in results(tmp_path, "full").items() if v != done[k]}
    assert redone == {f"full/{name}" for name in gone + cut}


def test_too_little_time_stops_before_any_job(tmp_path):
    code, last = go(tmp_path, hours=0.0001)
    assert code == 2 and last.startswith("STOPPED by gate 6: ") and not (tmp_path / "pilot").exists()


def test_full_run_needs_passed_gates(tmp_path):
    assert go(tmp_path, "full")[1].startswith("FAILED: ")
    (tmp_path / "gates.json").write_text(json.dumps({"all pass": False}))
    assert go(tmp_path, "full")[1].startswith("FAILED: ") and not (tmp_path / "full").exists()


def test_pilot_and_full_share_nothing():
    big = replace(r.FULL, pucks=2 * r.FULL.pucks)
    pucks = [{tuple(p.values()) for p in r.draw_pucks(plan)[:-1]} for plan in (r.PILOT, big)]
    assert not pucks[0] & pucks[1]
    seeds = [{r.train_seed(plan, s, again) for s in range(plan.seeds) for again in (False, True)} for plan in (r.PILOT, big)]
    assert not seeds[0] & seeds[1]
    tests = []
    for plan in (r.PILOT, big):
        blocks = [range(f, f + plan.episodes) for f in (r.first_episode(plan, p) for p in range(plan.pucks + 1))]
        blocks += [range(f, f + plan.start_episodes) for f in (r.first_episode(plan, 9_000) + 1_000 * s for s in range(plan.seeds))]
        tests.append({k for b in blocks for k in b})
        assert len(tests[-1]) == sum(len(b) for b in blocks)
    assert not tests[0] & tests[1]


def test_hidden_pucks_are_balanced_and_grow_without_changing():
    pucks = r.draw_pucks(r.FULL)
    assert pucks[-1] == r.GUESS
    up = np.array([[p[k] > g for k, g in r.GUESS.items()] for p in pucks[:-1]])
    assert (np.unique(up, axis=0, return_counts=True)[1] == 6).all()
    off = np.exp(np.abs(np.log([[p[k] / g for k, g in r.GUESS.items()] for p in pucks[:-1]])))
    assert off.min() >= 1.35 and off.max() <= 1.6
    assert r.draw_pucks(replace(r.FULL, pucks=56))[:48] == pucks[:-1]


def test_verdicts_are_the_rules():
    assert set(r.MAIN) == set(r.SEARCH_SAYS) == {r.BEATS, r.WORSE, r.SAME, r.NOT_SHOWN}
    assert r.verdict(8, 2, 14) == r.BEATS and r.verdict(-8, -14, -2) == r.WORSE
    assert r.verdict(3, 1, 6) == r.SAME and r.verdict(3, -12, 14) == r.NOT_SHOWN
    assert r.arm_advice(r.SAME, True, False).startswith("Do not buy")
    assert "as good as" in r.arm_advice(r.SAME, True, True) and "as good as" not in r.arm_advice(r.BEATS, True, True)
    assert r.arm_advice(r.NOT_SHOWN, True, True).startswith("No decision")


def test_the_file_is_never_half_written(tmp_path):
    folder = r.Folder(str(tmp_path))
    folder.write("a/b.json", [1])
    assert folder.read("a/b.json") == [1] and os.listdir(tmp_path / "a") == ["b.json"]


@pytest.mark.parametrize("body, says", [("assert False", "1 failures"), ("import pytest; pytest.skip('no Drake')", "1 skipped")])
def test_auto_stops_if_a_test_fails_or_is_skipped(tmp_path, body, says):
    fake = tmp_path / "test_fake.py"
    fake.write_text(f"def test_good():\n    pass\n\n\ndef test_bad():\n    {body}\n")
    code, last = go(tmp_path, tests=(str(fake),))
    assert code == 1 and last.startswith("FAILED: the tests must all run")
    assert says in (tmp_path / "status.txt").read_text() and not (tmp_path / "pilot").exists()


def test_auto_runs_both_test_files_by_default(tmp_path):
    runner = r.Runner(str(tmp_path), 1, 1, 1)
    assert [os.path.basename(t) for t in runner.tests] == ["test_c29.py", "test_run_c29.py"] and all(map(os.path.exists, runner.tests))


def made_up_pilot(root, control=0.5, drake=None, curve5=None, curve7=None, curve6=None, plan=r.PILOT, cores=64, price=2.55):
    """A finished pilot with invented scores that pass every gate; `control` is the control puck's success."""
    folder = r.Folder(str(root))
    success = {"0": 0.2, "1": 0.3, "2": 0.5, "3": 0.7, "4": 0.7, "5": 0.75, "6": 0.9, "7": 0.5}
    distances = lambda share: [0.0 if k < round(200 * share) else 1.0 for k in range(200)]  # noqa: E731
    for j in r.score_jobs(plan):
        share = control if j.puck == plan.pucks else 0.4 if j.swapped else success[j.arm]
        if drake and j.puck < plan.pucks and j.reality == "drake":
            share += drake(j)
        folder.write(j.file(plan), distances(share))
    for j in r.train_jobs(plan):
        curve = [0.1] * 6 + [0.75] * 4
        if j.arm == "5" and curve5:
            curve = curve5
        if j.arm == "6" and curve6:
            curve = curve6
        if j.arm == "7" and curve7:
            curve = curve7
        if j.puck == plan.pucks:
            curve = [0.0] * 9 + [control]
        folder.write(j.file(plan), {"curve": [(0, c) for c in curve]})
    pucks = r.draw_pucks(plan)
    for j in r.record_jobs(plan):
        good = pucks[j.puck]["friction"] * (1.02 if j.puck < plan.pucks else 1 + 10 * control)
        folder.write(j.file(plan), {"fit": {"friction": good}})
    folder.write_twice("spent.json", {"hours": 1.0, "dollars": 1.0, "machines": []})
    folder.write("speed.json", {"mujoco": 1430, "drake": 324, "updates": 218, "updates with films": 214})
    return r.Runner(str(root), cores, price, 100, tests=())


def test_the_control_puck_counts_in_no_gate_and_no_comparison(tmp_path):
    seen = []
    for control in (0.0, 1.0):
        runner = made_up_pilot(tmp_path / str(control), control)
        seen.append((r.compute_gates(runner.folder, r.PILOT), [r.difference(runner.folder, r.PILOT, "5", a, e).tolist() for a in "0123" for e in r.REALITIES]))
    assert seen[0] == seen[1] and all(g["pass"] for g in seen[0][0].values())
    assert np.shape(seen[0][1][0]) == (r.PILOT.pucks, r.PILOT.seeds)
    # the same score files with the control in them do differ, so the check above can fail
    ends = [r.successes(r.Folder(str(tmp_path / c)), r.PILOT, "5", "drake").mean() for c in ("0.0", "1.0")]
    assert ends[0] != ends[1]


def test_gate_3_compares_pairs_of_checks(tmp_path):
    passes = lambda name, last: r.compute_gates(made_up_pilot(tmp_path / name, curve5=[0.1] * 6 + last).folder, r.PILOT)["3"]["pass"]  # noqa: E731
    assert passes("one lucky check", [0.75, 0.75, 0.75, 0.80])
    assert not passes("still learning", [0.70, 0.70, 0.75, 0.75])
    assert not passes("missing", [0.75, 0.75, 0.75, float("nan")])


def test_pucks_are_added_only_as_far_as_the_money_goes(tmp_path):
    def stage(name, by_puck):
        runner = made_up_pilot(tmp_path / name, drake=lambda j: by_puck * (1 if j.puck % 2 else -1) if j.arm == "5" else 0)
        code = r.finish(runner, "gates")
        return code, json.loads((tmp_path / name / "gates.json").read_text()), (tmp_path / name / "status.txt").read_text().splitlines()[-1]

    code, gates, _ = stage("even", 0.02)
    assert code == 0 and gates["full plan"]["pucks"] == 48
    code, gates, _ = stage("some spread", 0.24)  # sp = 25.7 points: 7.3 with 48 pucks, 6.7 with 56
    assert code == 0 and gates["full plan"]["pucks"] == 56 and gates["gates"]["7"]["value"] <= 7
    slow = made_up_pilot(tmp_path / "slow", drake=lambda j: 0.24 * (1 if j.puck % 2 else -1) if j.arm == "5" else 0)
    slow.folder.write("speed.json", {"mujoco": 520, "drake": 118, "updates": 79, "updates with films": 78})
    assert r.finish(slow, "gates") == 2  # $59 for 48 pucks: affordable, but no money for the 8 more it needs
    gates = json.loads((tmp_path / "slow" / "gates.json").read_text())
    assert gates["full plan"]["pucks"] == 48 and gates["gates"]["6"]["pass"] and not gates["gates"]["7"]["pass"]
    assert (tmp_path / "slow" / "status.txt").read_text().splitlines()[-1].startswith("STOPPED by gate 7: ")


def test_the_whole_run_never_passes_100_dollars(tmp_path):
    runner = r.Runner(str(tmp_path), 64, 2.55, 1000)
    assert runner.paid() + runner.left() * 2.55 == pytest.approx(100, abs=0.01)
    assert not runner.affordable(77 / 2.55) and runner.affordable(59 / 2.55)
    runner.before["dollars"] = 51.0  # spent earlier: the 59 dollars no longer fit
    assert not runner.affordable(59 / 2.55)


def test_spending_on_earlier_machines_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(r.socket, "gethostname", lambda: "first")
    one = r.Runner(str(tmp_path), 64, 2.0, 30)
    one.began -= 10 * 3600
    one.note_spending()
    again = r.Runner(str(tmp_path), 64, 2.0, 30)  # the same machine: its setup counts once
    assert again.spent() == pytest.approx(10.4, abs=0.01) and again.paid() == pytest.approx(20.8, abs=0.01)
    monkeypatch.setattr(r.socket, "gethostname", lambda: "second")
    two = r.Runner(str(tmp_path), 32, 0.5, 30)
    assert two.spent() == pytest.approx(10.8, abs=0.01) and two.paid() == pytest.approx(21.0, abs=0.01)
    assert two.left() == pytest.approx(19.2, abs=0.01)
    (tmp_path / "spent.json").write_text('{"hours": 1')  # cut short: its copy is used
    assert r.Runner(str(tmp_path), 32, 0.5, 30).spent() == pytest.approx(10.8, abs=0.01)
    (tmp_path / "copy_of_spent.json").write_text("")
    lost = r.Runner(str(tmp_path), 32, 0.5, 30)
    assert r.finish(lost, "auto") == 1  # never starts again from zero hours
    assert "FAILED: there are results but no readable spent.json" in (tmp_path / "status.txt").read_text()


def test_a_cheaper_machine_makes_the_run_cheaper_not_bigger(tmp_path):
    plans = {}
    for name, cores, price in (("agreed", 64, 2.55), ("spot", 32, 0.5)):
        runner = made_up_pilot(tmp_path / name, drake=lambda j: 0.35 * (1 if j.puck % 2 else -1) if j.arm in "25" else 0, cores=cores, price=price)
        r.finish(runner, "gates")
        gates = json.loads((tmp_path / name / "gates.json").read_text())
        plans[name] = gates["full plan"], gates["gates"]["6"]["value"]
    assert plans["agreed"][0] == plans["spot"][0] and plans["agreed"][0]["pucks"] > 48
    assert plans["spot"][1] < plans["agreed"][1] / 2


def test_a_file_cut_short_counts_as_missing(tmp_path):
    folder = r.Folder(str(tmp_path))
    folder.write("a.pt", {"weights": {"x": torch.arange(5000.0)}})
    folder.write("b.json", list(range(500)))
    for name in ("a.pt", "b.json"):
        whole = (tmp_path / name).read_bytes()
        assert folder.has(name) and r.Folder(str(tmp_path)).has(name)
        for size in (0, 10, len(whole) // 2, len(whole) - 1):
            (tmp_path / name).write_bytes(whole[:size])
            assert not folder.has(name), (name, size)
        damaged = bytearray(whole)
        damaged[len(whole) // 2] ^= 255
        if name == "a.pt":
            (tmp_path / name).write_bytes(damaged)
            assert not folder.has(name)


def test_the_searched_guesses_miss_as_much_as_measured():
    """Slope & error of Part B's friction guess, & the mass error, come back out of many guesses."""
    plan = replace(r.FULL, pucks=96)
    pucks = r.draw_pucks(plan)
    log = lambda d, k: math.log(d[k] / r.GUESS[k])  # noqa: E731
    pairs = [(pucks[p], r.search_guess(plan, p, s)) for p in range(96) for s in range(12)]
    t, g = (np.array([log(x[i], "friction") for x in pairs]) for i in (0, 1))
    slope, middle = np.polyfit(t, g, 1)
    assert slope == pytest.approx(0.29, abs=0.08) and middle == pytest.approx(0, abs=0.04)
    assert np.std(g - slope * t) == pytest.approx(0.36, abs=0.03)
    miss = np.array([log(b, "mass") - log(a, "mass") for a, b in pairs])
    assert np.abs(miss).mean() == pytest.approx(0.41, abs=0.03) and miss.mean() == pytest.approx(0, abs=0.05)
    assert {b["contact"] for _, b in pairs} == {r.GUESS["contact"]}
    assert r.search_guess(r.PILOT, 0, 0) != r.search_guess(r.FULL, 0, 0) != r.search_guess(r.FULL, 0, 1)


def test_arm_7_practises_with_the_stated_spread_and_sees_no_pushes():
    job = r.Job("train", 0, "7", 1, 2)
    worlds = r.practice_worlds(None, r.PILOT, job)  # no folder: it reads no recording & no fit
    assert not worlds.films and worlds.middle == r.search_guess(r.PILOT, 2, 0)
    rng = np.random.default_rng(0)
    draws = np.log([[worlds.draw(rng)[k] / worlds.middle[k] for k in r.GUESS] for _ in range(4000)])
    assert draws.std(0) == pytest.approx([0.54, 0.70, math.log(3) / math.sqrt(3)], rel=0.05)
    assert np.abs(draws[:, 2]).max() <= math.log(3)


RISING = [0.1] * 6 + [0.5, 0.5, 0.6, 0.6]


def invent_new_jobs(monkeypatch, root, curve7):
    """`do` without training: what the doubled practice would have to make gets invented results."""
    done = []

    def do(self, plan, jobs, label):
        done.append(label)
        made_up_pilot(root, curve7=curve7, plan=plan)
    monkeypatch.setattr(r.Runner, "do", do)
    return done


@pytest.mark.parametrize("second_try, kept", [([0.1] * 6 + [0.6] * 4, True), (RISING, False)])
def test_an_arm_7_that_still_learns_is_doubled_once_then_left_out(tmp_path, monkeypatch, second_try, kept):
    runner = made_up_pilot(tmp_path, curve7=RISING)
    done = invent_new_jobs(monkeypatch, tmp_path, second_try)
    assert r.finish(runner, "gates") == 0 and len(done) == 2  # one more round of trainings & scores, not two
    gates = json.loads((tmp_path / "gates.json").read_text())
    full = r.Plan(**gates["full plan"])
    assert gates["all pass"] and gates["gates"]["3"]["pass"] and gates["gates"]["3, arm 7"]["pass"] == kept
    assert ("7" in {j.arm for j in r.train_jobs(full) + r.score_jobs(full)}) == kept
    assert full.no_search == ("" if kept else "arm 7 had not finished learning") and full.long7 == (2 if kept else 1)


def test_no_money_for_doubling_arm_7_leaves_it_out(tmp_path, monkeypatch):
    runner = made_up_pilot(tmp_path, curve7=RISING)
    done = invent_new_jobs(monkeypatch, tmp_path, RISING)
    runner.folder.write("speed.json", {"mujoco": 600, "drake": 136, "updates": 92, "updates with films": 90})
    assert r.finish(runner, "gates") == 0 and not done
    assert json.loads((tmp_path / "gates.json").read_text())["full plan"]["no_search"] == "arm 7 had not finished learning"


def test_arm_7_goes_before_the_main_comparison_does(tmp_path):
    """Enough money for the pucks the main comparison needs, but only without arm 7."""
    runner = made_up_pilot(tmp_path, drake=lambda j: 0.24 * (1 if j.puck % 2 else -1) if j.arm == "5" else 0)
    runner.folder.write("speed.json", {"mujoco": 620, "drake": 141, "updates": 95, "updates with films": 93})
    assert r.finish(runner, "gates") == 0
    full = json.loads((tmp_path / "gates.json").read_text())["full plan"]
    assert full["pucks"] == 56 and full["no_search"] == "the money was needed for the main comparison"


def test_a_report_without_arm_7_says_not_tested(tmp_path):
    plan = replace(r.PILOT, stage="full", no_search="arm 7 had not finished learning")
    runner = made_up_pilot(tmp_path, plan=plan)
    text = r.write_report(runner.folder, plan, runner)
    assert text.count("arm 7 minus arm 2: not tested: arm 7 had not finished learning") == 2  # once per reality
    assert "best case" not in text and "| 7 search" not in text and "Arm 5 minus arm 3" in text
    assert "On the claim without test pushes, from Drake: not tested" in text


def test_a_ceiling_that_still_rises_is_reported_but_stops_nothing(tmp_path):
    runner = made_up_pilot(tmp_path, curve6=RISING)
    assert r.finish(runner, "gates") == 0
    gates = json.loads((tmp_path / "gates.json").read_text())
    assert gates["all pass"] and gates["gates"]["3"]["pass"] and not gates["gates"]["3, arm 6"]["pass"]
    plan = r.Plan(**gates["full plan"])
    assert not plan.ceiling_flat
    made_up_pilot(tmp_path, plan=plan)
    assert r.write_report(runner.folder, plan, runner).count("6 ceiling, still learning: at least this high") == 2


@pytest.mark.parametrize("arm", "12345")
def test_every_other_arm_that_still_rises_stops_the_run(tmp_path, arm):
    runner = made_up_pilot(tmp_path)
    for j in r.train_jobs(r.PILOT):
        if j.arm == arm:
            runner.folder.write(j.file(r.PILOT), {"curve": [(0, c) for c in RISING]})
    found = r.compute_gates(runner.folder, r.PILOT)
    assert not found["3"]["pass"] and found["3"]["only arm 3"] == (arm == "3")
