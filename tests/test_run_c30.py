"""The unattended C30 run (payoff/run_c30.py), end to end with two boxes, one seed & a few pushes; & what must
hold if the machine is lost on the way."""

import json
import os
import pickle
import shutil
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pydrake")

from payoff import run_c30 as r  # noqa: E402

TINY = r.Plan(pushes=r.PILOT.pushes, extra=1, boxes=2, seeds=1, start_practice=512, short=512, long=512, targets=2, start_targets=16, checks=4,
              check_episodes=1, last_episodes=1, bank=64, start_limit=0.0)
TINY_FULL = replace(TINY, stage="full")
EASY = {"wanted half-width": -1, "ceiling": -1, "weight": -101, "room": -101, "last fifth": 101, "reads": -101, "fit": 1e9, "good fits": 0,
        "half-width": 1e9, "dollars": 35.0, "control": 101}
MS = {"one": 1.0, "many": 1.0, "films": 1.0, "drake": 1.0, "fit": 1.0}


def some_boxes(n=130):
    rng = np.random.default_rng(1)
    found = [{"id": f"b{i}", "size": (0.2, 0.14, 0.07), "mass": float(m), "guess": float(m * g), "log_std": 1.0}
             for i, (m, g) in enumerate(zip(np.exp(rng.uniform(-2, 0.5, n)), np.exp(rng.normal(0, 0.4, n))))]
    pairs = [{"pair": f"p{i}", "true": 0.1 + 0.015 * i, "guess": 0.3, "log_std": 0.41} for i in range(28)]
    return r.make_boxes(found, pairs)


@pytest.fixture(autouse=True)
def easy(monkeypatch):
    monkeypatch.setattr(r, "LIMITS", dict(EASY))


def go(folder, machine="one", price=2.55, hours=5.0, cores=2, monkeypatch=None, plans=(TINY, TINY_FULL)):
    if monkeypatch:
        monkeypatch.setattr(r, "this_machine", lambda: machine)
    runner = r.Runner(str(folder), cores, price, hours, *plans, tests=())
    if not runner.folder.has("boxes.json"):
        runner.folder.write("boxes.json", some_boxes())
    if not runner.on_this_machine("speed.json"):
        runner.folder.write("speed.json", {"machine": r.this_machine(), "cores": cores, "ms": MS})
    return r.finish(runner), (folder / "status.txt").read_text().splitlines()[-1]


def results(folder):
    return {str(p.relative_to(folder)): p.stat().st_mtime_ns for s in ("pilot", "full") for p in (folder / s).rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One whole tiny run, which the tests below copy & damage."""
    patch, folder = pytest.MonkeyPatch(), tmp_path_factory.mktemp("c30")
    patch.setattr(r, "LIMITS", dict(EASY))
    try:
        assert go(folder, monkeypatch=patch) == (0, "done report")
    finally:
        patch.undo()
    return folder


def cut(path, keep=0.6):
    data = path.read_bytes()
    path.write_bytes(data[:int(keep * len(data))])


def test_a_lost_machine(finished, tmp_path, monkeypatch):
    """Copy the folder to another machine, some files gone, some cut short, one half-written: the same report."""
    folder = tmp_path / "copy"
    shutil.copytree(finished, folder)
    before, report = results(folder), (folder / "report.md").read_text()
    names = sorted(before)
    gone = [next(n for n in names if n.startswith(f"full/{k}")) for k in ("start", "record", "train/arm4", "score/arm3")]
    short = [next(n for n in names if n.startswith(f"full/{k}")) for k in ("train/arm5", "score/arm6", "score/arm1", "train/arm2_")]
    for n in gone:
        (folder / n).unlink()
    for i, n in enumerate(short):
        cut(folder / n, (0.6, 0.98, 0.0, 0.9)[i])
    (folder / (gone[2] + ".123.part")).write_bytes(b"half")   # written when the machine went
    (folder / "report.md").unlink()
    for name in r.TWICE:                                      # the copy caught these in the middle
        cut(folder / name)
    assert go(folder, "two", 0.5, cores=1, monkeypatch=monkeypatch) == (0, "done report")
    assert (folder / "report.md").read_text() == report
    after = results(folder)
    assert {n for n in before if after[n] != before[n]} == {*gone, *short}   # nothing else was done twice
    for n in short + gone:
        if n.endswith(".json"):
            assert (folder / n).read_bytes() == (finished / n).read_bytes()
    ledger = json.loads((folder / "spent.json").read_text())
    assert [(m["machine"], m["dollars per hour"]) for m in ledger] == [("one", 2.55), ("two", 0.5)]
    assert ledger[0] == json.loads((finished / "spent.json").read_text())[0] and ledger[1]["hours"] >= r.NEW_MACHINE_HOURS


def test_the_same_command_again_does_nothing_twice(finished, tmp_path, monkeypatch):
    folder = tmp_path / "copy"
    shutil.copytree(finished, folder)
    before = results(folder)
    assert go(folder, monkeypatch=monkeypatch) == (0, "done report") and results(folder) == before
    assert len(json.loads((folder / "spent.json").read_text())) == 1   # the same machine: setup is not paid again


def test_hours_and_dollars_of_all_machines_count(tmp_path, monkeypatch):
    def with_past(name, past, hours):
        folder = tmp_path / name
        folder.mkdir()
        r.Folder(folder).write("spent.json", past)
        return folder, *go(folder, "new", 0.5, hours, monkeypatch=monkeypatch)
    old = {"machine": "old", "dollars per hour": 2.55, "hours": 6.0}
    folder, code, last = with_past("hours", [old], 6.2)
    assert code == 2 and last.startswith("STOPPED by gate 8: ") and not (folder / "pilot").exists()
    folder, code, last = with_past("dollars", [{**old, "hours": 13.8}], 100.0)   # $35.19 already
    assert code == 2 and last.startswith("STOPPED by gate 8: ") and not (folder / "pilot").exists()


def test_unknown_hours_stop_the_run(finished, tmp_path, monkeypatch):
    for name, harm in (("cut", cut), ("gone", lambda p: p.unlink())):
        folder = tmp_path / name
        shutil.copytree(finished, folder)
        harm(folder / "spent.json"), harm(folder / "spent.json.copy")
        code, last = go(folder, "two", monkeypatch=monkeypatch)
        assert code == 1 and last.startswith("FAILED: spent.json is lost or damaged")


def test_a_crash_then_a_failed_gate_then_the_rest(finished, tmp_path, monkeypatch):
    folder = tmp_path / "copy"
    shutil.copytree(finished, folder)
    shutil.rmtree(folder / "full")
    for name in ("gates.json", "gates.json.copy", "report.md", "pilot/score/arm5_s0_b1_drake.json"):
        (folder / name).unlink()
    monkeypatch.setenv("C30_TEST_CRASH", "arm5_s0_b1_drake:2")
    code, last = go(folder, monkeypatch=monkeypatch)
    assert code == 1 and last.startswith("FAILED: 1 jobs crashed twice")
    assert (folder / "failures.txt").read_text().count("crashed on purpose") >= 2
    r.LIMITS["room"] = 101
    code, last = go(folder, monkeypatch=monkeypatch)
    assert code == 2 and last.startswith("STOPPED by gate 3: ") and not (folder / "full").exists()
    gates = json.loads((folder / "gates.json").read_text())
    assert not gates["all pass"] and set(gates["gates"]) == {*"12345678", "control"}
    r.LIMITS["room"] = -101
    assert go(folder, monkeypatch=monkeypatch) == (0, "done report")
    assert (folder / "report.md").read_text() == (finished / "report.md").read_text()


def test_a_weak_starting_policy_gets_one_more_try(tmp_path, monkeypatch):
    plans = [replace(p, start_limit=1.01) for p in (TINY, TINY_FULL)]
    code, last = go(tmp_path, monkeypatch=monkeypatch, plans=plans)
    assert code == 2 and last.startswith("STOPPED by gate 0: ")
    assert sorted(p.name for p in (tmp_path / "pilot" / "start").iterdir()) == ["s0.pt", "s0_retry.pt"]


def test_pilot_and_full_share_nothing():
    big = replace(r.FULL, boxes=r.MAX_BOXES)
    class Fake:
        def read(self, name, made=some_boxes()):
            return made
    ids = [{r.the_box(Fake(), p, k)["id"] for k in range(p.boxes)} for p in (r.PILOT, big)]
    assert len(ids[0]) == 8 and len(ids[1]) == r.MAX_BOXES and not ids[0] & ids[1]
    seeds = [{r.train_seed(p, s, again) for s in range(p.seeds) for again in (False, True)} for p in (r.PILOT, big)]
    assert len(seeds[0]) == 6 and not seeds[0] & seeds[1]
    goals = [{tuple(t) for b in range(-1, p.boxes) for t in r.targets(p, b)} for p in (r.PILOT, big)]
    assert not goals[0] & goals[1] and len(goals[0]) == 9 * r.PILOT.targets


def test_frictions_are_spread_evenly_and_the_control_is_never_counted(finished):
    full = some_boxes()[8:8 + 56]
    assert set(np.unique([b["pair"] for b in full], return_counts=True)[1]) == {2}
    folder = r.Folder(finished)
    assert r.distances(folder, TINY, "1", "mujoco").shape == (2, 1, 2, 2)
    assert not [j for j in r.train_jobs(TINY_FULL) + r.score_jobs(TINY_FULL) if j.box < 0 or j.arm == "6w" or j.swapped]


def test_settings_arrive_in_the_other_process(tmp_path):
    plan = replace(TINY, short=1024, targets=3, extra=0, stage="full")
    job = r.Job("score", 1, "4", 1, "drake", swapped=True)
    assert pickle.loads(pickle.dumps((plan, job))) == (plan, job)
    r.Folder(tmp_path).write("boxes.json", some_boxes())
    runner = r.Runner(str(tmp_path), 1, 1.0, 1.0, tests=())
    runner.open_ledger()
    jobs = [r.Job("start"), r.Job("train", 0, "1", 1), r.Job("score", 0, "1", 1, "mujoco")]
    for j in jobs:
        assert runner.attempt(plan, [j]) == []
    assert runner.folder.read(jobs[1].file(plan))["curve"][-1][0] >= 1024
    assert np.shape(runner.folder.read(jobs[2].file(plan))) == (3, 1)


def test_arms_differ_only_in_what_they_know(tmp_path):
    folder, box = r.Folder(tmp_path), some_boxes()[1]
    folder.write("boxes.json", some_boxes())
    s = {a: r.spec(folder, r.PILOT, r.Job("train", 0, a, 1)) for a in ("1", "2", "2b", "3", "4", "6", "6w")}
    assert s["2"] == s["4"] and s["2"]["friction"] == s["2b"]["friction"] and s["2"]["com"] == s["3"]["com"]
    assert s["3"]["mass"] == ["bell", box["guess"], box["log_std"]] and s["3"]["friction"][1] == box["friction_guess"]
    assert s["6"]["mass"][1] == box["true"]["mass"] and s["6w"]["mass"][1] == pytest.approx(1.5 * box["true"]["mass"])
    for a in ("1", "2", "2b", "3"):
        assert box["true"]["mass"] not in s[a]["mass"] and box["true"]["friction"] not in s[a]["friction"]


def test_doubling_is_once_for_all_four_and_only_if_it_fits(finished, tmp_path, monkeypatch):
    calls = []
    steep = {"4": {"what": "", "value": 9, "limit": 3, "pass": False, "only long arms": True}}
    flat = {"4": {**steep["4"], "pass": True}}
    monkeypatch.setattr(r, "compute_gates", lambda folder, plan: dict(flat if plan.long == 2 * TINY.long and len(calls) else steep))
    monkeypatch.setattr(r, "difference", lambda *a: np.zeros((2, 1)))
    monkeypatch.setattr(r.Runner, "do", lambda self, plan, jobs, label: calls.append((plan.long, label)))
    for price, doubled in ((1.0, True), (1e9, False)):
        calls.clear()
        runner = r.Runner(str(tmp_path / str(price)), 1, price, 1e6, TINY, TINY_FULL, ())
        runner.folder.write("speed.json", {"machine": r.this_machine(), "cores": 1, "ms": MS})
        runner.ledger = [{"machine": "x", "dollars per hour": price, "hours": 0.0}]
        runner.before, runner.began = 0.0, r.time.time()
        if doubled:
            runner.gates()
            assert calls == [(1024, "doubled practice"), (1024, "scores after doubled practice")]
            assert runner.folder.read("gates.json")["full plan"]["long"] == 1024
        else:
            with pytest.raises(r.Stopped, match="gate 4"):
                runner.gates()
            assert not calls


def test_the_size_is_chosen_from_spreads_and_price_only(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "LIMITS", {**EASY, "wanted half-width": 7, "half-width": 9})
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.25, (8, 1)) + rng.normal(0, 0.01, (8, 3))
    noise = (noise - noise.mean()) * 0.25 / noise.mean(1).std(ddof=1)

    def chosen(price, spread=1.0, mean=0.0):
        runner = r.Runner(str(tmp_path), 64, price, 1e6, tests=())
        runner.folder.write("speed.json", {"machine": r.this_machine(), "cores": 64, "ms": {**MS, "one": 1.6, "many": 1.75, "films": 2.05, "drake": 50}})
        runner.ledger = [{"machine": "x", "dollars per hour": price, "hours": 0.0}]
        runner.before, runner.began = 0.0, r.time.time()
        return runner.size({"A": spread * noise + mean, "B": spread * noise / 2 - mean}, r.FULL)
    plan, table = chosen(2.55)
    assert (plan.boxes, plan.seeds) == (64, 3) and len(table) == 9
    assert chosen(2.55, mean=0.3) == (plan, table)                      # who is ahead changes nothing
    assert table[0]["A"] == pytest.approx(196 * 0.25 / 8, abs=0.3)
    plan, table = chosen(0.1, 1.35)                                    # cheap: a larger size, the cheapest that does it
    assert (plan.boxes, plan.seeds) == (96, 3) and table[0]["A"] > 7 >= table[3]["A"]
    plan, table = chosen(2.55, 1.35)                                   # it does not fit: the first rule, ±9
    assert (plan.boxes, plan.seeds) == (64, 3) and not table[3]["fits"] and table[0]["A"] <= 9


def test_verdicts_and_advice_are_the_rules():
    assert r.verdict(8, 2, 14) == r.BEATS and r.verdict(4, 1, 7) == r.SAME and r.verdict(-8, -14, -2) == r.WORSE
    assert r.verdict(3, -12, 18) == r.NOT_SHOWN and r.verdict(4.9, 0.1, 10.1) == r.NOT_SHOWN
    assert "holds" in r.advice(r.BEATS, True, r.SAME, True)[0] and "density" in r.advice(r.BEATS, False, r.SAME, True)[0]
    assert all("must rest on test pushes" in r.advice(a, True, r.BEATS, True)[0] for a in (r.SAME, r.WORSE))
    assert r.advice(r.BEATS, True, r.BEATS, False)[1].startswith("Don't buy") and r.advice(r.BEATS, True, r.WORSE, True)[1].startswith("Don't buy")


def test_dev_uses_nobody_elses_seeds_or_boxes(tmp_path, monkeypatch):
    seeds = [{r.train_seed(p, s, again) for s in range(p.seeds) for again in (False, True)} for p in (r.PILOT, r.FULL, r.DEV)]
    assert len(set.union(*seeds)) == sum(map(len, seeds))
    monkeypatch.setattr(r, "OPTIONS", {k: r.OPTIONS[k] for k in ("", "entropy bonus")})
    runner = r.Runner(str(tmp_path), 2, 1.0, 5.0, tests=())
    runner.folder.write("speed.json", {"machine": r.this_machine(), "cores": 2, "ms": MS})
    monkeypatch.setattr(r, "DEV", replace(TINY, stage="dev", boxes=1))
    assert r.finish(runner, "dev") == 0   # there is no boxes.json: it can't have looked at the experiment's
    text = (tmp_path / "dev.md").read_text()
    assert "as planned" in text and "entropy bonus" in text and "then arm 4" in text and "then arm 5" in text


def test_any_skipped_test_stops_the_run(tmp_path):
    for name, body in (("skips", "import pytest\n@pytest.mark.skip\ndef test_a(): pass\ndef test_b(): pass"), ("passes", "def test_a(): pass")):
        path = tmp_path / f"test_{name}.py"
        path.write_text(body)
        runner = r.Runner(str(tmp_path / name), 1, 1.0, 1.0, tests=(str(path),))
        if name == "skips":
            with pytest.raises(r.Failed, match="tests must all run"):
                runner.test()
        else:
            runner.test()
            os.remove(path)
            runner.test()   # this machine has shown it already
