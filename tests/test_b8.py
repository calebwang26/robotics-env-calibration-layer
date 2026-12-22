"""B8: the labels & photos, the anchors & their leakage rules, the prompts, the spending cap & the scoring.
No network, key or trained model."""
import csv
import json
import math
import threading

import numpy as np
import pytest

from physest.datasets import weighed_b8 as wb
from physest.estimator import b29, b30, b8
from physest.search import ledger
from physest.search.cache import Cache


# ---- labels & photos ------------------------------------------------------------------------
def test_stow_keeps_one_row_per_product_whose_size_the_cameras_confirm():
    size, seen = (.10, .20, .05), (.201, .052, .099)          # the cameras name the sides in another order
    rows = [("a", size, seen, .2), ("same product", size, seen, .2), ("no weight", size, seen, 0.0),
            ("other item on the tray", size, (.30, .20, .05), .3), ("no size", (None, .2, .05), seen, .2),
            ("too dense", size, seen, 15.0)]
    got = wb.stow_rows(dict(zip(("run_id", "listed", "seen", "kg"), zip(*rows))))
    assert [r["id"] for r in got] == ["a"] and got[0]["mass"] == .2 and got[0]["dims"] == list(size)


def test_the_crop_is_centered_on_the_laser_cross_and_stays_on_the_tray():
    photo = np.full((1024, 1224, 3), 150, np.uint8)
    assert wb.find_cross(photo) is None
    photo[380:420, 700] = photo[750, 400:900] = (120, 220, 120)    # the cross, & a green line elsewhere
    assert wb.find_cross(photo) == wb.CROSSES[0]
    left, top, right, bottom = wb.crop_box((700, 400), (.03, .04, .01))
    assert (left + right) / 2 == pytest.approx(700, abs=1) and right - left == pytest.approx(1650 * .05 + 160, abs=2)
    assert wb.crop_box((700, 400), (2, 2, 2)) == wb.WINDOW


def met_row(**change):
    return {"Object ID": "1", "Object Name": "Helmet", "Medium": "Steel", "Is Public Domain": "True",
            "Object Number": "04.3.196", "Dimensions": "4 x 4 x 4 in. (10 x 10 x 10 cm); 3 oz. (85 g)", **change}


def test_met2_takes_whole_things_of_kinds_b36_did_not_use():
    assert wb.met2_candidate(met_row())["mass"] == pytest.approx(.085)
    for change in ({"Object Name": "Bowl"}, {"Object Name": "Fragment of a helmet"}, {"Is Public Domain": "False"},
                   {"Dimensions": "10 x 10 x 10 cm"}):
        assert wb.met2_candidate(met_row(**change)) is None


# ---- anchors --------------------------------------------------------------------------------
def make_pool(n=60):
    rng = np.random.default_rng(0)
    items = [dict(set="abo" if i % 2 else "met2", id=str(i), name=f"thing {i}", mass=float(rng.uniform(.1, 2)),
                  dims=list(rng.uniform(.05, .3, 3)), number=f"14.25.{10 * i}") for i in range(n)]
    return b8.Pool(items, rng.normal(size=(n, 16)), rng.normal(size=(n, 16)))


OBJ = dict(set="met2", id="x", name="helmet", dims=[.1, .2, .4], mass=.7, number="14.25.500")


def test_the_object_itself_and_its_variants_are_never_anchors():
    pool, vec = make_pool(), np.random.default_rng(5).normal(size=16)
    items = [dict(o) for o in pool.items]
    items[0].update(dims=[.43, .105, .19])                   # same three sides, turned & within 10%
    items[2].update(number="14.25.503")                        # its neighbor in the museum's book
    v = pool.v.copy()
    v[1] = vec / np.linalg.norm(vec) + .001                    # the same photo
    pool = b8.Pool(items, v, pool.t)
    ok, _ = b8.allowed(OBJ, vec, pool)
    assert not ok[[0, 1, 2]].any() and not ok[50] and ok.sum() == len(ok) - 4
    itself = dict(items[4], number="")
    assert not b8.allowed(itself, vec, pool)[0][4]
    rng = np.random.default_rng(1)
    b, _ = b8.similar(OBJ, vec, pool)
    c = b8.unrelated(OBJ, vec, pool, b, rng)
    assert not {0, 1, 2, 50} & {*b, *c}


def test_the_true_weight_plays_no_part_in_choosing_anchors():
    pool, vec = make_pool(), np.random.default_rng(5).normal(size=16)
    picks = []
    for mass in (.001, .7, 500):
        b, _ = b8.similar(dict(OBJ, mass=mass), vec, pool)
        picks.append((b, b8.unrelated(dict(OBJ, mass=mass), vec, pool, b, np.random.default_rng(1))))
    assert picks[0] == picks[1] == picks[2]


def test_unrelated_anchors_match_in_source_and_differ_from_the_photo():
    pool, vec = make_pool(400), np.random.default_rng(5).normal(size=16)
    b, sim = b8.similar(OBJ, vec, pool)
    c = b8.unrelated(OBJ, vec, pool, b, np.random.default_rng(1))
    assert len(b) == len(c) == len(set(c)) == b8.K and not set(b) & set(c)
    assert (pool.kind[b] == pool.kind[c]).all() and sim[c].max() < sim[b].min()
    assert np.abs(pool.volume[b] - pool.volume[c]).max() < .5


def test_two_photos_of_one_product_do_not_both_become_anchors():
    pool, vec = make_pool(), np.random.default_rng(5).normal(size=16)
    b, _ = b8.similar(OBJ, vec, pool)
    v, t = pool.v.copy(), pool.t.copy()
    v[b[1]] = v[b[0]] + 1e-4
    t[b[3]] = t[b[2]] + 1e-4                                   # & two with the same name
    again, _ = b8.similar(OBJ, vec, b8.Pool(pool.items, v, t))
    assert len({b[0], b[1]} & set(again)) == 1 and len({b[2], b[3]} & set(again)) == 1


def test_pick_drops_used_photos_copies_and_crowds():
    items = [dict(set="met2", id=str(i), name="helmet" if i < 5 else str(i)) for i in range(9)]
    v = np.eye(9, 12, dtype=np.float32)
    v[6] = v[5] + .01
    used = np.zeros(9)
    used[7] = .95
    kept, why = b8.pick(items, v, used, {("met2", "8")}, n=20, max_per_name=2)
    assert len(kept) == 3 and sum(why.values()) == 6 and not {"7", "8"} & {o["id"] for o in kept}


@pytest.mark.skipif(not __import__("os").path.exists(b8.LIST), reason="list not built yet")
def test_the_frozen_list_keeps_test_objects_out_of_every_anchor():
    with open(b8.LIST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    test = {f"{r['set']}/{r['id']}" for r in rows}
    assert len(test) == len(rows) >= 500
    for r in rows:
        b, c = r["similar"].split(" "), r["unrelated"].split(" ")
        assert len(set(b)) == len(set(c)) == b8.K and not set(b) & set(c) and not test & {*b, *c}
        assert float(r["nearest"]) > 0


# ---- prompts & calls ------------------------------------------------------------------------
@pytest.fixture
def obj(tmp_path):
    from PIL import Image
    Image.new("RGB", (30, 20), "white").save(tmp_path / "a.jpg")
    a = [dict(name=f"cup {i}", dims=[.1, .1, .1 + i / 100], mass=.1234567 + i) for i in range(5)]
    c = [dict(name=f"rope {i}", dims=[.1, .1, .1 + i / 100], mass=.3 + i) for i in range(5)]
    return dict(set="stow", id="1", name="", photo=str(tmp_path / "a.jpg"), dims=[.1, .2, .3], mass=.98765, number="",
                familiar=True, nearest=.7, anchors={"B": a, "C": c})


def words(req):
    return req["messages"][0]["content"][1]["text"]


def test_arm_a_is_todays_request_and_b_and_c_only_add_anchors(obj):
    a, b, c = (b8.request(arm, obj) for arm in "ABC")
    assert a == b29.build_request("direct", obj["photo"], obj["dims"])
    assert words(b).startswith(words(a)) and "- cup 0: 10.0 x 10.0 x 10.0 cm, 0.123 kg" in words(b)
    assert words(b).split("\n- ")[0] == words(c).split("\n- ")[0]             # same words around the anchors
    for r in (b, c):
        assert r["messages"][0]["content"][0] == a["messages"][0]["content"][0]
        assert {k: v for k, v in r.items() if k != "messages"} == {k: v for k, v in a.items() if k != "messages"}


def test_the_prompt_never_carries_the_answer(obj):
    for arm in "ABC":
        text = words(b8.request(arm, obj))
        assert "0.98" not in text and text == words(b8.request(arm, dict(obj, mass=123.0)))


def reply(kg, out=5, text=None):
    text = text or json.dumps(dict(parts_and_materials="x", mass_kg=kg, low_kg=kg / 2, high_kg=kg * 2))
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": out}}


class Client:
    """Answers 1 kg without anchors, 2 kg with cups, 3 kg with ropes. `script`: what to do first, one per call."""

    def __init__(self, script=(), out=5):
        self.seen, self.script, self.out, self.messages = [], list(script), out, self

    def create(self, **request):
        self.seen.append(request)
        if self.script:
            act = self.script.pop(0)
            if isinstance(act, Exception):
                raise act
            return act
        text = words(request)
        return reply(2.0 if "cup" in text else 3.0 if "rope" in text else 1.0, self.out)


def test_answers_are_cached_per_arm_and_repeat(tmp_path, obj):
    cache, client = Cache(tmp_path / "c"), Client()
    got, errors = b8.answers(obj, cache, client, repeats=2)
    assert got == {"A": [[1.0, .5, 2.0]] * 2, "B": [[2.0, 1.0, 4.0]] * 2, "C": [[3.0, 1.5, 6.0]] * 2} and errors == []
    assert len(client.seen) == 6 == len(ledger.read(cache.root))
    assert b8.answers(obj, Cache(tmp_path / "c", offline=True), None, 2)[0] == got


def test_a_cut_off_answer_gets_one_longer_try(tmp_path, obj):
    client = Client([reply(1, text='{"parts')])
    assert b8.ask("A", obj, Cache(tmp_path / "c"), client) == [1.0, .5, 2.0]
    assert [r["max_tokens"] for r in client.seen] == [600, 3000]
    with pytest.raises(ValueError):
        b8.ask("B", obj, Cache(tmp_path / "c"), Client([reply(1, text="no")] * 2))


# ---- the cap --------------------------------------------------------------------------------
def test_the_cap_holds_even_with_many_threads_and_the_dearest_answers(tmp_path, obj):
    cap, client = .01, Client(out=600)
    meter = b8.Meter(tmp_path / "c", cap, client)
    cache, stopped = Cache(tmp_path / "c"), []

    def work(n):
        for r in range(50):
            try:
                b8.ask("B", obj, cache, meter, repeat=100 * n + r)
            except b8.SpendCap:
                stopped.append(n)
                return
    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    spent = ledger.total(tmp_path / "c")["cost_usd"]
    assert len(stopped) == 4 and .8 * cap < spent <= cap and meter.held == pytest.approx(0)
    with pytest.raises(b8.SpendCap):                            # a restart does not reset it
        b8.ask("B", obj, cache, b8.Meter(tmp_path / "c", cap, client), repeat=9999)


def test_the_ledger_loses_no_line_when_threads_write_together(tmp_path):
    def work():
        for _ in range(100):
            ledger.record(tmp_path, "t", b29.MODEL, {"input_tokens": 1})
    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(ledger.read(tmp_path)) == 800


class Refused(Exception):
    def __init__(self, status):
        self.status_code = status


def test_a_refusal_is_free_and_retried_a_lost_answer_is_counted_in_full(tmp_path, obj):
    req = b8.request("A", obj)
    meter = b8.Meter(tmp_path / "c", 1, Client([Refused(529), Refused(429)]), pause=0)
    meter.create(**req)
    assert meter.spent == pytest.approx(ledger.cost_usd(b29.MODEL, ledger.usage_fields(reply(1)["usage"])))
    lost = b8.Meter(tmp_path / "c", 1, Client([TimeoutError()]), pause=0)
    lost.create(**req)
    assert lost.spent == pytest.approx(meter.spent + b8.Meter.most(req))
    assert b8.Meter(tmp_path / "c", 1).spent == pytest.approx(b8.Meter.most(req))    # & a restart remembers it
    bad = Client([Refused(400)])
    with pytest.raises(Refused):
        b8.Meter(tmp_path / "c", 1, bad, pause=0).create(**req)
    assert len(bad.seen) == 1


# ---- a whole run ----------------------------------------------------------------------------
@pytest.fixture
def six(obj, monkeypatch):
    objs = [dict(obj, set=s, id=str(i), mass=1.0 + i / 10, dims=[.1, .1, .1 + i], nearest=.5 + i / 20)
            for i, s in enumerate(["stow"] * 3 + ["met2"] * 3)]
    monkeypatch.setattr(b8, "test_objects", lambda: objs)
    monkeypatch.setattr(b8, "estimator_answers", lambda o, p: [[1.0, .5, 2.0] for _ in o])
    monkeypatch.setattr("physest.estimator.predict.Predictor", lambda folder: None)
    return objs


def test_a_dry_run_sends_nothing(tmp_path, six, capsys):
    client = Client()
    b8.run(client=client, cache_dir=str(tmp_path / "c"), results=str(tmp_path / "r.jsonl"))
    assert client.seen == [] and not (tmp_path / "r.jsonl").exists() and "18 not in the cache" in capsys.readouterr().out


def test_a_stopped_run_resumes_without_paying_twice_and_can_be_scored(tmp_path, six):
    kw = dict(cache_dir=str(tmp_path / "c"), results=str(tmp_path / "r.jsonl"), workers=1)
    first = Client()
    most = b8.Meter.most(b8.request("B", six[0]))
    with pytest.raises(SystemExit, match="cap"):
        b8.run(spend=True, client=first, cap=most * 1.01, **kw)
    assert 0 < len(first.seen) < 18 and not (tmp_path / "r.jsonl").exists()
    second = Client()
    b8.run(spend=True, client=second, **kw)
    assert len(first.seen) + len(second.seen) == 18
    recs = [json.loads(x) for x in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert recs[0]["guess"]["B"] == [[2.0, 1.0, 4.0]] and recs[0]["combined"]["B"][0][0] == pytest.approx(math.sqrt(2))
    text = b8.score(recs, draws=200)
    assert "6 objects, all scored" in text and "Verdict: similar anchors hurt" in text
    assert "PRIMARY" in text and "Live use: not supported" in text


def test_a_failed_answer_falls_back_to_the_estimator_and_the_object_still_counts(obj):
    r = b8.record(obj, [4.0, 2.0, 8.0], {"A": [None], "B": [[1.0, .5, 2.0]], "C": [[1.0, .5, 2.0]]}, ["A0 x"])
    assert r["guess"]["A"] == [[4.0, 2.0, 8.0]] and r["combined"]["A"] == [[4.0, 2.0, 8.0]]


def test_baselines_use_the_anchors_only():
    a = [dict(mass=m, dims=[.1, .1, .1]) for m in (1.0, 2.0, 9.0)]
    assert b8.baselines(a, [.1, .1, .2]) == {"median_mass": 2.0, "median_density": pytest.approx(4.0)}


# ---- scoring --------------------------------------------------------------------------------
def recs(shift_b, shift_c, noise=.05, n=80, combined=None):
    rng, out = np.random.default_rng(0), []
    for i in range(n):
        g = {a: [b30.to_answer(.5 + s + rng.normal(0, noise), .3)] for a, s in (("A", 0), ("B", shift_b), ("C", shift_c))}
        out.append(dict(set="stow" if i % 2 else "met2", true=1.0, nearest=.7, familiar=True, errors=[],
                        estimator=b30.to_answer(.5, .5), guess=g, combined=combined or g,
                        baseline={a: dict(median_mass=2.0, median_density=2.0) for a in "BC"}))
    return out


@pytest.mark.parametrize("b, c, word", [
    (-.2, 0, "it is their similarity"), (-.2, -.2, "cannot be shown to help less"), (.2, 0, "hurt"),
    (0, 0, "no difference that matters")])
def test_verdicts(b, c, word):
    assert word in b8.verdict(recs(b, c), 500)[0]


def test_a_wide_interval_is_undecided_and_live_use_needs_the_combined_guess_to_gain():
    assert "undecided" in b8.verdict(recs(0, 0, noise=.4, n=20), 500)[0]
    assert "worth building" in b8.verdict(recs(-.2, 0), 500)[-1]
    same = {a: [b30.to_answer(.5, .3)] for a in "ABC"}
    assert "not supported" in b8.verdict(recs(-.2, 0, combined=same), 500)[-1]


def test_repeats_are_averaged_as_single_calls():
    r = recs(0, 0)[0]
    r["guess"]["A"] = [[math.e, 1, 9], [1 / math.e, .1, 1]]
    assert b8.errors_of([r], "guess", "A")[0] == pytest.approx(1.0)
