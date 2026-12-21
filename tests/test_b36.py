"""B36: reading the fresh labels, choosing the objects, the two paths & the scoring. No network, key or trained model."""
import json
import math

import numpy as np
import pytest

from physest.datasets import weighed_fresh as fresh
from physest.estimator import b29, b30, b32, b36
from physest.search.cache import Cache


# ---- the museum's sizes & weights -----------------------------------------------------------
@pytest.mark.parametrize("text, dims, kg", [
    ("11 3/16 x 14 7/16 x 11 3/8 in. (28.4 x 36.7 x 28.9 cm); 41 oz. 5 dwt. (1282.7 g)", (.284, .367, .289), 1.2827),
    ("H. 3 3/4 in. (9.5 cm)\r\nDiam. 7 1/2 in. (19.1 cm)\r\nWt. 16.1 oz. (456.5 g)", (.095, .191, .191), .4565),
    ("H. 3 1/4 in. (8.3 cm); W. 13 1/2 in. (34.3 cm); D. 5 11/16 in. (14.5 cm); Wt. 40.2 oz. (1,139.8 g)",
     (.083, .343, .145), 1.1398),
    ("confirmed: 8 1/8 × 8 7/16 × 8 7/16 in., 3 lb. (20.6 × 21.4 × 21.4 cm, 1.4 kg)", (.206, .214, .214), 1.4),
    ("Overall: H. 3 5/8 in. (9.2 cm); Diam. 7 7/8 in. (20 cm); 17 oz. 14 dwt. (550.2 g)\r\n"
     "Base: Diam. 4 11/16 in. (11.9 cm)", (.092, .2, .2), .5502)])
def test_a_clear_size_and_weight_is_read(text, dims, kg):
    got = fresh.parse_met(text)
    assert got[0] == pytest.approx(dims) and got[1] == pytest.approx(kg)


@pytest.mark.parametrize("text", [
    "Overall: 7 1/2 x 9 1/8 in. (19.1 x 23.2 cm); 38 oz. 17 dwt. (1208.2 g)",                       # two sides
    "Overall: H. 3 7/16 in. (8.7 cm); 4 oz. 8 dwt. (137.4 g)\r\nBase: Diam. 2 1/2 in. (6.4 cm)",    # the base's width
    "4 x 4 x 4 in. (10 x 10 x 10 cm); 3 oz. (85 g); Cover: 1 oz. (28 g)",                           # two weights
    "4 x 4 x 4 in. (10 x 10 x 10 cm); Wt. of each 3 oz. (85 g)",                                    # a pair
    "6 1/2 × 3 1/2 × 3 1/2 × 5 in., 14.108oz. (16.5 × 8.9 × 8.9 × 12.7 cm, 400g)",                  # four numbers
    "4 x 4 x 4 in. (10 x 10 x 10 cm); 3 oz. (850 g)",                                               # units disagree
    "4 x 4 x 4 in. (10 x 10 x 10 cm); 85 g",                                                        # nothing to check it
    "[2 pieces measured together] 4 x 4 x 4 in. (10 x 10 x 10 cm); 3 oz. (85 g)",
    "10 x 10 x 10 cm"])
def test_an_unclear_size_or_weight_is_refused(text):
    assert fresh.parse_met(text) is None


def test_only_public_domain_household_things_of_a_sane_size_are_taken():
    row = {"Object ID": "1", "Object Name": "Bowl", "Medium": "Silver", "Is Public Domain": "True",
           "Dimensions": "4 x 4 x 4 in. (10 x 10 x 10 cm); 3 oz. (85 g)"}
    assert fresh.met_candidate(row)["mass"] == pytest.approx(.085)
    for change in ({"Is Public Domain": "False"}, {"Object Name": "Sword guard (<i>Tsuba</i>)"},
                   {"Dimensions": "90 x 90 x 90 in. (229 x 229 x 229 cm); 3 oz. (85 g)"}):
        assert fresh.met_candidate({**row, **change}) is None


def test_the_supermarket_table_is_read_from_the_page():
    page = ('<table><tr><td>Not this</td><td>1</td><td>1×1×1</td></tr></table><figure id="S5.T2"><table>'
            '<tr><th>Category</th><th>Object</th><th>Mass(g)</th><th>Dims (mm)</th></tr>'
            '<tr><td>Small<br>boxes</td><th>Made up box</th><td>45</td><td><math>10×20×30<annotation>10x</annotation>'
            '</math></td><td>Tins</td><td>Tuna</td><td>126</td><td>40×70</td></tr></table>')
    assert fresh.asos_rows(page) == [("Made Up Box", .045, [.01, .02, .03]), ("Tuna Can", .126, [.04, .07, .07])]


def test_jsk_weights_are_grams():
    assert fresh.jsk_weights("# Measured on 2017/06/24\navery_binder: 382\nx: 0\n  tape: 25.5  # new\n") == {
        "avery_binder": .382, "tape": .0255}


# ---- choosing -------------------------------------------------------------------------------
def test_choose_drops_copies_repeats_and_known_products():
    names = [("arc", "windex"), ("met", "a"), ("met", "b"), ("met", "c"), ("met", "d"), ("met", "e")]
    items = [dict(set=s, id=i, name="bowl" if s == "met" else i) for s, i in names]
    v = np.eye(6, 8, dtype=np.float32)
    v[2] = v[1] + 0.01                                     # b is a's twin
    used = np.array([0, 0, 0, 0.95, 0, 0])                 # c was used before
    kept, dropped = b36.choose(items, v, used, max_per_name=2)
    ids = {o["id"] for o in kept}
    assert "windex" not in ids and "c" not in ids and not {"a", "b"} <= ids and len(ids) == 2
    assert sum(dropped.values()) == 4
    assert b36.choose(items, v, used, max_per_name=2)[0] == kept


def test_the_frozen_list_is_there_without_labels_and_has_no_repeats():
    with open(b36.LIST, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0] == "set,id,name,familiar" and len(set(lines)) == len(lines) > 300
    assert not any(x.startswith("arc,windex,") for x in lines)


def test_a_listed_object_missing_on_disk_is_an_error(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps([dict(set="met", id="1", name="bowl", mass=1, dims=[1, 1, 1])]))
    (tmp_path / "list.csv").write_text("set,id,name,familiar\nmet,1,bowl,0\n")
    with pytest.raises(FileNotFoundError, match="1 listed"):
        b36.items(tmp_path / "list.csv", str(tmp_path))


# ---- the two paths --------------------------------------------------------------------------
EST = {(True, True): [2.0, 1.0, 4.0], (True, False): [3.0, 1.5, 6.0],
       (False, True): [5.0, 2.0, 12.5], (False, False): [6.0, 2.4, 15.0]}


def test_paths_are_the_published_rule_and_the_live_one():
    p = b36.paths(EST, [1.0, 0.8, 1.2], [2.0, 1.5, 2.5])
    assert p["size_old"] == b30.combine(EST[True, True], [1.0, 0.8, 1.2])[0]
    assert p["size_new"] == b30.combine_live(EST[True, False], [1.0, 0.8, 1.2])[0]
    assert p["nosize_old"] == EST[False, True]             # before B35 no vision call without a size
    assert p["nosize_new"][0] == pytest.approx(math.sqrt(12))


def test_a_failed_vision_call_leaves_the_estimator_alone():
    p = b36.paths(EST, None, None)
    assert p == dict(size_old=EST[True, True], size_new=EST[True, False],
                     nosize_old=EST[False, True], nosize_new=EST[False, False])


def test_estimator_answers_asks_for_both_rules_and_both_heads():
    asked = []

    class Fake:
        def predict_rows(self, rows, emb, with_size, as_published=False):
            asked.append((with_size, as_published))
            n = len(rows)
            return np.full(n, 0.0 if as_published else 1.0), np.full(n, 0.5), None, None
    obj = dict(set="met", id="1", dims=[.1, .2, .3])
    got = b36.estimator_answers([obj], {("met", "1"): np.ones(4)}, Fake())[0]
    assert sorted(asked) == [(False, False), (False, True), (True, False), (True, True)]
    assert got[True, True][0] == pytest.approx(1) and got[True, False][0] == pytest.approx(math.e)


def reply(kg):
    text = json.dumps(dict(parts_and_materials="x", mass_kg=kg, low_kg=kg / 2, high_kg=kg * 2))
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5}}


class Client:
    def __init__(self):
        self.prompts = []
        self.messages = self

    def create(self, **request):
        self.prompts.append(request["messages"][0]["content"][1]["text"])
        return reply(1.0 if "bounding box" in self.prompts[-1] else 3.0)


@pytest.fixture
def photo(tmp_path):
    from PIL import Image
    Image.new("RGB", (30, 20), "white").save(tmp_path / "a.jpg")
    return str(tmp_path / "a.jpg")


def test_vision_answers_use_the_live_prompts_the_cache_and_the_ledger(tmp_path, photo):
    from physest.search import ledger
    obj, cache, client = dict(photo=photo, dims=[.1, .2, .3]), Cache(tmp_path / "cache"), Client()
    out, errors = b36.vision_answers(obj, cache, client)
    assert out == {"direct": [1.0, .5, 2.0], "photo": [3.0, 1.5, 6.0]} and errors == {}
    assert client.prompts == [b29.DIRECT_PROMPT.format(a=10, b=20, c=30), b32.PHOTO_PROMPT]
    assert len(ledger.read(cache.root)) == 2
    again, _ = b36.vision_answers(obj, Cache(tmp_path / "cache", offline=True))
    assert again == out and len(ledger.read(cache.root)) == 2


def test_without_permission_to_spend_nothing_is_asked(tmp_path, photo, monkeypatch):
    obj = dict(set="met", id="1", name="bowl", familiar=False, mass=1.0, photo=photo, dims=[.1, .1, .1])
    monkeypatch.setattr(b36, "items", lambda: [obj])
    client = Client()
    with pytest.raises(SystemExit, match="--yes-spend"):
        b36.run(client=client, cache_dir=str(tmp_path / "cache"), results=str(tmp_path / "r.jsonl"))
    assert client.prompts == [] and not (tmp_path / "r.jsonl").exists()


def test_a_run_writes_one_scorable_line_per_object(tmp_path, photo, monkeypatch):
    objs = [dict(set=s, id=str(i), name="n", familiar=i % 2 == 0, mass=1.0 + i, photo=photo, dims=[.1, .1, .1 + i])
            for i, s in enumerate(["arc", "arc", "asos", "asos", "met", "met"])]
    monkeypatch.setattr(b36, "items", lambda: objs)
    monkeypatch.setattr(b36, "embed", lambda o: None)
    monkeypatch.setattr(b36, "estimator_answers", lambda o, v, p: [EST for _ in o])
    monkeypatch.setattr("physest.estimator.predict.Predictor", lambda folder: None)
    out = tmp_path / "r.jsonl"
    b36.run(spend=True, workers=1, client=Client(), cache_dir=str(tmp_path / "cache"), results=str(out))
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 6 and recs[0]["size_old"][0] == pytest.approx(math.sqrt(2))
    text = b36.score(recs)
    assert "6 of 6 objects scored; 0 of them" in text and text.count("Verdict") == 2


# ---- scoring --------------------------------------------------------------------------------
def test_groups_weigh_the_same_whatever_their_size():
    mean, low, high = b36.group_mean([1.0] * 2 + [0.0] * 98, ["a"] * 2 + ["b"] * 98, draws=200)
    assert mean == low == high == 0.5


def test_one_group_gives_the_paired_bootstrap_of_b30():
    x = np.random.default_rng(1).normal(0.1, 1, 200)
    mean, low, high = b36.group_mean(x, ["a"] * 200)
    assert mean == pytest.approx(x.mean()) and (high - low) / 2 == pytest.approx(1.96 * x.std() / 200 ** .5, rel=.1)


@pytest.mark.parametrize("low, high, word", [(-.2, -.01, "better"), (.01, .2, "worse"), (-.2, .1, "undecided"),
                                             (-.02, .02, "undecided (& within 0.03 of each other)")])
def test_verdict(low, high, word):
    assert b36.verdict(low, high) == word


def test_log_loss_and_coverage_are_those_of_a_bell_curve_in_ln_mass():
    r = [dict(true=math.e, x=b30.to_answer(0.0, 1.0))]
    assert b36.log_loss(r, "x")[0] == pytest.approx(0.5 + 0.5 * math.log(2 * math.pi))
    r = [dict(true=t, x=b30.to_answer(0.0, 1.0)) for t in (1.0, math.exp(1.5), math.exp(3))]
    assert b36.inside(r, "x").tolist() == [True, False, False]
    assert b36.inside(r, "x", 1.96).tolist() == [True, True, False]


def test_verdicts_warn_about_a_worse_group_and_narrow_ranges():
    def rec(set_, i, old, new):
        return dict(set=set_, true=1.0, size_old=b30.to_answer(old, 1.0), size_new=b30.to_answer(new, .05))
    recs = [rec("arc", i, 2.0, 0.5 + i / 100) for i in range(10)] + [rec("met", i, 0.1, 0.4 + i / 100) for i in range(10)]
    text = "\n".join(b36.verdicts(recs, "size", "size given"))
    assert "Verdict, size given: new is better" in text and "clearly worse on museum" in text
    assert "products" not in text and "too narrow (68% range holds 0%, 95% range holds 0%)" in text
    assert "Ranges, size given: new is worse" in text


def test_near_copies_of_a_rejected_photo_are_dropped_too():
    items = [dict(set="met", id=i, name="vase") for i in ("205295", "205296", "1")]
    v = np.eye(3, 4, dtype=np.float32)
    v[1] = v[0] + .01
    kept, _ = b36.choose(items, v, np.zeros(3))
    assert [o["id"] for o in kept] == ["1"]
