"""B29 tests: fake client, tiny embeddings, no network, no weights."""
import json
import math

import numpy as np
import pytest

from physest.estimator import b29
from physest.search.cache import Cache


class FakeClient:
    """Answers like the Messages API: JSON text, picked by which prompt was sent."""
    def __init__(self):
        self.calls = 0
        self.messages = self

    def create(self, **req):
        self.calls += 1
        text = req["messages"][0]["content"][-1]["text"]
        data = ({"category": "mug", "materials": "ceramic"} if text.startswith("Look at")
                else {"parts_and_materials": "x", "mass_kg": 0.4, "low_kg": 0.2, "high_kg": 0.8})
        return {"content": [{"type": "text", "text": json.dumps(data)}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 20}}


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(b"\xff\xd8fake")
    return str(p)


def test_classify_never_sees_the_size_or_weight(photo):
    req = b29.build_request("classify", photo, [0.1, 0.1, 0.1])
    assert "cm" not in req["messages"][0]["content"][-1]["text"].replace("Do not guess a weight", "")


def test_direct_prompt_has_the_size(photo):
    text = b29.build_request("direct", photo, [0.1, 0.2, 0.3])["messages"][0]["content"][-1]["text"]
    assert "10.0 x 20.0 x 30.0 cm" in text


def test_ask_parses_caches_and_ledgers(photo, tmp_path):
    cache, client = Cache(str(tmp_path / "c")), FakeClient()
    item = {"photo": photo, "dims": [0.1, 0.1, 0.1]}
    assert b29.ask("classify", item, cache, client)["category"] == "mug"
    assert b29.ask("direct", item, cache, client)["mass_kg"] == 0.4
    b29.ask("classify", item, cache, client)
    assert client.calls == 2                       # the repeat came from the cache


def test_table_lookup_takes_the_k_nearest():
    e = np.array([[1, 0], [0.9, 0.1], [0, 1]], float)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    t = b29.Table(e, [100, 200, 5000])
    med, lo, hi, idx = t.lookup([1, 0], k=2)
    assert set(idx) == {0, 1} and med == 150 and lo < med < hi


def test_classify_mass_is_density_times_box():
    t = b29.Table(np.array([[1.0, 0.0]]), [300.0])
    m, lo, hi = b29.classify_mass(t, "x", [0.1, 0.2, 0.5], embed=lambda texts: np.array([[1.0, 0.0]]))
    assert m == pytest.approx(300 * 0.01) and lo <= m <= hi


def test_metrics_and_usable():
    x = b29.metrics([(2.0, 1.0, 3.0), (1.0, 2.0, 3.0)], [1.0, 1.0])
    assert x["within_2x"] == 1.0 and x["within_1.5x"] == 0.5 and x["inside_range"] == 0.5
    assert x["median"] == pytest.approx(math.log(2) / 2)
    good = {"estimator": [1, 1, 2], "classify": [1, 1, 2], "direct": [1, 1, 2]}
    assert b29.usable([good, {**good, "direct": None}, {**good, "classify": [1, 3, 2]}]) == [good]


def test_ask_retries_a_cut_off_answer_with_more_room(photo, tmp_path):
    class Cutoff(FakeClient):
        def create(self, **req):
            if req["max_tokens"] == 600:
                self.calls += 1
                return {"content": [{"type": "text", "text": '{"category": "mu'}], "stop_reason": "max_tokens",
                        "usage": {"input_tokens": 1, "output_tokens": 600}}
            return super().create(**req)
    client = Cutoff()
    got = b29.ask("classify", {"photo": photo, "dims": [0.1] * 3}, Cache(str(tmp_path / "c")), client)
    assert got["category"] == "mug" and client.calls == 2
