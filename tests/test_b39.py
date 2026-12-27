"""Tests for B39 step 2: requests, the retry & the gate. No network, no downloaded data."""

import json

import numpy as np

from physest.estimator import b39
from physest.search.cache import Cache


class Client:
    def __init__(self, texts):
        self.messages, self.texts, self.seen = self, list(texts), []

    def create(self, **req):
        self.seen.append(req)
        return {"content": [{"type": "text", "text": self.texts.pop(0)}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 10}}


GOOD = json.dumps({"contact": "x", "low": 0.1, "middle": 0.2, "high": 0.3})


def ask(tmp_path, texts):
    client = Client(texts)
    got = b39.ask("b39_names", lambda n: b39.request("mug", "granite", max_tokens=n), b39.usable,
                  Cache(tmp_path / "c"), client)
    return got, client


def test_prompt_names_both_things_and_no_dataset():
    text = b39.request("mug", "granite")["messages"][0]["content"][0]["text"]
    assert "Object: mug\n" in text and "Surface: granite\n" in text
    assert not any(w in text.lower() for w in ("yale", "matheus", "idpp", "0."))


def test_a_cut_off_or_impossible_answer_is_asked_once_more(tmp_path):
    got, client = ask(tmp_path, ['{"contact": "x", "lo', GOOD])
    assert got["middle"] == 0.2 and [r["max_tokens"] for r in client.seen] == [600, 3000]
    bad = GOOD.replace("0.2", "0.9")
    got, client = ask(tmp_path / "b", [bad, bad])
    assert got is None and len(client.seen) == 2


def test_gate_needs_size_interval_and_idpp():
    tight, wide = np.full(100, -0.08), np.linspace(-0.3, 0.14, 100)
    assert b39.gate((-0.08, tight), 0.0)
    assert not b39.gate((-0.04, tight), 0.0)
    assert not b39.gate((-0.08, wide), 0.0)
    assert not b39.gate((-0.08, tight), 0.06)
