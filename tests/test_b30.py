"""B30 tests: the combination math & the run loop with a fake client (no network, no weights)."""
import json
import math

import pytest

from physest.estimator import b30


def test_c1_averages_logs_keeps_estimator_std():
    est, d = [1.0, 0.5, 2.0], [4.0, 2.0, 8.0]
    c1, _, note = b30.combine(est, d)
    assert note == ""
    assert c1[0] == pytest.approx(2.0)                    # geometric mean of 1 & 4
    assert b30.parts(c1)[1] == pytest.approx(b30.parts(est)[1])


def test_c2_weights_by_precision():
    est, d = [1.0, math.exp(-0.1), math.exp(0.1)], [10.0, 10 * math.exp(-1), 10 * math.exp(1)]
    _, c2, _ = b30.combine(est, d)
    w = 100 / (100 + 1)
    assert math.log(c2[0]) == pytest.approx((1 - w) * math.log(10))
    assert b30.parts(c2)[1] == pytest.approx(1 / math.sqrt(100 + 1))


def test_equal_std_c2_equals_c1():
    est, d = [1.0, 0.5, 2.0], [4.0, 2.0, 8.0]
    c1, c2, _ = b30.combine(est, d)
    assert c2[0] == pytest.approx(c1[0])


def test_missing_uses_other_alone():
    est = [1.0, 0.5, 2.0]
    assert b30.combine(est, None) == (est, est, "direct_missing")
    d = [3.0, 2.0, 4.0]
    assert b30.combine(None, d) == (d, d, "estimator_missing")
    assert b30.combine(None, None)[2] == "both_missing"
    assert b30.combine(est, [0, 1, 2])[2] == "direct_missing"      # non-positive mass = missing


def test_degenerate_direct_range():
    est = [1.0, 0.5, 2.0]
    c1, c2, note = b30.combine(est, [4.0, 4.0, 4.0])
    assert note == "direct_degenerate" and c2 == est and c1[0] == pytest.approx(2.0)


def test_paired_sign_and_run(tmp_path, monkeypatch):
    class Fake:
        def __init__(self): self.messages = self
        def create(self, **req):
            d = {"parts_and_materials": "x", "mass_kg": 0.4, "low_kg": 0.2, "high_kg": 0.8}
            return {"content": [{"type": "text", "text": json.dumps(d)}], "stop_reason": "end_turn",
                    "usage": {"input_tokens": 100, "output_tokens": 20}}
    p = tmp_path / "a.jpg"
    p.write_bytes(b"\xff\xd8fake")
    objs = [dict(set="hilo", id=str(i), mass=0.4 * (1 + i / 10), photo=str(p), dims=[.1, .1, .1]) for i in range(5)]
    monkeypatch.setattr(b30, "OUT_DIR", str(tmp_path)); monkeypatch.setattr(b30, "RESULTS", str(tmp_path / "r.jsonl"))
    b30.run(client=Fake(), cache_dir=str(tmp_path / "c"), objs=objs, est_fn=lambda o: (0.1, 0.05, 0.2))
    recs = [json.loads(l) for l in open(tmp_path / "r.jsonl")]
    assert len(recs) == 5 and all(r["c1"] and r["c2"] for r in recs)
    m, lo, hi = b30.paired(recs, "c1", "estimator")
    assert m < 0 and lo <= m <= hi                       # direct is closer to truth, so C1 beats the estimator
    assert "pooled" in b30.score(str(tmp_path / "r.jsonl"))
