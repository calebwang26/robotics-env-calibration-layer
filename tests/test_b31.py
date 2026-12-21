import math

from physest.estimator import b31


def rec(true, est, direct=None, split="test"):
    c1 = [math.sqrt(est[0] * direct[0])] + est[1:] if direct else None
    return {"set": split, "id": "x", "true": true, "estimator": est, "direct": direct, "c1": c1}


def test_row_matches_paper_definitions():
    # p = 2, 1 ; t = 1, 4 -> ln errors ln2 & ln4; APE 1 & 0.75; MnRE 0.5 & 0.25; ADE 1 & 3
    recs = [rec(1.0, [2.0, 1.0, 3.0]), rec(4.0, [1.0, 0.5, 2.0])]
    x = b31.row(recs, "estimator")
    assert x["n"] == 2
    assert math.isclose(x["ALDE"], (math.log(2) + math.log(4)) / 2)
    assert math.isclose(x["ADE"], 2.0) and math.isclose(x["APE"], 0.875) and math.isclose(x["MnRE"], 0.375)
    assert math.isclose(x["median"], x["ALDE"])
    assert x["inside"] == 0.5                      # first truth 1.0 in [1, 3]; second 4.0 not in [0.5, 2]


def test_missing_answers_are_left_out():
    recs = [rec(1.0, [1.0, 0.5, 2.0], [2.0, 1.0, 3.0]), rec(1.0, [1.0, 0.5, 2.0])]
    assert b31.row(recs, "direct")["n"] == 1
    assert b31.row(recs, "estimator")["n"] == 2
    assert b31.row([rec(1.0, [1.0, 0.5, 2.0])], "direct") is None


def test_natural_log_not_log10():
    x = b31.row([rec(1.0, [math.e, 1.0, 5.0])], "estimator")
    assert math.isclose(x["ALDE"], 1.0)
