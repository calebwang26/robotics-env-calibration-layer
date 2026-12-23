"""A25, step 2: the rig's contact from known boxes. Nothing here is a result."""

import json
from dataclasses import replace

import numpy as np
import pytest

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import bench_a25 as step1
from payoff import bench_a25_repair as b
from payoff import gantry as g
from payoff.editor import to_params
from tests.test_a25 import ckpt  # noqa: F401  (fixture: untrained editors)

SIZE = np.array([0.1, 0.07, 0.05])
PARAMS = {"friction": 0.4, "mass": 0.4, "com_x": 0.005, "com_y": -0.004}


def pushes(n=3):
    return ae.sample_pushes(np.random.default_rng(0), SIZE, n, 1.0)


def test_conditions_are_the_rules():
    c = b.CONDITIONS
    assert len(c) == 19
    gap = g.REALITIES["contact gap"]
    assert c["all"] == (gap, g.SAME) and c["all, told"] == (gap, gap)
    assert c["all, told cone"][1] == g.Reality(cone="pyramidal")
    assert c["all but cone"][0] == g.Reality(pusher_friction=0.5, torsional=0.005)
    assert c["all, told friction 0.7"][1] == replace(gap, pusher_friction=0.7)
    assert c["all, told torsional 0"][1] == replace(gap, torsional=0.0)
    calibrated = [n for n, (_, believed) in c.items() if believed == b.CALIBRATED]
    assert len(calibrated) == 4
    for n in calibrated:  # the kit is recorded in the reality it is used in
        assert b.KIT_REALITIES[b.kit_name(n)] == c[n][0]


def test_directional_table():
    """No direction dependence is the plain rig; the weak direction is across the push."""
    plain, rig = g.Gantry(SIZE, 0.001), b.Rig(SIZE, 0.001)
    p = pushes()
    np.testing.assert_allclose(rig.record(PARAMS, p, b.Directional()).frames, plain.record(PARAMS, p).frames,
                               atol=1e-9)
    plain.close(), rig.close()
    s = b.signature(b.Directional(across=0.7))
    assert s[0] == pytest.approx(1, abs=0.03) and s[-1] == pytest.approx(0.7, abs=0.03)


def test_signature_of_the_cones():
    np.testing.assert_allclose(b.signature(g.SAME), 1, atol=0.03)
    pyramid = b.signature(g.Reality(cone="pyramidal"))
    assert pyramid[0] == pytest.approx(1, abs=0.05) and pyramid[3] < 0.85


def test_kits_repeat_and_unpack():
    one, two = (b.record_kit(3, b.KIT_REALITIES[n], 0.001) for n in ("same", "all"))
    assert len(one) == 3 and all((x.size == y.size).all() and (x.truth == y.truth).all() for x, y in zip(one, two))
    assert not np.allclose(one[0].real, two[0].real)
    contact, boxes = b.unpack(b.START, "pyramidal", [0.2, 0.3, 0.4])
    assert contact.pusher_friction == pytest.approx(0.3) and contact.torsional == pytest.approx(0.002)
    assert contact.cone == "pyramidal"
    np.testing.assert_allclose(boxes[2], [0.35, 0.4, 0, 0], atol=1e-12)


def test_the_truth_fits_best():
    """The loss that chooses the cone is lower at the truth than with the other cone."""
    boxes = b.record_kit(0, b.GAP, 0.001)
    def loss(contact):
        out = []
        for box in boxes:
            sim = g.Gantry(box.size, 0.001)
            out.append(ae.loss_of(sim.record(to_params(box.truth, box.size), box.pushes, contact).frames, box.real, 80))
            sim.close()
        return np.mean(out)
    assert loss(b.GAP) < loss(replace(b.GAP, cone="elliptic"))


def test_end_to_end(ckpt, tmp_path):  # noqa: F811
    """Untrained editors: step 1's answers in the cells both have, & the plumbing."""
    fits = [{**b.fit_kit((n, 0, c, 0.001, 16)), "kit": k} for n in b.KIT_REALITIES for c in b.CONES for k in range(2)]
    assert all(np.isfinite(f["loss"]) for f in fits)
    contacts = {k: b.contact_of(f) for k, f in b.chosen(fits).items()}
    cells = [c for i in (0, 1) for c in b.score_object((i, ckpt, 0.001, tuple(b.CONDITIONS), (3.0,), contacts))]
    assert len(cells) == 2 * 19 and all(set(c["rows"]) == set(b.ROWS) for c in cells)
    names = {"same": "same", "all": "all", "told": "all, told", "told cone": "all, told cone",
             "told torsional & cone": "all, told friction 0.3", "told friction & cone": "all, told torsional 0",
             "all but cone": "all but cone"}
    old = step1.score_object((1, ckpt, 0.001, tuple(names), (3.0,)))
    new = {c["condition"]: c for c in cells if c["object"] == 1}
    for c in old:
        for r in b.ROWS:
            assert new[names[c["condition"]]]["rows"][r]["theta"] == c["rows"][r]["theta"]
    result = {"fits": fits, "cells": [dict(c, accel=a) for a in a22.ACCELS for c in cells],
              "signature": {n: b.signature(r, 0.001) for n, r in b.SIGNATURES.items()}}
    text = b.tables(json.loads(json.dumps(result)))
    assert "repaired:" in text and "nan" not in text


def test_verdicts():
    def fake(errors):
        rng, cells = np.random.default_rng(0), []
        for accel in a22.ACCELS:
            for name in b.CONDITIONS:
                for i in range(20):
                    truth = np.array([0.5, 0.5, 0, 0])
                    e = errors.get((name, accel), errors.get(name, 0.02))
                    theta = truth * (1 + e * rng.uniform(0.9, 1.1))
                    row = {"theta": theta.tolist(), **a22.errors(theta, truth, SIZE)}
                    cells.append({"object": i, "accel": accel, "condition": name, "truth": truth.tolist(),
                                  "redrawn": 0, "rows": {r: row for r in b.ROWS}})
        return b.index_cells(cells)

    name, accels = "all, calibrated", a22.ACCELS
    assert b.repaired(fake({"all": 0.3}), accels) == "yes"
    assert b.repaired(fake({"all": 0.3, name: 0.2}), accels) == "partly"
    assert b.repaired(fake({"all": 0.3, name: 0.4, (name, 3.0): 0.05}), accels) == "partly"
    assert b.repaired(fake({"all": 0.3, name: 0.4}), accels) == "no"


def test_lower_loss_is_kept():
    fits = [{"reality": "all", "kit": 0, "cone": c, "loss": l, "pusher_friction": 0.5, "torsional": 0.005}
            for c, l in (("elliptic", 5.0), ("pyramidal", 4.0))]
    assert b.contact_of(b.chosen(fits)["all", 0]) == g.REALITIES["contact gap"]
