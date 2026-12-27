"""A25, step 1: the contact gap's parts one at a time. Nothing here is a result."""

import json

import numpy as np
import pytest

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import bench_a25 as b
from payoff import gantry as g


def test_conditions_are_the_rules():
    c = b.CONDITIONS
    assert len(c) == 25
    assert c["same"] == g.SAME
    assert c["friction 0.5"] == g.Reality(pusher_friction=0.5)
    assert c["torsional 0.005"] == g.Reality(torsional=0.005)
    assert c["cone"] == g.Reality(cone="pyramidal")
    assert c["all but friction"] == g.Reality(torsional=0.005, cone="pyramidal")
    assert c["all but torsional"] == g.Reality(pusher_friction=0.5, cone="pyramidal")
    assert c["all but cone"] == g.Reality(pusher_friction=0.5, torsional=0.005)
    assert c["all"] == g.REALITIES["contact gap"]
    assert all(b.level_name(p, v) in c for p, vs in b.LEVELS.items() for v in vs)
    assert all(name in c for name in b.PARTS.values())


def test_what_the_simulator_is_told():
    assert len(b.TOLD) == 7 and all(b.CONDITIONS[n] == b.GAP for n in b.TOLD)
    assert b.believed_reality("all") == b.believed_reality("friction 0.5") == g.SAME
    assert b.believed_reality("told friction") == g.Reality(pusher_friction=0.5)
    assert b.believed_reality("told friction & cone") == g.Reality(pusher_friction=0.5, cone="pyramidal")
    assert b.believed_reality("told") == b.GAP


def fake(errors):
    """Cells whose rows miss friction & mass by a factor per condition."""
    rng, cells = np.random.default_rng(0), []
    for accel in a22.ACCELS:
        for name in b.CONDITIONS:
            for i in range(20):
                truth = np.array([0.5, 0.5, 0, 0])
                theta = truth * (1 + errors.get(name, 0.02) * rng.uniform(0.9, 1.1))
                row = {"theta": theta.tolist(), **a22.errors(theta, truth, (0.1, 0.1, 0.05))}
                cells.append({"object": i, "accel": accel, "condition": name, "truth": truth.tolist(),
                              "redrawn": 0, "rows": {r: row for r in b.ROWS}})
    return b.index_cells(cells)


def test_verdicts():
    gap = {"all": 0.32, "all but torsional": 0.31, "all but cone": 0.3, "friction 0.5": 0.3}
    told = {n: 0.2 for n in b.TOLD}
    by = fake({**gap, **told})
    assert b.main_cause(by, 1.0)[0] == "friction"
    assert b.told_verdict(by, a22.ACCELS) == "partly"
    # The smallest passing set wins over a more accurate larger one.
    by = fake({**gap, **told, "told friction": 0.08, "told": 0.01})
    assert b.told_verdict(by, a22.ACCELS) == "yes (told friction)"
    # The worst part alone is not the one whose removal helps most: no single cause.
    by = fake({**gap, "all but cone": 0.05, "all but friction": 0.2})
    assert b.main_cause(by, 1.0)[0] is None
    by = fake({**gap, **{n: 0.4 for n in b.TOLD}})
    assert b.told_verdict(by, a22.ACCELS) == "no"


@pytest.fixture
def ckpt(tmp_path):
    import torch

    from editor.model import Editor, save_editor
    torch.manual_seed(2)   # by chance, unseeded editors can all answer the same clipped numbers
    for name, rate in ae.EDITORS.items():
        save_editor(Editor(ae.SPACE, **ae.dims(rate)), tmp_path / f"{name}.pt")
    return str(tmp_path / "{}.pt")


def test_repeats_a22_and_prints(ckpt, tmp_path, monkeypatch):
    """Random, untrained editors: the same answers as A22's code, & the plumbing."""
    for name, value in (("ACCELS", (3.0,)), ("N_HELD_OUT", 1), ("CMA_REALITIES", ())):
        monkeypatch.setattr(a22, name, value)
    cells, old = [], []
    for i in (0, 1):
        cells += b.score_object((i, ckpt, 0.001, tuple(b.CONDITIONS), (3.0,)))
        old += a22.score_object((i, ckpt, 0.001, 16))
    assert len(cells) == 2 * 25 and all(set(c["rows"]) == set(b.ROWS) for c in cells)
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert b.check_against_a22(cells, tmp_path / "old.json") == (12, 0)
    answers = {c["condition"]: c["rows"]["E80"]["theta"] for c in cells if c["object"] == 0}
    assert len({tuple(answers[n]) for n in ("all", *b.TOLD)}) > 1
    text = b.tables(cells)
    assert "Verdicts, E80" in text and "nan" not in text
