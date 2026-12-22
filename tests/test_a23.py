"""A23: the rig's faults one at a time. Nothing here is a result."""

import json

import numpy as np
import pytest

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import bench_a23 as b
from payoff import gantry as g


def test_conditions_are_the_rules():
    assert len(b.CONDITIONS) == 22
    c = b.CONDITIONS
    assert c["spring 2500"] == g.Reality(stiffness=2500.0)
    assert c["scale 1.03"] == g.Reality(force_scale=1.03)
    assert c["delay 10"] == g.Reality(force_delay=0.010) and c["delay -5"] == g.Reality(force_delay=-0.005)
    assert c["all but spring"] == g.Reality(force_scale=1.03, force_delay=0.010)
    assert c["all but scale"] == g.Reality(stiffness=2500.0, force_delay=0.010)
    assert c["all but delay"] == g.Reality(stiffness=2500.0, force_scale=1.03)
    assert c["all"] == c["told"] == g.REALITIES["rig faults"]
    assert all(name in c for name in b.FAULTS.values())
    assert all(b.level_name(f, v) in c for f, vs in b.LEVELS.items() for v in vs)


def test_early_force_clock():
    t = np.arange(0, g.RECORD_SECONDS + 1e-9, g.TIMESTEP)
    early = g.sensor_frames(t, t, 320, delay=-0.005) - g.sensor_frames(t, t, 320)
    np.testing.assert_allclose(early[:-1], 0.005, atol=1e-9)  # the last frame runs past the recording


def fake(errors):
    """Cells whose E80, E320 & E0 miss friction & mass by a factor per condition."""
    rng, cells = np.random.default_rng(0), []
    for accel in a22.ACCELS:
        for name in b.CONDITIONS:
            for i in range(20):
                truth = np.array([0.5, 0.5, 0, 0])
                theta = truth * (1 + errors.get(name, 0.02) * rng.uniform(0.9, 1.1))
                row = {"theta": theta.tolist(), **a22.errors(theta, truth, (0.1, 0.1, 0.05))}
                cells.append({"object": i, "accel": accel, "condition": name, "truth": truth.tolist(),
                              "redrawn": 0, "rows": {r: row for r in b.ROWS}})
    return cells


def test_verdicts():
    by = b.index_cells(fake({"spring 2500": 0.3, "all": 0.32, "all but scale": 0.31, "all but delay": 0.3,
                             "all but spring": 0.03, "told": 0.2}))
    assert b.main_cause(by, 1.0)[0] == "spring"
    assert not b.good(by, "all", 1.0) and b.good(by, "delay 10", 1.0)
    assert b.told_verdict(by, 1.0) == "partly"
    # The worst fault alone is not the one whose removal helps most: no single cause.
    by = b.index_cells(fake({"spring 2500": 0.3, "all": 0.32, "all but delay": 0.05, "all but spring": 0.2}))
    assert b.main_cause(by, 1.0)[0] is None
    assert b.told_verdict(by, 1.0) == "yes"


def test_tolerance_stops_at_the_first_failure():
    levels = [-10, -5, -2, None, 2, 5, 10]
    ok = {-10: True, -5: False, -2: True, None: True, 2: True, 5: True, 10: True}
    assert b.tolerance(ok, levels) == [(-2, -5), (10, None)]
    assert b.tolerance({**ok, 2: False}, levels)[1] == (None, 2)
    assert "nearest tested" in b.side_text(None, 2) and "furthest" in b.side_text(10, None)


@pytest.fixture
def ckpt(tmp_path):
    from editor.model import Editor, save_editor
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
    assert len(cells) == 2 * 22 and all(set(c["rows"]) == set(b.ROWS) for c in cells)
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert b.check_against_a22(cells, tmp_path / "old.json").endswith("12 compared, largest difference 0")
    told, all_ = ([c["rows"]["E80"]["theta"] for c in cells if c["condition"] == n] for n in ("told", "all"))
    assert told != all_
    text = b.tables(cells)
    assert "Verdicts, E80" in text and "nan" not in text
