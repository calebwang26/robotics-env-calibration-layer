"""Tests for payoff/editor.py: Part A's editor in C6's pushing world."""

import numpy as np

from editor.model import Editor, load_editor, save_editor
from payoff.calibrate import Pushes, observe, plan_pushes
from payoff.editor import (DIMS, N_FRAMES, SPACE, EditorCalibrator, as_estimate, from_estimate,
                           generate, recording, sample_object)
from payoff.env import Simulator


def test_space_round_trip_and_estimate_round_trip():
    theta = np.array([[0.1, 0.003, -0.45, 0.45], [0.5, 0.4, 0.1, -0.2], [1.2, 10.0, 0, 0]])
    assert np.allclose(SPACE.from_unit(SPACE.to_unit(theta)), theta)
    size = (0.2, 0.1, 0.05)
    assert np.allclose(from_estimate(as_estimate(theta[1], size), size), theta[1])
    assert np.isclose(as_estimate(theta[1], size).params["com_x"].mean, 0.02)


def test_objects_stay_in_range():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        size, theta = sample_object(rng)
        assert size[0] >= size[1] >= size[2] >= 0.008 and size[0] <= 0.28
        assert (theta >= SPACE.low).all() and (theta <= SPACE.high).all()


def test_recording_holds_the_last_pose_seen():
    pose = np.zeros((2, N_FRAMES, 3))
    pose[0, :, 0] = np.linspace(0, 2, N_FRAMES)  # leaves the 1 m view
    pose[1, 5:] = np.nan                          # blows up at frame 5
    obs = recording(pose)
    gone = int(np.argmax(pose[0, :, 0] >= 1.0))
    assert obs[0, :gone, 4].all() and not obs[0, gone:, 4].any()
    assert np.allclose(obs[0, gone:, 0], pose[0, gone - 1, 0])
    assert np.isfinite(obs).all() and obs[1, 5:, 4].sum() == 0 and obs[1, :5, 4].all()


def test_pairs_and_calibrator_run(tmp_path):
    ds = generate(6, split="test", workers=1)
    assert ds["obs_real"].shape == (6, 5, N_FRAMES, 5) and all(np.isfinite(v).all() for v in ds.values())
    save_editor(Editor(SPACE, **DIMS), tmp_path / "e.pt")
    editor = load_editor(tmp_path / "e.pt")
    assert editor.setup == SPACE and editor.dims == DIMS
    size = (0.18, 0.09, 0.04)
    sim, rng = Simulator(size=size), np.random.default_rng(1)
    guess = as_estimate([0.38, 0.65, 0, 0], size)
    pushes = observe(sim, sim.model_with({"friction": 0.5, "mass": 0.5, "com_x": 0.0, "com_y": 0.0}),
                     plan_pushes(sim, guess, 2, rng), rng)
    calibrate = EditorCalibrator(sim, editor, rounds=2)
    out = calibrate(guess, pushes)
    assert calibrate.worlds_used == 3 and out.params["mass"].source == "calibration"
    assert SPACE.low[1] <= out.params["mass"].mean <= SPACE.high[1]
    sim.close()


def test_c6_runs_with_editor_rows(tmp_path):
    from payoff import real_objects as ro
    rows, comparisons = ro.with_editor(str(tmp_path / "e.pt"))
    names = [r.name for r in rows]
    assert names[:len(ro.ROWS)] == [r.name for r in ro.ROWS]
    assert "Part B + small editor" in names and "defaults + large editor" in names
    assert ("Part B + large calibration", "Part B + large editor") in comparisons
    save_editor(Editor(SPACE, **DIMS), tmp_path / "e.pt")
    from eval.answer_keys import ycb_mass
    obj = next(o for o in ycb_mass.selected() if o["scan"] == "009_gelatin_box")
    obj = {**obj, "size": tuple(sorted(obj["dimensions_m"], reverse=True))}
    mine = [r for r in rows if r.start != "part_b" and r.pushes in (0, 2)]
    sim = Simulator(nthread=1, size=obj["size"])
    episode = ro.run_episode(sim, 9000, obj, mine)
    sim.close()
    assert episode["rows"]["defaults + small editor"]["worlds"] == 6
    assert "defaults + small editor" in ro.error_table([episode], mine)
