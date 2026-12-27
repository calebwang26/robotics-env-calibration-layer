"""Harder & broken recordings (A24): no carriage marker, pushing along Y, lost frames, & everything
that must be refused in plain words. SYNTHETIC."""

import dataclasses

import numpy as np
import pytest
from test_rig_chain import SMALL, check

from payoff import gantry as g
from rig import answers, assemble, clock_sync, force_log, newtons, pretend, settings, video

START = 4e-3   # s, without a marker on the carriage


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("rig") / "y"
    s, true = pretend.make_folder(path, seed=3, size=SMALL, axis="y", pushes=pretend.DEMO[:2],
                                  faults=pretend.Faults(vibration=0.1))
    return s, true


@pytest.fixture(scope="module")
def recording(folder):
    """Push 1, read once: (film, log, the rest of assemble's arguments)."""
    s, _ = folder
    camera, machine = video.load_calibration(s.path("camera.json"))
    film = video.read(s.path("push1.avi"), camera, assemble.markers_of(s), s.get("camera", "lights"))
    return film, force_log.load(s.path("push1.csv")), (newtons.load(s.path("force.json")), camera.size, machine, s, 0)


def test_along_y_without_a_carriage_marker(folder):
    s, true = folder
    got = assemble.assemble_folder(s, newtons.load(s.path("force.json")))
    for a, b in zip(got, true, strict=True):
        check(a, b, START)
        assert set(a.starts) == {"force", "box"}


def test_too_few_pushes_give_no_answer(folder):
    said = []
    code, _, got = answers.run(folder[0].folder, "no/such/{}.pt", say=said.append)
    assert (code, got) == (2, None) and "NO ANSWER: only 2 of 2" in said[-1]


@pytest.mark.parametrize("phase", [0.0, 0.4, 0.9])
@pytest.mark.parametrize("rate", [311.0, 329.0])
def test_force_frames_do_not_depend_on_when_the_amplifier_reads(phase, rate):
    """The force jumps at the start: a reading more or less in the first frame would show."""
    def force(t):
        return np.interp(t, [0, 0.01, 0.4, 0.45], [0, 1.0, 1.2, 0.3])
    t = 100 + np.arange(phase - 50, 600) / rate
    got, fewest = assemble.force_frames(t, force(t - 100), 100.0)
    fine = np.arange(-1, 2, 1e-4)
    for r in (320, 80):
        true = g.sensor_frames(fine, force(fine), r)
        assert np.abs(got[r] - true).max() < (0.012 if r == 320 else 0.05)
    assert fewest >= 11


def without(film, rows):
    track = film.tracks[7]
    pose, row = track.pose.copy(), track.row.copy()
    pose[rows], row[rows] = np.nan, np.nan
    return dataclasses.replace(film, tracks={7: dataclasses.replace(track, pose=pose, row=row)})


def during(recording, folder, seconds):
    """The frame taken `seconds` after push 1 began."""
    film, log, _ = recording
    fit = assemble.light_fit(film, log, SMALL)
    return int(np.argmin(np.abs(fit.at(0.5) - folder[1][0]["start"] - seconds)))


def test_one_lost_frame_is_bridged_and_reported_three_are_not(recording, folder):
    film, log, rest = recording
    n = during(recording, folder, 0.5)
    one = assemble.assemble(without(film, [n]), log, *rest)
    check(one, folder[1][0], START)
    assert any("1 frames without a (well-shaped) marker" in note for note in one.notes)
    assert "no picture of the marker for" in assemble.assemble(without(film, [n, n + 1, n + 2]), log, *rest).problem


def test_carriage_marker_with_gaps(recording, folder):
    """Its times must be those of the frames that show it; seen too rarely, the force takes over."""
    film, log, (cell, size, machine, s, i) = recording
    began, line = folder[1][0]["start"], s.lines[0]
    s = change(s, "camera", carriage_marker=3)
    t = assemble.light_fit(film, log, SMALL).at(0.5)
    # A made-up track: the carriage's true path, on the table.
    path = np.column_stack([0.02 + g.carriage(t - began, 0.1, 1.0)[0], np.full(len(t), line)])
    c, sn = np.cos(machine.angle), np.sin(machine.angle)
    xy = (settings.to_machine(path, "y") - machine.shift) @ np.array([[c, -sn], [sn, c]])
    for lost, way in ((slice(None, None, 7), "carriage"), (slice(5, None), "force")):
        pose = np.column_stack([xy, np.zeros(len(t))])
        pose[lost] = np.nan
        track = video.Track(pose, np.where(np.isfinite(pose[:, 0]), 0.5, np.nan), 0, 0)
        got = assemble.assemble(dataclasses.replace(film, tracks={**film.tracks, 3: track}), log, cell, size, machine, s, i)
        check(got, folder[1][0], 1e-3 if way == "carriage" else START)
        assert next(iter(got.starts)) == way
        assert any("not seen well enough" in n for n in got.notes) == (way == "force")


def test_a_push_that_does_not_start_touching(tmp_path):
    """A26: 0.02 mm short is harmless, 0.1 mm makes the answer fail."""
    gaps = (0.02e-3, 0.15e-3)
    s, true = pretend.make_folder(tmp_path / "gap", seed=5, size=SMALL, carriage=True, pushes=pretend.DEMO[:2], gaps=gaps)
    cell = newtons.load(s.path("force.json"))
    near, far = assemble.assemble_folder(s, cell)
    check(near, true[0], 1.5e-3)
    assert near.gap == pytest.approx(gaps[0], abs=0.04e-3) and any("may not have been touching" in n for n in near.notes)
    assert "did not start touching" in far.problem and far.gap == pytest.approx(gaps[1], abs=0.05e-3)
    # Without the marker the gap is unknown, but the missing force is seen.
    blind = settings.Settings(s.folder, {**s.raw, "camera": {k: v for k, v in s.raw["camera"].items() if "carriage" not in k}})
    assert all("only 0.0" in p.problem or "only -0.0" in p.problem for p in assemble.assemble_folder(blind, cell))


def change(s, section, **values):
    return settings.Settings(s.folder, {**s.raw, section: {**s.raw[section], **values}})


def test_unusable_recordings_say_why(recording, folder):
    film, log, (cell, size, machine, s, i) = recording

    def why(film=film, log=log, cell=cell, s=s):
        return assemble.assemble(film, log, cell, size, machine, s, i).problem
    edges, on = clock_sync.blink_times(7, np.random.default_rng(9))
    assert "do not match the force log" in why(log=dataclasses.replace(log, led_t=edges, led_on=on))
    dark = dataclasses.replace(film, brightness=np.column_stack([film.brightness[:, 0], np.full(len(film.stamps), 0.4)]))
    assert "light 2 does not blink" in why(dark)
    still = dataclasses.replace(film.tracks[7], pose=np.tile(film.tracks[7].pose[0], (len(film.stamps), 1)))
    assert "never moved" in why(dataclasses.replace(film, tracks={7: still}))
    assert "left the picture" in why(without(film, slice(during(recording, folder, 1.0), None))).replace("did it leave", "left")
    early = log.t < folder[1][0]["start"] + 1.0
    assert "does not cover" in why(log=dataclasses.replace(log, t=log.t[early], counts=log.counts[early]))
    hole = np.abs(log.t - folder[1][0]["start"] - 0.5) > 0.03
    assert "force readings in one frame" in why(log=dataclasses.replace(log, t=log.t[hole], counts=log.counts[hole]))
    assert "sign" in why(cell=dataclasses.replace(cell, per_count=-cell.per_count))
    assert "stand still longer" in why(s=change(s, "force", still_seconds=3.2))
    leaning = log.counts + np.rint(0.1 / cell.per_count * (log.t < 0.7)).astype(int)
    assert "not steady" in why(log=dataclasses.replace(log, counts=leaning))
    slower = [{**row, "speed": 0.09} for row in s.raw["pushes"]]
    assert "the carriage went 0." in why(s=settings.Settings(s.folder, {**s.raw, "pushes": slower}))
    assert "misses the box" in why(s=change(s, "push", box_at_mm=[80, 110]))


def test_missing_and_mixed_up_files(folder, tmp_path):
    s, _ = folder
    rows = [{**s.raw["pushes"][0], "video": "none.avi"}, {**s.raw["pushes"][0], "force": "push2.csv"}]
    got = assemble.assemble_folder(settings.Settings(s.folder, {**s.raw, "pushes": rows}), newtons.load(s.path("force.json")))
    assert "none.avi" in got[0].problem and "do not match the force log" in got[1].problem
