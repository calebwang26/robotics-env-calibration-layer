"""Reading the rig's videos (A24). All pictures are synthetic (`rig/pretend.py`)."""

import math

import numpy as np
import pytest

from rig import pretend as p
from rig import video as v

SIZE = (960, 540)


@pytest.fixture(scope="module")
def world():
    return p.make_world(SIZE)


def test_pixels_and_table_agree_through_the_bent_lens(world):
    rng = np.random.default_rng(0)
    xy = rng.uniform((-0.02, -0.03), (0.28, 0.24), (200, 2))
    for height in (0.0, 0.05):
        px = world.camera.to_pixels(np.column_stack([xy, np.full(200, height)]))
        assert np.abs(world.camera.on_plane(px, height) - xy).max() < 2e-5


def test_camera_is_calibrated_from_pictures_of_the_sheet(world):
    views, table = p.calibration_pictures(world, np.random.default_rng(1))
    blank = np.full_like(table, 120)
    camera, used = v.calibrate_camera([*views, blank], table, p.SQUARE)
    assert len(views) not in used and len(used) >= 10 and camera.error < 0.3
    xy = np.random.default_rng(2).uniform((0.0, 0.0), (0.27, 0.18), (100, 2))
    for height in (0.0, 0.05):   # 0.05: above anything the calibration saw
        px = world.camera.to_pixels(np.column_stack([xy, np.full(100, height)]))
        assert np.abs(camera.on_plane(px, height) - xy).max() < 5e-4
    with pytest.raises(ValueError, match="only 3 of 4"):
        v.calibrate_camera([*views[:3], blank], table, p.SQUARE)
    with pytest.raises(ValueError, match="table's picture"):
        v.calibrate_camera(views, blank, p.SQUARE)


def test_machine_frame(tmp_path):
    true = v.Machine(math.radians(4), np.array([0.03, 0.05]))
    xy = v.corner_xy([0, 7, 32, 39], 0.03)
    assert xy.tolist() == pytest.approx(np.array([[0.03, 0.15], [0.24, 0.15], [0.03, 0.03], [0.24, 0.03]]))
    got = v.fit_machine(xy, true(xy))
    assert got.angle == pytest.approx(true.angle) and got.shift == pytest.approx(true.shift) and got.error < 1e-12
    for wrong in (true(xy)[:, ::-1], 1.05 * true(xy), true(xy)[[1, 0, 2, 3]]):   # swapped, wrong size, mixed up
        with pytest.raises(ValueError, match="do not match"):
            v.fit_machine(xy, wrong)
    with pytest.raises(ValueError, match="at least 3"):
        v.fit_machine(xy[:2], xy[:2])


def test_calibration_file_round_trip(world, tmp_path):
    v.save_calibration(tmp_path / "c.json", world.camera, world.machine)
    camera, machine = v.load_calibration(tmp_path / "c.json")
    for a, b in ((camera, world.camera), (machine, world.machine)):
        assert all(np.array_equal(x, y) for x, y in zip(vars(a).values(), vars(b).values()))


def test_marker_pose_and_refusals(world):
    m = v.Marker(7, 0.04, 0.05)
    x, y, a = 0.12, 0.09, 0.4
    c, s = math.cos(a), math.sin(a)
    square = 0.02 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) @ np.array([[c, s], [-s, c]]) + (x, y)
    px = world.camera.to_pixels(np.column_stack([square, np.full(4, 0.05)]))
    assert v.place_marker(px, m, world.camera) == pytest.approx([x, y, a], abs=1e-4)
    assert v.place_marker(px, v.Marker(7, 0.044, 0.05), world.camera) is None      # wrong size told
    lean = math.radians(25)
    tipped = np.column_stack([x + math.cos(lean) * (square[:, 0] - x), square[:, 1], 0.05 + math.sin(lean) * (square[:, 0] - x)])
    assert v.place_marker(world.camera.to_pixels(tipped), m, world.camera) is None


@pytest.fixture(scope="module")
def clip(world, tmp_path_factory):
    """2 s: a marker sliding & turning; hidden in frames 20 & 21."""
    path = tmp_path_factory.mktemp("clip") / "clip.avi"

    def pose(t):
        return np.column_stack([0.05 + 0.08 * t, 0.10 + 0 * t, 3.0 + 0.3 * t])   # turns past 180 degrees
    edges, on = p.clock_sync.blink_times(3, np.random.default_rng(3))
    mid = p.film(path, world, [(7, 0.04, 0.05, pose)], edges, on, 2.2, np.random.default_rng(4), hide=(20, 21))
    return path, pose, mid, p.clock_sync.lit_share(mid, 0.008, edges, on)


def test_reads_poses_lights_and_reports_missing_markers(world, clip):
    path, pose, mid, share = clip
    film = v.read(path, world.camera, [v.Marker(7, 0.04, 0.05), v.Marker(9, 0.04, 0.05)], p.lights_of(SIZE))
    track = film.tracks[7]
    assert len(film.stamps) == len(mid) and not film.even_stamps
    assert track.missing == 2 and track.odd == 0 and (~track.found).sum() == 2
    ok = track.found
    true = pose(mid + world.faults.readout * track.row)[ok]
    off = np.abs(track.pose[ok] - true)
    assert off[:, :2].max() < 5e-4 and off[:, 2].max() < math.radians(1)
    assert film.tracks[9].missing == len(mid)
    clear = np.abs(share - 0.5) > 0.49
    assert ((film.brightness[clear, 0] > 0.5) == (share[clear] > 0.5)).mean() > 0.9


def test_time_stamps_and_wrong_files(world, clip, tmp_path):
    path = tmp_path / "clip.avi"
    path.write_bytes(clip[0].read_bytes())
    film = v.read(path, world.camera, [], [])
    assert film.even_stamps                             # the file's own: made up, & flagged
    assert np.diff(film.stamps) == pytest.approx(1 / 30, abs=1e-3)
    n = len(film.stamps)
    for lines in (n - 1, n + 1):
        np.savetxt(v.times_file(path), np.arange(lines))
        with pytest.raises(ValueError, match="times but the video"):
            v.read(path, world.camera, [], [])
    np.savetxt(v.times_file(path), np.zeros(n))
    with pytest.raises(ValueError, match="do not increase"):
        v.read(path, world.camera, [], [])
    with pytest.raises(ValueError, match="calibrated at"):
        v.read(path, p.make_world((640, 360)).camera, [], [])
    with pytest.raises(ValueError, match="outside the picture"):
        v.read(path, world.camera, [], [(5000, 5, 3)])
    with pytest.raises(FileNotFoundError):
        v.read(tmp_path / "none.avi", world.camera, [], [])
    (tmp_path / "bad.avi").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="no frames"):
        v.read(tmp_path / "bad.avi", world.camera, [], [])


def test_command_line_from_sheet_to_calibration(world, tmp_path, monkeypatch, capsys):
    from PIL import Image

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["video", *map(str, argv)])
        v.main()
    run("sheet", tmp_path / "sheet.png")
    run("marker", 7, 40, tmp_path / "marker.png")
    with Image.open(tmp_path / "sheet.png") as sheet, Image.open(tmp_path / "marker.png") as marker:
        assert sheet.width / sheet.info["dpi"][0] * 25.4 == pytest.approx(270, abs=1)     # mm on paper
        assert marker.width / marker.info["dpi"][0] * 25.4 == pytest.approx(56, abs=0.5)
    assert list(v._find(v._detector(), np.pad(v.gray_image(tmp_path / "marker.png"), 50, constant_values=255), None)) == [7]
    views, table = p.calibration_pictures(world, np.random.default_rng(5))
    (tmp_path / "lens").mkdir()
    for i, view in enumerate(views):
        Image.fromarray(view).save(tmp_path / "lens" / f"{i:02}.png")
    Image.fromarray(table).save(tmp_path / "table.png")
    (tmp_path / "touches.csv").write_text("# corner, X mm, Y mm\n" + "".join(
        f"{c}, {1000 * x:.3f}, {1000 * y:.3f}\n" for c, (x, y) in zip((0, 7, 32), world.machine(v.corner_xy([0, 7, 32], 0.03)))))
    run("calibrate", tmp_path / "lens", tmp_path / "table.png", tmp_path / "touches.csv", tmp_path / "camera.json",
        "--square", 30, "--thickness", 0)
    assert "12 of 12 pictures used" in capsys.readouterr().out
    camera, machine = v.load_calibration(tmp_path / "camera.json")
    assert machine.angle == pytest.approx(world.machine.angle, abs=1e-4)
    px = world.camera.to_pixels([[0.1, 0.1, 0.05]])
    assert camera.on_plane(px, 0.05)[0] == pytest.approx([0.1, 0.1], abs=5e-4)
