"""Read the rig's videos: how bright each light is & where each marker is, frame by frame
(tracker item A24). Tested on synthetic video only (`rig/pretend.py`).

    uv run python -m rig.video sheet sheet.png              # the calibration sheet, to print
    uv run python -m rig.video marker 7 40 marker7.png      # marker 7, 40 mm wide
    uv run python -m rig.video calibrate lens/ table.png touches.csv camera.json --square 30

Frames of reference, all in meters:

    table     from the calibration sheet as it lay for `table.png`: x to its right, y to its
              top, z up from the table
    machine   the engraver's X & Y. Found by moving the rod's tip onto corners of that sheet
              & writing down X & Y (`touches.csv`)

A marker is placed on the plane at its own height, so that height must be right: seen from
0.6 m up, 1 mm of height is 0.17% of every distance. Assumed: that plane is level.

Why OpenCV (headless, no window system needed): lens calibration, markers & video files are
one package with ready-made builds for Linux, macOS & Windows. An AprilTag package would still
need a second one for video & a third for the lens.
"""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_4X4_50   # few, coarse markers: readable when small or blurred
SQUARES = (9, 6)                     # the sheet, across & down; 30 mm squares fit A4
MARKER_SHARE = 0.73                  # of a square
MIN_CORNERS = 12
MIN_VIEWS = 8
MAX_REPROJECTION = 1.0               # px
SIDE_ERROR, SHAPE_ERROR = 0.05, 0.03  # of the marker's side; 30 degrees of tipping shortens it 13%


# ---- the camera ------------------------------------------------------------------------

def sheet(square):
    return cv2.aruco.CharucoBoard(SQUARES, square, MARKER_SHARE * square,
                                  cv2.aruco.getPredefinedDictionary(DICTIONARY))


def corner_xy(ids, square):
    """The sheet's inner corners on the table. They are numbered from 0, from the sheet's
    top left, 8 to a row; OpenCV counts y downwards."""
    column, row = np.asarray(ids) % (SQUARES[0] - 1), np.asarray(ids) // (SQUARES[0] - 1)
    return np.stack([(column + 1) * square, (SQUARES[1] - 1 - row) * square], -1).astype(float)


@dataclass(frozen=True)
class Camera:
    matrix: np.ndarray       # [3, 3]
    distortion: np.ndarray   # [5]
    rotation: np.ndarray     # [3, 3] table to camera
    shift: np.ndarray        # [3] m
    size: tuple              # width, height, px
    error: float = 0.0       # px, rms over the views it was made from

    def on_plane(self, pixels, height):
        """Pixels [..., 2] -> x & y on the level plane `height` above the table."""
        pixels = np.asarray(pixels, dtype=float)
        flat = cv2.undistortPoints(pixels.reshape(-1, 1, 2), self.matrix, self.distortion).reshape(-1, 2)
        rays = np.column_stack([flat, np.ones(len(flat))]) @ self.rotation
        eye = -self.shift @ self.rotation
        xy = eye[:2] + rays[:, :2] * ((height - eye[2]) / rays[:, 2])[:, None]
        return xy.reshape(pixels.shape)

    def to_pixels(self, points):
        """Table points [..., 3] -> pixels."""
        points = np.asarray(points, dtype=float)
        out = cv2.projectPoints(points.reshape(-1, 1, 3), cv2.Rodrigues(self.rotation)[0], self.shift,
                                self.matrix, self.distortion)[0]
        return out.reshape(*points.shape[:-1], 2)


def _find_sheet(image, square):
    corners, ids, _, _ = cv2.aruco.CharucoDetector(sheet(square)).detectBoard(image)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    return corners.reshape(-1, 2).astype(np.float32), ids.ravel()


def calibrate_camera(views, table_view, square, thickness=0.0):
    """views: gray pictures of the sheet, tilted this way & that & filling every part of the
    picture; table_view: one of it flat on the table, camera where it will stay. `thickness`
    of the sheet, m. Returns (Camera, the numbers of the views that were used)."""
    size = table_view.shape[::-1]
    flat, seen, used = [], [], []
    for i, view in enumerate(views):
        if view.shape[::-1] != size:
            raise ValueError(f"view {i} is {view.shape[::-1]}, the table's picture {size}")
        found = _find_sheet(view, square)
        if found:
            xy = corner_xy(found[1], square)
            flat.append(np.column_stack([xy, np.zeros(len(xy))]).astype(np.float32).reshape(-1, 1, 3))
            seen.append(found[0].reshape(-1, 1, 2))
            used.append(i)
    if len(used) < MIN_VIEWS:
        raise ValueError(f"the sheet was found in only {len(used)} of {len(views)} pictures; {MIN_VIEWS} are needed")
    # The sixth-power term is left out: it bends the corners of the picture that no view reached.
    error, matrix, distortion, _, _ = cv2.calibrateCamera(flat, seen, size, None, None, flags=cv2.CALIB_FIX_K3)
    if error > MAX_REPROJECTION:
        raise ValueError(f"the lens fit misses by {error:.2f} px rms: blurred pictures, a bent sheet or a zoom that moved")
    found = _find_sheet(table_view, square)
    if found is None:
        raise ValueError("the sheet was not found in the table's picture")
    points = np.column_stack([corner_xy(found[1], square), np.full(len(found[1]), thickness)])
    ok, turn, shift = cv2.solvePnP(points, found[0].astype(float), matrix, distortion)
    if not ok:
        raise ValueError("the camera's place over the table could not be found")
    return Camera(matrix, distortion.ravel()[:5], cv2.Rodrigues(turn)[0], shift.ravel(), size, float(error)), used


@dataclass(frozen=True)
class Machine:
    """Table to machine: a turn & a shift, no stretch."""
    angle: float          # rad
    shift: np.ndarray     # [2] m
    error: float = 0.0    # m, rms distance left over
    stretch: float = 1.0  # machine distances over table distances: 1 if both are right

    def __call__(self, xy):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.asarray(xy) @ np.array([[c, s], [-s, c]]) + self.shift


def fit_machine(table, machine):
    """From the same points [n, 2] in both frames, at least 3 & far apart."""
    table, machine = np.asarray(table, dtype=float), np.asarray(machine, dtype=float)
    if len(table) < 3:
        raise ValueError("touch at least 3 corners of the sheet")
    a, b = table - table.mean(0), machine - machine.mean(0)
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    turn = np.vdot(za, zb)
    here = Machine(float(np.angle(turn)), np.zeros(2))
    shift = machine.mean(0) - here(table.mean(0))
    error = np.sqrt(np.mean(np.sum((here(table) + shift - machine) ** 2, 1)))
    stretch = float(abs(turn) / np.vdot(za, za).real)
    if abs(stretch - 1) > 0.02 or error > 0.002:
        raise ValueError(f"the touched points do not match the sheet: {1e3 * error:.1f} mm off, distances {stretch:.3f} times "
                         "the sheet's. Wrong corner, wrong square size, or X & Y swapped or mirrored")
    return Machine(here.angle, shift, float(error), stretch)


def save_calibration(path, camera, machine):
    Path(path).write_text(json.dumps({
        "camera": {k: np.asarray(v).tolist() for k, v in vars(camera).items()},
        "machine": {k: np.asarray(v).tolist() for k, v in vars(machine).items()}}, indent=1))


def load_calibration(path):
    d = json.loads(Path(path).read_text())
    c, m = d["camera"], d["machine"]
    return (Camera(*(np.array(c[k]) for k in ("matrix", "distortion", "rotation", "shift")), tuple(c["size"]), c["error"]),
            Machine(m["angle"], np.array(m["shift"]), m["error"], m["stretch"]))


# ---- reading a video -------------------------------------------------------------------

@dataclass(frozen=True)
class Marker:
    id: int
    side: float      # m, the black square's
    height: float    # m above the table


@dataclass(frozen=True)
class Track:
    """One marker. Rows are the video's frames; a frame without it holds NaN."""
    pose: np.ndarray     # [n, 3] table x, y (m) & angle (rad, unwrapped) of the marker's center
    row: np.ndarray      # [n] its center's height in the picture, 0 = top, 1 = bottom
    missing: int         # frames where it was not found
    odd: int             # frames where it was found with the wrong size or shape, also NaN

    @property
    def found(self):
        return np.isfinite(self.pose[:, 0])


@dataclass(frozen=True)
class Film:
    stamps: np.ndarray       # [n] s, on the camera's or computer's clock
    brightness: np.ndarray   # [n, lights], 0 to 1
    tracks: dict             # marker id -> Track
    light_places: tuple      # [lights] x, y, px
    even_stamps: bool        # the time stamps are exactly even, so they may be made up


def times_file(path):
    return Path(path).with_suffix(".times.csv")


def frames_of(path):
    """Yields (time in s, gray picture). Times are from `<name>.times.csv` beside the video,
    one a line, if there is one, else the video file's own."""
    if not Path(path).exists():
        raise FileNotFoundError(path)
    side = times_file(path)
    times = np.loadtxt(side, ndmin=1) if side.exists() else None
    video = cv2.VideoCapture(str(path))
    try:
        n = 0
        while True:
            got, picture = video.read()
            if not got:
                break
            if times is not None and n >= len(times):
                raise ValueError(f"{side.name} has {len(times)} times but the video has more frames")
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000 if times is None else times[n]
            yield t, picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            n += 1
    finally:
        video.release()
    if n == 0:
        raise ValueError(f"no frames could be read from {path}")
    if times is not None and n != len(times):
        raise ValueError(f"{side.name} has {len(times)} times but the video {n} frames")


def _detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), p)


def _find(detector, gray, near):
    """{id: corners [4, 2]}, looking only around `near` (x0, y0, x1, y1) if given."""
    x0, y0, x1, y1 = near or (0, 0, gray.shape[1], gray.shape[0])
    corners, ids, _ = detector.detectMarkers(gray[y0:y1, x0:x1])
    return {} if ids is None else {int(i): c.reshape(4, 2) + (x0, y0) for i, c in zip(ids.ravel(), corners)}


def _around(corners, shape):
    low, high = corners.min(0), corners.max(0)
    pad = 0.6 * (high - low).max() + 10
    x0, y0 = np.maximum(low - pad, 0).astype(int)
    x1, y1 = np.minimum(high + pad + 1, (shape[1], shape[0])).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def place_marker(corners, marker, camera):
    """(x, y, angle) on the table from the marker's 4 corners in the picture, or None if they do
    not form a level square of the right size. Its angle is 0 when its top points to table y."""
    xy = camera.on_plane(corners, marker.height)
    want = marker.side / 2 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])   # from the top left, clockwise
    center = xy.mean(0)
    z, w = (xy - center) @ (1, 1j), want @ (1, 1j)
    turn = np.vdot(w, z) / np.vdot(w, w)
    left = np.abs(z - turn * w)
    if abs(abs(turn) - 1) > SIDE_ERROR or left.max() > SHAPE_ERROR * marker.side:
        return None
    return np.array([*center, np.angle(turn)])


def read(path, camera, markers, lights):
    """One pass over a video. lights: [(x, y, radius)] in pixels."""
    detector = _detector()
    stamps, bright = [], []
    poses = {m.id: [] for m in markers}
    rows = {m.id: [] for m in markers}
    odd, near = {m.id: 0 for m in markers}, {m.id: None for m in markers}
    masks = None
    for t, gray in frames_of(path):
        if gray.shape[::-1] != tuple(camera.size):
            raise ValueError(f"{path} is {gray.shape[::-1]} pixels, but the camera was calibrated at {tuple(camera.size)}")
        if masks is None:
            v, u = np.mgrid[:gray.shape[0], :gray.shape[1]]
            masks = [np.nonzero((u - x) ** 2 + (v - y) ** 2 <= r ** 2) for x, y, r in lights]
            if any(len(m[0]) == 0 for m in masks):
                raise ValueError("a light lies outside the picture")
        stamps.append(t)
        bright.append([gray[m].mean() / 255 for m in masks])
        whole = None
        for m in markers:
            corners = _find(detector, gray, near[m.id]).get(m.id) if near[m.id] else None
            if corners is None:   # lost, or not seen yet: look everywhere, once a frame
                whole = _find(detector, gray, None) if whole is None else whole
                corners = whole.get(m.id)
            near[m.id] = None if corners is None else _around(corners, gray.shape)
            pose = None if corners is None else place_marker(corners, m, camera)
            odd[m.id] += corners is not None and pose is None
            poses[m.id].append(np.full(3, np.nan) if pose is None else pose)
            rows[m.id].append(np.nan if pose is None else corners[:, 1].mean() / gray.shape[0])
    stamps = np.array(stamps)
    if (np.diff(stamps) <= 0).any():
        raise ValueError(f"the time stamps of {path} do not increase")
    tracks = {}
    for m in markers:
        pose = np.array(poses[m.id])
        ok = np.isfinite(pose[:, 2])
        pose[ok, 2] = np.unwrap(pose[ok, 2])
        tracks[m.id] = Track(pose, np.array(rows[m.id]), int((~ok).sum()) - odd[m.id], odd[m.id])
    gaps = np.diff(stamps)
    return Film(stamps, np.array(bright).reshape(len(stamps), len(lights)), tracks,
                tuple((x, y) for x, y, _ in lights), bool(len(gaps) > 2 and np.ptp(gaps) < 1e-4))


# ---- command line ----------------------------------------------------------------------

def gray_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"{path} is not a picture")
    return image


def read_touches(path, square):
    """Lines `corner number, machine X mm, machine Y mm`; # starts a comment."""
    with open(path, newline="") as f:
        rows = [[float(v) for v in r] for r in csv.reader(f) if r and not r[0].lstrip().startswith("#")]
    rows = np.array(rows)
    return corner_xy(rows[:, 0].astype(int), square), rows[:, 1:3] / 1000


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("out")
    m = sub.add_parser("marker")
    m.add_argument("id", type=int)
    m.add_argument("mm", type=float)
    m.add_argument("out")
    c = sub.add_parser("calibrate")
    c.add_argument("views", help="folder of pictures of the sheet")
    c.add_argument("table", help="picture of the sheet flat on the table")
    c.add_argument("touches", help="lines: corner number, machine X mm, machine Y mm")
    c.add_argument("out")
    c.add_argument("--square", type=float, required=True, help="mm, measured on the print")
    c.add_argument("--thickness", type=float, default=0.1, help="mm, of the sheet")
    a = p.parse_args()
    per_inch = 300
    if a.step == "sheet":
        px = round(30 / 25.4 * per_inch)
        from PIL import Image   # it writes the print size into the file; OpenCV does not
        Image.fromarray(sheet(0.03).generateImage((px * SQUARES[0], px * SQUARES[1]))).save(a.out, dpi=(per_inch, per_inch))
        print(f"{a.out}: print at 100% (30 mm squares), then measure a square")
    elif a.step == "marker":
        from PIL import Image
        px = round(a.mm / 25.4 * per_inch)
        black = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICTIONARY), a.id, px)
        Image.fromarray(np.pad(black, px // 5, constant_values=255)).save(a.out, dpi=(per_inch, per_inch))
        print(f"{a.out}: print at 100%, keep the white edge, then measure the black square")
    else:
        square = a.square / 1000
        views = [gray_image(f) for f in sorted(Path(a.views).iterdir())]
        camera, used = calibrate_camera(views, gray_image(a.table), square, a.thickness / 1000)
        machine = fit_machine(*read_touches(a.touches, square))
        save_calibration(a.out, camera, machine)
        print(f"lens: {len(used)} of {len(views)} pictures used, {camera.error:.2f} px rms\n"
              f"machine: {1e3 * machine.error:.2f} mm rms, distances {machine.stretch:.4f} times the sheet's")


if __name__ == "__main__":
    main()
