"""MIT Push: real planar pushes of steel shapes, read from the dataset's JSON files (C13).

Source: Yu, Bauza, Fazeli & Rodriguez, "More than a Million Ways to Be Pushed",
IROS 2016, arXiv 1604.04038; page https://web.mit.edu/mcube/push-dataset/.

Licence & terms: none stated, on the page, in the paper or in the authors'
code repositories (pnpush, pdproc: no licence file). Nothing forbids research
use; the page offers the data for download & asks to cite the paper. We use it
for evaluation only & commit none of it (files stay in the ignored `data/`).

What can be downloaded (checked 2026-12-20): the page's Dropbox links fail on
www.dropbox.com, but the single-file links (`/s/...`) still serve from
`dl.dropboxusercontent.com/s/<id>/<name>`. The folder links (`/sh/...`: the
four surfaces' full grids, the repeated pushes, the friction maps) do not.
So what we have is:

  * `rect1_json.zip` (639 MB zipped, 3.8 GB unzipped, 35,130 JSON files): the
    page's "validation dataset for modeling" [Bauza & Rodriguez, ICRA 2017]:
    object rect1 on plywood, 1 cm straight pushes at 20 mm/s, contact angles
    -1.5 to 1.5 rad in 0.1 steps x contact points 0 to 1 in 0.1 steps on side 0,
    100 repeats each (34,100 files), plus 1,030 pushes on sides 1 to 3;
  * `object_meshes.zip` (78 kB): STL meshes of the 11 shapes;
  * `unreliable_files.txt`: 19 files the authors flag as badly recorded.

One file = one push, three streams, NOT time-synchronised with each other:
`tip_pose` & `object_pose` rows are [time s, x m, y m, angle rad] in the robot
frame (pusher tip center; object center = the shape's geometric center),
`ft_wrench` rows are [time s, force x N, force y N, torque z N m]; about 250 Hz.

Facts from the paper used by C13 (Table III & Sections IV-V):
  * objects are water-jet-cut stainless steel, 13 mm thick, uniform (so the
    center of mass is the shape's centroid); rect1: 90 x 90 mm, 837 g,
    moment of inertia 1.13 g m^2;
  * pusher: steel rod, 9.5 mm diameter; pusher-object friction about 0.25
    ("traditional variable slope experiment");
  * object-surface dynamic friction (caged rect1 dragged at 20 mm/s), new ->
    after 100 scans: abs 0.15 -> 0.13, delrin 0.16 -> 0.12, plywood 0.28 ->
    0.24, pu 0.29 -> 0.28; spatial std abs 0.017, delrin 0.016, plywood 0.024,
    pu 0.064. When in that wear the validation pushes were recorded is not
    stated.

Caveats: one object & one surface only in what we could get; the pusher pose
comes from the robot (0.1 mm), the object pose from Vicon (stated below
0.5 mm & 0.5 degrees); a few angle jumps exist in the raw streams (the authors'
preprocessing unwraps them), which `load_push` also does.
"""

import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URLS = {
    "rect1_json.zip": "https://dl.dropboxusercontent.com/s/5h3dsjorbrpmjqh/rect1_json.zip",
    "object_meshes.zip": "https://dl.dropboxusercontent.com/s/em9nrmfbxt0pvwq/object_meshes.zip",
    "unreliable_files.txt": "https://dl.dropboxusercontent.com/s/buolrd3y9v3x31l/unreliable_files.txt",
}
RAW_DIR = Path("data/c13/mitpush_raw")

# Table III of the paper: mass kg, footprint m (rectangles only here), inertia kg m^2.
OBJECTS = {
    "rect1": {"mass": 0.837, "size": (0.090, 0.090), "inertia_z": 1.13e-3},
    "rect2": {"mass": 1.045, "size": (0.090, 0.1125), "inertia_z": 1.81e-3},
    "rect3": {"mass": 1.251, "size": (0.090, 0.135), "inertia_z": 2.74e-3},
}
THICKNESS = 0.013          # m, all objects
PUSHER_RADIUS = 0.00475    # m, 9.5 mm rod
PUSHER_FRICTION = 0.25     # pusher-object, variable-slope test
# Object-surface dynamic friction: (new, after 100 scans of wear), Section V.
SURFACE_FRICTION = {"abs": (0.15, 0.13), "delrin": (0.16, 0.12),
                    "plywood": (0.28, 0.24), "pu": (0.29, 0.28)}

NAME = re.compile(r"motion_surface=(?P<surface>\w+)_shape=(?P<shape>\w+)_a=(?P<a>[-\d.]+)"
                  r"_v=(?P<v>[-\d.]+)_i=(?P<i>[-\d.]+)_s=(?P<s>[-\d.]+)_t=(?P<t>[-\d.]+)"
                  r"(?:_rep=(?P<rep>\d+))?\.json$")


def parse_name(name):
    """File name -> {surface, shape, a (mm/s^2), v (mm/s), side, s (0..1), t (rad), rep}."""
    m = NAME.search(name)
    if m is None:
        raise ValueError(f"not a MIT Push file name: {name}")
    g = m.groupdict()
    return {"surface": g["surface"], "shape": g["shape"], "a": float(g["a"]), "v": float(g["v"]),
            "side": int(float(g["i"])), "s": float(g["s"]), "t": float(g["t"]),
            "rep": int(g["rep"]) if g["rep"] is not None else None}


def push_type(name):
    """The push's settings without the repeat number: repeats share it."""
    return re.sub(r"_rep=\d+", "", Path(name).name)


@dataclass(frozen=True)
class Push:
    """One push in the object's starting frame: the object starts at (0, 0, 0).

    tip [n, 3]: time s (0 = first tip sample), x m, y m of the pusher center.
    obj [m, 3+1]: time s, x m, y m, angle rad of the object (angle unwrapped).
    """

    name: str
    tip: np.ndarray
    obj: np.ndarray

    def travel(self):
        """Length of the pusher's path, m."""
        return float(np.linalg.norm(np.diff(self.tip[:, 1:3], axis=0), axis=1).sum())

    def object_at(self, times):
        """Object x, y, angle at the given times (linear interpolation), [len(times), 3]."""
        return np.stack([np.interp(times, self.obj[:, 0], self.obj[:, k]) for k in (1, 2, 3)],
                        axis=1)

    def final(self):
        """Object x, y, angle when the pusher stops (its last sample)."""
        return self.object_at([self.tip[-1, 0]])[0]


def _clean(rows):
    """Rows sorted by time with repeated timestamps dropped."""
    rows = np.asarray(rows, dtype=float)
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    keep = np.concatenate([[True], np.diff(rows[:, 0]) > 0])
    return rows[keep]


def load_push(record, name=""):
    """A parsed JSON file (dict with tip_pose & object_pose) -> Push in the object's start frame."""
    tip, obj = _clean(record["tip_pose"]), _clean(record["object_pose"])
    t0 = tip[0, 0]
    start = np.array([np.interp(t0, obj[:, 0], obj[:, k]) for k in (1, 2, 3)])
    c, s = math.cos(start[2]), math.sin(start[2])
    to_obj = np.array([[c, s], [-s, c]])  # robot frame -> object start frame

    def frame(xy):
        return (xy - start[:2]) @ to_obj.T

    angle = np.unwrap(obj[:, 3]) - start[2]
    return Push(name,
                np.column_stack([tip[:, 0] - t0, frame(tip[:, 1:3])]),
                np.column_stack([obj[:, 0] - t0, frame(obj[:, 1:3]), angle]))


def unreliable(raw_dir=RAW_DIR):
    """Names the authors flag as badly recorded (empty if the list was not downloaded)."""
    path = Path(raw_dir) / "unreliable_files.txt"
    if not path.exists():
        return set()
    return {Path(line.strip()).name for line in path.read_text().splitlines() if line.strip()}


class PushZip:
    """Reads pushes straight from `rect1_json.zip` (or any zip of MIT Push JSON files)."""

    def __init__(self, path=RAW_DIR / "rect1_json.zip"):
        self.zip = zipfile.ZipFile(path)
        self.by_name = {Path(n).name: n for n in self.zip.namelist() if n.endswith(".json")}

    def names(self):
        return sorted(self.by_name)

    def load(self, name):
        with self.zip.open(self.by_name[name]) as f:
            return load_push(json.load(f), name)
