"""The one settings file, `rig.toml`, that sits in a folder of recordings (tracker item A24).

The same file plans the pushes (`rig.pushes`) & reads them back (`rig.answers`), so the two cannot
disagree. `EXAMPLE` below explains every entry; `uv run python -m rig.settings` prints it.
Names carry their unit where it is not SI.
"""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import gantry as g

EXAMPLE = """\
[box]
size_mm = [100, 100, 50]      # along x & y at yaw 0, & height with the pads
marker = 7                    # its number
marker_mm = 40.0              # the black square's side, measured on the print
marker_at_mm = [0, 0]         # its center from the box's center, in the box's own x & y
marker_turn_deg = 0           # how far it is turned on the box, counterclockwise

[rig]
stiffness = 5000              # N/m, measured: carriage to rod tip, along the push
pusher_friction = 0.3         # measured: rod against box
force_delay_ms = 0.0          # from `rig.answers delay`
axis = "x"                    # the engraver's axis that pushes; its + direction is "forward"
area_mm = [315, 300]          # working area, X & Y
top_speed = 0.2               # m/s

[camera]
calibration = "camera.json"
lights = [[640, 40, 6], [640, 680, 6]]   # pixels: x, y, radius; a disc inside each light
# A second marker, moving with the carriage: a better start time, & the only way to measure a gap
# between rod & box at the start. Without one, delete these three lines.
carriage_marker = 3
carriage_marker_mm = 30.0
carriage_marker_height_mm = 60.0   # above the table, measured

[force]
calibration = "force.json"
still_seconds = 1.5           # each recording begins with the rod touching nothing for this long

[push]
accel = 1.0                   # m/s^2, the same for all; `rig.pushes` sets the engraver to it
box_at_mm = [130, 150]        # machine X & Y where the box's center is put before each push

[[pushes]]                    # one block per push, 5 in all
video = "push1.avi"           # & push1.times.csv, if the camera program writes time stamps
force = "push1.csv"
speed = 0.1                   # m/s
offset_mm = 5                 # the rod's line, to the left of the box's center seen along the push
yaw_deg = 10                  # the box's start angle, counterclockwise

# Only for `rig.answers delay`: a weight with a marker, bolted to the rod & run back & forth.
# [shake]
# marker = 4
# marker_mm = 30.0
# marker_height_mm = 40.0
# [[shakes]]
# video = "shake1.avi"
# force = "shake1.csv"
# hz = 1.5
"""


@dataclass(frozen=True)
class Settings:
    folder: Path
    raw: dict

    def __post_init__(self):
        for name in ("box", "push"):
            if name not in self.raw:
                raise ValueError(f"the settings file has no [{name}]")
        if not self.raw.get("pushes") and not self.raw.get("shakes"):
            raise ValueError("the settings file has neither [[pushes]] nor [[shakes]]")
        size = self.size
        if size.shape != (3,) or (size <= 0).any() or size.max() > 0.5:
            raise ValueError("size_mm must be three lengths in mm")
        if self.axis not in ("x", "y"):
            raise ValueError('axis must be "x" or "y"')
        if self.accel <= 0 or any(p["speed"] <= 0 for p in self.raw.get("pushes", [])):
            raise ValueError("accel & speed must be above 0")

    def get(self, section, name, default=None):
        value = self.raw.get(section, {}).get(name, default)
        if value is None:
            raise ValueError(f"the settings file needs {name} in [{section}]")
        return value

    def path(self, name):
        return self.folder / name

    @property
    def size(self):
        return np.array(self.get("box", "size_mm"), dtype=float) / 1000

    @property
    def axis(self):
        return self.get("rig", "axis", "x")

    @property
    def accel(self):
        return float(self.get("push", "accel"))

    @property
    def box_at(self):
        """The box's center in the push frame, m."""
        return to_push(np.array(self.get("push", "box_at_mm"), dtype=float) / 1000, self.axis)

    @property
    def pushes(self):
        """As planned. Where the box really lay is measured by the camera."""
        rows = self.raw.get("pushes", [])
        return g.Pushes(np.array([float(r["speed"]) for r in rows]),
                        np.array([r["offset_mm"] / 1000 for r in rows]),
                        np.radians([float(r["yaw_deg"]) for r in rows]), self.accel)

    @property
    def lines(self):
        """[k] m, each push's rod line: its sideways place in the push frame."""
        return self.box_at[1] + self.pushes.offset

    def outside_training(self):
        """What lies outside the editors' training ranges (A22), in words."""
        p, out = self.pushes, []

        def look(name, values, low, high):
            if np.min(values) < low - 1e-9 or np.max(values) > high + 1e-9:
                out.append(f"{name} outside {low:g} to {high:g}")
        look("box side (m)", self.size[:2], *ae.SIDES)
        look("box height (m)", self.size[2], *ae.HEIGHT)
        look("speed (m/s)", p.speed, *ae.SPEED)
        look("acceleration (m/s^2)", p.accel, *ae.ACCEL)
        look("offset (share of the side)", np.abs(p.offset) / self.size[1], 0, ae.OFFSET_SHARE)
        look("yaw (degrees)", np.abs(np.degrees(p.yaw)), 0, math.degrees(ae.YAW))
        return out


def to_push(xy, axis):
    """Machine X & Y -> the push frame of `payoff/gantry.py`: x forward along the push, y to its left."""
    xy = np.asarray(xy, dtype=float)
    return xy if axis == "x" else np.stack([xy[..., 1], -xy[..., 0]], -1)


def to_machine(uv, axis):
    uv = np.asarray(uv, dtype=float)
    return uv if axis == "x" else np.stack([-uv[..., 1], uv[..., 0]], -1)


def load(path):
    """path: the file, or the folder holding `rig.toml`."""
    path = Path(path)
    path = path / "rig.toml" if path.is_dir() else path
    return Settings(path.parent, tomllib.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(EXAMPLE, end="")
