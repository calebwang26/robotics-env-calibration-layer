"""Scene description: a table & the objects standing on it (tracker item C2).

This is the "what is where" half of a scene, with no simulator in it. Each
object carries an `ObjectEstimate` (see estimates/README.md) saying what we
believe about its mass, friction & center of mass. `scenes.builder` turns a
description into a MuJoCo model.

Keeping the layout separate from the physics numbers is what lets the payoff
experiment (C3) build the same layout three times with three sets of numbers.

Limits of this version, on purpose:
    - every object is a box (no cylinders, no meshes)
    - every object starts flat on the table, turned only about the vertical axis
    - the table is one flat rectangular slab
    - objects may touch but must not overlap where they are placed

Only the standard library & `estimates.format` are used here, so a script can
read & write scene files without loading MuJoCo.
"""

import json
import math
import os
import re
from dataclasses import dataclass, field

from estimates.format import EstimateError, ObjectEstimate
from estimates.format import from_dict as estimate_from_dict
from estimates.format import load as load_estimate
from estimates.format import save as save_estimate
from estimates.format import to_dict as estimate_to_dict

# Written into every scene file; `scene_from_dict` refuses versions it does not
# know, the same way the estimate format does.
SCENE_VERSION = 1

# Names the builder uses for its own MuJoCo elements, so no object may take them.
RESERVED_IDS = ("world", "table", "floor")

# Ids become MuJoCo names & file names, so keep them to plain characters.
_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


class SceneError(ValueError):
    """A scene description is malformed. The message says which part & why."""


def _number(value, what):
    """Return value as a float, or fail if it isn't a real, finite number."""
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneError(f"{what} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise SceneError(f"{what} must be finite, got {value!r}")
    return float(value)


def _numbers(value, n, what, positive=False):
    """Return value as a tuple of n floats (all > 0 if `positive`)."""
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise SceneError(f"{what} must be {n} numbers, got {value!r}")
    out = tuple(_number(v, f"{what} entry") for v in value)
    if positive and min(out) <= 0:
        raise SceneError(f"{what} entries must be > 0, got {list(out)}")
    return out


@dataclass(frozen=True)
class TableSpec:
    """The table: a flat slab whose top surface is at height z = 0.

    size_m  (x, y) extent of the table top in meters, centered on the origin.

    The table has no friction value of its own: in the estimate format an
    object's `friction` already means "this object against the table".
    """

    size_m: tuple[float, float] = (1.2, 0.8)

    def __post_init__(self):
        # frozen=True blocks normal assignment, hence object.__setattr__.
        object.__setattr__(self, "size_m", _numbers(self.size_m, 2, "table size_m", positive=True))


@dataclass(frozen=True)
class SceneObject:
    """One box-shaped object standing on the table.

    id        name of this object in the scene. It becomes the name of the
              MuJoCo body, so `model.body("mug")` finds it. It is separate from
              the estimate's id because two objects in a scene may be the same
              product & share one estimate.
    estimate  what we believe about its physics (mass, friction, com_x, com_y)
    pos_m     (x, y) of the box's geometric center on the table, in meters
    yaw_rad   rotation about the vertical axis, in radians
    size_m    (x, y, z) full edge lengths of the box in meters. If left out,
              the estimate's measured `dimensions_m` is used.

    The box's height above the table is not stored: it always rests on the
    surface, so its center sits at z = size_z / 2.
    """

    id: str
    estimate: ObjectEstimate
    pos_m: tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0
    size_m: tuple[float, float, float] | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not _ID_PATTERN.fullmatch(self.id):
            raise SceneError(
                f"object id must be text made of letters, digits, '_', '-' or '.', got {self.id!r}")
        if self.id in RESERVED_IDS:
            raise SceneError(f"object id {self.id!r} is reserved; pick another name")
        where = f"object {self.id!r}"
        if not isinstance(self.estimate, ObjectEstimate):
            raise SceneError(f"{where}: estimate must be an ObjectEstimate")
        object.__setattr__(self, "pos_m", _numbers(self.pos_m, 2, f"{where}: pos_m"))
        object.__setattr__(self, "yaw_rad", _number(self.yaw_rad, f"{where}: yaw_rad"))
        size = self.size_m if self.size_m is not None else self.estimate.dimensions_m
        if size is None:
            raise SceneError(
                f"{where}: no size. Give size_m, or use an estimate that has dimensions_m")
        object.__setattr__(self, "size_m", _numbers(size, 3, f"{where}: size_m", positive=True))


def _corners(obj):
    """The four corners of an object's footprint on the table, as (x, y)."""
    c, s = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
    hx, hy = obj.size_m[0] / 2, obj.size_m[1] / 2
    return [(obj.pos_m[0] + c * dx - s * dy, obj.pos_m[1] + s * dx + c * dy)
            for dx, dy in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]


def footprints_overlap(a, b, tolerance=1e-9):
    """True if two objects' footprints (turned rectangles) overlap.

    Uses the separating-axis test: two rectangles are apart exactly when,
    looking along one of their edge directions, their shadows on that line do
    not overlap. So check the 4 edge directions; if none separates them, they
    overlap. Touching edges (overlap below `tolerance` meters) do not count.
    Every object stands on the table, so heights never matter.
    """
    ca, cb = _corners(a), _corners(b)
    for obj in (a, b):
        c, s = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
        for axis in ((c, s), (-s, c)):  # the rectangle's two edge directions
            pa = [x * axis[0] + y * axis[1] for x, y in ca]
            pb = [x * axis[0] + y * axis[1] for x, y in cb]
            if min(max(pa), max(pb)) - max(min(pa), min(pb)) <= tolerance:
                return False  # a gap along this direction: they are apart
    return True


@dataclass(frozen=True)
class SceneDescription:
    """A whole scene: one table & a list of objects on it."""

    objects: tuple[SceneObject, ...]
    table: TableSpec = field(default_factory=TableSpec)

    def __post_init__(self):
        if not isinstance(self.table, TableSpec):
            raise SceneError("table must be a TableSpec")
        if not isinstance(self.objects, (list, tuple)):
            raise SceneError("objects must be a list of SceneObject")
        objects = tuple(self.objects)
        if not objects:
            raise SceneError("a scene needs at least one object")
        seen = set()
        for obj in objects:
            if not isinstance(obj, SceneObject):
                raise SceneError("objects must be a list of SceneObject")
            if obj.id in seen:
                raise SceneError(f"object id {obj.id!r} is used twice; ids must be unique")
            seen.add(obj.id)
            # The center must be over the table, or the object starts in mid-air.
            for axis, p, extent in zip("xy", obj.pos_m, self.table.size_m):
                if abs(p) > extent / 2:
                    raise SceneError(
                        f"object {obj.id!r}: pos_m {axis} = {p} is off the table "
                        f"(table spans +-{extent / 2} m)")
        # Two boxes may touch but not occupy the same space: the simulator
        # would shove overlapping boxes apart violently on the first step.
        for i, a in enumerate(objects):
            for b in objects[i + 1:]:
                if footprints_overlap(a, b):
                    raise SceneError(
                        f"objects {a.id!r} & {b.id!r} overlap; move them apart")
        object.__setattr__(self, "objects", objects)

    @property
    def ids(self):
        """Object ids in scene order."""
        return [obj.id for obj in self.objects]

    def object(self, object_id):
        """Look one object up by id."""
        for obj in self.objects:
            if obj.id == object_id:
                return obj
        raise SceneError(f"no object {object_id!r} in the scene; have: {', '.join(self.ids)}")


# ---------------------------------------------------------------------------
# JSON. A scene file either EMBEDS each object's estimate (key "estimate", the
# same dict an estimate file holds) or REFERENCES an estimate file (key
# "estimate_file", a path relative to the scene file). Embedding gives one
# self-contained file; referencing lets Part B's files be used as they are.
# ---------------------------------------------------------------------------

_SCENE_KEYS = {"version", "table", "objects"}
_TABLE_KEYS = {"size_m"}
_OBJECT_KEYS = {"id", "size_m", "pos_m", "yaw_rad", "estimate", "estimate_file"}


def _object_to_dict(obj):
    """The layout part of one object (everything but its estimate)."""
    return {"id": obj.id, "size_m": list(obj.size_m), "pos_m": list(obj.pos_m),
            "yaw_rad": obj.yaw_rad}


def scene_to_dict(scene):
    """SceneDescription -> plain dict that json can write, estimates embedded."""
    return {
        "version": SCENE_VERSION,
        "table": {"size_m": list(scene.table.size_m)},
        "objects": [{**_object_to_dict(obj), "estimate": estimate_to_dict(obj.estimate)}
                    for obj in scene.objects],
    }


def scene_from_dict(d, base_dir=None):
    """Plain dict (as read from JSON) -> SceneDescription. Raises SceneError.

    base_dir is the folder that "estimate_file" paths are relative to. It is
    only needed when the dict references files; `load_scene` passes it in.
    """
    if not isinstance(d, dict):
        raise SceneError(f"a scene must be a JSON object, got {type(d).__name__}")
    version = d.get("version")
    if isinstance(version, bool) or version != SCENE_VERSION:
        raise SceneError(f"unsupported scene version {version!r}; this code reads {SCENE_VERSION}")
    # Unknown keys are refused, not ignored, so a typo fails loudly.
    extra = set(d) - _SCENE_KEYS
    if extra:
        raise SceneError(f"unknown field(s): {', '.join(sorted(extra))}")

    table_d = d.get("table", {})
    if not isinstance(table_d, dict) or set(table_d) - _TABLE_KEYS:
        raise SceneError(f"table must be a JSON object with only: {', '.join(_TABLE_KEYS)}")
    table = TableSpec(**table_d)

    if not isinstance(d.get("objects"), list):
        raise SceneError("missing 'objects' (a list)")
    objects = []
    for i, o in enumerate(d["objects"]):
        where = f"objects[{i}]"
        if not isinstance(o, dict):
            raise SceneError(f"{where} must be a JSON object")
        extra = set(o) - _OBJECT_KEYS
        if extra:
            raise SceneError(f"{where}: unknown field(s): {', '.join(sorted(extra))}")
        if "id" not in o:
            raise SceneError(f"{where}: missing 'id'")
        if ("estimate" in o) == ("estimate_file" in o):
            raise SceneError(f"{where}: give exactly one of 'estimate' or 'estimate_file'")
        try:
            if "estimate" in o:
                estimate = estimate_from_dict(o["estimate"])
            else:
                if not isinstance(o["estimate_file"], str):
                    raise SceneError(f"{where}: estimate_file must be a path")
                if base_dir is None:
                    raise SceneError(
                        f"{where}: estimate_file needs a base_dir to be relative to")
                estimate = load_estimate(os.path.join(base_dir, o["estimate_file"]))
        except EstimateError as e:
            raise SceneError(f"{where}: {e}") from None
        except OSError as e:
            raise SceneError(f"{where}: cannot read estimate file ({e})") from None
        objects.append(SceneObject(
            id=o["id"], estimate=estimate, pos_m=o.get("pos_m", (0.0, 0.0)),
            yaw_rad=o.get("yaw_rad", 0.0), size_m=o.get("size_m")))
    return SceneDescription(objects=tuple(objects), table=table)


def save_scene(scene, path, estimate_dir=None):
    """Write a scene to a JSON file.

    By default every estimate is embedded, giving one self-contained file.
    With estimate_dir (a folder name relative to the scene file) each estimate
    is instead written to `<estimate_dir>/<object id>.json` in the shared
    estimate format, & the scene file only references it.
    """
    d = scene_to_dict(scene)
    if estimate_dir is not None:
        base = os.path.dirname(os.path.abspath(path))
        os.makedirs(os.path.join(base, estimate_dir), exist_ok=True)
        for entry, obj in zip(d["objects"], scene.objects):
            rel = f"{estimate_dir}/{obj.id}.json"
            save_estimate(obj.estimate, os.path.join(base, rel))
            del entry["estimate"]
            entry["estimate_file"] = rel
    # allow_nan=False: NaN isn't valid JSON, & the checks already forbid it.
    text = json.dumps(d, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def load_scene(path):
    """Read a scene from a JSON file. Raises SceneError."""
    with open(path, encoding="utf-8") as f:
        try:
            d = json.load(f)
        except json.JSONDecodeError as e:
            raise SceneError(f"{path}: not valid JSON ({e})") from None
    try:
        return scene_from_dict(d, base_dir=os.path.dirname(os.path.abspath(path)))
    except SceneError as e:
        raise SceneError(f"{path}: {e}") from None
