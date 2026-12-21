"""The shared estimate format: what we believe about one object's physics.

Every part of the project passes physics around as "best guess +- uncertainty,
& where it came from", never as a bare number. Part B (lookup & prediction)
writes one of these per object; Part A (calibration by pushing) reads it as its
starting point & writes a corrected one back. This file defines that record,
checks that it is well formed, & saves / loads it as JSON.

Two small classes:
    ParamEstimate   one parameter: mean, std, units, source, optional reference
                    & optional note
    ObjectEstimate  one object: id, label, measured size, & its parameters

Bad input (negative std, unknown source, missing units, ...) raises
EstimateError with a message that names the offending field. The checks run
when an object is created, so an invalid estimate can never exist in memory,
whether it came from a file or from code.

Only the standard library is used here on purpose: it keeps the format easy to
read & lets any script import it without pulling in a simulator.
"""

import json
import math
from dataclasses import dataclass, field

# Written into every file. Bump it when the format changes in a way old readers
# would misread; `from_dict` refuses versions it does not know.
#
#   version 1  the original format
#   version 2  adds the optional per-parameter `note` & the source value
#              "similar_material"
#
# Files are always WRITTEN as the newest version. Version 1 files are still
# READ: they are simply version 2 files with no notes, so nothing saved before
# the change breaks.
FORMAT_VERSION = 2
READABLE_VERSIONS = (1, 2)

# Where a number came from. Later layers use this to decide how much to trust
# it, & the write-up uses it to show which layer supplied each value.
SOURCES = {
    "exact_match": "specs of the exact product, found by search",
    "near_match": "specs of a similar product, found by search",
    "learned_estimator": "predicted by the trained estimator (Part B step 6)",
    "material_table": "looked up in a material table (friction, density)",
    "similar_material": "derived from sourced values of similar materials, not measured for this one",
    "calibration": "calibrated by pushing (Part A)",
    "measured": "measured by hand, e.g. on a kitchen scale",
    "geometry": "computed from the scanned shape, assuming uniform density",
    "default": "a fallback value with no evidence behind it",
}

# Parameters every part agrees on must use exactly these units, so a mass in
# grams can never be read as kilograms. Parameters not listed here (say, a
# joint limit added later) are allowed with any non-empty units string.
KNOWN_UNITS = {
    "mass": "kg",                 # total mass of the object
    "friction": "dimensionless",  # sliding (kinetic) friction coefficient with the table
    # Friction to START sliding. Optional: present only when a source gives it.
    # Nothing reads it yet: MuJoCo takes one sliding coefficient per contact, &
    # that is "friction".
    "friction_static": "dimensionless",
    "com_x": "m",                 # center-of-mass offset from the geometric center
    "com_y": "m",
    # Added 2026-12-19 as a shared contract, so several agents can add
    # properties in parallel without each editing this list. A name listed here
    # must use exactly these units; an estimate may leave any of them out.
    "com_z": "m",                     # vertical center-of-mass offset from the geometric center
    "inertia_xx": "kg*m^2",           # rotational inertia about the center of mass,
    "inertia_yy": "kg*m^2",           # along the object's own x, y & z axes
    "inertia_zz": "kg*m^2",
    "inertia_xy": "kg*m^2",           # off-diagonal terms, for an object whose natural spin
    "inertia_xz": "kg*m^2",           # axes are not its x, y & z (tensor entries, so a
    "inertia_yz": "kg*m^2",           # positive xy term here means minus the sum of m*x*y)
    "youngs_modulus": "Pa",           # stiffness of the material
    "shore_a": "shore_a",             # indentation hardness, Shore A scale (soft materials)
    "shore_d": "shore_d",             # indentation hardness, Shore D scale (hard materials)
    "restitution": "dimensionless",   # bounciness: rebound speed / impact speed, 0 to 1
    "support_friction": "dimensionless",  # friction of the surface the object rests on, against this object
    "max_load": "kg",                 # rated load the object can carry (shelf, hook, chair)
    "mass_empty": "kg",               # a container's mass with nothing in it
    "capacity": "m^3",                # a container's internal volume
    "fill_fraction": "dimensionless", # how full a container is, 0 to 1
    "poissons_ratio": "dimensionless", # sideways bulge per unit of squeeze, about 0 to 0.5
}


class EstimateError(ValueError):
    """An estimate is malformed. The message says which field & why."""


def _number(value, what):
    """Return value as a float, or fail if it isn't a real, finite number."""
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EstimateError(f"{what} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise EstimateError(f"{what} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class ParamEstimate:
    """One parameter as a Gaussian: mean +- std, in `units`, from `source`.

    std is one standard deviation in the same units as mean. 0 means "known
    exactly".

    reference is optional text saying WHERE to check the value: a URL, or a
    few URLs joined with "; ". Keep it to that, so a reader can follow it.

    note is optional free text for humans saying HOW the value was arrived at
    or what to be careful about ("kinetic friction against any surface, grade
    C, one source"). Code should not parse it. It was added in format version
    2; before that, such remarks were squeezed into reference.
    """

    mean: float
    std: float
    units: str
    source: str
    reference: str | None = None
    note: str | None = None

    def __post_init__(self):
        # frozen=True blocks normal assignment, so the cleaned-up floats are
        # stored with object.__setattr__.
        object.__setattr__(self, "mean", _number(self.mean, "mean"))
        object.__setattr__(self, "std", _number(self.std, "std"))
        if self.std < 0:
            raise EstimateError(f"std must be >= 0, got {self.std}")
        if not isinstance(self.units, str) or not self.units.strip():
            raise EstimateError(
                "units is missing: give a non-empty string such as 'kg' "
                "(use 'dimensionless' for pure numbers)")
        if self.source not in SOURCES:
            raise EstimateError(
                f"unknown source {self.source!r}; allowed: {', '.join(SOURCES)}")
        if self.reference is not None and not isinstance(self.reference, str):
            raise EstimateError(f"reference must be text or null, got {self.reference!r}")
        if self.note is not None and not isinstance(self.note, str):
            raise EstimateError(f"note must be text or null, got {self.note!r}")


@dataclass(frozen=True)
class ObjectEstimate:
    """Everything we believe about one object.

    id            short unique name used to join records across files
    label         free-text description for humans ("blue ceramic mug")
    dimensions_m  measured bounding box (x, y, z) in meters, or None if unknown
    params        parameter name -> ParamEstimate. Any subset may be present:
                  a layer writes only what it actually estimated.
    """

    id: str
    label: str = ""
    dimensions_m: tuple[float, float, float] | None = None
    params: dict[str, ParamEstimate] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise EstimateError("id must be a non-empty string")
        if not isinstance(self.label, str):
            raise EstimateError(f"label must be text, got {self.label!r}")
        if self.dimensions_m is not None:
            dims = self.dimensions_m
            if not isinstance(dims, (list, tuple)) or len(dims) != 3:
                raise EstimateError(
                    f"dimensions_m must be 3 numbers (x, y, z) in meters, got {dims!r}")
            dims = tuple(_number(d, "dimensions_m entry") for d in dims)
            if min(dims) <= 0:
                raise EstimateError(f"dimensions_m entries must be > 0, got {list(dims)}")
            object.__setattr__(self, "dimensions_m", dims)
        if not isinstance(self.params, dict):
            raise EstimateError("params must map parameter names to estimates")
        for name, p in self.params.items():
            if not isinstance(name, str) or not name:
                raise EstimateError(f"parameter name must be non-empty text, got {name!r}")
            if not isinstance(p, ParamEstimate):
                raise EstimateError(f"params[{name!r}] must be a ParamEstimate")
            want = KNOWN_UNITS.get(name)
            if want is not None and p.units != want:
                raise EstimateError(
                    f"params[{name!r}]: units must be {want!r}, got {p.units!r}")
        # Copy, so later changes to the caller's dict can't sneak past the checks.
        object.__setattr__(self, "params", dict(self.params))


def to_dict(est):
    """ObjectEstimate -> plain dict that json can write (always the newest version)."""
    return {
        "version": FORMAT_VERSION,
        "id": est.id,
        "label": est.label,
        "dimensions_m": None if est.dimensions_m is None else list(est.dimensions_m),
        "params": {
            name: {"mean": p.mean, "std": p.std, "units": p.units,
                   "source": p.source, "reference": p.reference, "note": p.note}
            for name, p in est.params.items()
        },
    }


_OBJECT_KEYS = {"version", "id", "label", "dimensions_m", "params"}
_PARAM_REQUIRED = ("mean", "std", "units", "source")
# Which keys a parameter may have, by file version. `note` did not exist in
# version 1, so a version 1 file that carries one is malformed.
_PARAM_KEYS = {1: {*_PARAM_REQUIRED, "reference"},
               2: {*_PARAM_REQUIRED, "reference", "note"}}


def from_dict(d):
    """Plain dict (as read from JSON) -> ObjectEstimate. Raises EstimateError.

    Reads every version in READABLE_VERSIONS. The result is the same kind of
    object whatever the file's version; saving it again writes the newest.
    """
    if not isinstance(d, dict):
        raise EstimateError(f"an estimate must be a JSON object, got {type(d).__name__}")
    if "version" not in d:
        raise EstimateError("missing 'version'")
    version = d["version"]
    # bool is excluded because True == 1 in Python.
    if isinstance(version, bool) or version not in READABLE_VERSIONS:
        raise EstimateError(
            f"unsupported version {version!r}; this code reads versions "
            f"{', '.join(str(v) for v in READABLE_VERSIONS)}")
    # Unknown keys are refused rather than ignored: a typo like "lable" or
    # "stdev" should fail loudly, not silently drop the value.
    extra = set(d) - _OBJECT_KEYS
    if extra:
        raise EstimateError(f"unknown field(s): {', '.join(sorted(extra))}")
    for key in ("id", "params"):
        if key not in d:
            raise EstimateError(f"missing '{key}'")
    if not isinstance(d["params"], dict):
        raise EstimateError("params must map parameter names to estimates")

    params = {}
    for name, p in d["params"].items():
        where = f"params[{name!r}]"
        if not isinstance(p, dict):
            raise EstimateError(f"{where} must be a JSON object")
        extra = set(p) - _PARAM_KEYS[version]
        if extra:
            raise EstimateError(f"{where}: unknown field(s): {', '.join(sorted(extra))}")
        for key in _PARAM_REQUIRED:
            if key not in p:
                hint = " (use 'dimensionless' for pure numbers)" if key == "units" else ""
                raise EstimateError(f"{where}: {key} is missing{hint}")
        try:
            params[name] = ParamEstimate(**p)
        except EstimateError as e:
            raise EstimateError(f"{where}: {e}") from None
    return ObjectEstimate(id=d["id"], label=d.get("label", ""),
                          dimensions_m=d.get("dimensions_m"), params=params)


def save(est, path):
    """Write one object's estimates to a JSON file."""
    # allow_nan=False: NaN isn't valid JSON, & the checks already forbid it.
    text = json.dumps(to_dict(est), indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def load(path):
    """Read one object's estimates from a JSON file. Raises EstimateError."""
    with open(path, encoding="utf-8") as f:
        try:
            d = json.load(f)
        except json.JSONDecodeError as e:
            raise EstimateError(f"{path}: not valid JSON ({e})") from None
    try:
        return from_dict(d)
    except EstimateError as e:
        raise EstimateError(f"{path}: {e}") from None
