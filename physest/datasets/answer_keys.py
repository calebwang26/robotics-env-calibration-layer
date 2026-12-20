"""The record every answer-key loader returns, & a one-line summary of each dataset.

An "answer key" is a number somebody MEASURED on a real object: a mass read off
a scale, a friction coefficient from a force gauge. The owner's rule is that
every number we score ourselves against must be one of these, never a guess &
never a label produced by another model. Tracker item B12 checked which public
datasets really contain such numbers; the full findings are in
`docs/answer_keys.md`. This file holds the small shared pieces:

    AnswerKey   one object (or one clip / one image region) with its values
    DATASETS    what each loader module covers, for a quick overview

Each dataset has its own module next to this one (`nerf2physics.py`,
`idpp.py`, `smdra.py`, `xden1k.py`, `phys101.py`, `visphysquant.py`, `ycb.py`).
They all return lists of AnswerKey, with every value already in SI units.

Value names. Where a value means the same thing as a parameter in
`estimates/format.py` it uses the same name & unit, so a later evaluation
script can compare `record.values["mass"]` with an estimate's "mass" directly:

    mass            kg
    friction        dimensionless   (ALWAYS read `info` first: which two
                                     surfaces, & static or kinetic. A friction
                                     coefficient belongs to a PAIR of surfaces,
                                     not to one object.)
    com_x, com_y, com_z   m         (see xden1k.py for the frame)

Other names carry their unit in the name (`volume_m3`, `density_kg_m3`,
`size_x_m`), or are plain scale readings (`shore_a`, `shore_d`).

Usage: uv run python -m physest.datasets.answer_keys
"""

from dataclasses import dataclass, field

# Exact conversion factors to SI.
G_TO_KG = 1e-3
ML_TO_M3 = 1e-6          # 1 millilitre = 1 cm^3 = 1e-6 m^3
CM_TO_M = 1e-2
MM_TO_M = 1e-3


@dataclass(frozen=True)
class AnswerKey:
    """One labelled thing from one dataset.

    dataset    short dataset name, e.g. "phys101"
    object_id  the dataset's own id for the object / clip / image region
    label      human-readable description ("lego on gray-towel")
    values     name -> number, in SI units (see the module docstring)
    how        name -> one sentence saying how THAT value was obtained. It
               starts with "measured" for a direct instrument reading & with
               "derived" for anything computed, so code can filter on it.
    info       extra facts needed to use the values correctly, as text
               (e.g. {"friction_kind": "kinetic", "counter_surface": "felt"})
    files      name -> path (or tuple of paths) of the inputs that go with the
               label: images, videos, meshes. Paths are relative to the
               dataset's own root folder & may not be downloaded yet.
    """

    dataset: str
    object_id: str
    label: str = ""
    values: dict = field(default_factory=dict)
    how: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)

    def __post_init__(self):
        # Every value must say where it came from. A number with no stated
        # origin is exactly what this whole exercise exists to prevent.
        missing = set(self.values) - set(self.how)
        if missing:
            raise ValueError(
                f"{self.dataset}/{self.object_id}: no 'how' given for {sorted(missing)}")
        for name, text in self.how.items():
            if not text.startswith(("measured", "derived")):
                raise ValueError(
                    f"{self.dataset}/{self.object_id}: how[{name!r}] must start with "
                    f"'measured' or 'derived', got {text!r}")

    def is_measured(self, name):
        """True if `name` is a direct instrument reading, not a computed value."""
        return self.how[name].startswith("measured")


# One line per loader, for `python -m physest.datasets.answer_keys` & for
# readers who want the overview without opening docs/answer_keys.md.
# (module, what it can serve as an answer key for, the main catch)
DATASETS = [
    ("idpp", "friction (kinetic), 28 object-on-surface pairs, sliding videos for 23",
     "5 objects on 6 household surfaces; label key in the file is misnamed"),
    ("nerf2physics", "friction (kinetic, against felt), 6 surface points; Shore hardness, 31 points",
     "only 6 friction numbers; friction is against a felt pad, not a table"),
    ("smdra", "friction by material, 8 materials, 194 scenes with depth & infrared images",
     "probe material & static/kinetic unverified (paper is paywalled); no colour images"),
    ("xden1k", "center of mass & mass for 828 real objects, from X-ray density fields",
     "DERIVED from a 2-view X-ray reconstruction, never checked against a scale"),
    ("phys101", "mass & volume (so density) for 101 objects, with videos",
     "how mass & volume were measured is not stated; no licence stated"),
    ("visphysquant", "mass for 221 real objects with RGB-D video",
     "some masses are manufacturer specifications; no licence stated; images are a 13 GB zip"),
    ("ycb", "mass & rough dimensions for 73 objects of the YCB set",
     "from a table in the paper (PDF); how mass was measured is not stated"),
]


if __name__ == "__main__":
    for name, serves, catch in DATASETS:
        print(f"{name:13s} {serves}\n{'':13s} catch: {catch}")
