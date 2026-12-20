"""Physics 101: mass & volume of 101 small objects, with videos of them moving.

What it is: a 2016 MIT dataset (Wu et al., BMVC 2016). 101 everyday objects in
15 material groups (cardboard, foam, metal coin, wooden block, ...) were filmed
sliding down ramps, hanging on springs, falling & dropped in water: 3,038
takes, 5 synchronised videos each. Two small text files give each object's
mass in grams & volume in millilitres.

Why we care: mass & volume together give DENSITY of the real object, the very
thing the Part B estimator predicts, measured rather than seller-entered. It
is a second, independent mass answer key beside ABO-500, with video.

Limits, stated plainly:
  - The paper says only "We record the mass and volume of each object". The
    instrument & method are not described. Masses are given to 0.1 g, which
    is coarse for the foam pieces (the lightest is listed as 0.1 g).
  - Volume of a hollow object (the "hollow rubber" & "hollow wood" groups) may
    be the outer volume or the material volume; the files do not say. Density
    for those groups should not be compared with a material's density.
  - No friction coefficients are provided, even though the ramp videos depend
    on friction. Friction would have to be inferred, so it is not an answer key.
  - No licence is stated in the readme or on the project page.
  - One catalogue photo per object, & they are tiny (about 6 KB each).

Label files (inside a 4.8 GB zip of videos; `fetch_labels` transfers ~5 MB):
    objects/mass   "<object id> <grams>" per line
    objects/vol    "<object id> <millilitres>" per line, in a DIFFERENT order
    objects/<object id>.JPG   catalogue photo
    scenarios/<scenario>/<object id>/<setting>/<take>/*.mp4   the videos

Usage:
    uv run python -m physest.datasets.phys101 --fetch
    uv run python -m physest.datasets.phys101
"""

import argparse
import os

from physest.datasets.answer_keys import G_TO_KG, ML_TO_M3, AnswerKey
from physest.datasets.remote import fetch_zip_members

ZIP_URL = "http://phys101.csail.mit.edu/data/phys101_v1.0.zip"
ZIP_ROOT = "phys101"
DEFAULT_DIR = "data/phys101"

# Object id prefix -> material group, from the dataset's readme.txt.
MATERIALS = {
    "cardboard": "cardboard", "dough": "dough", "foam": "foam",
    "h_rubber": "hollow rubber", "h_wood": "hollow wood", "m_coin": "metal coin",
    "m_pole": "metal pole", "p_block": "plastic block", "p_doll": "plastic doll",
    "p_ring": "plastic ring", "p_toy": "plastic toy", "porcelain": "porcelain",
    "rubber": "rubber", "w_block": "wooden block", "w_pole": "wooden pole",
}
SCENARIOS = ("ramp", "spring", "fall", "liquid", "multi")

_HOW_MASS = ("measured: mass in grams from the dataset's objects/mass file "
             "(instrument not stated; listed to 0.1 g)")
_HOW_VOL = ("measured: volume in millilitres from the dataset's objects/vol file "
            "(method not stated)")
_HOW_DENSITY = "derived: mass / volume"


def read_table(path):
    """"<id> <number>" lines -> {id: number}. Refuses duplicate ids."""
    table = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            oid, value = line.split()
            if oid in table:
                raise ValueError(f"{path}: {oid} is listed twice")
            table[oid] = float(value)
    return table


def material_of(object_id):
    """"h_rubber_03" -> "hollow rubber" (the id minus its trailing number)."""
    return MATERIALS[object_id.rsplit("_", 1)[0]]


def load(root=DEFAULT_DIR):
    """One AnswerKey per object: mass (kg), volume_m3, density_kg_m3."""
    mass = read_table(os.path.join(root, "objects", "mass"))
    vol = read_table(os.path.join(root, "objects", "vol"))
    # The two files list the objects in different orders, so they are joined by
    # id, never by line number. Every object must be in both.
    if set(mass) != set(vol):
        raise ValueError(f"mass & vol files disagree on objects: "
                         f"{sorted(set(mass) ^ set(vol))}")
    records = []
    for oid in sorted(mass):
        kg, m3 = mass[oid] * G_TO_KG, vol[oid] * ML_TO_M3
        records.append(AnswerKey(
            dataset="phys101", object_id=oid, label=material_of(oid),
            values={"mass": kg, "volume_m3": m3, "density_kg_m3": kg / m3},
            how={"mass": _HOW_MASS, "volume_m3": _HOW_VOL, "density_kg_m3": _HOW_DENSITY},
            info={"material": material_of(oid)},
            files={"image": os.path.join("objects", oid + ".JPG"),
                   # Not every object appears in every scenario; these are the
                   # folders to look in once the videos are downloaded.
                   "video_dirs": tuple(os.path.join("scenarios", s, oid) for s in SCENARIOS)}))
    return records


def fetch_labels(root=DEFAULT_DIR):
    """Pull the two label files & the readme out of the remote 4.8 GB zip."""
    names = ["objects/mass", "objects/vol", "readme.txt"]
    return fetch_zip_members(ZIP_URL, {f"{ZIP_ROOT}/{n}": n for n in names}, root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true", help="download the label files first")
    a = ap.parse_args()
    if a.fetch:
        fetch_labels(a.dir)
    recs = load(a.dir)
    print(f"{len(recs)} objects")
    for material in sorted(set(MATERIALS.values())):
        group = [r for r in recs if r.label == material]
        dens = sorted(r.values["density_kg_m3"] for r in group)
        print(f"  {material:14s} n={len(group):2d}  mass {min(r.values['mass'] for r in group):.4f} "
              f"to {max(r.values['mass'] for r in group):.4f} kg  "
              f"median density {dens[len(dens) // 2]:7.0f} kg/m^3")
