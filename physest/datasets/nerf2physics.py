"""NeRF2Physics friction & hardness set: a handful of measured surface points.

What it is: the NeRF2Physics authors (Zhai et al., CVPR 2024, arXiv 2404.04242)
photographed 13 small scenes from many angles & physically measured two things
at marked points:

    kinetic friction   6 points (6 different surfaces), with an iOLab sensor
                       cart fitted with felt pads, averaged over 10 trials
    Shore hardness     31 points on 11 objects, with a handheld durometer,
                       averaged over 3 trials (scale A, or D when A read > 90)

Each row names an image & a pixel in it, so the label is "this spot on this
object", not one number for the whole object.

What it is good for, bluntly: a sanity check, not a benchmark. Six friction
numbers cannot give a meaningful average error. And the friction is between
each surface & FELT, measured while sliding. Our `friction` parameter is an
object sliding on a table; the same material will give a different number
against a different surface. Hardness is not one of our parameters at all; it
is loaded because it is measured & free, & correlates with material.

Label files (inside a 668 MB zip of images; only ~4 MB needs to be transferred
to read them, see `fetch_labels`):
    friction_measurements.csv   Object,Filename,i,j,friction coeff
    hardness_measurements.csv   Object,Filename,i,j,shore A,shore D
(i, j) is the pixel: i runs across (column), j runs down (row). The files do
not say which is which; we know because i goes up to 903 & the images are
994 wide by 738 high.

Licence: the dataset's README states none; the code repository is MIT.

Usage:
    uv run python -m physest.datasets.nerf2physics --fetch   # labels only
    uv run python -m physest.datasets.nerf2physics           # print them
"""

import argparse
import csv
import os

from physest.datasets.answer_keys import AnswerKey
from physest.datasets.remote import fetch_zip_members

ZIP_URL = "https://uofi.box.com/shared/static/2z6wk2fpkqdg6jg5o8ebii7m94ax5ufa.zip"
ZIP_ROOT = "friction_and_hardness_dataset"
DEFAULT_DIR = "data/nerf2physics_friction"

_HOW_FRICTION = ("measured: kinetic friction against felt pads on an iOLab sensor cart, "
                 "mean of 10 trials (NeRF2Physics paper, dataset section)")
_HOW_SHORE = "measured: Gain Express Shore {} durometer, mean of 3 trials"

# Two friction rows are surfaces in the BACKGROUND of another object's scene.
# The CSV writes them as "carpet (in drawer scene)"; this maps the scene name
# in the brackets to its folder. Those two scenes have no alpha mask & store
# their images as .jpg; every other scene is "<object>_masked" with .png.
_UNMASKED_SCENES = {"drawer": "drawer_nodepth", "gray_mat": "gray_mat_nodepth"}


def scene_of(object_field):
    """CSV "Object" text -> (surface name, scene folder, image extension)."""
    name = object_field.strip()
    scene = name
    if "(in " in name:
        # "carpet (in drawer scene)" -> surface "carpet", scene "drawer"
        name, rest = name.split("(in ", 1)
        name, scene = name.strip(), rest.replace("scene)", "").strip()
    if scene in _UNMASKED_SCENES:
        return name, _UNMASKED_SCENES[scene], ".jpg"
    return name, f"{scene}_masked", ".png"


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if (r.get("Object") or "").strip()]


def _point_record(row, n, values, how, extra_info):
    surface, scene, ext = scene_of(row["Object"])
    return AnswerKey(
        dataset="nerf2physics",
        # Several points can sit on one object, so the row number is part of the id.
        object_id=f"{surface}#{n}", label=surface, values=values, how=how,
        info={"pixel_column_i": row["i"].strip(), "pixel_row_j": row["j"].strip(),
              "scene": scene, **extra_info},
        files={"image": os.path.join("scenes", scene, "images", row["Filename"].strip() + ext),
               "cameras": os.path.join("scenes", scene, "transforms.json")})


def load_friction(root=DEFAULT_DIR):
    """The 6 friction points as AnswerKey records (values["friction"])."""
    out = []
    for n, row in enumerate(_rows(os.path.join(root, "friction_measurements.csv"))):
        out.append(_point_record(
            row, n, {"friction": float(row["friction coeff"])}, {"friction": _HOW_FRICTION},
            {"friction_kind": "kinetic", "counter_surface": "felt pad (iOLab cart)"}))
    return out


def load_hardness(root=DEFAULT_DIR):
    """The 31 hardness points. Each has shore_a OR shore_d, never both.

    Shore A & Shore D are different instruments (a blunt vs a sharp indenter)
    & their 0 to 100 scales do not line up, so the two are kept apart here.
    """
    out = []
    for n, row in enumerate(_rows(os.path.join(root, "hardness_measurements.csv"))):
        values, how = {}, {}
        for column, key, scale in (("shore A", "shore_a", "A"), ("shore D", "shore_d", "D")):
            if (row.get(column) or "").strip():
                values[key] = float(row[column])
                how[key] = _HOW_SHORE.format(scale)
        if len(values) != 1:
            raise ValueError(f"hardness row {n} ({row['Object']}): expected exactly one "
                             f"of shore A / shore D, got {sorted(values)}")
        out.append(_point_record(row, n, values, how, {}))
    return out


def fetch_labels(root=DEFAULT_DIR):
    """Pull the two CSVs & the README out of the remote zip (about 4 MB of transfer)."""
    names = ["friction_measurements.csv", "hardness_measurements.csv", "README.md"]
    return fetch_zip_members(ZIP_URL, {f"{ZIP_ROOT}/{n}": n for n in names}, root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true", help="download the label files first")
    a = ap.parse_args()
    if a.fetch:
        fetch_labels(a.dir)
    for r in load_friction(a.dir):
        print(f"friction {r.values['friction']:.3f}  {r.label:10s} {r.files['image']} "
              f"pixel ({r.info['pixel_column_i']}, {r.info['pixel_row_j']})")
    hard = load_hardness(a.dir)
    print(f"{len(hard)} hardness points on {len({r.label for r in hard})} objects")
