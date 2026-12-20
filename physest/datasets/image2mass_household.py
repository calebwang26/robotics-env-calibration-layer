"""The image2mass household test set: 56 objects weighed & measured by hand.

What it is: the second test set of Standley et al. (CoRL 2017). From the
paper, section 3.2: "we separately collected a dataset of 423 images of 56
household objects. These objects were photographed on a white sheet using a
compact digital camera on a cloudy day outdoors. Each object was photographed
at an average of 7.5 different viewpoints. The objects were manually weighed
on an appropriate scale and their dimensions were measured. The objects'
images were segmented using the GrabCut algorithm and placed on pure white
backgrounds."

Why we care: bare everyday objects (a stapler, a hammer, a toaster, a pillow)
with a scale weight, hand-measured length, width & height, & real photos. With
HILO it is the only test of the estimator's "photo + size" path on objects
that are not shop listings.

It is separate from the Amazon dataset (physest/datasets/image2mass.py), is
public, & is not covered by that dataset's request form. No licence is stated
for it, so, like every dataset here, it is downloaded to the git-ignored
data/ folder & never committed.

Limits: 56 objects is a small test (differences of a few hundredths in ALDE
are noise). The scale & its precision are not stated. The same sheet holds
four people's guesses, which we keep as a human yardstick.

Sources:
    weights & sizes   a Google Sheet linked from the authors' README
                      (pounds & inches; converted to SI here)
    photos            https://github.com/tstandley/image2mass  test_set_images/
                      named <object name in lower case with underscores>_<n>.jpg

Usage:
    uv run python -m physest.datasets.image2mass_household --fetch
    uv run python -m physest.datasets.image2mass_household
"""

import argparse
import csv
import json
import os
import re
import urllib.request

from physest.datasets.answer_keys import AnswerKey
from physest.datasets.remote import HEADERS, download

SHEET_URL = ("https://docs.google.com/spreadsheets/d/"
             "1-cjqxaG8AGP14KvUZxSQzLGfGmS3_IbVO47_vbBKyoc/export?format=csv")
LISTING_URL = "https://api.github.com/repos/tstandley/image2mass/contents/test_set_images"
PHOTO_URL = "https://raw.githubusercontent.com/tstandley/image2mass/master/test_set_images/"
DEFAULT_DIR = "data/image2mass_household"
LABEL_FILE = "ground_truth.csv"
PHOTO_LIST = "photos.json"
LB_TO_KG = 0.45359237
INCH_TO_M = 0.0254

_HOW_MASS = "measured: 'manually weighed on an appropriate scale' (paper, section 3.2); pounds in the sheet"
_HOW_SIZE = "measured: 'their dimensions were measured' by hand (paper, section 3.2); inches in the sheet"
_HOW_DENSITY = "derived: mass / (length x width x height)"


def file_stem(name):
    """'Ivan's Phone' -> 'ivans_phone': how the photo files are named."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "")).strip("_")


def load(root=DEFAULT_DIR):
    """One AnswerKey per object: mass (kg), size_x_m / size_y_m / size_z_m,
    density_kg_m3 over the bounding box; files["images"] lists its photos
    (empty until --fetch has been run)."""
    with open(os.path.join(root, LABEL_FILE), newline="", encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
    header, body = table[0], table[1:]
    col = {name.strip(): i for i, name in enumerate(header)}
    photos = {}
    if os.path.exists(os.path.join(root, PHOTO_LIST)):
        with open(os.path.join(root, PHOTO_LIST), encoding="utf-8") as f:
            for name in json.load(f):
                photos.setdefault(name.rsplit("_", 1)[0], []).append(os.path.join("photos", name))
    records = []
    for r in body:
        name = r[0].strip()
        if not name:
            continue
        kg = float(r[col["True Weight Ibs"]]) * LB_TO_KG
        dims = [float(r[col[c]]) * INCH_TO_M for c in ("Length", "Width", "Height")]
        if kg <= 0 or min(dims) <= 0:
            raise ValueError(f"{name}: non-positive weight or size")
        humans = [float(r[i]) * LB_TO_KG for c, i in col.items() if c.startswith("Subject") and r[i].strip()]
        stem = file_stem(name)
        records.append(AnswerKey(
            dataset="image2mass_household", object_id=stem, label=name,
            values={"mass": kg, "size_x_m": dims[0], "size_y_m": dims[1], "size_z_m": dims[2],
                    "density_kg_m3": kg / (dims[0] * dims[1] * dims[2])},
            how={"mass": _HOW_MASS, "size_x_m": _HOW_SIZE, "size_y_m": _HOW_SIZE, "size_z_m": _HOW_SIZE,
                 "density_kg_m3": _HOW_DENSITY},
            info={"human_guesses_kg": " ".join(f"{h:.4f}" for h in humans)},
            files={"images": tuple(sorted(photos.get(stem, []), key=_photo_number))}))
    if len({r.object_id for r in records}) != len(records):
        raise ValueError("an object is listed twice")
    return records


def _photo_number(path):
    return int(re.search(r"_(\d+)\.jpg$", path).group(1))


def fetch(root=DEFAULT_DIR, photos=True, log=print):
    """Download the sheet & (optionally) the 423 photos, about 17 MB."""
    download(SHEET_URL, os.path.join(root, LABEL_FILE), max_mb=1)
    if not photos:
        return
    list_path = os.path.join(root, PHOTO_LIST)
    if not os.path.exists(list_path):
        req = urllib.request.Request(LISTING_URL, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60) as r:
            names = sorted(e["name"] for e in json.load(r) if e["name"].endswith(".jpg"))
        with open(list_path, "w", encoding="utf-8") as f:
            json.dump(names, f)
    with open(list_path, encoding="utf-8") as f:
        names = json.load(f)
    for name in names:
        download(PHOTO_URL + name, os.path.join(root, "photos", name), max_mb=5)
    log(f"{len(names)} photos in {os.path.join(root, 'photos')}")


def main():
    import numpy as np
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true", help="download the sheet & the photos first")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.dir)
    recs = load(a.dir)
    kg = np.array([r.values["mass"] for r in recs])
    dens = np.array([r.values["density_kg_m3"] for r in recs])
    print(f"{len(recs)} objects, {sum(len(r.files['images']) for r in recs)} photos; "
          f"{sum(not r.files['images'] for r in recs)} objects without a photo")
    print(f"mass {kg.min():.3f} to {kg.max():.3f} kg, median {np.median(kg):.3f}; "
          f"median mass / bounding box {np.median(dens):.0f} kg/m^3")


if __name__ == "__main__":
    main()
