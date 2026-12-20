"""VisPhysQuant: measured mass of 221 real objects, each with an RGB-D video.

What it is: the benchmark released with PhysQuantAgent (Yokomizo et al., arXiv
2603.16958). The authors walked around everyday objects with a LiDAR iPhone
(the Record3D app), recording colour & metric depth, & weighed each object.

How mass was obtained, from the paper (section IV-A): a calibrated digital
scale, TANITA KJ-212, precision +-0.3 g. BUT objects that were too large or
unsafe to weigh use the manufacturer's stated weight instead. The released
label file does not mark which objects those are, so a few of these masses
are specifications, not measurements. Expect them among the heaviest objects.

Why we care: real objects, real photos with depth (so size can be measured
from the data), & weighed mass: the same shape of problem as ABO-500 but with
scale-measured labels & no seller noise.

Limits:
  - The label file has only an id, a weight & image paths: no category, no
    material, no dimensions.
  - 221 objects are released; the paper describes about 300. The repository
    says recordings containing personal information were removed.
  - No licence is stated anywhere (repository, paper or Drive folder). That
    does not stop us evaluating on it, but nothing from it may be
    redistributed.
  - Masses go down to 1 g, where +-0.3 g is a 30% error.
  - The images are a single 13 GB zip of raw Record3D files on Google Drive.
    Only the 0.4 MB label file is fetched here.

Label file `output.json`: a list of
    {"ID": "obj_001_scan", "weight_kg": 0.002, "images": ["Visphysquant/
     processed_data/obj_001_scan/rgb/0.jpg", ...]}
The image paths do not exist in the download: they are where the authors'
`convert_pose.py` script writes frames after unpacking the 13 GB zip.

Usage:
    uv run python -m physest.datasets.visphysquant --fetch
    uv run python -m physest.datasets.visphysquant
"""

import argparse
import json
import os

from physest.datasets.answer_keys import AnswerKey
from physest.datasets.remote import download

# Google Drive file ids, read from the public folder linked in the repository
# README (https://github.com/hisasnow/PhysQuantAgent).
LABELS_URL = "https://drive.google.com/uc?export=download&id=1mcq4zKsvdewiwSPMrSoEj3xYAcepRQYW"
DEFAULT_DIR = "data/visphysquant"
LABEL_FILE = "output.json"

_HOW = ("measured: TANITA KJ-212 digital scale (+-0.3 g) per the paper; for objects "
        "too large or unsafe to weigh this is the manufacturer's stated weight, & "
        "the file does not say which")


def load(root=DEFAULT_DIR):
    """One AnswerKey per object with values["mass"] in kg."""
    with open(os.path.join(root, LABEL_FILE), encoding="utf-8") as f:
        entries = json.load(f)
    records, seen = [], set()
    for e in entries:
        oid = e["ID"]
        if oid in seen:
            raise ValueError(f"object {oid} is listed twice")
        seen.add(oid)
        kg = float(e["weight_kg"])
        if kg <= 0:
            raise ValueError(f"object {oid}: weight must be positive, got {kg}")
        records.append(AnswerKey(
            dataset="visphysquant", object_id=oid, label="",
            values={"mass": kg}, how={"mass": _HOW},
            info={"depth": "metric depth from iPhone LiDAR (Record3D), in the 13 GB zip"},
            files={"images": tuple(e.get("images", ()))}))
    return records


def fetch_labels(root=DEFAULT_DIR):
    """Download output.json (0.4 MB). The 13 GB zip of recordings is not touched."""
    return download(LABELS_URL, os.path.join(root, LABEL_FILE), max_mb=5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true", help="download the label file first")
    a = ap.parse_args()
    if a.fetch:
        fetch_labels(a.dir)
    recs = load(a.dir)
    masses = sorted(r.values["mass"] for r in recs)
    print(f"{len(recs)} objects; mass {masses[0]:.3f} to {masses[-1]:.3f} kg, "
          f"median {masses[len(masses) // 2]:.3f} kg; "
          f"{sum(m < 0.01 for m in masses)} under 10 g")
