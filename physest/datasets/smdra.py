"""SMDRA: friction coefficients of 8 everyday surface materials, with depth images.

What it is: the Surface Material Dataset for Robotics Applications (Noh et
al., ICPR 2020). The authors laid out patches of different materials, took a
picture of each layout with a stereo depth camera, outlined every patch by
hand, & attached a friction coefficient measured with a device they built.
194 layouts are in the public repository.

What the files really contain (checked Dec 2026, not taken from the abstract):
  - `SMDRA/RGBDF.json`: one annotation file in COCO format (a common layout
    for image labels: lists of "images", "categories" & "annotations", where
    each annotation is one outlined region of one image).
  - Per layout, a 16-bit DEPTH image & an 8-bit INFRARED image, 557 x 557.
    There are NO colour images in the release, although the paper's title
    says RGB-D. The authors' own example notebook feeds the infrared image in
    where the colour image should go.
  - 9 categories with short codes. Their meanings come from the example
    notebook in the repository: cp carpet, g grass, w wood, p plastic,
    c concrete, s sand, r rubber, ss stainless steel, cb cardboard. The floor
    the patches sit on is tile & has no outline.
  - Each annotation carries `friction_coeff` = {category id: value}. Plastic
    never has a value (the notebook invents one from a random draw), & tile
    has none either. So 8 materials have measured friction, not 10.
  - Friction differs slightly between layouts of the same material (68
    distinct values each), so it was measured per layout, not once per
    material.

What we could NOT verify: the paper is behind a paywall, so how the device
works is unknown to us: what the probe that rubs the surface is made of,
whether it reports static or kinetic friction, & the load used. The values are
low (rubber 0.47, steel 0.18, sand 0.06), which suggests a hard, smooth probe.
Every annotation also has a `current` field, & friction is close to
current / 3, which suggests it is computed from a motor's current. Until
someone reads the paper, treat these as "friction of each material against
the authors' probe": good for ranking materials, not for absolute values.

Licence: MIT (the repository's LICENSE file).

Get the data (115 MB): git clone --depth 1 \
    https://github.com/donghunnoh/Surface-Material-Dataset-for-Robotics-Applications \
    data/smdra

Usage: uv run python -m physest.datasets.smdra
"""

import argparse
import collections
import json
import os
import statistics

from physest.datasets.answer_keys import AnswerKey

DEFAULT_DIR = "data/smdra"
LABEL_FILE = os.path.join("SMDRA", "RGBDF.json")

# Category code -> material. Source: the `cat_index` list & comments in
# "Example/Template v7.0 - U-Net, FCN for SMDRA.ipynb" in the repository.
MATERIALS = {
    "cp": "carpet", "g": "grass", "w": "wood", "p": "plastic", "c": "concrete",
    "s": "sand", "r": "rubber", "ss": "stainless steel", "cb": "cardboard",
}

_HOW = ("measured: the authors' purpose-built friction measuring device, one value per "
        "material per layout (probe material & static-vs-kinetic not verified)")


def _layout_number(file_name):
    """"image_DEPTH_00000012.png" -> 12. DEPTH & IR images share the number."""
    return int(os.path.splitext(file_name)[0].rsplit("_", 1)[1])


def load(root=DEFAULT_DIR):
    """One AnswerKey per (layout, material) that has a measured friction value.

    The depth & infrared pictures of a layout are annotated separately but
    describe the same patches, so each pair appears twice in the file. They are
    merged here, & it is an error if the two copies disagree.
    """
    with open(os.path.join(root, LABEL_FILE), encoding="utf-8") as f:
        coco = json.load(f)
    code = {c["id"]: c["name"] for c in coco["categories"]}
    unknown = set(code.values()) - set(MATERIALS)
    if unknown:
        raise ValueError(f"category codes with no known material: {sorted(unknown)}")
    image_name = {im["id"]: im["file_name"] for im in coco["images"]}

    found = {}   # (layout number, category code) -> friction
    for ann in coco["annotations"]:
        layout = _layout_number(image_name[ann["image_id"]])
        cat = ann["category_id"]
        # friction_coeff holds the values for the materials in this layout,
        # keyed by category id as text. Plastic patches have no entry.
        value = (ann.get("friction_coeff") or {}).get(str(cat))
        if value is None:
            continue
        key = (layout, code[cat])
        if key in found and found[key] != value:
            raise ValueError(f"layout {layout}, {code[cat]}: two different friction "
                             f"values ({found[key]} & {value})")
        found[key] = float(value)

    records = []
    for (layout, c), value in sorted(found.items()):
        stem = f"{layout:08d}.png"
        records.append(AnswerKey(
            dataset="smdra", object_id=f"layout{layout:03d}_{c}", label=MATERIALS[c],
            values={"friction": value}, how={"friction": _HOW},
            info={"material": MATERIALS[c], "layout": str(layout),
                  "friction_kind": "unverified", "counter_surface": "unverified (device probe)",
                  "licence": "MIT"},
            files={"depth": os.path.join("SMDRA", "image_DEPTH_" + stem),
                   "infrared": os.path.join("SMDRA", "image_IR_" + stem),
                   "outlines": LABEL_FILE}))
    return records


def material_table(records):
    """{material: (mean, standard deviation, number of layouts)}.

    This is the form B6's material table can be compared against: one friction
    number per material, with the spread across layouts as a rough error bar.
    """
    by = collections.defaultdict(list)
    for r in records:
        by[r.label].append(r.values["friction"])
    return {m: (statistics.fmean(v), statistics.pstdev(v), len(v)) for m, v in sorted(by.items())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    a = ap.parse_args()
    recs = load(a.dir)
    print(f"{len(recs)} (layout, material) friction values")
    for material, (mean, sd, n) in material_table(recs).items():
        print(f"  {material:16s} mean {mean:.3f}  sd {sd:.3f}  layouts {n}")
