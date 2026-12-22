"""B8's two sets of objects with known weights that nothing in this repo had used before.

Why: B8 asks whether the photo model guesses a weight better when it is shown similar objects with known weights
(docs/b8_rules.md, physest/estimator/b8.py). B36 spent the fresh objects we had, so these are new ones.

  stow   shop products photographed from above in an Amazon robot cell (ARMBench Stow Success Prediction, CC BY 4.0,
         arXiv 2505.04572). Weight & size: Amazon's item record ("weight of item in KG (from manifest)"). HOW AMAZON
         GOT THE WEIGHT IS NOT STATED. The robot cell's own cameras measured the size again, so a record whose size
         disagrees with the cameras (another item on the tray) is left out.
  met2   Metropolitan Museum objects of the kinds B36 did NOT take (helmets, swords, stirrups, masks, ...), read by
         B36's parser: one weight, one full size, grams agreeing with the ounces printed next to them. CC0.

Nothing downloaded is committed; it goes to data/b8 (git-ignored). About 0.3 GB is fetched in all: from the 40 GB
ARMBench zip only its table of contents, its label table & the chosen photos are read (HTTP range requests).

    uv run --with pyarrow python -m physest.datasets.weighed_b8 --stow-labels     (pyarrow only here, not a dependency)
    uv run python -m physest.datasets.weighed_b8 --stow-photos 480
    uv run python -m physest.datasets.weighed_b8 --met-labels
    uv run python -m physest.datasets.weighed_b8 --met-photos
"""
import argparse
import csv
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request

import numpy as np

from physest.datasets import remote
from physest.datasets import weighed_fresh as fresh

DEFAULT_DIR = os.path.join("data", "b8")
STOW_ZIP = ("https://huggingface.co/datasets/amazon/armbench-stow-success-prediction/resolve/main/"
            "archive/success_prediction.zip")
STOW_TABLE = "tabular/tabular_data.parquet"
STOW_SEED = 8
WINDOW = (385, 60, 990, 790)             # the tray in the 1224 x 1024 photo (left, top, right, bottom)
PIXELS_PER_METER = 1650                  # on the tray; the camera hangs at a fixed height
SLACK = 80                               # pixels
CROSSES = ((701, 393), (669, 480))       # where the laser cross usually is, at the two stations
# Not one whole thing somebody handles: pieces, parts of buildings, sculpture, & sets.
MET_SKIP = re.compile(r"fragment|\bpart of|element|panel|relief|statue|sculpture|\bbust\b|\bhead\b|finial|column|tile|"
                      r"pediment|capital|squinch|window|pulpit|plaque|block|stele|figure|frieze|torso|brick|stone|"
                      r"weight|lemon|pair|and |stirrups|with stand|\bset\b", re.I)


# ---- stow: labels ---------------------------------------------------------------------------
def sides_agree(listed, seen, share=0.10, least=0.005):
    """Each sorted side of the record within 10% (or 5 mm) of what the cell's cameras measured."""
    return all(abs(a - b) <= max(share * a, least) for a, b in zip(sorted(listed), sorted(seen)))


def stow_rows(columns):
    """{run_id, listed (3), seen (3), kg} columns -> one label per distinct product (same weight & size = same
    product), in the table's order. A weight of 0 is the table's 'unknown'."""
    out, have = [], set()
    for run, listed, seen, kg in zip(*(columns[k] for k in ("run_id", "listed", "seen", "kg"))):
        if not kg or None in listed or None in seen or min(listed) <= 0:
            continue
        key = (round(kg, 4), *(round(x, 4) for x in sorted(listed)))
        density = kg / math.prod(listed)
        if key in have or not (0.005 <= kg <= 20 and 5 < density < 12000 and sides_agree(listed, seen)):
            continue
        have.add(key)
        out.append(dict(set="stow", id=run, name="", material="", mass=round(kg, 4),
                        dims=[round(x, 5) for x in listed]))
    return out


def fetch_stow_labels(root=DEFAULT_DIR):
    import pyarrow.parquet as pq
    path, = remote.fetch_zip_members(STOW_ZIP, {STOW_TABLE: "stow.parquet"}, root, max_member_mb=120)
    base = "match_risk_features.initial."
    names = {k: [f"{base}item{side}{end}" for side in ("Length", "Width", "Height")]
             for k, end in (("listed", "Manifest"), ("seen", "Perception"))}
    t = pq.read_table(path, columns=["run_id", base + "weightKg", *names["listed"], *names["seen"]]).to_pydict()
    cols = dict(run_id=t["run_id"], kg=t[base + "weightKg"],
                **{k: list(zip(*(t[n] for n in v))) for k, v in names.items()})
    rows = stow_rows(cols)
    fresh._save(os.path.join(root, "stow_labels.json"), json.dumps(rows).encode())
    return rows


# ---- stow: photos ---------------------------------------------------------------------------
def find_cross(pixels):
    """(x, y) of the green laser cross that marks where the item goes, or None. Two camera stations took the photos,
    & the column of the cross tells which one. Its row is easily confused with green print or the tray's edge, so the
    station's usual row is used."""
    x0, y0, x1, y1 = WINDOW
    w = np.asarray(pixels, int)[y0:y1, x0:x1]
    down = (w[..., 1] - np.maximum(w[..., 0], w[..., 2]) > 25).sum(axis=0)
    x = x0 + int(down.argmax())
    return next((c for c in CROSSES if down.max() >= 8 and abs(x - c[0]) <= 12), None)


def crop_box(cross, dims):
    """The square around the cross that holds an item of this size however it is turned, inside the tray. Uses the
    size, which every arm of B8 is told anyway. SLACK: items lie up to about 100 pixels off the cross."""
    half = PIXELS_PER_METER * math.hypot(*sorted(dims)[1:]) / 2 + SLACK
    return (int(max(cross[0] - half, WINDOW[0])), int(max(cross[1] - half, WINDOW[1])),
            int(min(cross[0] + half, WINDOW[2])), int(min(cross[1] + half, WINDOW[3])))


def fetch_stow_photos(n, root=DEFAULT_DIR):
    """Photos of n products drawn at random (seed 8), cropped to the item, which also cuts the worker out. The whole
    photo is kept next to them. No weight is looked at."""
    from PIL import Image
    with open(os.path.join(root, "stow_labels.json"), encoding="utf-8") as f:
        rows = json.load(f)
    picked = [rows[i] for i in np.random.default_rng(STOW_SEED).permutation(len(rows))[:n]]
    whole = {r["id"]: os.path.join(root, "stow_whole", r["id"] + ".jpg") for r in picked}
    if any(not os.path.exists(p) for p in whole.values()):
        zf, raw = remote.open_remote_zip(STOW_ZIP)
        with zf:
            for run, path in whole.items():
                if not os.path.exists(path):
                    fresh._save(path, zf.read(f"image/induct/{run}.jpg"))
        print(f"{raw.bytes_fetched / 1e6:.0f} MB fetched")
    for r in picked:
        im = Image.open(whole[r["id"]]).convert("RGB")
        cross = find_cross(np.asarray(im))
        if cross is None:
            print("no laser cross, left out:", r["id"])
            continue
        out = io.BytesIO()
        im.crop(crop_box(cross, r["dims"])).save(out, "JPEG", quality=95)
        fresh._save(photo_path(r, root), out.getvalue())
    return picked


# ---- met2 ------------------------------------------------------------------------------------
def met2_candidate(row):
    """As weighed_fresh.met_candidate, for the object names B36 did not take."""
    name = fresh.clean_name(row["Object Name"])
    if row["Is Public Domain"] != "True" or not name or name in fresh.MET_NAMES or MET_SKIP.search(name):
        return None
    parsed = fresh.parse_met(row["Dimensions"])
    if parsed is None:
        return None
    dims, kg = parsed
    if not (0.005 <= kg <= 20 and all(0.001 <= d <= 1.5 for d in dims) and 5 < kg / math.prod(dims) < 12000):
        return None
    return dict(set="met2", id=row["Object ID"], name=name, material=row["Medium"], mass=kg, dims=dims,
                number=row["Object Number"])


def fetch_met_labels(root=DEFAULT_DIR):
    """met2's labels, & the accession number of every Met object B36 parsed (needed to keep pairs apart)."""
    csv.field_size_limit(10 ** 9)
    out, numbers = [], {}
    with urllib.request.urlopen(urllib.request.Request(fresh.MET_CSV, headers=fresh.HEADERS), timeout=600) as r:
        for row in csv.DictReader(io.TextIOWrapper(r, encoding="utf-8-sig", errors="replace")):
            got = met2_candidate(row)
            if got:
                out.append(got)
            elif fresh.met_candidate(row):
                numbers[row["Object ID"]] = row["Object Number"]
    fresh._save(os.path.join(root, "met2_labels.json"), json.dumps(out, ensure_ascii=False).encode())
    fresh._save(os.path.join(root, "met_numbers.json"), json.dumps(numbers).encode())
    return out


def fetch_met_photo(item, root=DEFAULT_DIR):
    if os.path.exists(photo_path(item, root)):
        return True
    info = json.loads(fresh._get(fresh.MET_API + item["id"]))
    url = info.get("primaryImageSmall") if info.get("isPublicDomain") else ""
    if not url:
        return False
    fresh._save(photo_path(item, root), fresh._get(urllib.parse.quote(url, safe=":/%")))
    return True


# ---- both ------------------------------------------------------------------------------------
def photo_path(item, root=DEFAULT_DIR):
    return os.path.join(root, item["set"], item["id"] + ".jpg")


def load(root=DEFAULT_DIR):
    """Every labelled object whose photo is on disk: dicts as weighed_fresh.load gives them."""
    out = []
    for name in ("stow", "met2"):
        with open(os.path.join(root, name + "_labels.json"), encoding="utf-8") as f:
            out += [dict(i, photo=photo_path(i, root)) for i in json.load(f) if os.path.exists(photo_path(i, root))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stow-labels", action="store_true")
    ap.add_argument("--stow-photos", type=int, metavar="N")
    ap.add_argument("--met-labels", action="store_true")
    ap.add_argument("--met-photos", action="store_true")
    a = ap.parse_args()
    if a.stow_labels:
        print("stow:", len(fetch_stow_labels()), "distinct products")
    if a.stow_photos:
        fetch_stow_photos(a.stow_photos)
    if a.met_labels:
        print("met2:", len(fetch_met_labels()), "objects")
    if a.met_photos:
        with open(os.path.join(DEFAULT_DIR, "met2_labels.json"), encoding="utf-8") as f:
            labels = json.load(f)
        states = []
        for item in labels:                    # one at a time: the Met's server answers 403 for a while when hurried
            waiting = not os.path.exists(photo_path(item))
            try:
                states.append("ok" if fetch_met_photo(item) else "no photo")
            except (OSError, ValueError) as e:
                states.append(f"failed: {type(e).__name__}")
                if "403" in str(e):
                    time.sleep(90)
            if waiting:
                time.sleep(1)
        print({s: states.count(s) for s in sorted(set(states))})
    if os.path.exists(os.path.join(DEFAULT_DIR, "stow_labels.json")) and os.path.exists(
            os.path.join(DEFAULT_DIR, "met2_labels.json")):
        items = load()
        for s in ("stow", "met2"):
            m = sorted(i["mass"] for i in items if i["set"] == s)
            if m:
                print(f"{s}: {len(m)} objects with a photo, {m[0]:.3f} to {m[-1]:.2f} kg, median {m[len(m) // 2]:.3f} kg")


if __name__ == "__main__":
    main()
