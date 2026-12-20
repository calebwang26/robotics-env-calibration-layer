"""HILO: 253 household objects with mass, size, scanned volume & tabletop photos.

What it is: "Dataset of RGB-D Images of Object Collections from Multiple
Viewpoints with Aligned High-Resolution 3D Models of Objects (HILO)", Song, Li,
Banerjee & Banerjee, Zenodo record 15263380 (2025), licence CC BY 4.0. 253
everyday objects (tools, mugs, toys, kitchen & office things, packaged food)
were 3D-scanned, & 144 tabletop scenes of about ten objects each were
photographed from many viewpoints. A table gives each object's mass, its
bounding box & the volume of its scanned outer surface.

Why we care: it is the only sizeable set of BARE objects with real sizes, so
it is the first honest test of the estimator's "photo + size" path outside
shop listings (tracker item B20).

Limits, stated plainly:
  - EVERY OBJECT IS COATED MATTE WHITE (for the 3D scanner). The photos show
    shape only: no colour, no print, no gloss, no visible material. A photo
    model cannot tell a white steel wrench from a white plastic one here, so
    this set tests "shape + size", not "what is it made of".
  - There is no photo of one object alone. Each view is a crop of a scene of
    about ten objects, cut out with the object's known pose; neighbours can
    intrude at the edges.
  - How mass was measured is not stated anywhere (no paper found).
  - "Volume" is that of the scanned outer surface: a hollow mug or a football
    counts as solid, so mass / volume is not a material density.
  - Names ending "(4pk)", "(8pk)" ... say how the object was bought. The
    listed mass looks like ONE item (a 10.75 oz soup can at 351 g, a ceramic
    mug at 358 g, a small ball at 48 g), but the table does not say so. Such
    rows are flagged `multipack` so they can be left out.
  - Some objects are also in the YCB set, which another part of this project
    uses as a test. They are flagged `ycb_lookalike` (by name) so they can be
    kept out of anything that is fitted.

Files written under data/hilo/ (git-ignored):
    objects_metadata.csv     the label table (31 KB)
    index.json, cache/       where the needed files sit in the zip; fetched pieces
    views/<object id>.jpg    one crop per object
    views/views.json         which scene each crop came from & how clean it is

The archive is one 39.5 GB zip. Nothing here downloads it: single files are
read out of it with HTTP range requests (about 30 MB for its table of
contents, then about 0.15 GB for the simplified 3D models & scene photos). 237 of the 253 objects appear in
a scene; the other 16 have labels & a 3D model but no photo.

Usage:
    uv run python -m physest.datasets.hilo --fetch          # labels
    uv run python -m physest.datasets.hilo --fetch-views    # labels + crops
    uv run python -m physest.datasets.hilo                  # summary
"""

import argparse
import csv
import io
import json
import os
import re
import struct
import zlib

import numpy as np

from physest.datasets.answer_keys import G_TO_KG, MM_TO_M, AnswerKey
from physest.datasets.remote import HttpRangeFile, open_remote_zip

ZIP_URL = "https://zenodo.org/records/15263380/files/HILO_Dataset.zip"
DEFAULT_DIR = "data/hilo"
LABEL_FILE = "objects_metadata.csv"
_OBJECTS = "HILO_Dataset/HILO_Objects/"
_SCENES = "HILO_Dataset/HILO_Scenes/"
REFERENCE_VIEW = "arc0_image7"   # the camera every scene's object poses are given in
CAMERA_FILE = _SCENES + "cam_params_arc0123.json"

_HOW_MASS = "measured: the 'Mass (g)' column of objects_metadata.csv (instrument & method not stated)"
_HOW_SIZE = "measured: bounding box of the 3D scan, from objects_metadata.csv"
_HOW_VOLUME = "measured: volume enclosed by the scanned outer surface, from objects_metadata.csv"
_HOW_DENSITY = "derived: mass / (length x width x height)"

_PACK = re.compile(r"\d+\s*pk\b|\(pack\)|\(\d+\)", re.IGNORECASE)
# Names of YCB objects, as substrings to look for in HILO's descriptions.
YCB_KEYWORDS = ("pringles", "campbell", "tennis ball", "rubik", "clamp", "scissors", "mug",
                "soccer ball", "golf ball", "baseball", "softball", "racquetball", "football",
                "spatula", "hammer", "screwdriver", "wrench", "power drill", "padlock",
                "marker", "bleach", "mustard", "sugar", "cracker", "tuna", "gelatin", "pudding",
                "coffee can", "pitcher", "bowl", "plate", "fork", "spoon", "knife", "skillet",
                "wine glass", "sponge", "dice", "lego", "banana", "apple", "lemon", "orange",
                "peach", "pear", "plum", "strawberry", "chain", "rope", "airplane", "timer")


def is_multipack(description):
    return bool(_PACK.search(description))


def is_ycb_lookalike(description):
    d = description.lower()
    return any(k in d for k in YCB_KEYWORDS)


def load(root=DEFAULT_DIR):
    """One AnswerKey per object: values mass (kg), size_x_m / size_y_m /
    size_z_m, volume_m3 (scan surface) & density_kg_m3 (mass / bounding box)."""
    with open(os.path.join(root, LABEL_FILE), newline="", encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    records = []
    for r in table:
        oid, label = r["ID#"].strip(), r["Description"].strip()
        kg = float(r["Mass (g)"]) * G_TO_KG
        dims = [float(r[c]) * MM_TO_M for c in ("Length (X, mm)", "Width (Y, mm)", "Height (Z, mm)")]
        volume = float(r["Volume (mm³)"]) * MM_TO_M ** 3
        if kg <= 0 or min(dims) <= 0 or volume <= 0:
            raise ValueError(f"object {oid}: non-positive mass, size or volume")
        records.append(AnswerKey(
            dataset="hilo", object_id=oid, label=label,
            values={"mass": kg, "size_x_m": dims[0], "size_y_m": dims[1], "size_z_m": dims[2],
                    "volume_m3": volume, "density_kg_m3": kg / (dims[0] * dims[1] * dims[2])},
            how={"mass": _HOW_MASS, "size_x_m": _HOW_SIZE, "size_y_m": _HOW_SIZE, "size_z_m": _HOW_SIZE,
                 "volume_m3": _HOW_VOLUME, "density_kg_m3": _HOW_DENSITY},
            info={"class": r["Hi-Lo Class"].strip(), "multipack": str(is_multipack(label)),
                  "ycb_lookalike": str(is_ycb_lookalike(label)),
                  "appearance": "coated matte white for scanning: shape only, no material cues"},
            files={"view": os.path.join("views", oid + ".jpg")}))
    if len({r.object_id for r in records}) != len(records):
        raise ValueError("an object id is listed twice")
    return records


# ---- reading single files out of the remote zip --------------------------------------
def remote_index(url=ZIP_URL):
    """{path inside the zip: (compressed size, offset of its header)} for the
    whole archive. Reads only the zip's table of contents (about 30 MB)."""
    zf, _ = open_remote_zip(url)
    return {i.filename: (i.compress_size, i.header_offset) for i in zf.infolist()}


def read_member(fetch, entry):
    """The bytes of one file, given fetch(start, end) & its index entry. One
    request: a zip stores each file as a small header followed by its data,
    so we ask for the header & the data together & cut the data out."""
    size, offset = entry
    blob = fetch(offset, offset + 30 + 2048 + size)   # header is 30 bytes + name + extras
    if blob[:4] != b"PK\x03\x04":
        raise OSError("zip member header not found where the index says it is")
    method, = struct.unpack("<H", blob[8:10])
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    data = blob[30 + name_len + extra_len:30 + name_len + extra_len + size]
    if len(data) != size:
        raise OSError("zip member is longer than the bytes fetched")
    return data if method == 0 else zlib.decompress(data, -15)   # 0 = stored, 8 = deflate


def retrying(fetch, attempts=5):
    """fetch, but a dropped connection is tried again a few times (hundreds of
    requests in a row to one server: the odd broken one is normal)."""
    import http.client
    import time
    import urllib.error

    def wrapped(start, end):
        for attempt in range(1, attempts + 1):
            try:
                return fetch(start, end)
            except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException):
                if attempt == attempts:
                    raise
                time.sleep(3 * attempt)
    return wrapped


def needed_index(root=DEFAULT_DIR):
    """The index entries this loader uses (labels, camera, simplified models,
    object poses & the reference photo of every scene), cached in index.json
    so the 30 MB table of contents is only read once."""
    path = os.path.join(root, "index.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {k: tuple(v) for k, v in json.load(f).items()}
    keep = {n: e for n, e in remote_index().items()
            if n == _OBJECTS + LABEL_FILE or n == CAMERA_FILE or "/simplified/" in n
            or n.endswith(f"object_pose_wrt_{REFERENCE_VIEW}.json")
            or n.endswith(f"rgb_raw/{REFERENCE_VIEW}.jpg")}
    os.makedirs(root, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(keep, f)
    return keep


def _cached(path, make):
    """Bytes of `path`, creating it with make() the first time."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = make()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def fetch_labels(root=DEFAULT_DIR, index=None, fetch=None):
    path = os.path.join(root, LABEL_FILE)
    if not os.path.exists(path):
        index = index or needed_index(root)
        fetch = fetch or retrying(HttpRangeFile(ZIP_URL)._fetch)
        os.makedirs(root, exist_ok=True)
        with open(path, "wb") as f:
            f.write(read_member(fetch, index[_OBJECTS + LABEL_FILE]))
    return path


# ---- finding each object in a scene photo ----------------------------------------------
def mesh_vertices(obj_text, keep_every=None):
    """Corner points of a 3D model in .obj format: lines "v x y z" (mm).
    By default about 1,000 evenly spaced points are kept: plenty for a box."""
    points = [line.split()[1:4] for line in obj_text.splitlines() if line.startswith("v ")]
    return np.array(points[::keep_every or max(1, len(points) // 1000)], dtype=float)


def project(points, pose, camera):
    """Where 3D model points land in the colour photo, in pixels.
    pose: 4x4 matrix placing the model in the reference (depth) camera's
    frame. The colour camera sits a few cm from the depth camera; color_R &
    color_t move points between the two. Then the usual pinhole projection
    with the lens's radial distortion (the photos are the raw ones)."""
    pose = np.asarray(pose, float)
    in_depth = points @ pose[:3, :3].T + pose[:3, 3]
    in_colour = in_depth @ np.asarray(camera["color_R"], float) + np.asarray(camera["color_t"], float).ravel()
    k = np.asarray(camera["color_K"], float)
    x, y = in_colour[:, 0] / in_colour[:, 2], in_colour[:, 1] / in_colour[:, 2]
    r2 = x * x + y * y
    k1, k2 = camera["distort_para_color"][:2]
    bend = 1 + k1 * r2 + k2 * r2 * r2
    return np.stack([k[0, 0] * x * bend + k[0, 2], k[1, 1] * y * bend + k[1, 2]], axis=1)


def box_of(pixels):
    return (float(pixels[:, 0].min()), float(pixels[:, 1].min()),
            float(pixels[:, 0].max()), float(pixels[:, 1].max()))


def _area(b):
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def _overlap(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def cleanliness(boxes, width, height):
    """For each box: (share of it inside the photo) - (share covered by the
    worst-overlapping other box). 1.0 = fully visible with nothing near it."""
    out = []
    for i, b in enumerate(boxes):
        inside = _overlap(b, (0, 0, width, height)) / max(_area(b), 1e-9)
        worst = max([_overlap(b, o) / max(_area(b), 1e-9) for j, o in enumerate(boxes) if j != i] or [0.0])
        out.append(inside - worst)
    return out


def pick_views(scene_boxes, width=1920, height=1080):
    """scene_boxes: {scene: {object id: box}}. Returns {object id: (scene,
    box, cleanliness)} choosing each object's cleanest scene (ties: the first
    scene by name, so the choice is repeatable)."""
    best = {}
    for scene in sorted(scene_boxes):
        ids = sorted(scene_boxes[scene])
        scores = cleanliness([scene_boxes[scene][i] for i in ids], width, height)
        for oid, s in zip(ids, scores):
            if oid not in best or s > best[oid][2] + 1e-9:
                best[oid] = (scene, scene_boxes[scene][oid], s)
    return best


def padded(box, width, height, margin=0.15):
    """The box grown by `margin` of its size on each side, kept inside the photo."""
    mx, my = margin * (box[2] - box[0]), margin * (box[3] - box[1])
    return (max(int(box[0] - mx), 0), max(int(box[1] - my), 0),
            min(int(box[2] + mx) + 1, width), min(int(box[3] + my) + 1, height))


def fetch_views(root=DEFAULT_DIR, log=print, workers=4):
    """Write one crop per object to views/. Returns {object id: file path}."""
    from PIL import Image
    views_dir = os.path.join(root, "views")
    record_path = os.path.join(views_dir, "views.json")
    if os.path.exists(record_path):
        with open(record_path, encoding="utf-8") as f:
            return {oid: os.path.join(views_dir, oid + ".jpg") for oid in json.load(f)}
    index = needed_index(root)
    fetch = retrying(HttpRangeFile(ZIP_URL)._fetch)
    fetch_labels(root, index, fetch)
    cache = os.path.join(root, "cache")   # so an interrupted run picks up where it stopped

    def get(member):
        return _cached(os.path.join(cache, member.replace("/", "__")),
                       lambda: read_member(fetch, index[member]))

    def points_of(oid):
        # Keep about 1,000 corner points of the model: enough for a box.
        text = _cached(os.path.join(cache, oid + ".points.json"), lambda: json.dumps(mesh_vertices(
            read_member(fetch, index[f"{_OBJECTS}simplified/{oid}_simplified.obj"]).decode()).tolist()).encode())
        return np.array(json.loads(text))

    def in_parallel(function, items):
        # The server answers each request slowly, so a few are kept in flight
        # at once (few enough to stay well inside its rate limit).
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            return list(pool.map(function, items))

    camera = json.loads(get(CAMERA_FILE))
    ids = [r.object_id for r in load(root)]
    log(f"reading {len(ids)} simplified 3D models")
    points = dict(zip(ids, in_parallel(points_of, ids)))
    scenes = sorted({n.split("/")[2] for n in index if n.startswith(_SCENES + "scene_")})
    log(f"reading object poses of {len(scenes)} scenes")
    pose_files = [f"{_SCENES}{scene}/object_pose_wrt_{REFERENCE_VIEW}.json" for scene in scenes]
    scene_boxes = {}
    for scene, text in zip(scenes, in_parallel(get, pose_files)):
        poses = json.loads(text)
        scene_boxes[scene] = {p["Model"]: box_of(project(points[p["Model"]], p["trans"], camera))
                              for p in poses if p["Model"] in points}
    chosen = pick_views(scene_boxes)
    os.makedirs(views_dir, exist_ok=True)
    in_parallel(get, sorted({f"{_SCENES}{chosen[oid][0]}/rgb_raw/{REFERENCE_VIEW}.jpg" for oid in chosen}))
    photos, record = {}, {}
    for oid in ids:
        if oid not in chosen:
            continue
        scene, box, clean = chosen[oid]
        if scene not in photos:
            data = get(f"{_SCENES}{scene}/rgb_raw/{REFERENCE_VIEW}.jpg")
            photos[scene] = Image.open(io.BytesIO(data)).convert("RGB")
        photo = photos[scene]
        photo.crop(padded(box, *photo.size)).save(os.path.join(views_dir, oid + ".jpg"), quality=92)
        record[oid] = {"scene": scene, "box": [round(v, 1) for v in box], "cleanliness": round(clean, 3)}
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    log(f"wrote {len(record)} crops from {len(photos)} scene photos "
        f"({len(ids) - len(record)} objects appear in no scene)")
    return {oid: os.path.join(views_dir, oid + ".jpg") for oid in record}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true", help="download the label table first")
    ap.add_argument("--fetch-views", action="store_true", help="also cut one photo per object")
    a = ap.parse_args()
    if a.fetch_views:
        fetch_views(a.dir)
    elif a.fetch:
        fetch_labels(a.dir)
    recs = load(a.dir)
    kg = np.array([r.values["mass"] for r in recs])
    box = np.array([r.values["density_kg_m3"] for r in recs])
    scan = np.array([r.values["mass"] / r.values["volume_m3"] for r in recs])
    print(f"{len(recs)} objects; mass {kg.min():.3f} to {kg.max():.3f} kg, median {np.median(kg):.3f}")
    print(f"median mass / bounding box {np.median(box):.0f} kg/m^3; median mass / scanned volume {np.median(scan):.0f}")
    print(f"flagged multipack: {sum(r.info['multipack'] == 'True' for r in recs)}; "
          f"flagged YCB look-alike: {sum(r.info['ycb_lookalike'] == 'True' for r in recs)}")
    for c in sorted({r.info["class"] for r in recs}):
        group = [r for r in recs if r.info["class"] == c]
        print(f"  {c:12s} n={len(group):3d}  median density over box "
              f"{np.median([r.values['density_kg_m3'] for r in group]):5.0f}")


if __name__ == "__main__":
    main()
