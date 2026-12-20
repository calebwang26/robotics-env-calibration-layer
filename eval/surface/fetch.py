"""Fetch the photos the support-surface check (B24) is scored on.

    uv run --locked python -m eval.surface.fetch            # all three sets
    uv run --locked python -m eval.surface.fetch --only minc

Everything lands under the git-ignored `data/`, each set in its own folder,
& is treated as untrusted data: files are only ever opened as images or
video, never executed or unpickled.

  data/idpp_clips/       one .mp4 per chosen IDPP clip (range requests into the
                         authors' zips on Hugging Face; about 3 MB a clip)
  data/idpp_frames/      the LAST frame of each clip as a .jpg (needs `ffmpeg`
                         on the PATH; it is a system tool, not a Python package)
  data/nerf2physics_frames/   the frames named in friction_measurements.csv
  data/minc2500/         MINC-2500 test patches + index.csv

Which images are taken is fixed by rule, not by looking at them:

  IDPP    every labelled clip that has a released plain ("_rgb") video is
          grouped by (object, surface, camera); the lowest take number of
          each group is used.
  NeRF2Physics   the six frames its friction file names.
  MINC    the first PER_CLASS test rows of each class in MINC_CLASSES, in
          the order the dataset stores them.

Sources & licences (checked on 2026-12-20; see RESULTS.md, "B24"):
  IDPP    https://huggingface.co/datasets/Oliver-Ma/IDPP-Data (card: Apache-2.0)
  NeRF2Physics   https://github.com/ajzhai/NeRF2Physics (data licence not stated)
  MINC-2500      Bell, Upchurch, Snavely & Bala, CVPR 2015,
          https://opensurfaces.cs.cornell.edu/publications/minc/ : "The
          annotations are licensed under a Creative Commons Attribution 4.0
          International License. The photos have their own licenses." Read
          through the Hugging Face copy mcimpoi/minc-2500_split_1 (its card
          says cc-by-4.0), one row at a time, so nothing large is downloaded.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

from physest.datasets import idpp, nerf2physics
from physest.datasets.remote import HEADERS, download, fetch_zip_members, open_remote_zip

IDPP_ZIPS = (
    "friction_absolute/7.18_friction_test3_rgb_seg_videos_152frames_abs_test.zip",
    "friction_absolute/7.18_friction_test3_rgb_seg_videos_152frames_abs_train.zip",
    "friction_relative/7.18_friction_test3_rgb_seg_videos_152frames_relative_test.zip",
    "friction_relative/7.18_friction_test3_rgb_seg_videos_152frames_relative_train.zip",
)
IDPP_CLIPS = "data/idpp_clips"
IDPP_FRAMES = "data/idpp_frames"
NERF_FRAMES = "data/nerf2physics_frames"

MINC_DIR = "data/minc2500"
MINC_DATASET = "mcimpoi/minc-2500_split_1"
MINC_ROWS_API = "https://datasets-server.huggingface.co/rows"
# The 23 MINC labels in the dataset's own order (its `label` is an index into this).
MINC_LABELS = ("brick", "carpet", "ceramic", "fabric", "foliage", "food", "glass", "hair",
               "leather", "metal", "mirror", "other", "painted", "paper", "plastic",
               "polishedstone", "skin", "sky", "stone", "tile", "wallpaper", "water", "wood")
# The ones that can be a support surface. Left out: foliage, food, hair,
# mirror, other, painted (walls), skin, sky, wallpaper, water.
MINC_CLASSES = ("brick", "carpet", "ceramic", "fabric", "glass", "leather", "metal", "paper",
                "plastic", "polishedstone", "stone", "tile", "wood")
MINC_PER_LABEL = 250   # the test split holds 250 rows per label, sorted by label
PER_CLASS = 15


# ---- IDPP ------------------------------------------------------------------------
def clip_id_of(member):
    """Zip member name -> clip id, or None if it is not a plain clip video.

    The absolute zips name clips "<clip id>_rgb.mp4"; the relative zips use
    longer names that END in the same thing (see physest/datasets/idpp.py).
    """
    base = member.rsplit("/", 1)[-1]
    if not base.endswith("_rgb.mp4"):
        return None
    parts = base[:-len("_rgb.mp4")].split("_")
    return "_".join(parts[-4:]) if len(parts) >= 4 else None


def choose_clips(available):
    """{clip id: anything} -> the clip ids to use, by the rule in the docstring."""
    groups = {}
    for clip in available:
        obj, surface, camera, take = idpp.parse_clip_id(clip)
        groups.setdefault((obj, surface, camera), []).append((int(take), clip))
    return sorted(min(takes)[1] for takes in groups.values())


def last_frame(video, image):
    """Write the last frame of a video as a JPEG, with ffmpeg."""
    if os.path.exists(image):
        return
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not installed; it is needed to take frames from the "
                         "IDPP clips (macOS: brew install ffmpeg)")
    os.makedirs(os.path.dirname(image), exist_ok=True)
    # -sseof -0.5 starts half a second before the end; -update 1 keeps
    # overwriting one file, so what is left is the final frame.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.5", "-i", video,
                    "-update", "1", "-q:v", "2", image], check=True)


def fetch_idpp(labels_dir=idpp.DEFAULT_DIR):
    with open(os.path.join(labels_dir, idpp.LABEL_FILE), encoding="utf-8") as f:
        labelled = set(json.load(f))
    where = {}   # clip id -> (zip url, member), first zip that has it
    for rel in IDPP_ZIPS:
        url = f"{idpp.HF_BASE}/{rel}"
        zf, _raw = open_remote_zip(url)
        with zf:
            for info in zf.infolist():
                clip = clip_id_of(info.filename)
                if clip in labelled and clip not in where:
                    where[clip] = (url, info.filename)
    chosen = choose_clips(where)
    by_zip = {}
    for clip in chosen:
        url, member = where[clip]
        by_zip.setdefault(url, {})[member] = f"{clip}_rgb.mp4"
    for url, members in by_zip.items():
        fetch_zip_members(url, members, IDPP_CLIPS, max_member_mb=60)
    for clip in chosen:
        last_frame(os.path.join(IDPP_CLIPS, f"{clip}_rgb.mp4"),
                   os.path.join(IDPP_FRAMES, f"{clip}.jpg"))
    print(f"IDPP: {len(where)} labelled clips have a video; {len(chosen)} chosen "
          f"(one per object, surface & camera); frames in {IDPP_FRAMES}")
    return chosen


# ---- NeRF2Physics ----------------------------------------------------------------
def nerf_frame_path(record):
    """Local path of the frame a NeRF2Physics friction record points at."""
    return os.path.join(NERF_FRAMES, record.info["scene"],
                        os.path.basename(record.files["image"]))


def fetch_nerf2physics(labels_dir=nerf2physics.DEFAULT_DIR):
    members = {}
    for r in nerf2physics.load_friction(labels_dir):
        member = f"{nerf2physics.ZIP_ROOT}/{r.files['image']}"
        members[member] = os.path.relpath(nerf_frame_path(r), NERF_FRAMES)
    fetch_zip_members(nerf2physics.ZIP_URL, members, NERF_FRAMES, max_member_mb=20)
    print(f"NeRF2Physics: {len(members)} frame(s) in {NERF_FRAMES}")


# ---- MINC-2500 -------------------------------------------------------------------
def _get_json(url, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            # 429 = slow down; 5xx = the rows service is warming up. Wait & retry.
            if e.code not in (429, 500, 502, 503, 504) or attempt == attempts:
                raise
            time.sleep(10 * attempt)


def fetch_minc(per_class=PER_CLASS):
    os.makedirs(MINC_DIR, exist_ok=True)
    index = []
    for name in MINC_CLASSES:
        label = MINC_LABELS.index(name)
        query = urllib.parse.urlencode({
            "dataset": MINC_DATASET, "config": "default", "split": "test",
            "offset": label * MINC_PER_LABEL, "length": per_class})
        page = _get_json(f"{MINC_ROWS_API}?{query}")
        names = next(f for f in page["features"] if f["name"] == "label")["type"]["names"]
        if tuple(names) != MINC_LABELS:
            raise SystemExit(f"MINC label names changed: {names}")
        for row in page["rows"]:
            if row["row"]["label"] != label:
                # The rule relies on the split being sorted by label; stop if not.
                raise SystemExit(f"row {row['row_idx']} has label {row['row']['label']}, "
                                 f"expected {label} ({name}): the split is not sorted as assumed")
            path = os.path.join(MINC_DIR, f"{name}_{row['row_idx']:05d}.jpg")
            download(row["row"]["image"]["src"], path, max_mb=5)
            index.append({"file": os.path.basename(path), "row_idx": row["row_idx"],
                          "minc_label": name})
    with open(os.path.join(MINC_DIR, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "row_idx", "minc_label"])
        w.writeheader()
        w.writerows(index)
    print(f"MINC-2500: {len(index)} patches ({per_class} per class) in {MINC_DIR}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=("idpp", "nerf2physics", "minc"), default=None)
    a = ap.parse_args(argv)
    if a.only in (None, "idpp"):
        fetch_idpp()
    if a.only in (None, "nerf2physics"):
        fetch_nerf2physics()
    if a.only in (None, "minc"):
        fetch_minc()


if __name__ == "__main__":
    main()
