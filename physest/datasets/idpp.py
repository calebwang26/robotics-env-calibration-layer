"""IDPP real friction split: measured kinetic friction of objects sliding on surfaces.

What it is: the real-video test split ("test-3") of "Inferring Dynamic Physical
Properties from Video Foundation Models" (Zhan, Ma, Xie & Zisserman, arXiv
2510.02311). Five small objects (plastic disk, LEGO brick, pencil box, paper
box, wooden box) slide across six household surfaces (table, tablecloth,
kitchen paper, plastic paperboard, gray towel, red towel). For each
object-on-surface pair the authors dragged the object at constant speed with a
spring dynamometer (a spring scale that reads force), weighed it, & took

    kinetic friction coefficient = pulling force / weight

Then they filmed the object sliding to a stop on that surface after coming
down a small ramp. So every clip has a measured friction label, & the clip
itself shows the object decelerating, which is the same physics Part A uses.

Why it matters to us: of everything we checked, this is the closest match to
our `friction` parameter: a whole object, sliding, on a flat surface, with the
coefficient measured directly. Its limits: 28 object-surface pairs only, the
paper gives no repeat count or error bar, & one coefficient per pair is
assigned to every clip of that pair.

Label file: `bounce_analysis_results.json`, shipped inside each real-friction
zip. It maps a clip id to {"gt_restitution": value}. THE KEY NAME IS WRONG in
the released file: the values are friction coefficients (0.105 to 0.544,
matching the range the paper quotes for friction: pencil box on plastic
paperboard to LEGO on gray towel). The name was evidently left over from the
bouncing-ball split. This loader reads the key but calls the value friction.

Clip id format: <object>_<surface>_<camera>_<take>, e.g. "lego_gray-towel_c1_2".
Videos are named <clip id>_rgb.mp4 (plain video) & <clip id>_red2.mp4 (same
video with the object circled in red). Not every labelled clip has a released
video: the two `friction_absolute` real zips hold 52 of the 105, the two
`friction_relative` real zips add 17 more (under longer file names that end
in the same <clip id>_rgb.mp4), & 36 labelled ids have no video at all.

Licence: the Hugging Face dataset card says Apache-2.0; the paper says the
datasets are released under CC BY 4.0. Both allow our use with credit.

Usage:
    uv run python -m physest.datasets.idpp --fetch   # labels only (~1 MB transfer)
    uv run python -m physest.datasets.idpp
"""

import argparse
import collections
import json
import os

from physest.datasets.answer_keys import AnswerKey
from physest.datasets.remote import fetch_zip_members

HF_BASE = "https://huggingface.co/datasets/Oliver-Ma/IDPP-Data/resolve/main/video_zips"
# The smallest zip that carries the label file (196 MB of videos; we read 7 KB).
LABEL_ZIP = "friction_absolute/7.18_friction_test3_rgb_seg_videos_152frames_abs_test.zip"
LABEL_FILE = "bounce_analysis_results.json"
DEFAULT_DIR = "data/idpp_friction"

_HOW = ("measured: spring dynamometer pulling the object at constant speed, friction "
        "force divided by the object's weight (IDPP paper, section 3.1.3)")


def parse_clip_id(clip_id):
    """"lego_gray-towel_c1_2" -> ("lego", "gray-towel", "c1", "2").

    Object & surface names use hyphens inside ("paper-box", "gray-towel"), so
    the underscore always separates the four fields.
    """
    parts = clip_id.split("_")
    if len(parts) != 4:
        raise ValueError(f"unexpected clip id {clip_id!r}: want object_surface_camera_take")
    return tuple(parts)


def load(root=DEFAULT_DIR):
    """One AnswerKey per labelled clip, with values["friction"]."""
    with open(os.path.join(root, LABEL_FILE), encoding="utf-8") as f:
        labels = json.load(f)
    records = []
    for clip_id in sorted(labels):
        obj, surface, camera, take = parse_clip_id(clip_id)
        entry = labels[clip_id]
        if list(entry) != ["gt_restitution"]:
            # If the authors ever fix the key name we want to notice, not guess.
            raise ValueError(f"{clip_id}: expected only the (misnamed) key "
                             f"'gt_restitution', got {sorted(entry)}")
        records.append(AnswerKey(
            dataset="idpp", object_id=clip_id, label=f"{obj} on {surface}",
            values={"friction": float(entry["gt_restitution"])}, how={"friction": _HOW},
            info={"friction_kind": "kinetic", "object": obj, "counter_surface": surface,
                  "camera": camera, "take": take},
            files={"video": f"{clip_id}_rgb.mp4"}))
    return records


def pairs(records):
    """Collapse clips to one entry per (object, surface): {pair: friction}.

    Every clip of a pair carries the same coefficient (it was measured once
    per pair, not once per clip). This checks that & returns the 28 numbers,
    which is the honest sample size for any error statistic.
    """
    by_pair = collections.defaultdict(set)
    for r in records:
        by_pair[(r.info["object"], r.info["counter_surface"])].add(r.values["friction"])
    mixed = {p: v for p, v in by_pair.items() if len(v) != 1}
    if mixed:
        raise ValueError(f"clips of one pair disagree on friction: {mixed}")
    return {p: next(iter(v)) for p, v in sorted(by_pair.items())}


def fetch_labels(root=DEFAULT_DIR):
    """Pull the label JSON out of the remote zip without downloading the videos."""
    folder = os.path.basename(LABEL_ZIP)[:-len(".zip")]
    return fetch_zip_members(f"{HF_BASE}/{LABEL_ZIP}", {f"{folder}/{LABEL_FILE}": LABEL_FILE}, root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true", help="download the label file first")
    a = ap.parse_args()
    if a.fetch:
        fetch_labels(a.dir)
    recs = load(a.dir)
    table = pairs(recs)
    print(f"{len(recs)} labelled clips, {len(table)} object-surface pairs")
    for (obj, surface), mu in table.items():
        print(f"  {mu:.3f}  {obj} on {surface}")
