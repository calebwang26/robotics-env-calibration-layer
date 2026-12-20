"""Scoring surface recognition (B24): is the named surface the true one?

This file is plain bookkeeping: which photos are in each test set, what the
true surface of each is, & how a SurfaceEstimate is compared with it. It
makes no API calls; `run.py` does that & hands the answers here.

Three levels of "right", from strict to loose:

  material  the exact material-table entry ("carpet")
  category  that entry's category in materials.csv ("fabric")
  class     its kind of surface ("fibrous"): what the friction table mostly
            needs when it has no row for the exact pair

A truth can be missing at the stricter levels: MINC's "metal" has no generic
table entry, so it is scored at category & class level only.

Ranking used for top-k: materials in the estimate's own order; categories by
the summed confidence of their candidates; classes by class confidence. An
estimate that names nothing is wrong at every level.
"""

import collections
import csv
import os
from dataclasses import dataclass

from eval.answer_keys.mapping import load_mapping
from eval.surface import fetch
from physest import materials
from physest.datasets import idpp, nerf2physics

MINC_MAPPING = os.path.join(os.path.dirname(__file__), "minc_mapping.csv")
LEVELS = ("material", "category", "class")
NONE = "(none)"   # how "named nothing" is shown in a confusion table

# Truths that have a surface class but no table entry. NeRF2Physics' table is
# "a wood-grain office table top; laminate or veneered wood cannot be told
# from a photo" (friction_mapping.csv): either way it is a hard surface.
CLASS_ONLY = {("nerf2physics", "table"): "hard"}


@dataclass(frozen=True)
class Truth:
    material: str | None
    category: str | None
    surface_class: str | None

    def at(self, level):
        return {"material": self.material, "category": self.category,
                "class": self.surface_class}[level]


@dataclass(frozen=True)
class Item:
    """One photo to be asked about, with its true surface."""

    dataset: str                  # "idpp", "nerf2physics", "minc"
    id: str                       # unique within the dataset
    name: str                     # the dataset's own word for the surface
    image: str                    # local path
    mark: tuple[float, float] | None
    truth: Truth


def truth_of(table, material=None, surface_class=None, category=None):
    """A Truth from a table entry (or, with no entry, from what is given)."""
    if material:
        m = table.lookup(material)
        return Truth(m.name, m.category, m.surface_class)
    return Truth(None, category or None, surface_class or None)


# ---- the test sets ---------------------------------------------------------------
def mapping_truth(mapping, table, dataset, name):
    """Truth for an IDPP or NeRF2Physics surface, from friction_mapping.csv."""
    row = mapping[(dataset, "surface", name)]
    return truth_of(table, row.material, CLASS_ONLY.get((dataset, name)))


def idpp_items(frames_dir=fetch.IDPP_FRAMES, mapping=None, table=None):
    """One item per fetched IDPP frame (one clip per object, surface & camera)."""
    table = table or materials.default_table()
    mapping = mapping or load_mapping()
    out = []
    for file in sorted(os.listdir(frames_dir)):
        if not file.endswith(".jpg"):
            continue
        clip = file[:-4]
        _obj, surface, _camera, _take = idpp.parse_clip_id(clip)
        out.append(Item("idpp", clip, surface, os.path.join(frames_dir, file), None,
                        mapping_truth(mapping, table, "idpp", surface)))
    return out


def nerf2physics_items(labels_dir=nerf2physics.DEFAULT_DIR, mapping=None, table=None):
    """The six labelled points, each marked at its pixel."""
    from PIL import Image
    table = table or materials.default_table()
    mapping = mapping or load_mapping()
    out = []
    for r in nerf2physics.load_friction(labels_dir):
        path = fetch.nerf_frame_path(r)
        with Image.open(path) as im:
            width, height = im.size
        # i is the column & j the row (docs/answer_keys.md, NeRF2Physics).
        mark = (int(r.info["pixel_column_i"]) / width, int(r.info["pixel_row_j"]) / height)
        out.append(Item("nerf2physics", r.object_id, r.label, path, mark,
                        mapping_truth(mapping, table, "nerf2physics", r.label)))
    return out


def load_minc_mapping(path=MINC_MAPPING, table=None):
    """{MINC label: Truth}. Every row needs a reason & must agree with the table."""
    table = table or materials.default_table()
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["reason"].strip():
                raise ValueError(f"{path}: '{row['minc_label']}' has no reason")
            truth = truth_of(table, row["material"].strip(), row["surface_class"].strip(),
                             row["category"].strip())
            if (truth.category, truth.surface_class) != (row["category"].strip(),
                                                         row["surface_class"].strip()):
                raise ValueError(f"{path}: '{row['minc_label']}' disagrees with the table: "
                                 f"{truth} against {row}")
            out[row["minc_label"].strip()] = truth
    return out


def minc_items(minc_dir=fetch.MINC_DIR, table=None):
    """The fetched MINC patches, each marked at its centre (where its label applies)."""
    truths = load_minc_mapping(table=table)
    out = []
    with open(os.path.join(minc_dir, "index.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(Item("minc", row["file"][:-4], row["minc_label"],
                            os.path.join(minc_dir, row["file"]), (0.5, 0.5),
                            truths[row["minc_label"]]))
    return out


# ---- comparing an answer with the truth -------------------------------------------
def ranked(estimate, level, table=None):
    """The estimate's answers at one level, best first (None estimate -> [])."""
    if estimate is None:
        return []
    if level == "material":
        return [c.material for c in estimate.candidates]
    if level == "class":
        return [name for name, _ in estimate.classes]
    table = table or materials.default_table()
    by_category = collections.defaultdict(float)
    for c in estimate.candidates:
        by_category[table.lookup(c.material).category] += c.confidence
    return [k for k, _ in sorted(by_category.items(), key=lambda kv: (-kv[1], kv[0]))]


def accuracy(pairs, level, k, table=None):
    """(hits, n): how often the truth is in the top k, over items that have a
    truth at this level. `pairs` is [(Item, SurfaceEstimate or None), ...]."""
    scored = [(item.truth.at(level), ranked(est, level, table)[:k])
              for item, est in pairs if item.truth.at(level) is not None]
    return sum(1 for truth, top in scored if truth in top), len(scored)


def baseline(items, level, k):
    """(hits, n) for always answering the k most common truths of this set."""
    truths = [i.truth.at(level) for i in items if i.truth.at(level) is not None]
    # most_common breaks ties by first appearance; sort first so it is by name.
    common = [name for name, _ in collections.Counter(sorted(truths)).most_common(k)]
    return sum(1 for t in truths if t in common), len(truths)


def confusion(pairs, level="category", table=None):
    """{truth: Counter(top-1 answer)} over items with a truth at this level."""
    out = collections.defaultdict(collections.Counter)
    for item, est in pairs:
        truth = item.truth.at(level)
        if truth is None:
            continue
        top = ranked(est, level, table)[:1]
        out[truth][top[0] if top else NONE] += 1
    return dict(out)


# ---- markdown ----------------------------------------------------------------------
def _share(hits, n):
    return "-" if not n else f"{hits}/{n} ({hits / n:.0%})"


def accuracy_table(pairs, table=None):
    items = [item for item, _ in pairs]
    lines = ["| level | scored | top-1 | top-3 | baseline top-1 | baseline top-3 |",
             "|---|---|---|---|---|---|"]
    for level in LEVELS:
        h1, n = accuracy(pairs, level, 1, table)
        h3, _ = accuracy(pairs, level, 3, table)
        b1, _ = baseline(items, level, 1)
        b3, _ = baseline(items, level, 3)
        lines.append(f"| {level} | {n} | {_share(h1, n)} | {_share(h3, n)} | "
                     f"{_share(b1, n)} | {_share(b3, n)} |")
    return "\n".join(lines)


def confusion_table(pairs, level="category", table=None):
    conf = confusion(pairs, level, table)
    answers = sorted({a for row in conf.values() for a in row}, key=lambda a: (a == NONE, a))
    lines = [f"| true {level} ↓ / answered → | " + " | ".join(answers) + " | n |",
             "|---|" + "---|" * (len(answers) + 1)]
    for truth in sorted(conf):
        row = conf[truth]
        cells = [(f"**{row[a]}**" if a == truth else str(row[a])) if row[a] else "" for a in answers]
        lines.append(f"| {truth} | " + " | ".join(cells) + f" | {sum(row.values())} |")
    return "\n".join(lines)


def by_name_table(pairs, table=None):
    """One row per dataset surface name: how many photos were right at each level."""
    groups = collections.defaultdict(list)
    for item, est in pairs:
        groups[item.name].append((item, est))
    lines = ["| surface (dataset's word) | truth: material / category / class | photos | "
             "material top-1 | category top-1 | class top-1 | most common top answer |",
             "|---|---|---|---|---|---|---|"]
    for name in sorted(groups):
        g = groups[name]
        t = g[0][0].truth
        tops = collections.Counter((ranked(e, "material")[:1] or [NONE])[0] for _, e in g)
        cells = []
        for level in LEVELS:
            h, n = accuracy(g, level, 1, table)
            cells.append("not scored" if not n else f"{h}/{n}")
        lines.append(f"| {name} | {t.material or '-'} / {t.category or '-'} / "
                     f"{t.surface_class or '-'} | {len(g)} | " + " | ".join(cells) +
                     f" | {tops.most_common(1)[0][0]} ({tops.most_common(1)[0][1]}) |")
    return "\n".join(lines)
