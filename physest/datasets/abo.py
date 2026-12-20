"""Turn ABO listing metadata into a clean table of (object, mass, size) examples.

Why this exists: the Part B mass predictor (tracker item B7) learns "how heavy
is this object for its size" from examples where the answer is known. ABO
(Amazon Berkeley Objects) has ~148k product listings, & some of them carry an
item weight & three item dimensions. This module keeps those, converts
everything to SI units (kg & meters), throws away rows that are clearly
broken, & adds two computed columns:

    bbox_volume_m3  = length * width * height   (volume of the bounding box)
    density_kg_m3   = weight / bbox_volume      ("effective density")

Effective density is the predictor's target. It is not the density of the
material: a hollow mug or a chair fills only part of its bounding box, so the
number is usually far below the material's density.

It also marks the 500 objects of the ABO-500 benchmark (the test set that
NeRF2Physics & PUGS report mass error on). Those must never be trained on, or
our numbers on that benchmark would be meaningless. The default output leaves
them out.

Steps, in the order the code runs them:
    read_listings   read the gzipped JSON-lines files, one product per line
    parse_listing   one product -> a clean row, or the reason it was dropped
    build_table     all products -> rows + counts, one row per item id
    training_rows   rows minus the ABO-500 benchmark objects
    format_report   the stats report that the command line prints

Usage (after `uv run python -m physest.datasets.abo_download`):
    uv run python -m physest.datasets.abo --dir data/abo --out data/abo/abo_clean.csv
"""

import argparse
import collections
import csv
import gzip
import json
import os
from dataclasses import dataclass

import numpy as np

from physest.datasets.abo_download import listing_files

# ---- unit conversion --------------------------------------------------------
# Multiply a value in the named unit by the factor to get SI. The names are the
# exact strings ABO uses. Pounds, ounces, inches & feet are defined exactly in
# terms of SI (1 lb = 0.45359237 kg, 1 in = 0.0254 m), so nothing is rounded.
WEIGHT_TO_KG = {
    "kilograms": 1.0,
    "grams": 1e-3,
    "milligrams": 1e-6,
    "pounds": 0.45359237,
    "ounces": 0.45359237 / 16,
}
LENGTH_TO_M = {
    "meters": 1.0,
    "centimeters": 1e-2,
    "millimeters": 1e-3,
    "micrometer": 1e-6,
    "inches": 0.0254,
    "feet": 0.3048,
}


def to_kg(value, unit):
    """Convert a weight to kilograms. Raises KeyError for a unit we don't know,
    so a new unit is never silently treated as something else."""
    return float(value) * WEIGHT_TO_KG[unit]


def to_m(value, unit):
    """Convert a length to meters. Raises KeyError for an unknown unit."""
    return float(value) * LENGTH_TO_M[unit]


# ---- what counts as "obviously broken" ----------------------------------------
@dataclass(frozen=True)
class Limits:
    """Rows outside these ranges are dropped. The ranges are deliberately wide:
    they remove values that cannot be real, not values that are merely unusual.
    Unusual-but-possible rows stay in, & show up in the report's percentiles.
    """

    # Weight. Under 1 g is lighter than a paperclip; in the data these are
    # placeholders & unit slips. Over 500 kg is heavier than any household
    # product (a large sofa or loaded cabinet is 100 to 200 kg).
    min_kg: float = 0.001
    max_kg: float = 500.0
    # Each of the three dimensions. Under 1 mm is thinner than a sheet of card
    # (the data has many 0.0001 m placeholders). Over 5 m is longer than a room;
    # the biggest real items (large rugs, sectional sofas) are 3 to 4 m.
    min_m: float = 0.001
    max_m: float = 5.0
    # Effective density = weight / bounding-box volume. Air is 1.2 kg/m^3, so a
    # solid object whose box is "lighter than air" has a wrong weight or size.
    # Osmium, the densest element, is 22,590 kg/m^3, & the real object can't be
    # denser than the material filling its whole box.
    min_density: float = 1.0
    max_density: float = 23000.0


# Reasons a listing is dropped, in the order they are checked. A listing is
# counted under the FIRST reason that applies.
REASONS = [
    "no item weight",
    "missing a dimension",
    "unknown unit",
    "zero or negative value",
    "weight out of range",
    "dimension out of range",
    "density out of range",
    "no main image",
    "duplicate item id",
]

COLUMNS = [
    "item_id", "domain_name", "product_type", "name",
    "weight_kg", "length_m", "width_m", "height_m",
    "bbox_volume_m3", "density_kg_m3",
    "main_image_id", "material", "color", "fabric_type", "finish_type",
    "abo500_split",
]
_FLOAT_COLUMNS = ["weight_kg", "length_m", "width_m", "height_m",
                  "bbox_volume_m3", "density_kg_m3"]


# ---- reading text fields ----------------------------------------------------
def _is_english(entry):
    return str(entry.get("language_tag", "")).startswith("en")


def pick_text(entries):
    """ABO stores text as a list of {"language_tag", "value"} in many languages.
    Return one value: US English if present, else any English, else the first."""
    entries = [e for e in entries or [] if isinstance(e, dict) and e.get("value")]
    if not entries:
        return ""
    for wanted in (lambda e: e.get("language_tag") == "en_US", _is_english):
        for e in entries:
            if wanted(e):
                return str(e["value"])
    return str(entries[0]["value"])


def all_text(entries):
    """Like pick_text, but for fields with several values (a product can list
    several materials). Returns the distinct English values joined by " | ",
    or every distinct value if none is English."""
    entries = [e for e in entries or [] if isinstance(e, dict) and e.get("value")]
    english = [e for e in entries if _is_english(e)]
    values = []
    for e in english or entries:
        v = str(e["value"]).strip()
        if v and v not in values:
            values.append(v)
    return " | ".join(values)


# ---- one listing -> one row -------------------------------------------------
def parse_listing(d, limits=Limits()):
    """One ABO product (a dict) -> (row, None) if usable, else (None, reason).

    Does every check except "duplicate item id", which needs to see the other
    listings (see build_table).
    """
    weights = d.get("item_weight") or []
    if not weights or weights[0].get("value") is None:
        return None, "no item weight"
    dims = d.get("item_dimensions") or {}
    sides = [dims.get(k) or {} for k in ("length", "width", "height")]
    if any(s.get("value") is None for s in sides):
        return None, "missing a dimension"

    # We convert from the value & unit the seller entered, not from ABO's
    # "normalized_value" (always pounds & inches), so the conversion is ours &
    # is covered by the tests.
    try:
        kg = to_kg(weights[0]["value"], weights[0].get("unit"))
        length, width, height = (to_m(s["value"], s.get("unit")) for s in sides)
    except KeyError:
        return None, "unknown unit"

    if kg <= 0 or min(length, width, height) <= 0:
        return None, "zero or negative value"
    if not limits.min_kg <= kg <= limits.max_kg:
        return None, "weight out of range"
    if min(length, width, height) < limits.min_m or max(length, width, height) > limits.max_m:
        return None, "dimension out of range"
    volume = length * width * height
    density = kg / volume
    if not limits.min_density <= density <= limits.max_density:
        return None, "density out of range"
    if not d.get("main_image_id"):
        # The predictor looks at photos, so a product without one is no use.
        return None, "no main image"

    # product_type is a list like [{"value": "CHAIR"}] in the real files, though
    # ABO's README describes it as a plain string. Accept both.
    ptype = d.get("product_type")
    if isinstance(ptype, list):
        ptype = ptype[0].get("value") if ptype and isinstance(ptype[0], dict) else None
    row = {
        "item_id": d["item_id"],
        "domain_name": d.get("domain_name", ""),
        "product_type": ptype or "UNKNOWN",
        "name": pick_text(d.get("item_name")),
        "weight_kg": kg,
        "length_m": length,
        "width_m": width,
        "height_m": height,
        "bbox_volume_m3": volume,
        "density_kg_m3": density,
        "main_image_id": d["main_image_id"],
        "material": all_text(d.get("material")),
        "color": all_text(d.get("color")),
        "fabric_type": all_text(d.get("fabric_type")),
        "finish_type": all_text(d.get("finish_type")),
        "abo500_split": "",
    }
    return row, None


# ---- the ABO-500 benchmark --------------------------------------------------
_ABO500_PATH = os.path.join(os.path.dirname(__file__), "abo500_splits.json")


def load_abo500(path=_ABO500_PATH):
    """Return {item_id: "train" | "val" | "test"} for the 500 benchmark objects.

    The list ships with this package (abo500_splits.json; its "source" field
    says where it came from). "train" & "val" here are the benchmark's own
    splits, used by other papers to tune their methods. For us all 500 are
    off limits for training.
    """
    with open(path, encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    return {item_id: split for split, ids in splits.items() for item_id in ids}


def training_rows(rows):
    """The rows that may be used for training: everything not in ABO-500."""
    return [r for r in rows if not r["abo500_split"]]


# ---- all listings -> table --------------------------------------------------
def read_listings(files):
    """Yield one product dict per line of the gzipped JSON-lines files."""
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def build_table(listings, abo500=None, limits=Limits()):
    """Parse every listing. Returns (rows, counts).

    rows    the usable products, one per item id, with abo500_split filled in.
            Benchmark objects are still included here, only marked; call
            training_rows(rows) to remove them.
    counts  a Counter: "total", "has weight", "has all dimensions", "kept", &
            one entry per drop reason.

    The same product is often listed on several marketplaces (amazon.com,
    amazon.co.uk, ...) under one item id. Only the first usable listing is
    kept, so one physical product can't appear in training twice.
    """
    abo500 = load_abo500() if abo500 is None else abo500
    rows, seen, counts = [], set(), collections.Counter()
    for d in listings:
        counts["total"] += 1
        if d.get("item_weight"):
            counts["has weight"] += 1
        dims = d.get("item_dimensions") or {}
        if all(k in dims for k in ("length", "width", "height")):
            counts["has all dimensions"] += 1
        row, reason = parse_listing(d, limits)
        if row is not None and row["item_id"] in seen:
            row, reason = None, "duplicate item id"
        if row is None:
            counts[reason] += 1
            continue
        seen.add(row["item_id"])
        # Matched on item id alone, so a benchmark object is caught whichever
        # marketplace's listing we happened to keep.
        row["abo500_split"] = abo500.get(row["item_id"], "")
        rows.append(row)
    counts["kept"] = len(rows)
    return rows, counts


# ---- saving & loading the table ---------------------------------------------
def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        # repr() writes floats with full precision, so loading gives back the
        # exact same numbers.
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)


def read_csv(path):
    """Load a table written by write_csv, with the number columns as floats."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in _FLOAT_COLUMNS:
            r[k] = float(r[k])
    return rows


# ---- the stats report -------------------------------------------------------
_PERCENTILES = [0, 1, 5, 25, 50, 75, 95, 99, 100]


def _percentile_line(label, values):
    cells = " ".join(f"{v:10.4g}" for v in np.percentile(values, _PERCENTILES))
    return f"  {label:22s}{cells}"


def format_report(rows, counts, limits=Limits(), top=25):
    """The human-readable summary. rows are build_table's rows (benchmark
    objects included); the distributions are computed on the training rows."""
    total = counts["total"]
    train = training_rows(rows)

    def pct(n, of=total):
        return f"{100 * n / of:5.1f}%" if of else "   n/a"

    out = ["ABO listings -> mass-predictor training table", ""]
    out.append(f"listings in ABO                {total:7d}")
    out.append(f"  with an item weight          {counts['has weight']:7d}  {pct(counts['has weight'])}")
    out.append(f"  with all three dimensions    {counts['has all dimensions']:7d}  {pct(counts['has all dimensions'])}")
    out.append(f"kept (usable, one per item id) {counts['kept']:7d}  {pct(counts['kept'])}")
    n500 = len(rows) - len(train)
    by_split = collections.Counter(r["abo500_split"] for r in rows if r["abo500_split"])
    out.append(f"  of which ABO-500 benchmark   {n500:7d}  "
               f"(train {by_split['train']}, val {by_split['val']}, test {by_split['test']}; "
               "excluded from training)")
    out.append(f"training rows                  {len(train):7d}  {pct(len(train))}")
    out += ["", "dropped, by first reason that applied:"]
    for reason in REASONS:
        out.append(f"  {reason:28s} {counts[reason]:7d}  {pct(counts[reason])}")
    out += ["", "limits used: "
            f"weight {limits.min_kg} to {limits.max_kg} kg; "
            f"each dimension {limits.min_m} to {limits.max_m} m; "
            f"density {limits.min_density} to {limits.max_density} kg/m^3"]
    if not train:
        return "\n".join(out + ["", "no training rows"])

    out += ["", "distributions over training rows (percentiles):",
            "  " + " " * 22 + " ".join(f"{'p' + str(p):>10s}" for p in _PERCENTILES)]
    out.append(_percentile_line("weight (kg)", [r["weight_kg"] for r in train]))
    out.append(_percentile_line("bbox volume (m^3)", [r["bbox_volume_m3"] for r in train]))
    out.append(_percentile_line("density (kg/m^3)", [r["density_kg_m3"] for r in train]))
    out.append(_percentile_line("longest side (m)",
                                [max(r["length_m"], r["width_m"], r["height_m"]) for r in train]))

    cats = collections.Counter(r["product_type"] for r in train).most_common()
    top10 = sum(n for _, n in cats[:10])
    out += ["", f"categories: {len(cats)} product types; the 10 largest hold "
            f"{pct(top10, len(train)).strip()} of training rows; "
            f"{sum(1 for _, n in cats if n < 10)} types have fewer than 10 rows",
            f"top {min(top, len(cats))} product types (rows, share, median density kg/m^3):"]
    for name, n in cats[:top]:
        med = np.median([r["density_kg_m3"] for r in train if r["product_type"] == name])
        out.append(f"  {name:34s} {n:6d}  {pct(n, len(train))}  {med:8.0f}")
    filled = {k: sum(1 for r in train if r[k]) for k in ("material", "color", "fabric_type", "finish_type")}
    out += ["", "training rows with optional fields filled in: "
            + ", ".join(f"{k} {pct(n, len(train)).strip()}" for k, n in filled.items())]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="data/abo", help="where abo_download put the data")
    ap.add_argument("--out", default="data/abo/abo_clean.csv",
                    help="where to write the table ('' to only print the report)")
    ap.add_argument("--keep-abo500", action="store_true",
                    help="also write the ABO-500 benchmark rows (marked in the abo500_split "
                         "column). Off by default so they can't reach training by accident.")
    a = ap.parse_args()

    files = listing_files(a.dir)
    if not files:
        raise SystemExit(f"no listing files under {a.dir}; run "
                         "`uv run python -m physest.datasets.abo_download` first")
    rows, counts = build_table(read_listings(files))
    print(format_report(rows, counts))
    if a.out:
        out_rows = rows if a.keep_abo500 else training_rows(rows)
        write_csv(out_rows, a.out)
        print(f"\nwrote {len(out_rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
