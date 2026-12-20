"""Counts over EMMa's metadata: what tracker item B21 asks for.

    uv run python -m eval.emma.stats data/emma/EMMa_v1.1.fdd data/emma/splits_v1.1.fdd \
        --out data/emma_work/stats.json [--done data/emma/EMMa_v1.1.fdd.done --chunk-bytes 262144]

It reads every record it can, adds each to a `Stats` tally & writes the totals
as JSON (plus a table to the screen). The JSON holds aggregate numbers only;
it still lives under the git-ignored `data/`, like everything else from EMMa.

Partial downloads. The metadata file comes from a slow server in 2 MB pieces
fetched in random order. `--done` names the list of pieces that have arrived;
only records lying entirely inside arrived pieces are read (the index at the
end of the file, which must have arrived, says where each record is). Because
the pieces are in random order this is a random sample of *places in the
file*, i.e. a cluster sample: fairer than the front of the file (which is all
one split), but neighbouring records may resemble each other, so the error
bars are wider than the record count suggests.

Three rules every count here follows (see docs/emma.md for why):

  * "listed mass" means the mass is NOT marked as filled in by the authors'
    model;
  * "seller materials" means at least one material value outside the 19
    smart-labelled nodes is not marked as filled in;
  * a material label is a node with probability >= 0.5 that is not marked as
    filled in.
"""

import argparse
import collections
import csv
import json
import os

import numpy as np

from physest import materials
from physest.datasets import emma, fdd

MAP_PATH = os.path.join(os.path.dirname(__file__), "material_map.csv")
KINDS = ("exact", "family", "none")
# Effective densities outside this range are almost certainly a wrong unit, a
# placeholder size or a multi-pack: lighter than loose packing foam, or denser
# than solid lead.
DENSITY_SANE = (5.0, 11500.0)
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
# Average bytes per image in the 185 GB image file (185e9 / 7,389,213 images).
BYTES_PER_IMAGE = 185e9 / 7_389_213


class MapError(ValueError):
    """material_map.csv is malformed. The message says where."""


def load_material_map(path=MAP_PATH):
    """{taxonomy node: (our material name or None, kind)} for all 182 nodes.

    kind  "exact"  the node is that material
          "family" the node is more specific than anything in our table & is
                   counted under our generic entry (Teak -> wood)
          "none"   no honest mapping; material is empty
    Every node must have exactly one row with a reason, & a named material
    must exist in the material table.
    """
    out = {}
    with open(path, newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            node, material, kind = row["node"], row["material"], row["kind"]
            if node not in emma.NODE_INDEX:
                raise MapError(f"{path}:{line}: '{node}' is not a taxonomy node")
            if node in out:
                raise MapError(f"{path}:{line}: '{node}' appears twice")
            if kind not in KINDS or (kind == "none") != (material == ""):
                raise MapError(f"{path}:{line}: kind '{kind}' does not fit material '{material}'")
            if not row["reason"].strip():
                raise MapError(f"{path}:{line}: '{node}' has no reason")
            if material:
                entry = materials.lookup(material)
                if entry is None or entry.name != material:
                    raise MapError(f"{path}:{line}: '{material}' is not a material-table name")
            out[node] = (material or None, kind)
    missing = [n for n in emma.TAXONOMY if n not in out]
    if missing:
        raise MapError(f"{path}: no row for {missing[:5]}{'...' if len(missing) > 5 else ''}")
    return out


def arrived_keys(index, done_chunks, chunk_bytes, first_chunk=0, last_chunk=None):
    """Keys whose record lies entirely inside chunks that have arrived, in file
    order. index: {key: (start, length)}; done_chunks: set of chunk numbers.
    first_chunk / last_chunk (inclusive) restrict the answer to one region of
    the file, e.g. to leave out a front that was downloaded in order."""
    keys = []
    for key, (start, length) in index.items():
        first, last = start // chunk_bytes, (start + length - 1) // chunk_bytes
        if first < first_chunk or (last_chunk is not None and last > last_chunk):
            continue
        if all(c in done_chunks for c in range(first, last + 1)):
            keys.append(key)
    keys.sort(key=lambda k: index[k][0])
    return keys


def _percentiles(values):
    if not len(values):
        return {}
    got = np.percentile(np.asarray(values, dtype=float), PERCENTILES)
    return {f"p{p}": float(v) for p, v in zip(PERCENTILES, got)}


class Stats:
    """A running tally. `add` one EmmaRecord at a time, then `report()`."""

    def __init__(self, material_map=None):
        self.map = material_map or load_material_map()
        self.n = 0
        self.c = collections.Counter()           # named yes/no counts
        self.by_split = collections.Counter()
        self.flags = collections.Counter()
        self.bands = collections.Counter()        # listed mass per band
        self.bands_filled = collections.Counter()
        self.mass_values = collections.Counter()  # listed mass (lb) -> how often, for placeholders
        self.masses_kg = []                       # listed masses
        self.density_item = []                    # listed mass / item box, one item per listing
        self.density_package = []                 # listed mass / package box
        self.node_labels = np.zeros(emma.N_MATERIALS, dtype=np.int64)   # label, listing has seller materials
        self.node_smart_only = np.zeros(emma.N_MATERIALS, dtype=np.int64)  # label, listing has none
        self.n_leaves = collections.Counter()     # leaf labels per listing with seller materials
        self.n_ours = collections.Counter()       # distinct materials of ours per such listing
        self.ours_any = collections.Counter()     # our material among the listing's leaves
        self.ours_only = collections.Counter()    # ... & it is the listing's ONLY leaf
        self.ours_only_exact = collections.Counter()   # same, counting "exact" mappings only
        self.ours_only_images = collections.Counter()  # images of the ours_only listings
        self.ours_only_mass = collections.Counter()    # ours_only listings with listed mass & item size
        self.images = collections.Counter()       # images per subset (see report)
        self.unfilled_prob = collections.Counter()  # rounded label probabilities, to show their levels
        self.band_dims = collections.Counter()    # listed mass + item size, per band

    def add(self, record, split=None):
        self.n += 1
        c = self.c
        self.by_split[split or "unknown"] += 1
        n_images = len(record.image_hashes)
        listed = record.mass_lb is not None and not record.mass_filled
        item_dims = record.dimensions_in is not None
        package_dims = record.package_dimensions_in is not None
        seller = record.has_seller_materials
        c["has_mass_value"] += record.mass_lb is not None
        c["mass_listed"] += listed
        c["mass_filled"] += bool(record.mass_filled)
        c["price_filled"] += bool(record.price_filled)
        c["item_dims"] += item_dims
        c["package_dims"] += package_dims
        c["any_dims"] += item_dims or package_dims
        c["mass_listed+item_dims"] += listed and item_dims
        c["mass_listed+package_dims_only"] += listed and package_dims and not item_dims
        c["mass_listed+any_dims"] += listed and (item_dims or package_dims)
        c["seller_materials"] += seller
        c["mass_listed+seller_materials"] += listed and seller
        c["mass_listed+item_dims+seller_materials"] += listed and item_dims and seller
        c["has_image"] += n_images > 0
        c["quantity_over_1"] += record.quantity > 1
        self.images["all"] += n_images
        self.images["mass_listed"] += n_images * listed
        self.images["mass_listed+item_dims"] += n_images * (listed and item_dims)
        self.images["seller_materials"] += n_images * seller

        # ---- mass ----
        if record.mass_lb is not None:
            kg = record.mass_kg
            if not (kg >= 0):                      # negative or not-a-number
                c["mass_negative_or_nan"] += 1
            elif listed:
                self.bands[emma.mass_band(kg)] += 1
                self.band_dims[emma.mass_band(kg)] += item_dims
                self.mass_values[round(record.mass_lb, 4)] += 1
                self.masses_kg.append(kg)
                c["mass_listed_zero"] += kg == 0
            else:
                self.bands_filled[emma.mass_band(kg)] += 1

        # ---- effective density (does EMMa share ABO's boxed-goods problem?) ----
        if listed and record.mass_lb > 0:
            if item_dims:
                dims = record.dimensions_in
                c["item_dims_has_zero"] += min(dims) <= 0
                c["item_dims_all_equal"] += dims[0] == dims[1] == dims[2]
                density = record.effective_density()
                if density is not None and record.quantity == 1:
                    self.density_item.append(density)
            if package_dims:
                density = record.effective_density(package=True)
                if density is not None and record.quantity == 1:
                    self.density_package.append(density)

        # ---- materials ----
        labels = (record.material_probs >= 0.5) & ~record.material_filled
        if seller:
            self.node_labels += labels
            for p in record.material_probs[~record.material_filled]:
                self.unfilled_prob[round(float(p), 2)] += 1
            leaves = emma.leaves_only([emma.TAXONOMY[i] for i in np.flatnonzero(labels)])
            self.n_leaves[min(len(leaves), 6)] += 1
            ours = {self.map[leaf][0] for leaf in leaves}
            named = ours - {None}
            self.n_ours[min(len(named), 4)] += 1
            for material in named:
                self.ours_any[material] += 1
            # a clean training example: exactly one leaf, & it maps to our table
            if len(leaves) == 1 and named:
                material = next(iter(named))
                self.ours_only[material] += 1
                self.ours_only_exact[material] += self.map[leaves[0]][1] == "exact"
                self.ours_only_images[material] += n_images
                self.ours_only_mass[material] += listed and item_dims
            c["single_leaf"] += len(leaves) == 1
            c["no_leaf"] += len(leaves) == 0
        else:
            self.node_smart_only += labels
            c["smart_label_only"] += bool(labels.any())
        self.flags[tuple(bool(f) for f in record.fill_flags)] += 1

    # -- results --
    def report(self):
        n = self.n
        placeholders = [(value, count) for value, count in self.mass_values.most_common(12)]
        item = np.asarray(self.density_item)
        package = np.asarray(self.density_package)
        sane = (item >= DENSITY_SANE[0]) & (item <= DENSITY_SANE[1]) if len(item) else item
        nodes = {name: {"labels": int(self.node_labels[i]),
                        "smart_only": int(self.node_smart_only[i]),
                        "maps_to": self.map[name][0], "kind": self.map[name][1],
                        "smart_labelled": name in emma.SMART_LABELLED}
                 for i, name in enumerate(emma.TAXONOMY)}
        ours = {m: {"any": self.ours_any[m], "only": self.ours_only[m],
                    "only_exact": self.ours_only_exact[m], "only_images": self.ours_only_images[m],
                    "only_with_listed_mass_and_size": self.ours_only_mass[m]}
                for m in sorted({v[0] for v in self.map.values() if v[0]})}
        return {
            "records": n,
            "by_split": dict(self.by_split),
            "counts": dict(self.c),
            "fill_flags": {str(k): v for k, v in self.flags.most_common()},
            "images": dict(self.images),
            "mass_bands_listed": {name: self.bands[name] for name, _, _ in emma.MASS_BANDS},
            "mass_bands_listed_with_item_dims": {name: self.band_dims[name] for name, _, _ in emma.MASS_BANDS},
            "mass_bands_filled": {name: self.bands_filled[name] for name, _, _ in emma.MASS_BANDS},
            "mass_kg_percentiles": _percentiles(self.masses_kg),
            "mass_lb_most_common": placeholders,
            "density_item": {"n": int(len(item)), **_percentiles(item),
                             "share_outside_sane": float(1 - sane.mean()) if len(item) else None,
                             "share_under_100": float((item < 100).mean()) if len(item) else None},
            "density_package": {"n": int(len(package)), **_percentiles(package)},
            "leaves_per_listing": dict(sorted(self.n_leaves.items())),
            "our_materials_per_listing": dict(sorted(self.n_ours.items())),
            "label_probability_levels": [(p, k) for p, k in self.unfilled_prob.most_common(12)],
            "nodes": nodes,
            "our_materials": ours,
        }


def scale(count, sampled, total):
    """A count in a sample scaled up to the whole dataset (a plain proportion)."""
    return count / sampled * total if sampled else 0.0


def format_report(r, total=None):
    """The report as text. `total` = records in the whole dataset; when the
    tally covers fewer, a scaled-up column is added."""
    n = r["records"]
    total = total or n
    partial = total != n
    lines = [f"records read: {n:,}" + (f" of {total:,} ({n / total:.1%}; scaled column = count x {total / n:.1f})"
                                      if partial else ""),
             f"by split: {r['by_split']}", ""]

    def row(label, count):
        extra = f"  ~{scale(count, n, total):>12,.0f}" if partial else ""
        lines.append(f"  {label:<46}{count:>10,}  {count / n:6.1%}{extra}")

    for key in ("has_mass_value", "mass_listed", "mass_filled", "item_dims", "package_dims", "any_dims",
                "mass_listed+item_dims", "mass_listed+package_dims_only", "mass_listed+any_dims",
                "seller_materials", "smart_label_only", "mass_listed+seller_materials",
                "mass_listed+item_dims+seller_materials", "has_image", "quantity_over_1", "price_filled"):
        row(key, r["counts"].get(key, 0))
    lines += ["", f"images: {r['images']}", "", "listed mass per band (with item size):"]
    listed = max(sum(r["mass_bands_listed"].values()), 1)
    for name, count in r["mass_bands_listed"].items():
        lines.append(f"  {name:<12}{count:>10,}  {count / listed:6.1%}   with size {r['mass_bands_listed_with_item_dims'][name]:>9,}")
    lines += [f"listed mass kg percentiles: { {k: round(v, 4) for k, v in r['mass_kg_percentiles'].items()} }",
              f"most common listed masses (lb, count): {r['mass_lb_most_common']}",
              f"model-filled mass per band: {r['mass_bands_filled']}", "",
              f"effective density, item box (kg/m3): { {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r['density_item'].items()} }",
              f"effective density, package box:      { {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r['density_package'].items()} }",
              "", f"leaf labels per listing with seller materials: {r['leaves_per_listing']}",
              f"our materials per such listing: {r['our_materials_per_listing']}",
              f"label probability levels: {r['label_probability_levels']}", "",
              "our materials (any = among the listing's leaves; only = its single leaf):"]
    for m, v in sorted(r["our_materials"].items(), key=lambda kv: -kv[1]["only"]):
        extra = f"  ~{scale(v['only'], n, total):>10,.0f}" if partial else ""
        lines.append(f"  {m:<22} any {v['any']:>8,}  only {v['only']:>8,} (exact {v['only_exact']:>8,}){extra}"
                     f"  images {v['only_images']:>8,}  +mass&size {v['only_with_listed_mass_and_size']:>7,}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("emma_fdd")
    parser.add_argument("splits_fdd")
    parser.add_argument("--out", required=True, help="where to write the JSON totals (under data/)")
    parser.add_argument("--done", help="list of arrived chunk numbers, for a partial download")
    parser.add_argument("--chunk-bytes", type=int, default=256 << 10)
    parser.add_argument("--first-chunk", type=int, default=0, help="ignore chunks before this one")
    parser.add_argument("--last-chunk", type=int, help="ignore chunks after this one")
    parser.add_argument("--limit", type=int, help="stop after this many records")
    args = parser.parse_args()

    split_of = {}
    for name, asins in emma.load_splits(args.splits_fdd).items():
        if name in ("Train", "Val", "Test", "Calibration"):
            split_of.update(dict.fromkeys(asins, name))
    stats = Stats()
    with emma.open_fdd(args.emma_fdd) as f:
        total = len(f)
        if args.done:
            with open(args.done) as d:
                done = {int(x) for x in d.read().split()}
            keys = arrived_keys(f.index, done, args.chunk_bytes, args.first_chunk, args.last_chunk)
        else:
            keys = sorted(f.index, key=lambda k: f.index[k][0])
        for i, key in enumerate(keys[:args.limit]):
            try:
                record = emma.parse_record(f[key], key)
            except (fdd.UnsafePickle, emma.EmmaError) as error:
                stats.c[f"unreadable: {type(error).__name__}"] += 1
                if stats.c[f"unreadable: {type(error).__name__}"] <= 3:
                    print(f"  could not read {key}: {error}")
                continue
            stats.add(record, split_of.get(key))
    report = stats.report()
    report["total_records_in_file"] = total
    report["partial"] = bool(args.done) or bool(args.limit)
    with open(args.out, "w") as out:
        json.dump(report, out, indent=1)
    print(format_report(report, total))


if __name__ == "__main__":
    main()
