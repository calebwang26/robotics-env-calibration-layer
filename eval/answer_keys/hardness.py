"""Tracker item B22: the hardness table against measured Shore hardness.

    uv run python -m physest.datasets.nerf2physics --fetch     # label files, about 4 MB
    uv run python -m eval.answer_keys.hardness

The answer key is NeRF2Physics' 31 durometer readings on 11 household
objects (`physest/datasets/nerf2physics.py`): each is one spot on one object,
on the Shore A scale, or on Shore D where Shore A read above 90.

`hardness_mapping.csv` says, for each of the 31 points, which material-table
entry the spot is made of, with a reason. It was written from the object's
photo & nothing else, before any hardness value (the table's or the
dataset's) had been looked at. A cell can be

    a material name      "stainless_steel"
    category:<name>      "category:plastic": a hard plastic whose kind the
                         photo does not show; the table then answers for
                         "some plastic"
    empty                not mapped: counted, never scored

Each mapped point is asked of `hardness_lookup(material, scale)` on the scale
it was measured on, & scored with the shared code in `scoring.py`:

  * error in Shore points (the scale is a fixed 0 to 100, so plain
    differences are the right measure; relative error is not reported);
  * how often the measured value is inside 1 & 2 std of the answer;
  * the same for a baseline that ignores the material: the table's own wide
    default for that scale.

Bluntly, what this can & cannot show: 31 points on 11 objects from one lab,
21 of them on rigid things where a durometer is at the top of its range. It
is a sanity check of the table, not a benchmark.
"""

import argparse
import csv
import os

from eval.answer_keys import scoring
from eval.answer_keys.mapping import MappingError
from physest import materials
from physest.datasets import nerf2physics
from physest.materials import hardness

DEFAULT_MAPPING = os.path.join(os.path.dirname(__file__), "hardness_mapping.csv")
COLUMNS = ("dataset", "point", "name", "material", "reason")


def load_mapping(path=DEFAULT_MAPPING, table=None):
    """{point number: (object name, material or None, reason)}, checked.

    Refused: a row without a reason, a point listed twice, a material or
    category the table does not have.
    """
    table = table or materials.default_table()
    categories = {m.category for m in table.materials.values()}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise MappingError(f"{path}: columns must be {COLUMNS}, got {reader.fieldnames}")
        rows = list(reader)
    out = {}
    for line, r in enumerate(rows, start=2):
        where = f"{path} line {line}"
        if r["dataset"].strip() != "nerf2physics":
            raise MappingError(f"{where}: only the nerf2physics hardness set is mapped here")
        try:
            point = int(r["point"])
        except ValueError:
            raise MappingError(f"{where}: point must be a row number") from None
        material, reason = (r["material"] or "").strip(), (r["reason"] or "").strip()
        if not reason:
            raise MappingError(f"{where}: point {point} has no reason; every row needs one")
        if point in out:
            raise MappingError(f"{where}: point {point} appears twice")
        if material.startswith("category:"):
            if material.split(":", 1)[1] not in categories:
                raise MappingError(f"{where}: unknown category in '{material}'")
        elif material:
            entry = table.lookup(material)
            if entry is None:
                raise MappingError(f"{where}: '{material}' is not in the material table")
            material = entry.name
        out[point] = (r["name"].strip(), material or None, reason)
    return out


def score_all(points, mapping, tables=None):
    """[(answer key record, Case or None, baseline Case, Answer or None), ...].

    A point with no mapping row is an error: every point must have had a
    decision made about it, even if the decision is "not mapped".
    """
    tables = tables or hardness.default_tables()
    out = []
    for p in points:
        n = int(p.object_id.split("#")[1])
        if n not in mapping:
            raise MappingError(f"hardness point {n} ({p.label}) has no row in the mapping file")
        name, material, _ = mapping[n]
        if name != p.label:
            raise MappingError(f"point {n}: mapping says '{name}', the dataset says '{p.label}'")
        (scale, truth), = p.values.items()
        default = hardness.hardness_lookup("no such material", scale, tables)
        label = f"{p.label} #{n} ({hardness._LABEL[scale]})"
        baseline = scoring.Case(label, truth, default.centre, default.t_std, {"scale": scale})
        if material is None:
            out.append((p, None, baseline, None))
            continue
        a = hardness.hardness_lookup(material, scale, tables)
        tags = {"scale": scale, "tier": f"{a.tier} ({a.tier_name})", "asked": material,
                "object": p.label, "kind": "category" if material.startswith("category:") else "material"}
        out.append((p, scoring.Case(label, truth, a.centre, a.t_std, tags), baseline, a))
    return out


def _row(name, s):
    if not s["n"]:
        return f"| {name} | 0 | - | - | - | - |"
    return (f"| {name} | {s['n']} | {s['mae']:.1f} | {s['bias']:+.1f} | "
            f"{s['n_within_1']}/{s['n']} ({s['within_1']:.0%}) | "
            f"{s['n_within_2']}/{s['n']} ({s['within_2']:.0%}) |")


_HEAD = ["| | n | mean abs error (Shore points) | bias | inside 1 std | inside 2 std |",
         "|---|---|---|---|---|---|"]


def build_report(data_root=nerf2physics.DEFAULT_DIR, mapping_path=DEFAULT_MAPPING):
    scored = score_all(nerf2physics.load_hardness(data_root), load_mapping(mapping_path))
    mapped = [s for s in scored if s[1] is not None]
    out = [f"Mapped: **{len(mapped)} of {len(scored)}** points.", ""]

    def block(title, rows):
        out.extend([title, ""] + _HEAD)
        out.append(_row("hardness table", scoring.summarise([s[1] for s in rows])))
        out.append(_row("wide default, same points", scoring.summarise([s[2] for s in rows])))
        out.append("")

    block("All mapped points (Shore A & D points pooled; both scales run 0 to 100):", mapped)
    for scale in hardness.SHORE_SCALES:
        block(f"{hardness._LABEL[scale]} points only:",
              [s for s in mapped if s[1].tags["scale"] == scale])
    out.extend(["Every point, mapped or not:", ""] + _HEAD)
    out.append(_row("wide default", scoring.summarise([s[2] for s in scored])))
    out.append("")
    for tag, title in (("tier", "By where the answer came from"),
                       ("kind", "By what the photo showed (a named material, or only its category)"),
                       ("object", "By object")):
        out.extend([f"{title}:", "",
                    "| group | n | table: mean abs error | default: mean abs error | "
                    "table inside 1 std | table inside 2 std |", "|---|---|---|---|---|---|"])
        groups = {}
        for s in mapped:
            groups.setdefault(s[1].tags[tag], []).append(s)
        for key in sorted(groups):
            t = scoring.summarise([s[1] for s in groups[key]])
            d = scoring.summarise([s[2] for s in groups[key]])
            out.append(f"| {key} | {t['n']} | {t['mae']:.1f} | {d['mae']:.1f} | "
                       f"{t['n_within_1']}/{t['n']} | {t['n_within_2']}/{t['n']} |")
        out.append("")
    out.extend(["Every point:", "",
                "| point | measured | asked | tier | table says | error | stds off | default says |",
                "|---|---|---|---|---|---|---|---|"])
    for p, case, base, a in scored:
        if case is None:
            out.append(f"| {base.label} | {base.truth:g} | (not mapped) | - | - | - | - | "
                       f"{base.mean:.0f} ± {base.std:.0f} |")
            continue
        out.append(f"| {case.label} | {case.truth:g} | {case.tags['asked']} | {a.tier} | "
                   f"{case.mean:.0f} ± {case.std:.0f} | {case.error:+.0f} | {case.z:.1f} | "
                   f"{base.mean:.0f} ± {base.std:.0f} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=nerf2physics.DEFAULT_DIR,
                    help="folder holding hardness_measurements.csv")
    ap.add_argument("--mapping", default=DEFAULT_MAPPING, help="a different mapping CSV")
    a = ap.parse_args(argv)
    print(build_report(a.data, a.mapping))


if __name__ == "__main__":
    main()
