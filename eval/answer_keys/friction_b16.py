"""Tracker item B16: did the friction table's fix pass help, & which rule did what?

    uv run python -m eval.answer_keys.friction_b16

Same answer keys, mapping & scoring as `friction.py` (nothing there is
changed); this file only asks the SAME questions of several variants of the
material table & prints the comparison tables used in RESULTS.md, "B16".

The variants differ in `LookupRules` (physest/materials/table.py) & in
whether the pair rows added in B16 are present:

  before        the table as it was scored in B9 part 1: old rules, old rows,
                old mapping (rebuilt here by taking B16's additions back out)
  after         the table as shipped now
  one rule off  shipped, minus one rule, to see what that rule contributes
  one rule on   the old table plus one rule alone

Why a leave-one-dataset-out view: the rules were chosen after reading the B9
report, which is mostly about IDPP. Their constants come from the table's own
rows, never from an answer key, but the CHOICE of rules has seen IDPP. So the
other two datasets are the less contaminated test of the rules, & they are
shown on their own. They are tiny (6 & 8 values), so read them as a sanity
check, not as proof.
"""

import argparse
from dataclasses import replace

from eval.answer_keys import scoring
from eval.answer_keys.friction import load_measurements, score_all
from eval.answer_keys.mapping import load_mapping
from physest import materials
from physest.materials.table import LookupRules, measure_spread

# ---- rebuilding the table as it was before B16 -------------------------------
# Entries B16 added, & the sources it added. Taking them out (& the one old
# handbook row that only feeds a new entry) gives back the rows B9 scored.
B16_ENTRIES = ("carpet", "terry_cloth", "concrete", "brick", "painted_metal")
B16_SOURCES = ("hirai2000_carpet", "chang_review_carpet", "kibayashi2019_towel",
               "ikenaga2008_mortar", "gomez2011_grout", "esposito_brick")
# Mapping rows B16 filled in, because the entry they needed now exists.
B16_MAPPED = (("nerf2physics", "surface", "drawer"), ("nerf2physics", "surface", "brick"),
              ("nerf2physics", "surface", "carpet"), ("smdra", "surface", "carpet"),
              ("smdra", "surface", "concrete"))
OLD_RULES = LookupRules(convert_state=False, spread_floor=False,
                        surface_classes=False, grade_factor=True, both_sides=False)


def old_rows(table):
    """The table without anything B16 added to the data files."""
    new = set(B16_ENTRIES)
    pairs = []
    for p in table.pairs:
        if p.source.key in B16_SOURCES:
            continue
        applies = tuple(a for a in p.applies_to if a not in new)
        if p.applies_to and not applies:
            # A row that now feeds only a new entry fed nothing before.
            applies = ()
        pairs.append(replace(p, applies_to=applies,
                             material_a="" if p.material_a in new else p.material_a,
                             material_b="" if p.material_b in new else p.material_b))
    pairs = tuple(p for p in pairs if not (p.source_says.startswith("Masonry | Brick")))
    mats = {k: v for k, v in table.materials.items() if k not in new}
    index = {k: v for k, v in table.index.items() if v not in new}
    return replace(table, pairs=pairs, materials=mats, index=index,
                   spread=measure_spread(mats, pairs, table.families))


def old_mapping(mapping):
    """The mapping with B16's newly filled rows back to 'unmapped'."""
    return {k: (replace(v, material=None) if k in B16_MAPPED else v)
            for k, v in mapping.items()}


def variants(table):
    """{name: (table, uses the old mapping?)}, in the order they are reported."""
    # B16's comparison is a record of B16's rules: B37's later rule stays out.
    table = replace(table, rules=replace(table.rules, both_sides=False))
    old = old_rows(table)
    new = table.rules
    return {
        "before (B9: old rules, old rows)": (replace(old, rules=OLD_RULES), True),
        "after (shipped)": (table, False),
        "shipped rules, old rows (R1 to R4, no R5)": (replace(old, rules=new), True),
        "old rules, new rows (R5 only)": (replace(table, rules=OLD_RULES), False),
        "shipped, minus R1 state conversion": (replace(table, rules=replace(new, convert_state=False)), False),
        "shipped, minus R2 measured floor": (replace(table, rules=replace(new, spread_floor=False)), False),
        "shipped, minus R3 surface classes": (replace(table, rules=replace(new, surface_classes=False)), False),
        "shipped, plus the old grade multiplier (R4 undone)": (replace(table, rules=replace(new, grade_factor=True)), False),
        "old + R1 only": (replace(old, rules=replace(OLD_RULES, convert_state=True)), True),
        "old + R2 only": (replace(old, rules=replace(OLD_RULES, spread_floor=True)), True),
        "old + R2 & R3": (replace(old, rules=replace(OLD_RULES, spread_floor=True, surface_classes=True)), True),
        "old + R4 only (no grade multiplier)": (replace(old, rules=replace(OLD_RULES, grade_factor=False)), True),
    }


GROUPS = {
    "IDPP": ("idpp",),
    "NeRF2Physics": ("nerf2physics",),
    "SMDRA": ("smdra",),
    "NeRF2Physics + SMDRA": ("nerf2physics", "smdra"),
    "all three": ("idpp", "nerf2physics", "smdra"),
}


def _cell(s):
    if not s["n"]:
        return "- | - | - | -"
    return (f"{s['mae']:.3f} | {s['mean_rel_error']:.0%} | {s['n_within_1']}/{s['n']} "
            f"({s['within_1']:.0%}) | {s['n_within_2']}/{s['n']} ({s['within_2']:.0%})")


def build_report(data_root="data", subject="object"):
    table = materials.default_table()
    mapping = load_mapping()
    measurements = load_measurements(data_root)
    before_map = old_mapping(mapping)
    scored = {name: {ds: score_all(ms, before_map if old else mapping, subject=subject, table=t)
                     for ds, ms in measurements.items()}
              for name, (t, old) in variants(table).items()}
    out = []

    def cases(name, datasets, only=None):
        rows = [s for ds in datasets for s in scored[name][ds]]
        if only is not None:
            rows = [s for s in rows if s.measurement.label + "|" + s.measurement.dataset in only]
        return rows

    # 1. Scoreboard: each variant on each group of datasets. The default is
    #    shown on the cases the SHIPPED table answers, so rows are comparable.
    for group, datasets in GROUPS.items():
        total = len(cases("after (shipped)", datasets))
        out += [f"#### {group}", "",
                "| table variant | scored | mean abs error | mean rel error | inside 1 std | inside 2 std |",
                "|---|---|---|---|---|---|"]
        for name in scored:
            mapped = [s for s in cases(name, datasets) if s.case is not None]
            out.append(f"| {name} | {len(mapped)} of {total} | "
                       f"{_cell(scoring.summarise([s.case for s in mapped]))} |")
            if name in ("before (B9: old rules, old rows)", "after (shipped)"):
                out.append(f"| ↳ the wide default on the same cases | {len(mapped)} | "
                           f"{_cell(scoring.summarise([s.baseline for s in mapped]))} |")
        every = cases("after (shipped)", datasets)
        out.append(f"| the wide default on every case | {len(every)} | "
                   f"{_cell(scoring.summarise([s.baseline for s in every]))} |")
        out.append("")

    # 2. The shipped table by tier, grade & how the rows matched, all datasets.
    after = [s for s in cases("after (shipped)", GROUPS["all three"]) if s.case is not None]
    for tag, title, get in (
            ("tier", "tier", lambda s: f"{s.result.tier} ({s.result.tier_name})"),
            ("grade", "grade", lambda s: s.result.grade or "none (default)"),
            ("match", "how the rows matched the counter-surface", lambda s: s.result.match or "default"),
            ("converted", "state", lambda s: "converted from another state" if s.result.converted else "rows in the asked state")):
        groups = {}
        for s in after:
            groups.setdefault(get(s), []).append(s)
        out += [f"Shipped table, all three datasets, by {title}:", "",
                "| group | n | table: mean abs error | default: mean abs error | table inside 1 std | table inside 2 std |",
                "|---|---|---|---|---|---|"]
        for key in sorted(groups):
            t = scoring.summarise([s.case for s in groups[key]])
            d = scoring.summarise([s.baseline for s in groups[key]])
            out.append(f"| {key} | {t['n']} | {t['mae']:.3f} | {d['mae']:.3f} | "
                       f"{t['n_within_1']}/{t['n']} | {t['n_within_2']}/{t['n']} |")
        out.append("")

    # 3. Every case, before & after.
    out += ["Every case, before & after:", "",
            "| dataset | object on surface | measured | before | after | after: tier, match | stds off before → after |",
            "|---|---|---|---|---|---|---|"]
    for ds in GROUPS["all three"]:
        for b, a in zip(scored["before (B9: old rules, old rows)"][ds], scored["after (shipped)"][ds]):
            m = a.measurement
            fmt = lambda s: "(unmapped)" if s.case is None else f"{s.case.mean:.3f} ± {s.case.std:.3f}"
            z = lambda s: "-" if s.case is None else f"{s.case.z:.1f}"
            how = "-" if a.case is None else (
                f"{a.result.tier}, {a.result.match or 'default'}"
                f"{', converted' if a.result.converted else ''}; asked: {a.query}")
            out.append(f"| {ds} | {m.label} | {m.truth:.3f} | {fmt(b)} | {fmt(a)} | {how} | {z(b)} → {z(a)} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data", help="folder holding the answer-key label files")
    ap.add_argument("--subject", default="object", choices=("object", "surface"))
    a = ap.parse_args(argv)
    print(build_report(a.data, a.subject))


if __name__ == "__main__":
    main()
