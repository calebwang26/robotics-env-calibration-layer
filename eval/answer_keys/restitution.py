"""B25: the restitution table against measured bounces it has never seen.

Run:  uv run --locked python -m eval.answer_keys.restitution

Read `restitution_rules.md` first: the rules, the cases & the mapping were
committed before this was run on the real table.

What it does:
  1. reads the held-out cases (`restitution_heldout.csv`): object, surface &
     the measured coefficient(s);
  2. turns object & surface into material-table entries with the hand-written
     `restitution_mapping.csv` (same format & loader as the friction mapping);
  3. asks the restitution table, & three things to compare it with;
  4. prints the tables for RESULTS.md using the shared arithmetic in
     `scoring.py`.

No network, no downloads: the held-out numbers are small enough to live in
the csv, each with the source's own wording.
"""

import argparse
import csv
import dataclasses
import os

from eval.answer_keys import mapping as mapping_mod
from eval.answer_keys import scoring
from physest.materials import restitution as rest

HERE = os.path.dirname(__file__)
CASES_PATH = os.path.join(HERE, "restitution_heldout.csv")
MAPPING_PATH = os.path.join(HERE, "restitution_mapping.csv")
COLUMNS = ("case", "dataset", "object", "surface", "object_kind", "measurement",
           "drop_height_m", "values", "source_says")
KINDS = ("solid", "structured")
MEASUREMENTS = ("rebound_height", "fitted")

# Rule 6: a guess that knows nothing at all, "anything from 0 to 1".
FLAT_MEAN, FLAT_STD = 0.5, 12 ** -0.5
# Rule 8: how much lower the table's error must be to count as "helps".
HELPS_MARGIN = 0.02
ANECDOTE_BELOW = 10


@dataclasses.dataclass(frozen=True)
class HeldOut:
    """One measured bounce: an object on a surface."""

    case: str
    dataset: str
    object: str
    surface: str
    object_kind: str
    measurement: str
    drop_height_m: str
    values: tuple          # the published coefficient(s)
    source_says: str

    @property
    def truth(self):
        """Rule 1: the mean over the source's drop heights."""
        return sum(self.values) / len(self.values)


def load_cases(path=CASES_PATH):
    """Read & check the held-out cases. Refuses anything malformed."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns must be {COLUMNS}, got {reader.fieldnames}")
        rows = list(reader)
    out, seen, seen_pairs = [], set(), set()
    for line, r in enumerate(rows, start=2):
        where = f"{path} line {line}"
        if r["object_kind"] not in KINDS:
            raise ValueError(f"{where}: object_kind must be one of {KINDS}")
        if r["measurement"] not in MEASUREMENTS:
            raise ValueError(f"{where}: measurement must be one of {MEASUREMENTS}")
        if not r["source_says"].strip():
            raise ValueError(f"{where}: the source's wording is required")
        values = tuple(float(v) for v in r["values"].split(";"))
        if not values or not all(0 < v <= 1 for v in values):
            raise ValueError(f"{where}: values must be coefficients in (0, 1], got {r['values']!r}")
        key = (r["dataset"], r["object"], r["surface"])
        if r["case"] in seen or key in seen_pairs:
            raise ValueError(f"{where}: case or (dataset, object, surface) appears twice")
        seen.add(r["case"])
        seen_pairs.add(key)
        out.append(HeldOut(r["case"], r["dataset"], r["object"], r["surface"], r["object_kind"],
                           r["measurement"], r["drop_height_m"], values, r["source_says"]))
    return out


def table_without(table, drop):
    """The restitution table with some sources' rows taken out (rule 6,
    sensitivity). `drop` is a test on a Source. The spread, & with it every
    std floor & the default, is measured again on what is left."""
    pairs = tuple(p for p in table.pairs if not drop(p.source))
    sources = {k: s for k, s in table.sources.items() if not drop(s)}
    bare = rest.RestitutionTable(pairs=pairs, sources=sources, materials=table.materials)
    return dataclasses.replace(bare, spread=rest.measure_spread(bare))


def ask(table, obj, surf):
    """Rule 3. Returns (RestitutionResult, how it was asked) or (None, 'unmapped')."""
    if obj:
        return rest.restitution_lookup(obj, against=surf, table=table), "object on surface" if surf else "object only"
    if surf:
        return rest.restitution_lookup(surf, table=table), "surface only"
    return None, "unmapped"


def build_cases(table, held, mapping):
    """One scoring.Case per held-out case the table can be asked about, plus
    the list of unmapped ones. Tags carry everything the breakdowns need."""
    cases, unmapped = [], []
    for h in held:
        obj = mapping_mod.resolve(mapping, h.dataset, "object", h.object).material
        surf = mapping_mod.resolve(mapping, h.dataset, "surface", h.surface).material
        result, asked = ask(table, obj, surf)
        if result is None:
            unmapped.append(h)
            continue
        est = result.estimate
        cases.append(scoring.Case(
            label=f"{h.object} on {h.surface} ({h.dataset})", truth=h.truth,
            mean=est.mean, std=est.std,
            tags={"case": h.case, "dataset": h.dataset, "kind": h.object_kind,
                  "measurement": h.measurement, "tier": result.tier, "asked": asked,
                  "object_material": obj or "-", "surface_material": surf or "-",
                  "source": est.source}))
    return cases, unmapped


def with_guess(cases, mean, std):
    """The same cases answered by one fixed guess (a baseline)."""
    return [dataclasses.replace(c, mean=mean, std=std) for c in cases]


def reading(table_summary, default_summary):
    """Rule 8, applied mechanically so the words cannot drift from the numbers."""
    n = table_summary["n"]
    gap = default_summary["mae"] - table_summary["mae"]
    verdict = "helps" if gap > HELPS_MARGIN else ("no better" if gap >= -HELPS_MARGIN else "worse")
    _, hi1 = scoring.share_interval(table_summary["n_within_1"], n)
    _, hi2 = scoring.share_interval(table_summary["n_within_2"], n)
    over = hi1 < scoring.EXPECTED_WITHIN_1 or hi2 < scoring.EXPECTED_WITHIN_2
    return {"verdict": verdict, "gap": gap, "overconfident": over,
            "anecdote": n < ANECDOTE_BELOW}


def _share(k, n):
    lo, hi = scoring.share_interval(k, n)
    return f"{k}/{n} ({lo:.0%} to {hi:.0%})"


def _board(title, named_cases):
    lines = [f"**{title}**", "",
             "| Estimator | n | mean abs error | bias | inside 1 std (95% range) | inside 2 std (95% range) |",
             "|---|---|---|---|---|---|"]
    for name, cs in named_cases:
        s = scoring.summarise(cs)
        if not s["n"]:
            lines.append(f"| {name} | 0 | - | - | - | - |")
            continue
        lines.append(f"| {name} | {s['n']} | {s['mae']:.3f} | {s['bias']:+.3f} | "
                     f"{_share(s['n_within_1'], s['n'])} | {_share(s['n_within_2'], s['n'])} |")
    return "\n".join(lines)


def build_report(table=None, cases_path=CASES_PATH, mapping_path=MAPPING_PATH):
    """The whole report as markdown."""
    table = table or rest.default_restitution_table()
    held = load_cases(cases_path)
    mapping = mapping_mod.load_mapping(mapping_path, table=table.materials)
    used = {(h.dataset, role, name) for h in held
            for role, name in (("object", h.object), ("surface", h.surface))}
    unused = sorted(set(mapping) - used)
    if unused:
        raise ValueError(f"mapping rows that no case uses: {unused}")
    overlap = {h.dataset for h in held} & set(table.sources)
    if overlap:
        raise ValueError(f"held-out sources that are also table sources: {sorted(overlap)}")

    cases, unmapped = build_cases(table, held, mapping)
    direct = [c for c in cases if c.tags["measurement"] == "rebound_height"]
    fitted = [c for c in cases if c.tags["measurement"] == "fitted"]
    default = rest.default_restitution(table)

    def variants(cs):
        ids = {c.tags["case"] for c in cs}
        out = [("table", cs),
               (f"table's wide default ({default.mean:.2f} ± {default.std:.3f})",
                with_guess(cs, default.mean, default.std)),
               (f"flat guess ({FLAT_MEAN} ± {FLAT_STD:.3f})", with_guess(cs, FLAT_MEAN, FLAT_STD))]
        for name, drop in (("table without the vendor page", lambda s: s.key == "samaterials"),
                           ("table, primary measurements only", lambda s: s.type != "primary_measurement")):
            t = table_without(table, drop)
            alt, _ = build_cases(t, held, mapping)
            out.append((name, [c for c in alt if c.tags["case"] in ids]))
        return out

    out = [f"Held-out cases: {len(held)} ({len(direct)} scored with a measured rebound, "
           f"{len(fitted)} fitted, {len(unmapped)} unmapped).", ""]
    out += [_board("Headline: every directly measured case", variants(direct)), ""]
    for kind in KINDS:
        cs = [c for c in direct if c.tags["kind"] == kind]
        out += [_board(f"Object kind: {kind}", variants(cs)[:3]), ""]
    for ds in sorted({c.tags["dataset"] for c in direct}):
        cs = [c for c in direct if c.tags["dataset"] == ds]
        out += [_board(f"Source: {ds}", variants(cs)[:3]), ""]
    out += ["**By lookup tier (table only, direct cases)**", "",
            scoring.summary_table("Tier", [(str(k), s) for k, s in
                                           scoring.breakdown(direct, "tier").items()]), ""]
    out += ["**By how the table was asked (table only, direct cases)**", "",
            scoring.summary_table("Asked", [(str(k), s) for k, s in
                                            scoring.breakdown(direct, "asked").items()]), ""]

    rho = scoring.rank_correlation([c.mean for c in direct], [c.truth for c in direct])
    out += [f"Rank correlation between the table's guess & the truth (direct cases): "
            f"{'-' if rho is None else f'{rho:+.2f}'}", ""]

    r = reading(scoring.summarise(direct), scoring.summarise(with_guess(direct, default.mean, default.std)))
    out += [f"Reading by the pre-set rule: the table **{r['verdict']}** against its own default "
            f"(default's error minus table's error = {r['gap']:+.3f}; margin {HELPS_MARGIN}); "
            f"uncertainty {'**overconfident**' if r['overconfident'] else 'not shown to be overconfident'}"
            f"{'; fewer than 10 cases, an anecdote' if r['anecdote'] else ''}.", ""]

    out += ["**Every case**", "",
            "| Case | kind | asked as | tier | truth | table | error | stds off |",
            "|---|---|---|---|---|---|---|---|"]
    for c in direct + fitted:
        t = c.tags
        asked = f"{t['object_material']} / {t['surface_material']}"
        mark = " (fitted)" if t["measurement"] == "fitted" else ""
        out.append(f"| {c.label}{mark} | {t['kind']} | {asked} | {t['tier']} | {c.truth:.3f} | "
                   f"{c.mean:.3f} ± {c.std:.3f} | {c.error:+.3f} | {c.z:.1f} |")
    for h in unmapped:
        out.append(f"| {h.object} on {h.surface} ({h.dataset}) | {h.object_kind} | unmapped | - | "
                   f"{h.truth:.3f} | - | - | - |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args(argv)
    print(build_report())


if __name__ == "__main__":
    main()
