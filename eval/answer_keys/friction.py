"""Part 1 of tracker item B9: is the material table's friction any good?

    uv run python -m eval.answer_keys.friction            # prints the report
    uv run python -m eval.answer_keys.friction --data data

No network & no API: it reads three answer-key label files that are already
on disk (see docs/answer_keys.md for how to fetch them) & the material table
that ships in the repo.

What it does, for each measured friction value in IDPP, NeRF2Physics & SMDRA:

  1. Look up the dataset's object & surface names in the hand-written
     mapping (friction_mapping.csv). A name the mapping leaves empty is
     "unmapped": it is counted & listed, never guessed.
  2. Ask the material table the question the dataset actually measured:
     the same friction state (kinetic / static), & the counter-surface when
     the table knows that material.
  3. Compare the table's "mean +- std" with the measured value, next to a
     baseline that ignores the material & always answers the table's wide
     default.

Which side is asked about? A friction value belongs to a PAIR, but the table
is asked about ONE material "against" another. The default here is the same
as the pipeline's: ask about the OBJECT's material, against the surface. If
the object can't be mapped, the surface's material is asked about instead
(tagged `subject=surface`). `--subject surface` flips the preference, which
shows how much the answer depends on that choice.
"""

import argparse
import os
from dataclasses import dataclass

from eval.answer_keys import scoring
from eval.answer_keys.mapping import load_mapping, resolve
from physest import materials
from physest.datasets import idpp, nerf2physics, smdra

# The friction state each dataset measured, & why we believe that. The table
# is queried in this state. SMDRA's paper could not be read, so its state is
# unknown: "combined" is the table's own answer for "state not known".
DATASET_STATE = {
    "idpp": ("kinetic", "the paper drags each object at constant speed with a spring "
                        "dynamometer"),
    "nerf2physics": ("kinetic", "the dataset README says 'dynamic friction on felt surface'"),
    "smdra": ("combined", "static or kinetic is NOT verified (paywalled paper), so the "
                          "table is asked for its state-unknown range"),
}
DATASET_TITLES = {"idpp": "IDPP real friction split", "nerf2physics": "NeRF2Physics",
                  "smdra": "SMDRA"}


@dataclass(frozen=True)
class Measurement:
    """One measured friction value: an object sliding on a surface."""

    dataset: str
    object: str    # the dataset's own name for the sliding thing
    surface: str   # the dataset's own name for what it slides on
    truth: float
    state: str     # the state the table will be asked for

    @property
    def label(self):
        return f"{self.object} on {self.surface}"


@dataclass(frozen=True)
class Scored:
    """A measurement together with the table's answer (or why there is none)."""

    measurement: Measurement
    case: scoring.Case | None           # None = unmapped
    baseline: scoring.Case              # the wide default, always available
    result: object = None               # the table's FrictionResult
    query: str = ""                     # the lookup that was made, as text
    unmapped_why: str = ""


# ---- reading the answer keys ----------------------------------------------------
def load_measurements(data_root="data"):
    """Every friction answer key as a Measurement, grouped by dataset.

    IDPP: one per object-surface pair (28), not per video clip: all clips of a
    pair share one measured coefficient. NeRF2Physics: its 6 points. SMDRA:
    one per material (8), the mean over the 68 layouts, because the per-layout
    values differ by under 0.01 & are not independent tests of the table.
    """
    out = {}
    state = DATASET_STATE["idpp"][0]
    pairs = idpp.pairs(idpp.load(os.path.join(data_root, "idpp_friction")))
    out["idpp"] = [Measurement("idpp", obj, surf, mu, state)
                   for (obj, surf), mu in sorted(pairs.items())]
    state = DATASET_STATE["nerf2physics"][0]
    out["nerf2physics"] = [
        Measurement("nerf2physics", "felt pad", r.label, r.values["friction"], state)
        for r in nerf2physics.load_friction(os.path.join(data_root, "nerf2physics_friction"))]
    state = DATASET_STATE["smdra"][0]
    table = smdra.material_table(smdra.load(os.path.join(data_root, "smdra")))
    out["smdra"] = [Measurement("smdra", "probe", name, mean, state)
                    for name, (mean, _sd, _n) in sorted(table.items())]
    return out


# ---- asking the table -----------------------------------------------------------
def score_one(m, mapping, subject="object", table=None):
    """Ask the material table about one measurement.

    subject  which side to ask about when both are mapped: "object" (default,
             what the pipeline does) or "surface".
    """
    if subject not in ("object", "surface"):
        raise ValueError(f"subject must be 'object' or 'surface', got {subject!r}")
    table = table or materials.default_table()
    default = materials.default_friction(table=table, state=m.state)
    baseline = scoring.Case(m.label, m.truth, default.mean, default.std,
                            {"dataset": m.dataset})
    rows = {"object": resolve(mapping, m.dataset, "object", m.object),
            "surface": resolve(mapping, m.dataset, "surface", m.surface)}
    other = "surface" if subject == "object" else "object"
    if rows[subject].mapped:
        asked, against = rows[subject], rows[other]
    elif rows[other].mapped:
        asked, against = rows[other], rows[subject]
    else:
        why = (f"object '{m.object}': {rows['object'].reason}; "
               f"surface '{m.surface}': {rows['surface'].reason}")
        return Scored(m, None, baseline, unmapped_why=why)
    against_material = against.material  # None when the other side is unmapped
    result = materials.friction_lookup(asked.material, against=against_material,
                                       state=m.state, table=table)
    query = f"{asked.material}" + (f" against {against_material}" if against_material else "")
    tags = {"dataset": m.dataset, "tier": result.tier, "tier_name": result.tier_name,
            "grade": result.grade or "none (default)", "subject": asked.role,
            "against_known": against_material is not None}
    case = scoring.Case(m.label, m.truth, result.estimate.mean, result.estimate.std, tags)
    return Scored(m, case, baseline, result=result, query=query)


def score_all(measurements, mapping, subject="object", table=None):
    return [score_one(m, mapping, subject=subject, table=table) for m in measurements]


# ---- the report -----------------------------------------------------------------
def _pair_line(p):
    """One published row of friction_pairs.csv, short enough for a table cell."""
    rng = f"{p.low:g}" if p.low == p.high else f"{p.low:g} to {p.high:g}"
    return f"{p.surface_a} on {p.surface_b}, {p.state}, {rng} [{p.source.key}]"


def _case_table(scored):
    lines = ["| object on surface | measured | table asked for | tier | grade | table says | "
             "error | stds off |", "|---|---|---|---|---|---|---|---|"]
    for s in scored:
        m = s.measurement
        if s.case is None:
            lines.append(f"| {m.label} | {m.truth:.3f} | (unmapped) | - | - | - | - | - |")
            continue
        c = s.case
        lines.append(f"| {m.label} | {m.truth:.3f} | {s.query} | {c.tags['tier']} | "
                     f"{c.tags['grade']} | {c.mean:.3f} ± {c.std:.3f} | {c.error:+.3f} | "
                     f"{c.z:.1f} |")
    return "\n".join(lines)


def _breakdown_tables(cases):
    """The same summary split three ways: by lookup tier, by grade & by which
    side of the pair the table was asked about. Returns markdown lines."""
    out = []
    for tag, title in (("tier", "lookup tier"), ("grade", "grade"),
                       ("subject", "side asked about")):
        parts = scoring.breakdown(cases, tag)
        if tag == "tier":
            names = {c.tags["tier"]: c.tags["tier_name"] for c in cases}
            parts = {f"{k} ({names[k]})": v for k, v in parts.items()}
        out += [scoring.summary_table(f"by {title}", parts.items()), ""]
    return out


def dataset_report(name, scored):
    """The markdown section for one dataset."""
    state, why = DATASET_STATE[name]
    mapped = [s for s in scored if s.case is not None]
    unmapped = [s for s in scored if s.case is None]
    cases = [s.case for s in mapped]
    out = [f"#### {DATASET_TITLES[name]}", "",
           f"Table asked for **{state}** friction ({why}). Mapped: **{len(mapped)} of "
           f"{len(scored)}**.", ""]
    if unmapped:
        out.append("Unmapped, not scored: " + "; ".join(
            f"{s.measurement.label} ({s.measurement.truth:.3f})" for s in unmapped) + ".")
        out.append("")
    rows = [("material table", scoring.summarise(cases)),
            ("default, same cases", scoring.summarise([s.baseline for s in mapped])),
            ("default, all cases", scoring.summarise([s.baseline for s in scored]))]
    out += [scoring.summary_table("estimator", rows), ""]
    out += _breakdown_tables(cases)
    out += [_case_table(scored), ""]
    if mapped:
        out.append("Worst misses & the published rows behind them:")
        out.append("")
        for s in sorted(mapped, key=lambda s: s.case.abs_error, reverse=True)[:5]:
            c = s.case
            rows_used = "; ".join(_pair_line(p) for p in s.result.pairs) or "no rows (default)"
            out.append(f"- **{c.label}**: measured {c.truth:.3f}, table {c.mean:.3f} ± "
                       f"{c.std:.3f} ({c.error:+.3f}, {c.z:.1f} std) from `{s.query}`, "
                       f"tier {c.tags['tier']}. Rows: {rows_used}.")
        out.append("")
    return "\n".join(out)


def pooled_report(all_scored, title):
    """Summary across datasets (only meaningful for the same friction state)."""
    mapped = [s for s in all_scored if s.case is not None]
    cases = [s.case for s in mapped]
    rows = [("material table", scoring.summarise(cases)),
            ("default, same cases", scoring.summarise([s.baseline for s in mapped])),
            ("default, all cases", scoring.summarise([s.baseline for s in all_scored]))]
    out = [f"#### {title}", "", f"Mapped: {len(mapped)} of {len(all_scored)}.", "",
           scoring.summary_table("estimator", rows), ""]
    out += _breakdown_tables(cases)
    return "\n".join(out)


def rank_report(scored):
    """SMDRA only: does the table put the materials in the measured order?"""
    mapped = [s for s in scored if s.case is not None]
    rho = scoring.rank_correlation([s.case.truth for s in mapped],
                                   [s.case.mean for s in mapped])
    order_true = ", ".join(s.measurement.surface for s in
                           sorted(mapped, key=lambda s: s.case.truth))
    order_table = ", ".join(s.measurement.surface for s in
                            sorted(mapped, key=lambda s: s.case.mean))
    rho_text = "undefined" if rho is None else f"{rho:+.2f}"
    return (f"Ranking of the {len(mapped)} mapped materials, low to high. Measured: "
            f"{order_true}. Table: {order_table}. Spearman rank correlation {rho_text} "
            f"(n = {len(mapped)}, far too few to mean much).\n")


def build_report(data_root="data", mapping_path=None, subject="object"):
    mapping = load_mapping(mapping_path) if mapping_path else load_mapping()
    measurements = load_measurements(data_root)
    scored = {name: score_all(ms, mapping, subject=subject)
              for name, ms in measurements.items()}
    out = [f"Preferred side asked about: **{subject}**.", ""]
    for name in ("idpp", "nerf2physics", "smdra"):
        out.append(dataset_report(name, scored[name]))
        if name == "smdra":
            out.append(rank_report(scored[name]))
    out.append(pooled_report(scored["idpp"] + scored["nerf2physics"],
                             "IDPP & NeRF2Physics pooled (both verified kinetic)"))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data", help="folder holding the answer-key label files")
    ap.add_argument("--mapping", default=None, help="a different mapping CSV")
    ap.add_argument("--subject", default="object", choices=("object", "surface"),
                    help="which side to ask the table about when both are mapped")
    a = ap.parse_args(argv)
    print(build_report(a.data, a.mapping, a.subject))


if __name__ == "__main__":
    main()
