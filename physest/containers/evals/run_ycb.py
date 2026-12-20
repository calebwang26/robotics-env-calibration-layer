"""Set 2 of the protocol: twelve-at-most YCB packages, weighed on a scale.

    uv run --locked python -m physest.containers.evals.run_ycb

Inputs are fixed in ycb_containers.csv (what an earlier run's describe step
wrote down from the photos, & my reading of the kind of package); the truth
is Table 2 of the YCB paper (eval/answer_keys/ycb_table2.csv). The net
weight is read from `net_text` by the regex reader in ../extract.py, so the
number scored is one the code parsed, not one typed in by hand.
"""

import csv
import os

from physest.containers import allowance, extract, model
from physest.containers.evals import scoring

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "ycb_containers.csv")
ANSWERS = os.path.join("eval", "answer_keys", "ycb_table2.csv")


def run(inputs=INPUTS, answers=ANSWERS):
    """[(row, Case or None, why)] in the order of the inputs file."""
    with open(answers, newline="", encoding="utf-8") as f:
        # Some rows of the answer key have no mass (the paper left them blank).
        truth = {r["id"]: float(r["mass_g"]) / 1000.0 for r in csv.DictReader(f)
                 if r["mass_g"].strip()}
    with open(inputs, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        facts = extract.extract_facts_regex("", title=r["net_text"])
        if facts.net_mass is None:
            out.append((r, None, "no single net weight could be parsed from the text"))
            continue
        s = model.solve(net_mass=facts.net_mass.value, fill_fraction=model.FULL,
                        allowance=allowance.for_type(r["package_type"]))
        out.append((r, scoring.Case(
            id=r["ycb_id"], kind=r["package_type"], predicted=s["mass"].mean,
            std=s["mass"].std, truth=truth[r["ycb_id"]], net=s["net_mass"].mean,
            shell_predicted=s["mass_empty"].mean), ""))
    return out


def report(results):
    lines = ["| YCB object | tier | kind of package | net read | predicted gross | "
             "measured gross | error | off by (stds) | net alone: error |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r, c, why in results:
        if c is None:
            lines.append(f"| {r['name']} | {r['tier']} | {r['package_type']} | {why} | | | | | |")
            continue
        signed = (c.predicted - c.truth) / c.truth
        lines.append(
            f"| {r['name']} | {r['tier']} | {c.kind} | {c.net * 1000:.0f} g | "
            f"{c.predicted * 1000:.0f} ± {c.std * 1000:.0f} g | {c.truth * 1000:.0f} g | "
            f"{100 * signed:+.1f}% | {c.z:.1f} | {100 * (c.net - c.truth) / c.truth:+.1f}% |")
    cases = [(r, c) for r, c, _ in results if c is not None]
    tiers = [(f"Tier {t}", [c for r, c in cases if r["tier"] == t]) for t in ("A", "B")]
    return "\n".join(lines + ["", scoring.table(tiers + [("Both tiers", [c for _, c in cases])])])


def main():
    print(report(run()))


if __name__ == "__main__":
    main()
