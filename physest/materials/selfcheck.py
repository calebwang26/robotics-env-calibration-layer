"""Checks the material table can run on itself, with no outside data.

    uv run python -m physest.materials.selfcheck

Two things are printed.

1. The table's own disagreement (`Spread`): how much two published friction
   values differ when they are for the same pair, for the same material
   against two counter-surfaces, & so on. These numbers are the floors on the
   std of every friction answer, so this is where to look them up.

2. A leave-one-source-out test. For every material that has rows from two or
   more independent source groups, one group is hidden, the table is asked
   about the material from the rows that are left, & the hidden group's rows
   are treated as the truth. If the std is honest, about 68% of the hidden
   values fall inside 1 std & about 95% inside 2.

   The test is run twice: with the std as the lookup now builds it, & with
   the old extra multiplier per grade (x1.5 for a single source). It is the
   evidence for dropping that multiplier: if single-source answers (grade C)
   are already covered as often as multi-source ones without it, the
   multiplier only makes them wider than they need to be.

   Limits: the hidden rows come from the same handbooks & papers as the rest,
   so they are not independent of how the floor was measured. This checks
   that the rule is self-consistent; it is not a test against the world.
   Scoring against measured friction lives in eval/answer_keys.
"""

from dataclasses import replace

from physest.materials.table import (SPREAD_KINDS, LookupRules, default_table,
                                     friction_lookup)


def leave_one_group_out(table, rules=None):
    """[(material, state, hidden group, grade of the answer, z), ...]

    z = |hidden row's midpoint - answer's mean| / answer's std.
    """
    rules = rules or table.rules
    out = []
    for m in table.materials.values():
        if m.friction_as:        # borrowed rows would be counted twice
            continue
        for state in ("kinetic", "static"):
            rows = table.pairs_for(m.name, state)
            groups = {p.source.independence_group for p in rows}
            if len(groups) < 2:
                continue
            for hidden in sorted(groups):
                kept = tuple(p for p in table.pairs if p.source.independence_group != hidden)
                # The spread is NOT re-measured without the hidden group: a
                # small leak, noted in the module docstring.
                answer = friction_lookup(m.name, state=state,
                                         table=replace(table, pairs=kept, rules=rules))
                if answer.tier not in (2, 3):
                    continue
                for p in rows:
                    if p.source.independence_group == hidden:
                        z = abs((p.low + p.high) / 2 - answer.estimate.mean) / answer.estimate.std
                        out.append((m.name, state, hidden, answer.grade, z))
    return out


def coverage(results):
    """(n, share inside 1 std, share inside 2 std) for a list from above."""
    n = len(results)
    if n == 0:
        return 0, None, None
    return (n, sum(1 for r in results if r[4] <= 1) / n,
            sum(1 for r in results if r[4] <= 2) / n)


def report(table=None):
    table = table or default_table()
    sp = table.spread
    lines = ["The table's own disagreement", ""]
    lines.append(f"kinetic / static, median of {sp.n_ratio} pairs that give both: "
                 f"{sp.kinetic_over_static:.3f}; scatter of ln(ratio), 68% half-width: "
                 f"{sp.ratio_log_sd:.3f}")
    lines.append("")
    lines.append("d = 68th percentile of |ln(value 1 / value 2)|, & how many row pairs it rests on")
    lines.append(f"{'state':9s}" + "".join(f"{k:>18s}" for k in SPREAD_KINDS))
    for state in ("kinetic", "static", "both"):
        cells = []
        for kind in SPREAD_KINDS:
            v, n = sp.d.get((state, kind), (None, 0))
            cells.append(f"{'-' if v is None else format(v, '.3f'):>10s} (n={n:3d})")
        lines.append(f"{state:9s}" + "".join(cells))
    fam = ", ".join(f"{k} {v:.3f} (n={n})" for k, (v, n) in sorted(sp.family_d.items()))
    lines.append(f"between two members of one family: {fam}")
    lines += ["", "Leave one source group out", ""]
    for name, rules in (("std as built now (no grade multiplier)", replace(table.rules, grade_factor=False)),
                        ("with the old multiplier per grade", replace(table.rules, grade_factor=True)),
                        ("old flat 20% floor & old multiplier", LookupRules(False, False, False, True))):
        res = leave_one_group_out(table, rules)
        lines.append(name)
        for label, part in (("all", res),
                            ("answer rests on 1 group (grade C)", [r for r in res if r[3] == "C"]),
                            ("answer rests on 2+ groups (grade A or B)", [r for r in res if r[3] != "C"])):
            n, in1, in2 = coverage(part)
            cov = "-" if not n else f"inside 1 std {in1:.0%}, inside 2 std {in2:.0%}"
            lines.append(f"  {label:42s} n={n:3d}  {cov}")
    lines.append("")
    lines.append("A calibrated std gives about 68% & 95%.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
