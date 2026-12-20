"""Shared scoring for the container evaluations: one way to compute the
numbers the protocol in ../README.md asks for, so every set reports the same
thing.

A `Case` is one product: the predicted gross mass with its std, the true
gross mass, & the net contents (the baseline's answer). All in kilograms.
Only the standard library is used.
"""

import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    kind: str            # kind of package, for the per-kind table
    predicted: float     # gross mass, kg
    std: float
    truth: float         # gross mass, kg
    net: float           # net contents, kg: what the baseline answers
    shell_predicted: float | None = None
    shell_truth: float | None = None

    @property
    def rel_error(self):
        return abs(self.predicted - self.truth) / self.truth

    @property
    def baseline_rel_error(self):
        return abs(self.net - self.truth) / self.truth

    @property
    def z(self):
        """How many of its own stds the prediction is off by."""
        return abs(self.predicted - self.truth) / self.std if self.std > 0 else float("inf")


def summarise(cases):
    """The protocol's numbers for a list of cases, as a dict."""
    n = len(cases)
    if n == 0:
        return {"n": 0}
    err = [c.rel_error for c in cases]
    base = [c.baseline_rel_error for c in cases]
    shells = [abs(c.shell_predicted - c.shell_truth) / c.shell_truth for c in cases
              if c.shell_truth and c.shell_predicted is not None]
    return {
        "n": n,
        "median_error": statistics.median(err), "mean_error": statistics.fmean(err),
        "baseline_median_error": statistics.median(base),
        "baseline_mean_error": statistics.fmean(base),
        "within_5": sum(e <= 0.05 for e in err) / n,
        "within_10": sum(e <= 0.10 for e in err) / n,
        "baseline_within_5": sum(e <= 0.05 for e in base) / n,
        "baseline_within_10": sum(e <= 0.10 for e in base) / n,
        "inside_1_std": sum(c.z <= 1 for c in cases) / n,
        "inside_2_std": sum(c.z <= 2 for c in cases) / n,
        "shell_median_error": statistics.median(shells) if shells else None,
        # Signed, to show a systematic lean: positive = predicts too heavy.
        "median_signed_error": statistics.median((c.predicted - c.truth) / c.truth
                                                 for c in cases),
    }


def pct(x, digits=1):
    return "" if x is None else f"{100 * x:.{digits}f}%"


HEADER = ("| | n | median error | mean error | within 5% | within 10% | inside 1 std | "
          "inside 2 std | net alone: median | net alone: mean | net alone: within 5% | "
          "shell mass: median error |\n|---|---|---|---|---|---|---|---|---|---|---|---|")


def row(name, s):
    if not s.get("n"):
        return f"| {name} | 0 | | | | | | | | | | |"
    return (f"| {name} | {s['n']:,} | {pct(s['median_error'])} | {pct(s['mean_error'])} | "
            f"{pct(s['within_5'], 0)} | {pct(s['within_10'], 0)} | {pct(s['inside_1_std'], 0)} | "
            f"{pct(s['inside_2_std'], 0)} | {pct(s['baseline_median_error'])} | "
            f"{pct(s['baseline_mean_error'])} | {pct(s['baseline_within_5'], 0)} | "
            f"{pct(s['shell_median_error'], 0)} |")


def table(named_case_lists):
    """Markdown table, one row per (name, cases)."""
    return "\n".join([HEADER] + [row(name, summarise(cases)) for name, cases in named_case_lists])


def by_kind(cases):
    """[(kind, cases)] sorted by how many cases each kind has."""
    groups = {}
    for c in cases:
        groups.setdefault(c.kind, []).append(c)
    return sorted(groups.items(), key=lambda kv: -len(kv[1]))
