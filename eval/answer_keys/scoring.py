"""Scoring an estimate ("best guess +- uncertainty") against a measured truth.

This file is plain arithmetic: no material table, no datasets, no network.
`friction.py` & `ycb_mass.py` build the cases; this file turns a list of
cases into the numbers reported in RESULTS.md.

Two questions are asked of every estimator:

  * Is the best guess close?  -> absolute error & relative error.
  * Is the stated uncertainty honest?  -> how often the truth falls inside
    +-1 std & +-2 std of the guess. For a well-calibrated Gaussian those are
    about 68% & 95%. Much lower means overconfident (std too small); much
    higher means the std is wider than it needs to be.

Small-sample warning: with n cases, a share can only move in steps of 1/n.
`share_interval` gives a rough 95% range for a share so nobody reads "5 of 6"
as "83%, clearly above 68%".
"""

import math
from dataclasses import dataclass, field

# What a calibrated Gaussian would give, for the report's "expected" column.
EXPECTED_WITHIN_1 = 0.683
EXPECTED_WITHIN_2 = 0.954


@dataclass(frozen=True)
class Case:
    """One estimate next to its measured answer.

    label   what was estimated, for a person ("lego on gray-towel")
    truth   the measured value
    mean    the estimator's best guess
    std     the estimator's stated uncertainty (one standard deviation)
    tags    anything to group by later, e.g. {"tier": 2, "grade": "C"}
    """

    label: str
    truth: float
    mean: float
    std: float
    tags: dict = field(default_factory=dict)

    @property
    def error(self):
        """Signed error: positive means the guess was too high."""
        return self.mean - self.truth

    @property
    def abs_error(self):
        return abs(self.error)

    @property
    def rel_error(self):
        """Absolute error as a fraction of the truth (0.25 = 25% off)."""
        return self.abs_error / abs(self.truth)

    @property
    def z(self):
        """How many of its own stds the guess is from the truth."""
        return self.abs_error / self.std


def check(case):
    """Refuse cases that can't be scored, with a message naming the case."""
    for name in ("truth", "mean", "std"):
        v = getattr(case, name)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"case '{case.label}': {name} is not a finite number ({v!r})")
    if case.truth == 0:
        raise ValueError(f"case '{case.label}': truth is 0, relative error is undefined")
    if case.std <= 0:
        raise ValueError(f"case '{case.label}': std must be positive ({case.std!r})")


def summarise(cases):
    """The headline numbers for a list of cases.

    Returns a dict:
      n                 how many cases
      mae               mean absolute error (same units as the values)
      mean_rel_error    mean of |error| / truth
      bias              mean signed error (positive = guesses run high)
      within_1, within_2  share of cases with the truth inside +-1 / +-2 std
      n_within_1, n_within_2  the same as counts
    For an empty list every statistic is None (n is 0).
    """
    cases = list(cases)
    for c in cases:
        check(c)
    n = len(cases)
    if n == 0:
        return {"n": 0, "mae": None, "mean_rel_error": None, "bias": None,
                "within_1": None, "within_2": None, "n_within_1": 0, "n_within_2": 0}
    in1 = sum(1 for c in cases if c.z <= 1)
    in2 = sum(1 for c in cases if c.z <= 2)
    return {"n": n,
            "mae": sum(c.abs_error for c in cases) / n,
            "mean_rel_error": sum(c.rel_error for c in cases) / n,
            "bias": sum(c.error for c in cases) / n,
            "within_1": in1 / n, "within_2": in2 / n,
            "n_within_1": in1, "n_within_2": in2}


def breakdown(cases, tag):
    """`summarise` per value of one tag, e.g. per lookup tier.

    Returns {tag value: summary}, ordered by tag value. Cases without the tag
    are grouped under None.
    """
    groups = {}
    for c in cases:
        groups.setdefault(c.tags.get(tag), []).append(c)
    return {k: summarise(groups[k]) for k in sorted(groups, key=lambda v: (v is None, str(v)))}


def worst(cases, n=5):
    """The n cases with the largest absolute error, worst first."""
    return sorted(cases, key=lambda c: c.abs_error, reverse=True)[:n]


def share_interval(k, n, z=1.96):
    """A rough 95% range for a share k/n (the Wilson score interval).

    With 6 cases, "5 of 6 inside 1 std" is compatible with a true rate of
    anything from about 44% to 97%. Returns (low, high), or (None, None) for
    n = 0.
    """
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rank_correlation(xs, ys):
    """Spearman rank correlation: do two lists put things in the same order?

    +1 = same order, -1 = reversed. Used where absolute values can't be
    compared (SMDRA's unknown probe) but the ranking of materials still can.
    Ties get the average of their ranks. Returns None for fewer than 2 points
    or when one list is constant.
    """
    if len(xs) != len(ys):
        raise ValueError("rank_correlation needs two lists of the same length")
    if len(xs) < 2:
        return None

    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


# ---- printing -------------------------------------------------------------------
def _pct(x):
    return "-" if x is None else f"{x:.0%}"


def _num(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


SUMMARY_HEADER = ("| {what} | n | mean abs error | mean rel error | bias | "
                  "inside 1 std | inside 2 std |\n|---|---|---|---|---|---|---|")


def summary_row(name, s):
    """One markdown table row for a summary from `summarise`."""
    in1 = f"{s['n_within_1']}/{s['n']} ({_pct(s['within_1'])})" if s["n"] else "-"
    in2 = f"{s['n_within_2']}/{s['n']} ({_pct(s['within_2'])})" if s["n"] else "-"
    bias = "-" if s["bias"] is None else f"{s['bias']:+.3f}"
    return (f"| {name} | {s['n']} | {_num(s['mae'])} | {_pct(s['mean_rel_error'])} | "
            f"{bias} | {in1} | {in2} |")


def summary_table(what, named_summaries):
    """A markdown table: one row per (name, summary) pair."""
    lines = [SUMMARY_HEADER.format(what=what)]
    lines += [summary_row(name, s) for name, s in named_summaries]
    return "\n".join(lines)
