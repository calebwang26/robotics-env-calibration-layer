"""Load cell counts to newtons, from objects of known weight (tracker item A24).

    uv run python -m rig.newtons loads.csv force.json

`loads.csv` has one line per recording, `grams, file`: a `rig.force_log` file made while that
weight loaded the cell ALONG THE PUSH DIRECTION, as mounted. Grams are positive when the weight
presses the rod back, as a box does, & negative when it pulls the rod forwards. Include 0 g,
best before & after the others, so that drift shows.

The scale (newtons per count) is used for every push. The zero is not: it drifts & depends on how
the cell hangs, so each push measures its own while the rod touches nothing (`rig/assemble.py`).
"""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rig import force_log

GRAVITY = 9.81
WEIGHED_TO = 1e-4      # kg, the scale's last digit
GOOD_SCALE = 0.01      # plan: 3% or better in all, & this is only one part of it
STEADY = 0.02          # N, how far a load's two halves may differ
BEYOND = 1.2           # forces up to this times the heaviest load are trusted


@dataclass(frozen=True)
class Newtons:
    per_count: float      # N
    per_count_sd: float
    zero: float           # counts
    zero_sd: float
    left_over: float      # N, rms distance of the loads from the line
    heaviest: float       # N

    def __call__(self, counts, zero=None):
        return (np.asarray(counts) - (self.zero if zero is None else zero)) * self.per_count

    @property
    def scale_error(self):
        """Share of the force, one standard deviation."""
        return self.per_count_sd / abs(self.per_count)


def fit(counts, newtons):
    """A straight line through mean counts [n] at known forces [n], n at least 3."""
    counts, newtons = np.asarray(counts, dtype=float), np.asarray(newtons, dtype=float)
    if len(counts) < 3 or len(np.unique(newtons)) < 3:
        raise ValueError("at least 3 different loads are needed, 0 g among them")
    A = np.column_stack([np.ones_like(newtons), newtons])
    (zero, slope), *_ = np.linalg.lstsq(A, counts, rcond=None)
    if abs(slope) * np.ptp(newtons) < 1:   # count
        raise ValueError("the counts do not change with the load")
    off = counts - A @ (zero, slope)
    # Never surer than the weighing: 3 loads can lie on a line by luck.
    sd = max(math.sqrt(np.sum(off ** 2) / (len(counts) - 2)), abs(slope) * WEIGHED_TO * GRAVITY)
    zero_sd, slope_sd = sd * np.sqrt(np.diag(np.linalg.inv(A.T @ A)))
    return Newtons(1 / slope, slope_sd / slope ** 2, zero, zero_sd,
                   float(np.sqrt(np.mean(off ** 2)) / abs(slope)), float(np.abs(newtons).max()))


def worries(n):
    out = []
    if n.scale_error > GOOD_SCALE:
        out.append(f"the scale is only known to {100 * n.scale_error:.1f}%; use heavier or more loads")
    if n.left_over > 0.01 * n.heaviest:
        out.append(f"the loads miss a straight line by {n.left_over:.3f} N rms: rubbing, drift or a wrong weight")
    return out


def save(path, n):
    Path(path).write_text(json.dumps({k: float(v) for k, v in asdict(n).items()}, indent=1))


def load(path):
    return Newtons(**json.loads(Path(path).read_text()))


def from_file(path):
    """Fit a `loads.csv`. Returns (Newtons, [(grams, mean counts, drift within the recording, counts)])."""
    path, rows = Path(path), []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if row and not row[0].lstrip().startswith("#"):
                counts = force_log.load(path.parent / row[1].strip()).counts
                half = len(counts) // 2
                rows.append((float(row[0]), counts.mean(), counts[half:].mean() - counts[:half].mean()))
    if not rows:
        raise ValueError(f"{path} lists no recordings")
    grams, counts, _ = np.array(rows).T
    return fit(counts, grams / 1000 * GRAVITY), rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("loads")
    p.add_argument("out")
    a = p.parse_args()
    n, rows = from_file(a.loads)
    for grams, counts, drift in rows:
        off = n(counts) - grams / 1000 * GRAVITY
        unsteady = "  NOT STEADY: let it stop swinging" if abs(drift * n.per_count) > STEADY else ""
        print(f"{grams:8.1f} g  {counts:12.0f} counts  {off:+.4f} N off the line{unsteady}")
    print(f"{1 / n.per_count:.1f} counts a newton, +-{100 * n.scale_error:.2f}%; "
          f"zero {n.zero:.0f} +-{n.zero_sd:.0f} counts ({abs(n.zero_sd * n.per_count):.4f} N)")
    for w in worries(n):
        print("WARNING:", w)
    save(a.out, n)


if __name__ == "__main__":
    main()
