"""Fit the packaging allowance from the FIT half of the weighed packaging.

    uv run --locked python -m physest.containers.evals.fit_allowance

reads data/containers/off_packagings/ (see fetch_off.py) & rewrites
physest/containers/packaging_allowance.csv: one fitted line per kind of
package (see allowance.py for what the line means).

Only products in the fit half are read (`off.half`). The held-out half is
never opened here; it is what the allowance is later scored on.

The fit, per kind of package:
  1. a straight line through (ln net contents, ln shell mass) by least squares;
  2. the line is then shifted so that half the products lie above it & half
     below (the median, which a few wild entries cannot drag);
  3. sigma is half the distance between the 16th & 84th percentile of the
     products' distances from the line. For a bell curve that is exactly one
     std; unlike a plain std it ignores the far tails, which here are mostly
     typing slips (a full pack weighed instead of an empty one).

The choices (power law over a constant fraction; median over mean; robust
sigma) were made by leaving out a fifth of the fit half at a time &
predicting it from the rest. They are recorded in the README.
"""

import argparse
import csv
import math
import statistics

from physest.containers import allowance
from physest.containers.evals import off

COLUMNS = ("package_type", "n", "a", "b", "sigma", "net_low_g", "net_high_g", "ratio_median")
# A kind of package with fewer weighed products than this gets no line of its
# own & falls back to the all-packages line.
MIN_PRODUCTS = 30
# No kind of package is more uniform than this (as a spread of ln shell mass,
# so 0.05 is about 5%); it only matters for tiny or made-up data sets.
MIN_SIGMA = 0.05


def percentile(sorted_values, q):
    """The value a fraction q of the way through an already sorted list."""
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def fit_line(package_type, pairs):
    """allowance.Line fitted to `pairs` of (net g, shell g)."""
    x = [math.log(net) for net, _ in pairs]
    y = [math.log(shell) for _, shell in pairs]
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((xi - mx) ** 2 for xi in x)
    # Every pack the same size: the slope cannot be learned; use a plain fraction.
    b = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx if sxx > 1e-12 else 1.0
    residuals = sorted(yi - b * xi for xi, yi in zip(x, y))
    a = statistics.median(residuals)
    spread = [r - a for r in residuals]
    sigma = (percentile(spread, 0.84) - percentile(spread, 0.16)) / 2
    nets = sorted(net for net, _ in pairs)
    ratios = sorted(shell / net for net, shell in pairs)
    return allowance.Line(package_type, len(pairs), a, b, max(sigma, MIN_SIGMA),
                          percentile(nets, 0.05), percentile(nets, 0.95),
                          statistics.median(ratios))


def fit_all(products):
    """{package type: Line} from usable products, plus the all-packages line."""
    by_type = {}
    for p in products:
        by_type.setdefault(p.package_type, []).append((p.net, p.packaging_g))
    lines = {t: fit_line(t, pairs) for t, pairs in by_type.items() if len(pairs) >= MIN_PRODUCTS}
    everything = [pair for pairs in by_type.values() for pair in pairs]
    lines[allowance.UNKNOWN] = fit_line(allowance.UNKNOWN, everything)
    return lines


def fit_products(path=off.DEFAULT_PATH):
    """The products the fit may see: fit half, & passing the fixed usable rule."""
    return [p for p in off.load(path) if off.half(p.code) == "fit" and off.usable(p)[0]]


def write(lines, path=allowance.ALLOWANCE_CSV):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for t in sorted(lines, key=lambda t: (t == allowance.UNKNOWN, t)):
            ln = lines[t]
            w.writerow([ln.package_type, ln.n, f"{ln.a:.4f}", f"{ln.b:.4f}", f"{ln.sigma:.4f}",
                        f"{ln.net_low_g:.0f}", f"{ln.net_high_g:.0f}", f"{ln.ratio_median:.4f}"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=off.DEFAULT_PATH)
    ap.add_argument("--out", default=allowance.ALLOWANCE_CSV)
    args = ap.parse_args(argv)
    products = fit_products(args.data)
    lines = fit_all(products)
    write(lines, args.out)
    print(f"{len(products)} fit-half products -> {len(lines)} lines in {args.out}")
    for t, ln in sorted(lines.items(), key=lambda kv: -kv[1].n):
        print(f"  {t:17s} n={ln.n:5d}  shell = {math.exp(ln.a):7.3f} x net^{ln.b:.2f} g"
              f"   x/ {math.exp(ln.sigma):.2f}   typical shell/net {ln.ratio_median:.3f}")


if __name__ == "__main__":
    main()
