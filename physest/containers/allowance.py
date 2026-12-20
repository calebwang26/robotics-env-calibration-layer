"""Packaging allowance: the typical mass of the shell for a KIND of package.

A label says what is inside ("NET WT 340 g"); a scale also sees the jar. When
the empty mass is not known, this file supplies a typical one for the kind of
package (see package_types.py), from measured data:

    shell mass (g) = exp(a) x (net contents in g) ^ b          the typical value
    scatter        = sigma, the spread of ln(shell mass) around that line

One line per kind of package, fitted to the FIT half of the weighed packaging
in Open Food Facts by `evals/fit_allowance.py` & saved in
`packaging_allowance.csv`. Nothing here is a guess: every coefficient in that
file is computed from weighed packaging, & the file records how many products
stand behind each line.

Why a power of the net contents & not a plain fraction: a bigger pack needs
less shell per gram of contents (a jar's glass grows with its surface, its
contents with its volume). In the data b is 0.3 to 0.9, well below 1, &
inside the fit half the power law predicted left-out products better than a
constant fraction did (median error of the shell mass 34% against 44%).

How the uncertainty is stated. Shell masses scatter by a FACTOR, not by a
fixed number of grams, so sigma lives on a log scale: about two thirds of
packages are within a factor exp(sigma) of the typical value. The rest of the
project passes "mean +- std" around, so `shell_mass` converts: the value
returned is the typical (median) shell mass & the std is
typical x sinh(sigma), the average of the distance up to x exp(sigma) & down
to / exp(sigma).

Contains information from Open Food Facts (https://world.openfoodfacts.org),
which is made available under the Open Database License (ODbL) 1.0.

Only the standard library is used.
"""

import csv
import math
import os
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
ALLOWANCE_CSV = os.path.join(HERE, "packaging_allowance.csv")

# The line used when the kind of package is not known: fitted to every
# product in the fit half, whatever its package.
UNKNOWN = "unknown"


class AllowanceError(ValueError):
    """The allowance file is malformed, or a package type is not in it."""


@dataclass(frozen=True)
class Line:
    """The fitted line for one kind of package."""

    package_type: str
    n: int             # products behind the fit
    a: float           # ln(shell g) = a + b x ln(net g)
    b: float
    sigma: float       # spread of ln(shell mass) around the line
    net_low_g: float   # the middle 90% of net contents the fit saw;
    net_high_g: float  # outside it the line is an extrapolation
    ratio_median: float  # shell / net for the typical product, for reading

    def shell_g(self, net_g):
        """Typical shell mass in grams for `net_g` grams (or ml) of contents."""
        return math.exp(self.a + self.b * math.log(net_g))


def load(path=ALLOWANCE_CSV):
    """{package type: Line}. Refuses a file with a non-finite or absurd row."""
    lines = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            line = Line(row["package_type"], int(row["n"]), float(row["a"]), float(row["b"]),
                        float(row["sigma"]), float(row["net_low_g"]), float(row["net_high_g"]),
                        float(row["ratio_median"]))
            numbers = (line.a, line.b, line.sigma, line.net_low_g, line.net_high_g)
            if not all(math.isfinite(x) for x in numbers) or line.sigma <= 0 or line.n < 1:
                raise AllowanceError(f"bad allowance row for {line.package_type!r}")
            if line.package_type in lines:
                raise AllowanceError(f"{line.package_type!r} is listed twice")
            lines[line.package_type] = line
    if UNKNOWN not in lines:
        raise AllowanceError(f"the allowance file has no {UNKNOWN!r} row")
    return lines


_LINES = None


def lines():
    global _LINES
    if _LINES is None:
        _LINES = load()
    return _LINES


def shell_mass(package_type, net_mass_kg, table=None):
    """(shell mass kg, std kg, one line saying how) for this kind of package
    holding `net_mass_kg` of contents.

    A package type the table does not have (or None) falls back to the
    all-packages line, & the returned text says so. For a product sold by
    volume, pass the mass of that volume of water (1 ml = 1 g): the fit read
    millilitre labels that way.
    """
    if not (isinstance(net_mass_kg, (int, float)) and net_mass_kg > 0):
        raise AllowanceError(f"net mass must be positive, got {net_mass_kg!r}")
    table = table if table is not None else lines()
    line = table.get(package_type)
    fallback = line is None
    if fallback:
        line = table[UNKNOWN]
    net_g = net_mass_kg * 1000.0
    shell_g = line.shell_g(net_g)
    std_g = shell_g * math.sinh(line.sigma)
    how = (f"packaging allowance for {line.package_type}: typical shell {shell_g:.3g} g for "
           f"{net_g:.4g} g of contents, within a factor {math.exp(line.sigma):.2f} for about "
           f"two packages in three ({line.n} weighed products)")
    if fallback:
        how += f"; package type {package_type!r} not known, so the all-packages line was used"
    if not line.net_low_g <= net_g <= line.net_high_g:
        how += (f"; outside the {line.net_low_g:.0f} to {line.net_high_g:.0f} g the fit "
                "mostly saw, so this is an extrapolation")
    return shell_g / 1000.0, std_g / 1000.0, how


def for_type(package_type, table=None):
    """The function `model.solve(allowance=...)` expects, for one kind of package."""
    return lambda net_mass_kg: shell_mass(package_type, net_mass_kg, table)
