"""The container model: what a container weighs & where its weight sits,
given whatever is known about it.

A bottle, can, jar, box or bin is a shell plus contents. Its mass can change
several-fold between full & empty, so "the mass of the bottle" is not one
number until we say how full it is. This file holds the arithmetic that ties
the pieces together, in plain code:

    net_mass       = density x capacity                 contents when full
    contents_mass  = fill_fraction x net_mass           contents right now
    mass           = mass_empty + contents_mass         what a scale would read
    mass_empty     = allowance(package type, net_mass)  only when nothing better is known

Give `solve` any subset of those quantities & it works out the rest, each
with an uncertainty & one line saying how it was arrived at. It never fills a
gap silently: if the fill level is not given, the total mass is not computed
(call `mass_at_fill` to state a fill, or pass `UNKNOWN_FILL` to say "could be
anything from empty to full").

Words, as used here:
    capacity       volume of contents when the container is as full as it is
                   sold or meant to be used. A "750 ml" bottle has capacity
                   750 ml. The air gap above the liquid (headspace) is not
                   modelled: a net volume printed on a pack IS the capacity.
    net_mass       mass of the contents at fill_fraction 1 ("NET WT 340 g").
    fill_fraction  contents now / contents when full, 0 to 1.
    mass_empty     the shell: bottle + cap + label, or can, or carton + inner bag.
    mass           shell + contents now. Called gross mass when full.

Center of mass (`com_z`). The model is the simplest one that can be right
for an upright container, & only that:

    - the container stands upright & is a straight prism: the same
      cross-section from bottom to top (a can, a box, roughly a jar; NOT a
      wine bottle with a long neck);
    - the empty shell's own center of mass is at half its height;
    - the contents fill from the bottom, level, to a height of
      fill_fraction x height, so their center is at half that.

So a full or an empty container balances at its middle, & a partly filled one
lower. The result is the vertical offset from the geometric center, negative
meaning lower, in the shared format's `com_z`. A tilted or moving container
with liquid in it is outside this model: the liquid moves.

Uncertainty. Every value is a mean & a std. Each given number & each table
lookup is a "root": an independent source of doubt. Every derived value
remembers how much of its std comes from each root (`parts`), so when two
derived values that share a root are combined (shell = ratio x net mass, then
total = shell + net mass), the shared doubt is counted once & with the right
sign instead of being treated as two independent errors. The propagation is
first order (a straight-line approximation of each formula around its mean),
which is the usual choice & is good while the stds are small next to the
means.

Only the standard library is used.
"""

import math
from dataclasses import dataclass, field

from physest.containers import contents as contents_table

# The quantities the model knows, with their SI units. The four names shared
# with estimates/format.py (mass, mass_empty, capacity, fill_fraction) use the
# units that file fixes for them.
UNITS = {
    "mass_empty": "kg",
    "capacity": "m^3",
    "density": "kg/m^3",
    "net_mass": "kg",
    "fill_fraction": "dimensionless",
    "contents_mass": "kg",
    "mass": "kg",
    "height": "m",
    "com_z": "m",
}
# What a caller may give. com_z & contents_mass are outputs only.
INPUTS = ("mass_empty", "capacity", "density", "net_mass", "fill_fraction", "mass", "height")


class ContainerError(ValueError):
    """The inputs are malformed or contradict each other."""


@dataclass(frozen=True)
class Value:
    """One quantity: mean +- std in SI units, & where it came from.

    how    one line for a person: "given", "density x capacity", ...
    parts  {root name: signed std contribution}. std is the root-sum-square
           of these. A value given by the caller has one part, itself.
    """

    mean: float
    std: float = 0.0
    how: str = "given"
    parts: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        for what, x in (("mean", self.mean), ("std", self.std)):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ContainerError(f"{what} must be a finite number, got {x!r}")
        if self.std < 0:
            raise ContainerError(f"std must be >= 0, got {self.std}")


# "Nothing is known about how full it is": equally likely anywhere from empty
# to full. A flat spread over 0..1 has mean 0.5 & std 1/sqrt(12) = 0.289.
# This is a statement of ignorance, not an estimate: pass it on purpose.
UNKNOWN_FILL = Value(0.5, 1 / math.sqrt(12), "unknown: flat spread from empty to full")
# A product as sold, unopened.
FULL = Value(1.0, 0.0, "full, as sold")
EMPTY = Value(0.0, 0.0, "empty")


def _root(name, value):
    """A given value as a root of uncertainty: its own & only part."""
    return Value(value.mean, value.std, value.how, {name: value.std})


def _derive(fn, inputs, how):
    """Apply `fn` to Values, carrying the uncertainty through.

    For each input, the slope of fn is measured numerically (nudge the input
    a little each way & see how much the output moves). The output's
    dependence on each root is then the sum, over inputs, of slope x that
    input's dependence on the root.
    """
    means = [v.mean for v in inputs]
    out = fn(*means)
    parts = {}
    for i, v in enumerate(inputs):
        if not v.parts:
            continue
        h = 1e-6 * max(abs(v.mean), 1e-9)
        hi = fn(*(means[:i] + [v.mean + h] + means[i + 1:]))
        lo = fn(*(means[:i] + [v.mean - h] + means[i + 1:]))
        slope = (hi - lo) / (2 * h)
        for root, contribution in v.parts.items():
            parts[root] = parts.get(root, 0.0) + slope * contribution
    std = math.sqrt(sum(c * c for c in parts.values()))
    return Value(out, std, how, parts)


def com_z_offset(mass_empty, contents_mass, fill_fraction, height):
    """Vertical center-of-mass offset from the geometric center, in meters,
    for the upright-prism model in this file's docstring. Zero when empty or
    full, negative (lower) in between.

    Shell: mass_empty at height/2. Contents: contents_mass at
    fill_fraction x height / 2. Weighted average, minus height/2.
    """
    total = mass_empty + contents_mass
    if total <= 0:
        return 0.0
    z = (mass_empty * height / 2 + contents_mass * fill_fraction * height / 2) / total
    return z - height / 2


# Each rule: (output, inputs, formula, text). `solve` applies whichever rule
# has all its inputs known & its output unknown, until none applies. Order
# matters only between rules with the same output: the first that can fire
# wins.
_RULES = (
    ("net_mass", ("density", "capacity"), lambda d, c: d * c, "density x capacity"),
    ("capacity", ("net_mass", "density"), lambda n, d: n / d, "net mass / density"),
    ("density", ("net_mass", "capacity"), lambda n, c: n / c, "net mass / capacity"),
    ("contents_mass", ("fill_fraction", "net_mass"), lambda f, n: f * n,
     "fill fraction x net mass"),
    ("contents_mass", ("mass", "mass_empty"), lambda m, e: m - e, "mass - empty mass"),
    ("mass", ("mass_empty", "contents_mass"), lambda e, c: e + c, "empty mass + contents"),
    ("mass_empty", ("mass", "contents_mass"), lambda m, c: m - c, "mass - contents"),
    ("fill_fraction", ("contents_mass", "net_mass"), lambda c, n: c / n,
     "contents / net mass"),
    ("com_z", ("mass_empty", "contents_mass", "fill_fraction", "height"), com_z_offset,
     "upright prism, shell centered, contents filling from the bottom"),
)

# How far apart (in combined stds) two routes to the same quantity may be
# before `solve` reports that the inputs contradict each other.
CONFLICT_Z = 3.0
# & the smallest relative gap worth reporting when both stds are zero.
CONFLICT_MIN_REL = 0.02


@dataclass(frozen=True)
class Solution:
    """Everything `solve` worked out.

    values    {name: Value} for every quantity that is known or could be derived
    missing   names that could not be derived, each with what would be needed
    warnings  things a person should look at (a contradiction, a fill above 1)
    contents  the contents-table row used for the density, if one was
    """

    values: dict
    missing: dict
    warnings: tuple = ()
    contents: object = None

    def __getitem__(self, name):
        return self.values[name]

    def get(self, name):
        return self.values.get(name)


_NEEDS = {
    "net_mass": "the net contents, or a capacity & what the contents are",
    "capacity": "a capacity, or the net contents & what they are",
    "density": "what the contents are, or both net mass & capacity",
    "mass_empty": "the empty mass, the total mass with the contents known, or a package type",
    "fill_fraction": "how full it is: a stated fill, or the total & empty masses",
    "contents_mass": "the net contents & how full it is",
    "mass": "the empty mass (or a package type), the net contents & how full it is",
    "com_z": "empty mass, contents, fill fraction & the container's height",
}


def _as_value(name, x):
    if x is None:
        return None
    if isinstance(x, Value):
        return x
    if isinstance(x, (tuple, list)) and len(x) == 2:
        return Value(x[0], x[1])
    return Value(x)


def solve(*, mass_empty=None, capacity=None, net_mass=None, net_volume=None,
          contents=None, density=None, fill_fraction=None, mass=None, height=None,
          allowance=None):
    """Work out everything that follows from what is given.

    Every quantity is optional & in SI units (kg, m^3, kg/m^3, m). Each may
    be a plain number (taken as exact), a (mean, std) pair, or a Value.

    net_volume  a volume printed on the pack; the same thing as `capacity`
                (give one of the two).
    contents    a name the contents table knows ("water", "flour"); supplies
                the density when `density` is not given.
    allowance   a function `net_mass_kg -> (shell_kg, shell_std_kg, how)`
                giving the typical shell mass for this KIND of package (see
                allowance.py). Used only if the empty mass can be had no
                other way. When a capacity or net volume was given, it is
                called with the mass of that volume of water.

    Returns a Solution. Raises ContainerError on bad input: a negative or
    non-finite number, a fill outside 0..1, or both capacity & net_volume.
    """
    if capacity is not None and net_volume is not None:
        raise ContainerError("give capacity or net_volume, not both: here they are the same "
                             "quantity (headspace is not modelled)")
    given = {
        "mass_empty": mass_empty, "capacity": capacity if capacity is not None else net_volume,
        "density": density, "net_mass": net_mass, "fill_fraction": fill_fraction,
        "mass": mass, "height": height,
    }
    values, warnings = {}, []
    for name, x in given.items():
        v = _as_value(name, x)
        if v is None:
            continue
        if v.mean < 0 or (v.mean == 0 and name in ("capacity", "density", "net_mass", "mass",
                                                   "height")):
            raise ContainerError(f"{name} must be positive, got {v.mean}")
        if name == "fill_fraction" and v.mean > 1:
            raise ContainerError(f"fill_fraction must be between 0 & 1, got {v.mean}")
        if name == "capacity" and net_volume is not None and v.how == "given":
            v = Value(v.mean, v.std, "net volume printed on the pack (headspace not modelled)")
        values[name] = _root(name, v)

    row = None
    if contents is not None and "density" not in values:
        row = contents_table.lookup(contents)
        if row is None:
            warnings.append(f"contents {contents!r} are not in the contents table: no density")
        else:
            values["density"] = _root("density", Value(
                row.density_mean, row.density_std,
                f"contents table: {row.name}, {row.density_low:g} to {row.density_high:g} "
                f"kg/m^3 from {len(row.quotes)} quoted value(s)"))

    def run_rules():
        progress = True
        while progress:
            progress = False
            for out, ins, fn, how in _RULES:
                if out in values or not all(i in values for i in ins):
                    continue
                if out in ("capacity", "density", "fill_fraction") and values[ins[1]].mean <= 0:
                    continue  # would divide by zero
                values[out] = _derive(fn, [values[i] for i in ins], how)
                progress = True

    run_rules()
    # The packaging allowance is the last resort for the shell's mass: only
    # when no measurement or subtraction gives it.
    if "mass_empty" not in values and allowance is not None and "net_mass" in values:
        net = values["net_mass"]
        if "capacity" in given and given["capacity"] is not None:
            # Sold by volume: the allowance was fitted reading "500 ml" as 500,
            # the same as "500 g", so it is asked with the mass of that much
            # water rather than of that much oil or syrup.
            net = _derive(lambda c: c * 1000.0, [values["capacity"]], "")
        shell, shell_std, how = allowance(net.mean)
        # Its slope with net mass, so that doubt about the net mass carries
        # into the shell with the right sign.
        h = 1e-6 * max(net.mean, 1e-9)
        slope = (allowance(net.mean + h)[0] - allowance(net.mean - h)[0]) / (2 * h)
        parts = {root: slope * c for root, c in net.parts.items()}
        parts["allowance"] = shell_std
        values["mass_empty"] = Value(shell, math.sqrt(sum(c * c for c in parts.values())),
                                     how, parts)
        run_rules()

    # Cross-checks: when more was given than needed, the three identities
    # should hold. A large gap means two inputs describe different things
    # (a pack weight & a single item's contents, say).
    def gap(name, other, text):
        a = values.get(name)
        if a is None or other is None:
            return
        tol = max(CONFLICT_Z * math.hypot(a.std, other.std),
                  CONFLICT_MIN_REL * max(abs(a.mean), abs(other.mean)))
        if abs(a.mean - other.mean) > tol:
            warnings.append(f"inputs disagree: {name} is {a.mean:.4g} but {text} gives "
                            f"{other.mean:.4g}")

    v = values
    if all(k in v for k in ("density", "capacity")):
        gap("net_mass", _derive(lambda d, c: d * c, [v["density"], v["capacity"]], ""),
            "density x capacity")
    if all(k in v for k in ("mass_empty", "contents_mass")):
        gap("mass", _derive(lambda e, c: e + c, [v["mass_empty"], v["contents_mass"]], ""),
            "empty mass + contents")
    if all(k in v for k in ("fill_fraction", "net_mass")):
        gap("contents_mass", _derive(lambda f, n: f * n, [v["fill_fraction"], v["net_mass"]], ""),
            "fill fraction x net mass")

    if "mass_empty" in v and v["mass_empty"].mean < 0:
        warnings.append(f"derived empty mass is negative ({v['mass_empty'].mean:.4g} kg): the "
                        "total is less than the contents")
    if "fill_fraction" in v and not (0 <= v["fill_fraction"].mean <= 1):
        warnings.append(f"derived fill fraction is {v['fill_fraction'].mean:.3g}, outside 0 to 1")

    missing = {name: need for name, need in _NEEDS.items() if name not in values}
    return Solution(values, missing, tuple(warnings), row)


def mass_at_fill(solution_or_kwargs, fill_fraction):
    """Total mass (a Value, kg) at a STATED fill, whatever fill was given
    before. Needs the empty mass & the net mass to be known or derivable.

    solution_or_kwargs  a Solution from `solve`, or the keyword arguments
                        `solve` takes as a dict
    fill_fraction       number, (mean, std) or Value; e.g. FULL, EMPTY,
                        UNKNOWN_FILL
    """
    s = solution_or_kwargs if isinstance(solution_or_kwargs, Solution) \
        else solve(**solution_or_kwargs)
    for need in ("mass_empty", "net_mass"):
        if need not in s.values:
            raise ContainerError(f"cannot give a mass at a stated fill: {need} is unknown "
                                 f"(needs {s.missing[need]})")
    fill = _root("stated_fill", _as_value("fill_fraction", fill_fraction))
    if not 0 <= fill.mean <= 1:
        raise ContainerError(f"fill_fraction must be between 0 & 1, got {fill.mean}")
    return _derive(lambda e, n, f: e + f * n, [s["mass_empty"], s["net_mass"], fill],
                   "empty mass + stated fill x net mass")


def com_z_at_fill(solution, fill_fraction):
    """Vertical center-of-mass offset (a Value, m) at a stated fill, by the
    upright-prism model. Needs empty mass, net mass & height."""
    for need in ("mass_empty", "net_mass", "height"):
        if need not in solution.values:
            raise ContainerError(f"cannot give a center of mass: {need} is unknown")
    fill = _root("stated_fill", _as_value("fill_fraction", fill_fraction))
    return _derive(lambda e, n, f, h: com_z_offset(e, f * n, f, h),
                   [solution["mass_empty"], solution["net_mass"], fill, solution["height"]],
                   "upright prism at a stated fill")


def lowest_com_fill(mass_empty, net_mass):
    """The fill fraction at which the upright-prism center of mass is lowest.

    Filling an empty container first lowers its center of mass (the contents
    sit low), then raises it back to the middle as it fills. The turning
    point is where the contents' surface passes the center of mass itself:
    f = (sqrt(1 + r) - 1) / r with r = net_mass / mass_empty. A light shell
    (large r) has its lowest point at a small fill.
    """
    if mass_empty <= 0:
        return 0.0
    r = net_mass / mass_empty
    return (math.sqrt(1 + r) - 1) / r if r > 0 else 0.5
