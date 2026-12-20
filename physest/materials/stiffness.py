"""Stiffness of a material: Young's modulus (& Poisson's ratio), with sources.

Young's modulus says how hard a material is to stretch or squeeze: stress
divided by strain, in pascals (Pa). Steel is about 200 GPa, a hard plastic 2
to 3 GPa, rubber a few MPa, a soft foam tens of kPa: seven orders of
magnitude across things found on one kitchen table. So everything here is
done on a LOG scale: "a factor of 2 either way", never "plus or minus 1 GPa".

    from physest.materials import stiffness_estimate, stiffness_lookup

    stiffness_estimate("steel")            # ParamEstimate, units "Pa"
    stiffness_estimate("oak")              # along the grain (the handbook value)
    stiffness_estimate("oak", direction="across")   # across the grain, if published
    stiffness_estimate("category:plastic") # "some hard plastic, kind unknown"
    r = stiffness_lookup("rubber")         # the full story: tier, rows, grade,
    r.t_mean, r.t_std                      # ln(Pa) & its std: the honest shape

Data: stiffness.csv (one published value per row, with the source's wording
& conditions) & mechanics_sources.csv. Tiers, grades & how the std is built
are in `mechanics.py`.

Reading the result. The shared format stores "mean +- std", a bell curve on a
plain scale. A modulus known to "a factor of 3 either way" is not that shape,
so the estimate is built as follows & says so in its note:
    mean = the geometric centre (the middle on a log scale)
    std  = half the width of the 1-std interval, [centre / f, centre * f]
Anything that needs the true shape should use `stiffness_lookup` & its
t_mean / t_std (natural log of pascals).

What a simulator can do with it: see README.md, "Stiffness & hardness". In
short, a rigid-body simulator does not use Young's modulus directly.
"""

import math
from dataclasses import replace

from estimates import ParamEstimate
from physest.materials import mechanics
from physest.materials.mechanics import (DEFAULT_DIRECTIONS, OTHER_DIRECTIONS, PropertyTable,
                                         Scale)
from physest.materials.table import DATA_DIR, default_table

STIFFNESS_FILE = "stiffness.csv"
MODULUS_UNITS = "Pa"

# Units the sources use, & the factor to pascals. psi = pounds per square
# inch; 1 psi = 6894.757 Pa exactly enough for this purpose.
_PSI = 6894.757
UNITS = {
    "youngs_modulus": {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9,
                       "N/mm2": 1e6, "kN/mm2": 1e9,   # European datasheets; 1 N/mm2 = 1 MPa
                       "psi": _PSI, "ksi": 1e3 * _PSI, "Mpsi": 1e6 * _PSI},
    "poissons_ratio": {"dimensionless": 1.0},
}
# Sanity limits, so a wrong unit is caught at load: softer than 100 Pa or
# stiffer than diamond (about 1200 GPa) is a typo. Poisson's ratio of an
# ordinary solid lies between 0 & 0.5 (cork is near 0, rubber near 0.5).
RANGES = {"youngs_modulus": (1e2, 2e12), "poissons_ratio": (-1.0, 0.5)}

# fallback_d: used only if the table cannot measure its own disagreement.
MODULUS_SCALE = Scale("log", log=True, fallback_d=0.5)
POISSON_SCALE = Scale("linear", log=False, fallback_d=0.05, lower=-1.0, upper=0.5)

_cache = {}


def load(data_dir=DATA_DIR, table=None):
    """{'youngs_modulus': PropertyTable, 'poissons_ratio': PropertyTable}."""
    table = table or default_table()
    sources = mechanics.load_sources(data_dir)
    rows = mechanics.load_rows(STIFFNESS_FILE, UNITS, sources, table, data_dir, RANGES)
    return {
        "youngs_modulus": PropertyTable.build("youngs_modulus", MODULUS_SCALE, rows, table, "Pa"),
        "poissons_ratio": PropertyTable.build("poissons_ratio", POISSON_SCALE, rows, table),
        "all_rows": rows,
    }


def default_tables():
    """The shipped stiffness data, loaded & checked once."""
    if "t" not in _cache:
        _cache["t"] = load()
    return _cache["t"]


def _directions(direction):
    if direction in (None, "along"):
        return DEFAULT_DIRECTIONS
    if direction == "across":
        return OTHER_DIRECTIONS
    raise ValueError(f"direction must be None, 'along' or 'across', got {direction!r}")


def stiffness_lookup(material_name, direction=None, tables=None):
    """Young's modulus of a material: the full Answer (see mechanics.Answer).

    direction  None or "along": along the grain of wood / in the plane of a
               sheet / materials with no direction. "across": across the grain
               or through the thickness, answered ONLY from rows that say so;
               when there are none the along-grain answer is returned with a
               warning in its note, because across-grain wood is far softer.
    """
    pt = (tables or default_tables())["youngs_modulus"]
    dirs = _directions(direction)
    if dirs is OTHER_DIRECTIONS:
        m = pt.table.lookup(material_name) if isinstance(material_name, str) else None
        if m is not None:
            own = pt.own(material_name, m, dirs, lead="ACROSS the grain / through the thickness, ")
            if own is not None:
                return own
        a = pt.answer(material_name)
        warn = ("WARNING: no across-grain or through-thickness row for this material, so this "
                "is the along-grain / in-plane value; across the grain wood is many times softer. ")
        return replace(a, note=warn + a.note)
    return pt.answer(material_name, dirs)


def _source(a):
    return "default" if a.tier == 4 else ("similar_material" if a.derived else "material_table")


def stiffness_estimate(material_name, direction=None, tables=None):
    """Young's modulus in Pa, as a ParamEstimate (name it "youngs_modulus").

    mean is the geometric centre; std is half the width of the 1-std interval
    on the log scale. The note gives the factor, e.g. "x/÷ 1.8".
    """
    a = stiffness_lookup(material_name, direction, tables)
    factor = math.exp(a.t_std)
    lo, hi = a.centre / factor, a.centre * factor
    return ParamEstimate(
        mean=a.centre, std=(hi - lo) / 2, units=MODULUS_UNITS, source=_source(a),
        reference="; ".join(s.url for s in a.evidence.sources) if a.evidence else None,
        note=(f"tier {a.tier} of 4 ({a.note}); LOG-SCALE quantity: best guess {a.centre:.3g} Pa, "
              f"1-std interval {lo:.3g} to {hi:.3g} Pa (x/÷ {factor:.2f}); the std field is half "
              f"that interval's width"))


def poisson_lookup(material_name, tables=None):
    return (tables or default_tables())["poissons_ratio"].answer(material_name)


def poisson_estimate(material_name, tables=None):
    """Poisson's ratio (dimensionless), as a ParamEstimate.

    How much a material bulges sideways when squeezed: 0 = not at all (cork),
    0.5 = keeps its volume (rubber). Needed together with Young's modulus by
    deformable-body simulation; a rigid-body simulator ignores it.
    """
    a = poisson_lookup(material_name, tables)
    return ParamEstimate(
        mean=min(max(a.centre, 0.0), 0.5), std=a.t_std, units="dimensionless", source=_source(a),
        reference="; ".join(s.url for s in a.evidence.sources) if a.evidence else None,
        note=f"tier {a.tier} of 4 ({a.note})")
