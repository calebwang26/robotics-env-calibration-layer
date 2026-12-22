"""Material lookup table (tracker item B6). See physest/materials/README.md.

Turns a material name, & optionally the context (counter-surface, static or
kinetic, dry or lubricated), into density & friction estimates in the shared
estimate format, from data files saved in this folder. Standard library only.
"""

from physest.materials.table import (
    FALLBACK_D,
    FALLBACK_KINETIC_OVER_STATIC,
    SPREAD_KINDS,
    SPREAD_MIN_PAIRS,
    SURFACE_CLASSES,
    LookupRules,
    Spread,
    measure_spread,
    CONDITIONS,
    DENSITY_MIN_REL_STD,
    DENSITY_UNITS,
    FRICTION_MIN_REL_STD,
    FRICTION_UNITS,
    GRADE_STD_FACTOR,
    GRADES,
    PAIR_STATES,
    RANGE_Z,
    SOURCE_TYPES,
    STATES,
    TIER_NAMES,
    Evidence,
    Family,
    FrictionPair,
    FrictionResult,
    Material,
    MaterialTable,
    MaterialTableError,
    Source,
    default_density,
    default_friction,
    default_table,
    density_estimate,
    friction_estimate,
    friction_lookup,
    load_table,
    lookup,
    normalise,
    says_wet,
    summarise,
)

# Stiffness & hardness (tracker item B22) live in their own modules & data
# files; only their entry points are re-exported here.
from physest.materials.hardness import hardness_estimate, hardness_lookup
from physest.materials.stiffness import (
    poisson_estimate,
    poisson_lookup,
    stiffness_estimate,
    stiffness_lookup,
)

__all__ = [
    "hardness_estimate", "hardness_lookup", "poisson_estimate", "poisson_lookup",
    "stiffness_estimate", "stiffness_lookup",
    "FALLBACK_D", "FALLBACK_KINETIC_OVER_STATIC", "SPREAD_KINDS", "SPREAD_MIN_PAIRS",
    "SURFACE_CLASSES", "LookupRules", "Spread", "measure_spread",
    "CONDITIONS", "DENSITY_MIN_REL_STD", "DENSITY_UNITS", "FRICTION_MIN_REL_STD",
    "FRICTION_UNITS", "GRADE_STD_FACTOR", "GRADES", "PAIR_STATES", "RANGE_Z",
    "SOURCE_TYPES", "STATES", "TIER_NAMES", "Evidence", "Family", "FrictionPair",
    "FrictionResult", "Material", "MaterialTable", "MaterialTableError", "Source",
    "default_density", "default_friction", "default_table", "density_estimate",
    "friction_estimate", "friction_lookup", "load_table", "lookup", "normalise",
    "says_wet", "summarise",
]
from physest.materials.restitution import restitution_estimate, restitution_lookup  # noqa: E402,F401  (B25: bounciness; one line on purpose, see RESTITUTION.md)
