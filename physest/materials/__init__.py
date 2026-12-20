"""Material lookup table (tracker item B6). See physest/materials/README.md.

Turns a material name into density & sliding-friction estimates in the shared
estimate format, from data files saved in this folder. Standard library only.
"""

from physest.materials.table import (
    DENSITY_MIN_REL_STD,
    DENSITY_UNITS,
    ESTIMATE_KINDS,
    FRICTION_MIN_REL_STD,
    FRICTION_UNITS,
    PAIR_KINDS,
    RANGE_Z,
    FrictionPair,
    Material,
    MaterialTable,
    MaterialTableError,
    Source,
    default_density,
    default_friction,
    default_table,
    density_estimate,
    friction_estimate,
    load_table,
    lookup,
    normalise,
)

__all__ = [
    "DENSITY_MIN_REL_STD", "DENSITY_UNITS", "ESTIMATE_KINDS", "FRICTION_MIN_REL_STD",
    "FRICTION_UNITS", "PAIR_KINDS", "RANGE_Z", "FrictionPair", "Material", "MaterialTable", "MaterialTableError",
    "Source", "default_density", "default_friction", "default_table",
    "density_estimate", "friction_estimate", "load_table", "lookup", "normalise",
]
