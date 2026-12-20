"""Shape-based mass properties (tracker item B23). See physest/geometry/README.md."""

from physest.geometry.mass_properties import (
    GeometryError,
    MassProperties,
    box_inertia,
    mass_properties,
    polyhedron_integrals,
    surface_checks,
    voxelize,
    weld,
)
from physest.geometry.mesh_io import MeshError, read_mesh

__all__ = [
    "GeometryError", "MassProperties", "MeshError", "box_inertia", "mass_properties",
    "polyhedron_integrals", "read_mesh", "surface_checks", "voxelize", "weld",
]
