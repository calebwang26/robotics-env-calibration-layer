"""Support surface (tracker item B24): what the object is sitting on.

`identify_surface` looks at photo(s) & names the table top or floor under the
object in the material table's own vocabulary; `friction_with_surface` turns
that into one friction estimate. See physest/surface/README.md.
"""

from physest.surface.friction import (
    MIN_KNOWN,
    Component,
    SurfaceFriction,
    friction_with_surface,
    surface_friction,
)
from physest.surface.identify import (
    DEFAULT_MODEL,
    SurfaceError,
    build_request,
    build_schema,
    identify_surface,
    parse_surface,
    vocabulary,
)
from physest.surface.types import UNKNOWN_SURFACE, SurfaceCandidate, SurfaceEstimate

__all__ = [
    "MIN_KNOWN", "Component", "SurfaceFriction", "friction_with_surface", "surface_friction",
    "DEFAULT_MODEL", "SurfaceError", "build_request", "build_schema", "identify_surface",
    "parse_surface", "vocabulary", "UNKNOWN_SURFACE", "SurfaceCandidate", "SurfaceEstimate",
]
