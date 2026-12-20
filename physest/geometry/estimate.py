"""Shape-based estimates in the shared format (tracker item B23).

Turns the output of `mass_properties` into `ParamEstimate`s for

    com_x, com_y, com_z                   center of mass relative to the
                                          bounding-box center, in meters
    inertia_xx, inertia_yy, inertia_zz    inertia about the center of mass
                                          along the mesh's x, y, z, in kg*m^2

with a std that owns up to the two things that can be wrong:

  (a) the mass. Inertia is mass times a number that depends on shape only,
      so a mass known to +-50% gives an inertia known to +-50% at best. The
      center of mass does not depend on the mass at all.
  (b) the uniform-density assumption. How wrong it typically is was measured
      on real objects; the numbers & their caveats are in `spread.py`.

The arithmetic itself is exact, or within about one voxel when the mesh was
broken & had to be voxel-filled (that small extra is added too).
"""

import math

from estimates.format import SOURCES, ParamEstimate
from physest.geometry import spread
from physest.geometry.mass_properties import mass_properties
from physest.geometry.mesh_io import read_mesh

# The source label. "geometry" (computed from the scanned shape, assuming
# uniform density) is proposed for `estimates/format.py`; until the master
# agent adds it, the nearest existing label is used & every note starts with
# "geometry:" so the origin is still clear.
SOURCE = "geometry" if "geometry" in SOURCES else "learned_estimator"

# Same wide default the estimator uses when nothing is known (std as a
# fraction of the side), for the case where no solid could be built.
FALLBACK_COM_STD_FRACTION = 0.144

AXES = "xyz"


def shape_estimates(props, mass_mean, mass_std=0.0, reference=None):
    """`MassProperties` + a mass estimate -> {name: ParamEstimate} for the
    six shape-based parameters.

    props      from `mass_properties`, in meters (any mass; it is rescaled)
    mass_mean  best guess of the mass in kg
    mass_std   its standard deviation in kg (0 if the mass is known)
    """
    if not mass_mean > 0 or mass_std < 0:
        raise ValueError(f"need mass_mean > 0 & mass_std >= 0, got {mass_mean}, {mass_std}")
    size = props.bbox_size
    how = f"geometry: uniform density over the scanned shape ({props.note})"
    no_solid = props.method == "bounding_box"
    # A voxel fill places surfaces to within about half a cube.
    grid_error = 0.5 * props.checks.get("voxel_edge", 0.0) if props.method == "voxel" else 0.0

    out = {}
    fractions = ([FALLBACK_COM_STD_FRACTION] * 3 if no_solid
                 else spread.com_std_fractions(size))
    for axis, offset, side, fraction in zip(AXES, props.com_offset, size, fractions):
        std = math.hypot(fraction * side, grid_error)
        note = (f"{how}; std = {fraction:.3f} x the {side:.3f} m side"
                + ("" if no_solid else f", {spread.PROVENANCE}"))
        out[f"com_{axis}"] = ParamEstimate(float(offset), std, "m", SOURCE,
                                           reference=reference, note=note)

    mass_rel = mass_std / mass_mean
    shape_rel = 0.5 if no_solid else spread.INERTIA_REL_STD
    # Inertia = mass x shape factor. For a product of two independent
    # uncertain numbers the relative stds combine like this:
    rel = math.sqrt(mass_rel**2 + shape_rel**2 + mass_rel**2 * shape_rel**2)
    for i, axis in enumerate(AXES):
        mean = float(props.inertia[i, i]) * mass_mean / props.mass
        note = (f"{how}; about the center of mass, along the mesh's {axis} axis; "
                f"std combines mass +-{100 * mass_rel:.0f}% & uniform-density "
                f"+-{100 * shape_rel:.0f}%"
                + ("" if no_solid else f", {spread.PROVENANCE}"))
        out[f"inertia_{axis}{axis}"] = ParamEstimate(mean, rel * mean, "kg*m^2", SOURCE,
                                                     reference=reference, note=note)
    return out


def estimates_from_mesh(path, mass_mean, mass_std=0.0, scale=1.0, reference=None):
    """Mesh file + mass estimate -> (estimates dict, MassProperties).

    scale converts the file's units to meters (0.001 for millimeters).
    """
    vertices, faces = read_mesh(path)
    props = mass_properties(vertices, faces, mass=mass_mean, scale=scale)
    return shape_estimates(props, mass_mean, mass_std, reference=reference), props
