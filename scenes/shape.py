"""Scene objects with a real shape (tracker item B23).

A plain `SceneObject` is a box: its center of mass defaults to the middle &
it spins like a uniform box. When a scan mesh of the object exists, this
module works out where the center of mass sits & how hard the object is to
spin from that mesh (`physest.geometry`, uniform density assumed) & stores
the answers in the object's estimate as `com_x`, `com_y`, `com_z`,
`inertia_xx`, `inertia_yy`, `inertia_zz` (& `inertia_xy`, `inertia_xz`,
`inertia_yz` when the shape's natural spin axes are not the mesh's x, y, z).
The scene builder uses them when they are there.

What does NOT change: the object still COLLIDES as a box, the mesh's
bounding box. Contacts with the table & the pusher are box contacts. A mug
therefore slides on a flat rectangular base & cannot roll. Only the mass
distribution follows the real shape.

Kept apart from `scenes.description`, which must stay importable without
numpy.
"""

from estimates.format import ObjectEstimate
from physest.geometry import mass_properties, read_mesh
from physest.geometry.estimate import shape_estimates
from scenes.description import SceneError, SceneObject

SHAPE_PARAMS = ("com_x", "com_y", "com_z", "inertia_xx", "inertia_yy", "inertia_zz",
                "inertia_xy", "inertia_xz", "inertia_yz")


def estimate_with_shape(estimate, props):
    """A copy of `estimate` with the shape-based parameters added.

    estimate  must have a `mass`; its mean & std set the inertia & its std
    props     `physest.geometry.MassProperties` of the object, in meters

    An existing center-of-mass value is kept if it came from somewhere better
    than a default (say, calibration by pushing); defaults & missing values
    are replaced. Inertia & com_z are always taken from the shape. The
    estimate's `dimensions_m` becomes the mesh's bounding box.
    """
    if "mass" not in estimate.params:
        raise SceneError(f"estimate {estimate.id!r} has no mass; inertia needs one")
    mass = estimate.params["mass"]
    # Off-diagonal terms from an earlier shape must not outlive it.
    params = {n: p for n, p in estimate.params.items() if n not in SHAPE_PARAMS[6:]}
    for name, value in shape_estimates(props, mass.mean, mass.std).items():
        keep = name in ("com_x", "com_y") and name in params and params[name].source != "default"
        if not keep:
            params[name] = value
    return ObjectEstimate(id=estimate.id, label=estimate.label,
                          dimensions_m=tuple(float(v) for v in props.bbox_size),
                          params=params)


def object_from_mesh(object_id, estimate, mesh_path, scale=1.0, pos_m=(0.0, 0.0),
                     yaw_rad=0.0, method="auto", up=None):
    """A `SceneObject` whose mass distribution comes from a mesh file.

    mesh_path  .obj, .ply, .stl or .glb. The object stands on the table the
               way the mesh stands on its upward axis
    up         the file's upward axis, "x", "y" or "z"; None = the format's
               convention: y for .glb, z for the others
    scale      file units -> meters (0.001 for a mesh in millimeters)
    estimate   what is believed about the object; must include `mass`

    Returns (scene object, MassProperties). The object's size, & so its
    collision box, is the mesh's bounding box. The MassProperties say which
    method was used (`method`, `note`) & hold the full inertia tensor.
    """
    vertices, faces = read_mesh(mesh_path, up=up)
    props = mass_properties(vertices, faces, mass=1.0, method=method, scale=scale)
    shaped = estimate_with_shape(estimate, props)
    return SceneObject(object_id, shaped, pos_m=pos_m, yaw_rad=yaw_rad), props
