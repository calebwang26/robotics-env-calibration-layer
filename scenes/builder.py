"""Scene builder: a scene description -> a MuJoCo model (tracker item C2).

Three steps, each its own function:

    choose_params   pick the physics numbers for every object: the estimates'
                    medians or means, or a random draw as wide as their stds,
                    with optional hand-given values on top
    scene_xml       write the layout (table, boxes, poses) as MuJoCo XML
    apply_params    write the physics numbers into the compiled model

`build_scene` runs all three. The split is the point: the layout never
changes between builds, so the same scene can be built with true, estimated
or default numbers & differ in nothing else.

`update_scene` runs the first & third on a model that already exists. It is
the fast way to re-randomise between training episodes: no XML, no compiling,
& the result is the same model a fresh `build_scene` would give.

Physics choices. Mass, inertia & center of mass are handled exactly as in
`envs/push_box.py`, so numbers calibrated there (Part A) mean the same here:

Mass & inertia. Four numbers (mass, friction, com_x, com_y) do not say how
    the mass is spread inside the object, so one assumption is needed: the
    object turns about its center of mass like a uniform box of the same size
    & mass. The center of mass is then moved sideways by (com_x, com_y) in
    the box's own frame, & stays at mid-height.

Real shape (tracker item B23). An estimate may also carry `com_z` & all three
    of `inertia_xx`, `inertia_yy`, `inertia_zz`, for example computed from a
    scan mesh by `scenes.shape.object_from_mesh`. Then those are used instead
    of mid-height & the uniform-box formula. Inertia is mass times a number
    that depends on shape only, so the builder keeps the estimate's
    inertia / mass ratio & multiplies it by whatever mass was chosen: a
    sampled or overridden mass carries its inertia along. What the object
    collides with is still its bounding box, whatever its real shape.
    When the object's natural spin axes are not its box's x, y & z (a rod lying
    diagonally), the estimate also has `inertia_xy`, `inertia_xz` &
    `inertia_yz`. MuJoCo wants the inertia about the natural axes plus the
    rotation to them (`body_inertia` & `body_iquat`); `apply_params` works
    both out.

Friction. The estimate's `friction` is "this object against the table". Every
    object gets two explicit <contact><pair>s, against the table & against the
    floor, which hold exactly that value; `apply_params` writes it there. The
    object's geom carries the value too, for contact with anything else, where
    MuJoCo's normal rule applies: the LARGER of the two geoms' values. So a
    rubber finger (1.5) keeps its grip on an object that slides easily on the
    table (0.14). Between two objects the larger value is a stand-in: the
    estimates say nothing about object-on-object friction.
    A pair ignores the geoms' own contact settings, so to change softness or
    contact dimension against the table, edit the pair ("<id>:table"), not
    the geom.

    The old route (`scene_xml(table_friction="priority")`) has no pairs. It
    gives the object's geom priority 1, which makes its friction win against
    EVERYTHING, a gripper included. `payoff/env.py` still uses it, because the
    payoff worlds edit the geom's contact settings & their published numbers
    must not move; there the only other thing that touches the box is a pusher
    with a pair of its own.

Friction cone. The scene uses MuJoCo's "elliptic" friction cone, unlike
    push_box, which uses the default "pyramidal" one. With the default,
    contacts get softer as friction grows: a resting box sank 0.1 mm into the
    table at friction 1, 0.6 mm at 2 & 16 mm at 5. Estimates are not limited
    to the 0.2 to 1.0 range Part A trains on, so the scene must cope with any
    value. With the elliptic cone the sinking is 0.1 mm whatever the friction.

Cached constants. MuJoCo keeps numbers derived from mass (used to scale
    contact forces). `apply_params` recomputes them with mj_setConst; without
    that a changed mass only half takes effect.
"""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from envs.push_box import PARAM_NAMES  # ["friction", "mass", "com_x", "com_y"]
from physest.estimator.estimate import center_of_mass_default
from scenes.description import SceneError

# Same integrator & step as envs/push_box.py (Euler: implicitfast was unstable
# there for light boxes with a shifted center of mass).
TIMESTEP = 0.005
INTEGRATOR = "Euler"
CONE = "elliptic"  # see "Friction cone" above

TABLE_THICKNESS = 0.04  # m; the slab hangs below z = 0
# The floor is this far below the table top (a usual table height), so a box
# pushed off the edge lands & stops instead of falling forever.
FLOOR_DEPTH = 0.75

# The parameters that get a default when an estimate lacks them. Mass &
# friction never do: a made-up mass would quietly decide the whole result.
DEFAULTABLE = ("com_x", "com_y")

# Physically valid ranges. A random draw outside them is clipped to the edge.
MIN_MASS = 1e-3      # kg. Mass must be > 0; 1 gram is the floor.
MIN_FRICTION = 0.01  # friction must be > 0
# The center of mass must be inside the body. It is kept within this fraction
# of the half-width, because a box balanced on its very edge is degenerate.
COM_MAX_FRACTION = 0.9

# Optional parameters that describe the real shape (B23). An object "has a
# shape" when its estimate holds all three inertia values.
INERTIA_NAMES = ("inertia_xx", "inertia_yy", "inertia_zz")
# The off-diagonal terms, for objects whose natural spin axes are not the box's.
# Optional on top of those three; a missing one is zero.
INERTIA_OFF_NAMES = ("inertia_xy", "inertia_xz", "inertia_yz")
SHAPE_NAMES = ("com_z",) + INERTIA_NAMES + INERTIA_OFF_NAMES
MIN_INERTIA = 1e-12  # kg*m^2; inertia must be > 0
# A sampled shape factor is kept at least this far above zero.
MIN_SHAPE_FACTOR = 0.05

MODES = ("median", "mean", "sample")
# These cannot be negative & are often known only to a factor, so their spread
# is read as a lognormal: a bell curve on a log scale.
LOGNORMAL_NAMES = ("mass", "friction")
DRAWS = ("lognormal", "gaussian")

# What an object rests on. Its friction against these is the estimate's.
SUPPORTS = ("table", "floor")
TABLE_FRICTION_ROUTES = ("pair", "priority")


def box_inertia(mass, size_m):
    """Rotational inertia of a uniform box about its center: [Ixx, Iyy, Izz].

    size_m is the full (x, y, z) edge lengths. Textbook formula: about the x
    axis it is mass * (y^2 + z^2) / 12, & likewise for the others.
    """
    sx, sy, sz = size_m
    return mass / 12.0 * np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])


def param_limits(size_m):
    """Valid (low, high) range of each parameter for a box of this size."""
    return {
        "friction": (MIN_FRICTION, np.inf),
        "mass": (MIN_MASS, np.inf),
        "com_x": (-COM_MAX_FRACTION * size_m[0] / 2, COM_MAX_FRACTION * size_m[0] / 2),
        "com_y": (-COM_MAX_FRACTION * size_m[1] / 2, COM_MAX_FRACTION * size_m[1] / 2),
    }


def shape_limits(size_m):
    """Valid (low, high) range of each optional shape parameter."""
    limits = {"com_z": (-COM_MAX_FRACTION * size_m[2] / 2, COM_MAX_FRACTION * size_m[2] / 2)}
    limits.update({name: (MIN_INERTIA, np.inf) for name in INERTIA_NAMES})
    return limits


def _check_shape_values(object_id, values, size_m):
    """Refuse shape values that are incomplete, out of range or impossible."""
    given = [n for n in INERTIA_NAMES if n in values]
    off = [n for n in INERTIA_OFF_NAMES if n in values]
    if (given or off) and len(given) != len(INERTIA_NAMES):
        raise SceneError(f"object {object_id!r}: give all of {', '.join(INERTIA_NAMES)} "
                         f"or none; got only {', '.join(given + off)}")
    for name, (low, high) in shape_limits(size_m).items():
        if name in values and not low <= values[name] <= high:  # also catches NaN
            raise SceneError(f"object {object_id!r}: {name} = {values[name]} is outside "
                             f"the valid range [{low}, {high}]")
    if given:
        # No real body can have one inertia larger than the other two together
        # (each is a sum of two of the same three non-negative spreads).
        ixx, iyy, izz = (values[n] for n in INERTIA_NAMES)
        what = f"inertia ({ixx}, {iyy}, {izz})"
        if off:  # the rule holds about the natural spin axes
            if not np.all(np.isfinite([values[n] for n in off])):
                raise SceneError(f"object {object_id!r}: {', '.join(off)} must be finite")
            ixx, iyy, izz = np.linalg.eigvalsh(_inertia_matrix(values))
            what += f" with {', '.join(f'{n} = {values[n]}' for n in off)}"
        if min(ixx, iyy, izz) <= 0 or max(ixx, iyy, izz) > (ixx + iyy + izz) / 2 * (1 + 1e-9):
            raise SceneError(f"object {object_id!r}: {what} is not "
                             f"possible for a real body: one value exceeds the sum of "
                             f"the other two")


def _inertia_matrix(values):
    """The 3x3 inertia tensor along the box's axes; missing off-diagonals are 0."""
    xy, xz, yz = (values.get(n, 0.0) for n in INERTIA_OFF_NAMES)
    xx, yy, zz = (values[n] for n in INERTIA_NAMES)
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _principal(values):
    """Inertia values -> (moments about the natural spin axes [3], the rotation
    to those axes as a quaternion [4]): the two things MuJoCo stores."""
    if not any(values.get(n, 0.0) for n in INERTIA_OFF_NAMES):
        return np.array([values[n] for n in INERTIA_NAMES]), np.array([1.0, 0.0, 0.0, 0.0])
    moments, axes = np.linalg.eigh(_inertia_matrix(values))
    if np.linalg.det(axes) < 0:  # a mirror image, not a rotation: flip one axis
        axes[:, 2] *= -1
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, axes.flatten())
    return moments, quat


def _as_rng(rng):
    """Accept a numpy Generator or an integer seed."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(rng)
    raise SceneError("mode='sample' needs rng: a numpy Generator or an integer seed")


def object_estimates(obj):
    """One object's four parameter estimates, with defaults filled in.

    Returns ({name: ParamEstimate}, [names that were defaulted]). An estimate
    without com_x or com_y gets the project-wide default from
    `physest.estimator.estimate.center_of_mass_default`: centered, with a wide
    std that is a fixed fraction of the box's side. Using that one function
    means every layer hands out the same default. Mass & friction are never
    defaulted; if missing they are simply absent from the result.
    """
    params = {n: obj.estimate.params[n] for n in PARAM_NAMES if n in obj.estimate.params}
    defaults = center_of_mass_default(obj.size_m)
    defaulted = [n for n in DEFAULTABLE if n not in params]
    for name in defaulted:
        params[name] = defaults[name]
    return params, defaulted


def _log_scale(p):
    """(center, spread) on the log scale of the lognormal with this estimate's
    mean & std: the inverse of `physest.estimator.estimate.lognormal_mean_std`.
    None if there is no such lognormal (std 0, or a mean that is not positive)."""
    if not (p.mean > 0 and p.std > 0):
        return None
    variance = math.log1p((p.std / p.mean) ** 2)
    return math.log(p.mean) - variance / 2, math.sqrt(variance)


def _pick(name, p, mode, noise, draw):
    """One parameter's value before clipping. noise is a standard-normal number."""
    log = _log_scale(p) if name in LOGNORMAL_NAMES else None
    if mode == "median":
        return p.mean if log is None else math.exp(log[0])
    if mode == "mean":
        return p.mean
    if log is None or draw == "gaussian":
        return p.mean + p.std * noise
    return math.exp(log[0] + log[1] * noise)


def choose_params(scene, mode="mean", rng=None, overrides=None, draw="lognormal"):
    """Pick mass, friction, com_x & com_y for every object in the scene.

    mode="median"  the recommended single best guess: the value as likely to be
                   too high as too low. It differs from the mean only for mass
                   & friction, whose spread is read as a lognormal, & only
                   when the std is large: a mass known to a factor of 4 or so
                   (median 385 g) has a mean of 967 g.
    mode="mean"    use each estimate's mean. Still the default, so existing
                   callers get what they always got; too heavy for a wide mass.
    mode="sample"  draw each parameter at random with the estimate's mean &
                   std: mass & friction from a lognormal (always positive),
                   the rest from a Gaussian. This is domain randomisation whose
                   width comes from how unsure the estimate is: a mass read off
                   a product page barely moves, a guessed friction moves a lot.
    draw           for mode="sample" only. "gaussian" draws mass & friction
                   from a Gaussian too, as this function did before C14; a wide
                   mass then often lands below zero & is clipped to 1 gram. Kept
                   so that published payoff rows can be reproduced.
    overrides      {object id: {parameter name: value}}. A value given here is
                   used as it is, whatever the mode. Any subset of objects &
                   parameters may be given; the rest follow `mode`.

    Returns (params, clipped):
        params   {object id: {"friction":, "mass":, "com_x":, "com_y":}}, plus
                 "com_z" & "inertia_xx/yy/zz" (& "_xy/xz/yz") for objects whose estimate (or
                 override) has them; see "Real shape" in the module docstring.
                 In sample mode com_z is drawn like the others. Inertia is
                 the chosen mass x the estimate's inertia / mass ratio x one
                 random factor shared by all its terms, whose spread is the
                 part of the inertia's std that the mass's std does not
                 explain (the uniform-density doubt).
        clipped  one record per value that fell outside its valid range & was
                 moved to the edge: {"object", "param", "requested", "used"}.

    Overrides are never clipped: an invalid one raises SceneError, because a
    hand-given number that is impossible is a mistake, not noise.

    An estimate with no com_x or com_y gets the shared default (see
    `object_estimates`); `build_scene` lists those in info["defaulted"]. A
    missing mass or friction raises unless an override supplies it.
    """
    params, clipped, _ = _choose(scene, mode, rng, overrides, draw)
    return params, clipped


def _choose(scene, mode, rng, overrides, draw="lognormal"):
    """`choose_params` plus the list of defaulted values, for the info dict."""
    if mode not in MODES:
        raise SceneError(f"unknown mode {mode!r}; allowed: {', '.join(MODES)}")
    if draw not in DRAWS:
        raise SceneError(f"unknown draw {draw!r}; allowed: {', '.join(DRAWS)}")
    if mode == "sample":
        rng = _as_rng(rng)
    overrides = overrides or {}
    unknown = set(overrides) - set(scene.ids)
    if unknown:
        raise SceneError(f"overrides name object(s) not in the scene: {', '.join(sorted(unknown))}")

    params, clipped, defaulted = {}, [], []
    for obj in scene.objects:
        estimates, defaulted_names = object_estimates(obj)
        limits = param_limits(obj.size_m)
        given = overrides.get(obj.id, {})
        bad = set(given) - set(PARAM_NAMES) - set(SHAPE_NAMES)
        if bad:
            raise SceneError(
                f"object {obj.id!r}: unknown override parameter(s): {', '.join(sorted(bad))}")
        # Always take 4 random numbers per object, used or not. Overriding one
        # value, or adding an object at the end, then leaves every other draw
        # unchanged for the same seed.
        noise = rng.standard_normal(len(PARAM_NAMES)) if mode == "sample" else None
        values = {}
        for i, name in enumerate(PARAM_NAMES):
            low, high = limits[name]
            if name in given:
                value = float(given[name])
                if not low <= value <= high:  # also catches NaN
                    raise SceneError(
                        f"object {obj.id!r}: override {name} = {value} is outside "
                        f"the valid range [{low}, {high}]")
            else:
                if name not in estimates:
                    raise SceneError(
                        f"object {obj.id!r}: its estimate has no {name!r}; "
                        f"add it to the estimate or pass it in overrides")
                p = estimates[name]
                if name in defaulted_names:
                    defaulted.append({"object": obj.id, "param": name,
                                      "mean": p.mean, "std": p.std})
                requested = _pick(name, p, mode, None if noise is None else float(noise[i]), draw)
                value = float(np.clip(requested, low, high))
                if value != requested:
                    clipped.append({"object": obj.id, "param": name,
                                    "requested": float(requested), "used": value})
            values[name] = value
        params[obj.id] = values
    # Shape values come in a second pass, so their random numbers are taken
    # after everyone's four above: giving one object a shape leaves every
    # other draw unchanged for the same seed.
    for obj in scene.objects:
        _choose_shape(obj, params[obj.id], overrides.get(obj.id, {}), mode, rng, clipped)
    return params, clipped, defaulted


def _choose_shape(obj, values, given, mode, rng, clipped):
    """Add com_z & inertia to one object's chosen values, if it has them.

    values already holds the object's mass; inertia follows it (see "Real
    shape" in the module docstring). Does nothing for a plain box object.
    """
    est = obj.estimate.params
    has_inertia = all(n in est for n in INERTIA_NAMES)
    wants = has_inertia or "com_z" in est or any(n in given for n in SHAPE_NAMES)
    if not wants:
        return
    # Always two random numbers per shaped object, used or not.
    noise = rng.standard_normal(2) if mode == "sample" else None
    limits = shape_limits(obj.size_m)

    def clip(name, requested):
        value = float(np.clip(requested, *limits[name]))
        if value != requested:
            clipped.append({"object": obj.id, "param": name,
                            "requested": float(requested), "used": value})
        return value

    if "com_z" in given:
        values["com_z"] = float(given["com_z"])
    elif "com_z" in est:
        p = est["com_z"]
        values["com_z"] = clip("com_z", p.mean if noise is None
                               else p.mean + p.std * float(noise[0]))
    if any(n in given for n in INERTIA_NAMES + INERTIA_OFF_NAMES):
        # Hand-given inertia is used as it is: it does not follow the mass, &
        # the estimate's off-diagonal terms are not mixed into it.
        # (_check_shape_values below insists on the main three together.)
        for name in INERTIA_NAMES + INERTIA_OFF_NAMES:
            if name in given:
                values[name] = float(given[name])
    elif has_inertia:
        if "mass" not in est or not est["mass"].mean > 0:
            raise SceneError(f"object {obj.id!r}: its estimate has inertia but no mass, "
                             f"so the inertia cannot follow the chosen mass")
        mass = est["mass"]
        factor = 1.0
        if noise is not None:
            # The inertia's relative std mixes the mass's doubt & the shape's.
            # Undo that mix to get the shape's part alone (the mass's part is
            # already in the mass that was drawn).
            total = float(np.mean([est[n].std / est[n].mean for n in INERTIA_NAMES]))
            from_mass = mass.std / mass.mean
            shape_only = np.sqrt(max(total**2 - from_mass**2, 0.0) / (1 + from_mass**2))
            factor = max(1.0 + shape_only * float(noise[1]), MIN_SHAPE_FACTOR)
        for name in INERTIA_NAMES:
            values[name] = clip(name, est[name].mean * values["mass"] / mass.mean * factor)
        for name in INERTIA_OFF_NAMES:
            if name in est:
                values[name] = est[name].mean * values["mass"] / mass.mean * factor
    _check_shape_values(obj.id, values, obj.size_m)


def _fmt(numbers):
    """Numbers -> the space-separated text MuJoCo XML wants (full precision)."""
    return " ".join(repr(float(v)) for v in numbers)


def _pair_name(object_id, support):
    return f"{object_id}:{support}"


def scene_xml(scene, table_friction="pair"):
    """The scene's layout as a MuJoCo XML string.

    It holds shapes & poses only. Mass, inertia, center of mass & friction are
    placeholders here (1 kg, friction 0.5); `apply_params` writes the real
    ones after compiling. One code path for the physics numbers means a fresh
    build & an in-place update cannot disagree.

    table_friction says how an object's own friction is made to win against
    the table: "pair" (explicit contact pairs) or "priority" (the old route,
    for payoff/ only); see "Friction" in the module docstring.
    """
    if table_friction not in TABLE_FRICTION_ROUTES:
        raise SceneError(f"unknown table_friction {table_friction!r}; "
                         f"allowed: {', '.join(TABLE_FRICTION_ROUTES)}")
    root = ET.Element("mujoco", model="scene")
    ET.SubElement(root, "option", timestep=repr(TIMESTEP), integrator=INTEGRATOR, cone=CONE)
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 2", dir="0 0 -1")
    tx, ty = scene.table.size_m
    # The slab's top face is at z = 0, so heights read as "above the table".
    ET.SubElement(world, "geom", name="table", type="box",
                  size=_fmt([tx / 2, ty / 2, TABLE_THICKNESS / 2]),
                  pos=_fmt([0, 0, -TABLE_THICKNESS / 2]), rgba="0.6 0.5 0.4 1")
    # A floor far below, so a box pushed off the table lands instead of
    # falling forever. It is a plane: infinite, nothing can get past it.
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 1",
                  pos=_fmt([0, 0, -FLOOR_DEPTH]), rgba="0.8 0.8 0.8 1")
    for obj in scene.objects:
        sx, sy, sz = obj.size_m
        half_yaw = obj.yaw_rad / 2
        body = ET.SubElement(world, "body", name=obj.id,
                             pos=_fmt([obj.pos_m[0], obj.pos_m[1], sz / 2]),
                             quat=_fmt([np.cos(half_yaw), 0, 0, np.sin(half_yaw)]))
        # A free joint lets the box move & turn in every direction.
        ET.SubElement(body, "freejoint", name=obj.id)
        # pos is nonzero on purpose. With "0 0 0" MuJoCo compiles the body as
        # "simple" & a later center-of-mass change is ignored (old versions)
        # or refused (new ones). apply_params overwrites this placeholder.
        ET.SubElement(body, "inertial", pos="0.001 0 0", mass="1",
                      diaginertia=_fmt(box_inertia(1.0, obj.size_m)))
        # MuJoCo box sizes are half-lengths. On the old route priority=1 beats
        # the table's 0, so this geom's friction is the one used.
        priority = {"priority": "1"} if table_friction == "priority" else {}
        ET.SubElement(body, "geom", name=obj.id, type="box",
                      size=_fmt([sx / 2, sy / 2, sz / 2]), **priority,
                      friction="0.5 0.005 0.0001")
    if table_friction == "pair" and scene.objects:
        contact = ET.SubElement(root, "contact")
        for obj in scene.objects:
            for support in SUPPORTS:
                # Five numbers: sliding along two directions, spinning, & rolling
                # about two. condim 3 (sliding only) is MuJoCo's default for geoms.
                ET.SubElement(contact, "pair", name=_pair_name(obj.id, support), geom1=support,
                              geom2=obj.id, condim="3", friction="0.5 0.5 0.005 0.0001 0.0001")
    return ET.tostring(root, encoding="unicode")


def _check_params(model, params):
    """Refuse params that name unknown objects, miss a value or are out of range."""
    for object_id, values in params.items():
        try:
            geom = model.geom(object_id).id
            model.body(object_id)
        except KeyError:
            raise SceneError(f"the model has no object {object_id!r}") from None
        missing = [n for n in PARAM_NAMES if n not in values]
        if missing:
            raise SceneError(f"object {object_id!r}: missing {', '.join(missing)}")
        size_m = 2 * model.geom_size[geom]  # geom_size holds half-lengths
        for name, (low, high) in param_limits(size_m).items():
            if not low <= values[name] <= high:  # also catches NaN
                raise SceneError(
                    f"object {object_id!r}: {name} = {values[name]} is outside "
                    f"the valid range [{low}, {high}]")
        unknown = set(values) - set(PARAM_NAMES) - set(SHAPE_NAMES)
        if unknown:
            raise SceneError(
                f"object {object_id!r}: unknown parameter(s): {', '.join(sorted(unknown))}")
        _check_shape_values(object_id, values, size_m)


def apply_params(model, data, params):
    """Write physics numbers into a compiled scene model.

    params is {object id: {"friction":, "mass":, "com_x":, "com_y":}}, as
    returned by `choose_params`. Objects not named are left alone. Values
    outside the valid ranges raise SceneError (nothing is clipped here).

    Optional per object: "com_z", & all three of "inertia_xx", "inertia_yy",
    "inertia_zz" (about the center of mass, along the box's own axes), with
    "inertia_xy", "inertia_xz" & "inertia_yz" if those are not zero.
    Without them the center of mass is at mid-height & the inertia is that
    of a uniform box.

    Safe to call on a running simulation: positions, velocities & time in
    `data` are kept, & the quantities MuJoCo derives from them are refreshed
    for the new numbers. Nothing is changed if any value is refused.
    """
    _check_params(model, params)
    for object_id, values in params.items():
        body, geom = model.body(object_id).id, model.geom(object_id).id
        size_m = 2 * model.geom_size[geom]  # geom_size holds half-lengths
        model.body_mass[body] = values["mass"]
        turn = np.array([1.0, 0.0, 0.0, 0.0])  # no rotation
        if INERTIA_NAMES[0] in values:
            model.body_inertia[body], turn = _principal(values)
        else:
            model.body_inertia[body] = box_inertia(values["mass"], size_m)
        if not np.array_equal(model.body_iquat[body], turn):
            model.body_iquat[body] = turn
            # MuJoCo skips the rotation for a body it was told has none.
            same = np.array_equal(turn, [1.0, 0.0, 0.0, 0.0])
            model.body_sameframe[body] = (mujoco.mjtSameFrame.mjSAMEFRAME_BODYROT if same
                                          else mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
        model.body_ipos[body] = [values["com_x"], values["com_y"], values.get("com_z", 0.0)]
        # Entry 0 is sliding friction; 1 & 2 (spinning, rolling) stay default.
        model.geom_friction[geom, 0] = values["friction"]
        # Against the table & floor the pairs decide (absent on the old route).
        # In a pair, entries 0 & 1 are the two sliding directions.
        for support in SUPPORTS:
            pair = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_PAIR, _pair_name(object_id, support))
            if pair >= 0:
                model.pair_friction[pair, :2] = values["friction"]
    # Recompute the constants MuJoCo derives from mass & inertia. mj_setConst
    # works them out in the model's starting pose & leaves `data` there, so
    # the positions are saved first & put back after.
    qpos = data.qpos.copy()
    mujoco.mj_setConst(model, data)
    data.qpos[:] = qpos
    # Two summary numbers are only set by the compiler, so redo them by hand.
    # meaninertia scales the contact solver's stopping tolerance; meanmass is
    # used for drawing only.
    model.stat.meaninertia = model.dof_M0.mean()
    model.stat.meanmass = model.body_mass[1:].mean()
    # Refresh everything in `data` that depends on the restored positions.
    mujoco.mj_forward(model, data)


def build_scene(scene, mode="mean", rng=None, overrides=None):
    """Build a MuJoCo model of the scene. Returns (model, info).

    mode, rng & overrides choose the physics numbers; see `choose_params`.
    To build one layout with several sets of numbers, call this several times
    with different `overrides` (or different estimates in the description).

    info is a dict:
        "mode"     the mode used
        "params"   {object id: {"friction", "mass", "com_x", "com_y"}} as built
        "clipped"  values moved into their valid range (see `choose_params`)
        "defaulted"  center-of-mass values the estimate did not have, filled
                   with the shared default: {"object", "param", "mean", "std"}
        "objects"  {object id: {"body_id", "geom_id", "qpos_adr", "dof_adr"}}:
                   where each object lives in the model. qpos_adr is the start
                   of its 7 position numbers (x, y, z, then a quaternion) in
                   data.qpos; dof_adr the start of its 6 velocities in data.qvel.

    Make the simulation state with `mujoco.MjData(model)`.
    """
    params, clipped, defaulted = _choose(scene, mode, rng, overrides)
    model = mujoco.MjModel.from_xml_string(scene_xml(scene))
    apply_params(model, mujoco.MjData(model), params)
    return model, _info(model, scene, mode, params, clipped, defaulted)


def update_scene(model, data, scene, mode="mean", rng=None, overrides=None):
    """Give an already built model new physics numbers, in place. Returns info.

    Same arguments & same `info` as `build_scene`, & the model ends up exactly
    as if `build_scene` had been called with them. It skips writing &
    compiling XML, which is most of the cost of a build, so use it to
    randomise between episodes:

        rng = np.random.default_rng(0)
        model, info = build_scene(scene, mode="sample", rng=rng)
        data = mujoco.MjData(model)
        for episode in range(1000):
            info = update_scene(model, data, scene, mode="sample", rng=rng)
            mujoco.mj_resetData(model, data)
            ...run the episode...

    `scene` must be the description the model was built from: only the numbers
    change, never the layout. The state in `data` is kept (see `apply_params`),
    so call mj_resetData yourself when you want a fresh episode.
    """
    _check_same_layout(model, scene)
    params, clipped, defaulted = _choose(scene, mode, rng, overrides)
    apply_params(model, data, params)
    return _info(model, scene, mode, params, clipped, defaulted)


def _check_same_layout(model, scene):
    """Refuse a model that was not built from this scene description."""
    for obj in scene.objects:
        try:
            geom = model.geom(obj.id).id
        except KeyError:
            raise SceneError(f"the model has no object {obj.id!r}; update_scene "
                             f"cannot change the layout") from None
        if not np.allclose(2 * model.geom_size[geom], obj.size_m, rtol=1e-12, atol=0):
            raise SceneError(f"object {obj.id!r} has a different size in the model; "
                             f"update_scene cannot change the layout")


def _info(model, scene, mode, params, clipped, defaulted):
    """The info dict `build_scene` & `update_scene` return."""
    objects = {}
    for obj in scene.objects:
        joint = model.joint(obj.id).id
        objects[obj.id] = {
            "body_id": int(model.body(obj.id).id),
            "geom_id": int(model.geom(obj.id).id),
            "qpos_adr": int(model.jnt_qposadr[joint]),
            "dof_adr": int(model.jnt_dofadr[joint]),
        }
    return {"mode": mode, "params": params, "clipped": clipped, "defaulted": defaulted,
            "objects": objects}
