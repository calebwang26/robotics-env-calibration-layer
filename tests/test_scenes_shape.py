"""Tests for real-shape mass distribution in the scene builder (tracker item B23).

Run with: uv run python -m pytest tests/test_scenes_shape.py
"""

import mujoco
import numpy as np
import pytest

from estimates import ObjectEstimate, ParamEstimate
from physest.geometry import box_inertia, mass_properties, spread
from scenes import SceneDescription, SceneError, SceneObject, load_scene, save_scene
from scenes.builder import apply_params, build_scene, choose_params, update_scene
from scenes.shape import estimate_with_shape, object_from_mesh

SIZE = (0.16, 0.06, 0.04)
INERTIA = ("inertia_xx", "inertia_yy", "inertia_zz")


def box_mesh(size, center=(0.0, 0.0, 0.0)):
    half = np.array(size) / 2
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return vertices + np.array(center), np.array(faces)


def club_mesh():
    """A 100x60x40 mm block with a 60x20x20 mm bar on its +x end, low down:
    a bounding box of 160x60x40 mm whose mass sits towards -x & slightly up."""
    big_v, big_f = box_mesh((100, 60, 40))
    small_v, small_f = box_mesh((60, 20, 20), center=(80, 0, -10))
    return np.concatenate([big_v, small_v]), np.concatenate([big_f, small_f + 8])


def write_obj(path, vertices, faces):
    path.write_text("\n".join([f"v {x} {y} {z}" for x, y, z in vertices]
                              + ["f " + " ".join(str(i + 1) for i in f) for f in faces]) + "\n")


def base_estimate(mass_std=0.0, **extra):
    params = {"mass": ParamEstimate(0.4, mass_std, "kg", "measured"),
              "friction": ParamEstimate(0.5, 0.1, "dimensionless", "material_table")}
    params.update(extra)
    return ObjectEstimate(id="club", dimensions_m=SIZE, params=params)


@pytest.fixture
def club(tmp_path):
    write_obj(tmp_path / "club.obj", *club_mesh())
    obj, props = object_from_mesh("club", base_estimate(), tmp_path / "club.obj", scale=0.001)
    return obj, props


def scene_of(*objects):
    return SceneDescription(objects=list(objects))


# --- from mesh to scene object ------------------------------------------------

def test_object_from_mesh_takes_size_and_mass_distribution_from_the_mesh(club):
    obj, props = club
    assert props.method == "mesh"
    assert obj.size_m == pytest.approx(SIZE)                 # the mesh's bounding box
    p = obj.estimate.params
    # By hand: volumes 240 & 24 cm^3 at x = 0 & 80 mm, z = 0 & -10 mm; the
    # bounding-box center is at x = 30 mm.
    assert p["com_x"].mean == pytest.approx(((24 * 80) / 264 - 30) / 1000)
    assert p["com_y"].mean == pytest.approx(0, abs=1e-12)
    assert p["com_z"].mean == pytest.approx(24 * -10 / 264 / 1000)
    exact = mass_properties(*club_mesh(), mass=0.4, scale=0.001)
    for i, name in enumerate(INERTIA):
        assert p[name].mean == pytest.approx(exact.inertia[i, i])
    assert p["mass"].mean == 0.4 and p["friction"].mean == 0.5    # untouched


def test_a_calibrated_center_of_mass_is_kept_and_a_default_is_replaced():
    props = mass_properties(*club_mesh(), scale=0.001)
    calibrated = base_estimate(com_x=ParamEstimate(0.01, 0.002, "m", "calibration"),
                               com_y=ParamEstimate(0.0, 0.01, "m", "default"))
    out = estimate_with_shape(calibrated, props).params
    assert out["com_x"].source == "calibration" and out["com_x"].mean == 0.01
    assert out["com_y"].source != "default"
    assert out["com_y"].std == pytest.approx(spread.COM_STD_FRACTION_OTHER * 0.06)
    no_mass = ObjectEstimate(id="x", dimensions_m=SIZE, params={})
    with pytest.raises(SceneError, match="no mass"):
        estimate_with_shape(no_mass, props)


def test_shaped_scene_survives_a_save_and_load(club, tmp_path):
    obj, _ = club
    save_scene(scene_of(obj), tmp_path / "scene.json")
    loaded = load_scene(tmp_path / "scene.json")
    a, _ = choose_params(scene_of(obj))
    b, _ = choose_params(loaded)
    assert a == b and "inertia_zz" in a["club"]


# --- what the builder does with it ------------------------------------------

def test_built_model_carries_the_shape_values(club):
    obj, props = club
    model, info = build_scene(scene_of(obj))
    values = info["params"]["club"]
    body = model.body("club").id
    p = obj.estimate.params
    assert model.body_ipos[body] == pytest.approx(
        [p["com_x"].mean, p["com_y"].mean, p["com_z"].mean])
    assert model.body_inertia[body] == pytest.approx([p[n].mean for n in INERTIA])
    assert model.body_mass[body] == 0.4
    assert set(values) == {"friction", "mass", "com_x", "com_y", "com_z", *INERTIA}
    # Not the uniform-box numbers: the club is easier to spin than its box.
    assert model.body_inertia[body][2] < 0.8 * box_inertia(0.4, SIZE)[2]
    # The collision shape is still the bounding box.
    geom = model.geom("club").id
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
    assert 2 * model.geom_size[geom] == pytest.approx(SIZE)


def test_plain_boxes_are_built_exactly_as_before(club):
    plain = SceneObject("plain", base_estimate(), pos_m=(0.3, 0.0))
    model, info = build_scene(scene_of(plain))
    assert set(info["params"]["plain"]) == {"friction", "mass", "com_x", "com_y"}
    body = model.body("plain").id
    assert model.body_inertia[body] == pytest.approx(box_inertia(0.4, SIZE))
    assert model.body_ipos[body][2] == 0.0
    # & a shaped neighbour does not change a plain box's numbers, sampled or not.
    shaped = club[0]
    alone, _ = choose_params(scene_of(plain), mode="sample", rng=5)
    together, _ = choose_params(scene_of(plain, shaped), mode="sample", rng=5)
    assert together["plain"] == alone["plain"]


def test_a_twist_spins_the_object_at_the_rate_its_inertia_says(club):
    # Float the object with gravity off & twist it about z: after t seconds it
    # must turn at torque * t / Izz, with Izz from the mesh, not from the box.
    obj, _ = club
    model, info = build_scene(scene_of(obj))
    model.opt.gravity[:] = 0
    data = mujoco.MjData(model)
    adr = info["objects"]["club"]
    data.qpos[adr["qpos_adr"] + 2] = 1.0                    # one meter up, touching nothing
    torque, steps = 1e-3, 100
    for _ in range(steps):
        data.xfrc_applied[adr["body_id"], 5] = torque
        mujoco.mj_step(model, data)
    izz = info["params"]["club"]["inertia_zz"]
    spin = data.qvel[adr["dof_adr"] + 5]
    assert spin == pytest.approx(torque * steps * model.opt.timestep / izz, rel=1e-6)
    boxy = torque * steps * model.opt.timestep / box_inertia(0.4, SIZE)[2]
    assert spin > 1.2 * boxy


def test_center_of_mass_height_reaches_the_simulation(club):
    obj, _ = club
    model, info = build_scene(scene_of(obj))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = info["objects"]["club"]["body_id"]
    p = obj.estimate.params
    # World position of the body's center of mass: box center + the offsets.
    expected = [p["com_x"].mean, p["com_y"].mean, SIZE[2] / 2 + p["com_z"].mean]
    assert data.xipos[body] == pytest.approx(expected)


def test_inertia_follows_the_chosen_mass(club):
    obj, _ = club
    base, _ = choose_params(scene_of(obj))
    heavy, _ = choose_params(scene_of(obj), overrides={"club": {"mass": 1.2}})
    for name in INERTIA:
        assert heavy["club"][name] == pytest.approx(3 * base["club"][name])
    assert heavy["club"]["com_z"] == base["club"]["com_z"]


def test_sampling_draws_mass_and_shape_doubt_separately(tmp_path):
    write_obj(tmp_path / "club.obj", *club_mesh())
    obj, _ = object_from_mesh("club", base_estimate(mass_std=0.1), tmp_path / "club.obj",
                              scale=0.001)
    scene = scene_of(obj)
    mean, _ = choose_params(scene)
    shape_factor = np.array([mean["club"][n] for n in INERTIA]) / mean["club"]["mass"]
    rng = np.random.default_rng(0)
    ratios, com_z = [], []
    for _ in range(4000):
        drawn, _ = choose_params(scene, mode="sample", rng=rng)
        v = drawn["club"]
        ratio = np.array([v[n] for n in INERTIA]) / v["mass"] / shape_factor
        assert ratio == pytest.approx(ratio[0])     # one factor for all three axes
        ratios.append(ratio[0])
        com_z.append(v["com_z"])
    # Inertia / mass varies by the uniform-density doubt alone...
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.02)
    assert np.std(ratios) == pytest.approx(spread.INERTIA_REL_STD, rel=0.06)
    # ...& com_z by its own std (clipped draws are rare here).
    p = obj.estimate.params["com_z"]
    assert np.mean(com_z) == pytest.approx(p.mean, abs=0.0002)
    assert np.std(com_z) == pytest.approx(p.std, rel=0.06)


def test_update_gives_the_same_model_as_a_fresh_build(club):
    obj, _ = club
    scene = scene_of(obj, SceneObject("plain", base_estimate(mass_std=0.05), pos_m=(0.3, 0.0)))
    fresh, info_a = build_scene(scene, mode="sample", rng=11)
    model, _ = build_scene(scene)
    data = mujoco.MjData(model)
    info_b = update_scene(model, data, scene, mode="sample", rng=11)
    assert info_a["params"] == info_b["params"]
    for field in ("body_mass", "body_inertia", "body_ipos", "geom_friction", "dof_M0"):
        assert np.array_equal(getattr(fresh, field), getattr(model, field)), field


def test_overrides_and_bad_shape_values(club):
    obj, _ = club
    scene = scene_of(obj)
    given = {"inertia_xx": 1e-4, "inertia_yy": 2e-4, "inertia_zz": 2.5e-4, "com_z": 0.005}
    params, _ = choose_params(scene, mode="sample", rng=0, overrides={"club": given})
    assert {k: params["club"][k] for k in given} == given      # used as given, never sampled
    # Inertia overrides come as all three or not at all, shaped object or plain box.
    for target in (scene, scene_of(SceneObject("club", base_estimate()))):
        with pytest.raises(SceneError, match="all of inertia_xx"):
            choose_params(target, overrides={"club": {"inertia_xx": 1e-4}})
    with pytest.raises(SceneError, match="not possible for a real body"):
        choose_params(scene, overrides={"club": {"inertia_xx": 1e-4, "inertia_yy": 1e-4,
                                                 "inertia_zz": 9e-4}})
    with pytest.raises(SceneError, match="com_z"):
        choose_params(scene, overrides={"club": {"com_z": 0.02}})   # at the top face
    with pytest.raises(SceneError, match="unknown override"):
        choose_params(scene, overrides={"club": {"inertia_xy": 1e-5}})
    # apply_params refuses the same things & leaves the model alone.
    model, info = build_scene(scene)
    before = model.body_inertia.copy()
    bad = {"club": {**info["params"]["club"], "inertia_zz": 1.0}}
    with pytest.raises(SceneError, match="not possible"):
        apply_params(model, mujoco.MjData(model), bad)
    with pytest.raises(SceneError, match="unknown parameter"):
        apply_params(model, mujoco.MjData(model), {"club": {**info["params"]["club"], "x": 1}})
    assert np.array_equal(model.body_inertia, before)


def test_inertia_without_a_mass_estimate_is_refused():
    params = {"friction": ParamEstimate(0.5, 0.0, "dimensionless", "measured"),
              "inertia_xx": ParamEstimate(1e-4, 0, "kg*m^2", "measured"),
              "inertia_yy": ParamEstimate(1e-4, 0, "kg*m^2", "measured"),
              "inertia_zz": ParamEstimate(1e-4, 0, "kg*m^2", "measured")}
    obj = SceneObject("thing", ObjectEstimate(id="thing", dimensions_m=SIZE, params=params))
    with pytest.raises(SceneError, match="inertia but no mass"):
        choose_params(scene_of(obj), overrides={"thing": {"mass": 0.3}})


def test_com_z_alone_keeps_the_box_inertia():
    est = base_estimate(com_z=ParamEstimate(-0.01, 0.002, "m", "measured"))
    model, info = build_scene(scene_of(SceneObject("thing", est)))
    body = model.body("thing").id
    assert info["params"]["thing"]["com_z"] == -0.01
    assert model.body_ipos[body][2] == -0.01
    assert model.body_inertia[body] == pytest.approx(box_inertia(0.4, SIZE))
