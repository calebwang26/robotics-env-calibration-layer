"""Tests for the scene builder (tracker items C2 & C14). No network, no files outside tmp.

Run with: uv run python -m pytest tests/test_scenes.py
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from envs import push_box
from estimates import ObjectEstimate, ParamEstimate, save
from payoff.env import pushing_xml
from physest.estimator.estimate import center_of_mass_default, lognormal_mean_std
from scenes import demo
from scenes import (SceneDescription, SceneError, SceneObject, TableSpec, load_scene, save_scene,
                    scene_from_dict, scene_to_dict)
from scenes.builder import (COM_MAX_FRACTION, FLOOR_DEPTH, MIN_FRICTION, MIN_MASS, apply_params, box_inertia,
                            build_scene, choose_params, scene_xml, update_scene)
from scenes.rollout import object_pose, push, step_for

G = 9.81
SIZE = (0.12, 0.08, 0.06)  # the same box as envs/push_box.py


def estimate(est_id="box", mass=0.5, friction=0.5, com=(0.0, 0.0),
             stds=(0.05, 0.1, 0.005, 0.005), dims=SIZE):
    """An estimate with all four parameters. stds = (mass, friction, com_x, com_y)."""
    return ObjectEstimate(id=est_id, label="test box", dimensions_m=dims, params={
        "mass": ParamEstimate(mass, stds[0], "kg", "exact_match", "https://example.com/box"),
        "friction": ParamEstimate(friction, stds[1], "dimensionless", "material_table"),
        "com_x": ParamEstimate(com[0], stds[2], "m", "default"),
        "com_y": ParamEstimate(com[1], stds[3], "m", "default"),
    })


def one_box(table=(3.0, 3.0), **kw):
    """A scene with a single box at the origin, on a table big enough to slide on."""
    return SceneDescription(objects=[SceneObject("box", estimate(**kw))], table=TableSpec(table))


def grid_scene(n):
    """n boxes of different sizes on a grid, each with its own estimate."""
    objects = []
    for i in range(n):
        size = (0.06 + 0.01 * (i % 4), 0.05 + 0.01 * (i % 3), 0.04 + 0.01 * (i % 5))
        pos = (-0.4 + 0.2 * (i % 5), -0.15 + 0.3 * (i // 5))
        est = estimate(f"est_{i}", mass=0.1 + 0.3 * i, friction=0.3 + 0.05 * i, dims=size)
        objects.append(SceneObject(f"obj_{i}", est, pos_m=pos, yaw_rad=0.3 * i))
    return SceneDescription(objects=objects)


def settle(model):
    """Fresh state, stepped briefly so the boxes rest on the table."""
    data = mujoco.MjData(model)
    step_for(model, data, 0.2)
    return data


# --- scene description -----------------------------------------------------

def test_size_defaults_to_the_estimates_dimensions():
    assert SceneObject("a", estimate()).size_m == SIZE
    assert SceneObject("a", estimate(), size_m=(0.2, 0.1, 0.05)).size_m == (0.2, 0.1, 0.05)


def test_object_without_any_size_is_refused():
    with pytest.raises(SceneError, match="no size"):
        SceneObject("a", estimate(dims=None))


@pytest.mark.parametrize("make, message", [
    (lambda: SceneObject("table", estimate()), "reserved"),
    (lambda: SceneObject("floor", estimate()), "reserved"),
    (lambda: SceneObject("a b", estimate()), "object id"),
    (lambda: SceneObject("a", estimate(), size_m=(0.1, 0.1, 0.0)), "> 0"),
    (lambda: SceneObject("a", estimate(), pos_m=(0.0, float("nan"))), "finite"),
    (lambda: SceneObject("a", {"mass": 1.0}), "ObjectEstimate"),
    (lambda: SceneDescription(objects=[]), "at least one"),
    (lambda: SceneDescription(objects=[SceneObject("a", estimate()),
                                       SceneObject("a", estimate())]), "twice"),
    (lambda: SceneDescription(objects=[SceneObject("a", estimate(), pos_m=(0.7, 0.0))]),
     "off the table"),
    (lambda: TableSpec((1.0, -1.0)), "> 0"),
])
def test_bad_descriptions_are_refused(make, message):
    with pytest.raises(SceneError, match=message):
        make()


def test_json_round_trip_with_embedded_estimates(tmp_path):
    scene = grid_scene(3)
    path = tmp_path / "scene.json"
    save_scene(scene, path)
    assert load_scene(path) == scene
    assert scene_from_dict(json.loads(json.dumps(scene_to_dict(scene)))) == scene


def test_json_round_trip_with_referenced_estimate_files(tmp_path):
    scene = grid_scene(3)
    path = tmp_path / "scene.json"
    save_scene(scene, path, estimate_dir="estimates")
    raw = json.loads(path.read_text())
    assert raw["objects"][0] == {"id": "obj_0", "size_m": list(scene.objects[0].size_m),
                                 "pos_m": list(scene.objects[0].pos_m), "yaw_rad": 0.0,
                                 "estimate_file": "estimates/obj_0.json"}
    assert load_scene(path) == scene


def test_scene_file_can_reference_a_part_b_estimate_file(tmp_path):
    # A hand-written scene pointing at an estimate file saved by estimates.save.
    save(estimate("mug_01"), tmp_path / "mug_01.json")
    (tmp_path / "scene.json").write_text(json.dumps({
        "version": 1, "objects": [{"id": "mug", "pos_m": [0.1, 0.0],
                                   "estimate_file": "mug_01.json"}]}))
    scene = load_scene(tmp_path / "scene.json")
    assert scene.object("mug").estimate == estimate("mug_01")
    assert scene.object("mug").size_m == SIZE  # taken from the estimate's dimensions_m


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(version=2), "version"),
    (lambda d: d.update(tabel={}), "unknown field"),
    (lambda d: d["objects"][0].update(colour="red"), "unknown field"),
    (lambda d: d["objects"][0].pop("estimate"), "exactly one"),
    (lambda d: d["objects"][0].update(estimate_file="x.json"), "exactly one"),
    (lambda d: d["objects"][0]["estimate"]["params"]["mass"].update(std=-1), "std"),
    (lambda d: d["objects"][0].pop("id"), "missing 'id'"),
    (lambda d: d.pop("objects"), "objects"),
])
def test_bad_scene_files_are_refused(change, message):
    d = scene_to_dict(grid_scene(2))
    change(d)
    with pytest.raises(SceneError, match=message):
        scene_from_dict(d)


def test_missing_estimate_file_is_a_scene_error(tmp_path):
    (tmp_path / "scene.json").write_text(json.dumps({
        "version": 1, "objects": [{"id": "a", "size_m": [0.1, 0.1, 0.1],
                                   "estimate_file": "nope.json"}]}))
    with pytest.raises(SceneError, match="cannot read estimate file"):
        load_scene(tmp_path / "scene.json")


def placed(pos, yaw=0.0, name="b", size=(0.2, 0.1, 0.05)):
    return SceneObject(name, estimate(), pos_m=pos, yaw_rad=yaw, size_m=size)


@pytest.mark.parametrize("pos, yaw, overlap", [
    ((0.15, 0.0), 0.0, True),        # 5 cm into each other along x
    ((0.2, 0.0), 0.0, False),        # exactly touching: allowed
    ((0.21, 0.0), 0.0, False),
    ((0.0, 0.09), 0.0, True),
    ((0.0, 0.1), 0.0, False),
    ((0.0, 0.0), 0.3, True),         # same spot
    # Bounding boxes overlap, the turned rectangles do not: the second sits
    # diagonally off the first one's corner.
    ((0.19, 0.13), np.pi / 4, False),
    ((0.12, 0.10), np.pi / 4, True),
    # Turned a quarter, a long box reaches where a straight one would not.
    ((0.0, 0.14), np.pi / 2, True),
    ((0.0, 0.14), 0.0, False),
])
def test_overlap_check_at_placement(pos, yaw, overlap):
    make = lambda: SceneDescription(objects=[placed((0.0, 0.0), name="a"), placed(pos, yaw)])
    if overlap:
        with pytest.raises(SceneError, match="objects 'a' & 'b' overlap"):
            make()
    else:
        make()


def test_overlap_check_agrees_with_the_simulator():
    # Random pairs: the description refuses exactly the pairs MuJoCo finds
    # in contact (skipping near-touching ones, where rounding decides).
    rng, seen = np.random.default_rng(0), {True: 0, False: 0}
    for _ in range(300):
        a = placed((0.0, 0.0), rng.uniform(0, np.pi), "a")
        b = placed(tuple(rng.uniform(-0.25, 0.25, 2)), rng.uniform(0, np.pi), "b")
        # Build the two apart, then move b where it was asked to be.
        far = SceneDescription(objects=[a, placed((0.5, 0.3), b.yaw_rad, "b")])
        model, info = build_scene(far)
        data = mujoco.MjData(model)
        adr = info["objects"]["b"]["qpos_adr"]
        data.qpos[adr:adr + 2] = b.pos_m
        mujoco.mj_forward(model, data)
        pair = {model.geom("a").id, model.geom("b").id}
        depth = [-c.dist for c in data.contact if {int(c.geom1), int(c.geom2)} == pair]
        if depth and max(depth) < 1e-3:
            continue
        try:
            SceneDescription(objects=[a, b])
            refused = False
        except SceneError:
            refused = True
        assert refused == bool(depth)
        seen[refused] += 1
    assert min(seen.values()) > 50  # both outcomes were really exercised


def test_a_box_pushed_off_the_table_lands_on_the_floor():
    model, _ = build_scene(one_box(table=(0.4, 0.4), friction=0.2))
    data = settle(model)
    push(model, data, "box", (4.0, 0.0), 0.2)
    step_for(model, data, 3.0)
    x, y, z, _ = object_pose(model, data, "box")
    assert x > 0.2  # past the table's edge
    assert np.abs(data.qvel).max() < 1e-2  # at rest, not still falling
    # Lying on the floor on one of its faces.
    assert -FLOOR_DEPTH + min(SIZE) / 2 - 1e-3 < z < -FLOOR_DEPTH + max(SIZE) / 2 + 1e-3


# --- choosing parameters ---------------------------------------------------

def test_mean_mode_uses_the_estimates_means():
    scene = one_box(mass=0.34, friction=0.45, com=(0.01, -0.02))
    params, clipped = choose_params(scene)
    assert params == {"box": {"friction": 0.45, "mass": 0.34, "com_x": 0.01, "com_y": -0.02}}
    assert clipped == []


def test_overrides_replace_only_what_they_name():
    scene = grid_scene(3)
    true = {"friction": 0.9, "mass": 2.5, "com_x": 0.02, "com_y": -0.01}
    params, _ = choose_params(scene, overrides={"obj_1": true, "obj_2": {"mass": 7.0}})
    means, _ = choose_params(scene)
    assert params["obj_0"] == means["obj_0"]
    assert params["obj_1"] == true
    assert params["obj_2"] == {**means["obj_2"], "mass": 7.0}


@pytest.mark.parametrize("overrides, message", [
    ({"ghost": {"mass": 1.0}}, "not in the scene"),
    ({"box": {"weight": 1.0}}, "unknown override"),
    ({"box": {"mass": 0.0}}, "outside the valid range"),
    ({"box": {"friction": -0.1}}, "outside the valid range"),
    ({"box": {"com_x": 0.06}}, "outside the valid range"),  # on the box's edge
    ({"box": {"mass": float("nan")}}, "outside the valid range"),
])
def test_bad_overrides_are_refused_not_clipped(overrides, message):
    with pytest.raises(SceneError, match=message):
        choose_params(one_box(), overrides=overrides)


def bare_estimate(*names, dims=SIZE):
    """An estimate holding only the named parameters."""
    full = estimate(dims=dims).params
    return ObjectEstimate(id="bare", dimensions_m=dims, params={n: full[n] for n in names})


@pytest.mark.parametrize("have, missing", [(("mass",), "friction"), (("friction",), "mass")])
def test_missing_mass_or_friction_is_refused_unless_overridden(have, missing):
    scene = SceneDescription(objects=[SceneObject("box", bare_estimate(*have))])
    with pytest.raises(SceneError, match=f"has no '{missing}'"):
        choose_params(scene)
    params, _ = choose_params(scene, overrides={"box": {missing: 0.4}})
    assert params["box"][missing] == 0.4


def test_missing_center_of_mass_gets_the_shared_default_and_is_recorded():
    size = (0.2, 0.1, 0.05)
    scene = SceneDescription(objects=[
        SceneObject("bare", bare_estimate("mass", "friction"), pos_m=(-0.2, 0.0), size_m=size),
        SceneObject("half", bare_estimate("mass", "friction", "com_x"), pos_m=(0.2, 0.0)),
        SceneObject("full", estimate(), pos_m=(0.0, 0.2)),
    ])
    # The same default every other layer uses, sized by the box in the scene.
    shared = center_of_mass_default(size)
    assert shared["com_x"].std > 0 and shared["com_y"].std > 0

    model, info = build_scene(scene)
    assert info["params"]["bare"]["com_x"] == 0.0 and info["params"]["bare"]["com_y"] == 0.0
    assert info["defaulted"] == [
        {"object": "bare", "param": "com_x", "mean": 0.0, "std": shared["com_x"].std},
        {"object": "bare", "param": "com_y", "mean": 0.0, "std": shared["com_y"].std},
        {"object": "half", "param": "com_y", "mean": 0.0,
         "std": center_of_mass_default(SIZE)["com_y"].std},
    ]
    assert list(model.body_ipos[model.body("bare").id]) == [0.0, 0.0, 0.0]

    # In sample mode the default's std is what gets randomised over.
    rng, xs, ys = np.random.default_rng(0), [], []
    for _ in range(3000):
        params, _ = choose_params(scene, mode="sample", rng=rng)
        xs.append(params["bare"]["com_x"])
        ys.append(params["bare"]["com_y"])
    assert np.std(xs) == pytest.approx(shared["com_x"].std, rel=0.05)
    assert np.std(ys) == pytest.approx(shared["com_y"].std, rel=0.05)
    # update_scene reports the same; an override means no default was used.
    data = mujoco.MjData(model)
    assert update_scene(model, data, scene)["defaulted"] == info["defaulted"]
    given = update_scene(model, data, scene, overrides={"bare": {"com_x": 0.01, "com_y": 0.0}})
    assert [d["object"] for d in given["defaulted"]] == ["half"]
    # Nothing defaulted, nothing recorded.
    assert build_scene(one_box())[1]["defaulted"] == []


def test_sample_mode_needs_an_rng_and_mode_must_be_known():
    with pytest.raises(SceneError, match="needs rng"):
        choose_params(one_box(), mode="sample")
    with pytest.raises(SceneError, match="unknown mode"):
        choose_params(one_box(), mode="mode")
    with pytest.raises(SceneError, match="unknown draw"):
        choose_params(one_box(), mode="sample", rng=0, draw="uniform")


def test_sampling_is_deterministic_per_seed():
    scene = grid_scene(3)
    a, _ = choose_params(scene, mode="sample", rng=7)
    b, _ = choose_params(scene, mode="sample", rng=np.random.default_rng(7))
    c, _ = choose_params(scene, mode="sample", rng=8)
    assert a == b
    assert a != c
    # The built model carries exactly the sampled numbers.
    _, info = build_scene(scene, mode="sample", rng=7)
    assert info["params"] == a


def test_one_rng_gives_a_new_draw_each_call():
    rng = np.random.default_rng(0)
    first, _ = choose_params(one_box(), mode="sample", rng=rng)
    second, _ = choose_params(one_box(), mode="sample", rng=rng)
    assert first != second


def test_override_does_not_shift_the_other_draws():
    scene = grid_scene(3)
    plain, _ = choose_params(scene, mode="sample", rng=3)
    mixed, _ = choose_params(scene, mode="sample", rng=3, overrides={"obj_0": {"mass": 9.0}})
    assert mixed["obj_0"] == {**plain["obj_0"], "mass": 9.0}
    assert mixed["obj_1"] == plain["obj_1"] and mixed["obj_2"] == plain["obj_2"]


def test_sample_spread_matches_the_estimates_stds():
    # Stds small enough next to the means that nothing gets clipped.
    stds = {"mass": 0.05, "friction": 0.05, "com_x": 0.004, "com_y": 0.003}
    means = {"mass": 0.5, "friction": 0.5, "com_x": 0.01, "com_y": -0.005}
    scene = one_box(mass=0.5, friction=0.5, com=(0.01, -0.005),
                    stds=(stds["mass"], stds["friction"], stds["com_x"], stds["com_y"]))
    rng, n, draws = np.random.default_rng(0), 4000, []
    for _ in range(n):
        params, clipped = choose_params(scene, mode="sample", rng=rng)
        assert clipped == []
        draws.append(params["box"])
    for name in stds:
        values = np.array([d[name] for d in draws])
        # The mean of n draws is itself uncertain by std / sqrt(n); allow 4 of those.
        assert abs(values.mean() - means[name]) < 4 * stds[name] / np.sqrt(n)
        assert values.std() == pytest.approx(stds[name], rel=0.05)
    # The four parameters are drawn independently of each other.
    corr = np.corrcoef(np.array([[d[k] for k in stds] for d in draws]).T)
    assert np.abs(corr - np.eye(4)).max() < 0.06


def test_zero_std_samples_exactly_the_mean():
    scene = one_box(stds=(0.0, 0.0, 0.0, 0.0))
    assert choose_params(scene, mode="sample", rng=1)[0] == choose_params(scene)[0]


def test_wild_samples_are_clipped_into_valid_ranges_and_reported():
    # Huge stds, so many draws land on impossible values (negative mass, a
    # center of mass outside the box).
    scene = one_box(mass=0.05, friction=0.05, stds=(1.0, 1.0, 0.5, 0.5))
    rng, seen = np.random.default_rng(0), set()
    for _ in range(200):
        params, clipped = choose_params(scene, mode="sample", rng=rng)
        p = params["box"]
        assert p["mass"] >= MIN_MASS and p["friction"] >= MIN_FRICTION
        assert abs(p["com_x"]) <= COM_MAX_FRACTION * SIZE[0] / 2
        assert abs(p["com_y"]) <= COM_MAX_FRACTION * SIZE[1] / 2
        for record in clipped:
            assert record["object"] == "box"
            assert record["used"] == p[record["param"]] != record["requested"]
            seen.add(record["param"])
        # Every value that is NOT reported sits strictly inside its range.
        reported = {r["param"] for r in clipped}
        assert ("mass" in reported) == (p["mass"] == MIN_MASS)
    assert seen == {"mass", "friction", "com_x", "com_y"}
    # The clipped model still builds & reports the clipping in info.
    model, info = build_scene(scene, mode="sample", rng=0)
    assert info["clipped"] and model.nbody == 2


def test_mean_outside_the_valid_range_is_clipped_and_reported():
    scene = one_box(com=(0.2, 0.0))  # 20 cm off-center in a 12 cm box
    params, clipped = choose_params(scene)
    assert params["box"]["com_x"] == pytest.approx(COM_MAX_FRACTION * 0.06)
    assert clipped == [{"object": "box", "param": "com_x", "requested": 0.2,
                        "used": params["box"]["com_x"]}]


# --- the built model -------------------------------------------------------

def test_built_model_has_the_requested_mass_inertia_com_and_friction():
    scene = SceneDescription(objects=[
        SceneObject("a", estimate(mass=0.34, friction=0.45, com=(0.02, -0.01)),
                    pos_m=(0.1, -0.2), yaw_rad=np.pi / 2),
        SceneObject("b", estimate(mass=1.7, friction=0.8), pos_m=(-0.3, 0.1),
                    size_m=(0.2, 0.1, 0.3)),
    ])
    model, info = build_scene(scene)
    assert info["mode"] == "mean" and info["clipped"] == []
    a, b = model.body("a").id, model.body("b").id
    assert model.body_mass[a] == 0.34 and model.body_mass[b] == 1.7
    assert model.body_subtreemass[0] == pytest.approx(0.34 + 1.7)  # total mass of the scene
    # Uniform-box inertia about the center of mass: m * (y^2 + z^2) / 12, etc.
    assert model.body_inertia[a] == pytest.approx(
        0.34 / 12 * np.array([0.08**2 + 0.06**2, 0.12**2 + 0.06**2, 0.12**2 + 0.08**2]))
    assert model.body_inertia[b] == pytest.approx(
        1.7 / 12 * np.array([0.1**2 + 0.3**2, 0.2**2 + 0.3**2, 0.2**2 + 0.1**2]))
    assert np.all(model.body_inertia[1:] > 0)
    assert list(model.body_ipos[a]) == [0.02, -0.01, 0.0]
    assert list(model.geom_size[model.geom("b").id]) == [0.1, 0.05, 0.15]
    assert model.geom_friction[model.geom("a").id, 0] == 0.45
    assert model.geom_friction[model.geom("b").id, 0] == 0.8

    # In the world: the geometric center is where the description put it, & the
    # center of mass is offset in the box's own (turned) frame. A quarter turn
    # sends the box's x axis to world y & its y axis to world -x.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.xpos[a] == pytest.approx([0.1, -0.2, 0.03])
    assert data.xipos[a] == pytest.approx([0.1 + 0.01, -0.2 + 0.02, 0.03])
    assert data.xpos[b] == pytest.approx([-0.3, 0.1, 0.15])
    assert object_pose(model, data, "a")[3] == pytest.approx(np.pi / 2)
    # info says where each object lives in the state vectors.
    adr = info["objects"]["b"]["qpos_adr"]
    assert info["objects"]["b"]["body_id"] == b
    assert data.qpos[adr:adr + 3] == pytest.approx([-0.3, 0.1, 0.15])
    assert info["objects"]["b"]["dof_adr"] == 6


def test_build_matches_part_a_push_box_for_the_same_box():
    # Numbers calibrated in Part A's simulator must mean the same thing here.
    theta = np.array([0.37, 1.3, 0.021, -0.012])  # friction, mass, com_x, com_y
    ref, ref_data = push_box.make_model()
    push_box.set_params(ref, ref_data, theta)
    model, _ = build_scene(one_box(), overrides={"box": dict(zip(push_box.PARAM_NAMES, theta))})
    r, b = ref.body("box").id, model.body("box").id
    assert model.body_mass[b] == ref.body_mass[r]
    assert list(model.body_ipos[b]) == list(ref.body_ipos[r])
    # push_box stores its inertia rounded to 4 digits, hence the tolerance.
    assert model.body_inertia[b] == pytest.approx(ref.body_inertia[r], rel=1e-3)
    assert model.opt.timestep == ref.opt.timestep
    assert model.opt.integrator == ref.opt.integrator
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC  # the one deliberate difference


def test_build_matches_a_model_compiled_with_the_numbers_written_in_the_xml():
    # Independent check that writing numbers after compiling leaves no stale
    # cached constant: compile a second model whose XML already holds the real
    # mass, inertia, center of mass & friction, & compare everything derived.
    scene = grid_scene(3)
    model, info = build_scene(scene, mode="sample", rng=5)
    xml = scene_xml(scene)
    for obj in scene.objects:
        p = info["params"][obj.id]
        inertia = " ".join(repr(float(v)) for v in box_inertia(p["mass"], obj.size_m))
        old = f'<inertial pos="0.001 0 0" mass="1" diaginertia="{" ".join(repr(float(v)) for v in box_inertia(1.0, obj.size_m))}"'
        new = f'<inertial pos="{p["com_x"]!r} {p["com_y"]!r} 0" mass="{p["mass"]!r}" diaginertia="{inertia}"'
        assert xml.count(old) >= 1
        head, tail = xml.split(f'<body name="{obj.id}"')
        mu = repr(p["friction"])
        tail = tail.replace(old, new, 1).replace(
            'friction="0.5 0.005 0.0001"', f'friction="{mu} 0.005 0.0001"', 1)
        for under in ("table", "floor"):
            pair = f'name="{obj.id}:{under}" geom1="{under}" geom2="{obj.id}" condim="3" friction="'
            assert tail.count(pair) == 1
            tail = tail.replace(pair + "0.5 0.5 ", pair + f"{mu} {mu} ")
        xml = head + f'<body name="{obj.id}"' + tail
    ref = mujoco.MjModel.from_xml_string(xml)
    for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass",
                 "body_invweight0", "dof_invweight0", "dof_M0", "geom_friction",
                 "geom_priority", "pair_friction", "body_simple", "body_sameframe"):
        assert np.allclose(getattr(model, name), getattr(ref, name), rtol=1e-12, atol=0), name
    assert model.stat.meaninertia == pytest.approx(ref.stat.meaninertia, rel=1e-12)
    assert model.stat.meanmass == pytest.approx(ref.stat.meanmass, rel=1e-12)
    # & the two models move identically under the same push.
    finals = []
    for m in (model, ref):
        data = settle(m)
        push(m, data, "obj_1", (2.0, 0.5), 0.2)
        step_for(m, data, 0.5)
        finals.append(data.qpos.copy())
    assert np.allclose(finals[0], finals[1], rtol=0, atol=1e-9)


def test_apply_params_refuses_bad_input():
    model, info = build_scene(one_box())
    data = mujoco.MjData(model)
    good = info["params"]["box"]
    with pytest.raises(SceneError, match="no object"):
        apply_params(model, data, {"ghost": good})
    with pytest.raises(SceneError, match="missing friction"):
        apply_params(model, data, {"box": {"mass": 1.0, "com_x": 0.0, "com_y": 0.0}})
    with pytest.raises(SceneError, match="outside the valid range"):
        apply_params(model, data, {"box": {**good, "mass": -1.0}})


# --- does the physics take effect? -----------------------------------------

def table_contacts(model, data, object_id):
    """(friction, normal force) of every contact between an object & the table."""
    table, geom = model.geom("table").id, model.geom(object_id).id
    out, force = [], np.zeros(6)
    for i, c in enumerate(data.contact):
        if {int(c.geom1), int(c.geom2)} == {table, geom}:
            mujoco.mj_contactForce(model, data, i, force)
            out.append((c.friction[0], force[0]))
    return out


@pytest.mark.parametrize("mass", [0.02, 0.5, 8.0])
def test_table_carries_the_objects_weight(mass):
    # At rest the table must push up with exactly mass * g: the requested mass
    # is the one gravity acts on, however off-center it sits.
    model, _ = build_scene(one_box(mass=mass, com=(0.02, 0.01)))
    data = settle(model)
    contacts = table_contacts(model, data, "box")
    assert len(contacts) == 4  # one per bottom corner
    assert sum(f for _, f in contacts) == pytest.approx(mass * G, rel=1e-3)


def test_contact_friction_is_the_estimates_value_against_the_table():
    scene = grid_scene(3)
    model, info = build_scene(scene)
    data = settle(model)
    for obj in scene.objects:
        contacts = table_contacts(model, data, obj.id)
        assert contacts
        for friction, _ in contacts:
            assert friction == info["params"][obj.id]["friction"]


def test_object_on_object_contact_uses_the_larger_friction():
    # Two boxes placed apart, then pressed together side by side (1 mm deep)
    # by moving one in the simulation state.
    scene = SceneDescription(objects=[
        SceneObject("slippy", estimate(friction=0.2), pos_m=(-0.07, 0.0)),
        SceneObject("grippy", estimate(friction=0.7), pos_m=(0.07, 0.0)),
    ])
    model, info = build_scene(scene)
    data = mujoco.MjData(model)
    data.qpos[info["objects"]["grippy"]["qpos_adr"]] = -0.07 + 0.119
    mujoco.mj_forward(model, data)
    pair = {model.geom("slippy").id, model.geom("grippy").id}
    between = [c.friction[0] for c in data.contact if {int(c.geom1), int(c.geom2)} == pair]
    assert between and all(f == 0.7 for f in between)


# --- sampling & the median (C14) --------------------------------------------

def wide_box(median=0.385, sigma=1.36):
    """The audit's case: a mass whose log has this center & spread."""
    mean, std = lognormal_mean_std(math.log(median), sigma)
    return one_box(mass=mean, friction=0.14, stds=(std, 0.079, 0.005, 0.005))


def test_a_wide_mass_is_drawn_from_its_lognormal():
    scene, rng = wide_box(), np.random.default_rng(0)
    drawn = [choose_params(scene, mode="sample", rng=rng)[0]["box"] for _ in range(6000)]
    mass = np.log([d["mass"] for d in drawn])
    assert np.mean(np.exp(mass) <= MIN_MASS) < 0.001  # was 34%
    assert np.exp(np.median(mass)) == pytest.approx(0.385, rel=0.06)
    assert mass.std() == pytest.approx(1.36, rel=0.04)
    friction = np.array([d["friction"] for d in drawn])
    assert friction.mean() == pytest.approx(0.14, rel=0.03)
    assert friction.std() == pytest.approx(0.079, rel=0.06)


def test_the_old_gaussian_draw_is_still_there_when_asked_for():
    noise = np.random.default_rng(4).standard_normal(4)  # friction, mass, com_x, com_y
    params, _ = choose_params(one_box(), mode="sample", rng=4, draw="gaussian")
    assert params["box"] == {"friction": 0.5 + 0.1 * noise[0], "mass": 0.5 + 0.05 * noise[1],
                             "com_x": 0.005 * noise[2], "com_y": 0.005 * noise[3]}


def test_median_mode_uses_the_median_of_mass_and_friction():
    scene = wide_box()
    params, clipped = choose_params(scene, mode="median")
    assert params["box"]["mass"] == pytest.approx(0.385) and clipped == []
    assert params["box"]["friction"] == pytest.approx(0.14 / math.sqrt(1 + (0.079 / 0.14) ** 2))
    assert choose_params(scene)[0]["box"]["mass"] == pytest.approx(0.97, rel=0.01)  # mean: unchanged
    exact = one_box(stds=(0, 0, 0, 0))
    assert choose_params(exact, mode="median") == choose_params(exact)
    model, info = build_scene(scene, mode="median")
    assert info["mode"] == "median"
    assert model.body_mass[model.body("box").id] == params["box"]["mass"]


# --- friction against the table, & against anything else (C14) ---------------

@pytest.mark.parametrize("mu", [0.14, 0.4, 0.8])
def test_a_box_on_a_slope_slips_at_the_right_angle(mu):
    # Tilting gravity is the same as tilting the table. A low, flat box, so it
    # slides rather than tips.
    scene = SceneDescription(objects=[SceneObject("box", estimate(friction=mu), size_m=(0.12, 0.12, 0.02))],
                             table=TableSpec((20.0, 20.0)))
    model, _ = build_scene(scene)
    for past in (-1.0, 1.0):  # degrees from the slipping angle
        angle = math.atan(mu) + math.radians(past)
        model.opt.gravity[:] = [G * math.sin(angle), 0, -G * math.cos(angle)]
        data = mujoco.MjData(model)
        step_for(model, data, 0.5)
        before = data.qvel[0]
        step_for(model, data, 1.0)
        gained = data.qvel[0] - before  # in 1 s, so also the acceleration
        if past < 0:
            assert abs(data.qvel[0]) < 0.01
        else:
            felt = (math.sin(angle) - gained / G) / math.cos(angle)  # the friction it felt
            assert gained > 0.1 and felt == pytest.approx(mu, abs=0.005)


def gripped(finger_friction, mu):
    """Two fingers squeeze the box in mid-air with 5 N each. Returns how far it
    dropped in 1 s (the fingers do not move up or down)."""
    scene = one_box(mass=0.3, friction=mu)
    root = ET.fromstring(scene_xml(scene))
    world, actuator = root.find("worldbody"), ET.SubElement(root, "actuator")
    for name, side in (("left", 1), ("right", -1)):
        body = ET.SubElement(world, "body", name=name, pos=f"0 {side * 0.051} 0.4")
        ET.SubElement(body, "joint", name=name, type="slide", axis=f"0 {-side} 0", damping="5")
        ET.SubElement(body, "geom", name=name, type="box", size="0.02 0.01 0.02", mass="0.1",
                      friction=f"{finger_friction} 0.005 0.0001")
        ET.SubElement(actuator, "motor", joint=name)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    apply_params(model, data, choose_params(scene)[0])
    data.qpos[model.joint("box").qposadr[0] + 2] = 0.4
    data.ctrl[:] = 5.0
    step_for(model, data, 1.0)
    return 0.4 - data.xpos[model.body("box").id][2]


def test_a_grippy_finger_holds_an_object_that_is_slippery_on_the_table():
    # Needed: 0.3 kg * g = 2.9 N. Rubber fingers give up to 2 * 1.5 * 5 = 15 N.
    assert abs(gripped(1.5, mu=0.14)) < 0.005
    # Fingers as slippery as the object give 1.4 N, & it falls to the table.
    assert gripped(0.14, mu=0.14) > 0.3


def test_explicit_pairs_move_a_box_exactly_as_the_old_priority_route_does():
    # payoff/env.py asks for the old route; the two must agree wherever only
    # the object & what it rests on are touching.
    scene = one_box(friction=0.3, com=(0.02, 0.01))
    finals = []
    for route in ("pair", "priority"):
        model = mujoco.MjModel.from_xml_string(scene_xml(scene, table_friction=route))
        assert model.npair == (2 if route == "pair" else 0)
        data = mujoco.MjData(model)
        apply_params(model, data, choose_params(scene)[0])
        push(model, data, "box", (4.0, 1.0), 0.2)
        step_for(model, data, 0.5)
        finals.append(data.qpos.copy())
    assert abs(finals[0][0]) > 0.05 and np.allclose(*finals, rtol=0, atol=1e-9)
    with pytest.raises(SceneError, match="table_friction"):
        scene_xml(scene, table_friction="magic")


def test_payoff_keeps_the_priority_route():
    # payoff/bench_v1.py, scan_world.py & mismatch.py edit the geom & take the
    # first <pair> to be the pusher's; explicit table pairs would break both.
    root = ET.fromstring(pushing_xml())
    assert [p.get("name") for p in root.iter("pair")] == ["pusher_box"]
    assert root.find(".//body[@name='box']/geom").get("priority") == "1"


def test_update_scene_rewrites_the_pair_friction():
    scene = one_box(friction=0.3)
    model, _ = build_scene(scene)
    update_scene(model, mujoco.MjData(model), scene, overrides={"box": {"friction": 0.9}})
    fresh, _ = build_scene(scene, overrides={"box": {"friction": 0.9}})
    assert np.array_equal(model.pair_friction, fresh.pair_friction)
    assert np.all(model.pair_friction[:, :2] == 0.9)


def slide(mass=0.3, friction=0.4, com=(0.0, 0.0), force=(3.0, 0.0), seconds=0.1):
    """Push a lone box, let it coast to a stop. Returns (distance, stop time, yaw)."""
    model, _ = build_scene(one_box(mass=mass, friction=friction, com=com))
    data = settle(model)
    start, t0 = object_pose(model, data, "box"), data.time
    push(model, data, "box", force, seconds)
    stop_time = None
    for _ in range(600):  # up to 3 more seconds
        mujoco.mj_step(model, data)
        if stop_time is None and np.abs(data.qvel).max() < 1e-3:
            stop_time = data.time - t0
    end = object_pose(model, data, "box")
    assert stop_time is not None, "the box never came to rest"
    assert end[2] == pytest.approx(SIZE[2] / 2, abs=1e-3)  # still flat on the table
    return np.linalg.norm(end[:2] - start[:2]), stop_time, end[3] - start[3]


def test_slide_distance_matches_the_textbook_formula():
    # Push with force F for time t: speed v = (F/m - mu g) t, & the box then
    # coasts v^2 / (2 mu g) further.
    mass, mu, force, t = 0.3, 0.4, 3.0, 0.1
    accel = force / mass - mu * G
    expected = 0.5 * accel * t**2 + (accel * t)**2 / (2 * mu * G)
    distance, _, yaw = slide(mass, mu, force=(force, 0.0), seconds=t)
    assert distance == pytest.approx(expected, rel=0.05)
    assert abs(yaw) < 1e-6  # pushed through its center of mass: no turning


def test_heavier_object_slides_less_far_under_the_same_push():
    light, _, _ = slide(mass=0.3)
    heavy, _, _ = slide(mass=0.6)
    assert light > 0.02  # it really moved
    assert heavy < 0.5 * light


def test_too_heavy_to_move():
    # 3 N cannot overcome friction on a 2 kg box (0.4 * 2 * 9.81 = 7.8 N).
    distance, _, _ = slide(mass=2.0)
    assert distance < 1e-3


def test_higher_friction_stops_it_sooner():
    low_d, low_t, _ = slide(friction=0.2)
    high_d, high_t, _ = slide(friction=0.6)
    assert high_t < low_t
    assert high_d < 0.5 * low_d


def test_shifting_the_center_of_mass_makes_a_pushed_box_rotate():
    # The push goes through the geometric center, along +x.
    _, _, centered = slide(com=(0.0, 0.0))
    _, _, left = slide(com=(0.0, 0.02))
    _, _, right = slide(com=(0.0, -0.02))
    _, _, along = slide(com=(0.02, 0.0))
    assert abs(centered) < 1e-6
    # The heavy +y side lags behind & the light -y side swings ahead, which
    # seen from above is a counter-clockwise turn (positive yaw).
    assert left > 0.05
    assert right == pytest.approx(-left, rel=1e-6)  # mirror image
    # An offset along the push direction keeps the force line through the
    # center of mass: no turning.
    assert abs(along) < 1e-6


def test_turn_direction_follows_the_sideways_offset_whatever_the_forward_one():
    # Pushed along +x through its geometric center, a box alone on the table
    # turns counter-clockwise when its center of mass is on the +y side &
    # clockwise when on the -y side. An offset along x changes how much, never
    # which way. (A demo run once seemed to show the opposite; that box had
    # been bumped by its neighbour. See test_demo_pushes_each_object_alone.)
    rng, checked = np.random.default_rng(0), 0
    for _ in range(40):
        com = (rng.uniform(-0.03, 0.03), rng.choice([-1, 1]) * rng.uniform(0.003, 0.02))
        mass, friction = rng.uniform(0.2, 0.7), rng.uniform(0.2, 0.6)
        force = (friction + 0.5) * mass * G  # always enough to get it moving
        _, _, yaw = slide(mass, friction, com, force=(force, 0.0), seconds=0.15)
        assert abs(yaw) > 1e-3 and np.sign(yaw) == np.sign(com[1]), (com, mass, friction, yaw)
        checked += 1
    assert checked == 40


# --- stability -------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 3, 10])
@pytest.mark.parametrize("seed", [0, 1])
def test_scenes_stay_stable(n, seed):
    scene = grid_scene(n)
    model, info = build_scene(scene, mode="sample", rng=seed)
    data = mujoco.MjData(model)
    step_for(model, data, 1.0)
    # Shove one box towards its neighbours (hard enough to reach & hit them
    # when there are any), then let everything come to rest.
    p = info["params"]["obj_0"]
    push(model, data, "obj_0", ((p["friction"] + 1.0) * p["mass"] * G, 0.0), 0.12)
    moved = np.linalg.norm(object_pose(model, data, "obj_0")[:2] - scene.objects[0].pos_m)
    assert moved > 0.03
    step_for(model, data, 3.0)
    assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
    assert np.abs(data.qvel).max() < 1e-2  # at rest
    for obj in scene.objects:
        x, y, z, _ = object_pose(model, data, obj.id)
        # On the table: not sunk into it, not thrown off or into the air.
        assert z > min(obj.size_m) / 2 - 1e-3, obj.id
        assert z < max(obj.size_m), obj.id
        assert abs(x) < 0.6 and abs(y) < 0.4, obj.id


def test_extreme_but_valid_parameters_do_not_blow_up():
    # The lightest, most lopsided & most slippery / sticky boxes allowed.
    scene = grid_scene(4)
    extremes = [
        {"mass": MIN_MASS, "friction": MIN_FRICTION},
        {"mass": MIN_MASS, "friction": 5.0},
        {"mass": 50.0, "friction": MIN_FRICTION},
        {"mass": 50.0, "friction": 5.0},
    ]
    overrides = {}
    for obj, extreme in zip(scene.objects, extremes):
        overrides[obj.id] = {**extreme, "com_x": COM_MAX_FRACTION * obj.size_m[0] / 2,
                             "com_y": -COM_MAX_FRACTION * obj.size_m[1] / 2}
    model, _ = build_scene(scene, overrides=overrides)
    data = mujoco.MjData(model)
    step_for(model, data, 3.0)
    assert np.all(np.isfinite(data.qpos))
    for obj in scene.objects:
        assert object_pose(model, data, obj.id)[2] == pytest.approx(obj.size_m[2] / 2, abs=1e-3)


# --- re-parameterising a built model in place ------------------------------

def model_numbers(model):
    """Every numeric array in a model, plus its summary statistics, by name."""
    out = {}
    for name in dir(model):
        if name.startswith("_"):
            continue
        try:
            value = getattr(model, name)
        except Exception:  # a few attributes cannot be read on every model
            continue
        if isinstance(value, np.ndarray) and value.dtype.kind in "fiub":
            out[name] = value.copy()
    for name in ("meaninertia", "meanmass", "meansize", "extent", "center"):
        out[f"stat.{name}"] = np.array(getattr(model.stat, name))
    return out


def assert_same_model(a, b):
    """Bit for bit: the two models hold exactly the same numbers."""
    na, nb = model_numbers(a), model_numbers(b)
    assert na.keys() == nb.keys() and len(na) > 100
    for name in na:
        assert np.array_equal(na[name], nb[name]), name


def shove_and_record(model, object_id="obj_1"):
    """A short rollout from a fresh state. Returns every position along the way."""
    data = mujoco.MjData(model)
    track = []
    push(model, data, object_id, (3.0, 1.0), 0.2)
    for _ in range(100):
        mujoco.mj_step(model, data)
        track.append(data.qpos.copy())
    return np.array(track)


@pytest.mark.parametrize("n", [1, 3, 10])
def test_update_in_place_equals_rebuilding(n):
    scene = grid_scene(n)
    model, _ = build_scene(scene)  # start from the means
    data = mujoco.MjData(model)
    for seed in range(3):
        info = update_scene(model, data, scene, mode="sample", rng=seed)
        fresh, fresh_info = build_scene(scene, mode="sample", rng=seed)
        assert info == fresh_info
        assert_same_model(model, fresh)
        assert np.array_equal(shove_and_record(model, "obj_0"), shove_and_record(fresh, "obj_0"))


def test_update_in_place_equals_rebuilding_with_overrides_and_back_to_mean():
    scene = grid_scene(3)
    true = {"obj_1": {"friction": 0.9, "mass": 2.5, "com_x": 0.02, "com_y": -0.01},
            "obj_2": {"mass": 0.05}}
    model, _ = build_scene(scene, mode="sample", rng=11)
    data = mujoco.MjData(model)
    assert update_scene(model, data, scene, overrides=true) == build_scene(scene, overrides=true)[1]
    assert_same_model(model, build_scene(scene, overrides=true)[0])
    # A center of mass moved away from the middle & back to exactly the middle.
    update_scene(model, data, scene)
    assert_same_model(model, build_scene(scene)[0])


def test_many_updates_in_a_row_do_not_drift():
    scene = grid_scene(3)
    model, _ = build_scene(scene)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(200):
        info = update_scene(model, data, scene, mode="sample", rng=rng)
    fresh, _ = build_scene(scene, overrides=info["params"])
    assert_same_model(model, fresh)
    assert np.array_equal(shove_and_record(model), shove_and_record(fresh))


def test_update_keeps_a_running_simulation_where_it_was():
    scene = one_box(mass=0.5)
    model, _ = build_scene(scene)
    data = settle(model)
    push(model, data, "box", (4.0, 1.0), 0.1)  # leave it moving
    qpos, qvel, time = data.qpos.copy(), data.qvel.copy(), data.time
    assert np.abs(qvel).max() > 0.1
    update_scene(model, data, scene, overrides={"box": {"mass": 2.0, "friction": 0.9}})
    assert np.array_equal(data.qpos, qpos) and np.array_equal(data.qvel, qvel)
    assert data.time == time
    # The derived quantities already belong to the new numbers & the kept pose.
    assert data.xpos[1] == pytest.approx(qpos[:3])
    # & the new mass is the one the simulation now uses.
    step_for(model, data, 1.0)
    assert sum(f for _, f in table_contacts(model, data, "box")) == pytest.approx(2.0 * G, rel=1e-3)


def test_update_changes_how_the_box_moves():
    # The same model, re-parameterised, behaves like a different object.
    scene = one_box()
    model, _ = build_scene(scene)
    data = mujoco.MjData(model)
    distances = []
    for mass in (0.3, 0.6):
        update_scene(model, data, scene, overrides={"box": {"mass": mass, "friction": 0.4}})
        mujoco.mj_resetData(model, data)
        step_for(model, data, 0.2)
        push(model, data, "box", (3.0, 0.0), 0.1)
        step_for(model, data, 2.0)
        distances.append(object_pose(model, data, "box")[0])
    assert distances[0] == pytest.approx(slide(mass=0.3)[0], rel=1e-9)
    assert distances[1] < 0.5 * distances[0]


def test_update_refuses_a_different_layout_and_bad_values():
    scene = grid_scene(3)
    model, info = build_scene(scene)
    data = mujoco.MjData(model)
    before = model_numbers(model)
    with pytest.raises(SceneError, match="cannot change the layout"):
        update_scene(model, data, grid_scene(4))
    bigger = SceneDescription(objects=[
        SceneObject(o.id, o.estimate, o.pos_m, o.yaw_rad, size_m=(*o.size_m[:2], 0.2))
        for o in scene.objects])
    with pytest.raises(SceneError, match="different size"):
        update_scene(model, data, bigger)
    with pytest.raises(SceneError, match="outside the valid range"):
        update_scene(model, data, scene, overrides={"obj_2": {"mass": -1.0}})
    # A refused set of numbers leaves the model untouched, even when the bad
    # value comes after good ones.
    bad = {"obj_0": {**info["params"]["obj_0"], "mass": 3.0},
           "obj_2": {**info["params"]["obj_2"], "friction": 0.0}}
    with pytest.raises(SceneError, match="outside the valid range"):
        apply_params(model, data, bad)
    after = model_numbers(model)
    assert all(np.array_equal(before[k], after[k]) for k in before)


# --- example files & the demo ----------------------------------------------

EXAMPLES = Path(demo.EXAMPLE_SCENE).parent


def test_example_scene_loads_and_builds():
    scene = load_scene(demo.EXAMPLE_SCENE)
    assert scene.ids == ["mug", "book", "parcel"]
    # Its estimates are separate files in the shared estimate format.
    assert sorted(p.name for p in EXAMPLES.glob("*.json")) == [
        "book.json", "demo_scene.json", "mug.json", "parcel.json"]
    model, info = build_scene(scene)
    assert info["clipped"] == []
    assert model.body_mass[model.body("mug").id] == scene.object("mug").estimate.params["mass"].mean


def test_demo_runs_and_reports_every_object(capsys):
    demo.main(["--samples", "2", "--seed", "3"])
    out = capsys.readouterr().out
    for word in ("mug", "book", "parcel", "Built with the means", "Random draw 2 of 2",
                 "Spread over the draws"):
        assert word in out
    assert "nan" not in out.lower()
    # Same seed, same printout.
    demo.main(["--samples", "2", "--seed", "3"])
    assert capsys.readouterr().out == out


def test_demo_pushes_each_object_alone():
    # Regression for a wrong number in the first demo: all objects were pushed
    # in one run, a turning parcel clipped the book & the book's turn came out
    # with the wrong sign. Draw 4 of seed 0 is the case that showed it. Each
    # object's result must equal what it does in a scene with nothing else.
    scene = load_scene(demo.EXAMPLE_SCENE)
    model, _ = build_scene(scene)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(4):
        info = update_scene(model, data, scene, mode="sample", rng=rng)
    together = demo.rollout(model, data, scene, 3.0, 0.15)
    assert not any(outcome.startswith("bumped") for _, _, outcome in together.values())
    for obj in scene.objects:
        solo = SceneDescription(objects=[obj], table=scene.table)
        m, _ = build_scene(solo, overrides={obj.id: info["params"][obj.id]})
        alone = demo.rollout(m, mujoco.MjData(m), solo, 3.0, 0.15)[obj.id]
        assert together[obj.id][0] == pytest.approx(alone[0], abs=1e-6)
        assert together[obj.id][1] == pytest.approx(alone[1], abs=1e-4)
    # The book's center of mass is on the +y side in this draw: it turns left.
    assert info["params"]["book"]["com_y"] > 0 and together["book"][1] > 0.1


def test_demo_flags_a_run_where_objects_touch():
    # Two boxes in the same lane: the pushed one runs into the other.
    scene = SceneDescription(objects=[
        SceneObject("back", estimate(mass=0.3, friction=0.3), pos_m=(-0.2, 0.0)),
        SceneObject("front", estimate(mass=0.3, friction=0.3), pos_m=(0.0, 0.0)),
    ])
    model, _ = build_scene(scene)
    result = demo.rollout(model, mujoco.MjData(model), scene, 3.0, 0.15)
    assert result["back"][2] == "bumped into front"
    assert result["front"][2] == ""
