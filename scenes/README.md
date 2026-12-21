# Scene builder (tracker item C2)

Turns a list of object estimates into a MuJoCo scene: a table with boxes on it, where each box gets its mass, friction & center of mass from an `ObjectEstimate` (see `estimates/README.md`).

The layout (what is where) is kept apart from the physics numbers, so the same layout can be built with different numbers & differ in nothing else. That is what the payoff experiment (C3) needs: one scene, built with true, estimated & default physics.

## Using it

```python
import mujoco
from estimates import load
from scenes import SceneDescription, SceneObject, TableSpec, save_scene, load_scene
from scenes.builder import build_scene

scene = SceneDescription(
    table=TableSpec(size_m=(1.2, 0.8)),
    objects=[
        # size_m is left out here, so the estimate's dimensions_m is used
        SceneObject("mug", load("mug_01.json"), pos_m=(0.1, 0.0)),
        SceneObject("book", load("book_07.json"), pos_m=(-0.2, 0.1), yaw_rad=0.5,
                    size_m=(0.21, 0.15, 0.03)),
    ],
)

model, info = build_scene(scene, mode="median")            # every estimate's best guess (recommended)
model, info = build_scene(scene, mode="sample", rng=0)     # one random draw, as wide as the stds
model, info = build_scene(scene, overrides={               # hand-given (e.g. true) values
    "mug": {"mass": 0.31, "friction": 0.52, "com_x": 0.0, "com_y": 0.004}})

data = mujoco.MjData(model)        # the simulation state
info["params"]["mug"]              # the numbers actually built: friction, mass, com_x, com_y
info["clipped"]                    # values that had to be moved into a valid range
info["defaulted"]                  # center-of-mass values the estimate lacked, filled with the default
info["objects"]["mug"]["qpos_adr"] # where the mug's position starts in data.qpos
```

- `mode="median"` is the one to use for a single best guess: the value as likely to be too high as too low. Mass & friction are read as lognormals (a bell curve on a log scale), because they cannot be negative & are often known only to a factor. For a small std it equals the mean; for a mass known only to a factor of about 4 it does not (median 385 g, mean 967 g).
- `mode="mean"` uses each estimate's mean. It is still the default, so nothing built before `"median"` existed changes, but it builds a widely uncertain mass far too heavy.
- `mode="sample"` draws every parameter at random with the estimate's mean & std: mass & friction from a lognormal, the rest from a Gaussian. (Until C14 all were Gaussian: 34% of the draws for the mass above were clipped to exactly 1 g. `choose_params(..., draw="gaussian")` still does that, to reproduce published payoff rows.) This is domain randomisation whose width comes from the estimates themselves: a mass read off a product page barely moves, a guessed friction moves a lot. `rng` is a seed or a numpy `Generator`; the same seed gives the same scene.
- `overrides` replaces any subset of objects & parameters, in any mode. The rest follow `mode`.

`choose_params(scene, mode, rng, overrides)` returns just the numbers, without building anything.

## Trying it

```
uv run python -m scenes.demo
```

builds the 3-object example scene in `scenes/examples/` (a mug, a book & a parcel, with made-up estimates), prints each object's estimate, pushes every object with the same force (each in its own run, so they cannot disturb each other; a run where two objects touch is flagged) & prints how far each moved & turned: first with every parameter at its mean, then for five random draws. No viewer window opens. `--seed`, `--samples`, `--force`, `--push-seconds` & `--scene some.json` change the run.

## Re-randomising between episodes

`update_scene` gives a model that is already built new numbers, in place:

```python
rng = np.random.default_rng(0)
model, info = build_scene(scene, mode="sample", rng=rng)
data = mujoco.MjData(model)
for episode in range(1000):
    info = update_scene(model, data, scene, mode="sample", rng=rng)
    mujoco.mj_resetData(model, data)
    ...  # run the episode
```

It takes the same `mode`, `rng` & `overrides` as `build_scene`, returns the same `info`, & leaves the model bit-for-bit equal to a fresh build with the same arguments (tested). It skips writing & compiling XML, & it keeps the same `model` & `data` objects alive, so anything holding on to them stays valid. Measured on an M1 Pro: 0.05 ms against 0.6 ms for a rebuild with 1 object, 0.4 ms against 1.1 ms with 10. Both are small next to an episode of simulation, so use whichever reads better.

Only the numbers can change this way, never the layout: `update_scene` refuses a description whose objects or sizes differ from the model's. It keeps the positions, velocities & time in `data`, so it is safe in the middle of a simulation; call `mj_resetData` yourself to start a fresh episode.

`apply_params(model, data, params)` is the lower-level call underneath both: it writes a `{object id: {friction, mass, com_x, com_y}}` dict into the model & refuses invalid values without changing anything.

## Objects with a real shape (tracker item B23)

A box-shaped guess is a poor one for a mug or a hammer. When a scan mesh of the object exists, `scenes.shape.object_from_mesh` works out the center of mass & the rotational inertia (how hard the object is to spin about each axis) from the mesh, assuming uniform density:

```python
from scenes.shape import object_from_mesh

mug, props = object_from_mesh("mug", load("mug_01.json"), "mug_scan.obj",
                              scale=0.001,             # the mesh is in millimeters
                              pos_m=(0.1, 0.0))
props.method, props.note     # how the mesh was integrated (exact, or a voxel fill & why)
scene = SceneDescription(objects=[mug])
```

It returns an ordinary `SceneObject`. The difference is in its estimate, which now also holds `com_z` & `inertia_xx`, `inertia_yy`, `inertia_zz` (plus `inertia_xy`, `inertia_xz`, `inertia_yz` when they are not zero), with stds measured on real objects (see `physest/geometry/README.md`), & `com_x`, `com_y` from the shape unless the estimate already had better ones (anything but a default). Saved & loaded scene files keep these values, so the mesh is only needed once. An estimate that already carries the values (precomputed elsewhere) works the same way without any mesh.

What the builder does with them:

- **Center of mass** sits at (`com_x`, `com_y`, `com_z`) from the box's center.
- **Inertia** is taken from the estimate instead of the uniform-box formula. Inertia is mass times a shape factor, so the builder keeps the estimate's inertia / mass ratio & applies it to whatever mass it chose: a sampled or overridden mass carries its inertia along. In `mode="sample"` the ratio also gets one random factor, shared by the whole tensor, as wide as the uniform-density doubt.
- **Overrides** may give `com_z` & the three inertia values (all three or none) directly; they are used as given. Off-diagonal terms may be added to those three; left out, they are zero.
- **Collision is still the bounding box.** The object collides, rests & slides as a box the size of the mesh's bounding box. Only the mass distribution follows the real shape. A convex-hull or mesh collision shape is not built yet.
- **Off-diagonal inertia.** A rod lying diagonally in its mesh has natural spin axes that are not x & y. The estimate then carries `inertia_xy`, `inertia_xz` & `inertia_yz`, & the builder gives MuJoCo the natural axes & the inertia about each. An estimate without them is built as before.
- **Which way is up.** The object stands on the table the way the mesh stands on its upward axis: y for `.glb` files (the glTF standard), z for the other formats. Pass `up="z"` (or `"x"`, `"y"`) for a file that breaks the convention.

Plain box objects are built exactly as before.

## From photos & a scan to a scene object (tracker item C17)

`scenes/from_query.py` joins the pieces: it runs the search pipeline on one object, adds what a scan knows & returns an object ready for `build_scene`.

```python
from physest.search.types import ObjectQuery
from scenes import SceneDescription
from scenes.builder import build_scene
from scenes.from_query import object_from_query

ready = object_from_query(ObjectQuery("mug", ("mug.jpg",)),   # no size: the mesh gives it
                          mesh_path="mug.glb", against="oak")
model, info = build_scene(SceneDescription(objects=[ready.object]), mode="median")
print("\n".join(ready.notes))      # one line per number: value, source, link, how it was made
```

or, from the command line:

```
uv run --env-file .env python -m scenes.from_query --image mug.jpg --mesh mug.glb --against oak --scene-out data/mug_scene.json
```

A run costs what a pipeline run costs (every call is cached, so a rerun is free; `--offline` never pays).

| Number | Comes from | Without it |
|---|---|---|
| mass | the pipeline: search fused with the photo guess | an error: a made-up mass would decide the whole result |
| friction | the material table, asked about the object's material against the support surface | the table's wide default |
| size | the query's measured size, else the mesh's bounding box | an error, before anything is paid for |
| center of mass, inertia | the mesh, uniform density assumed | centered with a wide std; a uniform box |

- **Measured size & mesh.** Give the size in the mesh's x, y, z order. If the two differ by up to 10% on each axis, the mesh is stretched to the measured size, so the box, center of mass & inertia agree. More than that is refused: it means wrong units, up axis or axis order.
- **Support surface.** State it (`against="oak"`), pass a `SurfaceEstimate` you already have (`surface=`), or ask for it to be recognised from the photo (`detect_surface=True`, one small paid vision call whose cost is in the ledger but not in the pipeline's own cost line). Stated beats recognised. By default nothing is detected.
- **Unknown object material.** A surface alone does not set friction: with no usable object material the answer is the table's wide default. Looking the surface up on its own (`surface_alone=True`) is there to try but is unproven: on the 18 measured pairs of B24 its mean error was a little smaller (0.173 against 0.196), but it was closer 8 times & farther 7, & on towels it was far too high.
- **No support geom is added.** The builder's table stands for the surface, & its contact pair holds the object's friction exactly. If you add a shelf or tray yourself, see "Friction against anything added later" below.

## Scene files

`save_scene(scene, "scene.json")` writes one self-contained file with every estimate embedded. `save_scene(scene, "scene.json", estimate_dir="estimates")` writes each estimate as its own file in the shared estimate format & references it. `load_scene` reads both. A hand-written file can point at files Part B produced:

```json
{
  "version": 1,
  "table": {"size_m": [1.2, 0.8]},
  "objects": [
    {"id": "mug", "pos_m": [0.1, 0.0], "yaw_rad": 0.0, "estimate_file": "mug_01.json"}
  ]
}
```

Each object has `id`, `pos_m` (x, y of its center on the table), `yaw_rad`, optional `size_m` (x, y, z edge lengths; the estimate's `dimensions_m` if left out), & exactly one of `estimate` (embedded) or `estimate_file` (a path relative to the scene file). Unknown fields are refused.

## What the builder assumes

- **Boxes only, for collision.** Every object collides as a box lying flat on the table. No cylinders, mesh collision, robot or camera yet. An object's mass distribution can follow a mesh; see "Objects with a real shape".
- **The table** is a flat slab whose top is at height 0, centered on the origin. A floor lies 0.75 m below it, so a box pushed past the edge falls off, lands & stops. The object's own friction value is used on the floor too.
- **No overlap.** Objects may touch but not overlap where they are placed; a description with two overlapping objects is refused with both ids. Only the starting layout is checked.
- **Inertia.** Mass, friction & a center-of-mass offset don't say how the mass is spread inside an object. The builder assumes the object turns about its center of mass like a uniform box of the same size & mass, then shifts that center sideways by (`com_x`, `com_y`) in the box's own frame. This is the same rule as `envs/push_box.py`, so numbers calibrated in Part A mean the same thing here. The center of mass stays at mid-height unless the estimate has a `com_z`, & the uniform-box inertia is used unless the estimate has all three inertia values.
- **Friction against the table** is exactly the estimate's `friction`, held by an explicit contact `<pair>` per object (`"<id>:table"`, & `"<id>:floor"` for the floor). A pair ignores the geoms' own contact settings, so change softness or contact dimension against the table on the pair.
- **Friction against anything added later** (a gripper, a robot, a shelf) follows MuJoCo's normal rule: the larger of the two geoms' values. A finger with friction 1.5 holds an object whose table friction is 0.14. Mind that MuJoCo's default geom friction is 1, so give an added shelf or tray a value of its own, or a pair.
- **The payoff worlds** (`payoff/env.py`) ask for the older route, `scene_xml(scene, table_friction="priority")`: no pairs, & priority 1 on the object's geom, which beats every other geom. They edit the geom directly & their published numbers depend on it. Do not use it for scenes with a gripper.
- **Friction between two objects** is the larger of their two values (the same rule). The estimates say nothing about object-on-object friction, so this is a stand-in.
- **Valid ranges.** Mass ≥ 1 g, friction ≥ 0.01, & the center of mass within 90% of the box's half-width on each axis. A mean or a random draw outside these is clipped to the edge & listed in `info["clipped"]`. An override outside them raises an error instead: an impossible hand-given number is a mistake, not noise.
- **Mass & friction are required**, from the estimate or from `overrides`; a missing one raises an error. A missing `com_x` or `com_y` instead gets the project's shared default (`physest.estimator.estimate.center_of_mass_default`): centered, with a wide std that is a fixed fraction of the box's side, so `mode="sample"` randomises over it. Every value filled in this way is listed in `info["defaulted"]`.
- **Solver settings** are those of `envs/push_box.py` (Euler, 5 ms step) with one difference: the "elliptic" friction cone. With MuJoCo's default cone a resting box sank into the table as friction grew (16 mm at friction 5); with the elliptic cone it does not.

A box whose center of mass sits near an edge, or whose friction is high, can tip over when pushed. That is real physics, not a bug.

## Bounce (tracker item B25)

`scenes/restitution.py` is a separate helper; **the builder does not use it yet**, so built scenes still have MuJoCo's default contact, which does not bounce.

MuJoCo has no restitution coefficient. A contact is a spring & a damper acting on the body's acceleration while the two shapes overlap, & the bounce follows from how strong the damper is next to the spring. The helper turns a wanted restitution `e` (rebound speed / impact speed) into those two numbers:

```python
from scenes.restitution import bounce_contact, drop_test

c = bounce_contact(0.5, timestep=0.002, impact_speed=1.4)   # e 0.5, for impacts near 1.4 m/s (a 10 cm drop)
c.attributes()     # {'solref': '-stiffness -damping', 'solimp': '0.95 0.95 0.001 0.5 2'}: put on a <pair>, or on the object's geom with priority 1
c.contact_time     # 0.02 s: the contact lasts 10 time steps
c.max_penetration(1.4)      # how deep the object sinks during the impact, metres
drop_test(c, drop_height=0.10, timestep=0.002)["e_height"]  # drop a ball in MuJoCo & measure it
```

How the mapping works:

1. `solimp` is set to a constant `d`, & `solref` to MuJoCo's direct format `(-stiffness, -damping)`. The contact rule then reduces to `r'' = -stiffness·r - damping·r' - (1 - d)·g` while the contact pushes. Mass is not in it: one setting gives the same bounce for any mass (measured: identical to 3 digits for 1 g, 100 g & 10 kg).
2. A contact can push but not pull, so the object leaves when the push reaches zero, before the spring is back to rest. The restitution of such a contact depends only on the damping ratio `zeta = damping / (2·sqrt(stiffness))`, by a known formula (Schwager & Pöschel 2007) that `damping_ratio_for(e)` inverts. The better-known half-cycle formula `exp(-pi·zeta / sqrt(1 - zeta²))` assumes the contact can pull & is wrong here: for a target of 0.10 it gives settings that bounce at 0.25.
3. The stiffness is then chosen so that the contact lasts a set number of time steps (10 by default).
4. A soft contact makes a dent, & climbing out of it against gravity costs speed. `impact_speed=` asks for slightly less damping so that the target is met at that speed.

Measured by dropping a 4 cm ball (`uv run --locked python -m scenes.restitution` prints all of it):

| Target e | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| achieved, 2 ms contact, 0.02 ms step, 30 cm drop, no speed correction | 0.085 | 0.190 | 0.291 | 0.494 | 0.696 | 0.899 |
| achieved, same contact at a 0.1 ms step | 0.078 | 0.182 | 0.284 | 0.490 | 0.695 | 0.899 |

At time steps a scene would actually use, with 10 steps per contact & the speed correction (mean error / worst error in e over 11 drop heights within 10% of the nominal one; dent = deepest overlap):

| Step | Drop | target 0.2 | target 0.5 | target 0.8 | dent |
|---|---|---|---|---|---|
| 0.5 ms | 2 cm | −0.03 / −0.06 | −0.02 / −0.04 | −0.01 / −0.02 | 1 mm |
| 0.5 ms | 30 cm | −0.01 / −0.05 | −0.00 / −0.04 | +0.00 / +0.02 | 3 mm |
| 2 ms | 2 cm | −0.02 / −0.06 | −0.01 / −0.04 | −0.00 / +0.03 | 3 mm |
| 2 ms | 30 cm | −0.02 / −0.05 | −0.01 / −0.04 | +0.00 / +0.02 | 10 to 15 mm |
| 5 ms (the builder's step) | 2 cm | −0.05 / −0.12 | −0.02 / −0.05 | −0.01 / +0.06 | 7 to 9 mm |
| 5 ms (the builder's step) | 30 cm | −0.03 / −0.06 | −0.02 / −0.04 | −0.01 / −0.02 | 27 to 36 mm |

Where it breaks:

- **Time step.** The contact has to last several steps. With 10 steps the achieved e is within about 0.06 of the target (it scatters by a few hundredths depending on where inside a step the impact lands); with 5 steps a 0.5 target gives 0.44, with 3 steps 0.40, with 2 steps 0.29. `bounce_contact` refuses under 2.
- **Penetration.** A contact that lasts 10 steps of 5 ms is 50 ms long, & a ball arriving at 2.4 m/s sinks 3 cm into the table during it. At the builder's 5 ms step the bounce *height* can be right while the picture is wrong. A dent of about 1 mm needs a step near 0.2 ms.
- **Low drops with a long contact.** Without the speed correction, a 0.2 target at a 5 ms step does not bounce at all from 30 cm (the dent is deeper than the rebound). The correction fixes one speed only; an object that arrives slower than planned still bounces less. Drops lower than the dent are noise.
- **Low targets.** Below about 0.1 the answer is a few hundredths low even when converged, for the same gravity reason; targets under 0.02 are refused. For "does not bounce" MuJoCo's default contact already does that: its dampratio 1 corresponds to e = 0.135 without gravity (measured 0.134), but its 20 ms time constant makes a dent that swallows the rebound.
- **Shape.** A box landing flat matches the ball (0.48 for a 0.5 target). A box tilted 20° & landing on an edge rebounds to 0.26: the hit turns falling speed into spin, as it would in life. A restitution value describes a square-on impact only.
- **Mixing.** Use an explicit `<pair>`, or put the settings on the object's geom with `priority="1"` (in a built scene use the pair `"<id>:table"`: it overrides the geom; both measured identical). With equal priorities against a default-contact floor, MuJoCo 4.2.0 kept the direct `solref` but averaged the `solimp` (0.925 to 0.95 instead of a constant); the bounce barely moved (0.492 for a 0.5 target) but that is one measured case, not a guarantee. Two objects that both carry bounce settings & the same priority get the larger stiffness & the larger damping of the two (per the MuJoCo documentation), which is neither object's own bounce; object-on-object bounce was not verified.
- **Not checked:** stacks & resting contacts under these settings (a softer, less damped contact may jitter), friction during the impact, spinning objects, object-on-object impacts, & the `implicit` / `RK4` integrators (Euler & `implicitfast` gave the same result).

## Tests

```
uv run python -m pytest tests/test_scenes.py
```

`tests/test_scenes_from_query.py` covers the front door with stand-ins for the pipeline & the API (no network, key or trained model). `tests/test_scenes.py` checks that the built mass, inertia, center of mass & contact friction are the requested ones, that the model equals one compiled with the numbers written straight into the XML, that a pushed box slides the textbook distance, that heavier boxes slide less, higher friction stops them sooner & an off-center mass makes them turn, that sampling is repeatable & has the estimates' spread, that scenes of 1, 3 & 10 boxes stay stable, that `update_scene` equals a rebuild, & that the demo runs.

`tests/test_scene_restitution.py` covers the bounce helper: the formula & its inverse, refused inputs, & drops in MuJoCo for targets 0.1 to 0.9, three masses, both ways of attaching the settings, a flat & a tilted box, & the two documented failures (too few steps per contact; the 5 ms step without the speed correction).
