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

model, info = build_scene(scene)                           # every estimate's best guess
model, info = build_scene(scene, mode="sample", rng=0)     # one random draw from mean ± std
model, info = build_scene(scene, overrides={               # hand-given (e.g. true) values
    "mug": {"mass": 0.31, "friction": 0.52, "com_x": 0.0, "com_y": 0.004}})

data = mujoco.MjData(model)        # the simulation state
info["params"]["mug"]              # the numbers actually built: friction, mass, com_x, com_y
info["clipped"]                    # values that had to be moved into a valid range
info["defaulted"]                  # center-of-mass values the estimate lacked, filled with the default
info["objects"]["mug"]["qpos_adr"] # where the mug's position starts in data.qpos
```

- `mode="mean"` uses each estimate's mean.
- `mode="sample"` draws every parameter from a Gaussian with the estimate's mean & std. This is domain randomisation whose width comes from the estimates themselves: a mass read off a product page barely moves, a guessed friction moves a lot. `rng` is a seed or a numpy `Generator`; the same seed gives the same scene.
- `overrides` replaces any subset of objects & parameters, in either mode. The rest follow `mode`.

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

- **Boxes only.** Every object is a box lying flat on the table. No cylinders, meshes, robot or camera yet.
- **The table** is a flat slab whose top is at height 0, centered on the origin. A floor lies 0.75 m below it, so a box pushed past the edge falls off, lands & stops. The object's own friction value is used on the floor too.
- **No overlap.** Objects may touch but not overlap where they are placed; a description with two overlapping objects is refused with both ids. Only the starting layout is checked.
- **Inertia.** Mass, friction & a center-of-mass offset don't say how the mass is spread inside an object. The builder assumes the object turns about its center of mass like a uniform box of the same size & mass, then shifts that center sideways by (`com_x`, `com_y`) in the box's own frame. This is the same rule as `envs/push_box.py`, so numbers calibrated in Part A mean the same thing here. The center of mass stays at mid-height (the format has no `com_z`).
- **Friction against the table** is exactly the estimate's `friction`. Each object's geom has priority 1 & the table priority 0; MuJoCo uses the higher-priority geom's friction.
- **Friction between two objects** is the larger of their two values (MuJoCo's rule for equal priority). The estimates say nothing about object-on-object friction, so this is a stand-in.
- **Valid ranges.** Mass ≥ 1 g, friction ≥ 0.01, & the center of mass within 90% of the box's half-width on each axis. A mean or a random draw outside these is clipped to the edge & listed in `info["clipped"]`. An override outside them raises an error instead: an impossible hand-given number is a mistake, not noise.
- **Mass & friction are required**, from the estimate or from `overrides`; a missing one raises an error. A missing `com_x` or `com_y` instead gets the project's shared default (`physest.estimator.estimate.center_of_mass_default`): centered, with a wide std that is a fixed fraction of the box's side, so `mode="sample"` randomises over it. Every value filled in this way is listed in `info["defaulted"]`.
- **Solver settings** are those of `envs/push_box.py` (Euler, 5 ms step) with one difference: the "elliptic" friction cone. With MuJoCo's default cone a resting box sank into the table as friction grew (16 mm at friction 5); with the elliptic cone it does not.

A box whose center of mass sits near an edge, or whose friction is high, can tip over when pushed. That is real physics, not a bug.

## Tests

```
uv run python -m pytest tests/test_scenes.py
```

They check that the built mass, inertia, center of mass & contact friction are the requested ones, that the model equals one compiled with the numbers written straight into the XML, that a pushed box slides the textbook distance, that heavier boxes slide less, higher friction stops them sooner & an off-center mass makes them turn, that sampling is repeatable & has the estimates' spread, that scenes of 1, 3 & 10 boxes stay stable, that `update_scene` equals a rebuild, & that the demo runs.
