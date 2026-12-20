"""Demo of the scene builder: uv run python -m scenes.demo

Loads a 3-object scene whose physics comes from example estimate files, builds
it in MuJoCo, & pushes every object with the same force to show what the
numbers do. No viewer window: everything is printed.

It prints three things:
    1. each object's estimate (mean +- std & where it came from)
    2. a rollout with every parameter at its mean
    3. the same rollout for several random draws from the estimates. Objects
       whose estimates are unsure behave differently from draw to draw; that
       spread is the randomisation a policy would be trained over.

The example estimates in scenes/examples/ are made-up numbers, not lookups.
"""

import argparse
import os

import mujoco
import numpy as np

from envs.push_box import PARAM_NAMES
from scenes import load_scene
from scenes.builder import build_scene, update_scene
from scenes.rollout import object_pose, push, step_for

EXAMPLE_SCENE = os.path.join(os.path.dirname(__file__), "examples", "demo_scene.json")


def touching(model, data, object_id):
    """Ids of the other objects this one is in contact with right now."""
    geom = model.geom(object_id).id
    ignore = {model.geom("table").id, model.geom("floor").id}
    others = set()
    for c in data.contact:
        pair = {int(c.geom1), int(c.geom2)}
        if geom in pair and not pair & ignore:
            others |= {model.geom(g).name for g in pair - {geom}}
    return others


def rollout(model, data, scene, force, push_seconds):
    """Push every object along +x with the same force & see where it ends up.

    Returns {object id: (distance moved in m, turn in degrees, what happened)},
    where what happened is "" (still flat on the table), "tipped over",
    "fell off the table" or "bumped into <other object>".

    Each object gets its own run from a fresh reset, & a run in which it
    touched a neighbour is flagged. An earlier version pushed all objects in
    one run & assumed their lanes kept them apart; a parcel that swung round
    clipped the book next to it & the book's small turn came out with the
    wrong sign. Never read a number off a run where objects touched.
    """
    steps = round(2.0 / model.opt.timestep)
    result = {}
    for obj in scene.objects:
        mujoco.mj_resetData(model, data)
        step_for(model, data, 0.2)  # let everything settle on the table
        start = object_pose(model, data, obj.id)
        bumped = set()
        # Push in short slices so contacts are looked at along the way.
        for _ in range(round(push_seconds / model.opt.timestep)):
            push(model, data, obj.id, (force, 0.0), model.opt.timestep)
            bumped |= touching(model, data, obj.id)
        for _ in range(steps):
            mujoco.mj_step(model, data)
            bumped |= touching(model, data, obj.id)
        end = object_pose(model, data, obj.id)
        moved = float(np.linalg.norm(end[:2] - start[:2]))
        turn = float(np.degrees(end[3] - start[3]))
        # Flat on the table = its center is still at half its height. Below
        # the table top it has gone over the edge; otherwise it lies on a side.
        if bumped:
            outcome = "bumped into " + " & ".join(sorted(bumped))
        elif abs(end[2] - obj.size_m[2] / 2) < 2e-3:
            outcome = ""
        elif end[2] < 0:
            outcome = "fell off the table"
        else:
            outcome = "tipped over"
        result[obj.id] = (moved, turn, outcome)
    return result


def print_estimates(scene):
    print("Estimates (mean +- std, source)")
    for obj in scene.objects:
        size = " x ".join(f"{100 * s:g}" for s in obj.size_m)
        print(f"  {obj.id}: {obj.estimate.label}; box {size} cm at "
              f"({obj.pos_m[0]:+.2f}, {obj.pos_m[1]:+.2f}) m")
        for name in PARAM_NAMES:
            p = obj.estimate.params[name]
            print(f"      {name:<9}{p.mean:8.3f} +- {p.std:<6.3f} {p.units:<14} {p.source}")


def print_rollout(label, scene, info, result):
    """One line per object: the numbers it was built with & what the push did."""
    print(label)
    for obj in scene.objects:
        p = info["params"][obj.id]
        moved, turn, outcome = result[obj.id]
        built = (f"  {obj.id:<8} mass {p['mass']:6.3f} kg  friction {p['friction']:5.2f}  "
                 f"com ({100 * p['com_x']:+5.1f}, {100 * p['com_y']:+5.1f}) cm   ->  ")
        print(built + (outcome or f"moved {100 * moved:5.1f} cm, turned {turn:+6.1f} deg"))
    for c in info["clipped"]:
        print(f"  clipped: {c['object']} {c['param']} {c['requested']:.4g} -> {c['used']:.4g}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build an example scene & push its objects.")
    parser.add_argument("--scene", default=EXAMPLE_SCENE, help="scene JSON file")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random draws")
    parser.add_argument("--samples", type=int, default=5, help="number of random draws")
    parser.add_argument("--force", type=float, default=3.0, help="push force in newtons")
    parser.add_argument("--push-seconds", type=float, default=0.15, help="push duration")
    args = parser.parse_args(argv)

    scene = load_scene(args.scene)
    print(f"Scene: {args.scene}")
    print(f"Table {scene.table.size_m[0]:g} x {scene.table.size_m[1]:g} m, "
          f"{len(scene.objects)} objects\n")
    print_estimates(scene)

    # Build once with every parameter at its mean.
    model, info = build_scene(scene, mode="mean")
    data = mujoco.MjData(model)
    push_text = f"push of {args.force:g} N for {args.push_seconds:g} s at each box's center"
    print()
    print_rollout(f"Built with the means; {push_text}", scene, info,
                  rollout(model, data, scene, args.force, args.push_seconds))

    # Re-randomise the SAME model in place: no rebuild between draws.
    rng = np.random.default_rng(args.seed)
    moved = {obj.id: [] for obj in scene.objects}  # distances of the draws that stayed flat
    for i in range(args.samples):
        info = update_scene(model, data, scene, mode="sample", rng=rng)
        result = rollout(model, data, scene, args.force, args.push_seconds)
        print()
        print_rollout(f"Random draw {i + 1} of {args.samples} (seed {args.seed})",
                      scene, info, result)
        for obj in scene.objects:
            if not result[obj.id][2]:
                moved[obj.id].append(result[obj.id][0])

    if args.samples:
        print("\nSpread over the draws (distance moved): wide where the estimate is unsure")
        for obj in scene.objects:
            d = 100 * np.array(moved[obj.id])
            other = args.samples - len(d)
            spread = f"{d.min():5.1f} to {d.max():5.1f} cm" if len(d) else "never stayed flat"
            print(f"  {obj.id:<8} {spread}" + (f"  ({other} tipped, fell or bumped)" if other else ""))


if __name__ == "__main__":
    main()
