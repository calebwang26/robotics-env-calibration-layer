"""Photos + optional scan mesh + optional support surface -> a scene-ready object
(tracker item C17).

The one front door that joins pieces built separately:

    mass          the search pipeline (search fused with the photo guess)
    friction      the material table, asked through the pipeline about the
                  surface the object rests on, when that is given or detected
    size          the query's measured size, else the mesh's bounding box
    center of     the mesh, uniform density assumed (`physest.geometry`);
    mass, inertia without a mesh, the usual defaults (centered, uniform box)

Nothing is estimated here: every number comes from one of those, & `notes`
says which. The result holds a `SceneObject` for `scenes.builder.build_scene`:

    ready = object_from_query(query, mesh_path="mug.glb", against="oak")
    model, info = build_scene(SceneDescription(objects=[ready.object]), mode="median")

No support geom is added. The builder's table & floor stand for the surface,
& its contact pairs hold exactly the object's friction against them.

Command line (costs what a pipeline run costs; reruns are cached):

    uv run --env-file .env python -m scenes.from_query --image mug.jpg \\
        --mesh mug.glb --against oak --scene-out data/mug_scene.json
"""

import argparse
import os
from dataclasses import dataclass, replace

import numpy as np

from estimates.format import ObjectEstimate
from physest.geometry import (GeometryError, MassProperties, MeshError, mass_properties,
                              read_mesh)
from physest.materials import says_wet
from physest.search.cache import DEFAULT_CACHE_DIR, Cache, CacheMiss
from physest.search.pipeline import PipelineTrace, resolve_material, run_pipeline
from physest.search.search import AMAZON_DOMAINS
from physest.search.types import ObjectQuery
from physest.surface import SurfaceError, SurfaceEstimate, identify_surface
from scenes.description import SceneDescription, SceneError, SceneObject, save_scene
from scenes.shape import estimate_with_shape

# A measured size & a mesh of one object may differ by this much on an axis
# (tape measure against scan). More means the wrong units, up axis or axis
# order, & the center of mass & inertia would be quietly wrong. A round number.
MAX_SIZE_MISMATCH = 0.10


@dataclass(frozen=True)
class SceneReadyObject:
    """What `object_from_query` returns."""

    object: SceneObject               # goes into a SceneDescription; holds the estimate
    trace: PipelineTrace              # the pipeline's own record of the run (written before
                                      # the mesh was added, so it calls the center a default)
    surface: SurfaceEstimate | None   # the recognised surface handed to the pipeline, if any
    shape: MassProperties | None      # the mesh's mass properties for 1 kg, if there was a mesh
    notes: tuple[str, ...]            # one line per number: where it came from

    @property
    def estimate(self) -> ObjectEstimate:
        return self.object.estimate


def _text(dims):
    return " x ".join(f"{100 * d:.1f}" for d in dims) + " cm"


def _shape_from_mesh(path, scale, up, measured):
    """(MassProperties for 1 kg, note about the size). The mesh is stretched to
    the measured size when there is one, so box, center of mass & inertia agree."""
    vertices, faces = read_mesh(path, up=up)
    props = mass_properties(vertices, faces, mass=1.0, scale=scale)
    size = np.asarray(props.bbox_size, dtype=float)
    if size.min() <= 0:
        raise SceneError(f"mesh {path} is flat ({_text(size)}); it cannot give a shape")
    if measured is None:
        return props, f"size: bounding box of the mesh, {_text(size)}"
    stretch = np.asarray(measured, dtype=float) / size
    if np.abs(stretch - 1).max() > MAX_SIZE_MISMATCH:
        raise SceneError(
            f"the measured size ({_text(measured)}) & the mesh ({_text(size)}) differ by more "
            f"than {MAX_SIZE_MISMATCH:.0%} on an axis; check the mesh's scale & up axis, & that "
            f"the size is given in the mesh's x, y, z order")
    if not np.allclose(stretch, 1, rtol=0, atol=1e-9):
        props = mass_properties(vertices * stretch, faces, mass=1.0, scale=scale)
    return props, (f"size: the query's measured size, {_text(measured)}; the mesh "
                   f"({_text(size)}) was stretched to it")


def _surface_for_friction(query, against, surface, detect, options):
    """(against, surface, note) to hand to the pipeline. Stated beats recognised
    beats detected, & no vision call is made when the answer is already there."""
    if against is not None:
        row = resolve_material(against)    # "oak table" -> oak
        wet = "wet " if says_wet(against) else ""    # "wet oak table" -> wet oak
        if row is None:
            return against, None, (f"support surface: {against!r} as stated, but it is not in "
                                   f"the material table, so friction treats it as unknown"
                                   + (" & wet" if wet else ""))
        return wet + row.name, None, f"support surface: {wet}{row.name}, as stated ({against!r})"
    if surface is None and detect:
        try:
            surface = identify_surface(query.image_paths, cache=options.get("cache"),
                                       client=options.get("client"))
        except SurfaceError as e:
            return None, None, f"support surface: unknown (detection failed: {e})"
        how = "detected in the photo"
    else:
        how = "recognised earlier & passed in"
    if surface is None:
        return None, None, "support surface: unknown (none given, detection not asked for)"
    best = f"most likely {surface.best.material}" if surface.best else "no material named"
    return None, surface, (f"support surface: {how}: {surface.what_it_is or 'no description'}; "
                           f"{best}; confidence it is known {surface.known:.2f}")


def _param_note(name, p):
    text = f"{name}: {p.mean:.4g} +- {p.std:.2g} {p.units}, source {p.source}"
    return text + "".join(f"; {extra}" for extra in (p.reference, p.note) if extra)


def object_from_query(query: ObjectQuery, mesh_path=None, mesh_scale=1.0, mesh_up=None,
                      against=None, surface=None, detect_surface=False, object_id=None,
                      pos_m=(0.0, 0.0), yaw_rad=0.0, pipeline=None,
                      **pipeline_options) -> SceneReadyObject:
    """Run the pipeline on one object & return it ready for `build_scene`.

    query           photos & the measured size, if known, in the mesh's x, y, z
                    order. Without a size the mesh's is used, & the pipeline
                    is given it too (it needs a size to call a page exact)
    mesh_path       optional scan: .obj, .ply, .stl or .glb
    mesh_scale      file units -> meters (0.001 for millimeters)
    mesh_up         the file's upward axis; None = its format's convention
    against         what the object rests on, stated in words ("oak")
    surface         or: a `SurfaceEstimate` from `identify_surface`
    detect_surface  or: True asks `identify_surface` now (one small paid vision
                    call). Skipped when either of the two above is given
    object_id       name in the scene; None = the query's id
    pipeline        a stand-in for `run_pipeline`, for tests
    pipeline_options  passed on to `run_pipeline` (cache, client, vision, ...)

    Everything that can be refused (mesh, sizes, id) is checked before the
    pipeline runs, since that may cost money. Raises SceneError when the
    pipeline ends without a mass: a made-up one would decide the whole result.
    """
    shape = None
    if mesh_path is not None:
        shape, size_note = _shape_from_mesh(mesh_path, mesh_scale, mesh_up, query.dimensions_m)
        if query.dimensions_m is None:
            query = replace(query, dimensions_m=tuple(float(v) for v in shape.bbox_size))
    elif query.dimensions_m is not None:
        size_note = f"size: the query's measured size, {_text(query.dimensions_m)}"
    else:
        raise SceneError(f"object {query.id!r} has no size: give dimensions_m or a mesh")
    # Built now with an empty estimate only to check the id, place & size.
    placed = SceneObject(query.id if object_id is None else object_id,
                         ObjectEstimate(id=query.id), pos_m=pos_m, yaw_rad=yaw_rad,
                         size_m=query.dimensions_m)

    against, surface, surface_note = _surface_for_friction(
        query, against, surface, detect_surface, pipeline_options)
    estimate, trace = (pipeline or run_pipeline)(query, against=against, surface=surface,
                                                 **pipeline_options)
    if "mass" not in estimate.params:
        raise SceneError(f"object {query.id!r}: the pipeline found no mass "
                         f"({trace.fallback or 'the photo estimate was off'})")
    if shape is not None:
        estimate = estimate_with_shape(estimate, shape)
    notes = [size_note, surface_note,
             *(_param_note(name, p) for name, p in estimate.params.items())]
    if shape is None:
        notes.append("inertia: none estimated (no mesh); the builder uses a uniform box")
    return SceneReadyObject(object=replace(placed, estimate=estimate), trace=trace,
                            surface=surface, shape=shape, notes=tuple(notes))


def main(argv=None):
    # Imported here so that using the function above never loads MuJoCo.
    from scenes.builder import build_scene

    ap = argparse.ArgumentParser(description="Photo(s) & an optional scan -> a MuJoCo scene "
                                             "object, with where each number came from.")
    ap.add_argument("--image", nargs="+", required=True, metavar="PATH")
    ap.add_argument("--dims", nargs=3, type=float, metavar=("X", "Y", "Z"),
                    help="measured size in metres; may be left out when --mesh is given")
    ap.add_argument("--mesh", metavar="PATH", help="scan of the object: .obj, .ply, .stl or .glb")
    ap.add_argument("--mesh-scale", type=float, default=1.0,
                    help="file units to metres (0.001 for millimetres)")
    ap.add_argument("--mesh-up", choices=("x", "y", "z"), help="the file's upward axis")
    ap.add_argument("--against", metavar="MATERIAL", help="what the object rests on, e.g. oak")
    ap.add_argument("--detect-surface", action="store_true",
                    help="recognise the support surface from the photo (one small paid call)")
    ap.add_argument("--id", help="name of the object (default: first file name)")
    ap.add_argument("--scene-out", metavar="PATH", help="write the scene as JSON here")
    ap.add_argument("--block-amazon", action="store_true", help="exclude every Amazon site")
    ap.add_argument("--no-vision", action="store_true",
                    help="photo guess from the trained estimator alone, no vision-model call")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--offline", action="store_true",
                    help="never call the API or the web; fail if something isn't saved")
    a = ap.parse_args(argv)

    query = ObjectQuery(id=a.id or os.path.splitext(os.path.basename(a.image[0]))[0],
                        image_paths=tuple(a.image),
                        dimensions_m=tuple(a.dims) if a.dims else None)
    try:
        ready = object_from_query(
            query, mesh_path=a.mesh, mesh_scale=a.mesh_scale, mesh_up=a.mesh_up,
            against=a.against, detect_surface=a.detect_surface,
            cache=Cache(a.cache_dir, offline=a.offline),
            blocked_domains=AMAZON_DOMAINS if a.block_amazon else (),
            vision=False if a.no_vision or a.offline else None)
    except (SceneError, MeshError, GeometryError, CacheMiss) as e:
        raise SystemExit(str(e))
    print("Where each number came from")
    for note in ready.notes:
        print(f"  {note}")
    for flag in ready.trace.flags:
        print(f"  flag: {flag}")

    scene = SceneDescription(objects=[ready.object])
    _, info = build_scene(scene, mode="median")
    print("\nBuilt in MuJoCo (median of each estimate)")
    for name, value in info["params"][ready.object.id].items():
        print(f"  {name:<11}{value:.4g}")
    for c in info["clipped"]:
        print(f"  clipped: {c['param']} {c['requested']:.4g} -> {c['used']:.4g}")
    if a.scene_out:
        os.makedirs(os.path.dirname(a.scene_out) or ".", exist_ok=True)
        save_scene(scene, a.scene_out)
        print(f"\nscene written to {a.scene_out}")
    return ready


if __name__ == "__main__":
    main()
