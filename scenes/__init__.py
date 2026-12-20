"""Scene builder (tracker item C2). See scenes/README.md.

`description` holds the plain-Python scene description & its JSON format (no
MuJoCo needed to import it). `builder` turns a description into a MuJoCo
model. They are separate modules so a script can read & write scene files
without loading a simulator.
"""

from scenes.description import (
    SCENE_VERSION,
    SceneDescription,
    SceneError,
    SceneObject,
    TableSpec,
    load_scene,
    save_scene,
    scene_from_dict,
    scene_to_dict,
)

__all__ = [
    "SCENE_VERSION", "SceneDescription", "SceneError", "SceneObject", "TableSpec",
    "load_scene", "save_scene", "scene_from_dict", "scene_to_dict",
]
