"""Photos + mesh + surface -> scene object (scenes/from_query.py, tracker item C17).

No network, API key or trained model: the pipeline is either a small stand-in
function or the real one over the fakes of test_search_pipeline.
Run with: uv run python -m pytest tests/test_scenes_from_query.py
"""

import mujoco
import numpy as np
import pytest

from estimates import ObjectEstimate, ParamEstimate
from physest import materials
from physest.geometry import MeshError, mass_properties
from physest.search import pipeline
from physest.search.cache import Cache
from physest.search.pipeline import PipelineTrace
from physest.search.types import ObjectQuery
from physest.surface import SurfaceCandidate, SurfaceError, SurfaceEstimate
from scenes import SceneDescription, SceneError, load_scene
from scenes import from_query
from scenes.builder import build_scene
from scenes.from_query import object_from_query
from tests.test_scenes_shape import SIZE, club_mesh, world_inertia, write_obj
from tests.test_search_pipeline import (DESCRIPTION, MAKER_ANSWER, MAKER_PAGE, MAKER_URL, OURS,
                                        FakeClient, fake_check, fake_complete, fake_fetch,
                                        no_revision, photo, search_response, text_response)

__all__ = ["photo"]    # a pytest fixture: imported so that tests here can ask for it

RUBBER = SurfaceEstimate(candidates=(SurfaceCandidate("rubber", "rubbery", 0.9),),
                         classes=(("rubbery", 0.9),), unknown=0.1, what_it_is="black rubber mat")
QUERY = ObjectQuery(id="club", image_paths=("club.jpg",))


class StandIn:
    """Answers like `run_pipeline`: a mass, a table friction & a default center."""

    def __init__(self, names=("abs",), mass=ParamEstimate(0.4, 0.1, "kg", "exact_match",
                                                         reference="https://acme.example/club")):
        self.names, self.mass, self.calls = names, mass, []

    def __call__(self, query, against=None, surface=None, **options):
        self.calls.append((query, against, surface, options))
        friction, _, _ = pipeline.friction_from_materials(self.names, against, surface)
        params = {"friction": friction, **pipeline.default_center_of_mass(query.dimensions_m)}
        if self.mass is not None:
            params["mass"] = self.mass
        trace = PipelineTrace(query=query, blocked_domains=())
        trace.fallback = "" if self.mass is not None else "search gave no mass (no page)"
        return ObjectEstimate(id=query.id, dimensions_m=query.dimensions_m, params=params), trace


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "club.obj"
    write_obj(path, *club_mesh())     # in millimeters
    return dict(mesh_path=path, mesh_scale=0.001)


def note_for(ready, name):
    return next(n for n in ready.notes if n.startswith(f"{name}:"))


# --- the whole way ------------------------------------------------------------

def test_from_photo_and_mesh_to_the_compiled_model(mesh):
    ready = object_from_query(QUERY, against="oak table", pipeline=StandIn(), **mesh)
    model, info = build_scene(SceneDescription(objects=[ready.object]), mode="median")
    data = mujoco.MjData(model)
    body, geom = model.body("club").id, model.geom("club").id

    mass = 0.4 / np.sqrt(1 + 0.25 ** 2)            # the lognormal's median
    assert model.body_mass[body] == pytest.approx(mass)
    exact = mass_properties(*club_mesh(), mass=mass, scale=0.001)
    assert model.body_ipos[body] == pytest.approx(exact.com_offset)
    assert abs(exact.com_offset[0]) > 0.02         # not the default, which is 0
    assert world_inertia(model, body) == pytest.approx(exact.inertia, abs=1e-12)
    assert abs(exact.inertia[0, 2]) > 1e-6         # the full tensor, not just its diagonal
    assert 2 * model.geom_size[geom] == pytest.approx(SIZE)

    table = materials.friction_lookup("abs", against="oak").estimate
    friction = table.mean / np.sqrt(1 + (table.std / table.mean) ** 2)
    assert friction < 0.3 and info["params"]["club"]["friction"] == pytest.approx(friction)
    # What the solver really uses: the slippery object's own value, although
    # the table's geom has MuJoCo's default friction of 1.
    for _ in range(20):
        mujoco.mj_step(model, data)
    assert model.geom("table").friction[0] == 1
    touching = [c for c in data.contact if set(c.geom) == {geom, model.geom("table").id}]
    assert touching and all(c.friction[0] == pytest.approx(friction) for c in touching)


def test_the_real_pipeline_over_fakes_gets_the_mesh_size_and_the_surface(tmp_path, photo):
    # A mesh as big as the kettle: with no measured size the pipeline can still
    # call the maker's page exact, because the mesh supplies the size.
    v, f = club_mesh()
    write_obj(tmp_path / "kettle.obj", v * np.array(OURS) / SIZE, f)
    ready = object_from_query(
        ObjectQuery(id="kettle", image_paths=(photo,)), surface=RUBBER,
        mesh_path=tmp_path / "kettle.obj", mesh_scale=0.001,
        cache=Cache(tmp_path / "cache"), fetch=fake_fetch({}),
        client=FakeClient([text_response(DESCRIPTION),
                           search_response([(MAKER_URL, "Acme Kettle KT-200")],
                                           [(MAKER_URL, MAKER_PAGE)]), search_response([])]),
        complete=fake_complete({MAKER_URL: MAKER_ANSWER}), check=fake_check(),
        revise=no_revision, estimator=False)
    p = ready.estimate.params
    assert p["mass"].source == "exact_match" and MAKER_URL in note_for(ready, "mass")
    assert p["com_x"].source == p["inertia_xz"].source == "geometry"
    assert p["friction"] == pipeline.friction_from_materials(["stainless steel"],
                                                             surface=RUBBER)[0]
    assert ready.object.size_m == pytest.approx(OURS)
    build_scene(SceneDescription(objects=[ready.object]), mode="median")


@pytest.mark.parametrize("against, passed_on", [
    ("wet wood", "wet wood"), ("wet wood table", "wet wood"), ("damp wood floor", "wet wood"),
    ("wood table", "wood")])
def test_a_stated_wet_surface_stays_wet(against, passed_on):
    stand_in = StandIn(names=("pvc",))
    ready = object_from_query(ObjectQuery("club", (), SIZE), against=against, pipeline=stand_in)
    assert stand_in.calls[0][1] == passed_on
    condition = "wet" if passed_on.startswith("wet") else "dry"
    want = materials.friction_lookup("pvc", against="wood", condition=condition)
    assert want.match == "pair" and ready.estimate.params["friction"] == want.estimate
    assert any(f"support surface: {passed_on}, as stated" in n for n in ready.notes)


def test_a_stated_wet_surface_the_table_lacks_is_wet_and_unknown():
    ready = object_from_query(ObjectQuery("club", (), SIZE), against="wet lino",
                              pipeline=StandIn(names=("glass",)))
    assert any("unknown & wet" in n for n in ready.notes)
    assert "WET CONTACT" in ready.estimate.params["friction"].note


# --- size ---------------------------------------------------------------------

def test_a_measured_size_wins_and_the_mesh_follows_it(mesh):
    measured = (0.168, 0.06, 0.04)       # 5% longer than the scan
    stand_in = StandIn()
    ready = object_from_query(ObjectQuery("club", (), measured), pipeline=stand_in, **mesh)
    assert ready.object.size_m == measured and stand_in.calls[0][0].dimensions_m == measured
    plain = mass_properties(*club_mesh(), scale=0.001)
    assert ready.estimate.params["com_x"].mean == pytest.approx(1.05 * plain.com_offset[0])
    assert "stretched" in ready.notes[0]


@pytest.mark.parametrize("query, change, error, match", [
    (ObjectQuery("club", (), (0.06, 0.16, 0.04)), {}, SceneError, "x, y, z order"),
    (ObjectQuery("club", (), SIZE), {"mesh_scale": 1.0}, SceneError, "scale"),
    (QUERY, {"mesh_path": None}, SceneError, "no size"),
    (ObjectQuery("my club", ()), {}, SceneError, "object id"),
    (QUERY, {"mesh_path": "club.step"}, MeshError, "unsupported"),
])
def test_bad_input_is_refused_before_the_pipeline_is_paid_for(mesh, query, change, error, match):
    stand_in = StandIn()
    with pytest.raises(error, match=match):
        object_from_query(query, pipeline=stand_in, detect_surface=True, **{**mesh, **change})
    assert stand_in.calls == []


def test_without_a_mesh_the_defaults_stay():
    ready = object_from_query(ObjectQuery("club", (), SIZE), pipeline=StandIn(), pos_m=(0.1, 0.2))
    assert ready.shape is None and ready.object.pos_m == (0.1, 0.2)
    assert set(ready.estimate.params) == {"mass", "friction", "com_x", "com_y"}
    assert "source default" in note_for(ready, "com_x")
    assert "uniform box" in note_for(ready, "inertia")


def test_no_mass_is_an_error_that_says_why(mesh):
    with pytest.raises(SceneError, match="search gave no mass"):
        object_from_query(QUERY, pipeline=StandIn(mass=None), **mesh)


# --- support surface ------------------------------------------------------------

def test_stated_beats_recognised_beats_detected(mesh, monkeypatch):
    asked = []

    def identify(paths, cache=None, client=None):
        asked.append((paths, cache, client))
        return RUBBER

    monkeypatch.setattr(from_query, "identify_surface", identify)

    def handed_on(**kwargs):
        stand_in = StandIn()
        ready = object_from_query(QUERY, pipeline=stand_in, **mesh, **kwargs)
        return stand_in.calls[0][1:3], note_for(ready, "support surface")

    assert handed_on()[0] == (None, None)
    given, note = handed_on(against="oak table", surface=RUBBER, detect_surface=True)
    assert given == ("oak", None) and "as stated" in note
    given, note = handed_on(against="moon dust")
    assert given == ("moon dust", None) and "not in the material table" in note
    given, note = handed_on(surface=RUBBER, detect_surface=True)
    assert given == (None, RUBBER) and "passed in" in note
    assert asked == []                                   # none of these paid for a call
    given, note = handed_on(detect_surface=True, cache="the cache", client="the client")
    assert given == (None, RUBBER) and "black rubber mat" in note
    assert asked == [(("club.jpg",), "the cache", "the client")]


def test_a_failed_detection_leaves_the_surface_unknown(mesh, monkeypatch):
    def identify(paths, cache=None, client=None):
        raise SurfaceError("cut off")

    monkeypatch.setattr(from_query, "identify_surface", identify)
    ready = object_from_query(QUERY, pipeline=StandIn(), detect_surface=True, **mesh)
    assert ready.surface is None and "cut off" in note_for(ready, "support surface")


def test_a_surface_alone_does_not_set_the_friction(mesh):
    ready = object_from_query(QUERY, pipeline=StandIn(names=()), surface=RUBBER, **mesh)
    friction = ready.estimate.params["friction"]
    assert friction.source == "default" and friction.mean == materials.default_friction().mean


# --- command line ---------------------------------------------------------------

def test_command_line_writes_a_scene_that_loads(mesh, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(from_query, "run_pipeline", StandIn())
    out = tmp_path / "new" / "scene.json"
    from_query.main(["--image", "club.jpg", "--mesh", str(mesh["mesh_path"]), "--mesh-scale",
                     "0.001", "--against", "oak", "--scene-out", str(out),
                     "--cache-dir", str(tmp_path / "cache")])
    text = capsys.readouterr().out
    assert "source exact_match; https://acme.example/club" in text and "Built in MuJoCo" in text
    assert load_scene(out).objects[0].estimate.params["inertia_xz"].units == "kg*m^2"
    with pytest.raises(SystemExit, match="no size"):
        from_query.main(["--image", "club.jpg", "--cache-dir", str(tmp_path / "cache")])
