"""Tests for the HILO & image2mass household loaders (tracker item B20).

No network & no real data: label tables, 3D models, zips & photos are all
made up inside the tests.
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from physest.datasets import hilo
from physest.datasets import image2mass_household as household

HILO_CSV = (
    "\ufeffID#,Description,Mass (g),UHR Vertices,UHR Faces,HR Vertices,HR Faces,Hi-Lo Class,Type,"
    "Aspect Ratio,\"Length (X, mm)\",\"Width (Y, mm)\",\"Height (Z, mm)\",Volume (mm³),"
    "Surface area (mm²),Density (gm/cm³)\n"
    "T001,Plastic Doll,166,1,1,1,1,Toy,F,>3:1,100,200,50,500000,1,0.3\n"
    "F310,campbell's soup 10.75oz (8pk),351,1,1,1,1,Food/Drink,F,1:1,70,120,76,376000,1,0.9\n"
    "M502,\"tumbler mug (small, blue)\",358,1,1,1,1,Mug,F,1:1,89,112,122,313000,1,1.1\n")


def write_hilo(tmp_path):
    (tmp_path / hilo.LABEL_FILE).write_text(HILO_CSV, encoding="utf-8")
    return str(tmp_path)


def test_hilo_load_converts_units_and_flags_rows(tmp_path):
    recs = hilo.load(write_hilo(tmp_path))
    assert [r.object_id for r in recs] == ["T001", "F310", "M502"]
    doll = recs[0]
    assert doll.values["mass"] == pytest.approx(0.166)
    assert (doll.values["size_x_m"], doll.values["size_y_m"], doll.values["size_z_m"]) == pytest.approx((0.1, 0.2, 0.05))
    assert doll.values["volume_m3"] == pytest.approx(5e-4)
    assert doll.values["density_kg_m3"] == pytest.approx(0.166 / 0.001)
    assert doll.is_measured("mass") and not doll.is_measured("density_kg_m3")
    assert doll.info["multipack"] == "False" and doll.info["ycb_lookalike"] == "False"
    assert recs[1].info["multipack"] == "True" and recs[1].info["ycb_lookalike"] == "True"   # soup can, 8pk
    assert recs[2].label == "tumbler mug (small, blue)" and recs[2].info["ycb_lookalike"] == "True"
    assert "white" in doll.info["appearance"]


def test_hilo_flags():
    assert hilo.is_multipack("soccer ball (4pk)") and hilo.is_multipack("(pack) Coca Cola Can")
    assert hilo.is_multipack("pickleball paddle (2)") and not hilo.is_multipack("travel mug 2 (handle)")
    assert hilo.is_ycb_lookalike("Rubik's Cube small") and not hilo.is_ycb_lookalike("Digital Caliper")


def test_hilo_rejects_bad_rows(tmp_path):
    (tmp_path / hilo.LABEL_FILE).write_text(HILO_CSV.replace(",166,", ",0,"), encoding="utf-8")
    with pytest.raises(ValueError, match="non-positive"):
        hilo.load(str(tmp_path))


def test_read_member_cuts_one_file_out_of_a_zip_with_one_request():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a/stored.txt", b"plain bytes", compress_type=zipfile.ZIP_STORED)
        z.writestr("a/packed.txt", b"squeeze me " * 200, compress_type=zipfile.ZIP_DEFLATED)
    data = buf.getvalue()
    calls = []

    def fetch(start, end):
        calls.append((start, end))
        return data[start:end + 1]

    index = {i.filename: (i.compress_size, i.header_offset) for i in zipfile.ZipFile(io.BytesIO(data)).infolist()}
    assert hilo.read_member(fetch, index["a/stored.txt"]) == b"plain bytes"
    assert hilo.read_member(fetch, index["a/packed.txt"]) == b"squeeze me " * 200
    assert len(calls) == 2
    with pytest.raises(OSError, match="header not found"):
        hilo.read_member(fetch, (10, 3))


def test_retrying_tries_again_after_a_dropped_connection(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    attempts = []

    def flaky(start, end):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("dropped")
        return b"ok"

    assert hilo.retrying(flaky)(0, 1) == b"ok" and len(attempts) == 3
    with pytest.raises(ConnectionError):
        hilo.retrying(lambda s, e: (_ for _ in ()).throw(ConnectionError("always")), attempts=2)(0, 1)


def test_mesh_vertices_reads_only_corner_lines():
    text = "# comment\nv 1 2 3\nvn 0 0 1\nv 4 5 6 0.5 0.5 0.5\nf 1 2 3\nv 7 8 9\n"
    assert hilo.mesh_vertices(text, keep_every=1).tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert hilo.mesh_vertices(text, keep_every=2).tolist() == [[1, 2, 3], [7, 8, 9]]


CAMERA = {"color_K": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]],
          "color_R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "color_t": [[0], [0], [0]],
          "distort_para_color": [0.0, 0.0, 0.0, 0.0]}


def test_project_is_a_pinhole_camera():
    pose = np.eye(4)
    pose[:3, 3] = [0, 0, 1000]            # model placed 1 m in front of the camera
    pts = np.array([[0, 0, 0], [100, 0, 0], [0, -50, 0]], float)
    px = hilo.project(pts, pose, CAMERA)
    assert px.tolist() == [[960, 540], [1060, 540], [960, 490]]
    assert hilo.box_of(px) == (960, 490, 1060, 540)
    # Lens distortion pushes off-centre points outward when k1 is positive.
    bent = hilo.project(pts, pose, {**CAMERA, "distort_para_color": [0.5, 0, 0, 0]})
    assert bent[0].tolist() == [960, 540] and bent[1][0] > 1060


def test_cleanest_view_is_chosen_per_object():
    scenes = {
        "scene_b": {"A": (100, 100, 200, 200), "B": (150, 100, 250, 200)},      # A & B overlap by half
        "scene_a": {"A": (100, 100, 200, 200), "C": (1900, 100, 2000, 200)},    # A alone; C mostly off the photo
    }
    best = hilo.pick_views(scenes, 1920, 1080)
    assert best["A"][0] == "scene_a" and best["A"][2] == pytest.approx(1.0)
    assert best["B"][0] == "scene_b" and best["B"][2] == pytest.approx(0.5)
    assert best["C"][2] == pytest.approx(0.2)


def test_padded_box_stays_inside_the_photo():
    assert hilo.padded((100, 100, 200, 300), 1920, 1080, margin=0.1) == (90, 80, 211, 321)
    assert hilo.padded((0, 0, 1915, 1075), 1920, 1080) == (0, 0, 1920, 1080)


# ---- image2mass household set -----------------------------------------------------------

SHEET = (",True Weight Ibs,Length,Width,Height,SIM,Subject 1 Estimate,Subject 2 Estimate\n"
         "Big Elephant,2,10,5,2,0.02,1,4\n"
         "Ivan's Phone,0.5,6,3,0.5,0.05,0.4,0.6\n")


def test_household_load(tmp_path):
    (tmp_path / household.LABEL_FILE).write_text(SHEET, encoding="utf-8")
    (tmp_path / household.PHOTO_LIST).write_text(json.dumps(
        ["big_elephant_10.jpg", "big_elephant_2.jpg", "ivans_phone_1.jpg", "unlisted_thing_1.jpg"]))
    recs = household.load(str(tmp_path))
    assert [r.object_id for r in recs] == ["big_elephant", "ivans_phone"]
    e = recs[0]
    assert e.label == "Big Elephant" and e.values["mass"] == pytest.approx(0.90718474)
    assert (e.values["size_x_m"], e.values["size_y_m"], e.values["size_z_m"]) == pytest.approx((0.254, 0.127, 0.0508))
    assert e.values["density_kg_m3"] == pytest.approx(0.90718474 / (0.254 * 0.127 * 0.0508))
    # The loader joins paths the system's way (\\ on Windows), so compare them with "/".
    assert [Path(p).as_posix() for p in e.files["images"]] == [
        "photos/big_elephant_2.jpg", "photos/big_elephant_10.jpg"]   # numeric order
    assert [float(x) for x in e.info["human_guesses_kg"].split()] == pytest.approx([0.4536, 1.8144], abs=1e-4)
    assert [Path(p).as_posix() for p in recs[1].files["images"]] == ["photos/ivans_phone_1.jpg"]
    assert e.is_measured("mass")


def test_household_load_without_photos_and_bad_rows(tmp_path):
    (tmp_path / household.LABEL_FILE).write_text(SHEET, encoding="utf-8")
    assert household.load(str(tmp_path))[0].files["images"] == ()
    (tmp_path / household.LABEL_FILE).write_text(SHEET.replace("Big Elephant,2,", "Big Elephant,0,"), encoding="utf-8")
    with pytest.raises(ValueError, match="non-positive"):
        household.load(str(tmp_path))


def test_file_stem():
    assert household.file_stem("Ivan's Phone") == "ivans_phone"
    assert household.file_stem("15 Puzzle") == "15_puzzle" and household.file_stem("TV Remote") == "tv_remote"


def test_fetch_views_uses_the_cache_and_writes_crops(tmp_path, monkeypatch):
    """The whole view-cutting path, with the remote zip replaced by a local one."""
    root = write_hilo(tmp_path)
    cube = "".join(f"v {x} {y} {z}\n" for x in (-50, 50) for y in (-50, 50) for z in (-50, 50))
    pose = np.eye(4)
    pose[:3, 3] = [0, 0, 1000]
    far = pose.copy()
    far[0, 3] = 400
    photo = io.BytesIO()
    Image.new("RGB", (1920, 1080), (120, 90, 60)).save(photo, "JPEG")
    members = {hilo.CAMERA_FILE: json.dumps(CAMERA).encode(),
               hilo._OBJECTS + hilo.LABEL_FILE: HILO_CSV.encode("utf-8")}
    for oid in ("T001", "F310", "M502"):
        members[f"{hilo._OBJECTS}simplified/{oid}_simplified.obj"] = cube.encode()
    members[f"{hilo._SCENES}scene_00_s0_c1/object_pose_wrt_{hilo.REFERENCE_VIEW}.json"] = json.dumps(
        [{"Model": "T001", "trans": pose.tolist()}, {"Model": "F310", "trans": far.tolist()},
         {"Model": "ZZZ9", "trans": pose.tolist()}]).encode()     # an id not in the table is ignored
    members[f"{hilo._SCENES}scene_00_s0_c1/rgb_raw/{hilo.REFERENCE_VIEW}.jpg"] = photo.getvalue()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    data = buf.getvalue()

    class LocalRange:
        bytes_fetched = 0

        def __init__(self, url):
            pass

        def _fetch(self, start, end):
            return data[start:end + 1]

    monkeypatch.setattr(hilo, "HttpRangeFile", LocalRange)
    monkeypatch.setattr(hilo, "remote_index", lambda url=hilo.ZIP_URL: {
        i.filename: (i.compress_size, i.header_offset) for i in zipfile.ZipFile(io.BytesIO(data)).infolist()})
    paths = hilo.fetch_views(root, log=lambda *a: None)
    assert sorted(paths) == ["F310", "T001"]                      # M502 is in no scene
    with Image.open(paths["T001"]) as im:
        assert 130 <= im.size[0] <= 145 and im.size[0] == im.size[1]   # a ~105 px box plus 15% each side
    record = json.loads((tmp_path / "views" / "views.json").read_text())
    assert record["T001"]["scene"] == "scene_00_s0_c1" and record["T001"]["cleanliness"] == 1.0
    # A second call reads the record & touches nothing remote.
    monkeypatch.setattr(hilo, "remote_index", lambda url=None: (_ for _ in ()).throw(AssertionError("refetched")))
    assert hilo.fetch_views(root, log=lambda *a: None) == paths
