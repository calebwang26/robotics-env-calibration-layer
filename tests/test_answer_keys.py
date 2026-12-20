"""Tests for the answer-key dataset loaders (tracker item B12).

Every test builds a tiny hand-written file in the same shape as the real
dataset's label file, in a temporary folder. No network & no downloaded data
are needed. The shapes were copied from the real files (see
docs/answer_keys.md for what was inspected); the numbers are made up unless a
comment says otherwise.

Run with: uv run --locked python -m pytest -q
"""

import io
import json
import os
import zipfile

import numpy as np
import pytest

from physest.datasets import (answer_keys, idpp, nerf2physics, phys101, remote, smdra,
                              visphysquant, xden1k, ycb)
from physest.datasets.answer_keys import AnswerKey


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ---- the shared record ------------------------------------------------------

def test_record_requires_an_origin_for_every_value():
    with pytest.raises(ValueError, match="no 'how'"):
        AnswerKey("d", "o", values={"mass": 1.0}, how={})


def test_record_origin_must_say_measured_or_derived():
    with pytest.raises(ValueError, match="'measured' or 'derived'"):
        AnswerKey("d", "o", values={"mass": 1.0}, how={"mass": "from a table"})
    r = AnswerKey("d", "o", values={"mass": 1.0, "density_kg_m3": 2.0},
                  how={"mass": "measured: scale", "density_kg_m3": "derived: mass / volume"})
    assert r.is_measured("mass") and not r.is_measured("density_kg_m3")


def test_every_listed_dataset_has_a_loader_module():
    import importlib
    for name, _serves, _catch in answer_keys.DATASETS:
        importlib.import_module(f"physest.datasets.{name}")


def test_mass_friction_names_match_the_estimate_format():
    """Values meant to be compared with estimates use the estimate format's names."""
    from estimates.format import KNOWN_UNITS
    assert {"mass", "friction", "com_x", "com_y"} <= set(KNOWN_UNITS)


# ---- remote helpers ---------------------------------------------------------

def make_zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def range_file(blob):
    """An HttpRangeFile served from a byte string instead of a web server."""
    return remote.HttpRangeFile(fetch=lambda start, end: blob[start:end + 1], size=len(blob))


def test_range_file_reads_one_member_without_reading_the_whole_zip():
    big = os.urandom(200_000)   # random bytes do not compress: stands in for images
    blob = make_zip({"set/images/a.png": big, "set/labels.csv": "x,y\n1,2\n"})
    raw = range_file(blob)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=4096)) as z:
        assert z.read("set/labels.csv") == b"x,y\n1,2\n"
    assert raw.bytes_fetched < len(blob) / 10


def test_range_file_seek_from_end_and_read_past_end():
    raw = range_file(b"0123456789")
    raw.seek(-3, os.SEEK_END)
    assert raw.read(10) == b"789"
    assert raw.read(1) == b""


def test_fetch_zip_members_writes_files_and_skips_existing(tmp_path, monkeypatch):
    blob = make_zip({"root/labels.csv": "a\n", "root/README.md": "hi"})
    calls = []

    def fake_open(url):
        calls.append(url)
        raw = range_file(blob)
        return zipfile.ZipFile(io.BufferedReader(raw)), raw

    monkeypatch.setattr(remote, "open_remote_zip", fake_open)
    wanted = {"root/labels.csv": "labels.csv", "root/README.md": "docs/README.md"}
    paths = remote.fetch_zip_members("http://example.invalid/x.zip", wanted, str(tmp_path))
    assert [open(p).read() for p in paths] == ["a\n", "hi"]
    remote.fetch_zip_members("http://example.invalid/x.zip", wanted, str(tmp_path))
    assert len(calls) == 1   # second call found both files & never opened the zip


def test_fetch_zip_members_refuses_large_members(tmp_path, monkeypatch):
    blob = make_zip({"root/video.mp4": os.urandom(3000)})
    monkeypatch.setattr(remote, "open_remote_zip",
                        lambda url: (zipfile.ZipFile(io.BytesIO(blob)), range_file(blob)))
    with pytest.raises(SystemExit, match="over the"):
        remote.fetch_zip_members("u", {"root/video.mp4": "v.mp4"}, str(tmp_path),
                                 max_member_mb=0.001)


def test_download_retries_dropped_connections_but_not_missing_files(tmp_path, monkeypatch):
    import urllib.error
    monkeypatch.setattr(remote.time, "sleep", lambda seconds: None)
    attempts = []

    def flaky(url, path, max_mb):
        attempts.append(url)
        if len(attempts) < 3:
            raise urllib.error.URLError("connection reset by peer")
        with open(path, "w") as f:
            f.write("ok")

    monkeypatch.setattr(remote, "_download_once", flaky)
    target = str(tmp_path / "sub" / "file.txt")
    assert remote.download("http://example.invalid/f", target, max_mb=1) == target
    assert len(attempts) == 3 and open(target).read() == "ok"
    # Already there: no further request is made.
    remote.download("http://example.invalid/f", target, max_mb=1)
    assert len(attempts) == 3

    def missing(url, path, max_mb):
        attempts.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(remote, "_download_once", missing)
    with pytest.raises(urllib.error.HTTPError):
        remote.download("http://example.invalid/g", str(tmp_path / "g"), max_mb=1)
    assert len(attempts) == 4   # a 404 is not retried


def test_check_size():
    remote.check_size(5_000_000, max_mb=5)
    with pytest.raises(SystemExit):
        remote.check_size(5_000_001, max_mb=5)


# ---- NeRF2Physics -----------------------------------------------------------

# Header lines & the "(in ... scene)" wording are exactly as in the real CSVs.
N2P_FRICTION = """Object,Filename,i,j,friction coeff
drawer,frame_00001,713,186,0.25
brick,frame_00014,502,339,0.5
carpet (in drawer scene),frame_00001,749,683,0.75
"""
N2P_HARDNESS = """Object,Filename,i,j,shore A,shore D
bowl,frame_00003,502,371,,86.5
shoe,frame_00043,851,299,66.5,
"""


def test_nerf2physics_friction(tmp_path):
    write(tmp_path / "friction_measurements.csv", N2P_FRICTION)
    recs = nerf2physics.load_friction(str(tmp_path))
    assert [r.values["friction"] for r in recs] == [0.25, 0.5, 0.75]
    assert all(r.is_measured("friction") for r in recs)
    assert all(r.info["friction_kind"] == "kinetic" and "felt" in r.info["counter_surface"]
               for r in recs)
    # A masked object scene: png images in "<object>_masked".
    assert recs[1].files["image"] == os.path.join("scenes", "brick_masked", "images",
                                                  "frame_00014.png")
    # A background surface: named after itself, image from the scene it sits in.
    assert recs[2].label == "carpet"
    assert recs[2].files["image"] == os.path.join("scenes", "drawer_nodepth", "images",
                                                  "frame_00001.jpg")
    assert (recs[2].info["pixel_column_i"], recs[2].info["pixel_row_j"]) == ("749", "683")
    assert len({r.object_id for r in recs}) == 3


def test_nerf2physics_hardness_keeps_the_two_scales_apart(tmp_path):
    write(tmp_path / "hardness_measurements.csv", N2P_HARDNESS)
    bowl, shoe = nerf2physics.load_hardness(str(tmp_path))
    assert bowl.values == {"shore_d": 86.5} and shoe.values == {"shore_a": 66.5}


def test_nerf2physics_hardness_row_with_both_scales_is_an_error(tmp_path):
    write(tmp_path / "hardness_measurements.csv",
          "Object,Filename,i,j,shore A,shore D\nbowl,frame_00003,1,2,50,60\n")
    with pytest.raises(ValueError, match="exactly one"):
        nerf2physics.load_hardness(str(tmp_path))


# ---- IDPP real friction -----------------------------------------------------

def test_idpp_reads_friction_from_the_misnamed_key(tmp_path):
    labels = {"lego_gray-towel_c1_1": {"gt_restitution": 0.5},
              "lego_gray-towel_c2_1": {"gt_restitution": 0.5},
              "paper-box_table_c1_2": {"gt_restitution": 0.25}}
    write(tmp_path / idpp.LABEL_FILE, json.dumps(labels))
    recs = idpp.load(str(tmp_path))
    assert len(recs) == 3
    r = recs[0]
    assert r.values == {"friction": 0.5} and r.is_measured("friction")
    assert r.info["object"] == "lego" and r.info["counter_surface"] == "gray-towel"
    assert r.info["friction_kind"] == "kinetic"
    assert r.files["video"] == "lego_gray-towel_c1_1_rgb.mp4"
    assert idpp.pairs(recs) == {("lego", "gray-towel"): 0.5, ("paper-box", "table"): 0.25}


def test_idpp_notices_a_changed_label_format(tmp_path):
    write(tmp_path / idpp.LABEL_FILE, json.dumps({"lego_table_c1_1": {"gt_friction": 0.2}}))
    with pytest.raises(ValueError, match="gt_restitution"):
        idpp.load(str(tmp_path))


def test_idpp_bad_clip_id_and_disagreeing_pair(tmp_path):
    with pytest.raises(ValueError):
        idpp.parse_clip_id("lego_table_c1")
    write(tmp_path / idpp.LABEL_FILE, json.dumps({
        "lego_table_c1_1": {"gt_restitution": 0.2}, "lego_table_c1_2": {"gt_restitution": 0.3}}))
    with pytest.raises(ValueError, match="disagree"):
        idpp.pairs(idpp.load(str(tmp_path)))


# ---- SMDRA ------------------------------------------------------------------

def smdra_file(tmp_path, wood_ir=0.25):
    """Two layouts in the real file's COCO shape. Layout 1 has wood & plastic,
    photographed as DEPTH & IR; layout 2 has rubber (DEPTH only)."""
    cats = [{"id": 13, "name": "w"}, {"id": 14, "name": "p"}, {"id": 17, "name": "r"}]
    images = [{"id": 1, "file_name": "image_DEPTH_00000001.png"},
              {"id": 2, "file_name": "image_IR_00000001.png"},
              {"id": 3, "file_name": "image_DEPTH_00000002.png"}]

    def ann(i, image, cat, coeff):
        return {"id": i, "image_id": image, "category_id": cat, "friction_coeff": coeff,
                "segmentation": [[0, 0, 1, 0, 1, 1]]}

    anns = [ann(1, 1, 13, {"13": 0.25}), ann(2, 1, 14, {"13": 0.25}),   # plastic: no own value
            ann(3, 2, 13, {"13": wood_ir}), ann(4, 2, 14, {"13": wood_ir}),
            ann(5, 3, 17, {"17": 0.5})]
    write(tmp_path / "SMDRA" / "RGBDF.json",
          json.dumps({"images": images, "categories": cats, "annotations": anns}))
    return str(tmp_path)


def test_smdra_one_record_per_layout_and_material(tmp_path):
    recs = smdra.load(smdra_file(tmp_path))
    assert [(r.object_id, r.label, r.values["friction"]) for r in recs] == [
        ("layout001_w", "wood", 0.25), ("layout002_r", "rubber", 0.5)]
    assert recs[0].files["depth"] == os.path.join("SMDRA", "image_DEPTH_00000001.png")
    assert recs[0].files["infrared"] == os.path.join("SMDRA", "image_IR_00000001.png")
    # The unverified parts are flagged in the record itself, not only in docs.
    assert recs[0].info["friction_kind"] == "unverified"
    assert smdra.material_table(recs) == {"rubber": (0.5, 0.0, 1), "wood": (0.25, 0.0, 1)}


def test_smdra_depth_and_infrared_copies_must_agree(tmp_path):
    with pytest.raises(ValueError, match="two different friction"):
        smdra.load(smdra_file(tmp_path, wood_ir=0.26))


def test_smdra_unknown_category_code_is_an_error(tmp_path):
    write(tmp_path / "SMDRA" / "RGBDF.json", json.dumps(
        {"images": [], "categories": [{"id": 1, "name": "zz"}], "annotations": []}))
    with pytest.raises(ValueError, match="no known material"):
        smdra.load(str(tmp_path))


# ---- XDen-1K ----------------------------------------------------------------

def write_ply(path, points):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float intensity\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii") + np.asarray(points, dtype="<f4").tobytes())


def bar_points(dense_from=3):
    """A 1 x 5 x 1 bar of grid cells along y, normalised like the dataset:
    longest side -1..1, so cells sit at y = -1, -0.5, 0, 0.5, 1. Cells from
    index `dense_from` on have density 3 g/cm^3, the rest 1 g/cm^3."""
    return [(0.0, -1.0 + 0.5 * k, 0.0, 3.0 if k >= dense_from else 1.0) for k in range(5)]


def test_xden_ply_round_trip(tmp_path):
    write_ply(tmp_path / "a.ply", bar_points())
    pts, names = xden1k.read_ply_points(str(tmp_path / "a.ply"))
    assert names == ["x", "y", "z", "intensity"] and pts.shape == (5, 4)
    assert pts[4].tolist() == [0.0, 1.0, 0.0, 3.0]


def test_xden_rejects_other_ply_flavours(tmp_path):
    (tmp_path / "t.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
    with pytest.raises(ValueError, match="binary little-endian"):
        xden1k.read_ply_points(str(tmp_path / "t.ply"))
    (tmp_path / "s.ply").write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        b"property float x\nend_header\n\x00\x00\x00\x00")   # 1 value, header says 2
    with pytest.raises(ValueError, match="does not match"):
        xden1k.read_ply_points(str(tmp_path / "s.ply"))


def test_xden_mass_and_center_of_mass_by_hand():
    # Real size: the bar is 8 cm long, so 1 normalised unit = 4 cm & the grid
    # spacing 0.5 units = 2 cm. Each cell is 2 x 2 x 2 = 8 cm^3.
    mp = xden1k.mass_properties(np.array(bar_points(), dtype=np.float32), size_cm=[2, 8, 2])
    assert mp["voxel_m"] == pytest.approx(0.02)
    # Densities 1, 1, 1, 3, 3 g/cm^3 -> 9 g/cm^3 x 8 cm^3 = 72 g.
    assert mp["mass_kg"] == pytest.approx(0.072)
    # Center of mass along y: (1*-1 + 1*-0.5 + 1*0 + 3*0.5 + 3*1) / 9 = 1/3 unit
    # = 4/3 cm from the box center. The shape itself is symmetric (centroid 0).
    assert mp["com_m"] == pytest.approx((0.0, 0.04 / 3, 0.0))
    assert mp["centroid_m"] == pytest.approx((0.0, 0.0, 0.0))
    # Extent: cell centers span 8 cm, plus half a cell at each end.
    assert mp["extent_m"][1] == pytest.approx(0.10)


def test_xden_uniform_density_puts_center_of_mass_on_the_shape_centroid():
    # An L-shaped object of one material: the center of mass is off the box
    # center, but only because of the shape, so com == centroid.
    pts = np.array([(x, y, 0.0, 2.0) for x, y in
                    [(-1, -1), (-1, 0), (-1, 1), (0, -1), (1, -1)]], dtype=np.float32)
    mp = xden1k.mass_properties(pts, size_cm=[10, 10, 5])
    assert mp["com_m"] == pytest.approx(mp["centroid_m"])
    assert mp["com_m"][0] < 0 and mp["com_m"][1] < 0


def test_xden_grid_step_survives_a_rotated_grid():
    # A 4 x 4 x 4 grid with spacing 0.1, turned 30 degrees about z. Looking at
    # gaps along one axis would give nonsense; nearest neighbours still give 0.1.
    g = np.array([(i, j, k) for i in range(4) for j in range(4) for k in range(4)]) * 0.1
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    rotated = g @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    assert xden1k.grid_step(rotated) == pytest.approx(0.1, rel=1e-6)


def test_xden_load_skips_objects_not_downloaded(tmp_path):
    write(tmp_path / "metadata.json", json.dumps({
        "0": {"category": "Toy", "size": [2, 8, 2]},
        "1": {"category": "Cup", "size": [5, 5, 5]}}))       # no point cloud for "1"
    write_ply(tmp_path / "dataset" / "0" / "dense_pc.ply", bar_points())
    (r,) = xden1k.load(str(tmp_path))
    assert (r.object_id, r.label) == ("0", "Toy")
    assert r.values["com_y"] == pytest.approx(0.04 / 3)
    assert r.values["size_y_m"] == pytest.approx(0.08)
    # The honesty check: center of mass & mass are marked derived, not measured.
    assert not r.is_measured("com_y") and not r.is_measured("mass")
    assert r.is_measured("size_y_m")
    assert r.files["image"] == os.path.join("dataset", "0", "ori_image.jpg")
    assert r.info["size_mismatch"] == "" and r.info["max_density_kg_m3"] == "3000"
    assert "XDen-1K: 1 objects" in xden1k.format_report([r])
    assert "no XDen-1K objects" in xden1k.format_report([])


def test_xden_objects_whose_grid_contradicts_their_listed_size_are_left_out(tmp_path):
    # The bar is 5 cells long & 1 cell wide, but metadata claims a fat box:
    # 8 cm long (fine) yet 7 cm wide, where the grid is one 2 cm cell wide.
    write(tmp_path / "metadata.json", json.dumps({"0": {"category": "Bottle", "size": [7, 8, 2]}}))
    write_ply(tmp_path / "dataset" / "0" / "dense_pc.ply", bar_points())
    assert xden1k.load(str(tmp_path)) == []
    (r,) = xden1k.load(str(tmp_path), include_inconsistent=True)
    assert r.info["size_mismatch"] == "x: grid 2.0 cm vs listed 7.0 cm"


def test_xden_size_check_allows_thin_objects_two_grid_cells():
    # A 0.4 cm blade seen as 0.7 cm by a 0.15 cm grid: 75% off, but under two cells.
    assert xden1k.size_mismatch((0.007, 0.2, 0.02), [0.4, 20, 2], voxel_m=0.0015) == ""
    assert "y:" in xden1k.size_mismatch((0.007, 0.1, 0.02), [0.4, 20, 2], voxel_m=0.0015)


# ---- Physics 101 ------------------------------------------------------------

def test_phys101_joins_mass_and_volume_by_id_not_by_line(tmp_path):
    # As in the real files, the two lists are in different orders.
    write(tmp_path / "objects" / "mass", "h_wood_01 2.0\nm_coin_01 78.0\n")
    write(tmp_path / "objects" / "vol", "m_coin_01 10.0\nh_wood_01 4.0\n")
    coin, wood = sorted(phys101.load(str(tmp_path)), key=lambda r: r.object_id, reverse=True)
    assert coin.label == "metal coin" and wood.label == "hollow wood"
    assert coin.values["mass"] == pytest.approx(0.078)           # 78 g
    assert coin.values["volume_m3"] == pytest.approx(1e-5)       # 10 mL
    assert coin.values["density_kg_m3"] == pytest.approx(7800)   # 7.8 g/cm^3, steel-like
    assert coin.is_measured("mass") and not coin.is_measured("density_kg_m3")
    assert coin.files["image"] == os.path.join("objects", "m_coin_01.JPG")
    assert os.path.join("scenarios", "ramp", "m_coin_01") in coin.files["video_dirs"]


def test_phys101_mismatched_files_and_duplicates_are_errors(tmp_path):
    write(tmp_path / "objects" / "mass", "foam_01 0.1\n")
    write(tmp_path / "objects" / "vol", "foam_02 21.3\n")
    with pytest.raises(ValueError, match="disagree"):
        phys101.load(str(tmp_path))
    write(tmp_path / "objects" / "mass", "foam_01 0.1\nfoam_01 0.2\n")
    with pytest.raises(ValueError, match="twice"):
        phys101.load(str(tmp_path))


# ---- VisPhysQuant -----------------------------------------------------------

def test_visphysquant(tmp_path):
    entries = [{"ID": "obj_001_scan", "weight_kg": 0.002,
                "images": ["Visphysquant/processed_data/obj_001_scan/rgb/0.jpg",
                           "Visphysquant/processed_data/obj_001_scan/rgb/30.jpg"]},
               {"ID": "obj_002_scan", "weight_kg": 5.08, "images": []}]
    write(tmp_path / "output.json", json.dumps(entries))
    a, b = visphysquant.load(str(tmp_path))
    assert a.values == {"mass": 0.002} and b.values == {"mass": 5.08}
    assert len(a.files["images"]) == 2
    # The record's own text carries the "may be a manufacturer figure" warning.
    assert "manufacturer" in a.how["mass"]


def test_visphysquant_rejects_duplicates_and_bad_weights(tmp_path):
    write(tmp_path / "output.json", json.dumps(
        [{"ID": "a", "weight_kg": 1.0}, {"ID": "a", "weight_kg": 1.0}]))
    with pytest.raises(ValueError, match="twice"):
        visphysquant.load(str(tmp_path))
    write(tmp_path / "output.json", json.dumps([{"ID": "a", "weight_kg": 0}]))
    with pytest.raises(ValueError, match="positive"):
        visphysquant.load(str(tmp_path))


# ---- YCB --------------------------------------------------------------------

def ycb_text():
    """Text in the shape pypdf extracts from the paper: the class name sits
    after the first id of its group, long rows wrap over several lines, the
    multiplication sign arrives as '#', & the column headings repeat where the
    table wraps. Rows 4 to 77 are filler so the parser finds all 77 ids."""
    head = ("some earlier page text\n12 not a table row\n"
            "Table 2. Object set items and properties.\n"
            "Identi-\nfication \nNumber Class Object\nMass \n(g)\nDimensions \n(mm)\n")
    rows = ["1 Food \nitems\nChips can 205 75 # 250",
            "2 Bleach cleanser 1,131 250 # 98 # 65",
            "3 Peach 33g 59"]
    rows += [f"{n} Thing {n * 10} {n}" for n in range(4, 43)]
    rows += ["Identi-\nfication \nNumber Class Object\nMass \n(g)\nDimensions \n(mm)",
             "43 Tool \nitems\nPhillips  \nscrewdriver\n97 31 # 215",
             "44 Nails [2, 2.7, \n4.8]\n[4 # 25, 3 # 53, \n4 # 63]",
             "45 Marbles N/A N/A",
             "46 Lego Duplo 523 N/A"]
    rows += [f"{n} Thing {n * 10} {n}" for n in range(47, 77)]
    rows += ["77 Rubik’s Cube 94 57 # 57 # 57", "=====\nnext page text 5 # 5"]
    return head + "\n".join(rows) + "\n"


def test_ycb_parses_wrapped_rows_sets_and_odd_numbers():
    rows = {r["id"]: r for r in ycb.parse_table_text(ycb_text())}
    assert len(rows) == 77
    assert rows[1] == {"id": 1, "name": "Chips can", "mass_g": 205.0,
                       "dims_mm": (75.0, 250.0), "note": ""}
    assert rows[2]["mass_g"] == 1131.0 and rows[2]["dims_mm"] == (250.0, 98.0, 65.0)
    assert rows[3]["mass_g"] == 33.0                      # "33g" in the paper
    assert rows[42]["mass_g"] == 420.0                    # last row before the repeated headings
    assert rows[43]["name"] == "Phillips screwdriver" and rows[43]["mass_g"] == 97.0
    assert rows[44]["mass_g"] is None and "set of pieces" in rows[44]["note"]
    assert rows[45]["mass_g"] is None and "N/A" in rows[45]["note"]
    assert rows[46]["mass_g"] == 523.0 and rows[46]["dims_mm"] == ()
    assert rows[77]["dims_mm"] == (57.0, 57.0, 57.0)      # stops before the next page's text


def test_ycb_missing_row_is_an_error():
    with pytest.raises(ValueError, match="object 77"):
        ycb.parse_table_text(ycb_text().replace("77 Rubik", "Rubik"))
    with pytest.raises(ValueError, match="Table 2"):
        ycb.parse_table_text("no table here")


def test_ycb_csv_round_trip_and_load(tmp_path):
    rows = ycb.parse_table_text(ycb_text())
    ycb.write_csv(rows, str(tmp_path / ycb.CSV_NAME))
    assert ycb.read_csv(str(tmp_path / ycb.CSV_NAME)) == rows
    write(tmp_path / "objects.json", json.dumps(
        {"objects": ["001_chips_can", "002-bleach_cleanser", "045-a_marbles", "045-b_marbles"]}))
    recs = {r.info["table_id"]: r for r in ycb.load(str(tmp_path))}
    assert len(recs) == 75                                # 77 minus the set & the N/A row
    chips = recs["1"]
    assert chips.object_id == "001_chips_can"
    assert chips.values["mass"] == pytest.approx(0.205)
    assert chips.values["dim_1_m"] == pytest.approx(0.075)
    assert chips.values["dim_2_m"] == pytest.approx(0.250)
    assert chips.files["mesh_url"].endswith(
        "/berkeley/001_chips_can/001_chips_can_berkeley_meshes.tgz")
    assert recs["2"].object_id == "002-bleach_cleanser"   # some real folders use a hyphen
    assert recs["3"].object_id == "003" and recs["3"].files == {}   # no scan listed
