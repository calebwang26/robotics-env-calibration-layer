"""Tests for the image2mass loader (tracker item B20).

Every record here is made up inside the test. No real image2mass data is in
the repository (its terms forbid redistribution), & none is needed.
"""

import io
import os
import pickle
import zipfile

import numpy as np
import pytest
from PIL import Image

from physest.datasets import image2mass as m


def webp(colour=(200, 30, 30), size=16):
    buf = io.BytesIO()
    Image.new("RGB", (size, size), colour).save(buf, "WEBP")
    return buf.getvalue()


def record(file_id=7, weight="0.50", dims=("4.00", "2.00", "1.00"), mask=None, **extra):
    """The pickled & compressed bytes of one made-up record."""
    mask = np.full((32, 32), 0.25, np.float32) if mask is None else mask
    d = {"dimensions": dims, "image_data": webp(), "id": file_id, "thickness_mask": mask,
         "weight": weight, **extra}
    return m.compress(pickle.dumps(d, protocol=4))


# ---- the safe reader -----------------------------------------------------------------

def test_a_well_formed_record_is_read():
    rec = m.read_record(record())
    assert rec["id"] == 7 and rec["weight"] == "0.50" and rec["dimensions"] == ("4.00", "2.00", "1.00")
    assert rec["image_data"].startswith(b"RIFF")
    mask = rec["thickness_mask"]
    assert isinstance(mask, np.ndarray) and mask.shape == (32, 32) and mask.dtype == np.float32
    assert np.allclose(mask, 0.25)


class Evil:
    """A pickle of this asks the reader to run a shell command."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


@pytest.mark.parametrize("protocol", [0, 2, 4])
def test_a_pickle_that_tries_to_run_a_command_is_refused_and_nothing_runs(tmp_path, protocol):
    marker = tmp_path / "ran"
    data = pickle.dumps({"id": 1, "weight": Evil(marker)}, protocol=protocol)
    with pytest.raises(m.UnsafePickle):
        m.safe_loads(data)
    with pytest.raises(m.UnsafePickle):
        m.read_record(m.compress(data))
    assert not marker.exists()
    # Sanity: the plain unpickler WOULD have run it. (Proves the test bites.)
    pickle.loads(data)
    assert marker.exists()


def test_other_ways_to_reach_code_are_refused():
    for payload in (eval, print, np.zeros, zipfile.ZipFile, pickle.loads):
        with pytest.raises(m.UnsafePickle):
            m.safe_loads(pickle.dumps({"x": payload}, protocol=4))
    # A class instance (NEWOBJ / BUILD on an arbitrary class).
    with pytest.raises(m.UnsafePickle):
        m.safe_loads(pickle.dumps({"x": zipfile.ZipInfo("a")}, protocol=4))
    # numpy functions other than the three array parts.
    with pytest.raises(m.UnsafePickle):
        m.safe_loads(pickle.dumps({"x": np.float64(1.0)}, protocol=4))


def test_the_unpickler_itself_refuses_names_even_without_the_opcode_check():
    # Belt & braces: find_class is the second lock behind check_opcodes.
    with pytest.raises(m.UnsafePickle, match="not allowed"):
        m._SafeUnpickler(io.BytesIO(pickle.dumps(os.getcwd, protocol=4))).load()


def test_arrays_of_python_objects_are_refused():
    arr = np.empty(2, dtype=object)
    arr[0], arr[1] = "a", "b"
    with pytest.raises((m.UnsafePickle, m.BadRecord)):
        m.safe_loads(pickle.dumps({"thickness_mask": arr}, protocol=4))


def test_garbage_and_oversized_claims_are_refused():
    with pytest.raises(m.UnsafePickle):
        m.safe_loads(b"this is not a pickle")
    with pytest.raises(m.BadRecord):
        m.read_record(b"\x01")
    huge = (m.MAX_RECORD_BYTES + 1).to_bytes(4, "little") + b"\x00" * 16
    with pytest.raises(m.BadRecord, match="refusing"):
        m.read_record(huge)
    with pytest.raises(m.BadRecord):
        m.read_record((100).to_bytes(4, "little") + b"\xff" * 8)   # not valid lz4


def test_records_of_the_wrong_shape_are_refused():
    with pytest.raises(m.BadRecord, match="not a dict"):
        m.read_record(m.compress(pickle.dumps(("a", "b"), protocol=4)))
    with pytest.raises(m.BadRecord, match="lacks"):
        m.read_record(m.compress(pickle.dumps({"id": 1}, protocol=4)))
    with pytest.raises(m.BadRecord, match="unexpected type"):
        m.read_record(record(weight=0.5))                           # a number, not text
    with pytest.raises(m.BadRecord, match="unexpected type"):
        m.read_record(record(dims=("1", "2")))


def test_array_pieces_are_checked():
    stub = m._ArrayStub()
    dtype = m._DtypeStub("f4")
    dtype.__setstate__((3, "<", None, None, None, -1, -1, 0))
    stub.__setstate__((1, (2, 2), dtype, False, bytes(16)))
    assert stub.to_numpy().shape == (2, 2)
    stub.__setstate__((1, (2, 2), dtype, False, bytes(15)))
    with pytest.raises(m.BadRecord, match="byte count"):
        stub.to_numpy()
    big_endian = m._DtypeStub("f4")
    big_endian.__setstate__((3, ">", None, None, None, -1, -1, 0))
    stub.__setstate__((1, (2, 2), big_endian, False, bytes(16)))
    with pytest.raises(m.BadRecord, match="byte order"):
        stub.to_numpy()
    stub.__setstate__((1, (10 ** 9,), dtype, False, bytes(4)))
    with pytest.raises(m.BadRecord, match="shape"):
        stub.to_numpy()


# ---- names, units, filters --------------------------------------------------------------

def test_parse_name():
    assert m.parse_name("train_data/28650_speaker system carved.pklz") == ("train", 28650, "speaker system carved")
    assert m.parse_name("val_data/9_Electronics Ink & Toner wide.pklz") == ("val", 9, "Electronics Ink & Toner wide")
    assert m.parse_name("README") is None and m.parse_name("test_data/") is None
    assert m.parse_name("other_data/1_x.pklz") is None


def test_to_row_converts_pounds_and_inches():
    rec = m.read_record(record(weight="2.00", dims=("10.00", "5.00", "2.00")))
    row, reason = m.to_row("test_data/7_coffee mug big.pklz", rec)
    assert reason is None
    assert row["item_id"] == "i2m_test_7" and row["split"] == "test" and row["descriptor"] == "coffee mug big"
    assert row["weight_kg"] == pytest.approx(0.90718474)
    assert (row["length_m"], row["width_m"], row["height_m"]) == pytest.approx((0.254, 0.127, 0.0508))
    assert row["density_kg_m3"] == pytest.approx(0.90718474 / (0.254 * 0.127 * 0.0508))
    assert row["mask_mean"] == pytest.approx(0.25) and len(row["image_sha256"]) == 64


@pytest.mark.parametrize("weight, dims, reason", [
    ("abc", ("1", "1", "1"), "unreadable number"),
    ("0", ("1", "1", "1"), "zero or negative value"),
    ("1", ("1", "-1", "1"), "zero or negative value"),
    ("5000", ("20", "20", "20"), "weight out of range"),
    ("1", ("1", "1", "400"), "dimension out of range"),
    ("10", ("0.1", "0.1", "0.1"), "density out of range"),
])
def test_impossible_values_are_dropped_with_a_reason(weight, dims, reason):
    rec = m.read_record(record(weight=weight, dims=dims))
    assert m.to_row("train_data/1_thing odd.pklz", rec) == (None, reason)


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("README", "terms")
        z.writestr("read_data.py", "raise SystemExit('never run this')")
        for name, blob in members.items():
            z.writestr(name, blob)


def test_table_from_a_zip_and_csv_round_trip(tmp_path):
    path = tmp_path / "data.zip"
    make_zip(path, {
        "train_data/1_coffee mug big.pklz": record(1, "0.80", ("4", "4", "4")),
        "train_data/2_Electronics Cables long.pklz": record(2, "0.10", ("6", "1", "1")),
        "val_data/1_wall clock round.pklz": record(1, "1.50", ("12", "12", "2")),
        "test_data/3_bad one.pklz": record(3, "0", ("1", "1", "1")),
    })
    rows, counts = m.build_table(m.iter_records(str(path)))
    assert counts["records read"] == 4 and counts["kept"] == 3 and counts["zero or negative value"] == 1
    assert [r["item_id"] for r in rows] == ["i2m_train_1", "i2m_train_2", "i2m_val_1"]  # ids repeat across splits
    out = tmp_path / "t" / "clean.csv"
    m.write_csv(rows, str(out))
    back = m.read_csv(str(out))
    assert back[0]["weight_kg"] == pytest.approx(rows[0]["weight_kg"]) and back[0]["member"] == rows[0]["member"]
    report = m.format_report(rows, counts)
    assert "kept: 3" in report and "100 g to 1 kg" in report and "Electronics" in report
    assert "512" not in m.image_report(str(path), rows, sample=3) and "WEBP 3" in m.image_report(str(path), rows, 3)


def test_one_bad_record_stops_the_read_loudly(tmp_path):
    path = tmp_path / "data.zip"
    make_zip(path, {"train_data/1_fine thing.pklz": record(1),
                    "train_data/2_evil thing.pklz": m.compress(pickle.dumps({"id": print}, protocol=4))})
    with pytest.raises(m.UnsafePickle):
        list(m.iter_records(str(path)))


def test_category_from_descriptor():
    assert m.category("Tools & Home Improvement Electrical Door Chimes & Bells wooden") == "Tools & Home Improvement"
    assert m.category("alarm clock full") == "(search phrase) alarm clock"
    assert m.category("lamp") == "(search phrase) lamp"


def test_exact_overlap_counts_identical_files(tmp_path):
    rec = m.read_record(record())
    row, _ = m.to_row("train_data/7_thing red.pklz", rec)
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "same.webp").write_bytes(rec["image_data"])
    (folder / "other.jpg").write_bytes(b"something else")
    (folder / "notes.txt").write_text("ignored")
    assert m.exact_overlap([row], [str(folder)]) == {str(folder): (2, 1)}
