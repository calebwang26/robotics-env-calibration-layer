"""Tests for the .fdd reader & the EMMa loader.

No EMMa data is used (its terms forbid sharing it & nothing from it may be in
this public repo): every file here is built in the test from made-up records,
in the same on-disk layout the real files have.
"""

import os
import pickle

import numpy as np
import pytest

from physest.datasets import emma, fdd


# ---- helpers: write a file the way the real ones are laid out ----------------------
def write_fdd(path, items, properties=None):
    """records back to back, then the pickled index, then its 8-byte length."""
    index = {}
    with open(path, "wb") as f:
        for key, value in items.items():
            data = pickle.dumps(value, protocol=4)
            index[key] = (f.tell(), len(data))
            f.write(data)
        if properties is not None:
            index[fdd.CUSTOM_TAG] = properties
        blob = pickle.dumps(index, protocol=4)
        f.write(blob)
        f.write(len(blob).to_bytes(8, "little"))
    return path


def raw_record(mass=0.5, labelled=("Stainless Steel", "Steel", "Metal"), mass_filled=False,
               price=9.95, price_filled=False, dimensions=(2.0, 3.0, 4.0), package=None,
               seller_known=("Stainless Steel", "Steel")):
    """A made-up record shaped like EMMa's. `labelled` nodes get probability
    0.98; `seller_known` nodes (plus the 19 smart-labelled ones) are marked as
    NOT filled in by the model, everything else as filled in."""
    probs = np.full(182, 0.01, dtype=np.float32)
    for name in labelled:
        probs[emma.NODE_INDEX[name]] = 0.98
    bits = np.ones(184, dtype=np.uint8)
    for name in tuple(seller_known) + emma.SMART_LABELLED:
        bits[emma.NODE_INDEX[name]] = 0
    raw = {"materials": probs, "category": [1, 5, -1], "price": price, "mass": mass,
           "ratings": [0.0, 0.0, 0.0, 0.0, 1.0, 3], "quantity": 1,
           "custom": np.zeros(5), "image_hashes": ["hashA", "hashB"], "title": "Made-up pan",
           "features": ["a feature"], "description": "a description",
           emma.FILLED_KEY: [np.packbits(bits), False, price_filled, mass_filled, False]}
    if dimensions is not None:
        raw["dimensions"] = [tuple(dimensions)]
    if package is not None:
        raw["package_dimensions"] = [tuple(package)]
    return raw


class Evil:
    """Pickles into "call os.system(...)": the classic malicious pickle."""

    def __reduce__(self):
        return (os.system, ("echo should-never-run",))


# ---- the restricted unpickler ------------------------------------------------------
def test_plain_data_round_trips():
    value = {"a": [1, 2.5, "x", None, True], "b": (1, 2), "c": b"bytes"}
    assert fdd.safe_loads(pickle.dumps(value)) == value


def test_malicious_pickle_is_refused_not_run(capfd):
    data = pickle.dumps(Evil())
    with pytest.raises(fdd.UnsafePickle, match="refused to import"):
        fdd.safe_loads(data)
    # & it stays refused with the numpy stand-ins switched on
    with pytest.raises(fdd.UnsafePickle):
        fdd.safe_loads(data, standins=fdd.NUMPY_STANDINS)
    assert "should-never-run" not in capfd.readouterr().out


def test_pickle_imports_lists_what_would_be_imported_without_running():
    imports, calls = fdd.pickle_imports(pickle.dumps(Evil(), protocol=4))
    assert any(name.endswith(".system") for name in imports)
    assert "REDUCE" in calls
    assert fdd.pickle_imports(pickle.dumps({"a": [1, "b"]}, protocol=4)) == ([], [])
    # older pickle protocols name the import differently (GLOBAL); also caught
    imports, _ = fdd.pickle_imports(pickle.dumps(Evil(), protocol=2))
    assert any(name.endswith(".system") for name in imports)


def test_numpy_arrays_need_the_standins():
    data = pickle.dumps({"m": np.arange(6, dtype=np.float32).reshape(2, 3)}, protocol=4)
    with pytest.raises(fdd.UnsafePickle):
        fdd.safe_loads(data)  # default: not even numpy may be imported
    out = fdd.safe_loads(data, standins=fdd.NUMPY_STANDINS)
    assert isinstance(out["m"], np.ndarray) and out["m"].dtype == np.float32
    np.testing.assert_array_equal(out["m"], np.arange(6).reshape(2, 3))


@pytest.mark.parametrize("dtype", ["f4", "f8", "u1", "i8", "b1", ">f4"])
def test_numpy_standins_rebuild_number_arrays_exactly(dtype):
    array = (np.arange(7) % 2).astype(dtype)
    out = fdd.safe_loads(pickle.dumps([array], protocol=4), standins=fdd.NUMPY_STANDINS)
    np.testing.assert_array_equal(out[0], array)


def test_numpy_scalar_becomes_a_plain_number():
    out = fdd.safe_loads(pickle.dumps({"p": np.float64(2.5)}, protocol=4),
                         standins=fdd.NUMPY_STANDINS)
    assert out == {"p": 2.5} and type(out["p"]) is float


def test_numpy_object_arrays_are_refused():
    # an object array can carry any pickled object inside it, so it is not read
    data = pickle.dumps(np.array([{"a": 1}, Evil], dtype=object), protocol=4)
    with pytest.raises(fdd.UnsafePickle):
        fdd.safe_loads(data, standins=fdd.NUMPY_STANDINS)


# ---- the file layout ---------------------------------------------------------------
def test_fdd_file_reads_keys_values_and_properties(tmp_path):
    path = write_fdd(tmp_path / "a.fdd", {"k1": [1, 2], "k2": {"x": "y"}}, {"note": "hello"})
    with fdd.FddFile(path) as f:
        assert len(f) == 2 and "k1" in f and list(f.keys()) == ["k1", "k2"]
        assert f["k2"] == {"x": "y"}
        assert f.properties == {"note": "hello"}
        assert list(f.items()) == [("k1", [1, 2]), ("k2", {"x": "y"})]
        assert fdd.pickle_imports(f.raw("k1")) == ([], [])


def test_fdd_file_refuses_a_malicious_record_and_a_malicious_index(tmp_path):
    path = write_fdd(tmp_path / "bad_record.fdd", {"ok": 1, "bad": Evil()})
    with fdd.FddFile(path) as f:
        assert f["ok"] == 1
        with pytest.raises(fdd.UnsafePickle):
            f["bad"]
    path = write_fdd(tmp_path / "bad_index.fdd", {"ok": 1}, properties=Evil())
    with pytest.raises(fdd.UnsafePickle):
        fdd.FddFile(path)


def test_cut_off_or_wrong_files_fail_with_a_clear_message(tmp_path):
    whole = write_fdd(tmp_path / "whole.fdd", {"k": list(range(50))})
    cut = tmp_path / "cut.fdd"
    cut.write_bytes(whole.read_bytes()[:-20])           # a download that stopped early
    with pytest.raises((fdd.FddError, pickle.UnpicklingError, EOFError)):
        fdd.FddFile(cut)
    tiny = tmp_path / "tiny.fdd"
    tiny.write_bytes(b"abc")
    with pytest.raises(fdd.FddError, match="too small"):
        fdd.FddFile(tiny)
    zeros = tmp_path / "zeros.fdd"
    zeros.write_bytes(b"\0" * 64)                       # pre-sized, not yet downloaded
    with pytest.raises(fdd.FddError, match="index length"):
        fdd.FddFile(zeros)


def test_index_entries_outside_the_file_are_rejected(tmp_path):
    path = tmp_path / "lying.fdd"
    blob = pickle.dumps({"k": (0, 10_000)}, protocol=4)
    path.write_bytes(b"x" * 10 + blob + len(blob).to_bytes(8, "little"))
    with pytest.raises(fdd.FddError, match="inside the file"):
        fdd.FddFile(path)


def test_newer_split_layout_is_reported_not_misread(tmp_path):
    path = tmp_path / "new.fdd"
    blob = pickle.dumps({"_split_train": (0, 4), "_columns_": ["a"]}, protocol=4)
    path.write_bytes(b"data" + blob + len(blob).to_bytes(8, "little"))
    with pytest.raises(fdd.FddError, match="newer"):
        fdd.FddFile(path)


def test_head_records_can_be_read_from_a_partial_download(tmp_path):
    whole = write_fdd(tmp_path / "whole.fdd", {f"k{i}": {"i": i, "t": "x" * 50} for i in range(20)})
    part = tmp_path / "part.fdd"
    part.write_bytes(whole.read_bytes()[:700] + b"\0" * 500)   # front arrived, rest still zeros
    got = [value["i"] for _offset, value in fdd.iter_head_records(part)]
    assert got == list(range(len(got))) and 3 < len(got) < 20
    assert len(list(fdd.iter_head_records(whole, limit=5))) == 5
    # stop_at: nothing that ends past the given byte offset is read
    offsets = [offset for offset, _ in fdd.iter_head_records(whole)]
    assert len(list(fdd.iter_head_records(whole, stop_at=offsets[4]))) == 4
    assert len(offsets) == 20   # the index at the end is not mistaken for a record


# ---- the EMMa loader ---------------------------------------------------------------
def test_taxonomy_has_182_nodes_in_alphabetical_order():
    assert len(emma.TAXONOMY) == 182 == len(set(emma.TAXONOMY))
    assert list(emma.TAXONOMY) == sorted(emma.TAXONOMY, key=str.lower)
    assert emma.TAXONOMY[0] == "18/10 Steel" and emma.TAXONOMY[-1] == "Zinc Alloy"
    assert emma.NODE_INDEX["Wood"] == 177 and emma.NODE_INDEX["Metal"] == 87
    assert set(emma.SMART_LABELLED) <= set(emma.TAXONOMY) and len(emma.SMART_LABELLED) == 19
    assert emma.PARENT["Stainless Steel"] == "Steel" and emma.PARENT["Metal"] is None
    assert emma.PARENT["Steel"] == "Alloy" and emma.PARENT["Rubber"] is None
    assert emma.PARENT["MDF"] == "Other Wood" and emma.PARENT["Suede"] == "Genuine Leather"


def test_parse_record_units_and_fill_flags():
    record = emma.parse_record(raw_record(mass=2.0, mass_filled=True, price_filled=False), "B000TEST00")
    assert record.asin == "B000TEST00" and record.title == "Made-up pan"
    assert record.mass_lb == 2.0 and record.mass_kg == pytest.approx(0.90718474)
    assert record.mass_filled is True and record.price_filled is False
    assert record.dimensions_in == (2.0, 3.0, 4.0) and record.package_dimensions_in is None
    assert record.image_hashes == ("hashA", "hashB")
    assert record.fill_flags == (False, False, True, False)
    # 2 x 3 x 4 inches = 24 cubic inches = 3.933e-4 m3
    assert record.volume_m3() == pytest.approx(24 * 0.0254 ** 3)
    assert record.effective_density() == pytest.approx(0.90718474 / (24 * 0.0254 ** 3))
    assert record.effective_density(package=True) is None


def test_seller_materials_exclude_model_filled_and_smart_labelled_nodes():
    record = emma.parse_record(raw_record(
        labelled=("Stainless Steel", "Steel", "Metal", "Cotton"),   # Cotton: high but model-filled
        seller_known=("Stainless Steel", "Steel")))
    assert record.seller_materials() == ["Stainless Steel", "Steel"]
    assert record.labelled_materials() == ["Metal", "Stainless Steel", "Steel"]  # + smart-labelled
    assert emma.leaves_only(record.labelled_materials()) == ["Stainless Steel"]
    assert record.has_seller_materials
    # a listing whose every ordinary node was filled in has no seller materials,
    # even though its smart-labelled nodes are "not filled"
    nothing = emma.parse_record(raw_record(labelled=("Metal",), seller_known=()))
    assert not nothing.has_seller_materials and nothing.seller_materials() == []
    assert nothing.labelled_materials() == ["Metal"]


def test_iter_records_load_splits_and_head_on_synthetic_files(tmp_path):
    path = write_fdd(tmp_path / "emma.fdd", {"B01": raw_record(mass=1.0),
                                             "B02": raw_record(mass=0.1, dimensions=None,
                                                               package=(1, 1, 1))})
    records = list(emma.iter_records(path))
    assert [r.asin for r in records] == ["B01", "B02"]
    assert records[1].dimensions_in is None and records[1].package_dimensions_in == (1.0, 1.0, 1.0)
    assert [r.mass_lb for r in emma.iter_head(path)] == [1.0, 0.1]
    splits = write_fdd(tmp_path / "splits.fdd", {"All": ["B01", "B02"], "Train": ["B01"]})
    assert emma.load_splits(splits) == {"All": ["B01", "B02"], "Train": ["B01"]}


def test_bad_records_are_rejected():
    with pytest.raises(emma.EmmaError):
        emma.parse_record({"title": "no materials"})
    raw = raw_record()
    raw["materials"] = np.zeros(10, dtype=np.float32)
    with pytest.raises(emma.EmmaError, match="shape"):
        emma.parse_record(raw)
    raw = raw_record()
    raw["dimensions"] = [(1.0, 2.0)]
    with pytest.raises(emma.EmmaError, match="triple"):
        emma.parse_record(raw)


def test_mass_bands():
    assert [emma.mass_band(kg) for kg in (0.005, 0.01, 0.5, 1.0, 9.99, 10.0, 500.0)] == [
        "under 10 g", "10-100 g", "100 g-1 kg", "1-10 kg", "1-10 kg", "over 10 kg", "over 10 kg"]
    with pytest.raises(emma.EmmaError):
        emma.mass_band(float("nan"))


def test_training_records_skip_other_splits_benchmark_objects_and_filled_mass(tmp_path):
    from physest.datasets import abo
    benchmark_id = next(iter(abo.load_abo500()))          # a real ABO-500 id (ships with the repo)
    path = write_fdd(tmp_path / "emma.fdd", {
        "TRAIN00001": raw_record(mass=1.0),
        "VAL0000001": raw_record(mass=1.0),                # EMMa's validation split
        benchmark_id: raw_record(mass=1.0),                # in EMMa's Train split, but a benchmark object
        "FILLED0001": raw_record(mass=1.0, mass_filled=True)})
    splits = write_fdd(tmp_path / "splits.fdd", {
        "Train": ["TRAIN00001", benchmark_id, "FILLED0001"], "Val": ["VAL0000001"]})
    assert [r.asin for r in emma.iter_training_records(path, splits)] == ["TRAIN00001"]
    kept = [r.asin for r in emma.iter_training_records(path, splits, listed_mass_only=False)]
    assert kept == ["TRAIN00001", "FILLED0001"]
