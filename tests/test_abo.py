"""Tests for the ABO loader (tracker item B1).

Everything runs on small hand-written listings in the same shape as ABO's real
files. No network & no downloaded data are needed.

Run with: uv run python -m pytest
"""

import gzip
import json
import re
from pathlib import Path

import pytest

from physest.datasets import abo
from physest.datasets.abo import (Limits, all_text, build_table, format_report, load_abo500,
                              parse_listing, pick_text, read_csv, read_listings, to_kg,
                              to_m, training_rows, write_csv)
from physest.datasets.abo_download import check_size, listing_files


def listing(item_id="A1", weight=(2.0, "kilograms"), dims=((0.5, "meters"),) * 3, **extra):
    """A minimal ABO product. dims are (length, width, height) as (value, unit)."""
    d = {
        "item_id": item_id,
        "domain_name": "amazon.com",
        "product_type": [{"value": "CHAIR"}],
        "item_name": [{"language_tag": "de_DE", "value": "Stuhl"},
                      {"language_tag": "en_US", "value": "Chair"}],
        "main_image_id": "img_" + item_id,
    }
    if weight is not None:
        d["item_weight"] = [{"value": weight[0], "unit": weight[1],
                             "normalized_value": {"value": -1, "unit": "pounds"}}]
    if dims is not None:
        d["item_dimensions"] = {
            k: {"value": v, "unit": u, "normalized_value": {"value": -1, "unit": "inches"}}
            for k, (v, u) in zip(("length", "width", "height"), dims)}
    d.update(extra)
    return d


# ---- unit conversion --------------------------------------------------------

@pytest.mark.parametrize("value,unit,kg", [
    (1, "kilograms", 1.0),
    (250, "grams", 0.25),
    (500, "milligrams", 0.0005),
    (1, "pounds", 0.45359237),
    (16, "ounces", 0.45359237),   # 16 oz is exactly 1 lb
    (2.2046226218, "pounds", 1.0),
])
def test_to_kg(value, unit, kg):
    assert to_kg(value, unit) == pytest.approx(kg, rel=1e-9)


@pytest.mark.parametrize("value,unit,m", [
    (1, "meters", 1.0),
    (30, "centimeters", 0.3),
    (5, "millimeters", 0.005),
    (2000, "micrometer", 0.002),
    (1, "inches", 0.0254),
    (12, "inches", 0.3048),       # 12 in is exactly 1 ft
    (1, "feet", 0.3048),
])
def test_to_m(value, unit, m):
    assert to_m(value, unit) == pytest.approx(m, rel=1e-9)


def test_unknown_units_raise_instead_of_guessing():
    with pytest.raises(KeyError):
        to_kg(1, "stone")
    with pytest.raises(KeyError):
        to_m(1, "yards")
    with pytest.raises(KeyError):
        to_kg(1, None)


def test_every_unit_seen_in_abo_is_covered():
    """The unit names found in the real download (Dec 2026)."""
    assert {"grams", "pounds", "kilograms", "ounces", "milligrams"} <= set(abo.WEIGHT_TO_KG)
    assert {"inches", "centimeters", "millimeters", "micrometer", "meters",
            "feet"} <= set(abo.LENGTH_TO_M)


# ---- parsing one listing ----------------------------------------------------

def test_parse_converts_to_si_and_computes_density():
    d = listing(weight=(11, "pounds"),
                dims=((20, "inches"), (50, "centimeters"), (250, "millimeters")),
                material=[{"language_tag": "en_US", "value": "Oak"},
                          {"language_tag": "en_US", "value": "Steel"},
                          {"language_tag": "fr_FR", "value": "Chêne"}],
                color=[{"language_tag": "en_US", "value": "Brown"}])
    row, reason = parse_listing(d)
    assert reason is None
    assert row["weight_kg"] == pytest.approx(11 * 0.45359237)
    assert (row["length_m"], row["width_m"], row["height_m"]) == pytest.approx((0.508, 0.5, 0.25))
    assert row["bbox_volume_m3"] == pytest.approx(0.508 * 0.5 * 0.25)
    assert row["density_kg_m3"] == pytest.approx(11 * 0.45359237 / (0.508 * 0.5 * 0.25))
    # Identity & text fields.
    assert row["item_id"] == "A1" and row["product_type"] == "CHAIR"
    assert row["name"] == "Chair"                 # US English preferred over German
    assert row["main_image_id"] == "img_A1"
    assert row["material"] == "Oak | Steel"       # English values only, in order
    assert row["color"] == "Brown" and row["fabric_type"] == ""


def test_parse_uses_raw_value_not_abos_normalized_value():
    """The fixture's normalized_value is a nonsense -1; it must be ignored."""
    row, _ = parse_listing(listing(weight=(2.0, "kilograms")))
    assert row["weight_kg"] == 2.0


def test_parse_accepts_product_type_as_plain_string_or_missing():
    assert parse_listing(listing(product_type="LAMP"))[0]["product_type"] == "LAMP"
    d = listing()
    del d["product_type"]
    assert parse_listing(d)[0]["product_type"] == "UNKNOWN"


OK = ((0.5, "meters"),) * 3  # with 2 kg this is 16 kg/m^3: inside every limit

DROP_CASES = [
    ("no weight field", listing(weight=None), "no item weight"),
    ("empty weight list", listing(item_weight=[]), "no item weight"),
    ("no dimensions", listing(dims=None), "missing a dimension"),
    ("height missing", listing(item_dimensions={
        "length": {"value": 1, "unit": "meters"}, "width": {"value": 1, "unit": "meters"}}),
     "missing a dimension"),
    ("unknown weight unit", listing(weight=(1, "stone")), "unknown unit"),
    ("unknown length unit", listing(dims=((1, "yards"),) * 3), "unknown unit"),
    ("zero weight", listing(weight=(0, "grams")), "zero or negative value"),
    ("negative weight", listing(weight=(-3, "pounds")), "zero or negative value"),
    ("zero dimension", listing(dims=((0.5, "meters"), (0, "meters"), (0.5, "meters"))),
     "zero or negative value"),
    ("0.5 g object", listing(weight=(0.5, "grams")), "weight out of range"),
    ("600 kg object", listing(weight=(600, "kilograms")), "weight out of range"),
    ("0.1 mm side", listing(dims=((0.5, "meters"), (0.1, "millimeters"), (0.5, "meters"))),
     "dimension out of range"),
    ("6 m side", listing(dims=((6, "meters"), (0.5, "meters"), (0.5, "meters"))),
     "dimension out of range"),
    # 5 g in a 1 m cube: 0.005 kg/m^3, far lighter than air.
    ("lighter than air", listing(weight=(5, "grams"), dims=((1, "meters"),) * 3),
     "density out of range"),
    # 400 kg in a 10 cm cube: 400,000 kg/m^3, denser than any material.
    ("denser than osmium", listing(weight=(400, "kilograms"), dims=((10, "centimeters"),) * 3),
     "density out of range"),
    ("no image", listing(main_image_id=None), "no main image"),
]


@pytest.mark.parametrize("d,reason", [c[1:] for c in DROP_CASES], ids=[c[0] for c in DROP_CASES])
def test_broken_listings_are_dropped_with_a_reason(d, reason):
    assert parse_listing(d) == (None, reason)


def test_values_exactly_on_a_limit_are_kept():
    lim = Limits()
    edge = listing(weight=(lim.max_kg, "kilograms"), dims=((lim.max_m, "meters"),) * 3)
    assert parse_listing(edge)[1] is None
    tiny = listing(weight=(lim.min_kg, "kilograms"), dims=((lim.min_m, "meters"),
                                                           (0.01, "meters"), (0.01, "meters")))
    assert parse_listing(tiny)[1] is None


def test_limits_can_be_changed():
    d = listing(weight=(600, "kilograms"), dims=((1, "meters"),) * 3)
    assert parse_listing(d)[1] == "weight out of range"
    assert parse_listing(d, Limits(max_kg=1000))[1] is None


def test_every_drop_reason_is_listed_for_the_report():
    assert {c[2] for c in DROP_CASES} | {"duplicate item id"} == set(abo.REASONS)


# ---- text helpers -----------------------------------------------------------

def test_pick_text_language_preference():
    assert pick_text([{"language_tag": "fr_FR", "value": "a"},
                      {"language_tag": "en_GB", "value": "b"}]) == "b"
    assert pick_text([{"language_tag": "fr_FR", "value": "a"}]) == "a"
    assert pick_text(None) == "" and pick_text([]) == ""


def test_all_text_dedupes_and_falls_back_to_other_languages():
    assert all_text([{"language_tag": "en_US", "value": "Wood"},
                     {"language_tag": "en_IN", "value": "Wood"}]) == "Wood"
    assert all_text([{"language_tag": "ja_JP", "value": "木"}]) == "木"
    assert all_text(None) == ""


# ---- whole table, duplicates & the ABO-500 benchmark ------------------------

def small_dataset():
    return [
        listing("A1"),
        listing("A2", weight=(1, "pounds")),
        listing("A1", domain_name="amazon.co.uk"),    # same product, other marketplace
        listing("B500", domain_name="amazon.de"),     # a benchmark object
        listing("A3", weight=None),
        listing("A4", weight=(0, "grams")),
        listing("A5", dims=None, weight=None),
    ]


def test_build_table_counts_and_dedupes():
    rows, counts = build_table(small_dataset(), abo500={"B500": "test"})
    assert [r["item_id"] for r in rows] == ["A1", "A2", "B500"]
    assert rows[0]["domain_name"] == "amazon.com"     # the first listing wins
    assert counts["total"] == 7 and counts["kept"] == 3
    assert counts["has weight"] == 5 and counts["has all dimensions"] == 6
    assert counts["duplicate item id"] == 1
    assert counts["no item weight"] == 2 and counts["zero or negative value"] == 1
    # Every listing is either kept or counted under exactly one reason.
    assert counts["kept"] + sum(counts[r] for r in abo.REASONS) == counts["total"]


def test_abo500_objects_are_marked_and_excluded_from_training():
    rows, _ = build_table(small_dataset(), abo500={"B500": "test"})
    assert {r["item_id"]: r["abo500_split"] for r in rows} == {"A1": "", "A2": "", "B500": "test"}
    assert [r["item_id"] for r in training_rows(rows)] == ["A1", "A2"]


def test_abo500_match_ignores_the_marketplace():
    """A1 is first seen on amazon.com; marking it must not depend on that."""
    rows, _ = build_table(small_dataset(), abo500={"A1": "train"})
    assert [r["item_id"] for r in training_rows(rows)] == ["A2", "B500"]


def test_packaged_abo500_list_is_the_300_100_100_split():
    ids = load_abo500()
    assert len(ids) == 500
    by_split = {s: sum(1 for v in ids.values() if v == s) for s in ("train", "val", "test")}
    assert by_split == {"train": 300, "val": 100, "test": 100}
    # Plain item ids: no marketplace suffix left over from the scene names.
    assert all(len(i) == 10 and "_" not in i for i in ids)
    # The object NeRF2Physics' README uses as its example scene is on the list.
    assert "B075YQXRBS" in ids


def test_build_table_uses_the_packaged_list_by_default():
    some_id = sorted(load_abo500())[0]
    rows, _ = build_table([listing(some_id), listing("A1")])
    assert [r["item_id"] for r in training_rows(rows)] == ["A1"]


# ---- files: reading listings, writing & reading the table, the report ---------

def test_read_listings_and_csv_round_trip(tmp_path):
    folder = tmp_path / "listings" / "metadata"
    folder.mkdir(parents=True)
    data = small_dataset()
    for name, part in (("listings_0.json.gz", data[:4]), ("listings_1.json.gz", data[4:])):
        with gzip.open(folder / name, "wt", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(d) for d in part) + "\n")
    (folder / "notes.txt").write_text("ignored")

    files = listing_files(str(tmp_path))
    # Path(...).name, not split("/"): Windows joins paths with a backslash.
    assert [Path(f).name for f in files] == ["listings_0.json.gz", "listings_1.json.gz"]
    rows, counts = build_table(read_listings(files), abo500={"B500": "val"})
    assert counts["total"] == 7 and len(rows) == 3

    out = tmp_path / "out" / "table.csv"
    write_csv(rows, str(out))
    assert read_csv(str(out)) == rows                 # floats survive exactly
    assert out.read_text().splitlines()[0].split(",") == abo.COLUMNS


def test_listing_files_on_a_missing_folder_is_empty(tmp_path):
    assert listing_files(str(tmp_path)) == []


def test_report_shows_the_key_numbers():
    rows, counts = build_table(small_dataset(), abo500={"B500": "test"})
    text = format_report(rows, counts)
    assert re.search(r"listings in ABO +7\b", text)
    assert re.search(r"training rows +2\b", text)
    assert "(train 0, val 0, test 1; excluded from training)" in text
    assert re.search(r"duplicate item id +1\b", text)
    assert "CHAIR" in text and "density (kg/m^3)" in text


def test_report_handles_an_empty_table():
    rows, counts = build_table([listing(weight=None)], abo500={})
    assert "no training rows" in format_report(rows, counts)


# ---- download guard ---------------------------------------------------------

def test_download_refuses_archives_over_the_limit():
    check_size(87_480_320, max_mb=500)                # the real listings archive: fine
    with pytest.raises(SystemExit, match="over the 500 MB limit"):
        check_size(3_253_381_120, max_mb=500)         # the small-images archive: refused
