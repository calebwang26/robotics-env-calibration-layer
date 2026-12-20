"""Tests for the EMMa counts (eval/emma/stats.py) on made-up records.

No EMMa data here: records are built by the helper in tests/test_emma.py.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

from eval.emma import stats
from physest import materials
from physest.datasets import emma
from tests.test_emma import raw_record, write_fdd


def rec(**kwargs):
    return emma.parse_record(raw_record(**kwargs))


# ---- the mapping file ----------------------------------------------------------
def test_material_map_covers_all_182_nodes_and_names_real_materials():
    mapping = stats.load_material_map()
    assert set(mapping) == set(emma.TAXONOMY)
    for node, (material, kind) in mapping.items():
        assert kind in stats.KINDS
        assert (material is None) == (kind == "none")
        if material:
            assert materials.lookup(material).name == material
    assert mapping["Stainless Steel"] == ("stainless_steel", "exact")
    assert mapping["Teak"] == ("wood", "family")
    assert mapping["Metal"] == (None, "none")       # no generic metal in our table


def test_material_map_errors_are_loud(tmp_path):
    good = open(stats.MAP_PATH).read().splitlines()
    cases = {"twice": good + [good[1]],
             "unknown node": good + ["Unobtainium,steel,exact,made up"],
             "not a table name": [good[0]] + [line.replace(",abs,", ",absx,") for line in good[1:]],
             "missing": good[:-1]}
    for name, lines in cases.items():
        path = tmp_path / f"{name}.csv"
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(stats.MapError):
            stats.load_material_map(path)


# ---- which records of a partial download can be read -----------------------------
def test_arrived_keys_keeps_only_records_fully_inside_arrived_chunks():
    index = {"a": (0, 50), "b": (50, 100), "c": (150, 40), "d": (250, 10)}   # chunks of 100 bytes
    assert stats.arrived_keys(index, {0}, 100) == ["a"]            # b straddles chunks 0 & 1
    assert stats.arrived_keys(index, {0, 1}, 100) == ["a", "b", "c"]
    assert stats.arrived_keys(index, {0, 1, 2}, 100, first_chunk=1) == ["c", "d"]
    assert stats.arrived_keys(index, {0, 1, 2}, 100, last_chunk=0) == ["a"]


# ---- the tally -------------------------------------------------------------------
def test_counts_separate_listed_from_model_filled_mass():
    tally = stats.Stats()
    tally.add(rec(mass=1.0), "Train")                               # listed, with item size
    tally.add(rec(mass=1.0, mass_filled=True), "Train")             # the model's guess
    tally.add(rec(mass=0.01, dimensions=None, package=(1, 2, 3)), "Val")
    tally.add(rec(mass=50.0, dimensions=None, seller_known=()), "Test")
    r = tally.report()
    c = r["counts"]
    assert r["records"] == 4 and r["by_split"] == {"Train": 2, "Val": 1, "Test": 1}
    assert c["has_mass_value"] == 4 and c["mass_listed"] == 3 and c["mass_filled"] == 1
    assert c["item_dims"] == 2 and c["package_dims"] == 1 and c["any_dims"] == 3
    assert c["mass_listed+item_dims"] == 1 and c["mass_listed+package_dims_only"] == 1
    assert c["seller_materials"] == 3 and c["mass_listed+item_dims+seller_materials"] == 1
    assert r["mass_bands_listed"] == {"under 10 g": 1, "10-100 g": 0, "100 g-1 kg": 1,
                                      "1-10 kg": 0, "over 10 kg": 1}
    assert r["mass_bands_filled"]["100 g-1 kg"] == 1
    assert r["images"]["all"] == 8 and r["images"]["mass_listed+item_dims"] == 2


def test_effective_density_uses_listed_mass_and_single_items_only():
    tally = stats.Stats()
    tally.add(rec(mass=2.0, dimensions=(10, 10, 10)))                    # 1 lb per 500 cubic inches
    tally.add(rec(mass=2.0, dimensions=(10, 10, 10), mass_filled=True))   # not counted
    r = tally.report()
    expected = 2.0 * emma.LB_TO_KG / (1000 * emma.INCH_TO_M ** 3)
    assert r["density_item"]["n"] == 1
    assert r["density_item"]["p50"] == pytest.approx(expected)


def test_material_counts_use_leaves_and_our_table_names():
    tally = stats.Stats()
    # one clean single-material listing: Metal > Alloy > Steel > Stainless Steel
    tally.add(rec(labelled=("Metal", "Alloy", "Steel", "Stainless Steel"),
                  seller_known=("Alloy", "Steel", "Stainless Steel")))
    # two materials: stainless steel & (via the family rule) wood
    tally.add(rec(labelled=("Metal", "Alloy", "Steel", "Stainless Steel", "Wood", "Hardwood", "Teak"),
                  seller_known=("Alloy", "Steel", "Stainless Steel", "Hardwood", "Teak")))
    # no seller text at all: only the smart-labelled Metal node is set
    tally.add(rec(labelled=("Metal",), seller_known=()))
    r = tally.report()
    assert r["counts"]["seller_materials"] == 2 and r["counts"]["smart_label_only"] == 1
    assert r["leaves_per_listing"] == {1: 1, 2: 1}
    ours = r["our_materials"]
    assert ours["stainless_steel"] == {"any": 2, "only": 1, "only_exact": 1, "only_images": 2,
                                       "only_with_listed_mass_and_size": 1}
    assert ours["wood"]["any"] == 1 and ours["wood"]["only"] == 0
    assert r["nodes"]["Stainless Steel"]["labels"] == 2
    assert r["nodes"]["Metal"]["smart_only"] == 1 and r["nodes"]["Metal"]["smart_labelled"]
    assert r["nodes"]["Teak"]["maps_to"] == "wood" and r["nodes"]["Teak"]["kind"] == "family"


def test_report_is_json_and_text_formats_with_a_scaled_column():
    tally = stats.Stats()
    for _ in range(3):
        tally.add(rec())
    r = json.loads(json.dumps(tally.report()))        # everything must be plain JSON
    text = stats.format_report(r, total=300)
    assert "records read: 3 of 300" in text and "scaled column" in text
    assert stats.scale(3, 3, 300) == 300
    assert "scaled" not in stats.format_report(r)


def test_command_line_on_a_synthetic_partial_file(tmp_path):
    path = write_fdd(tmp_path / "emma.fdd", {f"B{i:02d}": raw_record(mass=0.5 + i) for i in range(6)})
    write_fdd(tmp_path / "splits.fdd", {"All": [f"B{i:02d}" for i in range(6)],
                                        "Train": [f"B{i:02d}" for i in range(6)]})
    (tmp_path / "done").write_text("0\n1\n")            # the first two 1,000-byte chunks arrived
    out = tmp_path / "stats.json"
    run = subprocess.run([sys.executable, "-m", "eval.emma.stats", str(path), str(tmp_path / "splits.fdd"),
                          "--out", str(out), "--done", str(tmp_path / "done"), "--chunk-bytes", "1000"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads(out.read_text())
    assert report["total_records_in_file"] == 6 and report["partial"] is True
    assert 0 < report["records"] < 6 and report["by_split"] == {"Train": report["records"]}
