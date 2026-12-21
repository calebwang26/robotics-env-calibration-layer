"""B32: near-copy removal & scoring helpers (no data, no model)."""
import numpy as np

from physest.estimator import b32


def rows_and_embeddings():
    emb = {"b1": np.array([1.0, 0.0]), "r_photo": np.array([0.99, 0.05]), "r_far": np.array([0.0, 1.0]),
           "r_title": np.array([0.0, 1.0])}
    bench = [{"item_id": "b1", "name": "Acme Kettle 2L"}]
    rows = [{"item_id": "r_photo", "name": "other title"}, {"item_id": "r_far", "name": "other title"},
            {"item_id": "r_title", "name": " Acme Kettle 2L "}]
    return rows, bench, emb


def test_copies_finds_photo_and_title_matches_only():
    rows, bench, emb = rows_and_embeddings()
    assert b32.copies(rows, bench, emb) == {"r_photo": "photo", "r_title": "title"}


def test_drop_all_keeps_the_rest_and_reports(tmp_path, monkeypatch):
    rows, bench, emb = rows_and_embeddings()
    monkeypatch.setattr(b32, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(b32, "REMOVED_JSON", str(tmp_path / "removed.json"))
    a, b, c, d = b32.drop_all(rows, [], [], rows[:1], bench, emb)
    assert [r["item_id"] for r in a] == ["r_far"] and b == [] and c == [] and d == []
    assert (tmp_path / "removed.json").exists()


def test_flat_maps_a_version_and_drops_error_dicts():
    rec = {"set": "test", "id": "x", "true": 1.0, "estimator_size": [1, 0.5, 2], "direct_size": {"error": "e"},
           "c1_size": [1, 0.5, 2], "estimator_nosize": None}
    flat = b32._flat([rec], "size")[0]
    assert flat["estimator"] == [1, 0.5, 2] and flat["direct"] is None and flat["c1"] == [1, 0.5, 2]
