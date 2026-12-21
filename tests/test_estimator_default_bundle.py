"""Which bundle predict() loads (owner's decision, 2026-12-20): the ABO +
image2mass bundle by default, the ABO-only one when that is not on disk, & a
note in every estimate saying which. Made-up heads only; no real weights."""

import json
import os
import shutil

import pytest
from PIL import Image

from physest.estimator import predict as predict_module
from physest.estimator.predict import HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, Predictor, default_bundle
from physest.search.fallback import learned_mass
from physest.search.types import ObjectQuery
from tests.test_estimator_v2 import FakeEncoder, checkpoint_dir  # noqa: F401  (a pytest fixture)

RESTRICTION = "trained on image2mass: non-commercial research use only; never commit or upload"


@pytest.fixture
def folders(tmp_path, monkeypatch, checkpoint_dir):  # noqa: F811
    """Two bundle folders standing in for the real ones: `abo` (a plain
    bundle) & `combined` (the same heads, marked with the restriction the way
    run_image2mass marks them). Neither exists until a test asks for it."""
    source, _, _, val, emb = checkpoint_dir
    abo, combined = tmp_path / "abo", tmp_path / "combined"
    monkeypatch.setattr(predict_module, "ABO_DIR", str(abo))
    monkeypatch.setattr(predict_module, "COMBINED_DIR", str(combined))
    monkeypatch.setattr(predict_module, "DEFAULT_DIR", str(combined))
    monkeypatch.setattr(predict_module, "BUNDLE_NAMES", {str(abo): "ABO only", str(combined): "ABO + image2mass"})
    monkeypatch.setattr(predict_module, "_predictors", {})

    def make(which):
        target = {"abo": abo, "combined": combined}[which]
        shutil.copytree(source, target)
        if which == "combined":
            for name in (HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE):
                path = target / (name + ".json")
                saved = json.loads(path.read_text())
                saved["info"] = {"restriction": RESTRICTION}
                path.write_text(json.dumps(saved))
        return str(target)
    return make, val[0], emb


def estimate(predictor, row, emb):
    dims = (row["length_m"], row["width_m"], row["height_m"])
    return predictor.predict("never_opened.jpg", dims, embedding=emb[row["item_id"]])


def test_the_combined_bundle_is_used_when_it_is_on_disk_and_says_it_is_non_commercial(folders):
    make, row, emb = folders
    make("abo")
    combined = make("combined")
    assert default_bundle() == (combined, "")
    predictor = Predictor()
    assert predictor.checkpoint_dir == combined and predictor.restriction == RESTRICTION
    note = estimate(predictor, row, emb).params["mass"].note
    assert "Bundle: ABO + image2mass" in note and "non-commercial research use only" in note
    assert "FALLBACK" not in note
    # The photo-only path carries the same label.
    sizeless = predictor.predict("never_opened.jpg", None, embedding=emb[row["item_id"]])
    assert "non-commercial research use only" in sizeless.params["mass"].note


def test_falls_back_to_abo_only_with_a_clear_note_when_the_combined_bundle_is_missing(folders):
    make, row, emb = folders
    abo = make("abo")
    folder, why = default_bundle()
    assert folder == abo and why.startswith("FALLBACK") and "run_image2mass" in why
    predictor = Predictor()
    assert predictor.checkpoint_dir == abo and predictor.restriction == ""
    mass = estimate(predictor, row, emb).params["mass"]
    assert "Bundle: ABO only" in mass.note and "FALLBACK: the default bundle (ABO + image2mass) is not at" in mass.note
    assert "non-commercial" not in mass.note
    # Only the note differs from loading the ABO folder by name: same numbers.
    named = estimate(Predictor(abo), row, emb).params["mass"]
    assert (mass.mean, mass.std, mass.source) == (named.mean, named.std, named.source)
    assert "FALLBACK" not in named.note and "Bundle: ABO only" in named.note


def test_a_half_written_combined_bundle_does_not_count(folders):
    make, _, _ = folders
    abo = make("abo")
    combined = make("combined")
    os.remove(os.path.join(combined, "familiarity.json"))
    assert default_bundle()[0] == abo


def test_neither_bundle_on_disk_names_both_build_commands(folders):
    with pytest.raises(FileNotFoundError, match="run_v2 --save") as info:
        Predictor()
    assert "run_image2mass" in str(info.value)


def test_naming_a_missing_folder_still_says_how_to_make_it(folders, tmp_path):
    with pytest.raises(FileNotFoundError, match="run_v2 --save"):
        Predictor(str(tmp_path / "elsewhere"))
    with pytest.raises(FileNotFoundError, match="run_image2mass"):
        Predictor(predict_module.COMBINED_DIR)


def test_the_search_fallback_picks_up_the_default_and_passes_the_note_through(folders, tmp_path):
    make, row, emb = folders
    make("abo")
    photo = str(tmp_path / "thing.jpg")
    Image.new("RGB", (8, 8), "white").save(photo)
    query = ObjectQuery(id="thing", image_paths=(photo,),
                        dimensions_m=(row["length_m"], row["width_m"], row["height_m"]))

    def ask():
        # learned_mass names no folder, so predict() chooses. The encoder is
        # swapped for a stand-in so the test loads no real model.
        predict_module._predictors.clear()
        predict_module._predictors[None] = Predictor(encoder=FakeEncoder({photo: emb[row["item_id"]]}))
        return learned_mass(query)

    mass, problem = ask()
    assert problem == "" and "FALLBACK" in mass.note and "Bundle: ABO only" in mass.note
    make("combined")
    mass, problem = ask()
    assert problem == "" and "Bundle: ABO + image2mass" in mass.note and "non-commercial" in mass.note


def test_search_fallback_with_no_bundle_at_all_gives_no_mass_and_a_note(folders, tmp_path):
    photo = str(tmp_path / "thing.jpg")
    Image.new("RGB", (8, 8), "white").save(photo)
    with pytest.warns(RuntimeWarning, match="NO WEIGHT GUESS"):       # said out loud, not only in a note
        mass, problem = learned_mass(ObjectQuery(id="thing", image_paths=(photo,)))
    assert mass is None and problem.startswith("NO WEIGHT GUESS")
    assert "not available" in problem and "run_image2mass" in problem and "run_v2 --save" in problem
