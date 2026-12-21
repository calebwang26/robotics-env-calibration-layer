"""Tests for the shared estimate format (tracker item C1).

Run with: uv run python -m pytest
"""

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest

from envs.push_box import PARAM_NAMES
from estimates import (FORMAT_VERSION, KNOWN_UNITS, READABLE_VERSIONS, SOURCES, EstimateError,
                       ObjectEstimate, ParamEstimate, from_dict, load, save, to_dict)
from estimates.theta import from_theta, to_theta


def example():
    """A complete, valid estimate used as the starting point of most tests."""
    return ObjectEstimate(
        id="mug_01",
        label="blue ceramic coffee mug",
        dimensions_m=(0.12, 0.08, 0.095),
        params={
            "mass": ParamEstimate(0.34, 0.02, "kg", "exact_match", "https://example.com/mug"),
            "friction": ParamEstimate(0.45, 0.15, "dimensionless", "material_table"),
            "com_x": ParamEstimate(0.0, 0.01, "m", "default"),
            "com_y": ParamEstimate(0.0, 0.01, "m", "default"),
            # A parameter outside theta, to check the format is extensible.
            "hinge_limit": ParamEstimate(1.57, 0.1, "rad", "near_match"),
        },
    )


def bad(change):
    """The example as a dict, with `change(d)` applied to break one thing."""
    d = copy.deepcopy(to_dict(example()))
    change(d)
    return d


# ---- round trip -----------------------------------------------------------

def test_save_load_round_trip(tmp_path):
    path = tmp_path / "mug.json"
    save(example(), path)
    assert load(path) == example()
    # The file itself is plain JSON carrying the version field.
    assert json.loads(path.read_text())["version"] == FORMAT_VERSION


def test_round_trip_with_optional_fields_absent(tmp_path):
    est = ObjectEstimate(id="bare")  # no label, no dimensions, no params
    save(est, tmp_path / "bare.json")
    assert load(tmp_path / "bare.json") == est


def test_label_and_dimensions_may_be_omitted_from_the_file():
    d = bad(lambda d: (d.pop("label"), d.pop("dimensions_m")))
    est = from_dict(d)
    assert est.label == "" and est.dimensions_m is None


def test_readme_example_is_valid():
    """The worked example in the docs must load, so the docs can't go stale."""
    text = (Path(__file__).parent.parent / "estimates" / "README.md").read_text(encoding="utf-8")
    block = re.search(r"```json\n(.*?)```", text, re.S).group(1)
    est = from_dict(json.loads(block))
    assert est.id == "mug_01" and set(PARAM_NAMES) <= set(est.params)


# ---- validation: each case must fail with a message naming the problem ----

def _set(name, key, value):
    return lambda d: d["params"][name].__setitem__(key, value)


def _drop(name, key):
    return lambda d: d["params"][name].pop(key)


BAD_CASES = [
    ("negative std", _set("mass", "std", -0.1), r"params\['mass'\].*std must be >= 0"),
    ("nan std", _set("mass", "std", float("nan")), r"params\['mass'\].*std must be finite"),
    ("infinite mean", _set("mass", "mean", float("inf")), r"mean must be finite"),
    ("text mean", _set("mass", "mean", "0.3"), r"mean must be a number"),
    ("boolean std", _set("mass", "std", True), r"std must be a number"),
    ("missing std", _drop("mass", "std"), r"params\['mass'\]: std is missing"),
    ("missing mean", _drop("mass", "mean"), r"mean is missing"),
    ("missing units", _drop("mass", "units"), r"params\['mass'\]: units is missing"),
    ("empty units", _set("hinge_limit", "units", "  "), r"units is missing"),
    ("wrong units for a shared parameter", _set("mass", "units", "g"),
     r"params\['mass'\]: units must be 'kg', got 'g'"),
    ("unknown source", _set("friction", "source", "vibes"), r"unknown source 'vibes'"),
    ("missing source", _drop("friction", "source"), r"source is missing"),
    ("non-text reference", _set("mass", "reference", 5), r"reference must be text"),
    ("misspelled parameter field", _set("mass", "stdev", 0.1), r"unknown field\(s\): stdev"),
    ("parameter is not an object", lambda d: d["params"].__setitem__("mass", 0.34),
     r"params\['mass'\] must be a JSON object"),
    ("missing version", lambda d: d.pop("version"), r"missing 'version'"),
    ("unsupported version", lambda d: d.__setitem__("version", 99), r"unsupported version 99"),
    ("version 0", lambda d: d.__setitem__("version", 0), r"unsupported version 0"),
    ("version as text", lambda d: d.__setitem__("version", "2"), r"unsupported version '2'"),
    ("version true", lambda d: d.__setitem__("version", True), r"unsupported version True"),
    ("note not text", lambda d: d["params"]["mass"].__setitem__("note", 5), r"params\['mass'\]: note must be text"),
    ("missing id", lambda d: d.pop("id"), r"missing 'id'"),
    ("empty id", lambda d: d.__setitem__("id", ""), r"id must be a non-empty string"),
    ("missing params", lambda d: d.pop("params"), r"missing 'params'"),
    ("misspelled object field", lambda d: d.__setitem__("lable", "x"), r"unknown field\(s\): lable"),
    ("two dimensions", lambda d: d.__setitem__("dimensions_m", [0.1, 0.2]),
     r"dimensions_m must be 3 numbers"),
    ("zero dimension", lambda d: d.__setitem__("dimensions_m", [0.1, 0.0, 0.2]),
     r"dimensions_m entries must be > 0"),
    ("non-text label", lambda d: d.__setitem__("label", 7), r"label must be text"),
]


@pytest.mark.parametrize("change,message", [c[1:] for c in BAD_CASES],
                         ids=[c[0] for c in BAD_CASES])
def test_bad_input_is_rejected(change, message):
    with pytest.raises(EstimateError, match=message):
        from_dict(bad(change))


def test_top_level_must_be_an_object():
    with pytest.raises(EstimateError, match="must be a JSON object"):
        from_dict([to_dict(example())])


def test_bad_values_are_rejected_when_built_in_code_too():
    """Validation isn't only for files: Part A & B build these objects directly."""
    with pytest.raises(EstimateError, match="std must be >= 0"):
        ParamEstimate(1.0, -1.0, "kg", "measured")
    with pytest.raises(EstimateError, match="unknown source"):
        ParamEstimate(1.0, 0.1, "kg", "guess")
    with pytest.raises(EstimateError, match="units is missing"):
        ParamEstimate(1.0, 0.1, "", "measured")
    with pytest.raises(EstimateError, match="units must be 'kg'"):
        ObjectEstimate(id="x", params={"mass": ParamEstimate(340, 20, "g", "measured")})


def test_load_reports_the_file_name(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(bad(_set("mass", "std", -1))))
    with pytest.raises(EstimateError, match=r"broken\.json.*std must be >= 0"):
        load(path)
    path.write_text("{not json")
    with pytest.raises(EstimateError, match=r"broken\.json: not valid JSON"):
        load(path)


def test_every_source_is_accepted_and_zero_std_is_allowed():
    for source in SOURCES:
        assert ParamEstimate(1.0, 0.0, "kg", source).source == source


# ---- format version 2: note, similar_material, & reading version 1 ---------


def test_files_are_written_as_version_2():
    assert FORMAT_VERSION == 2 and READABLE_VERSIONS == (1, 2)
    d = to_dict(example())
    assert d["version"] == 2
    assert all("note" in p for p in d["params"].values())


def test_note_round_trips(tmp_path):
    est = ObjectEstimate(id="x", params={
        "friction": ParamEstimate(0.4, 0.1, "dimensionless", "material_table",
                                  reference="https://example.com/table",
                                  note="kinetic, dry, any counter-surface; grade C"),
        "mass": ParamEstimate(1.0, 0.1, "kg", "measured"),   # no note
    })
    path = tmp_path / "x.json"
    save(est, path)
    back = load(path)
    assert back == est
    assert back.params["friction"].note == "kinetic, dry, any counter-surface; grade C"
    assert back.params["mass"].note is None
    assert json.loads(path.read_text())["params"]["mass"]["note"] is None


def test_note_defaults_to_none_and_must_be_text():
    assert ParamEstimate(1.0, 0.1, "kg", "measured").note is None
    # Positional use from before version 2 (mean, std, units, source, reference) still works.
    assert ParamEstimate(1.0, 0.1, "kg", "measured", "https://example.com").note is None
    with pytest.raises(EstimateError, match="note must be text"):
        ParamEstimate(1.0, 0.1, "kg", "measured", note=3)


def test_similar_material_source_is_accepted():
    assert "similar_material" in SOURCES
    p = ParamEstimate(0.5, 0.2, "dimensionless", "similar_material", note="from plywood & MDF")
    est = ObjectEstimate(id="x", params={"friction": p})
    assert from_dict(to_dict(est)) == est


def version_1_dict():
    """A file exactly as version 1 code wrote it: version 1, no note keys."""
    d = to_dict(example())
    d["version"] = 1
    for p in d["params"].values():
        del p["note"]
    return d


def test_version_1_file_still_loads(tmp_path):
    d = version_1_dict()
    est = from_dict(d)
    # Same content as the version 2 object; every note is simply absent.
    assert est == example()
    assert all(p.note is None for p in est.params.values())
    # From disk too, & saving it again upgrades the file to version 2.
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(d))
    save(load(old), new)
    assert json.loads(new.read_text())["version"] == 2
    assert load(new) == est


def test_version_1_file_is_still_checked():
    d = version_1_dict()
    d["params"]["mass"]["std"] = -1
    with pytest.raises(EstimateError, match="std must be >= 0"):
        from_dict(d)
    # `note` did not exist in version 1, so there it is an unknown field.
    d = version_1_dict()
    d["params"]["mass"]["note"] = "hello"
    with pytest.raises(EstimateError, match=r"unknown field\(s\): note"):
        from_dict(d)


def test_every_inertia_term_has_fixed_units():
    names = [f"inertia_{a}" for a in ("xx", "yy", "zz", "xy", "xz", "yz")]
    assert {KNOWN_UNITS[n] for n in names} == {"kg*m^2"}
    # Off-diagonal terms may be negative; the wrong units are refused.
    good = ObjectEstimate(id="x", params={"inertia_xy": ParamEstimate(-1e-4, 1e-5, "kg*m^2",
                                                                      "geometry")})
    assert from_dict(to_dict(good)) == good
    for name in names:
        with pytest.raises(EstimateError, match=r"units must be 'kg\*m\^2'"):
            ObjectEstimate(id="x", params={name: ParamEstimate(1.0, 0.1, "g*cm^2", "geometry")})


# ---- theta conversion -----------------------------------------------------

def test_shared_units_cover_every_theta_parameter():
    assert set(PARAM_NAMES) <= set(KNOWN_UNITS)


def test_to_theta_follows_param_names_order():
    mean, std = to_theta(example())
    expect = {"friction": (0.45, 0.15), "mass": (0.34, 0.02),
              "com_x": (0.0, 0.01), "com_y": (0.0, 0.01)}
    assert mean.tolist() == [expect[n][0] for n in PARAM_NAMES]
    assert std.tolist() == [expect[n][1] for n in PARAM_NAMES]


def test_to_theta_needs_every_theta_parameter():
    params = dict(example().params)
    del params["friction"], params["com_y"]
    with pytest.raises(EstimateError, match="no estimate for: friction, com_y"):
        to_theta(ObjectEstimate(id="mug_01", params=params))


def test_from_theta_writes_calibrated_values_back(tmp_path):
    base = example()
    theta = np.array([0.61, 0.52, 0.004, -0.007], dtype=np.float32)  # as the editor returns
    std = np.array([0.03, 0.01, 0.002, 0.002], dtype=np.float32)
    out = from_theta(base, theta, std)

    # The numbers come back out in the same order...
    mean2, std2 = to_theta(out)
    assert np.allclose(mean2, theta) and np.allclose(std2, std)
    for name in PARAM_NAMES:
        assert out.params[name].source == "calibration"
        assert out.params[name].units == KNOWN_UNITS[name]
    # ...identity & parameters outside theta are kept, & base is untouched.
    assert (out.id, out.label, out.dimensions_m) == (base.id, base.label, base.dimensions_m)
    assert out.params["hinge_limit"] == base.params["hinge_limit"]
    assert base.params["mass"].source == "exact_match"
    # The result must still be writable as JSON (no numpy scalars left inside).
    save(out, tmp_path / "cal.json")
    assert load(tmp_path / "cal.json") == out


def test_from_theta_can_start_from_an_empty_object():
    out = from_theta(ObjectEstimate(id="box_7"), [0.5, 1.0, 0.0, 0.0], [0.1] * 4,
                     source="default")
    assert set(out.params) == set(PARAM_NAMES)
    assert out.params["mass"].mean == [0.5, 1.0, 0.0, 0.0][PARAM_NAMES.index("mass")]


def test_from_theta_rejects_wrong_shape_and_bad_values():
    with pytest.raises(EstimateError, match="shape"):
        from_theta(example(), [0.5, 1.0, 0.0], [0.1] * 4)
    with pytest.raises(EstimateError, match="std must be >= 0"):
        from_theta(example(), [0.5, 1.0, 0.0, 0.0], [0.1, -0.1, 0.1, 0.1])
    with pytest.raises(EstimateError, match="unknown source"):
        from_theta(example(), [0.5, 1.0, 0.0, 0.0], [0.1] * 4, source="cma")
