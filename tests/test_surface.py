"""Tests for the support-surface step (B24): physest/surface/.

Nothing here touches the network or needs an API key. A FakeClient stands in
for the Claude API & returns a reply shaped like the real one; the material
table is the real one that ships in the repo.
"""

import json
import math

import pytest
from PIL import Image

from physest import materials
from physest.search import ledger
from physest.search.cache import Cache, CacheMiss
from physest.surface import (MIN_KNOWN, UNKNOWN_SURFACE, SurfaceCandidate, SurfaceError,
                             SurfaceEstimate, build_request, build_schema,
                             friction_with_surface, identify_surface, parse_surface,
                             surface_friction, vocabulary)
from physest.surface.friction import components, mix

# ---------- fakes ----------


def reply(materials_=(), classes=(), unknown=0.0, visible=True, what="desk top",
          evidence="wood grain"):
    """The JSON the model is asked for, as a dict."""
    return {"surface_visible": visible, "what_it_is": what, "evidence": evidence,
            "materials": [{"material": m, "confidence": c} for m, c in materials_],
            "surface_classes": [{"surface_class": s, "confidence": c} for s, c in classes],
            "unknown_confidence": unknown}


def text_response(payload, stop_reason="end_turn"):
    return {"stop_reason": stop_reason,
            "content": [{"type": "thinking", "thinking": ""},
                        {"type": "text", "text": json.dumps(payload)}],
            "usage": {"input_tokens": 3000, "output_tokens": 300}}


class FakeClient:
    """Counts calls & returns the queued responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        return self.responses.pop(0)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "scene.png"
    Image.new("RGB", (64, 48), (120, 90, 60)).save(path)
    return str(path)


def surface(cands=(), classes=(), unknown=None):
    """A hand-built SurfaceEstimate from (material, confidence) pairs."""
    table = materials.default_table()
    cs = tuple(SurfaceCandidate(m, table.class_of(m), c) for m, c in cands)
    by_class = dict(classes)
    for c in cs:
        by_class[c.surface_class] = max(by_class.get(c.surface_class, 0.0),
                                        sum(x.confidence for x in cs
                                            if x.surface_class == c.surface_class))
    if unknown is None:
        unknown = 1.0 - sum(by_class.values())
    return SurfaceEstimate(candidates=cs, classes=tuple(by_class.items()), unknown=unknown)


# ---------- vocabulary & schema ----------

def test_vocabulary_is_the_tables_own_names():
    table = materials.default_table()
    assert vocabulary() == tuple(sorted(table.materials))
    assert {"wood", "laminate", "glass", "carpet", "concrete", "fabric"} <= set(vocabulary())


def test_schema_constrains_material_and_class_to_enums():
    schema = build_schema()
    item = schema["properties"]["materials"]["items"]
    assert item["properties"]["material"]["enum"] == list(vocabulary())
    cls = schema["properties"]["surface_classes"]["items"]["properties"]["surface_class"]
    assert cls["enum"] == list(materials.SURFACE_CLASSES)
    # Structured output needs every object closed & every field required.
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert item["additionalProperties"] is False


def test_build_request_has_image_prompt_vocabulary_and_schema(photo):
    req = build_request([photo])
    content = req["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    text = content[-1]["text"]
    assert all(name in text for name in ("laminate", "terry_cloth", "rough_mineral"))
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["model"] == "claude-haiku-5-5"
    # One path as a plain string works too.
    assert build_request(photo) == req


def test_build_request_hint_and_mark_change_the_ask(photo):
    plain = build_request([photo])["messages"][0]["content"]
    hinted = build_request([photo], object_hint="the  blue mug")["messages"][0]["content"]
    marked = build_request([photo], mark=(0.5, 0.5))["messages"][0]["content"]
    assert "the blue mug" in hinted[-1]["text"] and "blue mug" not in plain[-1]["text"]
    assert "red circle" in marked[-1]["text"]
    # The mark is drawn on the photo, so the image bytes differ.
    assert marked[0]["source"]["data"] != plain[0]["source"]["data"]


def test_build_request_rejects_bad_input(photo):
    with pytest.raises(ValueError, match="no image_paths"):
        build_request([])
    with pytest.raises(ValueError, match="at most"):
        build_request([photo] * 5)
    with pytest.raises(ValueError, match="inside the image"):
        build_request([photo], mark=(1.2, 0.5))
    with pytest.raises(ValueError, match="fractions"):
        build_request([photo], mark="middle")


def test_large_photo_is_shrunk(tmp_path):
    from physest.surface.identify import MAX_SIDE_PX, _image_block
    import base64
    import io
    path = tmp_path / "big.png"
    Image.new("RGBA", (4000, 2000), (10, 200, 10, 0)).save(path)   # transparent cut-out
    block = _image_block(str(path))
    im = Image.open(io.BytesIO(base64.standard_b64decode(block["source"]["data"])))
    assert max(im.size) == MAX_SIDE_PX and im.mode == "RGB"
    assert im.getpixel((5, 5))[0] > 240   # transparent background became white


# ---------- parse_surface: validation, clamping, vocabulary ----------

def test_parse_good_reply_ranks_and_fills_classes():
    s = parse_surface(reply([("wood", 0.5), ("laminate", 0.3)], [("hard", 0.9)], unknown=0.1))
    assert s.top_materials() == ("wood", "laminate")
    assert s.candidates[0].surface_class == "hard"
    assert s.classes == (("hard", pytest.approx(0.9)),)
    assert s.unknown == pytest.approx(0.1) and s.known == pytest.approx(0.9)
    assert s.best.material == "wood" and s.what_it_is == "desk top"


def test_parse_never_keeps_a_name_the_table_lacks():
    s = parse_surface(reply([("unobtainium", 0.7), ("oak", 0.2)], [], unknown=0.0))
    assert s.top_materials() == ("oak",)
    # The invented name's confidence is not handed to anything else.
    assert s.class_confidence("hard") == pytest.approx(0.2)
    assert s.unknown == pytest.approx(0.8)
    # An invented class is dropped the same way.
    s = parse_surface(reply([], [("slippery", 0.9)], unknown=0.0))
    assert s.classes == () and s.unknown == 1.0


def test_parse_uses_the_tables_name_for_an_alias_and_merges_repeats():
    s = parse_surface(reply([("aluminium", 0.3), ("aluminum", 0.2), ("rug", 0.1)], []))
    assert s.top_materials() == ("aluminum", "carpet")
    assert s.candidates[0].confidence == pytest.approx(0.5)
    assert dict(s.classes) == {"hard": pytest.approx(0.5), "fibrous": pytest.approx(0.1)}


def test_parse_clamps_and_rescales_overconfident_replies():
    s = parse_surface(reply([("glass", 7.0), ("carpet", -2.0)], [("hard", 1.0), ("fibrous", 1.0)],
                            unknown=0.5))
    # glass clamps to 1, carpet to 0 (dropped); hard 1 + fibrous 1 + unknown 0.5 = 2.5
    assert s.top_materials() == ("glass",)
    assert s.candidates[0].confidence == pytest.approx(1 / 2.5)
    assert dict(s.classes) == {"hard": pytest.approx(0.4), "fibrous": pytest.approx(0.4)}
    assert s.unknown == pytest.approx(0.2)
    assert sum(c for _, c in s.classes) + s.unknown == pytest.approx(1.0)


def test_parse_class_is_at_least_its_materials():
    s = parse_surface(reply([("fabric", 0.4), ("terry_cloth", 0.3)], [("fibrous", 0.5)]))
    assert s.class_confidence("fibrous") == pytest.approx(0.7)
    assert s.unknown == pytest.approx(0.3)


def test_parse_unknown_is_a_legitimate_answer():
    s = parse_surface(reply(visible=False, what="", evidence="object fills the frame",
                            materials_=[("wood", 0.9)], classes=[("hard", 0.9)]))
    assert s.candidates == () and s.classes == () and s.unknown == 1.0 and s.best is None
    s = parse_surface(reply([], [], unknown=1.0))
    assert s.unknown == 1.0 and s.known == 0.0
    assert UNKNOWN_SURFACE.unknown == 1.0


def test_parse_keeps_only_the_top_candidates_but_their_class_weight():
    names = ["wood", "oak", "pine", "maple", "beech", "walnut", "plywood"]
    s = parse_surface(reply([(n, 0.1) for n in names], []))
    assert len(s.candidates) == 5
    assert s.class_confidence("hard") == pytest.approx(0.7)


@pytest.mark.parametrize("bad", [
    "not a dict",
    {"surface_visible": True},                                   # fields missing
    {**reply(), "surface_visible": "yes"},
    {**reply(), "materials": "wood"},
    {**reply(), "materials": [{"material": "wood"}]},            # no confidence
    {**reply(), "materials": [{"material": "wood", "confidence": "high"}]},
    {**reply(), "materials": [{"material": 3, "confidence": 0.5}]},
    {**reply(), "unknown_confidence": float("nan")},
    {**reply(), "evidence": 12},
])
def test_parse_rejects_bad_shapes(bad):
    with pytest.raises(SurfaceError):
        parse_surface(bad)


# ---------- identify_surface: cache, ledger, bad replies ----------

def test_identify_uses_cache_and_ledger(tmp_path, photo):
    cache = Cache(tmp_path / "cache")
    client = FakeClient(text_response(reply([("laminate", 0.6)], [("hard", 0.9)], 0.1)))
    first = identify_surface([photo], cache=cache, client=client)
    assert first.top_materials() == ("laminate",) and first.model == "claude-haiku-5-5"
    # Second time: served from disk, the client is not called (it has no reply left).
    again = identify_surface([photo], cache=cache, client=client)
    assert again == first and len(client.requests) == 1
    total = ledger.total(cache.root)
    assert total["requests"] == 1 and total["input_tokens"] == 3000
    # The cached request holds the image's hash, not its bytes.
    saved = json.load(open(next((tmp_path / "cache" / "surface").glob("*.json"))))
    assert saved["request"]["messages"][0]["content"][0]["source"]["data"].startswith("sha256:")
    # A different question about the same photo is a different cache entry.
    with pytest.raises(CacheMiss):
        identify_surface([photo], object_hint="the mug",
                         cache=Cache(tmp_path / "cache", offline=True))


def test_identify_rejects_cut_off_refused_or_garbled_replies(tmp_path, photo):
    for n, response in enumerate([
            text_response(reply(), stop_reason="max_tokens"),
            text_response(reply(), stop_reason="refusal"),
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": "{not json"}],
             "usage": {}}]):
        with pytest.raises(SurfaceError):
            identify_surface([photo], cache=Cache(tmp_path / f"c{n}"),
                             client=FakeClient(response))


# ---------- friction_with_surface: the mixture rule ----------

def test_one_certain_candidate_equals_the_plain_lookup():
    got = friction_with_surface("cast iron", surface([("oak", 1.0)]))
    want = materials.friction_estimate("cast iron", against="oak")
    assert got.mean == pytest.approx(want.mean) and got.std == pytest.approx(want.std)
    assert got.units == "dimensionless" and got.source == "material_table"
    assert "oak" in got.note and want.reference in got.reference


def test_mixture_mean_and_std_follow_the_law_of_total_variance():
    s = surface([("oak", 0.6), ("fabric", 0.4)])
    a = materials.friction_estimate("cast iron", against="oak")
    b = materials.friction_estimate("cast iron", against="fabric")
    got = friction_with_surface("cast iron", s)
    mean = 0.6 * a.mean + 0.4 * b.mean
    var = 0.6 * (a.std ** 2 + a.mean ** 2) + 0.4 * (b.std ** 2 + b.mean ** 2) - mean ** 2
    assert got.mean == pytest.approx(mean) and got.std == pytest.approx(math.sqrt(var))
    # The mix is never tighter than its tightest part when the parts disagree.
    assert a.mean != b.mean and got.std > min(a.std, b.std)


def test_unknown_share_is_mixed_in_as_the_surface_unknown_lookup():
    s = surface([("oak", 0.7)])          # 0.3 left unknown
    parts, asked = components("cast iron", s)
    assert asked == "object" and sum(p.weight for p in parts) == pytest.approx(1.0)
    assert [(p.surface, p.why) for p in parts] == [("oak", "candidate"), (None, "unknown")]
    plain = materials.friction_estimate("cast iron")
    assert parts[1].weight == pytest.approx(0.3)
    assert parts[1].estimate.mean == pytest.approx(plain.mean)


def test_class_leftover_is_shared_equally_between_the_class_members():
    table = materials.default_table()
    s = surface([("oak", 0.5)], classes=[("hard", 0.9)])     # 0.4 "some hard surface"
    parts, _ = components("cast iron", s)
    members = [p for p in parts if p.why == "class hard"]
    n_hard = sum(1 for m in table.materials.values() if m.surface_class == "hard")
    assert len(members) == n_hard
    assert all(p.weight == pytest.approx(0.4 / n_hard) for p in members)
    assert sum(p.weight for p in parts) == pytest.approx(1.0)
    assert parts[-1].why == "unknown" and parts[-1].weight == pytest.approx(0.1)
    # A class alone (no material named) still answers, from its members.
    only_class = surface([], classes=[("fibrous", 0.8)])
    r = surface_friction("abs", only_class)
    assert not r.fell_back and all(p.why in ("class fibrous", "unknown") for p in r.components)


def test_low_confidence_falls_back_to_the_surface_unknown_answer():
    plain = materials.friction_estimate("cast iron")
    for s in (UNKNOWN_SURFACE, surface([("fabric", MIN_KNOWN - 0.01)])):
        r = surface_friction("cast iron", s)
        assert r.fell_back
        assert r.estimate.mean == plain.mean and r.estimate.std == plain.std
        assert r.estimate.source == plain.source and r.estimate.reference == plain.reference
        assert "not recognised well enough" in r.estimate.note
    # Exactly at the threshold the mixture is used.
    assert not surface_friction("cast iron", surface([("fabric", MIN_KNOWN)])).fell_back


def test_object_not_in_the_table_asks_about_the_surface_instead():
    s = surface([("carpet", 0.8)])
    r = surface_friction("felt", s)                # the table has no felt entry
    assert r.asked_about == "surface" and not r.fell_back
    carpet = materials.friction_estimate("carpet")
    default = materials.default_friction()
    mean = 0.8 * carpet.mean + 0.2 * default.mean
    assert r.estimate.mean == pytest.approx(mean)
    assert friction_with_surface(None, s).mean == pytest.approx(mean)
    # Nothing known at all: the wide default.
    nothing = friction_with_surface(None, UNKNOWN_SURFACE)
    assert nothing.source == "default" and nothing.mean == pytest.approx(default.mean)


def test_state_is_passed_through_and_result_fits_the_estimate_format():
    from estimates import ObjectEstimate
    s = surface([("oak", 0.9)])
    static = friction_with_surface("cast iron", s, state="static")
    kinetic = friction_with_surface("cast iron", s)
    assert static.mean > kinetic.mean
    # It can be stored as the shared format's `friction` parameter.
    ObjectEstimate(id="pan", params={"friction": kinetic})
    with pytest.raises(TypeError):
        friction_with_surface("cast iron", {"material": "oak"})


def test_mix_of_identical_parts_changes_nothing():
    est = materials.friction_estimate("oak")
    from physest.surface.friction import Component
    mean, std = mix([Component(0.3, "a", "candidate", est), Component(0.7, "b", "candidate", est)])
    assert mean == pytest.approx(est.mean) and std == pytest.approx(est.std)
