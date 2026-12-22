"""Tests for joints-from-documentation (B11): parsing, quote checks, records.

No network & no API key: page texts are small hand-written fixtures in
tests/fixtures/ (written in the style of a furniture product page, not
copied from one) & a FakeClient stands in for the Claude API.
"""

import json
import math
import os

import pytest

from physest.articulation import parse
from physest.articulation.extract import (JointExtractError, build_joint, build_manual_request,
                                          build_notes, build_text_request, extract_joints,
                                          field_status, manual_links, merge)
from physest.articulation.run import format_result
from physest.articulation.types import MAX_CONFIDENCE
from physest.search import ledger
from physest.search.cache import Cache, CacheMiss

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return f.read()


CHEST_URL = "https://www.example.com/p/nordby-chest"
CABINET_URL = "https://www.example.com/p/linde-cabinet"
MANUAL_URL = "https://www.example.com/assembly_instructions/nordby-chest-of-3-drawers__AA-0000001-1.pdf"


@pytest.fixture
def chest():
    return [(CHEST_URL, fixture("articulation_page_chest.txt"))]


@pytest.fixture
def cabinet():
    return [(CABINET_URL, fixture("articulation_page_cabinet.txt"))]


def raw_joint(**over):
    """A model-proposed joint (the JSON shape in extract.SCHEMA) with defaults."""
    base = {"moving_part": "drawer", "count": 3, "joint_type": "prismatic",
            "type_ref": 1, "type_quote": "Smooth running drawers with pull-out stop.",
            "axis": "y", "axis_basis": "inferred", "axis_description": "pulls out to the front",
            "axis_ref": 1, "axis_quote": "",
            "range_value": 27, "range_unit": "cm", "range_ref": 1,
            "range_quote": "Drawer pull-out 27 cm", "confidence": 0.9}
    return {**base, **over}


def raw_door(**over):
    base = {"moving_part": "door", "count": 1, "joint_type": "revolute",
            "type_ref": 1, "type_quote": "The door can be mounted to open left or right.",
            "axis": "z", "axis_basis": "inferred", "axis_description": "vertical hinge",
            "axis_ref": 1, "axis_quote": "",
            "range_value": 110, "range_unit": "deg", "range_ref": 1,
            "range_quote": "Hinges with 110° opening angle are included.", "confidence": 0.8}
    return {**base, **over}


class FakeClient:
    """Stands in for anthropic.Anthropic(): returns queued replies in order."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        payload = self.payloads.pop(0)
        if isinstance(payload, dict) and "stop_reason" in payload:
            return payload
        return {"stop_reason": "end_turn", "usage": {"input_tokens": 5000, "output_tokens": 400},
                "content": [{"type": "text", "text": json.dumps(payload)}]}


# ---------- parsing angles ----------

@pytest.mark.parametrize("text,degrees", [
    ("Hinges with 110° opening angle", [110]),
    ("opens 153 degrees", [153]),
    ("a 95-degree hinge", [95]),
    ("opening angle: 107.5 deg", [107.5]),
    ("110 ° or 95 º", [110, 95]),
    ("tilts 12,5°", [12.5]),
    ("wash at max 40°C", []),            # a temperature, not an angle
    ("store below 100 °F", []),
    ("no numbers here", []),
    ("width 110 cm", []),
])
def test_find_angles(text, degrees):
    assert [math.degrees(a) for a in parse.find_angles(text)] == pytest.approx(degrees)


# ---------- parsing distances ----------

@pytest.mark.parametrize("text,metres", [
    ("Drawer pull-out27 cm", [0.27]),              # label & value run together
    ("Drawer pull-out 270 mm", [0.27]),
    ("travel 0.4 m", [0.4]),
    ("pulls out 27,5 cm", [0.275]),                # decimal comma
    ('extends 10 5/8 "', [10.625 * 0.0254]),      # mixed fraction, inches
    ("extends 10 5/8 in", [10.625 * 0.0254]),
    ("opens 15\u00be inches", [15.75 * 0.0254]),   # one-character fraction
    ('3/4" overlay', [0.75 * 0.0254]),
    ("2 ft travel", [0.6096]),
    ("80x48x100 cm", [1.0]),                       # only the number with the unit
    ("400 mm or 16 in.", [0.4, 0.4064]),
    ("15 kg", []),                                 # not a length
    ("5 minutes", []),                             # "m" must not match "minutes"
    ("opens 110\u00b0", []),
])
def test_find_distances(text, metres):
    assert parse.find_distances(text) == pytest.approx(metres)


def test_pick_matching_returns_the_parsed_value_or_none():
    found = [0.43, 0.27]
    assert parse.pick_matching(found, 0.27) == 0.27
    assert parse.pick_matching(found, 0.2705) == 0.27    # within 2%: the TEXT's value is returned
    assert parse.pick_matching(found, 0.30) is None      # the claimed number isn't in the quote
    assert parse.pick_matching([], 0.27) is None
    assert parse.pick_matching(found, 0) is None


# ---------- quote verification ----------

def test_quote_in_text_ignores_spacing_case_and_markup(chest):
    text = chest[0][1]
    assert parse.quote_in_text("Drawer pull-out 27 cm", text)       # page has "pull-out27 cm"
    assert parse.quote_in_text("drawer PULL-OUT27 cm", text)
    assert parse.quote_in_text("Smooth running drawers\nwith pull-out stop.", text)
    assert parse.quote_in_text("Depth of drawer (inside) 43 cm", text)


def test_quote_in_text_rejects_what_is_not_there(chest):
    text = chest[0][1]
    assert not parse.quote_in_text("Drawer pull-out 28 cm", text)    # one digit changed
    assert not parse.quote_in_text("Drawers pull out 27 cm", text)   # reworded
    assert not parse.quote_in_text("soft-closing drawers", text)     # invented
    assert not parse.quote_in_text("", text)
    assert not parse.quote_in_text("cm", text)                       # too short to mean anything
    assert not parse.quote_in_text("Drawer pull-out 27 cm", "")


def test_quote_in_text_handles_typographic_variants():
    assert parse.quote_in_text('opens 110\u00ba', "The door opens 110\u00b0 wide")
    assert parse.quote_in_text("it's a \"soft\" close", "It\u2019s a \u201csoft\u201d close \u2013 really")


def test_motion_words():
    assert parse.mentions_travel("Drawer pull-out 27 cm")
    assert parse.mentions_travel("fully extending drawers, 40 cm")
    assert not parse.mentions_travel("Depth of drawer (inside) 43 cm")
    assert not parse.mentions_travel("Width 80 cm")
    # The size of an opening is not a distance moved (B33).
    assert not parse.mentions_travel("Drawer opening width: 40 cm")
    assert not parse.mentions_travel("Height of the drawer opening 12 cm")
    assert not parse.mentions_travel("Opening (W x H): 40 x 12 cm")
    assert parse.mentions_travel("Drawer opening: 27 cm")
    assert parse.mentions_travel("Drawer opening width 40 cm, pull-out 27 cm")
    assert parse.mentions_swing("110° opening angle")
    assert not parse.mentions_swing("wash at 40°")


@pytest.mark.parametrize("quote,travel", [
    ("Drawer opening width 40 cm, pull-out 27 cm", [0.27]),
    ("Drawer pull-out 27 cm, opening width 40 cm", [0.27]),
    ("40 cm opening width, 27 cm pull-out", [0.27]),
    ("Drawer pull-out 27 cm, 40 cm opening width", [0.27]),
    ("Opening (W x H): 40 x 12 cm, pull-out: 27 cm", [0.27]),
    ("Opening width 40 cm pull-out 27 cm", [0.27]),
    ("Depth 43 cm. Drawer pull-out 27 cm", [0.27]),
    ("The drawer extends 27 cm and has an opening width of 40 cm", [0.27]),
    ("Drawer pull-out: 27 cm (10 5/8 in)", [0.27, 0.269875]),   # one length, two units
    ("fully extending drawers, 40 cm", [0.4]),
    ("Depth of drawer (inside) 43 cm", []),
])
def test_travel_is_the_number_with_the_travel_words(quote, travel):
    assert parse.find_travel_distances(quote) == pytest.approx(travel)


def test_an_opening_width_next_to_a_pull_out_is_not_the_travel():
    quote = "Drawer opening width 40 cm, pull-out 27 cm"
    page = [(CHEST_URL, "Smooth running drawers with pull-out stop. " + quote)]
    joint, dropped = build_joint(raw_joint(range_value=40, range_quote=quote), sources=page)
    assert joint.range_max is None and any("not about movement" in d for d in dropped)
    joint, dropped = build_joint(raw_joint(range_quote=quote), sources=page)
    assert dropped == [] and joint.range_max.value == pytest.approx(0.27)


# ---------- record validation: build_joint ----------

def test_build_joint_accepts_checked_drawer(chest):
    joint, dropped = build_joint(raw_joint(), sources=chest)
    assert dropped == []
    assert (joint.moving_part, joint.count) == ("drawer", 3)
    assert joint.joint_type.value == "prismatic" and joint.joint_type.verified
    assert joint.joint_type.url == CHEST_URL
    assert joint.range_units == "m" and joint.range_max.value == pytest.approx(0.27)
    assert joint.range_max.verified and joint.range_max.basis == "stated"
    assert joint.range_max.quote == "Drawer pull-out 27 cm"
    # The axis was inferred from "drawer": kept, flagged, confidence capped.
    assert joint.axis.value == "y" and joint.axis.basis == "inferred"
    assert not joint.axis.verified and joint.axis.confidence == MAX_CONFIDENCE["inferred"]
    assert field_status(joint) == {"type": "stated", "axis": "inferred", "range": "stated"}


def test_build_joint_accepts_checked_door_angle(cabinet):
    joint, dropped = build_joint(raw_door(), sources=cabinet)
    assert dropped == []
    assert joint.range_units == "rad"
    assert joint.range_max.value == pytest.approx(math.radians(110))


def test_range_value_comes_from_the_quote_not_the_model(chest):
    # The model says 27.3 cm; the page says 27 cm. Within tolerance, & the
    # stored value is the page's.
    joint, _ = build_joint(raw_joint(range_value=27.3), sources=chest)
    assert joint.range_max.value == pytest.approx(0.27)
    # Units converted by the model are fine as long as the quote agrees.
    joint, _ = build_joint(raw_joint(range_value=270, range_unit="mm"), sources=chest)
    assert joint.range_max.value == pytest.approx(0.27)


@pytest.mark.parametrize("change,reason", [
    # drawer depth offered as travel: a real quote, but not about movement
    ({"range_value": 43, "range_quote": "Depth of drawer (inside) 43 cm"}, "not about movement"),
    # number not present in its own quote
    ({"range_value": 40}, "not a number in its own quote"),
    # quote invented (parses fine, but isn't on the page)
    ({"range_value": 30, "range_quote": "Drawer pull-out 30 cm"}, "not found in the source"),
    # an angle given for a sliding part
    ({"range_value": 90, "range_unit": "deg", "range_quote": "opens 90°"}, "does not suit"),
    # absurd travel
    ({"range_value": 27, "range_unit": "m", "range_quote": "Drawer pull-out 27 m"}, "out of bounds"),
    # source number that doesn't exist
    ({"range_ref": 7}, "not found in the source"),
])
def test_bad_range_is_dropped_and_joint_kept_without_it(chest, change, reason):
    joint, dropped = build_joint(raw_joint(**change), sources=chest)
    assert joint is not None and joint.range_max is None and joint.range_units == ""
    assert any(reason in d for d in dropped), dropped
    assert field_status(joint)["range"] == "absent"


def test_no_range_claimed_is_simply_unknown(chest):
    joint, dropped = build_joint(raw_joint(range_value=0, range_unit="none", range_quote=""),
                                 sources=chest)
    assert joint.range_max is None and dropped == []


def test_range_from_another_products_line_needs_its_own_checks(chest):
    # "doors open 95 degrees" is on the page (about a different product). The
    # code can't know that; it CAN refuse it for a sliding drawer.
    joint, dropped = build_joint(raw_joint(range_value=95, range_unit="deg",
                                           range_quote="doors open 95 degrees"), sources=chest)
    assert joint.range_max is None and dropped


@pytest.mark.parametrize("change", [
    {"type_quote": "Soft-closing drawers glide out fully."},  # not on the page
    {"type_quote": ""},
    {"type_ref": 2},                                           # no such source
    {"type_ref": True},
    {"joint_type": "unknown"},
    {"joint_type": "spherical"},
    {"moving_part": "  "},
])
def test_joint_without_checked_evidence_is_dropped(chest, change):
    joint, dropped = build_joint(raw_joint(**change), sources=chest)
    assert joint is None and len(dropped) == 1


def test_stated_axis_needs_a_real_quote(cabinet):
    good = raw_door(axis_basis="stated", axis_quote="The door can be mounted to open left or right.")
    joint, dropped = build_joint(good, sources=cabinet)
    assert joint.axis.basis == "stated" and joint.axis.verified and dropped == []
    bad = raw_door(axis_basis="stated", axis_quote="The door swings on a vertical piano hinge.")
    joint, dropped = build_joint(bad, sources=cabinet)
    assert joint.axis.basis == "inferred" and not joint.axis.verified  # demoted, not trusted
    assert any("axis quote not found" in d for d in dropped)
    joint, _ = build_joint(raw_door(axis="unknown", axis_basis="unknown"), sources=cabinet)
    assert joint.axis is None and field_status(joint)["axis"] == "absent"


def test_confidence_and_count_are_clamped(chest):
    joint, _ = build_joint(raw_joint(confidence=7, count=-2), sources=chest)
    assert joint.joint_type.confidence == 1.0 and joint.count == 1
    joint, _ = build_joint(raw_joint(confidence="high"), sources=chest)
    assert joint.joint_type.confidence == 0.0
    joint, _ = build_joint(raw_joint(confidence=float("nan")), sources=chest)
    assert joint.joint_type.confidence == 0.0


def test_fixed_joint_never_gets_a_range(chest):
    joint, _ = build_joint(raw_joint(joint_type="fixed"), sources=chest)
    assert joint.joint_type.value == "fixed" and joint.range_max is None


def test_manual_figures_are_kept_but_never_verified():
    raw = raw_door(type_ref=12, type_quote="", axis_basis="stated", axis_ref=12,
                   range_value=110, range_unit="deg", range_ref=14, range_quote="", confidence=0.95)
    joint, dropped = build_joint(raw, pdf_url=MANUAL_URL)
    assert dropped == []
    for fact in (joint.joint_type, joint.axis, joint.range_max):
        assert fact.basis == "figure" and not fact.verified and fact.url == MANUAL_URL
        assert fact.confidence == MAX_CONFIDENCE["figure"]  # capped, whatever the model said
    assert joint.joint_type.page == 12 and joint.range_max.page == 14
    assert joint.range_max.value == pytest.approx(math.radians(110))
    joint, dropped = build_joint({**raw, "range_value": 900}, pdf_url=MANUAL_URL)
    assert joint.range_max is None and any("out of bounds" in d for d in dropped)


def test_build_notes_keeps_only_checked_quotes(cabinet):
    notes = build_notes([
        {"feature": "soft-close damper", "ref": 1,
         "quote": "The hinge has a built-in damper so that the door closes slowly"},
        {"feature": "push-to-open", "ref": 1, "quote": "Opens with a light push."},  # not there
        {"feature": "", "ref": 1, "quote": "The hinge has a built-in damper"},
        "junk",
    ], cabinet)
    assert [n.value for n in notes] == ["soft-close damper"]
    assert notes[0].verified and notes[0].url == CABINET_URL


# ---------- merging text & manual ----------

def test_merge_text_wins_and_manual_fills_gaps(chest):
    text_joint, _ = build_joint(raw_joint(range_value=0, range_unit="none", range_quote=""),
                                sources=chest)
    manual_drawer, _ = build_joint(raw_joint(moving_part="drawers", count=3, type_ref=20,
                                             range_value=30, range_unit="cm", range_ref=21),
                                   pdf_url=MANUAL_URL)
    manual_door, _ = build_joint(raw_door(type_ref=9), pdf_url=MANUAL_URL)
    merged = merge([text_joint], [manual_drawer, manual_door])
    assert [j.moving_part for j in merged] == ["drawer", "door"]  # "drawers" matched "drawer"
    drawer = merged[0]
    assert drawer.joint_type.basis == "stated"          # the checked text fact is kept
    assert drawer.axis.basis == "inferred"              # manual agrees (y), so no change
    assert drawer.range_max.basis == "figure" and drawer.range_units == "m"  # gap filled, flagged
    assert merged[1].joint_type.basis == "figure"       # a part only the manual shows


def test_merge_manual_axis_replaces_a_differing_guess(cabinet):
    text_joint, _ = build_joint(raw_door(), sources=cabinet)             # inferred z
    manual, _ = build_joint(raw_door(axis="x", axis_basis="stated", axis_ref=5), pdf_url=MANUAL_URL)
    assert merge([text_joint], [manual])[0].axis.value == "x"
    stated, _ = build_joint(raw_door(axis_basis="stated",
                                     axis_quote="The door can be mounted to open left or right."),
                            sources=cabinet)
    assert merge([stated], [manual])[0].axis.value == "z"  # a checked quote is never overridden


# ---------- requests & sources ----------

def test_manual_links_finds_only_manual_pdfs(chest):
    assert manual_links(chest) == [MANUAL_URL]  # the care-instructions PDF is not a manual


def test_requests_carry_sources_schema_and_pdf_url(chest):
    req = build_text_request("NORDBY chest", chest)
    prompt = req["messages"][0]["content"]
    assert f"[S1] {CHEST_URL}" in prompt and "Drawer pull-out27 cm" in prompt
    assert req["output_config"]["format"]["type"] == "json_schema"
    doc = build_manual_request("NORDBY chest", MANUAL_URL)["messages"][0]["content"][0]
    assert doc == {"type": "document", "source": {"type": "url", "url": MANUAL_URL}}


# ---------- end to end with a fake API ----------

def test_extract_joints_end_to_end_with_cache(tmp_path, chest):
    text_reply = {"joints": [raw_joint(),
                             raw_joint(moving_part="door", joint_type="revolute",
                                       type_quote="This door swings wide.")],   # invented
                  "notes": [{"feature": "pull-out stop", "ref": 1,
                             "quote": "Smooth running drawers with pull-out stop."}]}
    manual_reply = {"joints": [raw_joint(type_ref=18, range_value=0, range_unit="none")],
                    "notes": []}
    client = FakeClient([text_reply, manual_reply])
    result = extract_joints("NORDBY chest", sources=chest, cache=Cache(tmp_path),
                            client=client, size_of=lambda url: 2_000_000)
    assert len(result.joints) == 1 and result.joints[0].range_max.value == pytest.approx(0.27)
    assert [n.value for n in result.notes] == ["pull-out stop"]
    assert any("door" in d and "not found" in d for d in result.dropped)
    assert result.sources == (CHEST_URL, MANUAL_URL)
    assert len(client.requests) == 2 and ledger.total(tmp_path)["requests"] == 2
    # Offline rerun: identical result, no client needed, nothing more billed.
    again = extract_joints("NORDBY chest", sources=chest, cache=Cache(tmp_path, offline=True),
                           client=FakeClient([]), size_of=lambda url: 2_000_000)
    assert again == result and ledger.total(tmp_path)["requests"] == 2
    text = format_result(result)
    assert "0 to 0.270 m" in text and "quote checked" in text and "needs interaction" in text


def test_extract_joints_skips_big_or_unsized_manuals(tmp_path, chest):
    for size in (None, 50_000_000):
        client = FakeClient([{"joints": [raw_joint()], "notes": []}])
        result = extract_joints("NORDBY chest", sources=chest, cache=Cache(tmp_path / str(size)),
                                client=client, size_of=lambda url, s=size: s)
        assert len(client.requests) == 1  # the manual was never sent
        assert any("manual skipped" in d for d in result.dropped)
        assert MANUAL_URL not in result.sources


def test_extract_joints_no_manual_and_no_sources(tmp_path, chest):
    client = FakeClient([{"joints": [raw_joint()], "notes": []}])
    result = extract_joints("NORDBY chest", sources=chest, read_manual=False,
                            cache=Cache(tmp_path), client=client)
    assert len(client.requests) == 1 and len(result.joints) == 1
    empty = extract_joints("nothing", sources=[], read_manual=False,
                           cache=Cache(tmp_path), client=FakeClient([]))
    assert empty.joints == () and empty.sources == ()


def test_unusable_replies_raise(tmp_path, chest):
    cut_off = {"stop_reason": "max_tokens", "usage": {}, "content": [{"type": "text", "text": "{"}]}
    with pytest.raises(JointExtractError):
        extract_joints("a", sources=chest, read_manual=False, cache=Cache(tmp_path / "1"),
                       client=FakeClient([cut_off]))
    with pytest.raises(JointExtractError):
        extract_joints("a", sources=chest, read_manual=False, cache=Cache(tmp_path / "2"),
                       client=FakeClient([{"no_joints": True}]))


def test_offline_without_cache_raises(tmp_path, chest):
    with pytest.raises(CacheMiss):
        extract_joints("a", sources=chest, read_manual=False,
                       cache=Cache(tmp_path, offline=True), client=FakeClient([]))
