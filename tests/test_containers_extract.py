"""Reading container facts & rated loads from text (tracker item B26).

No network & no API key: the model is a fake `complete` that returns whatever
answer the test hands it, so each test can play a model that is right, or
wrong in one specific way, & check that the code catches it. One test sends a
fake API client through the real cache & ledger path.
"""

import json

import pytest

from physest.containers import extract, model
from physest.search import ledger
from physest.search.cache import Cache
from physest.search.types import ObjectDescription

LB = 0.45359237
OZ = LB / 16
FLOZ = 29.5735295625e-6

SPAM_TITLE = "SPAM Classic, NET WT 12 OZ (340g) Can"
SPAM_PAGE = """\
SPAM Classic
Fully cooked luncheon meat in a recyclable aluminum can.
Specifications
Net weight
12 oz (340 g)
Shipping weight
0.95 lb
Serving size 2 oz (56g)
"""

SHELF_TITLE = "Heavy Duty 5-Tier Wire Shelving Unit"
SHELF_PAGE = """\
Heavy Duty 5-Tier Wire Shelving Unit
Each shelf holds up to 350 lbs evenly distributed.
Total weight capacity: 1,750 lbs on levelling feet.
Item weight: 45 lb
"""

NOTHING = {"net_contents": [], "pack_count": None, "capacity": None, "empty_weight": None,
           "max_loads": [], "package": None}


def fake(answer):
    return lambda prompt, schema: {**NOTHING, **answer}


def test_net_contents_read_with_its_quote_and_parsed_in_code():
    f = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, complete=fake({
        # The model reports grams; the stored value is what OUR parser reads
        # from the quote, here the 12 oz that matches 340 g.
        "net_contents": [{"value": 340, "unit": "g", "quote": "12 oz (340 g)",
                          "covers": "one item"}],
        "package": {"description": "aluminum can",
                    "quote": "in a recyclable aluminum can"}}))
    assert f.net_mass.value == pytest.approx(0.340, abs=1e-3)
    assert f.net_mass.quote == "12 oz (340 g)" and f.net_volume is None
    assert f.package == "aluminum can" and f.package_type == "food_can"
    assert f.stated()["net_contents"] and not f.stated()["max_load"]
    assert not f.dropped


@pytest.mark.parametrize("claim, reason", [
    # A number that is not on the page at all.
    ({"value": 400, "unit": "g", "quote": "Net weight 400 g", "covers": "one item"},
     "quote not found"),
    # A real quote, but the number is not in it.
    ({"value": 400, "unit": "g", "quote": "12 oz (340 g)", "covers": "one item"},
     "does not appear in the quote"),
    # A unit that is neither a weight nor a volume.
    ({"value": 12, "unit": "servings", "quote": "12 oz (340 g)", "covers": "one item"},
     "not a known"),
])
def test_hallucinated_net_contents_are_dropped(claim, reason):
    f = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, complete=fake({"net_contents": [claim]}))
    assert f.net_mass is None and f.net_volume is None
    assert any(reason in d for d in f.dropped)


def test_fluid_ounces_are_a_volume_even_if_the_model_says_oz():
    text = "Windex Original Glass Cleaner\nSize: 23 fl oz (680 mL) trigger bottle"
    f = extract.extract_facts(text, complete=fake({"net_contents": [
        {"value": 23, "unit": "oz", "quote": "23 fl oz (680 mL)", "covers": "one item"}]}))
    assert f.net_mass is None
    assert f.net_volume.value == pytest.approx(23 * FLOZ, rel=1e-3)


def test_whole_pack_amount_is_divided_by_the_pack_count():
    text = "French's Classic Yellow Mustard, 20 oz, Case of 12\nTotal net weight 240 oz"
    f = extract.extract_facts(text, complete=fake({
        "net_contents": [{"value": 240, "unit": "oz", "quote": "Total net weight 240 oz",
                          "covers": "whole pack"}],
        "pack_count": {"count": 12, "quote": "Case of 12"}}))
    assert f.pack_count == 12
    assert f.net_mass.value == pytest.approx(20 * OZ)
    assert "divided" in f.net_mass.note


def test_pack_count_needs_its_own_quote():
    f = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, complete=fake({
        "pack_count": {"count": 12, "quote": "Pack of 12"}}))
    assert f.pack_count is None and any("pack_count" in d for d in f.dropped)
    # ... & the number must be in the quote: "12 oz" is not a pack of 12 just
    # because the model says so, but the quote does contain 12, so the guard
    # that matters is the prompt; a count that is not in the quote fails.
    f = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, complete=fake({
        "pack_count": {"count": 6, "quote": "12 oz (340 g)"}}))
    assert f.pack_count is None


def test_n_times_amount_settles_item_or_pack_in_code():
    text = "Fruit yogurt 4 x 125 g\nNet weight 500 g"
    f = extract.extract_facts(text, complete=fake({
        "net_contents": [{"value": 500, "unit": "g", "quote": "Net weight 500 g",
                          "covers": "unclear"}],
        "pack_count": {"count": 4, "quote": "4 x 125 g"}}))
    assert f.net_mass.value == pytest.approx(0.125)


def test_several_sizes_need_the_title_to_choose():
    text = "Olive oil\nAvailable sizes: 500 ml, 750 ml, 1 L"
    sizes = [{"value": v, "unit": u, "quote": "Available sizes: 500 ml, 750 ml, 1 L",
              "covers": "one item"} for v, u in ((500, "ml"), (750, "ml"), (1, "L"))]
    f = extract.extract_facts(text, title="Olive oil", complete=fake({"net_contents": sizes}))
    assert f.net_volume is None and len(f.net_options) == 3
    assert any("different amounts" in d for d in f.dropped)
    f = extract.extract_facts(text, title="Olive oil, 750 ml bottle",
                              complete=fake({"net_contents": sizes}))
    assert f.net_volume.value == pytest.approx(750e-6)
    assert "title" in f.net_volume.note


def test_rated_loads_whole_product_preferred_over_per_shelf():
    f = extract.extract_facts(SHELF_PAGE, SHELF_TITLE, complete=fake({"max_loads": [
        {"value": 350, "unit": "lbs", "quote": "Each shelf holds up to 350 lbs",
         "applies_to": "each shelf"},
        {"value": 1750, "unit": "lbs", "quote": "Total weight capacity: 1,750 lbs",
         "applies_to": "total"}]}))
    assert f.max_load.value == pytest.approx(1750 * LB)
    assert "maker's rating" in f.max_load.note
    assert [round(o.value / LB) for o in f.max_load_options] == [350, 1750]


def test_only_a_per_part_rating_is_kept_and_labelled():
    f = extract.extract_facts(SHELF_PAGE, SHELF_TITLE, complete=fake({"max_loads": [
        {"value": 350, "unit": "lbs", "quote": "Each shelf holds up to 350 lbs",
         "applies_to": "each shelf"}]}))
    assert f.max_load.value == pytest.approx(350 * LB)
    assert "one part" in f.max_load.note


def test_item_weight_offered_as_a_rated_load_fails_only_if_not_quoted():
    # The code cannot know a quoted "Item weight: 45 lb" is not a load; what
    # it can do is refuse a rating whose number is not in its quote.
    f = extract.extract_facts(SHELF_PAGE, SHELF_TITLE, complete=fake({"max_loads": [
        {"value": 2000, "unit": "lbs", "quote": "Total weight capacity: 1,750 lbs",
         "applies_to": "total"}]}))
    assert f.max_load is None and f.dropped


def test_capacity_and_empty_weight():
    text = "66 Qt Storage Tote\nCapacity: 66 qt (62 L)\nEmpty weight: 3.2 lb"
    f = extract.extract_facts(text, complete=fake({
        "capacity": {"value": 66, "unit": "qt", "quote": "Capacity: 66 qt (62 L)"},
        "empty_weight": {"value": 3.2, "unit": "lb", "quote": "Empty weight: 3.2 lb"}}))
    assert f.capacity.value == pytest.approx(66 * 0.946352946e-3)
    assert f.empty_weight.value == pytest.approx(3.2 * LB)


def test_package_description_needs_a_real_quote():
    f = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, complete=fake({
        "package": {"description": "glass jar", "quote": "sold in a glass jar"}}))
    assert f.package == "" and f.package_type == ""


def test_bad_reply_raises():
    with pytest.raises(extract.ExtractError):
        extract.extract_facts(SPAM_PAGE, complete=lambda prompt, schema: ["not", "a", "dict"])


# ---- the regex reader -----------------------------------------------------------------
@pytest.mark.parametrize("title, text, field, want", [
    (SPAM_TITLE, "Hormel luncheon meat.", "net_mass", 12 * OZ),
    ("Domino Granulated Sugar, 1 lb Box", "Great for baking.", "net_mass", LB),
    ("Windex Glass Cleaner, Original Blue, 23 Fl Oz", "Streak-free.", "net_volume", 23 * FLOZ),
    ("Soup", "Net Weight: 10.75 oz (305g)", "net_mass", 10.75 * OZ),
    ("Step stool", "Weight capacity: 300 lbs. Product weight 9 lb.", "max_load", 300 * LB),
    ("Hook", "Holds up to 7.5 lb", "max_load", 7.5 * LB),
    ("Bin", "Capacity: 66 qt (62 L)\nEmpty weight: 3.2 lb", "capacity", 66 * 0.946352946e-3),
    ("Bin", "Capacity: 66 qt (62 L)\nEmpty weight: 3.2 lb", "empty_weight", 3.2 * LB),
])
def test_regex_reader_finds_plainly_labelled_values(title, text, field, want):
    f = extract.extract_facts_regex(text, title)
    assert getattr(f, field).value == pytest.approx(want, rel=1e-3)


def test_regex_reader_per_shelf_rating_and_pack_count():
    f = extract.extract_facts_regex("Max load/shelf: 13 kg\nWidth: 77 cm", "Shelf unit")
    assert f.max_load.value == pytest.approx(13.0) and "one part" in f.max_load.note
    f = extract.extract_facts_regex("Unit Weight 0.47 lbs", "Dry Erase Markers, Pack of 12")
    assert f.pack_count == 12
    # "Unit weight" of a pack of markers is not net contents.
    assert f.net_mass is None


@pytest.mark.parametrize("title, text", [
    ("Shelf", "Size 12 x 8 x 3 in"),                 # a size is not "12 packs"
    ("Tea", "100 count tea bags, 20 servings"),
    ("Shelf, 36 in wide", "Weight 45 lb"),           # plain weight is no rated load
])
def test_regex_reader_does_not_invent(title, text):
    f = extract.extract_facts_regex(text, title)
    assert f.pack_count is None and f.max_load is None and f.net_mass is None


def test_storage_bin_title_volume_is_capacity_not_net_contents():
    f = extract.extract_facts_regex("Capacity: 66 qt (62 L)", "Storage bin 66 qt")
    assert f.capacity is not None and f.net_volume is None


def test_label_read_by_the_describer_is_documentation():
    d = ObjectDescription(category="coffee can",
                          model_text="Master Chef 100% Ground Coffee NET WT 10.5 OZ (297 g)",
                          search_queries=("Master Chef coffee 30.5 oz can",))  # a guess: ignored
    f = extract.facts_from_description(d)
    assert f.net_mass.value == pytest.approx(10.5 * OZ)
    assert extract.facts_from_description(ObjectDescription(category="mug")).net_mass is None


# ---- into the container model -----------------------------------------------------------
def test_facts_feed_the_container_model():
    f = extract.extract_facts_regex("Net Weight: 10.75 oz (305g)", "Tomato soup")
    s = model.solve(fill_fraction=model.FULL, **extract.to_solve_kwargs(f, package_type="food_can"))
    assert s["net_mass"].mean == pytest.approx(0.3048, abs=1e-3)
    assert 0.33 < s["mass"].mean < 0.40 and s["mass"].std > 0
    # No fill given -> no total mass: a page cannot know how full the object is.
    assert "mass" in model.solve(**extract.to_solve_kwargs(f)).missing


def test_volume_needs_contents_and_stated_empty_weight_beats_the_allowance():
    f = extract.extract_facts_regex("Capacity: 1.5 L\nEmpty weight: 120 g", "Sports bottle")
    kwargs = extract.to_solve_kwargs(f, contents="water")
    assert "allowance" not in kwargs and kwargs["mass_empty"] == pytest.approx(0.120)
    s = model.solve(fill_fraction=0.5, **kwargs)
    assert s["mass"].mean == pytest.approx(0.120 + 0.75 * 0.999, abs=2e-3)


# ---- the real call path, with a fake API client ------------------------------------------
class FakeClient:
    """Stands in for the anthropic SDK client: returns one canned reply."""

    def __init__(self, answer):
        self.calls = []
        self.messages = self
        self._answer = answer

    def create(self, **request):
        self.calls.append(request)
        return {"stop_reason": "end_turn",
                "content": [{"type": "text", "text": json.dumps(self._answer)}],
                "usage": {"input_tokens": 1000, "output_tokens": 100}}


def test_model_call_goes_through_cache_and_ledger(tmp_path):
    answer = {**NOTHING, "net_contents": [{"value": 12, "unit": "oz",
                                           "quote": "12 oz (340 g)", "covers": "one item"}]}
    client, cache = FakeClient(answer), Cache(root=tmp_path)
    first = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, cache=cache, client=client)
    again = extract.extract_facts(SPAM_PAGE, SPAM_TITLE, cache=cache, client=client)
    assert first == again and first.net_mass.value == pytest.approx(12 * OZ)
    assert len(client.calls) == 1                       # the repeat came from the cache
    request = client.calls[0]
    assert request["model"] == "claude-haiku-5-5"       # the cheapest model the project uses
    assert SPAM_TITLE in request["messages"][0]["content"]
    entries = ledger.read(tmp_path)
    assert len(entries) == 1 and entries[0]["step"] == extract.STEP
    assert ledger.total(tmp_path)["cost_usd"] > 0


# ---- layouts & wordings met on real maker pages ------------------------------------------
WIRE_SHELF = """\
300 lb. per shelf weight capacity (on leveling feet)
1,200 lb. total weight capacity for entire shelving unit on leveling feet
Net Weight: 24 lb.
"""


def test_regex_reader_reads_a_value_printed_before_its_label():
    f = extract.extract_facts_regex(WIRE_SHELF, "4-Tier Steel Shelving")
    assert [round(o.value / LB) for o in f.max_load_options] == [300, 1200]
    assert f.max_load.value == pytest.approx(1200 * LB)      # the whole-unit rating
    # A product with a load rating is not a package: its "net weight" is its own.
    assert f.net_mass is None


def test_regex_reader_reads_a_label_with_its_value_on_the_next_line():
    f = extract.extract_facts_regex("Weight Capacity\n 300 lbs\nWeight\n 13.89 lbs", "Step stool")
    assert f.max_load.value == pytest.approx(300 * LB)
    assert len(f.max_load_options) == 1                      # the plain weight is not a load


@pytest.mark.parametrize("applies_to, quote, per_part", [
    ("per shelf (on leveling feet)", "300 lb. per shelf weight capacity", True),
    ("shelf", "Max load/shelf 29 lb", True),
    ("", "Max load/shelf 29 lb", True),
    ("on the top", "can take a max load of 55 lbs. on the top", True),
    ("each hook", "Each hook holds 5 lb", True),
    ("total for entire shelving unit", "1,200 lb. total weight capacity", False),
    ("", "Weight Capacity : 300 lbs", False),
    ("", "Max. load: 220 lbs.", False),
])
def test_per_part_rule(applies_to, quote, per_part):
    assert extract._is_per_part(applies_to, quote) is per_part


def test_slash_set_is_a_pack():
    f = extract.extract_facts_regex("Laminated steel padlock", "Safety Padlock, Blue, 12/Set")
    assert f.pack_count == 12
