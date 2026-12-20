"""The spec extractor (physest/search/extract.py), on hand-written page text.

No network, no API key & no `anthropic` package: the model is replaced by a
fake `complete` function that returns whatever answer the test hands it. That
lets each test play the part of a model that is right, or wrong in one
specific way, & check that the code catches it.
"""

import warnings

import pytest

from physest.search import extract
from physest.search.types import Candidate

LB = 0.45359237
IN = 0.0254

# A page in the style of a retailer's spec table: label on one line, value on
# the next, with both an item & a shipping weight.
KETTLE_PAGE = """\
Acme Stovetop Kettle, 2 qt, Brushed Stainless
$34.99  In stock
Free shipping on orders over $35. Ships in 5 business days.

Specifications
Item Weight
1.9 lb
Shipping Weight
2.8 lb
Product Dimensions
9.5" x 8.25" x 7"
Package Dimensions
11 x 10 x 9 inches
Material
Stainless steel, silicone
Capacity
2 qt
Model
KT-200
"""

# A manufacturer-style page: one line per spec, metric, package weight only.
LAMP_PAGE = """\
Nordlys Desk Lamp DL-7
Technical data
Gross weight: 1,4 kg
Dimensions (H x W x D): 45 x 15 x 15 cm
Materials: aluminium and ABS plastic
"""

KETTLE = Candidate(url="https://shop.example/kettle", title="Acme Stovetop Kettle",
                   page_text=KETTLE_PAGE)
LAMP = Candidate(url="https://nordlys.example/dl-7", title="Nordlys Desk Lamp DL-7",
                 page_text=LAMP_PAGE)

EMPTY_ANSWER = {"item_weight": None, "shipping_weight": None, "dimensions": [],
                "materials": [], "capacity": None, "max_load": None}


def answer(**fields):
    """A model answer with every field empty except the ones given."""
    return {**EMPTY_ANSWER, **fields}


def fake(model_answer):
    """A stand-in for the model: ignores the prompt, returns a fixed answer."""
    def complete(prompt, schema):
        complete.prompts.append(prompt)
        return model_answer
    complete.prompts = []
    return complete


GOOD_KETTLE_ANSWER = answer(
    item_weight={"value": 1.9, "unit": "lb", "quote": "Item Weight\n1.9 lb"},
    shipping_weight={"value": 2.8, "unit": "lb", "quote": "Shipping Weight\n2.8 lb"},
    dimensions=[
        {"value": 9.5, "unit": '"', "quote": 'Product Dimensions\n9.5" x 8.25" x 7"'},
        {"value": 8.25, "unit": '"', "quote": 'Product Dimensions\n9.5" x 8.25" x 7"'},
        {"value": 7, "unit": '"', "quote": 'Product Dimensions\n9.5" x 8.25" x 7"'},
    ],
    materials=[{"name": "Stainless steel", "quote": "Stainless steel, silicone"},
               {"name": "silicone", "quote": "Stainless steel, silicone"}],
    capacity={"value": 2, "unit": "qt", "quote": "Capacity\n2 qt"},
)


# ---- the happy path -------------------------------------------------------------
def test_a_correct_answer_is_accepted_and_converted_to_si():
    specs = extract.extract_specs(KETTLE, complete=fake(GOOD_KETTLE_ANSWER))
    assert specs.url == KETTLE.url
    assert specs.item_weight.value == pytest.approx(1.9 * LB)
    assert specs.item_weight.units == "kg"
    assert specs.item_weight.quote == "Item Weight\n1.9 lb"
    assert specs.shipping_weight.value == pytest.approx(2.8 * LB)
    assert specs.dimensions_m == pytest.approx((9.5 * IN, 8.25 * IN, 7 * IN))
    assert specs.materials == ("stainless steel", "silicone")
    assert specs.capacity.value == pytest.approx(2 * 0.946352946e-3)
    assert specs.capacity.units == "m^3"


def test_item_and_shipping_weight_stay_in_separate_fields():
    specs = extract.extract_specs(KETTLE, complete=fake(GOOD_KETTLE_ANSWER))
    assert specs.item_weight.value < specs.shipping_weight.value
    assert extract.SHIPPING_NOTE in specs.shipping_weight.note
    assert extract.SHIPPING_NOTE not in specs.item_weight.note


def test_the_page_text_is_sent_to_the_model():
    complete = fake(EMPTY_ANSWER)
    extract.extract_specs(KETTLE, complete=complete)
    assert KETTLE_PAGE in complete.prompts[0]
    assert KETTLE.url in complete.prompts[0]


# ---- quote verification ---------------------------------------------------------
def test_a_fabricated_quote_is_rejected():
    # The model invents a tidy sentence that is not on the page.
    made_up = answer(item_weight={"value": 1.9, "unit": "lb",
                                  "quote": "The kettle weighs 1.9 lb"})
    specs = extract.extract_specs(KETTLE, complete=fake(made_up))
    assert specs.item_weight is None


def test_a_real_quote_with_a_wrong_number_is_rejected():
    # The quote is on the page, but the number reported is not in it.
    wrong = answer(item_weight={"value": 2.9, "unit": "lb", "quote": "Item Weight\n1.9 lb"})
    assert extract.extract_specs(KETTLE, complete=fake(wrong)).item_weight is None


def test_a_real_quote_with_a_wrong_unit_is_rejected():
    # 1.9 kg is more than twice 1.9 lb: a unit slip must not get through.
    wrong = answer(item_weight={"value": 1.9, "unit": "kg", "quote": "Item Weight\n1.9 lb"})
    assert extract.extract_specs(KETTLE, complete=fake(wrong)).item_weight is None


def test_a_quote_without_the_number_is_rejected():
    wrong = answer(item_weight={"value": 1.9, "unit": "lb", "quote": "Item Weight"})
    assert extract.extract_specs(KETTLE, complete=fake(wrong)).item_weight is None


def test_quote_matching_ignores_spacing_case_and_quote_style():
    page = "ITEM   WEIGHT:\t1.9\u00a0lb.  Size: 9.5\u2033 \u00d7 8\u2033 \u00d7 7\u2033"
    assert extract.quote_in_text("item weight: 1.9 lb", page)
    assert extract.quote_in_text('Size: 9.5" x 8" x 7"', page)
    assert not extract.quote_in_text("item weight: 1.8 lb", page)
    assert not extract.quote_in_text("", page)
    assert not extract.quote_in_text("lb", page)   # too short to prove anything


def test_verify_reports_why_a_value_was_dropped():
    page = "Item Weight: 5 lb (2.27 kg)"
    # Either printed form of the same weight passes, & the stored value is the
    # one our parser reads from the quote.
    assert extract.verify({"value": 5, "unit": "lb", "quote": page}, page, "weight") == (
        pytest.approx(5 * LB), None)
    si, reason = extract.verify({"value": 2.27, "unit": "kg", "quote": page}, page, "weight")
    assert si == pytest.approx(2.27) and reason is None
    assert extract.verify({"value": 5, "unit": "lb", "quote": "nope"}, page, "weight")[1] == (
        "quote not found in the page text")
    assert "does not appear in the quote" in extract.verify(
        {"value": 6, "unit": "lb", "quote": page}, page, "weight")[1]
    assert "not a known weight unit" in extract.verify(
        {"value": 5, "unit": "inches", "quote": page}, page, "weight")[1]
    assert extract.verify({"value": -5, "unit": "lb", "quote": page}, page, "weight")[0] is None
    assert extract.verify("5 lb", page, "weight")[0] is None


def test_mixed_units_pass_and_store_the_whole_quantity():
    page = "Net weight 5 lb 3 oz"
    whole = 5 * LB + 3 * LB / 16
    # The model may report the total in one unit ...
    si, _ = extract.verify({"value": 5 + 3 / 16, "unit": "lb", "quote": page}, page, "weight")
    assert si == pytest.approx(whole)
    # ... or just the leading part, as the prompt asks. Either way the value
    # stored is the full 5 lb 3 oz that our parser reads from the quote.
    si, _ = extract.verify({"value": 5, "unit": "lb", "quote": page}, page, "weight")
    assert si == pytest.approx(whole)
    # The small part alone, or a different number, is still refused.
    assert extract.verify({"value": 3, "unit": "oz", "quote": page}, page, "weight")[0] is None
    assert extract.verify({"value": 6, "unit": "lb", "quote": page}, page, "weight")[0] is None


def test_a_unit_with_an_axis_letter_attached_is_understood():
    page = 'Size: 24"L x 12"W x 14"H'
    si, reason = extract.verify({"value": 12, "unit": '"W', "quote": page}, page, "length")
    assert si == pytest.approx(12 * IN) and reason is None


def test_specs_from_answer_lists_what_was_dropped():
    bad = answer(item_weight={"value": 1.9, "unit": "lb", "quote": "The kettle weighs 1.9 lb"},
                 materials=[{"name": "copper", "quote": "solid copper body"}])
    specs, dropped = extract.specs_from_answer(bad, KETTLE)
    assert specs.item_weight is None and specs.materials == ()
    assert any(d.startswith("item_weight") for d in dropped)
    assert any(d.startswith("materials") for d in dropped)


# ---- item vs shipping weight ----------------------------------------------------
def test_a_shipping_weight_filed_as_item_weight_is_moved_by_code():
    # The model makes the classic mistake: the quote is real, the number is in
    # it, but it is the SHIPPING weight & the model called it the item weight.
    confused = answer(item_weight={"value": 2.8, "unit": "lb",
                                   "quote": "Shipping Weight\n2.8 lb"})
    specs = extract.extract_specs(KETTLE, complete=fake(confused))
    assert specs.item_weight is None
    assert specs.shipping_weight.value == pytest.approx(2.8 * LB)
    assert extract.SHIPPING_NOTE in specs.shipping_weight.note


def test_gross_weight_only_gives_no_item_weight():
    gross = answer(shipping_weight={"value": 1.4, "unit": "kg", "quote": "Gross weight: 1,4 kg"})
    specs = extract.extract_specs(LAMP, complete=fake(gross))
    assert specs.item_weight is None
    assert specs.shipping_weight.value == pytest.approx(1.4)


def test_an_unlabelled_weight_is_kept_but_flagged():
    page = Candidate(url="u", page_text="Specs\nWeight: 340 g\nColour: blue")
    plain = answer(item_weight={"value": 340, "unit": "g", "quote": "Weight: 340 g"})
    specs = extract.extract_specs(page, complete=fake(plain))
    assert specs.item_weight.value == pytest.approx(0.340)
    assert extract.UNLABELLED_NOTE in specs.item_weight.note


# ---- dimensions -----------------------------------------------------------------
def test_dimensions_need_all_three_sides_to_pass():
    quote = 'Product Dimensions\n9.5" x 8.25" x 7"'
    one_wrong = answer(dimensions=[{"value": 9.5, "unit": '"', "quote": quote},
                                   {"value": 8.25, "unit": '"', "quote": quote},
                                   {"value": 17, "unit": '"', "quote": quote}])
    assert extract.extract_specs(KETTLE, complete=fake(one_wrong)).dimensions_m is None
    two_only = answer(dimensions=[{"value": 9.5, "unit": '"', "quote": quote},
                                  {"value": 7, "unit": '"', "quote": quote}])
    assert extract.extract_specs(KETTLE, complete=fake(two_only)).dimensions_m is None


def test_package_dimensions_are_not_accepted_as_the_products_size():
    quote = "Package Dimensions\n11 x 10 x 9 inches"
    package = answer(dimensions=[{"value": v, "unit": "inches", "quote": quote}
                                 for v in (11, 10, 9)])
    assert extract.extract_specs(KETTLE, complete=fake(package)).dimensions_m is None


def test_dimensions_with_one_shared_unit_and_separate_quotes():
    shared = answer(dimensions=[
        {"value": 45, "unit": "cm", "quote": "Dimensions (H x W x D): 45 x 15 x 15 cm"},
        {"value": 15, "unit": "cm", "quote": "45 x 15 x 15 cm"},
        {"value": 15, "unit": "cm", "quote": "45 x 15 x 15 cm"}])
    specs = extract.extract_specs(LAMP, complete=fake(shared))
    assert specs.dimensions_m == pytest.approx((0.45, 0.15, 0.15))


def test_max_load_goes_to_other_not_to_item_weight():
    page = Candidate(url="u", page_text="Shelf. Weight capacity: 50 lb. Item weight: 4 lb.")
    ans = answer(item_weight={"value": 4, "unit": "lb", "quote": "Item weight: 4 lb"},
                 max_load={"value": 50, "unit": "lb", "quote": "Weight capacity: 50 lb"})
    specs = extract.extract_specs(page, complete=fake(ans))
    assert specs.item_weight.value == pytest.approx(4 * LB)
    assert specs.other["max_load"].value == pytest.approx(50 * LB)


# ---- the regex-only extractor ---------------------------------------------------
def test_regex_extractor_reads_a_spec_table():
    specs = extract.extract_specs_regex(KETTLE)
    assert specs.item_weight.value == pytest.approx(1.9 * LB)
    assert specs.shipping_weight.value == pytest.approx(2.8 * LB)
    # The product's dimensions, not the package's listed right after.
    assert specs.dimensions_m == pytest.approx((9.5 * IN, 8.25 * IN, 7 * IN))
    assert specs.materials == ("stainless steel", "silicone")
    assert specs.capacity.value == pytest.approx(2 * 0.946352946e-3)


def test_regex_extractor_does_not_turn_gross_weight_into_item_weight():
    specs = extract.extract_specs_regex(LAMP)
    assert specs.item_weight is None
    assert specs.shipping_weight.value == pytest.approx(1.4)   # "1,4 kg": decimal comma
    assert specs.dimensions_m == pytest.approx((0.45, 0.15, 0.15))
    assert specs.materials == ("aluminium", "abs plastic")


def test_regex_extractor_details():
    page = Candidate(url="u", page_text=(
        "Sturdy shelf. Maximum weight capacity 50 lb. Weight limit: 50 lb.\n"
        "Weight: 4 lb\nPackage weight: 6 lb\n"
        "Width: 24 in\nDepth: 10 in\nHeight: 1.5 in\n"))
    specs = extract.extract_specs_regex(page)
    assert specs.item_weight.value == pytest.approx(4 * LB)      # not the 50 lb rating
    assert extract.UNLABELLED_NOTE in specs.item_weight.note
    assert specs.shipping_weight.value == pytest.approx(6 * LB)
    assert specs.other["max_load"].value == pytest.approx(50 * LB)
    assert sorted(specs.dimensions_m) == pytest.approx(sorted((24 * IN, 10 * IN, 1.5 * IN)))


def test_regex_extractor_ignores_side_labels_scattered_across_the_page():
    filler = "Lorem ipsum dolor sit amet. " * 20
    page = Candidate(url="u", page_text=(
        f"Height: 10 in\n{filler}\nWater resistant to a depth: 6 m\n{filler}\nWidth: 4 in\n"))
    assert extract.extract_specs_regex(page).dimensions_m is None


def test_regex_extractor_prefers_an_explicit_item_weight_over_a_bare_one():
    page = Candidate(url="u", page_text="Weight: 9 lb\nNet weight: 4 lb")
    assert extract.extract_specs_regex(page).item_weight.value == pytest.approx(4 * LB)


def test_regex_extractor_finds_nothing_in_prose_without_labels():
    page = Candidate(url="u", page_text="A lovely mug. Holds your coffee. Ships fast.")
    specs = extract.extract_specs_regex(page)
    assert (specs.item_weight, specs.shipping_weight, specs.dimensions_m) == (None, None, None)


# ---- cross-check & fallbacks ----------------------------------------------------
def test_cross_check_notes_agreement():
    specs = extract.extract_specs(KETTLE, complete=fake(GOOD_KETTLE_ANSWER))
    assert "regex cross-check agrees" in specs.item_weight.note


def test_cross_check_flags_disagreement_without_dropping_the_value():
    # Two item-style weights on one page; the model picks the second.
    page = Candidate(url="u", page_text="Item weight: 4 lb\nNet weight: 3 lb")
    ans = answer(item_weight={"value": 3, "unit": "lb", "quote": "Net weight: 3 lb"})
    specs = extract.extract_specs(page, complete=fake(ans))
    assert specs.item_weight.value == pytest.approx(3 * LB)
    assert "DISAGREES" in specs.item_weight.note


def test_empty_page_makes_no_model_call():
    complete = fake(GOOD_KETTLE_ANSWER)
    specs = extract.extract_specs(Candidate(url="u"), complete=complete)
    assert specs.item_weight is None and complete.prompts == []


def test_without_the_anthropic_package_it_falls_back_to_regex(monkeypatch):
    # Setting the module to None makes `import anthropic` raise ImportError,
    # whether or not the package happens to be installed.
    import sys
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.warns(UserWarning, match="regex-only"):
        specs = extract.extract_specs(KETTLE)
    assert specs.item_weight.value == pytest.approx(1.9 * LB)


def test_over_long_pages_are_cut_with_a_warning_but_quotes_check_the_full_text(monkeypatch):
    monkeypatch.setattr(extract, "MAX_PAGE_CHARS", 40)
    complete = fake(answer(item_weight={"value": 1.9, "unit": "lb",
                                        "quote": "Item Weight\n1.9 lb"}))
    with pytest.warns(UserWarning, match="only the first 40"):
        specs = extract.extract_specs(KETTLE, complete=complete)
    assert "Shipping Weight" not in complete.prompts[0]
    assert specs.item_weight.value == pytest.approx(1.9 * LB)


def test_the_schema_is_strict_enough_for_structured_outputs():
    # The API requires every object to list all its properties as required &
    # to forbid extras; check that for the top level & each nested object.
    def check(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for child in node.values():
                check(child)
        elif isinstance(node, list):
            for child in node:
                check(child)
    check(extract.SPEC_SCHEMA)


def test_no_warnings_on_a_normal_page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extract.extract_specs(KETTLE, complete=fake(GOOD_KETTLE_ANSWER))
