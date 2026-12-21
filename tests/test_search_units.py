"""Unit conversion & number reading for the spec extractor (physest/search/units.py).

Every expected value is worked out by hand from the exact definitions
(1 lb = 0.45359237 kg, 1 in = 0.0254 m), not by calling the code under test.
"""

import pytest

from physest.search import units

LB = 0.45359237
OZ = LB / 16
IN = 0.0254


@pytest.mark.parametrize("text, kg", [
    ("5 lb", 5 * LB),
    ("5 lbs", 5 * LB),
    ("5 Lbs.", 5 * LB),
    ("5.5 pounds", 5.5 * LB),
    ("1 pound", LB),
    ("12 oz", 12 * OZ),
    ("12 Ounces", 12 * OZ),
    ("12oz", 12 * OZ),
    ("340 g", 0.340),
    ("340g", 0.340),
    ("340 grams", 0.340),
    ("2.35 kg", 2.35),
    ("2.35 Kilograms", 2.35),
    ("500 mg", 0.0005),
    ("Item Weight: 2.35 kg", 2.35),
    ("Weight\n3 lbs", 3 * LB),
])
def test_weight_units(text, kg):
    assert units.parse_weight(text) == pytest.approx(kg)


@pytest.mark.parametrize("text, kg", [
    ("5 lb 3 oz", 5 * LB + 3 * OZ),
    ("5 lbs, 3 oz", 5 * LB + 3 * OZ),
    ("5 pounds and 3 ounces", 5 * LB + 3 * OZ),
    ("5lb 3oz", 5 * LB + 3 * OZ),
    ("1 kg 250 g", 1.25),
])
def test_mixed_weight_is_one_quantity(text, kg):
    assert units.parse_weight(text) == pytest.approx(kg)
    # ... & it is reported once, not as two separate weights.
    assert units.quantities_in(text, "weight") == [pytest.approx(kg)]


def test_two_separate_weights_are_not_merged():
    # "5 lb (2.27 kg)" is the same weight twice, not 5 lb + 2.27 kg; & oz then
    # lb is not a mixed quantity.
    assert units.quantities_in("5 lb (2.27 kg)", "weight") == [
        pytest.approx(5 * LB), pytest.approx(2.27)]
    assert units.quantities_in("3 oz 5 lb", "weight") == [
        pytest.approx(3 * OZ), pytest.approx(5 * LB)]


@pytest.mark.parametrize("text, value", [
    ("1,250 g", 1.25),          # thousands separator
    ("1,250.5 g", 1.2505),
    ("2,5 kg", 2.5),            # decimal comma
    (".5 kg", 0.5),             # leading dot
    ("8 1/2 oz", 8.5 * OZ),     # mixed fraction
    ("8-1/2 oz", 8.5 * OZ),
    ("1/2 lb", 0.5 * LB),       # bare fraction
    ("8\u00bd oz", 8.5 * OZ),    # single-character fraction, no space
    ("8 \u00be oz", 8.75 * OZ),  # ... & with a space
])
def test_number_formats(text, value):
    assert units.parse_weight(text) == pytest.approx(value)


def test_fluid_ounces_are_a_volume_not_a_weight():
    assert units.parse_weight("16 fl oz") is None
    assert units.parse_weight("16 fl. oz.") is None
    assert units.parse_weight("16 fluid ounces") is None
    assert units.parse_volume("16 fl oz") == pytest.approx(16 * 29.5735295625e-6)


def test_units_do_not_match_inside_longer_words():
    assert units.parse_weight("5 gallons") is None       # not 5 g
    assert units.parse_length("3 minutes") is None       # not 3 m
    assert units.parse_weight("model 5000kgx") is None
    assert units.parse_weight("no numbers here") is None
    assert units.parse_weight("") is None


@pytest.mark.parametrize("text, m", [
    ("12 in", 12 * IN), ("12 inches", 12 * IN), ('12"', 12 * IN), ("12 in.", 12 * IN),
    ("12\u2033", 12 * IN),          # the typographic double-prime inch mark
    ("30 cm", 0.30), ("300 mm", 0.30), ("1.5 m", 1.5), ("2 meters", 2.0),
    ("3 ft", 3 * 0.3048), ("3 feet", 3 * 0.3048), ("3'", 3 * 0.3048),
    ("5' 3\"", 5 * 0.3048 + 3 * IN),  # feet & inches are one length
    ("5 ft 3 in", 5 * 0.3048 + 3 * IN),
])
def test_length_units(text, m):
    assert units.parse_length(text) == pytest.approx(m)


@pytest.mark.parametrize("text, m3", [
    ("750 ml", 750e-6), ("0.75 L", 750e-6), ("2 liters", 2e-3), ("1.5 litres", 1.5e-3),
    ("1 gal", 3.785411784e-3), ("2 quarts", 2 * 0.946352946e-3),
])
def test_volume_units(text, m3):
    assert units.parse_volume(text) == pytest.approx(m3)


@pytest.mark.parametrize("text, dims", [
    ('12" x 8.5" x 3"', (12 * IN, 8.5 * IN, 3 * IN)),
    ("12\u2033 \u00d7 8.5\u2033 \u00d7 3\u2033", (12 * IN, 8.5 * IN, 3 * IN)),  # unicode marks
    ("30 x 20 x 10 cm", (0.30, 0.20, 0.10)),          # one unit for all three
    ("30x20x10cm", (0.30, 0.20, 0.10)),
    ("12 x 8.5 x 3 inches", (12 * IN, 8.5 * IN, 3 * IN)),
    ("12 in. by 8 in. by 3 in.", (12 * IN, 8 * IN, 3 * IN)),
    ('10"L x 5"W x 3"H', (10 * IN, 5 * IN, 3 * IN)),  # axis labels
    ("12 in (L) x 8 in (W) x 3 in (H)", (12 * IN, 8 * IN, 3 * IN)),
    ("L 30 cm x W 20 cm x H 10 cm", (0.30, 0.20, 0.10)),
    ("Dimensions (L x W x H): 300 x 200 x 100 mm", (0.30, 0.20, 0.10)),
    ("8-1/2 x 11 x 2 in", (8.5 * IN, 11 * IN, 2 * IN)),
    ('21 \u00be" x 2" x 29 \u00bd"', (21.75 * IN, 2 * IN, 29.5 * IN)),
    ("4 ft x 2 ft x 6 in", (4 * 0.3048, 2 * 0.3048, 6 * IN)),  # mixed units per side
    ("Product Dimensions: 10.2 x 5.1 x 2.5 inches; 1.2 Pounds", (10.2 * IN, 5.1 * IN, 2.5 * IN)),
])
def test_dimension_strings(text, dims):
    assert units.parse_dimensions(text) == pytest.approx(dims)


def test_dimensions_without_any_unit_are_refused():
    # Inches or centimeters? Guessing would be a 2.54x error, so: no answer.
    assert units.parse_dimensions("12 x 8 x 3") is None
    # Two sides are not a full size.
    assert units.parse_dimensions("12 x 8 in") is None


def test_quantities_in_includes_sides_whose_unit_is_written_once():
    found = units.quantities_in("30 x 20 x 10 cm", "length")
    for side in (0.30, 0.20, 0.10):
        assert any(v == pytest.approx(side) for v in found)


def test_convert_and_unknown_units():
    assert units.convert(5, "Pounds", "weight") == pytest.approx(5 * LB)
    assert units.convert(12, '"', "length") == pytest.approx(12 * IN)
    assert units.convert(16, "fl oz", "volume") == pytest.approx(16 * 29.5735295625e-6)
    with pytest.raises(KeyError):
        units.convert(5, "stone", "weight")
    with pytest.raises(KeyError):
        units.convert(5, "kg", "length")   # a real unit, but of the wrong kind


def test_normalize_makes_spacing_case_and_quote_style_irrelevant():
    assert units.normalize("Item  Weight:\n\t5\u00a0LB") == "item weight: 5 lb"
    assert units.normalize("12\u2033 \u00d7 8\u201d") == '12" x 8"'


def test_mixed_quantities_report_their_leading_part():
    assert units.mixed_quantities_in("Weight: 7 lb 14 oz", "weight") == [
        (pytest.approx(7 * LB + 14 * OZ), pytest.approx(7 * LB))]
    assert units.mixed_quantities_in("Weight: 7 lb", "weight") == []


# ---- B33 ----------------------------------------------------------------------------
@pytest.mark.parametrize("text, values", [
    ("1 lb, 16 oz", [LB, 16 * OZ]),      # the same weight twice, not 2 lb
    ("0.5 lb, 8 oz", [LB / 2, 8 * OZ]),  # nobody writes half a pound & 8 oz
    ("1 kg 1000 g", [1.0, 1.0]),
    ("1 lb 15.9 oz", [LB + 15.9 * OZ]),
])
def test_small_part_must_be_under_one_big_unit(text, values):
    assert units.quantities_in(text, "weight") == pytest.approx(values)


@pytest.mark.parametrize("text, kind, values", [
    # US "1,250 kg" is 1250, European is 1.25: refused, a missing value is safe.
    ("1,250 kg", "weight", []),
    ("1.100 g", "weight", []),
    ("1.985 mm", "length", []),
    ("1,250 kg (2,756 lb)", "weight", [2756 * LB]),   # the other unit settles it
    # Only one reading is possible or sensible: kept.
    ("1.100 kg", "weight", [1.1]),
    ("1,250 g", "weight", [1.25]),
    ("1,250 lb", "weight", [1250 * LB]),
    ("0,250 kg", "weight", [0.25]),
    ("0.125 g", "weight", [0.000125]),
    ("1.250,5 g", "weight", [1.2505]),
    ("1,250.5 kg", "weight", [1250.5]),
    ("1,200 mm", "length", [1.2]),
    ("3.175 cm", "length", [0.03175]),
])
def test_ambiguous_separators(text, kind, values):
    assert units.quantities_in(text, kind) == pytest.approx(values)


def test_ambiguous_separator_in_a_triple_is_refused():
    assert units.parse_dimensions("1.985 x 900 x 800 mm") is None
    assert units.parse_dimensions("1,200 x 900 x 800 mm") == pytest.approx((1.2, 0.9, 0.8))


@pytest.mark.parametrize("text, kind, values", [
    ("L\u00e4ngd (mm) 270", "length", [0.27]),
    ("Weight (g): 136", "weight", [0.136]),
    ("| **Weight (kg)** | 1.2 |", "weight", [1.2]),
    ("Weight [lbs] 1.5 Height (in) 4", "weight", [1.5 * LB]),
    ("Weight (kg) 2,5", "weight", [2.5]),
    ("Weight (kg) 1,250", "weight", []),            # still ambiguous
    ("Weight (kg) 1.2 lb", "weight", [1.2 * LB]),   # the number's own unit wins
    ("Weight 12 (g) 8", "weight", []),              # the unit belongs to the 12
    ("Width (mm) 270-300", "length", []),           # a range, not a value
    ("(L) 30 cm", "volume", []),                    # L is an axis here
    ("Size (cm): 30 x 20 x 10", "length", [0.3, 0.2, 0.1]),
])
def test_unit_written_in_the_label(text, kind, values):
    assert units.quantities_in(text, kind) == pytest.approx(values)
