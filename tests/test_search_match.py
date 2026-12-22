"""The match checker (physest/search/match.py) & the estimate builder
(physest/search/to_estimate.py), on hand-written records. No network."""

import math

import pytest

from estimates import format as est_format
from physest.containers import allowance
from physest.search import extract, match, to_estimate
from physest.search.fuse import median_and_spread
from physest.search.types import (Candidate, MatchVerdict, ObjectDescription,
                                  ObjectQuery, ProductSpecs, SpecValue)

# Our object: a kettle measured at 24.1 x 21.0 x 17.8 cm.
LB_KG = 0.45359237
OURS = (0.241, 0.210, 0.178)
QUERY = ObjectQuery(id="kettle_01", image_paths=("kettle.jpg",), dimensions_m=OURS)
DESCRIPTION = ObjectDescription(category="kettle", brand="Acme", model_text="KT-200")
PAGE = Candidate(url="https://shop.example/acme-kettle",
                 title="Acme Stovetop Kettle KT200, 2 qt",
                 page_text="Acme Stovetop Kettle. Model KT-200. Brushed stainless steel.")
OTHER_PAGE = Candidate(url="https://shop.example/other",
                       title="Borealis Whistling Kettle", page_text="A classic kettle.")
UNRELATED_PAGE = Candidate(url="https://shop.example/x", title="Garden hose reel",
                           page_text="Holds 30 m of hose.")


def mid(mass):
    """The weight the page lists: the estimate's median, not its mean."""
    return median_and_spread(mass)[0]


def spread(mass):
    """One std around that median, in kg."""
    return median_and_spread(mass)[1]


def specs_with(dims=None, item_kg=None, shipping_kg=None, url=PAGE.url, note=""):
    return ProductSpecs(
        url=url, dimensions_m=dims,
        item_weight=SpecValue(item_kg, "kg", "Item Weight: ...", note) if item_kg else None,
        shipping_weight=(SpecValue(shipping_kg, "kg", "Shipping Weight: ...",
                                   extract.SHIPPING_NOTE) if shipping_kg else None))


def scaled(dims, factor):
    return tuple(d * factor for d in dims)


# ---- dimension agreement --------------------------------------------------------
def test_dimension_error_is_zero_for_the_same_box_in_any_axis_order():
    for listed in [(0.241, 0.210, 0.178), (0.178, 0.241, 0.210), (0.210, 0.178, 0.241)]:
        assert match.dimension_error(OURS, listed) == pytest.approx(0.0)


def test_dimension_error_is_the_worst_side():
    # Sorted ours: 17.8, 21.0, 24.1. Listed sorted: 17.8, 21.0, 26.51 (+10%).
    assert match.dimension_error(OURS, (0.2651, 0.178, 0.210)) == pytest.approx(0.10)
    assert match.dimension_error(OURS, scaled(OURS, 1.03)) == pytest.approx(0.03)


def test_axis_order_does_not_change_the_verdict():
    a = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=(0.241, 0.210, 0.178)))
    b = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=(0.178, 0.241, 0.210)))
    assert a.level == b.level == "exact"
    assert a.dimension_error == pytest.approx(b.dimension_error)


def test_small_absolute_differences_do_not_count_against_thin_objects():
    # A 9 mm-thick phone listed as 7 mm: "22% off" but only 2 mm, inside the slack.
    phone = ObjectQuery(id="p", image_paths=(), dimensions_m=(0.150, 0.072, 0.009))
    desc = ObjectDescription(category="phone", brand="Acme")
    page = Candidate(url="u", title="Acme phone")
    v = match.check_match(phone, desc, page, specs_with(dims=(0.150, 0.072, 0.007)))
    assert v.level == "exact"
    assert v.dimension_error == pytest.approx(2 / 9)   # the raw number is still reported


# ---- each verdict level ---------------------------------------------------------
def test_exact_size_agrees_and_page_names_the_product():
    v = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=scaled(OURS, 1.02)))
    assert v.level == "exact"
    assert v.dimension_error == pytest.approx(0.02)
    assert 0.0 <= v.score <= 1.0
    assert any("dimensions agree" in r for r in v.reasons)
    assert any("KT-200" in r and "found" in r for r in v.reasons)
    assert v.reasons[-1].startswith("verdict exact")


def test_exact_with_brand_only():
    desc = ObjectDescription(category="kettle", brand="Acme")
    v = match.check_match(QUERY, desc, PAGE, specs_with(dims=OURS))
    assert v.level == "exact"


def test_near_same_size_but_nothing_identifies_the_product():
    # Same bounding box, different brand: a similar kettle, not ours.
    v = match.check_match(QUERY, DESCRIPTION, OTHER_PAGE, specs_with(dims=OURS, url=OTHER_PAGE.url))
    assert v.level == "near"


def test_near_similar_size_same_kind():
    v = match.check_match(QUERY, DESCRIPTION, OTHER_PAGE,
                          specs_with(dims=scaled(OURS, 1.15), url=OTHER_PAGE.url))
    assert v.level == "near"
    assert v.dimension_error == pytest.approx(0.15)


def test_near_model_matches_but_size_does_not():
    # Same model number, 40% bigger: the larger variant of the same product.
    v = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=scaled(OURS, 1.4)))
    assert v.level == "near"
    assert "variant" in v.reasons[-1]


def test_near_at_best_without_a_size_check():
    v = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=None))
    assert v.level == "near"
    assert v.dimension_error is None
    no_size = ObjectQuery(id="k", image_paths=())
    assert match.check_match(no_size, DESCRIPTION, PAGE, specs_with(dims=OURS)).level == "near"


def test_none_size_contradicts_and_no_model_number_ties_them():
    v = match.check_match(QUERY, DESCRIPTION, OTHER_PAGE,
                          specs_with(dims=scaled(OURS, 2.0), url=OTHER_PAGE.url))
    assert v.level == "none"


def test_near_same_brand_and_kind_in_another_size():
    # The maker's next size up: 35% bigger, no model number on the page, but
    # the brand & the kind of product match. Its weight is scaled by volume.
    no_model = ObjectDescription(category="kettle", brand="Acme")
    v = match.check_match(QUERY, no_model, PAGE, specs_with(dims=scaled(OURS, 1.35)))
    assert v.level == "near" and "another size" in v.reasons[-1]
    # Too different in size (beyond DIM_SIBLING_TOL), or another brand: none.
    assert match.check_match(QUERY, no_model, PAGE,
                             specs_with(dims=scaled(OURS, 1.8))).level == "none"
    assert match.check_match(QUERY, no_model, OTHER_PAGE,
                             specs_with(dims=scaled(OURS, 1.35))).level == "none"


def test_none_similar_size_but_unrelated_product():
    v = match.check_match(QUERY, DESCRIPTION, UNRELATED_PAGE,
                          specs_with(dims=scaled(OURS, 1.1), url=UNRELATED_PAGE.url))
    assert v.level == "none"


def test_none_no_size_and_only_a_category_match():
    v = match.check_match(QUERY, DESCRIPTION, OTHER_PAGE, specs_with(url=OTHER_PAGE.url))
    assert v.level == "none"


def test_levels_and_scores_are_ordered():
    exact = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=OURS))
    near = match.check_match(QUERY, DESCRIPTION, OTHER_PAGE, specs_with(dims=scaled(OURS, 1.15)))
    none = match.check_match(QUERY, DESCRIPTION, UNRELATED_PAGE, specs_with())
    assert (exact.level, near.level, none.level) == ("exact", "near", "none")
    assert exact.score > near.score > none.score
    from physest.search.types import MATCH_LEVELS
    assert {exact.level, near.level, none.level} <= set(MATCH_LEVELS)


# ---- text evidence --------------------------------------------------------------
def test_model_text_matching_ignores_punctuation_and_needs_a_digit():
    assert match.model_text_found("KT-200", "the kt 200 kettle") is True
    assert match.model_text_found("KT-200", "the kt-300 kettle") is False
    assert match.model_text_found("PRO", "pro pro pro") is None      # no digit: not a model number
    assert match.model_text_found("X1", "x1") is None                # too short
    assert match.model_text_found(None, "anything") is None


def test_brand_and_category_matching():
    assert match.brand_found("Acme", "ACME kettle") is True
    assert match.brand_found("Le Creuset", "le creuset dutch oven") is True
    assert match.brand_found("Le Creuset", "creuset le") is False     # words must be in order
    assert match.brand_found(None, "x") is None
    assert match.category_found("office chair", "ergonomic office chairs") is True
    assert match.category_found("office chair", "office desk") is False
    assert match.category_found("", "x") is None
    # Extra adjectives from the describer don't block a match, but the thing
    # itself (the last word) must be there.
    assert match.category_found("insulated water bottle", "Classic water bottle") is True
    assert match.category_found("insulated water bottle", "insulated water jug") is False
    assert match.category_found("vacuum insulated steel bottle", "glass bottle") is False
    # Short hyphenated names are compared without punctuation.
    assert match.category_found("yo-yo", "Butterfly XT YoYo") is True
    assert match.category_found("yo-yo", "spinning top") is False


# ---- the image hook -------------------------------------------------------------
def test_image_hook_is_optional_and_off_by_default():
    with_none = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=OURS))
    assert not any("image" in r for r in with_none.reasons)


def test_image_hook_can_confirm_or_veto_an_exact_match():
    # Same size, no text identity, but the photos match: upgraded to exact.
    v = match.check_match(QUERY, DESCRIPTION, OTHER_PAGE, specs_with(dims=OURS),
                          image_similarity=0.95)
    assert v.level == "exact"
    # Size & text agree, but the photos clearly differ: held back to near.
    v = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=OURS), image_similarity=0.2)
    assert v.level == "near"
    assert any("image similarity 0.20: different" in r for r in v.reasons)
    # An inconclusive score changes nothing.
    v = match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(dims=OURS), image_similarity=0.7)
    assert v.level == "exact"


# ---- estimate construction ------------------------------------------------------
EXACT = MatchVerdict(level="exact", score=0.9, dimension_error=0.01)
NEAR = MatchVerdict(level="near", score=0.5, dimension_error=0.15)
NONE = MatchVerdict(level="none", score=0.1)


def roundtrip(est):
    """Passing through the shared format's own dict checks proves it is valid."""
    return est_format.from_dict(est_format.to_dict(est))


def test_exact_match_with_item_weight_gives_a_tight_mass():
    est = to_estimate.to_estimate("kettle_01", EXACT, specs_with(dims=OURS, item_kg=0.86),
                                  dimensions_m=OURS, label="steel kettle")
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(0.86)
    assert spread(mass) == pytest.approx(0.86 * to_estimate.EXACT_REL_STD)
    assert (mass.units, mass.source, mass.reference) == ("kg", "exact_match", PAGE.url)
    assert est.dimensions_m == OURS and est.label == "steel kettle"
    assert roundtrip(est) == est


def test_near_match_scales_by_volume_and_is_wider():
    theirs = scaled(OURS, 1.1)                      # 10% bigger on every side
    est = to_estimate.to_estimate("kettle_01", NEAR, specs_with(dims=theirs, item_kg=1.0),
                                  dimensions_m=OURS)
    mass = est.params["mass"]
    ratio = 1.0 / 1.1 ** 3
    assert mid(mass) == pytest.approx(ratio)            # same density, smaller box
    # The near std, plus half of the correction as one more independent error.
    assert spread(mass) == pytest.approx(mid(mass) * math.hypot(
        to_estimate.NEAR_REL_STD, to_estimate.SCALE_STD_SHARE * (1 - ratio)))
    assert mass.source == "near_match"
    assert mass.reference == PAGE.url and "volume ratio" in mass.note
    assert roundtrip(est) == est


# ---------- scaling must not trust a nonsense size ----------
def near_mass(theirs, photo_check=None, error=0.15, ours=OURS):
    verdict = MatchVerdict(level="near", score=0.5, dimension_error=error)
    return to_estimate.mass_from_match(verdict, specs_with(dims=theirs, item_kg=1.0),
                                       ours, photo_check=photo_check)


def test_photo_check_same_means_the_weight_is_never_scaled():
    # The live failure: a multi-tool measured 10.2 x 3.1 x 1.3 cm, & its own
    # page listed 10.2 x 15.2 x 3.1 cm (closed length, open length, width).
    ours, listed = (0.102, 0.031, 0.013), (0.102, 0.152, 0.031)
    mass = near_mass(listed, photo_check="same", error=3.9, ours=ours)
    assert mid(mass) == pytest.approx(1.0)
    assert spread(mass) == pytest.approx(to_estimate.NEAR_NO_DIMS_REL_STD)   # sizes disagree: wide
    assert "not scaled" in mass.note and "does not fit ours" in mass.note
    # Sizes that do agree earn the tighter near std; still no scaling.
    mass = near_mass(scaled(OURS, 1.1), photo_check="same", error=0.10)
    assert mid(mass) == pytest.approx(1.0)
    assert spread(mass) == pytest.approx(to_estimate.NEAR_REL_STD)


def test_a_listed_size_of_another_shape_is_not_scaled_by():
    ours, listed = (0.102, 0.031, 0.013), (0.102, 0.152, 0.031)
    mass = near_mass(listed, photo_check="sibling", error=3.9, ours=ours)
    assert mid(mass) == pytest.approx(1.0)                              # not 0.09
    assert spread(mass) == pytest.approx(to_estimate.NEAR_NO_DIMS_REL_STD)
    assert "different shape" in mass.note


def test_scale_factor_is_bounded():
    # Same shape, but 1.3x bigger on every side: volume ratio 0.46, under the bound.
    mass = near_mass(scaled(OURS, 1.3), error=0.30)
    assert mid(mass) == pytest.approx(1.0) and "outside 0.5 to 2.0" in mass.note
    assert spread(mass) == pytest.approx(to_estimate.NEAR_NO_DIMS_REL_STD)
    assert to_estimate.scale_factor(OURS, scaled(OURS, 1.25))[0] == pytest.approx(1 / 1.25 ** 3)


def test_std_grows_with_the_scale_factor():
    small, large = near_mass(scaled(OURS, 1.02)), near_mass(scaled(OURS, 0.80))
    assert small.std / small.mean < large.std / large.mean
    ratio = 1 / 0.8 ** 3                                # 1.95: nearly the upper bound
    assert mid(large) == pytest.approx(ratio)
    assert large.std / large.mean > 0.5                 # never narrow after a big scale


def test_near_match_without_sizes_is_unscaled_and_widest():
    est = to_estimate.to_estimate("k", NEAR, specs_with(item_kg=1.0))
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(1.0)
    assert spread(mass) == pytest.approx(to_estimate.NEAR_NO_DIMS_REL_STD)
    assert est.dimensions_m is None
    assert roundtrip(est) == est


def test_shipping_weight_only_is_an_upper_bound_with_a_note():
    est = to_estimate.to_estimate("k", EXACT, specs_with(dims=OURS, shipping_kg=2.0),
                                  dimensions_m=OURS)
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(2.0 * to_estimate.SHIPPING_ITEM_FRACTION)
    assert mid(mass) < 2.0
    # The listed shipping weight sits exactly one std above the mean.
    assert mid(mass) + spread(mass) == pytest.approx(2.0)
    assert mass.source == "exact_match"
    assert "upper bound" in mass.note and "shipping weight" in mass.note
    assert roundtrip(est) == est


def test_item_weight_is_used_in_preference_to_shipping_weight():
    est = to_estimate.to_estimate("k", EXACT, specs_with(item_kg=0.86, shipping_kg=1.27))
    assert mid(est.params["mass"]) == pytest.approx(0.86)
    assert est.params["mass"].note is None


def test_stds_are_ordered_tight_to_wide():
    exact = to_estimate.to_estimate("k", EXACT, specs_with(dims=OURS, item_kg=1.0), OURS)
    vague = to_estimate.to_estimate(
        "k", EXACT, specs_with(dims=OURS, item_kg=1.0, note=extract.UNLABELLED_NOTE), OURS)
    ship = to_estimate.to_estimate("k", EXACT, specs_with(dims=OURS, shipping_kg=1.0), OURS)
    near = to_estimate.to_estimate("k", NEAR, specs_with(dims=OURS, item_kg=1.0), OURS)
    near_ship = to_estimate.to_estimate("k", NEAR, specs_with(dims=OURS, shipping_kg=1.0), OURS)

    def rel(e):
        return e.params["mass"].std / e.params["mass"].mean
    assert rel(exact) < rel(vague) < rel(ship) < rel(near) < rel(near_ship)
    # Near + shipping: the two uncertainties combine as independent errors.
    assert rel(near_ship) == pytest.approx(math.hypot(
        to_estimate.NEAR_REL_STD,
        to_estimate.SHIPPING_REL_STD_OF_PARCEL / to_estimate.SHIPPING_ITEM_FRACTION))
    assert "taken as the item weight" in vague.params["mass"].note


def test_no_match_gives_no_mass():
    est = to_estimate.to_estimate("k", NONE, specs_with(dims=OURS, item_kg=0.86), OURS)
    assert est.params == {}
    assert "mass" not in est.params
    assert roundtrip(est) == est


def test_a_match_with_no_weight_on_the_page_gives_no_mass():
    assert to_estimate.to_estimate("k", EXACT, specs_with(dims=OURS), OURS).params == {}


def test_tiny_objects_get_the_std_floor():
    est = to_estimate.to_estimate("k", EXACT, specs_with(item_kg=0.010))
    assert spread(est.params["mass"]) == pytest.approx(to_estimate.MIN_MASS_STD_KG)


def test_end_to_end_page_to_saved_estimate(tmp_path):
    # extract (regex, no model) -> match -> estimate -> save -> load.
    page = Candidate(url="https://shop.example/acme-kettle", title="Acme Kettle KT-200",
                     page_text='Item Weight: 1.9 lb\nShipping Weight: 2.8 lb\n'
                               'Product Dimensions: 9.5" x 8.25" x 7"\n')
    specs = extract.extract_specs_regex(page)
    verdict = match.check_match(QUERY, DESCRIPTION, page, specs)
    assert verdict.level == "exact"
    est = to_estimate.to_estimate(QUERY.id, verdict, specs, QUERY.dimensions_m, "kettle")
    path = tmp_path / "kettle_01.json"
    est_format.save(est, path)
    loaded = est_format.load(path)
    assert loaded == est
    assert mid(loaded.params["mass"]) == pytest.approx(1.9 * 0.45359237)
    assert loaded.params["mass"].source == "exact_match"


# ---- product names without a digit ------------------------------------------------
def test_product_name_counts_only_when_verbatim_in_the_title():
    found = match.product_name_found
    assert found("Huntsman", "Victorinox", "Victorinox Huntsman Pocket Knife - Red") is True
    assert found("BUTTERFLY XT", "Duncan", "Duncan Butterfly XT Yo-Yo") is True
    assert found("Butterfly XT", "Duncan", "Duncan Butterfly Yo-Yo, XT colours") is None  # not verbatim
    assert found("Victorinox", "Victorinox", "Victorinox knife") is None   # only the brand
    assert found("Pro", "Acme", "Acme Pro kettle") is None                 # too short
    assert found("KT-200", "Acme", "Acme KT-200") is None                  # has a digit: other rule
    assert found(None, "Acme", "x") is None


def test_product_name_in_the_title_is_identity_evidence():
    named = ObjectDescription(category="pocket knife", brand="Victorinox", model_text="Huntsman")
    page = Candidate(url="https://shop.example/k", title="Victorinox Huntsman Pocket Knife",
                     page_text="A knife.")
    v = match.check_match(QUERY, named, page, specs_with(dims=scaled(OURS, 1.35)))
    assert v.level == "near" and any("product name 'Huntsman'" in r for r in v.reasons)
    # In the body text only, it does not count (& is not held against the page).
    body_only = Candidate(url="https://shop.example/k", title="Pocket Knife",
                          page_text="Compare with the Victorinox Huntsman.")
    v = match.check_match(QUERY, named, body_only, specs_with(dims=OURS))
    assert not any("product name" in r for r in v.reasons)


# ---- the maker's own site ------------------------------------------------------------
def test_is_maker_page():
    assert match.is_maker_page("Klean Kanteen", "https://www.kleankanteen.com/products/x")
    assert match.is_maker_page("Stanley", "https://eu.stanley1913.com/products/x")
    assert not match.is_maker_page("Stanley", "https://www.rei.com/product/stanley-bottle")
    assert not match.is_maker_page(None, "https://www.rei.com/")
    assert not match.is_maker_page("GE", "https://www.gemshop.example/")   # too short to trust


# ---- the photo check can only lower a verdict ---------------------------------------
def test_photo_check_caps_exact_and_never_raises():
    exact = specs_with(dims=OURS)
    assert match.check_match(QUERY, DESCRIPTION, PAGE, exact, photo_check="same").level == "exact"
    for answer in ("sibling", "unclear"):
        v = match.check_match(QUERY, DESCRIPTION, PAGE, exact, photo_check=answer)
        assert v.level == "near" and f"photo check: {answer}" in v.reasons
    assert match.check_match(QUERY, DESCRIPTION, PAGE, exact,
                             photo_check="different").level == "none"
    # "same" does not lift a page the other evidence calls "none" or "near".
    assert match.check_match(QUERY, DESCRIPTION, UNRELATED_PAGE, specs_with(),
                             photo_check="same").level == "none"
    assert match.check_match(QUERY, DESCRIPTION, PAGE, specs_with(),
                             photo_check="same").level == "near"
    with pytest.raises(ValueError):
        match.check_match(QUERY, DESCRIPTION, PAGE, exact, photo_check="maybe")


# ---------- stated sizes, product names & pack counts ----------
def test_stated_size_match_compares_across_units():
    assert match.stated_size_match("NET WT 12 OZ (340g)", "SPAM Classic, 340 g can")
    assert match.stated_size_match("NET WT 1 LB", "Domino Sugar 16 oz Box")
    assert not match.stated_size_match("NET WT 12 OZ", "SPAM Classic 7 oz")
    assert not match.stated_size_match("12 FL OZ", "12 oz can")            # volume vs weight
    assert not match.stated_size_match("Classic", "SPAM Classic 12 oz")    # nothing printed
    assert match.quantities("10 3/4 OZ (305g)") == {"305 g"}               # not "4 oz"


def test_name_words_in_title_is_conservative():
    assert match.name_words_in_title("Baked Snack Crackers", "Cheez-It",
                                     "Cheez-It Baked Snack Crackers Original 12.4 oz")
    assert not match.name_words_in_title("Original", "Cheez-It", "Cheez-It Original")  # one word
    assert not match.name_words_in_title("Tomato Soup Condensed", "Brandt", "Brandt Chicken Soup")


def test_pack_count_reads_only_explicit_counts():
    assert extract.pack_count("EXPO Dry Erase Markers, Chisel Tip, 12/Pack")[0] == 12
    assert extract.pack_count("Master Lock Padlock, Set of 12")[0] == 12
    assert extract.pack_count("Soft Scrub Cleanser 6 x 36 oz")[0] == 6
    assert extract.pack_count("Markers, black, one dozen")[0] == 12
    assert extract.pack_count("Mustard 20 oz", "sold by the case") == (None, "by the case")
    for single in ("Cheez-It Crackers 12.4 oz Box", "Leather phone case", "Tea bags 100 ct",
                   "Board 2 x 4 inch", "Markers 12-Count"):
        assert extract.pack_count(single) == (1, "")


def test_net_weight_only_mass_and_pack_division():
    specs = ProductSpecs(url=PAGE.url, net_weight=SpecValue(0.340, "kg", "NET WT 12 OZ (340g)"))
    exact = MatchVerdict(level="exact", score=0.85)
    mass = to_estimate.mass_from_match(exact, specs)
    # Kind of package not given: B26's all-packages line supplies the shell.
    shell, shell_std, _ = allowance.shell_mass(allowance.UNKNOWN, 0.340)
    assert mid(mass) == pytest.approx(0.340 + shell) and "net weight" in mass.note
    assert "not recognised" in mass.note and "all-packages" in mass.note
    assert spread(mass) == pytest.approx(math.hypot(
        shell_std, to_estimate.EXACT_REL_STD * mid(mass), 0.0005))     # 340 g: rounded to 1 g
    # A net weight is per unit already: a pack count does not divide it.
    assert to_estimate.mass_from_match(exact, specs, pack_count=12).mean == mass.mean
    assert to_estimate.mass_from_match(exact, specs, pack_count=None) is None
    item = specs_with(item_kg=1.2)
    assert mid(to_estimate.mass_from_match(exact, item, pack_count=12)) == pytest.approx(0.1)


def test_stated_size_conflict_and_brand_plus_name_word():
    assert match.stated_size_conflict("NET WT 10.5 OZ (297 g)", "30.5 oz Can - Case of 6")
    assert not match.stated_size_conflict("NET WT 12 OZ (340g)", "340 g")
    assert not match.stated_size_conflict("Classic", "12 oz")        # nothing printed on ours
    assert not match.stated_size_conflict("12 FL OZ", "340 g")       # volume vs weight
    assert match.name_word_in_title("Classic; Glorious", "Brandt", "Brandt Classic, 12 oz")
    assert not match.name_word_in_title("Brandt", "Brandt", "Brandt Classic, 12 oz")


# ---------- B27: packaging allowance by kind of package ----------
def test_net_weight_allowance_depends_on_the_kind_of_package():
    specs = ProductSpecs(url=PAGE.url, net_weight=SpecValue(0.300, "kg", "Net weight: 300 g"))
    exact = MatchVerdict(level="exact", score=0.85)
    masses = {}
    for kind in ("glass_jar", "food_can", "plastic_bottle", "flexible_plastic"):
        mass = to_estimate.mass_from_match(exact, specs, package_type=kind,
                                           package_from="the page's title")
        shell, shell_std, _ = allowance.shell_mass(kind, 0.300)
        assert mid(mass) == pytest.approx(0.300 + shell)
        # The std is the line's own scatter, the usual exact-match share & half
        # the last printed digit.
        assert spread(mass) == pytest.approx(
            math.hypot(shell_std, to_estimate.EXACT_REL_STD * mid(mass), 0.0005))
        assert kind in mass.note and "the page's title" in mass.note
        masses[kind] = mass.mean
    # A glass jar is far heavier than a can, a can than a bottle, a bottle than film.
    assert (masses["glass_jar"] > masses["food_can"] > masses["plastic_bottle"]
            > masses["flexible_plastic"] > 0.300)
    assert masses["glass_jar"] > 0.300 * 1.5
    # An item weight is the whole object already: the kind changes nothing.
    item = ProductSpecs(url=PAGE.url, item_weight=SpecValue(0.5, "kg", "Item weight: 0.5 kg"))
    assert mid(to_estimate.mass_from_match(exact, item, package_type="glass_jar")) == pytest.approx(0.5)


def test_package_kind_reads_the_description_before_the_page_title():
    def described(category, materials=(), features=()):
        return ObjectDescription(category=category, materials=materials, features=features)

    kind = to_estimate.package_kind
    assert kind(described("pasta sauce jar", ("glass", "metal")))[0] == "glass_jar"
    assert kind(described("mustard bottle", ("plastic",)))[0] == "plastic_bottle"
    assert kind(described("canned meat", ("steel",), ("blue can",))) == (
        "food_can", "the photo description's 'blue can'")
    # The description names no package: the page's title is read.
    assert kind(described("breakfast cereal"), "Oat Crunch Cereal, 450 g Box") == (
        "carton_box", "the page's title")
    # The description wins over a page that sells another package.
    assert kind(described("jam jar", ("glass",)), "Jam, 12 oz squeeze bottle")[0] == "glass_jar"
    # Label wording is not a net bag, & nothing recognised is not a kind.
    assert kind(described("chocolate spread"), "Hazel Spread NET WT 13 OZ") == (None, "")
    assert kind(None, "") == (None, "")
    # The material says what the shape is made of; shape words in it are not read.
    assert kind(described("chocolate bar", ("plastic film wrapper",))) == (None, "")
    # A bottle of unknown material is not guessed at.
    assert kind(described("sauce bottle"))[0] is None


def test_to_estimate_takes_a_package_kind_and_an_optional_surface():
    from physest.surface import SurfaceCandidate, SurfaceEstimate, friction_with_surface

    specs = ProductSpecs(url=PAGE.url, materials=("glass",),
                         net_weight=SpecValue(0.300, "kg", "Net weight: 300 g"))
    exact = MatchVerdict(level="exact", score=0.85)
    plain = to_estimate.to_estimate("jar", exact, specs)
    assert set(plain.params) == {"mass"}                       # unchanged without a surface
    jar = to_estimate.to_estimate("jar", exact, specs, package_type="glass_jar")
    assert jar.params["mass"].mean > plain.params["mass"].mean
    wood = SurfaceEstimate(candidates=(SurfaceCandidate("wood", "hard", 0.9),),
                           classes=(("hard", 0.9),), unknown=0.1)
    on_wood = to_estimate.to_estimate("jar", exact, specs, surface=wood)
    assert on_wood.params["friction"] == friction_with_surface("glass", wood)
    assert on_wood.params["friction_static"] == friction_with_surface("glass", wood, "static")
    assert on_wood.params["mass"] == plain.params["mass"]
    assert est_format.from_dict(est_format.to_dict(on_wood)) == on_wood   # still a valid record


# ---------- B34: a listed weight is the median, & printed digits are rounded ----------
def test_a_listed_weight_is_the_median_of_the_estimate():
    from payoff.median import lognormal_median
    for verdict, rel in ((EXACT, to_estimate.EXACT_REL_STD), (NEAR, to_estimate.NEAR_NO_DIMS_REL_STD)):
        mass = to_estimate.mass_from_match(verdict, specs_with(item_kg=0.86))
        assert mass.std / mass.mean == pytest.approx(rel, rel=1e-3)
        assert mass.mean == pytest.approx(0.86 * math.sqrt(1 + rel ** 2), rel=1e-4)
        assert lognormal_median(mass.mean, mass.std) == pytest.approx(0.86)


@pytest.mark.parametrize("quote, kg, half_digit_kg", [
    ("Weight 0.1 lb", 0.1 * LB_KG, 0.05 * LB_KG),
    ("Weight: 1 lb", LB_KG, 0.5 * LB_KG),
    ("0.1 lb (45 g)", 0.1 * LB_KG, 0.0005),               # the finer of two prints of one weight
    ("7 lb 14 oz", 7.875 * LB_KG, 0.5 * LB_KG / 16),
    ("8 1/2 lb", 8.5 * LB_KG, 0.25 * LB_KG),
    ("1.250 kg", 1.25, 0.0005),
    ("2,5 kg", 2.5, 0.05),                                # decimal comma
    ("0,250 kg", 0.250, 0.0005),
    ("1.250,5 g", 1.2505, 0.00005),
    ("Weight (g): 136", 0.136, 0.0005),                   # the unit is in the label
    ("no number here", 0.136, 0.0),
])
def test_rounding_error_is_half_the_last_printed_digit(quote, kg, half_digit_kg):
    assert to_estimate.rounding_error(SpecValue(kg, "kg", quote)) == pytest.approx(half_digit_kg)


def test_a_coarsely_printed_weight_gets_the_rounding_in_its_std():
    specs = ProductSpecs(url=PAGE.url, item_weight=SpecValue(0.1 * LB_KG, "kg", "Item Weight 0.1 lb"))
    median, spread = median_and_spread(to_estimate.mass_from_match(EXACT, specs))
    assert median == pytest.approx(0.1 * LB_KG)
    assert spread == pytest.approx(math.hypot(0.05 * median, 0.05 * LB_KG))   # 45 +- 23 g, not 5
    # A pack's weight is divided, & its rounding with it.
    pack = to_estimate.mass_from_match(EXACT, specs, pack_count=10)
    assert "rounded" in pack.note


# ---- B33: material & origin words, single model tokens -------------------------------
def test_material_and_origin_words_are_not_a_product_name():
    for text in ("TITANIUM", "Stainless Steel", "Made in China", "STAINLESS STEEL CHINA"):
        title = f"Borealis {text} Ladle"
        assert match.product_name_found(text, None, title) is None
        assert not match.name_words_in_title(text, None, title)
        assert not match.name_word_in_title(text, None, title)
    assert match.model_text_found("18/10 Stainless Steel", "an 18/10 stainless steel pot") is None
    assert match.model_text_found("Made in China 2019", "made in china 2019") is None
    # A real name that contains such a word still counts, as a whole.
    assert match.product_name_found("Titanium Huntsman", None, "Titanium Huntsman Knife") is True


def test_a_model_token_is_matched_on_its_own():
    found = match.model_text_found
    assert found("Ice Guard Pitcher 3062", "Rubbermaid FG3062PRPERI") is True
    assert found("Ice Guard Pitcher 3062", "water pitchers /a/rubbermaid-3062-225") is True
    assert found("Ice Guard Pitcher 3062", "Bouncer pitcher, item 3062, blue") is True
    assert found("Acme Kettle KT-200 Stainless", "the KT200 kettle") is True
    assert found("Acme Kettle KT-200 Stainless", "the KT2000 kettle") is False


def test_short_or_unrelated_numbers_do_not_match_loosely():
    found = match.model_text_found
    assert found("Ice Guard Pitcher 3062", "Rubbermaid FG30625") is False
    assert found("Ice Guard Pitcher 3062", "sofa, $3062") is False
    assert found("Ice Guard Pitcher 3062", "pitcher for $30.62") is False
    assert found("Ice Guard Pitcher 306", "pitcher FG306PR") is False
    assert found("Pitcher 2019", "pitcher, spring2019 range") is False
    assert found("Bowl 1000 ml", "bowl AB1000X") is False       # an amount, not a model
    assert found("1/4 x 4", "SKU 814x40 foo") is False
    assert found("1/4 x 4", "slotted screwdriver, 1/4 x 4 in") is True   # a size, as a whole
    assert found("KT-200", "the KT-2000 kettle") is False
