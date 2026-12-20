"""Container tables (tracker item B26): contents densities, package types,
the packaging allowance, & the Open Food Facts loader. No network: the
loaders are fed rows written in the test."""

import json
import math
import random

import pytest

from physest.containers import allowance, contents, package_types, sourcecheck
from physest.containers.evals import fit_allowance, off


# ---- contents table -----------------------------------------------------------
def test_table_loads_and_every_row_is_sourced():
    table = contents.load_contents()
    assert len(table) >= 30
    for row in table.values():
        assert row.quotes and row.kind in contents.KINDS
        assert 50 <= row.density_low <= row.density_high <= 2000
        assert row.density_std >= 0.01 * row.density_mean
        assert all(u.startswith("https://") for u in row.source_urls)


@pytest.mark.parametrize("text, unit, want", [
    ("Water, liquid, 20 °C 0.998 TB", "g/ml", (998, 998)),
    ("Milk (at 15.6 C) 1.02-1.05 CSG x", "g/ml", (1020, 1050)),
    ("Fruit juice 1.06 FNDDS 4.1", "g/ml", (1060, 1060)),       # 4.1 is the source's name
    ("Soft drinks, cola type 1.040 UK 6th", "g/ml", (1040, 1040)),
    ("Carbonated beverage, tonic water 1.02 1.02 USDA x", "g/ml", (1020, 1020)),
    ("Milk 15 1020 - 1050", "kg/m^3", (1020, 1050)),             # 15 is a temperature
    ("Relative density : 1.02 g/cm3", "g/ml", (1020, 1020)),     # the 3 of cm3 is not a value
    ("Sugar, granulated 800", "kg/m^3", (800, 800)),
])
def test_density_is_parsed_from_the_end_of_the_quote(text, unit, want):
    assert contents.parse_density(text, unit) == pytest.approx(want)


@pytest.mark.parametrize("text", ["Water", "Lead shot 11.3 TB", "Feathers 0.002 TB"])
def test_missing_or_implausible_density_is_refused(text):
    with pytest.raises(contents.ContentsError):
        contents.parse_density(text, "g/ml")


def test_lookup_by_alias_without_fuzzy_matching():
    assert contents.lookup("Olive Oil").name == "vegetable oil"
    assert contents.lookup("corn-flakes").name == "breakfast cereal"
    assert contents.lookup("oil paint") is None


def test_a_lone_quote_gets_a_wider_floor_than_several():
    table = contents.table()
    one, many = table["soy sauce"], table["water"]
    assert one.density_std / one.density_mean == pytest.approx(0.03)
    assert many.density_std / many.density_mean == pytest.approx(0.01, abs=1e-3)
    # Granular goods: packing matters, so never tighter than 12%.
    assert table["flour"].density_std / table["flour"].density_mean >= 0.12


def test_sourcecheck_finds_quotes_and_reports_missing_ones(tmp_path):
    for key in contents.load_sources():
        (tmp_path / key).mkdir()
    # One fake page holding every quote of its source but with odd spacing & case.
    rows = contents.load_contents().values()
    by_source = {}
    for row in rows:
        for q in row.quotes:
            by_source.setdefault(q.source.key, []).append(q.text)
    for key, quotes in by_source.items():
        kept = [q for q in quotes if q != "Water 1 CG x"]  # drop one quote
        text = "\n".join(q.upper().replace(" ", "   ") for q in kept)
        (tmp_path / key / "page.txt").write_text(text, encoding="utf-8")
    found, missing, unsaved = sourcecheck.check(str(tmp_path))
    assert not unsaved
    assert [(name, key) for name, key, _ in missing] == [("water", "fao_density")]
    assert found == sum(len(v) for v in by_source.values()) - 1


def test_sourcecheck_reports_sources_never_fetched(tmp_path):
    found, missing, unsaved = sourcecheck.check(str(tmp_path))
    assert found == 0 and not missing and set(unsaved) == set(contents.load_sources())


# ---- package types ------------------------------------------------------------
@pytest.mark.parametrize("parts, unit, want", [
    ([("en:jar", "en:clear-glass"), ("en:lid", "en:steel")], "g", "glass_jar"),
    ([("en:bottle", "en:pet-1-polyethylene-terephthalate"), ("en:bottle-cap", "en:plastic")],
     "ml", "plastic_bottle"),
    ([("en:bottle", "en:green-glass"), ("en:capsule", "en:aluminium")], "ml", "glass_bottle"),
    ([("en:box", "en:cardboard"), ("en:bag", "en:plastic")], "g", "carton_box"),  # cereal
    ([("en:bag", "en:plastic")], "g", "flexible_plastic"),
    ([("en:bag", "en:paper")], "g", "paper_bag"),
    ([("en:can", "en:aluminium")], "ml", "drink_can"),
    ([("en:can", "en:steel")], "g", "food_can"),
    ([("en:food-can", "en:metal")], "g", "food_can"),
    ([("en:brick", "en:tetra-pak")], "ml", "beverage_carton"),
    ([("en:pot", "en:pp-5-polypropylene"), ("en:seal", "en:aluminium")], "g", "plastic_pot"),
    ([("en:tray", "en:plastic"), ("en:film", "en:plastic")], "g", "tray_pack"),
    ([("en:lid", "en:steel")], "g", "other"),          # a closure alone decides nothing
    ([("", "")], "g", "other"),
])
def test_package_type_from_open_food_facts_tags(parts, unit, want):
    assert package_types.package_type(parts, unit) == want


@pytest.mark.parametrize("text, want", [
    ("Clear glass jar, metal lug cap", "glass_jar"),
    ("Paperboard box, plastic outer wrap", "carton_box"),
    ("2-piece steel can, paper label", "food_can"),
    ("PET bottle with PP cap", "plastic_bottle"),
    ("Plastic pillow pouch", "flexible_plastic"),
])
def test_package_type_from_plain_words(text, want):
    assert package_types.package_type_from_text(text) == want


def test_every_result_is_a_listed_type():
    for parts in ([("zz:whatever", "en:wood")], [("en:tube", "en:plastic")]):
        assert package_types.package_type(parts) in package_types.PACKAGE_TYPES


# ---- allowance ----------------------------------------------------------------
def test_committed_allowance_file_loads_and_is_sane():
    lines = allowance.load()
    assert allowance.UNKNOWN in lines
    assert set(lines) - {allowance.UNKNOWN} <= set(package_types.PACKAGE_TYPES)
    # Glass weighs far more for what it holds than a plastic bag does.
    glass, _, _ = allowance.shell_mass("glass_jar", 0.3)
    bag, _, _ = allowance.shell_mass("flexible_plastic", 0.3)
    assert glass > 10 * bag
    for t in lines:
        shell, std, how = allowance.shell_mass(t, 0.3)
        assert 0 < shell < 0.6 and std > 0 and "weighed products" in how


def test_unknown_package_type_falls_back_and_says_so():
    shell, std, how = allowance.shell_mass("amphora", 0.3)
    assert (shell, std) == allowance.shell_mass(allowance.UNKNOWN, 0.3)[:2]
    assert "not known" in how


def test_extrapolation_is_flagged():
    _, _, how = allowance.shell_mass("glass_jar", 20.0)  # a 20 kg jar
    assert "extrapolation" in how


def test_fit_recovers_a_known_line():
    rng = random.Random(0)
    pairs = []
    for _ in range(4000):
        net = math.exp(rng.uniform(math.log(50), math.log(2000)))
        pairs.append((net, math.exp(1.0 + 0.5 * math.log(net) + rng.gauss(0, 0.3))))
    line = fit_allowance.fit_line("x", pairs)
    assert line.a == pytest.approx(1.0, abs=0.1)
    assert line.b == pytest.approx(0.5, abs=0.02)
    assert line.sigma == pytest.approx(0.3, abs=0.02)
    assert line.shell_g(100) == pytest.approx(math.exp(1.0) * 10, rel=0.05)


def test_fit_is_not_dragged_by_wild_entries():
    pairs = [(100.0, 10.0)] * 95 + [(100.0, 4000.0)] * 5   # 5% typing slips
    line = fit_allowance.fit_line("x", pairs)
    assert line.shell_g(100) == pytest.approx(10.0)


# ---- Open Food Facts loader ---------------------------------------------------
def _row(code, net=340, unit="g", complete=True, parts=(("en:jar", "en:glass", 1, 200.0),)):
    return {"code": code, "product_name": "x", "quantity": f"{net} {unit}",
            "product_quantity": str(net), "product_quantity_unit": unit,
            "packagings": [{"shape": s, "material": m, "number_of_units": n,
                            "weight_measured": w} for s, m, n, w in parts],
            "packagings_complete": complete, "categories_tags": ["en:olive-oils"]}


def test_packaging_mass_counts_units():
    p = off.parse_product(_row("1", parts=(("en:pot", "en:plastic", 4, 5.0),
                                           ("en:sleeve", "en:cardboard", None, 12.0))))
    assert p.packaging_g == pytest.approx(32.0)  # 4 pots + 1 sleeve
    assert p.package_type == "plastic_pot" and p.contents_name == "vegetable oil"


@pytest.mark.parametrize("change, reason", [
    (dict(complete=False), "not marked complete"),
    (dict(parts=(("en:jar", "en:glass", 1, None),)), "no measured weight"),
    (dict(unit="kg"), "no net quantity"),
    (dict(net=20000), "outside 5 g to 5 kg"),
    (dict(parts=(("en:jar", "en:glass", 1, 200000.0),)), "implausible"),
])
def test_usable_rule(change, reason):
    ok, why = off.usable(off.parse_product(_row("1", **change)))
    assert not ok and reason in why
    assert off.usable(off.parse_product(_row("1")))[0]


def test_halves_are_stable_and_roughly_even():
    halves = [off.half(str(i)) for i in range(2000)]
    assert off.half("3017620422003") == off.half("3017620422003")
    assert 900 < halves.count("fit") < 1100


def test_fit_reads_only_the_fit_half(tmp_path):
    path = tmp_path / "off.jsonl"
    codes = [str(i) for i in range(400)]
    with open(path, "w", encoding="utf-8") as f:
        for c in codes:
            # Held-out products are given an absurd shell: if the fit read
            # them, the fitted line would move.
            shell = 200.0 if off.half(c) == "fit" else 900.0
            f.write(json.dumps(_row(c, parts=(("en:jar", "en:glass", 1, shell),))) + "\n")
    products = fit_allowance.fit_products(str(path))
    assert products and all(off.half(p.code) == "fit" for p in products)
    lines = fit_allowance.fit_all(products)
    assert lines["glass_jar"].shell_g(340) == pytest.approx(200.0)
    out = tmp_path / "allowance.csv"
    fit_allowance.write(lines, str(out))
    assert allowance.load(str(out))["glass_jar"].n == len(products)
