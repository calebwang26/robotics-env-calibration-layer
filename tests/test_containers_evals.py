"""The scoring code behind the B26 results (physest/containers/evals/).

No network, no key, & none of the downloaded data: each test builds a tiny
input by hand, so a wrong number in RESULTS.md cannot come from a scoring bug
these tests would have caught.
"""

import json

import pytest

from physest.containers import extract
from physest.containers.evals import (pages, run_pages, run_rated_load, run_thesis, run_ycb,
                                      scoring)
from physest.search.types import SpecValue

LB = 0.45359237


def case(predicted, std, truth, net, kind="food_can"):
    return scoring.Case("x", kind, predicted, std, truth, net, shell_predicted=predicted - net,
                        shell_truth=truth - net)


def test_summarise_counts_errors_and_coverage():
    cases = [case(1.00, 0.05, 1.04, 0.90),    # 3.8% off, inside 1 std
             case(1.00, 0.05, 1.08, 0.90),    # 7.4% off, inside 2 std only
             case(1.00, 0.05, 1.25, 0.90),    # 20% off, outside both
             case(1.00, 0.05, 1.00, 0.90)]    # exact
    s = scoring.summarise(cases)
    assert s["n"] == 4
    assert s["within_5"] == 0.5 and s["within_10"] == 0.75
    assert s["inside_1_std"] == 0.5 and s["inside_2_std"] == 0.75
    assert s["baseline_within_5"] == 0.0                # net alone is always 10% or more short
    assert s["median_signed_error"] < 0                 # this model leans light
    assert scoring.summarise([]) == {"n": 0}


def test_table_and_by_kind():
    cases = [case(1.0, 0.1, 1.0, 0.9, "glass_jar"), case(1.0, 0.1, 1.0, 0.9),
             case(1.0, 0.1, 1.0, 0.9)]
    groups = scoring.by_kind(cases)
    assert [k for k, _ in groups] == ["food_can", "glass_jar"]
    text = scoring.table([("all", cases), ("empty", [])])
    assert text.count("\n") == 3 and "| all | 3 |" in text and "| empty | 0 |" in text


THESIS = """\
front matter 12 Soup Campbell 305 10.75 310.00 1 2 3
Appendix C
Additional Product Category Data Tables
C.1 Soup Product Group
Product Product Brand Label Label Measured
Number Category Name Weight, g Weight, oz Weight, g
12 Soup Campbell 305 10.75 310.00 2.5 124 90
310.00 2.5 124 90
13 Soup Damaged 1 13 4 106.7 6.0 17.5 8
14 Soup Halffull 454 16 150.00 1 1 1
15 Soup Nototal 454 16 460.00 1 1 1
Product Material Packaging Surface Area, Thickness. Volume Description
12 TOTAL 52.300 300.10 0.020 6.6 3-piece steel can, paper
label
Steel can 50.000 280.0 0.02 6.0
13 TOTAL 78.450 190.96 0.3765 55.840 Clear glass jar, metal lug cap
14 TOTAL 50.000 190.96 0.3765 55.840 Steel can
C.2 Juice Product Group
Product Product Brand Label Label Measured Measured
Number Category Name Weight, ml fl.oz. ml fl.oz.
20 Juice Tropicana 946 32 950 32.1 4 240 110
20 TOTAL 30.500 900.0 0.05 40.0 Gable top paperboard carton
"""


def test_thesis_parser_keeps_only_rows_that_check_themselves():
    products, counts = run_thesis.parse(THESIS)
    assert [p.number for p in products] == [12, 20]
    assert counts == {"candidate rows": 5, "label units disagree": 1,
                      "measured weight out of range": 1, "no packaging total": 1}
    soup, juice = products
    assert (soup.label, soup.measured, soup.packaging_g) == (305.0, 310.0, 52.3)
    assert soup.description == "3-piece steel can, paper label"     # the line break is joined
    assert soup.package_type == "food_can" and not soup.by_volume
    assert juice.by_volume and juice.package_type == "beverage_carton"
    # Only the product sold by weight gets a gross-mass case; truth is what was weighed.
    (c,) = run_thesis.cases(products)
    assert c.truth == pytest.approx(0.3623) and c.net == pytest.approx(0.305)
    assert len(run_thesis.shell_errors(products)) == 2
    # Too few products: reported as unusable, never scored.
    assert "unusable" in run_thesis.report(products, counts)


def test_ycb_run_reads_every_fixed_row(tmp_path):
    results = run_ycb.run()
    assert len(results) == 10 and all(c is not None for _, c, _ in results)
    soup = next(c for r, c, _ in results if r["name"] == "Tomato soup can")
    assert soup.net == pytest.approx(0.305, abs=1e-3) and soup.truth == pytest.approx(0.349)
    assert "Tier A" in run_ycb.report(results)


def test_pages_are_collected_from_a_run_folder(tmp_path):
    (tmp_path / "search_cache" / "extract").mkdir(parents=True)
    (tmp_path / "traces").mkdir()

    def save(name, url, text):
        prompt = f"Read it.\nPage URL: {url}\nPage title: T\n\nPage text:\n<page>\n{text}\n</page>"
        (tmp_path / "search_cache" / "extract" / name).write_text(
            json.dumps({"request": {"messages": [{"role": "user", "content": prompt}]}}))

    save("a.json", "https://shop.example/soup", "soup " * 200)
    save("b.json", "https://shop.example/soup", "short copy of the same page " * 20)
    save("c.json", "https://shop.example/robot", "Robot or human?")          # too short
    save("d.json", "https://shop.example/drill", "drill " * 200)             # not a package
    (tmp_path / "traces" / "005_tomato_soup_can.txt").write_text(
        "fetched https://shop.example/soup, & https://shop.example/robot.")
    (tmp_path / "traces" / "035_power_drill.txt").write_text("https://shop.example/drill")
    found = pages.collect(str(tmp_path))
    assert [(p["url"], p["objects"]) for p in found] == [
        ("https://shop.example/soup", ["005_tomato_soup_can"])]
    assert len(found[0]["text"]) == 1000                                     # the longest copy
    assert pages.read_sample(found, 5) == found


def test_page_reader_is_compared_with_my_reading():
    page = {"url": "https://shop.example/soup", "title": "Soup", "text": "",
            "objects": ["005_tomato_soup_can"]}
    key = pages.url_hash(page["url"])[:8]
    readings = {key: {"url_hash": key, "object": "soup can", "net_accepted": "10.75|none",
                      "pack_accepted": "none"}}
    right = extract.ContainerFacts(net_mass=SpecValue(10.75 * run_pages.OZ_KG, "kg"))
    wrong = extract.ContainerFacts(net_mass=SpecValue(129 * run_pages.OZ_KG, "kg"), pack_count=12)
    out = run_pages.run([page], {"right": lambda p: right, "wrong": lambda p: wrong,
                                 "blank": lambda p: extract.ContainerFacts()}, readings)
    assert out["right"]["checked"][0][3:] == (True, True)
    assert out["wrong"]["checked"][0][3:] == (False, False)
    assert out["blank"]["checked"][0][3:] == (True, True)       # "none" was an accepted reading
    assert out["right"]["stated"]["net_contents"] == 1 and out["blank"]["single_net"] == 0
    assert "| soup can" in run_pages.report(out)


def test_rated_load_scoring():
    reading = {"states_load": "yes", "ratings_lb": "300;1200", "primary_lb": "1200"}
    per_shelf = SpecValue(300 * LB, "kg", note="per shelf")
    total = SpecValue(1200 * LB, "kg", note="total")
    good = run_rated_load.score(
        extract.ContainerFacts(max_load=total, max_load_options=(per_shelf, total)), reading)
    assert good["stated_ok"] and good["options_ok"] and good["primary_ok"]
    partial = run_rated_load.score(
        extract.ContainerFacts(max_load=per_shelf, max_load_options=(per_shelf,)), reading)
    assert partial["stated_ok"] and not partial["options_ok"] and not partial["primary_ok"]
    none = {"states_load": "no", "ratings_lb": "", "primary_lb": ""}
    assert all(run_rated_load.score(extract.ContainerFacts(), none)[k]
               for k in ("stated_ok", "options_ok", "primary_ok"))
    invented = run_rated_load.score(
        extract.ContainerFacts(max_load=total, max_load_options=(total,)), none)
    assert not invented["stated_ok"] and not invented["primary_ok"]


def test_fixed_lists_are_consistent():
    products = run_rated_load._rows(run_rated_load.PRODUCTS)
    readings = {r["id"]: r for r in run_rated_load._rows(run_rated_load.READINGS)}
    assert len(products) == 16 and {p["id"] for p in products} == set(readings)
    assert sum(r["states_load"] == "yes" for r in readings.values()) == 7
    assert len(run_pages.load_readings()) == pages.N_READ
