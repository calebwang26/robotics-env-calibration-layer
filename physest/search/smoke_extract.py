"""A small real-world check of the spec extractor (B5) on live product pages.

This is a sanity check, NOT an evaluation: a dozen pages, picked by hand, each
with the answer written down below after reading the page by eye. It answers
"does the extractor read real, messy pages the way a careful person would?",
& it costs well under a cent.

What it does, per page:
    1. fetch the page with a plain HTTP request (saved to disk, so a re-run
       does not hit the site again);
    2. strip the HTML down to readable text;
    3. run extract_specs (one Claude call) & the regex-only extractor;
    4. compare the item weight with the expected one & print a table,
       followed by the tokens used & the estimated cost.

Why these pages & not ABO products: the plan was to use products from the ABO
listings (whose weight & size we have) fetched from a non-Amazon site. That
proved impractical: ABO is almost entirely Amazon's own brands, which are sold
nowhere else; the few outside brands either publish no weight on their own
site or no longer list the product; & the big retailers refuse plain HTTP
requests. One ABO product page from its maker's site is kept below as a
"there is no weight here, so say nothing" case.

Usage (needs a key in the environment):

    uv run --env-file .env python -m physest.search.smoke_extract

Pages & model calls go through the shared cache, so a rerun is free; the cost
printed at the end comes from the usage ledger. Add --no-model to run only
the free regex extractor, or --dump to print the lines of each page that
mention weight or size (used to write the answers).
"""

import argparse
import re

from physest.search import extract, ledger
from physest.search.cache import DEFAULT_CACHE_DIR, Cache
from physest.search.fetch import FetchError, fetch_page
from physest.search.types import Candidate

LB = 0.45359237

# The extracted item weight counts as right if within this fraction of the
# expected one (pages round; "171 g" vs "6.02 oz" differ by 0.2%).
TRUTH_TOL = 0.02

# (name, url, expected item weight in kg or None, expected shipping weight in
# kg or None, why the page is here). A tuple of weights means any is accepted. Expected values were read off each page
# by hand on 2026-12-19; they are what the PAGE says, which is all an
# extractor can be asked to get right.
PAGES = [
    ("iphone15_apple",
     "https://support.apple.com/en-us/111831",
     0.171, None, "maker's spec sheet; weight printed in oz & g"),
    ("iphone15_wikipedia",
     "https://en.wikipedia.org/wiki/IPhone_15",
     0.171, None, "two variants (15 & 15 Plus) on one page"),
    ("raspberrypi3_adafruit",
     "https://www.adafruit.com/product/3055",
     0.0412, None, "retailer; 'Product Weight: 41.2g / 1.5oz'"),
    ("stanley_bottle",
     "https://www.stanley1913.com/products/classic-legendary-bottle-1-5-qt",
     2 * LB, None, "maker; bare 'Weight: 2 lb.' split across lines"),
    ("victorinox_huntsman",
     "https://www.victorinox.com/en-US/Products/Swiss-Army-Knives/Medium-Pocket-Knives/Huntsman/p/1.3713",
     3.4 * LB / 16, None, "maker; '3.4 oz' in the table, '97 grams' in prose"),
    ("fujifilm_xt5",
     "https://fujifilm-x.com/global/products/cameras/x-t5/specifications/",
     0.5165, None, "two item weights (557 g with battery & card, 476 g without): the "
                   "variant rule should give their midpoint"),
    ("arduino_uno",
     "https://store.arduino.cc/products/arduino-uno-rev3",
     0.025, None, "TRAP: shop field 'Weight 0.05 kg' vs tech spec 'Weight 25 g'. Both are "
                  "bare 'Weight' labels, so the variant rule cannot tell & gives their "
                  "midpoint with a spread that covers both: a known miss"),
    ("lodge_skillet_webstaurant",
     "https://www.webstaurantstore.com/lodge-l8sk3-10-1-4-pre-seasoned-cast-iron-skillet/530L8SK3.html",
     None, 5.36 * LB, "TRAP: only a 'Shipping Weight' is listed"),
    ("ikea_lack",
     "https://www.ikea.com/us/en/p/lack-side-table-white-30449908/",
     None, 7 * LB + 14 * LB / 16, "TRAP: 'Weight: 7 lb 14 oz' is under Packaging"),
    ("uline_pallet_truck",
     "https://www.uline.com/Product/Detail/H-1043/Hand-Trucks/Uline-Steel-Hand-Truck",
     153 * LB, None, "industrial catalogue; 'Unit Weight: 153 lbs.'; size given as 2 numbers"),
    ("nintendo_switch",
     "https://www.nintendo.com/us/switch/tech-specs/",
     0.2994, None, "three consoles on one page (.71, .66 & .61 lb): the variant rule "
                   "should give the midpoint of the lightest & heaviest"),
    ("abo_logtote_maker",
     "https://classicaccessories.com/products/veranda-water-resistant-24-inch-jumbo-log-tote",
     None, None, "ABO item B005FTM8Y2 (ABO says 1 lb); maker's page lists no weight"),
]


# ---- reporting ------------------------------------------------------------------
def _kg(value):
    return "none" if value is None else f"{value.value:.4g} kg"


def _accepted(expected):
    """The expected value(s) as a tuple; empty means "nothing should be found"."""
    if expected is None:
        return ()
    return expected if isinstance(expected, tuple) else (expected,)


def _expect(expected):
    return " or ".join(f"{kg:.4g} kg" for kg in _accepted(expected)) or "none"


def _right(value, expected):
    wanted = _accepted(expected)
    if value is None or not wanted:
        return value is None and not wanted
    return any(abs(value.value - kg) <= TRUTH_TOL * kg for kg in wanted)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR,
                    help="the shared cache folder (data/ is git-ignored)")
    ap.add_argument("--no-model", action="store_true", help="regex extractor only; free")
    ap.add_argument("--dump", action="store_true",
                    help="print each page's lines about weight & size, then stop")
    a = ap.parse_args()

    cache = Cache(a.cache_dir)
    spent_before = len(ledger.read(a.cache_dir))
    complete = extract.make_complete(cache)
    rows = []
    for name, url, want_item, want_ship, why in PAGES:
        try:
            title, text = fetch_page(url, cache)
        except FetchError as e:  # a blocked or dead page is a result, not a crash
            rows.append(f"| {name} | FETCH FAILED: {e} | | | | | | |")
            continue
        candidate = Candidate(url=url, title=title, page_text=text)
        if a.dump:
            print(f"\n===== {name}  ({len(text)} characters)  {title}")
            for m in re.finditer(r"(?i)weigh|dimension|\b(width|height|depth|length)\b", text):
                print("   ", repr(text[max(0, m.start() - 60):m.end() + 100]))
            continue

        regex_specs = extract.extract_specs_regex(candidate)
        if a.no_model:
            specs, dropped = regex_specs, []
        else:
            answer = complete(extract.build_prompt(candidate), extract.SPEC_SCHEMA)
            specs, dropped = extract.specs_from_answer(answer, candidate)
            specs = extract.cross_check(specs, regex_specs)

        item_ok = _right(specs.item_weight, want_item)
        ship_ok = _right(specs.shipping_weight, want_ship)
        dims = ("none" if specs.dimensions_m is None else
                " x ".join(f"{d * 100:.1f}" for d in specs.dimensions_m) + " cm")
        rows.append(
            f"| {name} | {_kg(specs.item_weight)} | {_expect(want_item)} | "
            f"{'ok' if item_ok else 'WRONG'} | {_kg(specs.shipping_weight)} "
            f"(want {_expect(want_ship)}: {'ok' if ship_ok else 'WRONG'}) | {dims} | "
            f"{'all passed' if not dropped else '; '.join(dropped)} | "
            f"{_kg(regex_specs.item_weight)} |")
        print(f"done {name}", flush=True)
        for label, value in (("item", specs.item_weight), ("shipping", specs.shipping_weight)):
            if value is not None:
                print(f"     {label}: {value.value:.4g} kg from {value.quote!r}  [{value.note}]")

    if a.dump:
        return
    print("\n| page | item weight | expected | item | shipping weight | dimensions | "
          "quote checks | regex-only item weight |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    print("\nthis run: " + ledger.format_total(ledger.total(a.cache_dir, since=spent_before)))


if __name__ == "__main__":
    main()
