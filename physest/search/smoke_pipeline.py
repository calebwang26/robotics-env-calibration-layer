"""A real end-to-end check of the search pipeline on a dozen branded products.

    uv run --env-file .env python -m physest.search.smoke_pipeline

NOT part of the test suite: it needs the network & an API key, & it costs
money (about 5 to 10 US cents per product on the first run; a rerun is free
because every call is cached). The unit tests in tests/ use fakes instead.

For each product in PRODUCTS it downloads one photo, runs
`pipeline.run_pipeline` with the photo & the product's size, & compares the
estimated mass with the weight the maker publishes.

How to read the result, & what it does NOT show:

  * The reference weight is "published": the number on the maker's own page
    (or, where noted, a reseller's). Nobody weighed anything.
  * The photos are clean product shots (mostly the maker's own picture, which
    often shows the logo). A real scan of a real object is harder to identify.
  * The size given to the pipeline is the maker's published size, so the size
    check is as favourable as it can be. A measured size would differ by a
    few percent.
  * No sites are blocked, so the maker's page is allowed as a source. That is
    the intended use (look the object up), but it means this checks
    "can the chain find & read the right page", not "can it estimate a weight
    it has never seen".
"""

import argparse
import os
import urllib.request

from physest.search import ledger, pipeline
from physest.search.cache import DEFAULT_CACHE_DIR, Cache
from physest.search.fetch import USER_AGENT
from physest.search.types import ObjectQuery

IN = 0.0254
MM = 0.001

# (id, what it is, photo URL, size in metres or None, published kg, where published)
# Size is None when the maker does not publish all three sides.
PRODUCTS = [
    ("stanley_bottle", "Stanley Classic Legendary Bottle 1.5 qt",
     "https://www.stanley1913.com/cdn/shop/files/B2B_Web_PNG-The-Legendary-Classic-Bottle-"
     "1-5QT-Hammertone-Silver-Front_30af6c9a-5bbb-4770-8504-3422753ba06f.png",
     (4.7 * IN, 3.9 * IN, 14.1 * IN), 0.9072,
     "stanley1913.com: 'Weight: 2 lb.'"),
    ("victorinox_huntsman", "Victorinox Huntsman pocket knife",
     "https://imageengine.victorinox.com/transform/be27477a-5deb-4412-87dd-ba03f429520c/"
     "SAK_1-3713_S1",
     (3.6 * IN, 1.0 * IN, 0.8 * IN), 0.097,
     "victorinox.com: 'Weighs just 97 grams' (also 'Weight: 3.4 oz')"),
    ("arduino_uno", "Arduino Uno Rev3 board",
     "https://store.arduino.cc/cdn/shop/files/A000066_03.front_1200x900.jpg",
     None, 0.025,
     "store.arduino.cc tech specs: 'Weight 25 g' (only length & width are published)"),
    ("leatherman_wave", "Leatherman Wave+ multi-tool",
     "https://www.leatherman.com/cdn/shop/files/wave_20260402201902_5dib.jpg",
     (4.0 * IN, 1.2 * IN, 0.7 * IN), 0.241,
     "leatherman.com: 'Weight 8.5 oz'"),
    ("klean_kanteen_27", "Klean Kanteen Classic 27 oz bottle",
     "https://www.kleankanteen.com/cdn/shop/files/K27CFSS-BAL.jpg",
     (86.6 * MM, 86.6 * MM, 273.1 * MM), 0.2381,
     "kleankanteen.com: 'Weight 8.4 ounces (238.1 g)'"),
    ("fellow_stagg_ekg", "Fellow Stagg EKG electric kettle",
     "https://fellowproducts.com/cdn/shop/files/"
     "Web_PDP_StaggEKGElectricKettle-Pro_Sesame_Maple_1.png",
     (282 * MM, 172 * MM, 196 * MM), 1.400,
     "fellowproducts.com: 'Weight: 1,400 g (includes kettle base)'"),
    ("msr_pocketrocket2", "MSR PocketRocket 2 camping stove",
     "https://cascadedesigns.com/cdn/shop/files/09884_MSR_PocketRocket2.jpg",
     (0.033, 0.041, 0.079), 0.073,
     "msrgear.com: 'Minimum Weight: 2.6 oz (73 g)'"),
    ("fujifilm_xt5", "Fujifilm X-T5 camera body (a real photo, not a product shot)",
     "https://thumb.wikimedia.org/wikipedia/commons/thumb/3/31/"
     "Fujifilm_X-T5_4_nov_2022a.jpg/1280px-Fujifilm_X-T5_4_nov_2022a.jpg",
     (129.5 * MM, 91 * MM, 63.8 * MM), 0.557,
     "fujifilm-x.com: 'including battery and memory card: Approx. 557g' (476 g without)"),
    ("gsi_backpacker_mug", "GSI Outdoors Infinity Backpacker Mug",
     "https://gsioutdoors.com/cdn/shop/files/"
     "green-backpacker-mug_6d1f5b32-b32d-4b24-8bf3-b18bfa506bc3.jpg",
     (4.0 * IN, 3.6 * IN, 4.6 * IN), 0.0992,
     "gsioutdoors.com: 'weighs just 3.5 ounces'"),
    ("duncan_butterfly_xt", "Duncan Butterfly XT yo-yo",
     "https://duncantoys.com/cdn/shop/files/3514XP-T-BlueGreen-3QTR-medium.jpg",
     None, 0.05966,
     "duncantoys.com: 'Weight : 59.66 g' (no size is published)"),
    ("raspberry_pi_3b", "Raspberry Pi 3 Model B board",
     "https://www.adafruit.com/images/480x360/3055-04.jpg",
     (86.9 * MM, 58.5 * MM, 19.1 * MM), 0.0412,
     "adafruit.com (a reseller, not the maker): 'Product Weight: 41.2g'"),
    ("gopro_hero12", "GoPro HERO12 Black camera",
     "https://gopro.com/on/demandware.static/-/Sites-gopro-products/default/dwd62f3260/"
     "images/Product%20Images/cameras/CHDHX-121-master/plp-product-card-h12.png",
     (71.8 * MM, 50.8 * MM, 33.6 * MM), 0.154,
     "gopro.com: 'Weight 154g (Camera w/mounting fingers + Battery) 121g (Without Battery)'"),
]

_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
               "image/gif": ".gif"}


def download_photo(product_id, url, folder):
    """Save the photo under `folder` (once) & return its path. The file
    extension comes from what the server says the image is."""
    for ext in _EXTENSIONS.values():
        path = os.path.join(folder, product_id + ext)
        if os.path.exists(path):
            return path
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        kind = response.headers.get_content_type()
        data = response.read()
    if kind not in _EXTENSIONS:
        raise ValueError(f"not a supported image ({kind})")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, product_id + _EXTENSIONS[kind])
    with open(path, "wb") as f:
        f.write(data)
    return path


def _failure_reason(trace, mass, published):
    """One line on why a product has no mass, or a mass far from published."""
    if trace.description is None:
        return "describe failed"
    if mass is None:
        if not trace.candidates:
            return "search returned nothing readable"
        read = [t for t in trace.candidates if t.verdict is not None]
        if not read:
            return "no candidate page had readable text"
        levels = [t.verdict.level for t in read]
        with_weight = [t for t in read if t.specs.item_weight or t.specs.shipping_weight]
        if not with_weight:
            return f"no weight extracted from any of {len(read)} pages read"
        return f"pages with a weight were all verdict 'none' (levels: {', '.join(levels)})"
    if abs(mass.mean - published) > 2 * mass.std:
        return "mass is more than 2 std from published: see the trace"
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", help="run just these product ids")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--photo-dir", default=os.path.join("data", "search_smoke", "photos"))
    ap.add_argument("--trace-dir", default=os.path.join("data", "search_smoke", "traces"),
                    help="the full readable trace of each product is written here")
    a = ap.parse_args(argv)

    cache = Cache(a.cache_dir)
    spent_before = len(ledger.read(a.cache_dir))
    os.makedirs(a.trace_dir, exist_ok=True)
    rows = []
    for pid, name, photo_url, dims, published, where in PRODUCTS:
        if a.only and pid not in a.only:
            continue
        try:
            photo = download_photo(pid, photo_url, a.photo_dir)
        except Exception as e:  # a missing photo is a result, not a crash
            rows.append(f"| {name} | PHOTO FAILED: {type(e).__name__} {e} | | | | | | | |")
            continue
        query = ObjectQuery(id=pid, image_paths=(photo,), dimensions_m=dims)
        estimate, trace = pipeline.run_pipeline(query, cache=cache)
        with open(os.path.join(a.trace_dir, pid + ".txt"), "w", encoding="utf-8") as f:
            f.write(pipeline.format_trace(estimate, trace))

        d = trace.description
        identified = f"{d.brand or '?'} / {d.model_text or '?'}" if d else "(no description)"
        chosen = trace.candidates[trace.chosen] if trace.chosen is not None else None
        level = chosen.verdict.level if chosen and chosen.verdict else "-"
        mass = estimate.params.get("mass")
        if mass is not None:
            z = abs(mass.mean - published) / mass.std
            est = f"{mass.mean * 1000:.1f} +- {mass.std * 1000:.1f} g"
            err = f"{(mass.mean - published) / published:+.0%}"
            in1, in2 = ("yes" if z <= 1 else "no"), ("yes" if z <= 2 else "no")
        else:
            est, err, in1, in2 = "(none)", "", "-", "-"
        cost = trace.cost.get("cost_usd", 0.0)
        reason = _failure_reason(trace, mass, published)
        flags = "; ".join(trace.flags)
        rows.append(f"| {name} | {identified} | {level} | {est} | {published * 1000:.1f} g | "
                    f"{err} | {in1} | {in2} | ${cost:.3f} | {reason}{' FLAG: ' + flags if flags else ''} |")
        print(f"done: {pid}: {est} vs {published * 1000:.1f} g ({level})", flush=True)

    print("\n| product | identified as (brand / model) | best match | estimated mass | "
          "published | error | in 1 std | in 2 std | cost | failure reason / flags |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    print("\nthis run: " + ledger.format_total(ledger.total(a.cache_dir, since=spent_before)))
    print("all runs in this cache: " + ledger.format_total(ledger.total(a.cache_dir)))
    print(f"traces written to {a.trace_dir}/")


if __name__ == "__main__":
    main()
