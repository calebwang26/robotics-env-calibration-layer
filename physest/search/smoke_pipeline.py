"""Real end-to-end checks of the search pipeline on branded & unbranded products.

    uv run --env-file .env python -m physest.search.smoke_pipeline --set dev
    uv run --env-file .env python -m physest.search.smoke_pipeline --set heldout

NOT part of the test suite: it needs the network & an API key, & it costs
money (about 4 to 8 US cents per product on the first run; a rerun is free
because every call is cached). The unit tests in tests/ use fakes instead.

Product sets:

  dev      the 12 products of the first live run (tracker item B13). The
           chain's rules were changed after looking at these results, so a
           score on this set says little.
  heldout4 10 objects with no brand, logo or text in the photo, for the one
           live test of reverse image search (B28). 5 ordinary photos & 5
           catalogue photos. Fixed before any lookup; the scoring rule is in
           the comment above the list.
  heldout3 10 packaged goods (9 foods & drinks, 1 battery), chosen before the
           rules for net weight, pack listings & dimension-less "exact" were
           run on any of them.
  heldout2 10 more branded products, chosen before the B19 rule changes were
           run on them (the 20 below had been looked at by then).
  heldout  20 products chosen & written down here BEFORE the hardened chain
           (B14) was run on them, & not used to change any rule afterwards.
           14 are branded; 6 show no brand or logo in the photo. For those 6
           the photo & the reference weight come from one shop's listing, &
           that shop's site is blocked from the search, so the chain has to
           find the product somewhere else or admit it can't.

For each product it downloads one photo, runs `pipeline.run_pipeline` with
the photo & the product's size, & compares the estimated mass with the
published weight.

How to read the result, & what it does NOT show:

  * The reference weight is "published": the number on the maker's own page
    (or, where noted, a reseller's or the listing's). Nobody weighed anything.
  * Most photos are clean product shots. The ones marked "real photo" are
    ordinary photographs from Wikimedia Commons.
  * The size given to the pipeline is the published size, so the size check
    is as favourable as it can be. A measured size would differ by a few
    percent. Where the maker publishes fewer than three sides, no size is given.
  * For branded products nothing is blocked, so the maker's page is allowed
    as a source: that tests "can the chain find & read the right page", not
    "can it estimate a weight it has never seen".

"Right page" columns. Each product has a rule (`same`) that says, from a
page's title & address alone, whether the page is about this very product:
every group in `must` needs one of its words present, & no `must_not` word
may be. It is a rough automatic check, written before the run; the chosen
pages were also read by a person for the report.
"""

import argparse
import json
import os
import urllib.request

from physest.search import ledger, pipeline, reverse_image
from physest.search.cache import DEFAULT_CACHE_DIR, Cache
from physest.search.fetch import USER_AGENT
from physest.search.types import ObjectQuery

IN = 0.0254
MM = 0.001

# (id, what it is, photo URL, size in metres or None, published kg, where published)
# Size is None when the maker does not publish all three sides.
DEV = [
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


LB = 0.45359237


def P(id, name, photo, dims, kg, where, must, must_not=(), block=(), tags=()):
    """One held-out product. `must` is a list of groups (each a tuple of
    alternatives); `tags` are any of "unbranded", "siblings", "real photo"."""
    return {"id": id, "name": name, "photo": photo, "dims": dims, "kg": kg, "where": where,
            "must": must, "must_not": must_not, "block": block, "tags": tags}


_COMMONS = "https://thumb.wikimedia.org/wikipedia/commons/thumb/"
_YAMAZAKI = "https://cdn.shopify.com/s/files/1/0066/5737/6307/files/"
_EASTFORK = "https://cdn.shopify.com/s/files/1/2281/6071/products/"

# Chosen 2026-12-19, before the hardened chain was run on any of them.
HELDOUT = [
    # ---- branded: the maker's published weight, nothing blocked ----
    P("homepod_mini", "Apple HomePod mini",
      _COMMONS + "3/3f/HomePod_mini_2024.jpg/1280px-HomePod_mini_2024.jpg",
      (97.9 * MM, 97.9 * MM, 84.3 * MM), 0.345,
      "support.apple.com/en-us/111914: 'Weight: 0.76 pound (345 grams)'",
      must=[("homepod mini", "homepod-mini")], tags=("real photo",)),
    P("leatherman_skeletool", "Leatherman Skeletool multi-tool",
      "https://www.leatherman.com/cdn/shop/files/skeletool_20260402201835_h7kd.jpg",
      (4.0 * IN, 1.24 * IN, 0.52 * IN), 5 * LB / 16,
      "leatherman.com: 'Weight 5 oz'",
      must=[("skeletool",)], must_not=(" cx", "-cx", "kbx", "kb ", " rx", "-rx"),
      tags=("siblings",)),
    P("leatherman_micra", "Leatherman Micra keychain tool",
      "https://www.leatherman.com/cdn/shop/files/micra_20260402201535_gze7.jpg",
      (2.5 * IN, 0.75 * IN, 0.37 * IN), 1.8 * LB / 16,
      "leatherman.com: 'Weight 1.8 oz'", must=[("micra",)]),
    P("victorinox_classic_sd", "Victorinox Classic SD pocket knife",
      "https://imageengine.victorinox.com/transform/bf6fa8ec-6a22-4da9-8486-077c9764573e/"
      "SAK_0_6223__S1",
      (2.3 * IN, 0.7 * IN, 0.4 * IN), 0.8 * LB / 16,
      "victorinox.com: 'Weight: 0.8 oz'",
      must=[("classic sd", "classic-sd")], must_not=("alox",), tags=("siblings",)),
    P("victorinox_spartan", "Victorinox Spartan pocket knife",
      "https://imageengine.victorinox.com/transform/3e41526b-7ced-4cc1-8fee-c8447ed9d818/"
      "SAK_1_3603_S1",
      (3.6 * IN, 1.0 * IN, 0.6 * IN), 2.1 * LB / 16,
      "victorinox.com: 'Weight: 2.1 oz'", must=[("spartan",)], tags=("siblings",)),
    P("arduino_mega_2560", "Arduino Mega 2560 Rev3 board (no size given)",
      "https://store.arduino.cc/cdn/shop/files/A000067_00.front_1200x900.jpg",
      None, 0.037,
      "store.arduino.cc tech specs: 'Weight 37 g' (only length & width are published)",
      must=[("mega",), ("2560",)], tags=("siblings",)),
    P("arduino_nano", "Arduino Nano board (no size given)",
      "https://store.arduino.cc/cdn/shop/files/A000005_03.front_1200x900.jpg",
      None, 0.007,
      "store.arduino.cc tech specs: 'Weight 7 g' (only length & width are published)",
      must=[("nano",)], must_not=("every", "33", "esp32", "rp2040", "matter"),
      tags=("siblings",)),
    P("stanley_quencher_40", "Stanley Quencher H2.0 tumbler 40 oz",
      "https://www.stanley1913.com/cdn/shop/files/"
      "B2B_Web_PNG-TheQuencherH2.OFlowStateTumbler40OZ-Cream2.0-Front.png",
      (3.54 * IN, 5.43 * IN, 11.02 * IN), 1.18 * LB,
      "stanley1913.com: 'Weight: 1.18 lb.'",
      must=[("quencher",), ("40",)], tags=("siblings",)),
    P("klean_kanteen_18", "Klean Kanteen Classic 18 oz bottle",
      "https://www.kleankanteen.com/cdn/shop/files/K18CNFSS-ROV.jpg",
      (83.3 * MM, 83.3 * MM, 223 * MM), 0.2172,
      "kleankanteen.com: 'Weight 7.7 ounces (217.2 g)'",
      must=[("klean kanteen", "kleankanteen", "klean-kanteen"), ("18",)], tags=("siblings",)),
    P("ath_m50x", "Audio-Technica ATH-M50x headphones (no size given)",
      "https://www.audio-technica.com/media/catalog/product/cache/"
      "4c54125f062bf26160bb6e241a5e0899/a/t/ath-m50x_01a.png",
      None, 0.285,
      "audio-technica.com: 'Weight 285 g (10 oz), without cable and connector'",
      must=[("m50x",)], must_not=("m50xbt", "bt2", "sts"), tags=("siblings",)),
    P("at2020", "Audio-Technica AT2020 microphone",
      "https://www.audio-technica.com/media/catalog/product/cache/"
      "4c54125f062bf26160bb6e241a5e0899/a/t/at2020_01a.png",
      (162.0 * MM, 52.0 * MM, 52.0 * MM), 0.345,
      "audio-technica.com: 'Weight 12.1 oz (345 g)'",
      must=[("at2020",)], must_not=("usb", "at2020v", "pk")),
    P("duncan_imperial", "Duncan Imperial yo-yo (no size given)",
      "https://duncantoys.com/cdn/shop/files/Duncan_Imperial_Asst._3124IM-GR1-a.png",
      None, 0.0517,
      "duncantoys.com: 'Weight : 51.7 g' (no size is published)",
      must=[("imperial",)], tags=("siblings",)),
    P("nalgene_32", "Nalgene 32 oz wide mouth bottle",
      _COMMONS + "0/09/Nalgene_Wide_Mouth_water_bottle_%2849110583652%29.jpg/"
      "1280px-Nalgene_Wide_Mouth_water_bottle_%2849110583652%29.jpg",
      (89 * MM, 89 * MM, 210 * MM), 0.17725,
      "nalgene.com: 'Weight 6.25 oz (177.25g)'",
      must=[("nalgene",), ("32",)], must_not=("narrow",), tags=("siblings", "real photo")),
    P("raspberry_pi_pico", "Raspberry Pi Pico board",
      _COMMONS + "4/41/Raspberry_Pi_Pico_oblique.jpg/1280px-Raspberry_Pi_Pico_oblique.jpg",
      (51.3 * MM, 21.0 * MM, 3.9 * MM), 0.003,
      "adafruit.com/product/4864 (a reseller, not the maker): 'Product Weight: 3.0g'",
      must=[("pico",)], must_not=("pico w", "pico-w", "pico 2", "pico-2", "pico h", "wh"),
      tags=("siblings", "real photo")),
    # ---- no brand or logo visible in the photo: the listing is the reference,
    # ---- & its site is blocked from the search ----
    P("eastfork_mug", "plain stoneware mug (East Fork 'The Mug')",
      _EASTFORK + "0bf6ab403584803c9ca31e2fb74984444d506041-2000x2000.jpg",
      (4.25 * IN, 3.1 * IN, 3.1 * IN), 1.0 * LB,
      "eastfork.com/products/east-fork-mug: 'Weight: 1 lb'",
      must=[("east fork", "eastfork", "east-fork"), ("mug",)],
      must_not=("small mug", "big mug", "diner"),
      block=("eastfork.com",), tags=("unbranded", "siblings")),
    P("eastfork_everyday_bowl", "plain stoneware bowl (East Fork 'Everyday Bowl')",
      _EASTFORK + "6c132d2f9d408687060a5ac916a1e4a77be18be9-2000x2000.jpg",
      (8.0 * IN, 8.0 * IN, 2.25 * IN), 1.3 * LB,
      "eastfork.com/products/east-fork-everyday-bowl: 'Weight: 1.3 lb'",
      must=[("east fork", "eastfork", "east-fork"), ("everyday bowl", "everyday-bowl")],
      block=("eastfork.com",), tags=("unbranded",)),
    P("yamazaki_side_table", "steel & wood side table (Yamazaki 'Apto Outline')",
      _YAMAZAKI + "10801_WH_01.jpg",
      (0.43, 0.36, 0.61), 11.2,
      "theyamazakihome.com/products/contour-side-table-steel-wood-black: "
      "'Weight — 24.7 lbs. (11.2 kg)'",
      must=[("yamazaki",), ("outline", "contour"), ("side table", "side-table")],
      block=("theyamazakihome.com",), tags=("unbranded",)),
    P("yamazaki_trivet", "wooden trivet (Yamazaki 'Apto Wave Magnetic Trivet')",
      _YAMAZAKI + "11091_WH_02_3.jpg",
      (0.20, 0.20, 0.02), 0.33,
      "theyamazakihome.com/products/apto-wave-magnetic-trivet-wood: "
      "'Weight — 0.73 lbs. (0.33 kg)'",
      must=[("yamazaki",), ("wave",), ("trivet",)],
      block=("theyamazakihome.com",), tags=("unbranded",)),
    P("yamazaki_boot_tray", "steel boot tray (Yamazaki 'Apto Furrow Boot Tray')",
      _YAMAZAKI + "10490_WH_08_1.jpg",
      (0.76, 0.355, 0.025), 2.16,
      "theyamazakihome.com/products/furrow-boot-tray-steel-black: "
      "'Weight — 4.8 lbs (2.16 kg)'",
      must=[("yamazaki",), ("furrow", "boot tray", "boot-tray")],
      block=("theyamazakihome.com",), tags=("unbranded",)),
    P("uline_rubber_mallet", "rubber mallet, 16 oz (Uline H-2215; no size given)",
      "https://img.uline.com/is/image/uline/H-2215",
      None, 1.20 * LB,
      "uline.com/Product/Detail/H-2215: 'Unit Weight: 1.20 lbs.'",
      must=[("uline", "h-2215"), ("mallet",)],
      block=("uline.com",), tags=("unbranded",)),
]

# A second held-out set (tracker item B19). The 20 above were looked at while
# fixing the chain, so they no longer count as unseen. These 10 were chosen &
# written down on 2026-12-19 before the B19 rules were run on any of them.
# All branded; the reference is the maker's own page (Adafruit designs & makes
# its two boards). Photos are the makers' product shots.
_LEATHERMAN = "https://www.leatherman.com/cdn/shop/files/"
_VICTORINOX = "https://imageengine.victorinox.com/transform/"
_AT = ("https://www.audio-technica.com/media/catalog/product/cache/"
       "4c54125f062bf26160bb6e241a5e0899/a/t/")
HELDOUT2 = [
    P("leatherman_wingman", "Leatherman Wingman multi-tool",
      _LEATHERMAN + "wingman_20260402201906_plfc.jpg",
      (3.8 * IN, 1.27 * IN, 0.56 * IN), 7 * LB / 16,
      "leatherman.com/products/wingman: 'Weight 7 oz'",
      must=[("wingman",)], tags=("siblings",)),
    P("leatherman_signal", "Leatherman Signal multi-tool",
      _LEATHERMAN + "signal_20260402201811_dz9x.jpg",
      (4.5 * IN, 1.5 * IN, 0.63 * IN), 7.5 * LB / 16,
      "leatherman.com/products/signal: 'Weight 7.5 oz'",
      must=[("signal",)], tags=("siblings",)),
    P("victorinox_tinker", "Victorinox Tinker pocket knife",
      _VICTORINOX + "f0cc93cf-2dd3-4fa9-b5e9-01c14762e8a4/SAK_1_4603__S1",
      (3.6 * IN, 1.0 * IN, 0.6 * IN), 2.2 * LB / 16,
      "victorinox.com .../Tinker/p/1.4603: 'Weight: 2.2 oz'",
      must=[("tinker",)], must_not=("super", "deluxe", "small"), tags=("siblings",)),
    P("victorinox_climber", "Victorinox Climber pocket knife",
      _VICTORINOX + "b930a3ee-e28e-40e8-bb94-6f4dbc02bddf/SAK_1_3703__S1",
      (3.6 * IN, 1.0 * IN, 0.7 * IN), 2.9 * LB / 16,
      "victorinox.com .../Climber/p/1.3703: 'Weight: 2.9 oz'",
      must=[("climber",)], tags=("siblings",)),
    P("arduino_leonardo", "Arduino Leonardo board (no size given)",
      "https://store.arduino.cc/cdn/shop/files/A000057_03.front_1200x900.jpg",
      None, 0.020,
      "store.arduino.cc/products/arduino-leonardo-with-headers tech specs: 'Weight 20 g'",
      must=[("leonardo",)], tags=("siblings",)),
    P("ath_m40x", "Audio-Technica ATH-M40x headphones (no size given)",
      _AT + "ath-m40x_01a.png", None, 0.240,
      "audio-technica.com/en-us/ath-m40x: 'Weight 240 g (8.5 oz), without cable and connector'",
      must=[("m40x",)], tags=("siblings",)),
    P("at2035", "Audio-Technica AT2035 microphone",
      _AT + "at2035_01a.png", (170.0 * MM, 52.0 * MM, 52.0 * MM), 0.403,
      "audio-technica.com/en-us/at2035: 'Weight 403 g (14.2 oz)'",
      must=[("at2035",)], must_not=("pk", "studio")),
    P("nalgene_16", "Nalgene 16 oz wide mouth bottle",
      "https://nalgene.com/wp-content/uploads/2020/12/2020-0416-Graphic-1.jpg",
      (70 * MM, 70 * MM, 165 * MM), 0.0885,
      "nalgene.com/product/16oz-wide-mouth-bottle/: 'Weight 3.125 oz (88.5g)' "
      "(the photo shows only the top half of the bottle)",
      must=[("nalgene",), ("16", "500ml", "500 ml", "0.5l", "0.5 l", "0,5")],
      must_not=("narrow",), tags=("siblings",)),
    P("adafruit_cpx", "Adafruit Circuit Playground Express board (no size given)",
      "https://cdn-shop.adafruit.com/970x728/3333-05.jpg", None, 0.0089,
      "adafruit.com/product/3333: 'Weight: 8.9g' (the board is held in a hand in the photo)",
      must=[("circuit playground",), ("express",)], must_not=("bluefruit",),
      tags=("siblings",)),
    P("adafruit_feather_m0", "Adafruit Feather M0 Basic Proto board",
      "https://cdn-shop.adafruit.com/970x728/2772-09.jpg",
      (51 * MM, 23 * MM, 8 * MM), 0.0046,
      "adafruit.com/product/2772: 'Weight: 4.6g'",
      must=[("feather m0",), ("basic", "proto")], tags=("siblings",)),
]

# ---- third list: packaged goods (B19, the fixes from the YCB run) ----------------
# Chosen 2026-12-19, before the net-weight, pack-count, sanity-block &
# exact-without-dimensions rules were run on any of them. The earlier lists
# hold no packaged consumables, & those rules are about exactly that.
#
# What "published weight" means here: for the foods, the label's net weight
# plus the weight of each empty packaging part as weighed by Open Food Facts
# contributors (the "packagings" entries of the product's record). So it is a
# weighed number put online by volunteers, not a maker's figure, & that site
# is blocked from the search for these products. No package sizes are
# published, so the chain gets a photo (the front of the pack) & no size.
_OFF = "https://images.openfoodfacts.org/images/products/"
_OFF_BLOCK = ("openfoodfacts.org",)


def _off(id, name, image, net_g, packaging_g, parts, must, **kw):
    return P(id, name + " (no size given)", _OFF + image, None, (net_g + packaging_g) / 1000,
             f"openfoodfacts.org record: net {net_g:g} g + packaging {packaging_g:g} g ({parts})",
             must=must, block=_OFF_BLOCK, tags=("packaged",), **kw)


HELDOUT3 = [
    _off("barilla_spaghetti_500", "Barilla Spaghetti n.5, 500 g box",
         "807/680/019/5057/front_en.3881.full.jpg", 500, 15.88, "cardboard box",
         must=[("barilla",), ("spaghetti",)], must_not=("integral", "whole", "gluten")),
    _off("nutella_1kg", "Nutella 1 kg glass jar",
         "301/762/042/5035/front_en.583.full.jpg", 1000, 453.7,
         "glass jar 443, lid 8, backing 2.2, seal 0.3, labels 0.2",
         must=[("nutella",)], must_not=("biscuit", "b-ready", "go")),
    _off("barilla_pesto_190", "Barilla Pesto alla Genovese, 190 g glass jar",
         "807/680/951/3753/front_en.347.full.jpg", 190, 153.27,
         "glass jar 142.56, metal lid 9.56, label 1.15",
         must=[("barilla",), ("pesto",)], must_not=("rosso", "calabrese")),
    _off("lindt_noir_100", "Lindt Excellence dark chocolate bar, 100 g",
         "304/692/002/2651/front_en.159.full.jpg", 100, 11.6, "card sleeve 10.19, foil 1.41",
         must=[("lindt",)]),
    _off("mars_bar_51", "Mars bar, 51 g",
         "500/015/940/7236/front_en.125.full.jpg", 51, 0.5, "wrapper",
         must=[("mars",)], must_not=("ice", "protein", "drink")),
    _off("quaker_cruesli_450", "Quaker Cruesli nut mix cereal, 450 g box",
         "316/893/001/0265/front_en.297.full.jpg", 450, 58.9, "card box 52, inner bag 6.9",
         must=[("cruesli", "cruesly")]),
    _off("lu_prince_300", "LU Prince chocolate biscuits, 300 g",
         "762/221/044/9283/front_en.605.full.jpg", 300, 6.89, "film 3.35, card sleeve 3.54",
         must=[("prince",)]),
    _off("alesto_almonds_200", "Alesto shelled almonds, 200 g bag",
         "000/002/072/4696/front_en.384.full.jpg", 200, 6.69, "plastic bag",
         must=[("alesto",), ("amande", "almond", "mandel")]),
    # A drink: pages give a volume, not a net weight. 1 l of water is taken as 1,000 g.
    _off("san_pellegrino_1l", "S.Pellegrino sparkling water, 1 l PET bottle",
         "800/227/001/4901/front_en.304.full.jpg", 1000, 38.58,
         "PET bottle 34.33, cap 2.35, label 1.9; 1 l of water taken as 1,000 g",
         must=[("pellegrino",)], must_not=("glass", "verre", "vetro", "aranciata", "limonata")),
    # Not a consumable, but almost always sold in packs: the pack-count rule's case.
    P("energizer_9v", "Energizer Max 9V alkaline battery",
      "https://upload.wikimedia.org/wikipedia/commons/2/28/Energizer_9v_PP3_Alkaline_battery.jpg",
      (48.5 * MM, 26.5 * MM, 17.5 * MM), 0.045,
      "data.energizer.com/pdfs/522.pdf: 'Typical Weight: 45 grams'",
      must=[("energizer",), ("9v", "9 v", "9-volt", "9 volt", "522")],
      must_not=("lithium", "recharge"), tags=("packs",)),
]

# ---- fourth list: objects with nothing to read in the photo (B28) ----------------
# For the one live test of reverse image search. Chosen & committed 2026-12-20,
# before any of the 10 was run through the chain or sent to Google. Only text
# search, shop pages & the Wikimedia Commons search were used to choose them.
# The rules are the README's ("Scoring protocol"); one difference: the list is
# fixed by a pushed commit before the run, not by a merge.
#
# How they were picked. Kinds of object were written down first, then the first
# product of each kind that met every condition was taken:
#   ordinary photo   drinking glass, chair, stool, citrus squeezer, glass coffee
#                    maker, vase; in reserve lamp, teapot, candle holder, pepper mill
#   catalogue photo  robot wheel, cutting board, garden trowel, wire basket; in
#                    reserve bookend, kettlebell, doorstop
# Dropped: coffee maker (Chemex: the photos showed a logo, a hand or a full pot,
# or a size with no published weight), vase (Aalto: logo sticker, or size
# unknown), lamp (Tolomeo: several sizes, the photo doesn't say which). So teapot & bookend came in from the reserves.
# Products passed over within a kind: Picardie glass (size in the photo unknown),
# Butterfly stool (published weights run from 2.2 to 3.4 kg), Pololu wheels (sold
# & shown as a pair), & boards & trowels with a name or other text on them.
#
# Ordinary photos: 5, as the rule asks. All 5 are by private photographers on
# Wikimedia Commons. That is weaker than a phone photo of your own: they
# are already online under the product's name, & they are mostly of well-known
# designs, which a model may name with no logo in sight. Commons, Wikipedia (it
# shows the same pictures) & Flickr (where some came from) are blocked.
#
# Blocked for each: the site the weight came from & the site the photo came from.
#
# THE RIGHT PAGE is any page, on a site that is not blocked, about this very
# model: a shop, maker, review or second-hand listing. Another colour or finish
# counts. Another size, another product of the series, a copy by another maker,
# a category page or a page that only shows a similar object does not. `must` &
# `must_not` are only the rough automatic version; the score comes from reading
# the candidate lists by hand.
#
# SUCCESS (README rule 7), all three: with the photo, the right page is among
# the candidates for at least 3 more of the 10 than with text search alone; at
# least 1 of those has an ordinary photo; & the photo adds more masses within
# 30% than masses off by more than 2x. Otherwise: "no clear gain".
_COMMONS_BLOCK = ("wikimedia.org", "wikipedia.org", "flickr.com", "staticflickr.com")
_COMMONS_FILE = "https://upload.wikimedia.org/wikipedia/commons/"
_MANUFACTUM = "https://assets.manufactum.de/p/"
# magazin.com is Manufactum's sister shop, with the same pages & article numbers.
_MANUFACTUM_BLOCK = ("manufactum.com", "manufactum.de", "manufactum.dk", "manufactum.co.uk",
                     "manufactum.at", "manufactum.ch", "manufactum.fr", "magazin.com")
HELDOUT4 = [
    # ---- ordinary photos ----
    P("kartio_glass", "green drinking glass (Iittala Kartio tumbler, 21 cl)",
      _COMMONS + "f/f8/Kartio_-_iittala_-_01.jpg/1280px-Kartio_-_iittala_-_01.jpg",
      (0.08, 0.08, 0.08), 0.1945,
      "iittala.com 'Kartio tumbler 21cl aqua 2pcs' (1024679): 'Weight 0.1945 kg' for one "
      "glass (the pine green pair is 0.389 kg). Also sold by finnishdesignshop.com",
      must=[("kartio",), ("tumbler", "glass", "21")], must_not=("40 cl", "40cl", "pitcher"),
      block=("iittala.com",) + _COMMONS_BLOCK, tags=("unbranded", "ordinary photo")),
    P("emeco_navy_chair", "aluminium chair (Emeco 1006 Navy Chair)",
      _COMMONS_FILE + "e/e0/Emeco_1006_chair_on_carpet.jpg",
      (15.5 * IN, 19.5 * IN, 34 * IN), 7 * LB,
      "emeco.net/products/1006-navy-chair-hand-brushed: 'Weight 7lbs / 3kgs' (14 lb is "
      "the boxed weight). Also at dwr.com, '7 lbs', where the size is from",
      must=[("1006", "navy chair", "navy-chair")],
      must_not=("111", "armchair", "counter stool", "counter-stool", "bar stool", "mini"),
      block=("emeco.net",) + _COMMONS_BLOCK, tags=("unbranded", "ordinary photo")),
    P("tolix_h45_stool", "steel stool (Tolix H45)",
      _COMMONS + "3/3d/Tabouret_Tolix_1945_France.jpg/1280px-Tabouret_Tolix_1945_France.jpg",
      (0.372, 0.372, 0.45), 3.4,
      "tolix.com/en/products/tabouret-h45-interieur-bleu-noir: 'Weight 3.40 kg'. The one "
      "in the photo is old. Also at finnishdesignshop.com & architonic.com, 3.4 kg",
      must=[("tolix",), ("h45", "h 45", "h-45")],
      block=("tolix.com",) + _COMMONS_BLOCK, tags=("unbranded", "ordinary photo")),
    P("juicy_salif", "cast aluminium lemon squeezer (Alessi Juicy Salif)",
      _COMMONS_FILE + "0/07/Juicy_salif.jpg",
      (0.14, 0.14, 0.29), 0.595,
      "connox.com .../juicers/juicy-salif.html: 'Weight 0.595 kg (without packaging)'. Also "
      "at westwing.nl, 595 g; galaxus.de says 566 g or 0.62 kg",
      must=[("juicy salif", "juicy-salif")], must_not=("xxl", "studio"),
      block=("connox.com",) + _COMMONS_BLOCK, tags=("unbranded", "ordinary photo")),
    P("tac_teapot", "white porcelain teapot (Rosenthal TAC by Gropius, 1.35 l)",
      _COMMONS + "1/1d/TAC_teapot.jpg/1280px-TAC_teapot.jpg",
      (0.238, 0.176, 0.122), 0.725,
      "rosenthal.de/en-de/teapot-3/11280-800001-14230.html: 'Weight of article: 725 gr' "
      "(1.59 kg is with packaging). Also at nordicnest.com (1.6 kg, gross) & connox.com "
      "(1.661 kg 'without packaging', which can't be right). Flowers & cups in the background",
      must=[("tac ", "tac-", "gropius"), ("teapot", "teekanne", "tea pot")],
      must_not=("small", "0.6", "0,6"),
      block=("rosenthal.de",) + _COMMONS_BLOCK, tags=("unbranded", "ordinary photo")),
    # ---- catalogue photos ----
    P("tt_skinny_wheel", "small black robot wheel (Adafruit 3757; no size given)",
      "https://cdn-shop.adafruit.com/970x728/3757-00.jpg", None, 0.0117,
      "adafruit.com/product/3757: 'Weight with rubber tire: 11.7g' (59.8 mm across; no "
      "width is published). Also at thepihut.com & core-electronics.com.au",
      must=[("skinny wheel", "skinny-wheel", "3757")],
      block=("adafruit.com",), tags=("unbranded", "catalogue photo")),
    P("woodstone_board", "ash end-grain cutting board, 20 x 20 cm (Woodstone)",
      _MANUFACTUM + "211/211184/211184_01.jpg/woodstone-cutting-board.jpg?profile=opengraph_mf",
      (0.20, 0.20, 0.05), 1.3,
      "manufactum.com/woodstone-cutting-board-a211184: 'W 20 x D 20 x H 5 cm Weight: 1,3 "
      "kg'. Also at avoca.com (listed as 6 cm high)",
      must=[("woodstone",)], must_not=("40 x 30", "40x30", "40-x-30"),
      block=_MANUFACTUM_BLOCK, tags=("unbranded", "catalogue photo")),
    P("compost_scoop", "steel garden scoop (Burgon & Ball compost scoop; no size given)",
      _MANUFACTUM + "076/076617/76617_01.jpg/hand-shovel-stainless-steel.jpg"
      "?profile=opengraph_mf",
      None, 0.190,
      "manufactum.com/stainless-steel-trowel-a76617: 'Length 31 cm, width 8.5 cm. Weight "
      "190 g' (no height). Also at burgonandball.com, 31 x 9 cm & 224 g, & "
      "shop.longwoodgardens.org, 196 g: so the published weights differ by 18%",
      must=[("burgon",), ("scoop",)], must_not=("sophie", "conran"),
      block=_MANUFACTUM_BLOCK, tags=("unbranded", "catalogue photo")),
    P("muji_wire_basket", "stainless steel wire basket (Muji, 26 x 18 x 18 cm)",
      "https://cdn11.bigcommerce.com/s-4b0oh2xvlj/images/stencil/1280w/products/7040/1338277/"
      "V-08572-H-999999__04174.1762368980.jpg?c=1",
      (0.26, 0.18, 0.18), 0.55,
      "uk.muji.eu/products/stainless-steel-wire-basket-18-x-26-x-18-cm-8572: 'Weight: "
      "approx. 0.55kg'. Muji's shops for other regions (muji.us, muji.ca) are separate "
      "sites & are not blocked: hardly anyone else sells it, so this one is easier",
      must=[("muji",), ("wire basket", "wire-basket", "steel basket")],
      must_not=("37 x 26", "37x26"),
      block=("muji.eu",), tags=("unbranded", "siblings", "catalogue photo")),
    P("compile_bookend", "folded steel bookend (Muuto Compile)",
      "https://images.hermanmiller.group/m/9ebd2098b983884f/"
      "W-MTO_compile_bookend_plum_high_res-tif.png",
      (0.20, 0.15, 0.195), 0.8,
      "connox.com .../muuto-compile-bookend.html: 'Weight 0.8 kg (without packaging)'. Photo "
      "from dwr.com, which says 2 lbs. Also at remodelista.com (1.76 lbs) & nordicnest.com",
      must=[("compile",), ("bookend", "book end", "book-end", "book rest", "book-rest")],
      block=("connox.com", "dwr.com", "hermanmiller.com", "hermanmiller.group"),
      tags=("unbranded", "catalogue photo")),
]

# The dev set in the same form. `must` is the product's plain name; nothing is blocked.
_DEV_MUST = {
    "stanley_bottle": [("stanley",), ("1.5", "1-5", "1.4 l", "1.4l")],
    "victorinox_huntsman": [("huntsman",)], "arduino_uno": [("uno",)],
    "leatherman_wave": [("wave",)],
    "klean_kanteen_27": [("klean kanteen", "kleankanteen", "klean-kanteen"), ("27", "800")],
    "fellow_stagg_ekg": [("stagg",), ("ekg",)],
    "msr_pocketrocket2": [("pocketrocket 2", "pocketrocket-2", "pocket rocket 2")],
    "fujifilm_xt5": [("x-t5", "xt5", "x t5")], "gsi_backpacker_mug": [("backpacker",)],
    "duncan_butterfly_xt": [("butterfly xt", "butterfly-xt")],
    "raspberry_pi_3b": [("3 model b", "3-model-b", "pi 3 b", "pi 3 - model b")],
    "gopro_hero12": [("hero12", "hero 12")],
}
_DEV_MUST_NOT = {"msr_pocketrocket2": ("deluxe",), "raspberry_pi_3b": ("b+", "plus")}
DEV = [P(pid, name, photo, dims, kg, where, must=_DEV_MUST[pid],
         must_not=_DEV_MUST_NOT.get(pid, ()))
       for pid, name, photo, dims, kg, where in DEV]
SETS = {"dev": DEV, "heldout": HELDOUT, "heldout2": HELDOUT2, "heldout3": HELDOUT3,
        "heldout4": HELDOUT4}


def same_product(product, title, url):
    """The rough automatic test: is this page about this very product?"""
    text = f" {title} {url} ".lower()
    return (all(any(word in text for word in group) for group in product["must"])
            and not any(word in text for word in product["must_not"]))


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


def right_page_status(product, trace):
    """Where the right page got to: 'chosen', 'read, not chosen', 'found, not
    read', or 'not found' (it was not among the search results at all)."""
    chosen = trace.candidates[trace.chosen] if trace.chosen is not None else None
    if chosen is not None and chosen.mass is not None and same_product(
            product, chosen.title, chosen.url):
        return "chosen"
    if any(same_product(product, t.title, t.url) for t in trace.candidates):
        return "read, not chosen"
    if any(same_product(product, title, url) for url, title in trace.candidates_all):
        return "found, not read"
    return "not found"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=sorted(SETS), default="heldout", dest="which")
    ap.add_argument("--only", nargs="*", help="run just these product ids")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--photo-dir", default=os.path.join("data", "search_smoke", "photos"))
    ap.add_argument("--trace-dir", default=os.path.join("data", "search_smoke", "traces"),
                    help="the full readable trace of each product is written here")
    ap.add_argument("--fallback", action="store_true",
                    help="when search gives no mass, ask the learned estimator. Off by "
                         "default, so the table scores search alone; with it, those rows "
                         "are marked [learned estimator] & counted separately")
    ap.add_argument("--checkpoints", default=None,
                    help="folder with the estimator's trained heads (default: its own)")
    ap.add_argument("--reverse-image", action="store_true",
                    help="also look each photo up with Google Cloud Vision (sends it to "
                         "Google). Give this run its own --trace-dir")
    a = ap.parse_args(argv)

    cache = Cache(a.cache_dir)
    spent_before = len(ledger.read(a.cache_dir))
    google_before = len(reverse_image.read_ledger(a.cache_dir))
    os.makedirs(a.trace_dir, exist_ok=True)
    rows, n = [], {"run": 0, "mass": 0, "in1": 0, "in2": 0, "exact": 0, "exact_right": 0,
                   "fb": 0, "fb_in1": 0, "fb_in2": 0}
    for product in SETS[a.which]:
        pid, name, published = product["id"], product["name"], product["kg"]
        if a.only and pid not in a.only:
            continue
        try:
            photo = download_photo(pid, product["photo"], a.photo_dir)
        except Exception as e:  # a missing photo is a result, not a crash
            rows.append(f"| {name} | PHOTO FAILED: {type(e).__name__} {e} |")
            continue
        query = ObjectQuery(id=pid, image_paths=(photo,), dimensions_m=product["dims"])
        estimate, trace = pipeline.run_pipeline(
            query, blocked_domains=product["block"], cache=cache,
            estimator=None if a.fallback else False, estimator_checkpoints=a.checkpoints,
            reverse_image=a.reverse_image, vision=False)   # smoke runs score the estimator alone, as before
        with open(os.path.join(a.trace_dir, pid + ".txt"), "w", encoding="utf-8") as f:
            f.write(pipeline.format_trace(estimate, trace))
        with open(os.path.join(a.trace_dir, pid + ".json"), "w", encoding="utf-8") as f:
            json.dump(pipeline.trace_to_dict(trace), f, indent=1, ensure_ascii=False)

        d = trace.revised_description or trace.description
        identified = f"{d.brand or '?'} / {d.model_text or '?'}" if d else "(no description)"
        if trace.revised_description is not None:
            identified += " (after second reading)"
        chosen = trace.candidates[trace.chosen] if trace.chosen is not None else None
        level = chosen.verdict.level if chosen and chosen.verdict else "-"
        check = chosen.photo_check.relation if chosen and chosen.photo_check else "-"
        maker = "maker" if chosen and chosen.maker else "other"
        status = right_page_status(product, trace)
        mass = estimate.params.get("mass")
        n["run"] += 1
        if mass is not None and trace.fallback:
            # Not a search result: the estimator's answer, scored on its own.
            z = abs(mass.mean - published) / mass.std
            est = (f"{mass.mean * 1000:.1f} +- {mass.std * 1000:.1f} g "
                   f"[learned estimator, source {mass.source}]")
            err = f"{(mass.mean - published) / published:+.0%}"
            in1, in2 = ("yes" if z <= 1 else "no"), ("yes" if z <= 2 else "no")
            n["fb"] += 1
            n["fb_in1"] += z <= 1
            n["fb_in2"] += z <= 2
        elif mass is not None:
            z = abs(mass.mean - published) / mass.std
            est = f"{mass.mean * 1000:.1f} +- {mass.std * 1000:.1f} g"
            err = f"{(mass.mean - published) / published:+.0%}"
            in1, in2 = ("yes" if z <= 1 else "no"), ("yes" if z <= 2 else "no")
            n["mass"] += 1
            n["in1"] += z <= 1
            n["in2"] += z <= 2
            if level == "exact":
                n["exact"] += 1
                n["exact_right"] += status == "chosen"
        else:
            est, err, in1, in2 = "(none)", "", "-", "-"
        cost = trace.cost.get("cost_usd", 0.0)
        reason = _failure_reason(trace, mass, published)
        flags = "; ".join(trace.flags)
        rows.append(
            f"| {name} [{', '.join(product['tags']) or 'branded'}] | {identified} | {level} | "
            f"{check} | {maker} | {est} | {published * 1000:.1f} g | {err} | {in1} | {in2} | "
            f"{status} | ${cost:.3f} | {reason}{' FLAG: ' + flags if flags else ''} |")
        print(f"done: {pid}: {est} vs {published * 1000:.1f} g ({level}; right page {status})",
              flush=True)

    print("\n| product [tags] | identified as (brand / model) | verdict | photo check | "
          "chosen page | estimated mass | published | error | in 1 std | in 2 std | "
          "right page (automatic) | cost | failure reason / flags |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    print(f"\n{n['run']} products: mass for {n['mass']}, within 1 std {n['in1']}, within 2 std "
          f"{n['in2']}; verdict 'exact' for {n['exact']}, of which the chosen page passes the "
          f"automatic same-product test for {n['exact_right']}")
    if a.fallback:
        print(f"no mass from search for {n['run'] - n['mass']}; the learned estimator answered "
              f"for {n['fb']} of them: within 1 of its own std {n['fb_in1']}, within 2 std "
              f"{n['fb_in2']}")
    print("this run: " + ledger.format_total(ledger.total(a.cache_dir, since=spent_before)))
    print("all runs in this cache: " + ledger.format_total(ledger.total(a.cache_dir)))
    if a.reverse_image:
        print("this run: " + reverse_image.format_total(
            reverse_image.total(a.cache_dir, since=google_before)))
    print(f"traces written to {a.trace_dir}/")


if __name__ == "__main__":
    main()
