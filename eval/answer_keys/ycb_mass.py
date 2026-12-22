"""Part 2 of tracker item B9: the search chain against objects someone weighed.

    uv run python -m eval.answer_keys.ycb_mass --list            # which objects, & why
    uv run python -m eval.answer_keys.ycb_mass --fetch-photos    # network, no API
    uv run --env-file .env python -m eval.answer_keys.ycb_mass --run   # COSTS MONEY

The YCB object set (Calli et al. 2015) is a box of everyday objects that
robotics labs buy, & its paper prints a measured mass for each (Table 2,
committed here as ycb_table2.csv). Several are branded retail products, so
they are a fair test of the search layer: photo in, mass out, compared with
a number that came off a scale rather than off a product page.

Three steps, kept separate so the costly one is explicit:

  --list          prints the objects chosen (ycb_products.csv) & the excluded
                  ones with the reason. The list was fixed from the object
                  names before anything was run.
  --fetch-photos  downloads a few of YCB's own turntable photos per object.
                  Each object's photo archive is about 1.5 GB, so only the
                  FIRST few MB of each archive are read (a .tgz can be
                  unpacked from the front) & a fixed rule picks the views.
  --run           calls `physest.search.pipeline.run_pipeline` on each object
                  (paid API calls, cached: a rerun is free) & prints the table.

What the pipeline is given: the photos & the size printed in the YCB table.
What it is NOT allowed to read: the YCB project's own websites
(BLOCKED_DOMAINS), which publish these very masses.

Caveats for reading the result (repeated in RESULTS.md):
  * The YCB paper does not say whether food packages were weighed full, &
    the products were bought around 2014: package sizes & weights on today's
    product pages may differ.
  * A product page usually states NET weight (the contents). The scale saw
    contents + packaging.
"""

import argparse
import csv
import os
import re
import tarfile
import urllib.request

from eval.answer_keys import scoring
from physest.datasets import ycb
from physest.datasets.remote import HEADERS
from physest.search.fuse import median_and_spread

HERE = os.path.dirname(__file__)
TABLE_PATH = os.path.join(HERE, "ycb_table2.csv")
PRODUCTS_PATH = os.path.join(HERE, "ycb_products.csv")
PRODUCT_COLUMNS = ("id", "name", "scan", "include", "reason")

PHOTO_URL = ycb.SCAN_URL + "/berkeley/{scan}/{scan}_berkeley_rgb_highres.tgz"
DEFAULT_PHOTO_DIR = os.path.join("data", "ycb", "photos")
DEFAULT_TRACE_DIR = os.path.join("data", "ycb", "traces")
DEFAULT_CACHE_DIR = os.path.join("data", "ycb", "search_cache")

# How much of each ~1.5 GB photo archive is downloaded. Photos are about
# 2.5 MB each & stored in no useful order, so 25 MB gives roughly 9 photos to
# choose views from.
HEAD_MB = 25
N_VIEWS = 3

# Sites the pipeline must not use: they belong to the YCB project & list the
# measured masses, which would turn the test into reading the answer key.
BLOCKED_DOMAINS = ("ycbbenchmarks.com", "ycb-benchmarks.s3-website-us-east-1.amazonaws.com",
                   "ycb-benchmarks.s3.amazonaws.com")

# Stop starting new objects once this run has spent this much (US dollars).
DEFAULT_MAX_USD = 3.0


# ---- the object list ----------------------------------------------------------------
def load_products(path=PRODUCTS_PATH):
    """ycb_products.csv -> list of dicts. Every row needs a reason; an
    included row needs a scan folder name."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != PRODUCT_COLUMNS:
            raise ValueError(f"{path}: columns must be {PRODUCT_COLUMNS}, got {reader.fieldnames}")
        rows = list(reader)
    out = []
    for line, r in enumerate(rows, start=2):
        where = f"{path} line {line}"
        if r["include"] not in ("yes", "no"):
            raise ValueError(f"{where}: include must be 'yes' or 'no', got '{r['include']}'")
        if not r["reason"].strip():
            raise ValueError(f"{where}: '{r['name']}' has no reason")
        if r["include"] == "yes" and not r["scan"].strip():
            raise ValueError(f"{where}: '{r['name']}' is included but has no scan folder")
        out.append({"id": int(r["id"]), "name": r["name"], "scan": r["scan"].strip(),
                    "include": r["include"] == "yes", "reason": r["reason"].strip()})
    return out


def dimensions_m(dims_mm):
    """The table's size in mm -> the (x, y, z) in metres the pipeline wants.

    Three numbers are used as they are. Two numbers are a round object given
    as diameter x height (the cans, the markers): the first is repeated.
    Anything else (one number, none) gives None: size unknown.
    """
    d = [v * ycb.MM_TO_M for v in dims_mm]
    if len(d) == 3:
        return tuple(d)
    if len(d) == 2:
        return (d[0], d[0], d[1])
    return None


def selected(products=None, table=None):
    """The included objects joined to their measured mass & size.

    Returns a list of dicts: id, name, scan, mass_kg, dimensions_m.
    """
    products = products if products is not None else load_products()
    table = table if table is not None else ycb.read_csv(TABLE_PATH)
    by_id = {r["id"]: r for r in table}
    out = []
    for p in products:
        if not p["include"]:
            continue
        row = by_id.get(p["id"])
        if row is None or row["mass_g"] is None:
            raise ValueError(f"'{p['name']}' (id {p['id']}) is included but the table has "
                             f"no single mass for it")
        out.append({"id": p["id"], "name": row["name"], "scan": p["scan"],
                    "mass_kg": row["mass_g"] * ycb.G_TO_KG,
                    "dimensions_m": dimensions_m(row["dims_mm"])})
    return out


# ---- photos ---------------------------------------------------------------------------
_PHOTO_NAME = re.compile(r"^N(\d)_(\d+)\.jpg$")


def parse_photo_name(name):
    """'N2_33.jpg' -> (2, 33): camera number & turntable angle in degrees.
    YCB's rig has five cameras on an arc: N1 looks from the side, N5 from
    above. Returns None for any other file."""
    m = _PHOTO_NAME.match(os.path.basename(name))
    return (int(m.group(1)), int(m.group(2))) if m else None


def choose_views(names, n=N_VIEWS):
    """Pick n photos by a fixed rule, without looking at them.

    Side-on cameras show the label, so the lowest camera numbers are
    preferred: the pool is N1 & N2 photos, widened one camera at a time only
    if there are fewer than n. From the pool, start with the smallest
    (camera, angle) & keep adding the photo whose turntable angle is farthest
    from those already chosen, so the views are spread around the object.
    Nobody picks "the photo where the logo is visible": that would be us
    helping the pipeline.
    """
    parsed = sorted((parse_photo_name(x), x) for x in names if parse_photo_name(x))
    pool = []
    for max_cam in range(2, 6):
        pool = [(p, x) for p, x in parsed if p[0] <= max_cam]
        if len(pool) >= n:
            break
    if not pool:
        return []
    chosen = [pool[0]]

    def gap(a, b):  # distance between two turntable angles, going the short way round
        d = abs(a - b) % 360
        return min(d, 360 - d)

    while len(chosen) < min(n, len(pool)):
        rest = [c for c in pool if c not in chosen]
        best = max(rest, key=lambda c: (min(gap(c[0][1], k[0][1]) for k in chosen),
                                        -c[0][0], -c[0][1]))
        chosen.append(best)
    return [x for _p, x in chosen]


def read_archive_head(stream):
    """Read photos from the front of a (possibly cut-off) .tgz stream.

    Returns {file name: bytes} for every complete YCB photo before the stream
    ends. The archive is untrusted input: nothing is extracted to disk here,
    only regular files with the expected photo name are kept, & only their
    base names are used.
    """
    photos = {}
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                base = os.path.basename(member.name)
                if member.isfile() and parse_photo_name(base):
                    photos[base] = tar.extractfile(member).read()
    except (tarfile.ReadError, EOFError, OSError):
        pass  # the cut-off end of the archive: expected
    return photos


def fetch_photos(scan, photo_dir=DEFAULT_PHOTO_DIR, head_mb=HEAD_MB, n=N_VIEWS):
    """Download the chosen views of one object (once) & return their paths."""
    folder = os.path.join(photo_dir, scan)
    if os.path.isdir(folder):
        have = sorted(f for f in os.listdir(folder) if parse_photo_name(f))
        if have:
            return [os.path.join(folder, f) for f in have]
    request = urllib.request.Request(
        PHOTO_URL.format(scan=scan),
        headers={**HEADERS, "Range": f"bytes=0-{head_mb * 1024 * 1024 - 1}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        photos = read_archive_head(response)
    views = choose_views(photos, n)
    if not views:
        raise RuntimeError(f"{scan}: no complete photo in the first {head_mb} MB")
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name in views:
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(photos[name])
        paths.append(path)
    return sorted(paths)


# ---- running & reporting -----------------------------------------------------------------
def failure_reason(trace, mass, measured_kg):
    """One line on why there is no mass, or why it is far from the scale."""
    if trace.description is None:
        return "describe failed"
    if mass is None:
        read = [t for t in trace.candidates if t.verdict is not None]
        if not trace.candidates:
            return "search returned nothing readable"
        if not read:
            return "no candidate page had readable text"
        with_weight = [t for t in read if t.specs.item_weight or t.specs.shipping_weight]
        if not with_weight:
            return f"no weight extracted from any of {len(read)} pages read"
        levels = ", ".join(t.verdict.level for t in read)
        return f"pages with a weight were all verdict 'none' (levels: {levels})"
    middle, spread = median_and_spread(mass)
    if abs(middle - measured_kg) > 2 * spread:
        return "more than 2 std from the measured mass"
    return ""


TABLE_HEADER = ("| object | identified as (brand / model) | match level | estimate | measured | "
                "error | in 1 std | in 2 std | cost | best page | failure reason / flags |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|")


def result_row(obj, estimate, trace):
    """(markdown row, scoring.Case or None) for one finished object.

    The number scored is the MEDIAN of the mass estimate: since B34 that is the
    weight the page lists, while `.mean` sits 0.1% to 12% above it. The spread
    is the one around that median."""
    d = trace.description
    identified = f"{d.brand or '?'} / {d.model_text or '?'}" if d else "(no description)"
    chosen = trace.candidates[trace.chosen] if trace.chosen is not None else None
    level = chosen.verdict.level if chosen and chosen.verdict else "-"
    mass = estimate.params.get("mass")
    measured = obj["mass_kg"]
    case = None
    if mass is not None:
        middle, spread = median_and_spread(mass)
        case = scoring.Case(obj["name"], measured, middle, spread, {"level": level})
        est = f"{middle * 1000:.0f} ± {spread * 1000:.0f} g"
        err = f"{case.error / measured:+.0%}"
        in1, in2 = ("yes" if case.z <= 1 else "no"), ("yes" if case.z <= 2 else "no")
    else:
        est, err, in1, in2 = "(none)", "", "-", "-"
    reason = failure_reason(trace, mass, measured)
    flags = "; ".join(trace.flags)
    notes = reason + (" FLAG: " + flags if flags else "")
    host = re.sub(r"^https?://(www\.)?", "", chosen.url).split("/")[0] if chosen else "-"
    cost = trace.cost.get("cost_usd", 0.0)
    row = (f"| {obj['name']} | {identified} | {level} | {est} | {measured * 1000:.0f} g | "
           f"{err} | {in1} | {in2} | ${cost:.3f} | {host} | {notes} |")
    return row, case


def run(objects, photo_dir=DEFAULT_PHOTO_DIR, trace_dir=DEFAULT_TRACE_DIR,
        cache_dir=DEFAULT_CACHE_DIR, max_usd=DEFAULT_MAX_USD, pipeline_fn=None):
    """Run the search pipeline on each object. Returns (rows, cases, totals).

    pipeline_fn  a stand-in for run_pipeline, for tests. The real one is
                 imported only here, so --list & --fetch-photos (& the tests)
                 never need the API client.
    """
    from physest.search import ledger, pipeline
    from physest.search.cache import Cache
    from physest.search.types import ObjectQuery

    pipeline_fn = pipeline_fn or pipeline.run_pipeline
    cache = Cache(cache_dir)
    spent_before = len(ledger.read(cache_dir))
    os.makedirs(trace_dir, exist_ok=True)
    rows, cases = [], []
    for obj in objects:
        spent = ledger.total(cache_dir, since=spent_before)["cost_usd"]
        if spent >= max_usd:
            rows.append(f"| {obj['name']} | NOT RUN: budget of ${max_usd:.2f} reached "
                        f"(${spent:.2f} spent) | | | | | | | | | |")
            continue
        folder = os.path.join(photo_dir, obj["scan"])
        photos = (sorted(os.path.join(folder, f) for f in os.listdir(folder)
                         if parse_photo_name(f)) if os.path.isdir(folder) else [])
        if not photos:
            rows.append(f"| {obj['name']} | NO PHOTOS: run --fetch-photos first "
                        f"| | | | | | | | | |")
            continue
        query = ObjectQuery(id=obj["scan"], image_paths=tuple(photos),
                            dimensions_m=obj["dimensions_m"])
        # estimator=False: this table scores SEARCH. Without it a missing mass
        # would be filled in by the learned estimator & counted as a search hit.
        estimate, trace = pipeline_fn(query, blocked_domains=BLOCKED_DOMAINS, cache=cache,
                                      estimator=False)
        with open(os.path.join(trace_dir, obj["scan"] + ".txt"), "w", encoding="utf-8") as f:
            f.write(pipeline.format_trace(estimate, trace))
        row, case = result_row(obj, estimate, trace)
        rows.append(row)
        if case is not None:
            cases.append(case)
        print(f"done: {obj['scan']}", flush=True)
    totals = {"this_run": ledger.total(cache_dir, since=spent_before),
              "all_runs": ledger.total(cache_dir),
              "text": (ledger.format_total(ledger.total(cache_dir, since=spent_before)),
                       ledger.format_total(ledger.total(cache_dir)))}
    return rows, cases, totals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="print the chosen & excluded objects")
    ap.add_argument("--fetch-photos", action="store_true",
                    help=f"download {N_VIEWS} photos per object (first {HEAD_MB} MB of each archive)")
    ap.add_argument("--run", action="store_true", help="run the search pipeline (paid API calls)")
    ap.add_argument("--only", nargs="*", help="just these scan folder names")
    ap.add_argument("--photo-dir", default=DEFAULT_PHOTO_DIR)
    ap.add_argument("--trace-dir", default=DEFAULT_TRACE_DIR)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    a = ap.parse_args(argv)

    products = load_products()
    objects = [o for o in selected(products) if not a.only or o["scan"] in a.only]
    if a.list or not (a.fetch_photos or a.run):
        print(f"Included ({len(selected(products))}):")
        for p in products:
            if p["include"]:
                print(f"  {p['id']:>2} {p['name']}: {p['reason']}")
        print("Excluded:")
        for p in products:
            if not p["include"]:
                print(f"  {p['id']:>2} {p['name']}: {p['reason']}")
    if a.fetch_photos:
        for o in objects:  # one download at a time
            paths = fetch_photos(o["scan"], a.photo_dir)
            print(f"{o['scan']}: {', '.join(os.path.basename(p) for p in paths)}", flush=True)
    if a.run:
        rows, cases, totals = run(objects, a.photo_dir, a.trace_dir, a.cache_dir, a.max_usd)
        print("\n" + TABLE_HEADER)
        print("\n".join(rows))
        print()
        print(scoring.summary_table("mass, kg", [
            ("all objects with a mass", scoring.summarise(cases)),
            *((f"match level '{k}'", v) for k, v in scoring.breakdown(cases, "level").items())]))
        print(f"\nobjects with a mass: {len(cases)} of {len(objects)}")
        print("this run: " + totals["text"][0])
        print("all runs in this cache: " + totals["text"][1])
        print(f"traces written to {a.trace_dir}/")


if __name__ == "__main__":
    main()
