"""Download the slice of Open Food Facts that has WEIGHED packaging.

Open Food Facts (https://world.openfoodfacts.org/data, Open Database License)
is a volunteer-built database of food products. For some products a volunteer
has put each empty packaging part (the jar, the lid, the carton) on a scale &
typed in the result: the `weight_measured` field of a `packagings` component,
in grams. Together with the net quantity printed on the pack, that gives a
measured packaging mass per product: the answer key for the packaging
allowance (see README.md, "Evaluation").

The full database is one 7.8 GB Parquet file on Hugging Face. Parquet stores
each column separately, so a reader that can make HTTP range requests fetches
only the columns it asks for: about 300 MB here. That reader is DuckDB, which
is NOT a dependency of this project. Run this one script with a throwaway
copy of it:

    uv run --no-project --with duckdb python -I physest/containers/evals/fetch_off.py \
        --out data/containers/off_packagings

It writes `off_weighed_packagings.jsonl` (one product per line) & a small
`provenance.json`. Everything else in physest/containers reads that file with
the standard library only. The output folder is under the git-ignored data/.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

PARQUET_URL = ("https://huggingface.co/datasets/openfoodfacts/product-database/"
               "resolve/main/food.parquet")
OUT_NAME = "off_weighed_packagings.jsonl"

# Keep a product if at least one packaging part has a measured weight. All
# further filtering (complete or not, units, plausibility) happens later in
# plain Python, where the rules can be read & tested.
QUERY = """
select
    code,
    product_name[1].text           as product_name,
    brands,
    quantity,
    product_quantity,
    product_quantity_unit,
    packaging                      as packaging_text,
    packagings,
    packagings_complete,
    categories_tags,
    countries_tags,
    obsolete
from parquet_scan(?)
where len(list_filter(packagings, lambda p: p.weight_measured is not null)) > 0
"""


def resolve_cdn_url(url):
    """Follow the Hugging Face link once & return the storage address behind it.

    DuckDB reads a remote Parquet file with thousands of small range requests.
    Sent to the huggingface.co link, each one counts against a limit of 3,000
    requests per 5 minutes & the download dies half way (it did, on the first
    try). The link is only a redirect to a signed storage address, so we ask
    for that address once & give it to DuckDB.
    """
    import urllib.error
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    request = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "container-research/0.1"})
    try:
        opener.open(request, timeout=60)
    except urllib.error.HTTPError as e:
        location = e.headers.get("Location")
        if e.code in (301, 302, 303, 307, 308) and location:
            return location
        raise
    return url  # no redirect: the link is already the file


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder (created; must be empty)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if os.listdir(args.out):
        sys.exit(f"{args.out} is not empty: downloaded files go in a new, empty folder")

    import duckdb  # not a project dependency: see the module docstring
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    # The storage address has a "*" in it (in a file-name header it carries).
    # DuckDB would read that as "every file matching a pattern" unless told
    # that it is part of one address.
    con.execute("SET allow_asterisks_in_http_paths = true;")
    url = resolve_cdn_url(PARQUET_URL)
    # The address is passed as a bound parameter (the `?` in QUERY): it contains
    # quote characters, which would break a query built by pasting text together.
    cur = con.execute(QUERY, [url])
    names = [d[0] for d in cur.description]
    n = 0
    path = os.path.join(args.out, OUT_NAME)
    # Written under a temporary name & renamed at the end, so a download that
    # dies half way can never leave a short file that looks complete.
    with open(path + ".part", "w", encoding="utf-8") as f:
        while True:
            rows = cur.fetchmany(2000)
            if not rows:
                break
            for row in rows:
                f.write(json.dumps(dict(zip(names, row)), ensure_ascii=False, default=str) + "\n")
                n += 1
    os.replace(path + ".part", path)
    total = con.execute("select count(*) from parquet_scan(?)", [url]).fetchone()[0]
    with open(os.path.join(args.out, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump({"source": PARQUET_URL, "licence": "Open Database License (ODbL) 1.0",
                   "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "products_in_source": total, "products_kept": n,
                   "filter": "at least one packaging component with weight_measured"},
                  f, indent=1)
    print(f"{n} of {total} products written to {path}")


if __name__ == "__main__":
    main()
