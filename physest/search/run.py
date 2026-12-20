"""Command line: describe an object from its photo(s), then search for it.

    uv run --env-file .env python -m physest.search.run --image mug.jpg
    uv run --env-file .env python -m physest.search.run --image a.jpg b.jpg \\
        --dims 0.08 0.08 0.10 --block amazon.com

`--env-file .env` puts ANTHROPIC_API_KEY into this process's environment,
which is the only place the code reads it from. Calls cost money the first
time (about 2 to 3 US cents per object with the defaults) & nothing on a
rerun, because every call is saved under --cache-dir.
"""

import argparse
import os

from physest.search import ledger
from physest.search.cache import DEFAULT_CACHE_DIR, Cache, CacheMiss
from physest.search.describe import DEFAULT_MODEL, describe
from physest.search.search import (AMAZON_DOMAINS, DEFAULT_FETCH_PAGES,
                                   DEFAULT_MAX_QUERIES, search)
from physest.search.types import ObjectQuery


def format_description(d):
    """The description as readable lines."""
    return "\n".join([
        f"category:   {d.category}",
        f"brand:      {d.brand or '(not identified)'}",
        f"model text: {d.model_text or '(none seen)'}",
        f"materials:  {', '.join(d.materials) or '(none)'}",
        f"features:   {'; '.join(d.features) or '(none)'}",
        f"confidence: {d.confidence:.2f}",
        "queries:",
        *[f"  {i}. {q}" for i, q in enumerate(d.search_queries, 1)],
    ])


def format_candidates(candidates):
    """One short block per candidate page."""
    if not candidates:
        return "(no candidates)"
    out = []
    for i, c in enumerate(candidates, 1):
        out.append(f"{i}. {c.title or '(no title)'}\n   {c.url}")
        if c.snippet:
            out.append(f"   {c.snippet}")
        out.append(f"   page text: {len(c.page_text):,} chars" if c.page_text
                   else "   page text: not fetched")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", nargs="+", required=True, metavar="PATH",
                    help="photo(s) of the object: jpg, png, gif or webp")
    ap.add_argument("--dims", nargs=3, type=float, metavar=("A", "B", "C"),
                    help="measured size in metres, any order")
    ap.add_argument("--block", nargs="*", default=[], metavar="DOMAIN",
                    help="sites to exclude, e.g. amazon.com or 'amazon.*'")
    ap.add_argument("--block-amazon", action="store_true",
                    help="exclude every Amazon site (needed when testing on ABO)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id for both steps")
    ap.add_argument("--max-queries", type=int, default=DEFAULT_MAX_QUERIES,
                    help="queries to run; each is one paid web search")
    ap.add_argument("--fetch-pages", type=int, default=DEFAULT_FETCH_PAGES,
                    help="result pages to open per query for their text; 0 for none")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore saved results & call the API again (costs money)")
    ap.add_argument("--offline", action="store_true",
                    help="never call the API; fail if a result isn't already saved")
    ap.add_argument("--id", default=None, help="name for the object (default: first file name)")
    a = ap.parse_args(argv)

    cache = Cache(a.cache_dir, refresh=a.no_cache, offline=a.offline)
    blocked = tuple(a.block) + (AMAZON_DOMAINS if a.block_amazon else ())
    query = ObjectQuery(
        id=a.id or os.path.splitext(os.path.basename(a.image[0]))[0],
        image_paths=tuple(a.image),
        dimensions_m=tuple(a.dims) if a.dims else None,
    )
    spent_before = len(ledger.read(a.cache_dir))  # to report this run's cost only

    try:
        description = describe(query, model=a.model, cache=cache)
        print("== Description ==")
        print(format_description(description))
        errors = []
        candidates = search(description, blocked_domains=blocked, max_queries=a.max_queries,
                            fetch_pages=a.fetch_pages, model=a.model, cache=cache, errors=errors)
    except CacheMiss as e:
        raise SystemExit(str(e))
    print(f"\n== Candidates ({len(candidates)}) ==")
    print(format_candidates(candidates))
    for e in errors:
        print(f"tool error: {e}")
    print("\nthis run:  " + ledger.format_total(ledger.total(a.cache_dir, since=spent_before)))
    print("all runs:  " + ledger.format_total(ledger.total(a.cache_dir)))
    return description, candidates


if __name__ == "__main__":
    main()
