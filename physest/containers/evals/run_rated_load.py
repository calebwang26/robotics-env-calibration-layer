"""Set 5 of the protocol: reading rated loads off 16 makers' product pages.

    uv run --locked --env-file <path to .env> python -m physest.containers.evals.run_rated_load

`rated_load_products.csv` fixes the products; `rated_load_readings.csv` is my
own reading of each page, written before the extractor ran. This checks
READING: nothing here knows the load at which any of these products fails.
Pages are fetched through the search package's cached fetcher, so a second
run needs no network.
"""

import argparse
import csv
import os

from physest.containers import extract
from physest.search import ledger
from physest.search.cache import Cache
from physest.search.fetch import FetchError, fetch_page

HERE = os.path.dirname(os.path.abspath(__file__))
PRODUCTS = os.path.join(HERE, "rated_load_products.csv")
READINGS = os.path.join(HERE, "rated_load_readings.csv")
CACHE_DIR = os.path.join("data", "containers", "llm_cache")
LB = 0.45359237
TOLERANCE = 0.02


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _same(a, b):
    return abs(a - b) <= TOLERANCE * max(abs(a), abs(b))


def _same_set(got, want):
    return (all(any(_same(g, w) for w in want) for g in got)
            and all(any(_same(g, w) for g in got) for w in want))


def score(facts, reading):
    """One product: what was read, next to my reading."""
    want = [float(x) for x in reading["ratings_lb"].split(";") if x]
    got = [o.value / LB for o in facts.max_load_options]
    primary = None if facts.max_load is None else facts.max_load.value / LB
    stated = reading["states_load"] == "yes"
    return {
        "want": want, "got": got, "primary": primary,
        "stated_ok": (primary is not None) == stated,
        "options_ok": _same_set(got, want),
        "primary_ok": (primary is None) if not stated
        else primary is not None and _same(primary, float(reading["primary_lb"])),
    }


def run(readers, cache):
    readings = {r["id"]: r for r in _rows(READINGS)}
    out = []
    for product in _rows(PRODUCTS):
        try:
            title, text = fetch_page(product["url"], cache)
        except FetchError as error:
            out.append((product, None, str(error)))
            continue
        out.append((product, {name: score(read(text, title), readings[product["id"]])
                              for name, read in readers.items()}, ""))
    return out


def _fmt(values):
    return ", ".join(f"{v:g}" for v in sorted(round(v, 1) for v in values)) or "none"


def report(results):
    names = list(next(s for _, s, _ in results if s))
    lines = []
    for name in names:
        scored = [(p, s[name]) for p, s, _ in results if s]
        stated = [x for x in scored if x[1]["want"]]
        lines += [
            f"{name}: {len(scored)} pages read; {len(stated)} state a rating by my reading. "
            f"Agrees on stated-or-not: {sum(s['stated_ok'] for _, s in scored)} of {len(scored)}. "
            f"Exactly my set of ratings: {sum(s['options_ok'] for _, s in scored)} of "
            f"{len(scored)}. On the {len(stated)} pages with a rating: the one rating chosen "
            f"equals mine on {sum(s['primary_ok'] for _, s in stated)}. On the "
            f"{len(scored) - len(stated)} without: a rating invented on "
            f"{sum(not s['stated_ok'] for _, s in scored if not s['want'])}.", "",
            "| product | kind | my reading (lb) | read (lb) | chosen (lb) | agree |",
            "|---|---|---|---|---|---|"]
        for p, s in scored:
            ok = s["stated_ok"] and s["options_ok"] and s["primary_ok"]
            chosen = "none" if s["primary"] is None else f"{s['primary']:.1f}"
            lines.append(f"| {p['id']} | {p['category']} | {_fmt(s['want'])} | {_fmt(s['got'])} "
                         f"| {chosen} | {'yes' if ok else 'NO'} |")
        lines.append("")
    for p, s, why in results:
        if s is None:
            lines.append(f"Could not fetch {p['id']}: {why}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--offline", action="store_true", help="answer from the cache only")
    args = ap.parse_args(argv)
    cache = Cache(root=args.cache_dir, offline=args.offline)
    readers = {
        "model": lambda text, title: extract.extract_facts(text, title, cache=cache),
        "regex only": lambda text, title: extract.extract_facts_regex(text, title),
    }
    print(report(run(readers, cache)))
    print("Ledger for this cache folder: " + ledger.format_total(ledger.total(cache.root)))


if __name__ == "__main__":
    main()
