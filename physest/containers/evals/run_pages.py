"""Set 4 of the protocol: how often real product pages state each container
field, & how well the extractor reads net contents & pack counts.

    uv run --locked --env-file <path to .env> python -m physest.containers.evals.run_pages \\
        --run-dir <folder of the B9 YCB run, holding search_cache/ & traces/>

One model call per page (about a tenth of a cent each), cached, so a second
run is free. `page_readings.csv` holds my own reading of 20 of the pages,
picked by a hash of the URL & written down before the extractor ran.
"""

import argparse
import csv
import os

from physest.containers import extract
from physest.containers.evals import pages as pages_module
from physest.search import ledger
from physest.search.cache import Cache

HERE = os.path.dirname(os.path.abspath(__file__))
READINGS = os.path.join(HERE, "page_readings.csv")
CACHE_DIR = os.path.join("data", "containers", "llm_cache")
OZ_KG = 0.028349523125
FLOZ_M3 = 29.5735295625e-6
TOLERANCE = 0.02
FIELDS = ("net_contents", "pack_count", "package", "capacity", "empty_weight", "max_load")


def net_in_ounces(facts):
    """The single net amount the reader settled on, in oz (weight) or fl oz
    (volume); None if it settled on none."""
    if facts.net_mass is not None:
        return facts.net_mass.value / OZ_KG
    if facts.net_volume is not None:
        return facts.net_volume.value / FLOZ_M3
    return None


def _matches(got, accepted):
    """`accepted` is "20", "none" or alternatives joined by "|"."""
    for option in accepted.split("|"):
        if option == "none":
            if got is None:
                return True
        elif got is not None and abs(got - float(option)) <= TOLERANCE * float(option):
            return True
    return False


def load_readings(path=READINGS):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["url_hash"]: r for r in csv.DictReader(f)}


def run(pages, readers, readings):
    """`readers` is {name: function(page) -> ContainerFacts}."""
    out = {}
    for name, read in readers.items():
        facts = [read(p) for p in pages]
        stated = {f: sum(x.stated()[f] for x in facts) for f in FIELDS}
        single = sum(net_in_ounces(x) is not None for x in facts)
        objects = {}
        for p, x in zip(pages, facts):
            for o in p["objects"]:
                objects[o] = objects.get(o, False) or net_in_ounces(x) is not None
        checked = []
        for p, x in zip(pages, facts):
            r = readings.get(pages_module.url_hash(p["url"])[:8])
            if r:
                checked.append((r, net_in_ounces(x), x.pack_count,
                                _matches(net_in_ounces(x), r["net_accepted"]),
                                _matches(x.pack_count, r["pack_accepted"])))
        out[name] = {"n": len(pages), "stated": stated, "single_net": single,
                     "objects": objects, "checked": checked}
    return out


def report(results):
    names = list(results)
    n = results[names[0]]["n"]
    lines = [f"Pages: {n}.", "", "| field | " + " | ".join(f"{m}: pages stating it" for m in names)
             + " |", "|---|" + "---|" * len(names)]
    for f in FIELDS:
        lines.append(f"| {f} | " + " | ".join(
            f"{results[m]['stated'][f]} ({100 * results[m]['stated'][f] / n:.0f}%)"
            for m in names) + " |")
    lines.append("| one net amount settled on | " + " | ".join(
        f"{results[m]['single_net']} ({100 * results[m]['single_net'] / n:.0f}%)"
        for m in names) + " |")
    lines.append("| objects (of 12) with a net amount on at least one page | " + " | ".join(
        f"{sum(results[m]['objects'].values())} of {len(results[m]['objects'])}"
        for m in names) + " |")
    for m in names:
        checked = results[m]["checked"]
        lines += ["", f"Against my reading of {len(checked)} pages, {m}: net contents right on "
                  f"{sum(c[3] for c in checked)}, pack count right on "
                  f"{sum(c[4] for c in checked)}, both right on "
                  f"{sum(c[3] and c[4] for c in checked)}.", "",
                  "| page | my reading: net (oz) | read | my reading: pack | read | agree |",
                  "|---|---|---|---|---|---|"]
        for r, net, pack, net_ok, pack_ok in checked:
            lines.append(f"| {r['object']} ({r['url_hash']}) | {r['net_accepted']} | "
                         f"{'none' if net is None else f'{net:.2f}'} | {r['pack_accepted']} | "
                         f"{pack or 'none'} | {'yes' if net_ok and pack_ok else 'NO'} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--offline", action="store_true", help="answer from the cache only")
    args = ap.parse_args(argv)
    cache = Cache(root=args.cache_dir, offline=args.offline)
    pages = pages_module.collect(args.run_dir)
    readers = {
        "model": lambda p: extract.extract_facts(p["text"], p["title"], p["url"], cache=cache),
        "regex only": lambda p: extract.extract_facts_regex(p["text"], p["title"]),
    }
    print(report(run(pages, readers, load_readings())))
    print("\nLedger for this cache folder: " + ledger.format_total(ledger.total(cache.root)))


if __name__ == "__main__":
    main()
