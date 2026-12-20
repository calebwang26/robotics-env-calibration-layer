"""Command line: read a product's joints from its public documentation.

    uv run --env-file .env python -m physest.articulation.run \
        --product "IKEA MALM chest of 4 drawers"

Searches for the product's pages, reads them & (unless --no-manual) one PDF
assembly manual, then prints each joint with the evidence for every field.
Costs a few US cents the first time & nothing on a rerun (cached under
--cache-dir, like the search layer).
"""

import argparse
import math

from physest.articulation.extract import DEFAULT_MODEL, extract_joints, field_status
from physest.articulation.types import INTERACTION_ONLY
from physest.search import ledger
from physest.search.cache import DEFAULT_CACHE_DIR, Cache, CacheMiss


def _fact(fact, show=str):
    """One sourced fact as text: value, how it is supported, & the evidence."""
    if fact is None:
        return "not in the documentation"
    where = f'"{fact.quote}"' if fact.quote else (f"manual page {fact.page}" if fact.page else "manual")
    check = "quote checked" if fact.verified else "NOT checkable"
    return f"{show(fact.value)}  [{fact.basis}, {check}, confidence {fact.confidence:.2f}] {where}"


def _range(joint):
    if joint.range_max is None:
        return _fact(None)
    if joint.range_units == "rad":
        return _fact(joint.range_max, lambda v: f"0 to {v:.3f} rad ({math.degrees(v):.0f} deg)")
    return _fact(joint.range_max, lambda v: f"0 to {v:.3f} m")


def format_result(result):
    """The whole result as readable lines."""
    out = [f"== {result.product} ==", f"joints found: {len(result.joints)}"]
    for j in result.joints:
        status = field_status(j)
        out += [f"\n{j.count} x {j.moving_part}",
                f"  type:  {_fact(j.joint_type)}",
                f"  axis:  {_fact(j.axis)}" + (f"  ({j.axis_description})" if j.axis_description else ""),
                f"  range: {_range(j)}",
                f"  fields: type {status['type']}, axis {status['axis']}, range {status['range']}"]
    if result.notes:
        out.append("\nmechanism features mentioned (existence only, no magnitudes):")
        out += [f'  - {n.value}: "{n.quote}"' for n in result.notes]
    if result.dropped:
        out.append("\ndropped by the checks:")
        out += [f"  - {d}" for d in result.dropped]
    out.append("\nsources read:")
    out += [f"  - {u}" for u in result.sources] or ["  (none found)"]
    out.append("\nnot obtainable from documentation (needs interaction, Part A):")
    out += [f"  - {x}" for x in INTERACTION_ONLY]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", required=True, help="brand & product name, as a shopper would type it")
    ap.add_argument("--manual-url", nargs="*", default=None, metavar="URL",
                    help="PDF manual(s) to read instead of the ones found on the pages")
    ap.add_argument("--no-manual", action="store_true", help="don't read PDF manuals (cheaper)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore saved results & call the API again (costs money)")
    ap.add_argument("--offline", action="store_true",
                    help="never call the API; fail if a result isn't already saved")
    a = ap.parse_args(argv)

    cache = Cache(a.cache_dir, refresh=a.no_cache, offline=a.offline)
    before = len(ledger.read(a.cache_dir))
    try:
        result = extract_joints(a.product, manual_urls=a.manual_url,
                                read_manual=not a.no_manual, model=a.model, cache=cache)
    except CacheMiss as e:
        raise SystemExit(str(e))
    print(format_result(result))
    print("\nthis run:  " + ledger.format_total(ledger.total(a.cache_dir, since=before)))
    return result


if __name__ == "__main__":
    main()
