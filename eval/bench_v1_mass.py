"""Benchmark v1, part 1: five mass guesses on YCB objects the pipeline never saw (tracker item C10).

Rules (fixed & committed before any paid call): docs/bench_v1_rules.md. The objects
are payoff/bench_v1.py's 14. Per object:

    default    C3's default mass (no information)
    part_b     run_pipeline exactly as C6 called it: all 3 photos, the table's size,
               YCB's sites blocked, search on, learned-estimator fallback without the photo guess. Saved as
               data/bench_v1/part_b/<scan>.json for the pushing task
    estimator  B29's estimator_answer, unchanged (first photo, measured size)
    direct     B29's ask("direct"), unchanged (Haiku, first photo, measured size)
    c1         B30's combine of the two, unchanged

    uv run --env-file <repo .env> python -m eval.bench_v1_mass --only 024_bowl 025_mug 030_fork
    uv run --env-file <repo .env> python -m eval.bench_v1_mass     # the rest (cached: reruns are free)
    uv run python -m eval.bench_v1_mass --score
"""

import argparse
import json
import math
import os

from estimates import save
from eval.answer_keys import ycb_mass
from payoff import bench_v1
from payoff.experiment import DEFAULT_MASS_MEDIAN, DEFAULT_MASS_SIGMA
from physest.estimator import b29, b30

CACHE_DIR = os.path.join("data", "ycb", "search_cache")
RESULTS = os.path.join(bench_v1.DATA, "mass_results.jsonl")
TRACE_DIR = os.path.join(bench_v1.DATA, "traces")
MAX_USD = 10.0
METHODS = ("default", "part_b", "estimator", "direct", "c1")
PAIRS = (("c1", "estimator"), ("c1", "direct"), ("part_b", "c1"), ("part_b", "default"))
SEARCH_SOURCES = ("exact_match", "near_match")


def lognormal_answer(mean, std):
    """(median, low, high) of the lognormal with this mean & std: B29's conversion."""
    s2 = math.log1p((std / mean) ** 2)
    mu, sigma = math.log(mean) - s2 / 2, math.sqrt(s2)
    return [math.exp(mu), math.exp(mu - sigma), math.exp(mu + sigma)]


def default_answer():
    m, s = DEFAULT_MASS_MEDIAN, DEFAULT_MASS_SIGMA
    return [m, m * math.exp(-s), m * math.exp(s)]


def one_object(obj, cache, client=None, pipeline_fn=None, est_fn=None, ask_fn=None):
    """All five guesses for one object -> a record (dict)."""
    from physest.search import pipeline
    from physest.search.types import ObjectQuery

    photos = ycb_mass.fetch_photos(obj["scan"])
    query = ObjectQuery(id=obj["scan"], dimensions_m=obj["dimensions_m"], image_paths=tuple(photos))
    estimate, trace = (pipeline_fn or pipeline.run_pipeline)(
        query, blocked_domains=ycb_mass.BLOCKED_DOMAINS, client=client, cache=cache,
        estimator_checkpoints=b29.CHECKPOINTS,
        vision=False)   # as measured: the photo guess (C1) became the default after this benchmark
    os.makedirs(bench_v1.ESTIMATE_DIR, exist_ok=True)
    save(estimate, os.path.join(bench_v1.ESTIMATE_DIR, obj["scan"] + ".json"))
    if pipeline_fn is None:
        os.makedirs(TRACE_DIR, exist_ok=True)
        with open(os.path.join(TRACE_DIR, obj["scan"] + ".txt"), "w", encoding="utf-8") as f:
            f.write(pipeline.format_trace(estimate, trace))
    mass = estimate.params.get("mass")
    rec = {"scan": obj["scan"], "name": obj["name"], "true": obj["mass_kg"],
           "default": default_answer(),
           "part_b": lognormal_answer(mass.mean, mass.std) if mass else None,
           "part_b_source": mass.source if mass else None,
           "branded": bool(mass and mass.source in SEARCH_SOURCES)}
    item = {"id": obj["scan"], "photo": photos[0], "dims": list(obj["dimensions_m"])}
    try:
        rec["estimator"] = list((est_fn or b29.estimator_answer)(item))
    except Exception as e:  # noqa: BLE001  counted as missing
        rec["estimator_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        d = (ask_fn or b29.ask)("direct", item, cache, client)
        rec["direct"] = [d["mass_kg"], d["low_kg"], d["high_kg"]]
    except Exception as e:  # noqa: BLE001
        rec["direct_error"] = f"{type(e).__name__}: {e}"[:200]
    rec["c1"], _, rec["c1_note"] = b30.combine(rec.get("estimator"), rec.get("direct"))
    return rec


def run(objects, max_usd=MAX_USD, cache_dir=CACHE_DIR, results=RESULTS, **fakes):
    """One object after another; stops starting new ones once max_usd is spent in
    this cache (all runs: the budget is for the whole task)."""
    from physest.search import ledger
    from physest.search.cache import Cache

    from physest.estimator import predict  # noqa: F401  B30's crash fix: import before use
    cache = Cache(cache_dir)
    done = {}
    if os.path.exists(results):
        with open(results, encoding="utf-8") as f:
            done = {r["scan"]: r for r in map(json.loads, f)}
    for obj in objects:
        spent = ledger.total(cache_dir)["cost_usd"]
        if spent >= max_usd:
            print(f"stopped before {obj['scan']}: ${spent:.2f} spent of ${max_usd:.2f}")
            break
        done[obj["scan"]] = one_object(obj, cache, **fakes)
        print(f"done: {obj['scan']} (ledger total ${ledger.total(cache_dir)['cost_usd']:.3f})", flush=True)
        os.makedirs(os.path.dirname(results), exist_ok=True)
        with open(results, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in done.values())
    print("ledger, all runs in this cache:", ledger.format_total(ledger.total(cache_dir)))


def score(path=RESULTS):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    good = [r for r in recs if all(r.get(m) and all(x > 0 for x in r[m]) for m in METHODS)]
    lines = [f"{len(good)} of {len(recs)} objects have all five answers; all methods are scored on those.", "",
             "| objects | method | n | median e | mean e | within 1.5x | within 2x | truth in range |",
             "|---|---|---|---|---|---|---|---|"]
    splits = (("pooled", good), ("branded", [r for r in good if r["branded"]]),
              ("not branded", [r for r in good if not r["branded"]]))
    for name, sub in splits:
        for m in METHODS if sub else ():
            x = b29.metrics([r[m] for r in sub], [r["true"] for r in sub])
            lines.append(f"| {name} | {m} | {x['n']} | {x['median']:.2f} | {x['mean']:.2f} | "
                         f"{x['within_1.5x']:.0%} | {x['within_2x']:.0%} | {x['inside_range']:.0%} |")
    lines += ["", "Paired, mean e(first) - e(second), 95% bootstrap interval (B30's, seed 0, 4000; "
                  "negative = first better):"]
    for a, b in PAIRS:
        m, lo, hi = b30.paired(good, a, b)
        lines.append(f"- {a} vs {b} (n={len(good)}): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines += ["", "| object | true, g | Part B source | " + " | ".join(METHODS) + " |",
              "|---|---|---|" + "---|" * len(METHODS)]
    for r in recs:
        cells = " | ".join(f"{1000 * r[m][0]:.0f}" if r.get(m) else "-" for m in METHODS)
        lines.append(f"| {r['name']} | {1000 * r['true']:.0f} | {r['part_b_source']} | {cells} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--max-usd", type=float, default=MAX_USD)
    a = ap.parse_args(argv)
    if a.score:
        print(score())
        return
    included, _ = bench_v1.candidates()
    kept, _ = bench_v1.check([o for o in included if not a.only or o["scan"] in a.only])
    run(kept, a.max_usd)


if __name__ == "__main__":
    main()
