"""B30: combine the estimator's & the vision model's direct weight guesses.

Rules (fixed before any paid call): docs/b30_rules.md. Reuses B29's code for both
guesses (same prompt, same estimator); classify-then-weigh is not run.

  combine_live()  what physest/search/fallback.py uses since B35: C1's center, a wider or
               narrower range depending on how far apart the two guesses are
  combine()    the math: two (median, low, high) answers -> C1 & C2 as (median, low, high)
  run()        gets both answers per object (vision calls cached & ledgered), saves
               data/b30/results.jsonl
  score()      B29's metrics for estimator, direct, C1, C2 + paired bootstrap

Run:  uv run --env-file <repo .env> python -m physest.estimator.b30     (paid, ~$0.21)
      uv run python -m physest.estimator.b30 --score
"""
import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from physest.estimator import b29
from physest.search import ledger
from physest.search.cache import Cache

OUT_DIR = os.path.join("data", "b30")
RESULTS = os.path.join(OUT_DIR, "results.jsonl")
METHODS = ("estimator", "direct", "c1", "c2")


def valid(v):
    """A (median, low, high) answer with positive numbers & low <= high."""
    return v is not None and len(v) == 3 and all(x is not None and x > 0 for x in v) and v[1] <= v[2]


def parts(v):
    """(ln median, log-std) from a (median, low, high) answer; log-std = (ln high - ln low) / 2."""
    return math.log(v[0]), (math.log(v[2]) - math.log(v[1])) / 2


def to_answer(lm, s):
    return [math.exp(lm), math.exp(lm - s), math.exp(lm + s)]


def combine(est, direct):
    """-> (c1, c2, notes). est & direct are (median, low, high) or None; at least one must be valid.

    C1: mean of the two log masses, the estimator's own log-std.
    C2: precision-weighted log mass, log-std 1/sqrt(sum of precisions).
    One missing: the other alone. Direct with zero-width range: C1 uses it, C2 falls back to the estimator.
    """
    e_ok = valid(est)
    d_ok = direct is not None and len(direct) == 3 and all(x is not None and x > 0 for x in direct)
    if not e_ok and not d_ok:
        return None, None, "both_missing"
    if not d_ok:
        return list(est), list(est), "direct_missing"
    if not e_ok:
        d = valid(direct)
        return (list(direct), list(direct), "estimator_missing") if d else (None, None, "both_missing")
    (me, se), (md, sd) = parts(est), parts(direct) if valid(direct) else (math.log(direct[0]), 0.0)
    c1 = to_answer((me + md) / 2, se)
    if sd <= 0 or se <= 0:
        return c1, list(est), "direct_degenerate"
    pe, pd = 1 / se ** 2, 1 / sd ** 2
    w = pe / (pe + pd)
    return c1, to_answer(w * me + (1 - w) * md, 1 / math.sqrt(pe + pd)), ""


def combine_live(est, direct):
    """C1 for the live path (B35) -> (answer, note). combine() above stays as published.

    Same center & same rules for a missing answer. The log-std is sqrt(s^2 / 2 + gap^2 / 4), with
    s the estimator's log-std & gap the difference of the two log masses: gap / 2 is how far each
    guess sits from their mean, so the range is wide when they disagree; when they agree it is
    s / sqrt(2), as for the mean of two guesses with separate errors of about size s. (Copying s,
    as combine() does, gives the same range either way.)
    """
    c1, _, note = combine(est, direct)
    if note not in ("", "direct_degenerate"):
        return c1, note
    (me, s), md = parts(est), math.log(direct[0])
    return to_answer((me + md) / 2, math.sqrt(s ** 2 / 2 + (me - md) ** 2 / 4)), note


def run(limit=None, workers=8, client=None, cache_dir=b29.CACHE_DIR, objs=None, est_fn=None):
    cache = Cache(cache_dir)
    objs = objs or b29.items()
    if limit:
        objs = objs[:limit]
    est_fn = est_fn or b29.estimator_answer
    before = len(ledger.read(cache_dir))
    # crash fix: the first run lost 5 estimator answers to a race between threads doing the same lazy
    # import (ImportError on AutoImageProcessor); import once up front. Vision answers come from the cache.
    from physest.estimator import predict  # noqa: F401
    from transformers import AutoImageProcessor, AutoModel  # noqa: F401  (the first fix was not enough)

    def one(o):
        rec = {"set": o["set"], "id": o["id"], "true": o["mass"]}
        try:
            rec["estimator"] = list(est_fn(o))
        except Exception as e:      # noqa: BLE001  keep going; counted as missing
            rec["estimator_error"] = f"{type(e).__name__}: {e}"[:200]
        try:
            d = b29.ask("direct", o, cache, client)
            rec["direct"] = [d["mass_kg"], d["low_kg"], d["high_kg"]]
        except Exception as e:      # noqa: BLE001
            rec["direct_error"] = f"{type(e).__name__}: {e}"[:200]
        c1, c2, note = combine(rec.get("estimator"), rec.get("direct"))
        rec.update(c1=c1, c2=c2, note=note)
        return rec

    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(one, objs))
    print("this run's API spend:", ledger.format_total(ledger.total(cache_dir, since=before)))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    print("wrote", RESULTS)


def errors(recs, m):
    return np.array([abs(math.log(r[m][0] / r["true"])) for r in recs])


def paired(recs, a, b, n=4000, seed=0):
    """Mean of e(a) - e(b) over objects & its 95% bootstrap interval (percentile)."""
    d = errors(recs, a) - errors(recs, b)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(path=RESULTS):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    good = [r for r in recs if r.get("c1")]
    notes = {k: sum(r["note"] == k for r in good) for k in ("direct_missing", "estimator_missing", "direct_degenerate")}
    # estimator & direct are scored on the same objects as the combinations; a missing one is
    # filled by the other's answer only inside C1 & C2, so for the single methods drop missing ones
    both = [r for r in good if valid(r.get("estimator")) and r.get("direct") and all(x > 0 for x in r["direct"])]
    lines = [f"{len(good)} of {len(recs)} objects have an answer; single-answer cases: {notes}; "
             f"{len(both)} have both. All four methods below are scored on the same {len(both)} objects with both answers.", "",
             "| set | method | n | median e | mean e | within 1.5x | within 2x | truth in range |",
             "|---|---|---|---|---|---|---|---|"]
    for name, sub in [(s, [r for r in both if r["set"] == s]) for s in b29.SETS] + [("pooled", both)]:
        for m in METHODS:
            s2 = [r for r in sub if r.get(m)]
            if s2:
                x = b29.metrics([r[m] for r in s2], [r["true"] for r in s2])
                lines.append(f"| {name} | {m} | {x['n']} | {x['median']:.2f} | {x['mean']:.2f} | "
                             f"{x['within_1.5x']:.0%} | {x['within_2x']:.0%} | {x['inside_range']:.0%} |")
    lines += ["", "Paired, mean e(C1) - e(other), 95% bootstrap interval (seed 0, 4000; negative = C1 better):"]
    for name, sub in [("pooled", both)] + [(s, [r for r in both if r["set"] == s]) for s in b29.SETS]:
        for other in ("estimator", "direct"):
            if sub:
                m, lo, hi = paired(sub, "c1", other)
                lines.append(f"- {name}, C1 vs {other} (n={len(sub)}): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    print(score() if a.score else run(a.limit))


if __name__ == "__main__":
    main()
