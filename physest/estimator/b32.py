"""B32: a clean comparison on ABO-500, with & without the size.

Rules (fixed before any paid call or score): docs/b32_rules.md. Three jobs:

  drop_all()   (called by run_image2mass --drop-abo500-copies) removes every training & validation
               product that is a near-copy of ANY ABO-500 object, so the bundle never saw the
               product it is scored on.
  run()        scores that bundle on ABO-500 two ways: "size given" (B31's setup) & "size not given"
               (the estimator's photo-only head; the vision model sees the photo alone). Estimator,
               vision model & C1 (B30's combination) for each. Vision calls cached & ledgered.
  score()      the papers' metrics (metrics.py) & paired bootstrap intervals for C1.

Run:  uv run python -m physest.estimator.run_image2mass --drop-abo500-copies --out-both checkpoints/b32_clean
      uv run --env-file <repo .env> python -m physest.estimator.b32 --limit 3     (cost check)
      uv run --env-file <repo .env> python -m physest.estimator.b32               (paid, once)
      uv run python -m physest.estimator.b32 --score
"""
import argparse
import base64
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from physest.estimator import b29, b30, b31, metrics as pm
from physest.search import ledger
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text

CLEAN_DIR = "checkpoints/b32_clean"
OUT_DIR = os.path.join("data", "b32")
RESULTS = os.path.join(OUT_DIR, "results.jsonl")
REMOVED_JSON = os.path.join(OUT_DIR, "removed.json")
THRESHOLD = 0.9                      # B31's near-copy rule

PHOTO_PROMPT = """Estimate the weight of the object in the photo.
You are not told its size: judge the size from what you see (the object's usual proportions, & any visible scale cue such as a hand, text, or a familiar item).
Reason about its parts & materials, whether it is hollow or solid, & roughly how much of its outline it fills.
Do not try to look up a product: reason from what you see.
Give your best estimate in kilograms, & a range low_kg to high_kg that you are about 68% sure (roughly two chances in three) contains the true weight."""


# ---- 1. removing near-copies from training -------------------------------------------------
def _unit(rows, embeddings):
    e = np.stack([embeddings[r["item_id"]] for r in rows]).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def copies(rows, bench, embeddings, threshold=THRESHOLD, block=20000):
    """{item_id: reason} for rows that are near-copies of any benchmark object: 'photo' (cosine
    similarity of the photo embeddings >= threshold), 'title' (exactly the same listing title), or 'both'."""
    q = _unit(bench, embeddings)
    titles = {r["name"].strip() for r in bench if r.get("name", "").strip()}
    out = {}
    for i in range(0, len(rows), block):
        part = rows[i:i + block]
        near = (_unit(part, embeddings) @ q.T).max(axis=1) >= threshold
        for r, n in zip(part, near):
            t = r.get("name", "").strip() in titles
            if n or t:
                out[r["item_id"]] = "both" if n and t else ("photo" if n else "title")
    return out


def drop_all(abo_train, abo_val, i2m_train, i2m_val, bench, embeddings):
    """The four pools without any near-copy of an ABO-500 object (all 500, not only the test split).
    Prints & saves how many were removed from each, & why."""
    report, pools = {}, []
    for name, rows in (("ABO train", abo_train), ("ABO validation", abo_val),
                       ("image2mass train", i2m_train), ("image2mass validation", i2m_val)):
        bad = copies(rows, bench, embeddings)
        kept = [r for r in rows if r["item_id"] not in bad]
        reasons = {k: sum(v == k for v in bad.values()) for k in ("photo", "title", "both")}
        report[name] = dict(before=len(rows), removed=len(bad), kept=len(kept), **reasons)
        print(f"B32 removal, {name}: {len(rows)} -> {len(kept)} (removed {len(bad)}: {reasons})")
        pools.append(kept)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(REMOVED_JSON, "w") as f:
        json.dump(report, f, indent=1)
    return tuple(pools)


# ---- 2. the answers ------------------------------------------------------------------------
def estimator_answer(item, with_size, checkpoint_dir=CLEAN_DIR):
    """(median, low, high) from the clean bundle; with_size=False uses the photo-only head."""
    from physest.estimator.predict import predict
    dims = tuple(item["dims"]) if with_size else None
    p = predict(item["photo"], dims, checkpoint_dir=checkpoint_dir, item_id=item["id"]).params["mass"]
    s2 = math.log1p((p.std / p.mean) ** 2)
    mu, sigma = math.log(p.mean) - s2 / 2, math.sqrt(s2)
    return math.exp(mu), math.exp(mu - sigma), math.exp(mu + sigma)


def photo_request(photo, max_tokens=600):
    ext = os.path.splitext(photo)[1].lower()
    with open(photo, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("ascii")
    return {"model": b29.MODEL, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": b29.MEDIA[ext], "data": data}},
                {"type": "text", "text": PHOTO_PROMPT}]}],
            "output_config": {"format": {"type": "json_schema", "schema": b29.DIRECT_SCHEMA}}}


def ask_photo(item, cache, client=None):
    """The vision model's guess from the photo alone -> parsed dict (same retry rule as b29.ask)."""
    keys = b29.DIRECT_SCHEMA["required"]
    for max_tokens in (600, 3000):
        record, _ = call_claude("b32_photo", photo_request(item["photo"], max_tokens), cache, client)
        try:
            data = json.loads(final_text(record["response"]))
            if all(k in data for k in keys):
                return data
            err = f"missing keys in {data}"
        except json.JSONDecodeError as e:
            err = str(e)
    raise ValueError(err)


def run(limit=None, workers=4, client=None, cache_dir=b29.CACHE_DIR):
    cache = Cache(cache_dir)
    objs = b31.items()
    if limit:
        objs = objs[:limit]
    before = len(ledger.read(cache_dir))
    from physest.estimator import predict  # noqa: F401  (import once, before the threads; see b30.run)
    from transformers import AutoImageProcessor, AutoModel  # noqa: F401

    def guess(fn):
        try:
            return list(fn())
        except Exception as e:      # noqa: BLE001  keep going; counted as missing
            return {"error": f"{type(e).__name__}: {e}"[:200]}

    def one(o):
        rec = {"set": o["set"], "id": o["id"], "true": o["mass"]}
        for v, with_size in (("size", True), ("nosize", False)):
            rec[f"estimator_{v}"] = guess(lambda: estimator_answer(o, with_size))
        d = guess(lambda: [b29.ask("direct", o, cache, client)[k] for k in ("mass_kg", "low_kg", "high_kg")])
        rec["direct_size"] = d
        d = guess(lambda: [ask_photo(o, cache, client)[k] for k in ("mass_kg", "low_kg", "high_kg")])
        rec["direct_nosize"] = d
        for v in ("size", "nosize"):
            ok = lambda x: x if isinstance(x, list) else None      # noqa: E731
            c1, _, note = b30.combine(ok(rec[f"estimator_{v}"]), ok(rec[f"direct_{v}"]))
            rec[f"c1_{v}"], rec[f"note_{v}"] = c1, note
        return rec

    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(one, objs))
    spent = ledger.total(cache_dir, since=before)
    print("this run's API spend:", ledger.format_total(spent))
    if limit:
        print(f"full run ({len(b31.items())} objects) about ${spent['cost_usd'] / len(objs) * len(b31.items()):.2f}")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    print("wrote", RESULTS)


# ---- 3. scoring ----------------------------------------------------------------------------
def _flat(recs, v):
    """Records in b31's shape (estimator / direct / c1 keys) for one version, dict errors -> None."""
    out = []
    for r in recs:
        g = {m: r.get(f"{m}_{v}") for m in b31.METHODS}
        out.append({"set": r["set"], "id": r["id"], "true": r["true"],
                    **{m: (x if isinstance(x, list) else None) for m, x in g.items()}})
    return out


def score(path=RESULTS):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    lines = ["| version | set | method | n | ALDE | ADE (kg) | APE | MnRE | median e | truth in range |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    paired = ["", "Paired, mean e(C1) - e(other) in ln units, 95% bootstrap interval (over objects, seed 0, 4000; "
              "negative = C1 better), on objects where all three methods answered:"]
    for v, label in (("size", "size given"), ("nosize", "size not given")):
        flat = _flat(recs, v)
        for sname, sub in (("test (100)", [r for r in flat if r["set"] == "test"]), ("all 500", flat)):
            for m in b31.METHODS:
                x = b31.row(sub, m)
                if x:
                    lines.append(f"| {label} | {sname} | {m} | {x['n']} | {x['ALDE']:.3f} | {x['ADE']:.3f} | "
                                 f"{x['APE']:.3f} | {x['MnRE']:.3f} | {x['median']:.2f} | {x['inside']:.0%} |")
            both = [r for r in sub if all(b30.valid(r[m]) for m in b31.METHODS)]
            for other in ("estimator", "direct"):
                m, lo, hi = b30.paired(both, "c1", other)
                paired.append(f"- {label}, {sname}, C1 vs {other} (n={len(both)}): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return "\n".join(lines + paired)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    print(score() if a.score else run(a.limit))


if __name__ == "__main__":
    main()
