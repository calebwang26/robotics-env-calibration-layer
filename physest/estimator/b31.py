"""B31: our weight guessing on ABO-500, next to the published numbers.

Rules (fixed before any paid call): docs/b31_rules.md. This file only glues B29/B30 code (unchanged) to the
ABO-500 objects & scores with the papers' metrics (physest/estimator/metrics.py).

  items()      the 500 objects: one catalogue photo, the listing's own box, true mass, ABO-500 split
  check()      training-exclusion check & photo near-copy similarity (free, no API)
  run()        b30.run on those objects (estimator, direct, C1), output in data/b31/
  score()      ALDE / ADE / APE / MnRE (means, as the papers) + median |ln| + truth-in-range

Run:  uv run --env-file <repo .env> python -m physest.estimator.b31 --limit 3     (cost check)
      uv run --env-file <repo .env> python -m physest.estimator.b31               (paid, once)
      uv run python -m physest.estimator.b31 --score
"""
import argparse
import json
import math
import os

import numpy as np

from physest.estimator import b29, b30, metrics as pm

OUT_DIR = os.path.join("data", "b31")
RESULTS = os.path.join(OUT_DIR, "results.jsonl")
LOOKALIKE_JSON = os.path.join(OUT_DIR, "lookalike.json")
LOOKALIKE = 0.9                      # the repo's near-copy threshold (run_image2mass.LOOKALIKE)
ABO_DIR = os.path.join("data", "abo")
METHODS = ("estimator", "direct", "c1")


def items():
    """The 500 ABO-500 objects as dicts: set (ABO-500's own split), id, photo, dims (m), mass (kg), clean."""
    from physest.estimator.data import load_sets
    from physest.estimator.embed import image_file, load_image_index
    idx = load_image_index(ABO_DIR)
    out = []
    for r in load_sets()["benchmark"]:
        out.append(dict(set=r["abo500_split"], id=r["item_id"], mass=r["weight_kg"], clean=r["clean"],
                        photo=image_file(ABO_DIR, idx[r["main_image_id"]]),
                        dims=[r["length_m"], r["width_m"], r["height_m"]]))
    return out


def check(objs):
    """Free checks: no ABO-500 id in training pools; nearest training photo similarity per object."""
    from physest.estimator.data import load_sets
    from physest.estimator.embed import cache_path, load_embeddings
    s = load_sets()
    leaked = [r["item_id"] for r in s["train"] + s["val"] if r["abo500_split"]]
    print(f"ABO-500 ids in the ABO train & validation pools: {len(leaked)} (must be 0)")
    emb = load_embeddings(cache_path(ABO_DIR))
    q = _unit([emb[o["id"]] for o in objs])
    best = {}
    for name, ref in (("abo", [emb[r["item_id"]] for r in s["train"] + s["val"] if r["item_id"] in emb]),
                      ("image2mass", list(load_embeddings(cache_path(os.path.join("data", "image2mass"))).values()))):
        ref = _unit(ref)
        best[name] = np.max([(q @ ref[i:i + 20000].T).max(axis=1) for i in range(0, len(ref), 20000)], axis=0)
        print(f"nearest {name} training photo: median similarity {np.median(best[name]):.3f}; "
              f"objects at >= {LOOKALIKE}: {int((best[name] >= LOOKALIKE).sum())} of {len(objs)}")
    near = {o["id"]: bool(best["abo"][i] >= LOOKALIKE or best["image2mass"][i] >= LOOKALIKE) for i, o in enumerate(objs)}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(LOOKALIKE_JSON, "w") as f:
        json.dump({"leaked": leaked, "near": near, "abo_sim": dict(zip([o["id"] for o in objs], best["abo"].tolist())),
                   "i2m_sim": dict(zip([o["id"] for o in objs], best["image2mass"].tolist()))}, f)
    return leaked


def _unit(vecs):
    e = np.stack(vecs).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def run(limit=None):
    objs = items()
    leaked = check(objs)
    objs = [o for o in objs if o["id"] not in set(leaked)]
    if limit:
        b30.OUT_DIR, b30.RESULTS = os.path.join(OUT_DIR, "check"), os.path.join(OUT_DIR, "check", "results.jsonl")
    else:
        b30.OUT_DIR, b30.RESULTS = OUT_DIR, RESULTS
    b30.run(limit=limit, workers=4, objs=objs)


def answered(recs, m):
    """Records where method m has a usable (median, low, high) answer."""
    return [r for r in recs if r.get(m) and len(r[m]) == 3 and all(x is not None and x > 0 for x in r[m])]


def row(recs, m):
    """One table row for method m: the papers' four metrics, median e, truth in range, n."""
    sub = answered(recs, m)
    if not sub:
        return None
    p, t = [r[m][0] for r in sub], [r["true"] for r in sub]
    out = pm.point_metrics(p, t)
    out.update(n=len(sub), median=float(np.median(np.abs(np.log(np.array(p) / np.array(t))))),
               inside=float(np.mean([r[m][1] <= r["true"] <= r[m][2] for r in sub])))
    return out


def score(path=RESULTS, look=LOOKALIKE_JSON):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    near = json.load(open(look))["near"] if os.path.exists(look) else {}
    clean = {o["id"]: o["clean"] for o in items()}
    for r in recs:
        r["clean"], r["near"] = clean.get(r["id"], True), near.get(r["id"])
    sets = [("test split (100)", [r for r in recs if r["set"] == "test"]),
            ("test, listing passes limits", [r for r in recs if r["set"] == "test" and r["clean"]]),
            ("test, no near-copy photo in training", [r for r in recs if r["set"] == "test" and r["near"] is False]),
            ("all 500", recs),
            ("all 500, no near-copy photo", [r for r in recs if r["near"] is False])]
    lines = ["| set | method | n | ALDE | ADE (kg) | APE | MnRE | median e | truth in range |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, sub in sets:
        for m in METHODS:
            x = row(sub, m)
            if x:
                lines.append(f"| {name} | {m} | {x['n']} | {x['ALDE']:.3f} | {x['ADE']:.3f} | {x['APE']:.3f} | "
                             f"{x['MnRE']:.3f} | {x['median']:.2f} | {x['inside']:.0%} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.score:
        print(score())
    elif a.check:
        check(items())
    else:
        run(a.limit)


if __name__ == "__main__":
    main()
