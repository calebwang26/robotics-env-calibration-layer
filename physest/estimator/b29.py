"""B29: classify-then-weigh vs the estimator vs direct reasoning.

Rules (sets, methods, matching rule, metrics) are in docs/b29_rules.md & were
committed before any paid call. This file is the code that follows them.

What is here, in the order it runs:
  items()          the test objects (HILO, Physics 101, household): photo, box, true mass
  Table            the density table built ONLY from ABO training listings; looks up the
                   k nearest listing titles to a category text (SigLIP 2 text tower)
  build_request    the two vision prompts (classify = method 2, direct = method 3)
  run()            asks the vision model (cached & ledgered), runs the estimator, saves
                   one JSON line per object to data/b29/results.jsonl
  score()          the metrics, per set & pooled

Run:  uv run --env-file <repo .env> python -m physest.estimator.b29 --limit 3   (cost check)
      uv run --env-file <repo .env> python -m physest.estimator.b29             (full run)
      uv run python -m physest.estimator.b29 --score                            (tables only)
"""

import argparse
import base64
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from physest.search import ledger
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text

MODEL = "claude-haiku-5-5"
K = 30                                   # neighbours per lookup (fixed in the rules)
OUT_DIR = os.path.join("data", "b29")
RESULTS = os.path.join(OUT_DIR, "results.jsonl")
CACHE_DIR = os.path.join("data", "search_cache")
ABO_CSV = os.path.join("data", "abo", "abo_clean.csv")
CHECKPOINTS = "checkpoints/physest_estimator_abo_image2mass"
METHODS = ("estimator", "classify", "direct")
SETS = ("hilo", "phys101", "household")

CLASSIFY_PROMPT = """Look at the object in the photo & say what it is, as precisely as the photo allows.
Give a fine-grained category, not a broad one: "sleeper sofa", "ceramic coffee mug", "cordless drill", "hardcover book", "jigsaw puzzle box", not "furniture" or "item".
Then name what it is made of, including construction when you can see it, e.g. "fabric over metal fold-out frame", "stainless steel body with plastic handle", "thin cardboard box".
If the surface gives no material cue (for example it is painted one flat colour), say so & give your best guess from the shape.
Do not guess a weight."""

DIRECT_PROMPT = """Estimate the weight of the object in the photo.
Its measured bounding box is {a:.1f} x {b:.1f} x {c:.1f} cm.
Reason about its parts & materials, whether it is hollow or solid, & roughly how much of the box it fills.
Do not try to look up a product: reason from what you see & the size.
Give your best estimate in kilograms, & a range low_kg to high_kg that you are about 68% sure (roughly two chances in three) contains the true weight."""

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string"}, "materials": {"type": "string"}},
    "required": ["category", "materials"], "additionalProperties": False}
DIRECT_SCHEMA = {
    "type": "object",
    "properties": {"parts_and_materials": {"type": "string"}, "mass_kg": {"type": "number"},
                   "low_kg": {"type": "number"}, "high_kg": {"type": "number"}},
    "required": ["parts_and_materials", "mass_kg", "low_kg", "high_kg"], "additionalProperties": False}

MEDIA = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


# ---- the test objects -------------------------------------------------------------------
def items(root="."):
    """All test objects as dicts: set, id, photo, dims (m), mass (kg)."""
    from physest.datasets import hilo, image2mass_household, phys101
    from physest.estimator.external import cube_dims
    out = []
    with open(os.path.join(hilo.DEFAULT_DIR, "views", "views.json"), encoding="utf-8") as f:
        have = set(json.load(f))
    for r in hilo.load():
        if r.object_id in have:
            v = r.values
            out.append(dict(set="hilo", id=r.object_id, mass=v["mass"],
                            photo=os.path.join(hilo.DEFAULT_DIR, "views", r.object_id + ".jpg"),
                            dims=[v["size_x_m"], v["size_y_m"], v["size_z_m"]]))
    for r in phys101.load():
        out.append(dict(set="phys101", id=r.object_id, mass=r.values["mass"],
                        photo=os.path.join(phys101.DEFAULT_DIR, r.files["image"]),
                        dims=list(cube_dims(r.values["volume_m3"]))))
    for r in image2mass_household.load():
        first = [p for p in r.files["images"] if os.path.splitext(os.path.basename(p))[0].endswith("_1")]
        if first:
            v = r.values
            out.append(dict(set="household", id=r.object_id, mass=v["mass"],
                            photo=os.path.join(image2mass_household.DEFAULT_DIR, first[0]),
                            dims=[v["size_x_m"], v["size_y_m"], v["size_z_m"]]))
    return out


# ---- the density table (training data only) ---------------------------------------------
def training_listings(path=ABO_CSV):
    """ABO rows the estimator trained on: not ABO-500, not the validation split."""
    from physest.datasets.abo import read_csv
    from physest.estimator.data import split_train_val
    rows = [r for r in read_csv(path) if not r["abo500_split"]]
    train, _ = split_train_val(rows)
    return train


def embed_texts(texts, batch=256):
    """SigLIP 2 text tower: list of str -> L2-normalised array [n, d]."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from physest.estimator.embed import MODEL_NAME, pick_device
    device = pick_device()
    tok, model = AutoTokenizer.from_pretrained(MODEL_NAME), AutoModel.from_pretrained(MODEL_NAME).eval().to(device)
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([t.lower() for t in texts[i:i + batch]], padding="max_length", max_length=64,
                  truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_text_features(**enc)
            f = getattr(f, "pooler_output", f)      # newer transformers return an output object
            out.append(f.float().cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


class Table:
    """Training listings' title embeddings & densities; lookup = k nearest titles."""

    def __init__(self, embeddings, densities, titles=None):
        self.e, self.d, self.titles = np.asarray(embeddings, np.float32), np.asarray(densities, float), titles

    def lookup(self, query_vec, k=K):
        """(median, 16th, 84th percentile) of the density of the k most similar titles, & their indices."""
        sim = self.e @ np.asarray(query_vec, np.float32)
        idx = np.argsort(-sim)[:k]
        d = self.d[idx]
        return float(np.median(d)), float(np.percentile(d, 16)), float(np.percentile(d, 84)), idx

    @classmethod
    def build(cls, cache=os.path.join(OUT_DIR, "titles.npz")):
        rows = training_listings()
        titles = [r["name"] for r in rows]
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            if len(z["e"]) == len(rows):
                return cls(z["e"], z["d"], titles)
        e, d = embed_texts(titles), np.array([r["density_kg_m3"] for r in rows])
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, e=e, d=d)
        return cls(e, d, titles)


def classify_mass(table, text, dims, embed=embed_texts):
    """Method 2's number: (mass, low, high) from the category text & the box."""
    med, lo, hi, _ = table.lookup(embed([text])[0])
    vol = dims[0] * dims[1] * dims[2]
    return med * vol, lo * vol, hi * vol


# ---- the vision calls -------------------------------------------------------------------
def photo_block(photo):
    """The image part of a request. JPEG & PNG files are sent byte for byte: the cache key is
    a hash of those bytes, so touching them would lose every answer already paid for. Any other
    format (WebP, also when it is misnamed .jpg) is re-encoded as an upright JPEG on white."""
    with open(photo, "rb") as f:
        data = f.read()
    media = MEDIA.get(os.path.splitext(photo)[1].lower())
    if media is None or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        from physest.estimator.embed import open_rgb
        out = io.BytesIO()
        open_rgb(photo).save(out, "JPEG", quality=95)
        media, data = "image/jpeg", out.getvalue()
    return {"type": "image", "source": {"type": "base64", "media_type": media,
                                        "data": base64.standard_b64encode(data).decode("ascii")}}


def build_request(kind, photo, dims_m=None, max_tokens=600):
    if kind == "classify":              # photo only: no size, no weight
        prompt, schema = CLASSIFY_PROMPT, CLASSIFY_SCHEMA
    else:                               # photo & measured size
        a, b, c = (100 * x for x in dims_m)
        prompt, schema = DIRECT_PROMPT.format(a=a, b=b, c=c), DIRECT_SCHEMA
    return {"model": MODEL, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                photo_block(photo),
                {"type": "text", "text": prompt}]}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}


def ask(kind, item, cache, client=None):
    """One vision call -> parsed dict. Raises ValueError on bad output.

    Crash fix after the first full run: 106 of 394 answers were cut off at
    max_tokens=600 (the model reasons before it gives numbers), so the JSON was
    unfinished. A failed parse is retried once with max_tokens=3000; the prompt
    is unchanged & answers that parsed the first time are untouched.
    """
    keys = CLASSIFY_SCHEMA["required"] if kind == "classify" else DIRECT_SCHEMA["required"]
    for max_tokens in (600, 3000):
        req = build_request(kind, item["photo"], item["dims"], max_tokens)
        record, _ = call_claude("b29_" + kind, req, cache, client)
        try:
            data = json.loads(final_text(record["response"]))
            if all(k in data for k in keys):
                return data
            err = f"missing keys in {data}"
        except json.JSONDecodeError as e:
            err = str(e)
    raise ValueError(err)


def estimator_answer(item):
    """Method 1: (median, low, high) from predict's lognormal (mean & std -> mu & sigma).
    as_published: the rule the published tables used, not B35's live one."""
    from physest.estimator.predict import predict
    p = predict(item["photo"], tuple(item["dims"]), checkpoint_dir=CHECKPOINTS, item_id=item["id"],
                as_published=True).params["mass"]
    s2 = math.log1p((p.std / p.mean) ** 2)
    mu, sigma = math.log(p.mean) - s2 / 2, math.sqrt(s2)
    return math.exp(mu), math.exp(mu - sigma), math.exp(mu + sigma)


def run(limit=None, workers=8, client=None, cache_dir=CACHE_DIR):
    cache = Cache(cache_dir)
    objs = items()
    if limit:                           # cost check: a few objects spread over the sets
        objs = [next(o for o in objs if o["set"] == s) for s in SETS][:limit]
    before = len(ledger.read(cache_dir))

    def vision(o):
        out = {}
        for kind in ("classify", "direct"):
            try:
                out[kind] = ask(kind, o, cache, client)
            except Exception as e:      # noqa: BLE001  keep going; the object is reported as failed
                out[kind + "_error"] = f"{type(e).__name__}: {e}"[:200]
        return out

    with ThreadPoolExecutor(workers) as ex:
        vis = list(ex.map(vision, objs))
    spent = ledger.total(cache_dir, since=before)
    print("this run's API spend:", ledger.format_total(spent))
    if limit:
        n = len(objs)
        print(f"cost per object about ${spent['cost_usd'] / n:.5f}; "
              f"full run ({len(items())} objects) about ${spent['cost_usd'] / n * len(items()):.2f}")
        return
    table = Table.build()
    os.makedirs(OUT_DIR, exist_ok=True)
    old = {}                            # estimator answers are deterministic: reuse the first run's
    if os.path.exists(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            old = {(r["set"], r["id"]): r["estimator"] for r in map(json.loads, f) if "estimator" in r}
    with open(RESULTS, "w", encoding="utf-8") as f:
        for o, v in zip(objs, vis):
            rec = {"set": o["set"], "id": o["id"], "true": o["mass"], **v}
            try:
                rec["estimator"] = old.get((o["set"], o["id"])) or estimator_answer(o)
            except Exception as e:      # noqa: BLE001
                rec["estimator_error"] = f"{type(e).__name__}: {e}"[:200]
            if "classify" in v:
                text = f"{v['classify']['category']}, {v['classify']['materials']}"
                rec["classify_text"] = text
                med, lo, hi, idx = table.lookup(embed_texts([text])[0])
                vol = math.prod(o["dims"])
                rec["classify"] = [med * vol, lo * vol, hi * vol]
                rec["neighbours"] = [table.titles[i] for i in idx[:3]]
            if "direct" in v:
                d = v["direct"]
                rec["direct"] = [d["mass_kg"], d["low_kg"], d["high_kg"]]
            f.write(json.dumps(rec) + "\n")
    print("wrote", RESULTS)


# ---- scoring ----------------------------------------------------------------------------
def metrics(preds, trues):
    """preds: [(value, low, high)]; -> dict of the rule's metrics."""
    e = np.array([abs(math.log(p[0] / t)) for p, t in zip(preds, trues)])
    inside = np.mean([p[1] <= t <= p[2] for p, t in zip(preds, trues)])
    return {"n": len(e), "median": float(np.median(e)), "mean": float(e.mean()),
            "within_1.5x": float(np.mean(e <= math.log(1.5))), "within_2x": float(np.mean(e <= math.log(2))),
            "inside_range": float(inside)}


def usable(recs):
    """Records where all three methods gave a positive answer."""
    def ok(r, m):
        v = r.get(m)
        return v is not None and len(v) == 3 and all(x > 0 for x in v) and v[1] <= v[2]
    return [r for r in recs if all(ok(r, m) for m in METHODS)]


def score(path=RESULTS):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    good = usable(recs)
    lines = [f"{len(good)} of {len(recs)} objects have all three answers; "
             f"failed: {[(r['set'], r['id']) for r in recs if r not in good][:20]}", ""]
    lines += ["| set | method | n | median e | mean e | within 1.5x | within 2x | truth in range |",
              "|---|---|---|---|---|---|---|---|"]
    for name, sub in [(s, [r for r in good if r["set"] == s]) for s in SETS] + [("pooled", good)]:
        for m in METHODS:
            if not sub:
                continue
            x = metrics([r[m] for r in sub], [r["true"] for r in sub])
            lines.append(f"| {name} | {m} | {x['n']} | {x['median']:.2f} | {x['mean']:.2f} | "
                         f"{x['within_1.5x']:.0%} | {x['within_2x']:.0%} | {x['inside_range']:.0%} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="cost check on this many objects (one per set)")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.score:
        print(score())
    else:
        run(a.limit)


if __name__ == "__main__":
    main()
