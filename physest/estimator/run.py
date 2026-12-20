"""Train every variant of the mass estimator & print the results tables.

Stage 1 (no images): median-density baselines & a small network on
dimensions + product type. Stage 2 adds the photo embedding (run
`python -m physest.estimator.embed` first; without it only stage 1 is run).

Every method outputs a bell curve over ln(mass). The tables score
  - the best guess (the curve's center, i.e. the median mass) with the four
    ABO-500 metrics, & 
  - the uncertainty, as the share of true masses inside the 68% & 95% bands.

Usage: uv run python -m physest.estimator.run
"""

import argparse
import dataclasses
import json
import time

import numpy as np

from estimates import to_dict
from physest.estimator import metrics
from physest.estimator.baselines import GlobalMedian, TypeMedian
from physest.estimator.data import load_sets, lookalikes
from physest.estimator.embed import cache_path, load_embeddings
from physest.estimator.estimate import object_estimate
from physest.estimator.head import HeadConfig, log_volume, train_head

# Numbers other papers report on ABO-500, for context. NOT like-for-like: see
# the note printed under the tables.
PUBLISHED = {
    "test": [
        ("NeRF2Physics (their Table 1)", 8.730, 0.771, 1.061, 0.552),
        ("Image2mass (same table)", 12.496, 1.792, 0.976, 0.341),
    ],
    "all": [
        ("PUGS (their Table I)", 9.461, 0.661, 0.767, 0.576),
        ("NeRF2Physics as re-run by PUGS", 12.725, 0.736, 1.040, 0.564),
    ],
}
PUBLISHED_NOTE = (
    "Published rows: NeRF2Physics, arXiv 2404.04242, Table 1 (ABO-500 test, 100 objects); "
    "PUGS, arXiv 2502.12231, Table I (all 500 objects). They are zero-shot: no training on "
    "ABO weights, & object size comes from their own 3D reconstruction of ~30 rendered views. "
    "Our rows are trained on ~28k other ABO listings & (except the 'no sizes' row) read the "
    "seller-entered dimensions from the same listing the true weight comes from. "
    "So this is context, not a like-for-like comparison.")

# (label, HeadConfig changes). Stage 2 rows need image embeddings.
STAGE1 = [
    ("MLP: dims", dict(use_dims=True, use_type=False)),
    ("MLP: dims + type", dict(use_dims=True, use_type=True)),
]
STAGE2 = [
    ("MLP: image only, no sizes (predicts mass directly)",
     dict(use_dims=False, use_type=False, use_image=True, target="mass")),
    ("MLP: image -> density (size used only for volume)",
     dict(use_dims=False, use_type=False, use_image=True)),
    ("MLP: image + dims", dict(use_dims=True, use_type=False, use_image=True)),
    ("MLP: image + dims + type", dict(use_dims=True, use_type=True, use_image=True)),
]


def score(mu, sigma, rows):
    """Metrics for predictions (mu, sigma) of ln(mass) on rows."""
    true = np.array([r["weight_kg"] for r in rows])
    out = metrics.point_metrics(np.exp(mu), true)
    out["in 68%"] = metrics.coverage(np.log(true), mu, sigma, 1.0)
    out["in 95%"] = metrics.coverage(np.log(true), mu, sigma, 1.96)
    return out


def mean_scores(per_seed):
    """Average each metric over seeds; also keep the seed-to-seed spread of ALDE."""
    out = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
    out["ALDE spread"] = float(np.std([s["ALDE"] for s in per_seed]))
    return out


def table(title, rows_scores, published=()):
    lines = [f"\n**{title}**\n",
             "| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |",
             "|---|---|---|---|---|---|---|"]
    for name, s in rows_scores:
        lines.append(f"| {name} | {s['ADE']:.2f} | {s['ALDE']:.3f} | {s['APE']:.2f} | "
                     f"{s['MnRE']:.3f} | {100 * s['in 68%']:.0f}% | {100 * s['in 95%']:.0f}% |")
    for name, a, b, c, d in published:
        lines.append(f"| *{name}* | {a:.2f} | {b:.3f} | {c:.2f} | {d:.3f} | n/a | n/a |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="data/abo")
    ap.add_argument("--seeds", type=int, default=3,
                    help="train each network this many times with different random "
                         "starts & average the scores")
    ap.add_argument("--no-images", action="store_true", help="stage 1 only")
    ap.add_argument("--drop-lookalikes", type=float, default=None, metavar="SIMILARITY",
                    help="stricter test: before training, remove every training & validation "
                         "product whose photo is at least this similar (cosine, 0 to 1) to a "
                         "benchmark object's photo, e.g. 0.9. Needs the image embeddings.")
    a = ap.parse_args()

    t0 = time.time()
    sets = load_sets(a.dir)
    train, val, bench = sets["train"], sets["val"], sets["benchmark"]
    embeddings = None if a.no_images else load_embeddings(cache_path(a.dir))
    if embeddings:
        # Score every method on the same objects: drop the few without a photo.
        n_before = [len(train), len(val), len(bench)]
        train, val, bench = ([r for r in s if r["item_id"] in embeddings]
                             for s in (train, val, bench))
        dropped = [b - len(s) for b, s in zip(n_before, (train, val, bench))]
        print(f"rows without an image embedding, dropped: train {dropped[0]}, "
              f"val {dropped[1]}, benchmark {dropped[2]}")
    elif not a.no_images:
        print("no image embeddings found: running stage 1 only "
              "(run `python -m physest.estimator.embed` for stage 2)")

    if a.drop_lookalikes is not None:
        if not embeddings:
            raise SystemExit("--drop-lookalikes needs the image embeddings")
        kept = []
        for name, rows in (("train", train), ("validation", val)):
            near = lookalikes(rows, bench, embeddings, a.drop_lookalikes)
            kept.append([r for r, n in zip(rows, near) if not n])
            print(f"look-alikes of benchmark objects removed from {name}: {sum(near)} of {len(rows)} "
                  f"(photo similarity >= {a.drop_lookalikes})")
        train, val = kept

    test = [r for r in bench if r["abo500_split"] == "test"]
    eval_sets = [
        ("test", f"ABO-500 test split, all {len(test)} objects", test),
        ("test_clean", "ABO-500 test split, only objects whose listed size & weight pass "
         f"the sanity limits ({sum(r['clean'] for r in test)})", [r for r in test if r["clean"]]),
        ("all", f"All {len(bench)} ABO-500 objects", bench),
        ("val", f"Our validation split ({len(val)} products; used to stop training, "
         "so slightly optimistic)", val),
    ]
    print(f"train {len(train)}  validation {len(val)}  benchmark {len(bench)} "
          f"(test {len(test)})  [{time.time() - t0:.0f}s to load]")

    results = {key: [] for key, _, _ in eval_sets}
    # Baselines predict ln(density); adding ln(volume) turns that into ln(mass).
    for base in (GlobalMedian().fit(train), TypeMedian().fit(train)):
        for key, _, rows in eval_sets:
            mu, sigma = base.predict(rows)
            results[key].append((base.name, score(mu + log_volume(rows), sigma, rows)))

    best_head = None
    for label, changes in STAGE1 + (STAGE2 if embeddings else []):
        t1 = time.time()
        heads = [train_head(train, val, HeadConfig(seed=s, **changes), embeddings)
                 for s in range(a.seeds)]
        for key, _, rows in eval_sets:
            per_seed = [score(*h.predict_log_mass(rows), rows) for h in heads]
            results[key].append((label, mean_scores(per_seed)))
        best_head = heads[0]  # the last variant trained is the fullest model
        print(f"trained {label!r}: {a.seeds} seeds, {time.time() - t1:.0f}s, "
              f"epochs {[len(h.history) for h in heads]}")

    for key, title, _ in eval_sets:
        print(table(title, results[key], PUBLISHED.get(key, ())))
    print("\n" + PUBLISHED_NOTE)
    print("\nSeed-to-seed spread (std) of ALDE on the test split: "
          + "; ".join(f"{n}: {s['ALDE spread']:.3f}" for n, s in results["test"]
                      if "ALDE spread" in s))

    # Show what Part A would receive for one test object: the one whose error
    # is the middle of the pack, so the example is typical rather than cherry-picked.
    if best_head.config.target == "density":
        mu, sigma = best_head.predict(test)
        errors = np.abs(mu + log_volume(test) - np.log([r["weight_kg"] for r in test]))
        i = int(np.argsort(errors)[len(test) // 2])
        r = test[i]
        dims = (r["length_m"], r["width_m"], r["height_m"])
        est = object_estimate(r["item_id"], dims, float(mu[i]), float(sigma[i]), label=r["name"],
                              material=r["material"])
        print(f"\nExample output in the shared format, for the test object with the median "
              f"error (true weight {r['weight_kg']:.2f} kg, model's median guess "
              f"{float(np.exp(mu[i] + log_volume([r])[0])):.2f} kg):")
        print(json.dumps(to_dict(est), indent=2))
    print(f"\ntotal {time.time() - t0:.0f}s; settings: {dataclasses.asdict(HeadConfig())}")


if __name__ == "__main__":
    main()
