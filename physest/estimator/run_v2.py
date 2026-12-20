"""Estimator, second version: family-split training, calibrated uncertainty.

What changed since run.py (B7):
  - Products are grouped into families (families.py) & the train / validation
    split keeps each family on one side, so validation is made of products the
    model has not seen a copy of.
  - Every method is scored under three training sets, side by side:
        standard          all non-benchmark training data (comparable to B7 &
                          to published numbers, but copies of benchmark
                          objects are in training)
        families removed  minus every family that contains a benchmark object
        look-alikes 0.9   minus every product whose photo is >= 0.9 similar to
                          a benchmark object's (the B7 stricter test)
  - The uncertainty is checked before & after a one-number correction fitted
    on the family-held-out validation set (calibration.py).
  - With --save, the heads used by predict.py are written to disk.

Usage:
    uv run python -m physest.estimator.run_v2
    uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator
"""

import argparse
import math
import os
import time

import numpy as np

from physest.estimator import metrics
from physest.estimator.baselines import TypeMedian
from physest.estimator.calibration import fit_coverage_scale, fit_scale, z_scores
from physest.estimator.data import load_sets, lookalikes
from physest.estimator.embed import cache_path, load_embeddings
from physest.estimator.familiarity import Familiarity
from physest.estimator.families import (PHOTO_SIMILARITY, STEM_WORDS, build_families,
                                        drop_families_of, family_stats, placeholder_rows,
                                        split_by_family)
from physest.estimator.head import HeadConfig, log_volume, train_head
from physest.estimator.predict import FAMILIARITY, HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE

LOOKALIKE_SIMILARITY = 0.9
PROTOCOLS = ["standard", "families removed", "look-alikes 0.9"]
METHODS = [
    ("per-type median density", None),
    ("MLP: dims + type", dict(use_dims=True, use_type=True)),
    ("MLP: image only, no sizes", dict(use_dims=False, use_type=False, use_image=True, target="mass")),
    ("MLP: image + dims", dict(use_dims=True, use_type=False, use_image=True)),
    ("MLP: image + dims + type", dict(use_dims=True, use_type=True, use_image=True)),
]
# Which method becomes which saved head (see predict.py).
SAVED = {"MLP: image + dims": HEAD_WITH_SIZE, "MLP: image only, no sizes": HEAD_WITHOUT_SIZE}


def log_mass(rows):
    return np.log([r["weight_kg"] for r in rows])


def nearest_similarity(rows, reference, embeddings, block=2000):
    """For each row, the cosine similarity of its photo to the most similar
    photo among `reference`."""
    def unit(some):
        e = np.stack([embeddings[r["item_id"]] for r in some]).astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True)
    a, b = unit(rows), unit(reference)
    return np.concatenate([(a[i:i + block] @ b.T).max(axis=1) for i in range(0, len(a), block)])


def evaluate(predict, val, eval_sets):
    """Score one fitted model. predict(rows) -> (mu, sigma) of ln(mass).

    The calibration scale is fitted on `val` only, then applied everywhere.
    Returns ({set name: scores}, scale).
    """
    mu_v, sigma_v = predict(val)
    scale = fit_scale(log_mass(val), mu_v, sigma_v)
    out = {}
    for name, rows in eval_sets.items():
        mu, sigma = predict(rows)
        true = log_mass(rows)
        s = metrics.point_metrics(np.exp(mu), np.exp(true))
        s["raw 68"] = metrics.coverage(true, mu, sigma)
        s["raw 95"] = metrics.coverage(true, mu, sigma, 1.96)
        s["cal 68"] = metrics.coverage(true, mu, sigma * scale)
        s["cal 95"] = metrics.coverage(true, mu, sigma * scale, 1.96)
        out[name] = s
    return out, scale


def average(per_seed):
    return {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}


def print_table(title, results, set_name):
    print(f"\n**{title}**\n")
    print("| method | training data | ADE (kg) | ALDE | APE | MnRE | in 68% / 95% band, as trained "
          "| sigma scale | in 68% / 95% band, calibrated |")
    print("|---|---|---|---|---|---|---|---|---|")
    for method, _ in METHODS:
        for i, proto in enumerate(PROTOCOLS):
            s, scale = results[proto][method]
            s = s[set_name]
            print(f"| {method if i == 0 else ''} | {proto} | {s['ADE']:.2f} | {s['ALDE']:.3f} | "
                  f"{s['APE']:.2f} | {s['MnRE']:.3f} | {100 * s['raw 68']:.0f}% / {100 * s['raw 95']:.0f}% "
                  f"| {scale:.2f} | {100 * s['cal 68']:.0f}% / {100 * s['cal 95']:.0f}% |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="data/abo")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--save", metavar="FOLDER",
                    help="write the heads predict.py uses (standard training data, seed 0, "
                         "calibrated) into this folder, e.g. checkpoints/physest_estimator")
    ap.add_argument("--drop-placeholders", action="store_true",
                    help="leave listings whose photo is a logo or 'image coming soon' card out "
                         "of training & validation (B17; the B15 tables were made without this)")
    a = ap.parse_args()

    t0 = time.time()
    sets = load_sets(a.dir)
    embeddings = load_embeddings(cache_path(a.dir))
    if not embeddings:
        raise SystemExit("no image embeddings; run `uv run python -m physest.estimator.embed` first")
    pool = [r for r in sets["train"] + sets["val"] if r["item_id"] in embeddings]
    bench = [r for r in sets["benchmark"] if r["item_id"] in embeddings]
    test = [r for r in bench if r["abo500_split"] == "test"]

    family_of = build_families(pool + bench, embeddings)
    stats = family_stats(family_of)
    print(f"families: {stats['products']} products -> {stats['families']} families "
          f"({stats['singletons']} of one product; largest {stats['largest']}; "
          f"{stats['in_families_of_50_plus']} products sit in families of 50 or more). "
          f"Rule: same main photo, or photo similarity >= {PHOTO_SIMILARITY}, or same first "
          f"{STEM_WORDS} title words; linked transitively.")
    if a.drop_placeholders:
        flags = placeholder_rows(pool + bench, embeddings)
        placeholder_ids = {r["item_id"] for r, p in zip(pool + bench, flags) if p}
        before = len(pool)
        pool = [r for r in pool if r["item_id"] not in placeholder_ids]
        print(f"dropped {before - len(pool)} training & validation listings with a placeholder photo")
    train, val = split_by_family(pool, family_of)

    def without_lookalikes(rows):
        near = lookalikes(rows, bench, embeddings, LOOKALIKE_SIMILARITY)
        return [r for r, n in zip(rows, near) if not n]

    # The same removal is applied to validation, so early stopping & the
    # calibration scale are also decided on products unlike the benchmark.
    data = {
        "standard": (train, val),
        "families removed": (drop_families_of(train, bench, family_of),
                             drop_families_of(val, bench, family_of)),
        "look-alikes 0.9": (without_lookalikes(train), without_lookalikes(val)),
    }
    for proto, (tr, va) in data.items():
        print(f"{proto}: train {len(tr)}, validation {len(va)}")
    print(f"benchmark {len(bench)} (test {len(test)})  [{time.time() - t0:.0f}s to load & group]")

    results = {p: {} for p in PROTOCOLS}
    cov_scales = {p: {} for p in PROTOCOLS}
    saved_heads = {}
    for proto, (tr, va) in data.items():
        eval_sets = {"test": test, "all": bench, "val": va}
        for method, changes in METHODS:
            t1 = time.time()
            if changes is None:
                base = TypeMedian().fit(tr)

                def predict(rows, base=base):
                    mu, sigma = base.predict(rows)
                    return mu + log_volume(rows), sigma
                predictors = [predict]
            else:
                heads = [train_head(tr, va, HeadConfig(seed=s, **changes), embeddings)
                         for s in range(a.seeds)]
                predictors = [h.predict_log_mass for h in heads]
                if proto == "standard" and method in SAVED:
                    saved_heads[method] = heads[0]
            scored = [evaluate(p, va, eval_sets) for p in predictors]
            results[proto][method] = (
                {name: average([s[0][name] for s in scored]) for name in eval_sets},
                float(np.mean([s[1] for s in scored])))
            mu_v, sigma_v = predictors[0](va)
            cov_scales[proto][method] = fit_coverage_scale(log_mass(va), mu_v, sigma_v)
            print(f"  {proto} / {method}: {time.time() - t1:.0f}s")

    print_table(f"ABO-500 test split ({len(test)} objects)", results, "test")
    print_table(f"All {len(bench)} ABO-500 objects", results, "all")
    print_table("Family-held-out validation (products with no relative in training; sizes above)",
                results, "val")
    print("\nsigma scale = the factor that gives the errors unit spread on validation "
          "(above 1: the model was overconfident). For comparison, the factor that puts exactly "
          "68% of validation truths in the band: "
          + "; ".join(f"{m} {cov_scales['standard'][m]:.2f} / {cov_scales['families removed'][m]:.2f} / "
                      f"{cov_scales['look-alikes 0.9'][m]:.2f}" for m, _ in METHODS)
          + " (standard / families removed / look-alikes 0.9).")

    # Quick check: does error grow as the nearest training photo gets less similar?
    head = saved_heads["MLP: image + dims"]
    mu, sigma = head.predict_log_mass(val)
    distance = 1 - nearest_similarity(val, train, embeddings)
    err, z = np.abs(log_mass(val) - mu), z_scores(log_mass(val), mu, sigma)
    edges = np.quantile(distance, [0, 0.25, 0.5, 0.75, 1])
    print("\nDistance check (image + dims, standard, seed 0, validation split into quarters by "
          "distance = 1 - similarity to the nearest training photo):")
    print("| quarter | distance up to | mean abs log error | mean sigma | spread of z (1 = honest) |")
    print("|---|---|---|---|---|")
    for k in range(4):
        m = (distance >= edges[k]) & (distance <= edges[k + 1])
        print(f"| {k + 1} | {edges[k + 1]:.3f} | {err[m].mean():.3f} | {sigma[m].mean():.3f} | "
              f"{np.sqrt(np.mean(z[m] ** 2)):.2f} |")

    if a.save:
        for method, name in SAVED.items():
            head = saved_heads[method]
            mu_v, sigma_v = head.predict_log_mass(val)
            head.sigma_scale = fit_scale(log_mass(val), mu_v, sigma_v)
            head.save(os.path.join(a.save, name), info={
                "method": method, "trained_on": f"{len(train)} ABO products (family-split, seed 0)",
                "validation": f"{len(val)} family-held-out ABO products",
                "encoder": "google/siglip2-base-patch16-224",
                "validation_ALDE": metrics.alde(np.exp(mu_v), np.exp(log_mass(val)))})
            print(f"saved {os.path.join(a.save, name)}.pt & .json (sigma scale {head.sigma_scale:.2f})")
        # The familiarity check that goes with the saved heads (see familiarity.py).
        from physest.materials import default_table
        fam = Familiarity.build(train, val, embeddings, default_table().density_range()[1])
        fam.save(os.path.join(a.save, FAMILIARITY))
        low, high = (math.exp(fam.density_prior[0] + s * 1.96 * fam.density_prior[1]) for s in (-1, 1))
        print(f"saved {os.path.join(a.save, FAMILIARITY)}.npz & .json: decline below similarity "
              f"{fam.low:.3f}, full trust above {fam.high:.3f}; density prior {low:.0f} to "
              f"{high:.0f} kg/m^3 (95% range)")
        # Does the check cost anything on ABO itself? Same saved heads, with & without it.
        print("\n**Saved heads on ABO, without & with the familiarity check**\n")
        print("| head | objects | share widened or declined | ALDE without | in 68% / 95% band "
              "| ALDE with | in 68% / 95% band |\n|---|---|---|---|---|---|---|")
        for method, name in SAVED.items():
            head = saved_heads[method]
            for label, rows in (("validation", val), ("ABO-500 test", test), ("ABO-500 all", bench)):
                mu, sigma = head.predict_log_mass(rows)
                sims = fam.similarity(np.stack([embeddings[r["item_id"]] for r in rows]))
                volume = log_volume(rows) if name == HEAD_WITH_SIZE else None
                mu2, sigma2, w = fam.adjust(mu, sigma, sims, volume)
                true = log_mass(rows)
                print(f"| {method}, {label} | {len(rows)} | {100 * np.mean(w < 1):.1f}% "
                      f"({100 * np.mean(w == 0):.1f}% declined) | {np.mean(np.abs(mu - true)):.3f} | "
                      f"{100 * metrics.coverage(true, mu, sigma):.0f}% / "
                      f"{100 * metrics.coverage(true, mu, sigma, 1.96):.0f}% | "
                      f"{np.mean(np.abs(mu2 - true)):.3f} | {100 * metrics.coverage(true, mu2, sigma2):.0f}% / "
                      f"{100 * metrics.coverage(true, mu2, sigma2, 1.96):.0f}% |")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
