"""B20: does training on image2mass fix the estimator outside the ABO catalogue?

B17 found the estimator fails on everyday objects because it cannot tell a
dense thing from a light one: ABO's photos & seller-entered weights do not
teach it density. image2mass (docs/image2mass.md) is 150,000 filtered Amazon
listings of small objects. This script trains the same small head on it &
measures what changes, on objects no head has seen.

Three "bundles" are compared. A bundle is what predict.py loads: a head that
is given the size, a head that is not, & the familiarity check built from
that bundle's own training photos.
    ABO            the bundle saved by run_v2 --save (B15 / B17), loaded as is
    image2mass     trained here on image2mass only
    ABO+image2mass trained here on both

TERMS: the image2mass bundles are trained on data that is licensed for
non-commercial research only. They are written to git-ignored checkpoint
folders, must never be committed or uploaded, & carry the same restriction.

What is printed:
  1. look-alike counts between image2mass & every test set (embeddings);
  2. each bundle on held-out tests: Physics 101, VisPhysQuant, HILO, the
     image2mass household set, image2mass's own test folder & ABO-500, with
     & without the size, with & without the familiarity check, next to
     yardsticks that need the answers (a constant mass; a constant density);
  3. the "foam or steel" check: does predicted density follow true density?
  4. a SEPARATE experiment (never mixed into 2): fitting a small density
     correction on a pool of bare objects, tested with one whole dataset
     left out at a time & by object.

Usage (after embed_image2mass, & the HILO / household fetches):
    uv run python -m physest.estimator.run_image2mass
"""

import argparse
import math
import os
import time

import numpy as np

from physest.datasets import hilo, image2mass, image2mass_household, phys101, visphysquant
from physest.estimator import crops, diagnose, metrics
from physest.estimator.calibration import fit_scale
from physest.estimator.data import load_sets
from physest.estimator.embed import cache_path, load_embeddings
from physest.estimator.external import constant_guess, cube_dims, fetch_phys101_photos, fetch_visphysquant_frames, score
from physest.estimator.familiarity import Familiarity
from physest.estimator.families import build_families, split_by_family
from physest.estimator.head import HeadConfig, train_head
from physest.estimator.predict import ABO_DIR, COMBINED_DIR, FAMILIARITY, HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, Predictor

LOOKALIKE = 0.9          # photo similarity at or above which two photos count as look-alikes
WITH_SIZE = dict(use_dims=True, use_type=False, use_image=True)                    # as run_v2's "image + dims"
WITHOUT_SIZE = dict(use_dims=False, use_type=False, use_image=True, target="mass")  # as "image only"
I2M_DIR = "checkpoints/physest_estimator_image2mass"
BOTH_DIR = COMBINED_DIR   # the bundle predict() loads by default
RESTRICTION = "trained on image2mass: non-commercial research use only; never commit or upload"


# ---- rows --------------------------------------------------------------------------
def as_rows(records):
    """image2mass's clean table in the shape the estimator's code expects
    (the ABO row fields it reads, with blanks where image2mass has nothing)."""
    return [{**r, "product_type": "", "name": "", "main_image_id": "", "abo500_split": ""}
            for r in records]


def object_rows(records, dataset, category=lambda r: ""):
    """AnswerKey records that carry real sizes (HILO, household) -> rows."""
    rows = []
    for r in records:
        v = r.values
        rows.append({"item_id": r.object_id, "product_type": "", "weight_kg": v["mass"],
                     "length_m": v["size_x_m"], "width_m": v["size_y_m"], "height_m": v["size_z_m"],
                     "density_kg_m3": v["density_kg_m3"], "category": category(r),
                     "dataset": dataset, "has_size": True})
    return rows


def per_photo_rows(rows, records):
    """One row per PHOTO for a set with several photos per object (the
    household set): the object's row repeated under each photo's id."""
    by_id = {r["item_id"]: r for r in rows}
    out, paths = [], {}
    for rec in records:
        for rel in rec.files["images"]:
            pid = os.path.splitext(os.path.basename(rel))[0]
            out.append({**by_id[rec.object_id], "item_id": pid, "object": rec.object_id})
            paths[pid] = rel
    return out, paths


def stack(rows, embeddings):
    e = np.stack([embeddings[r["item_id"]] for r in rows]).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def nearest(rows, reference_rows, embeddings, block=1000):
    """For each row, its photo's highest cosine similarity to any reference photo."""
    a, b = stack(rows, embeddings), stack(reference_rows, embeddings)
    return np.concatenate([(a[i:i + block] @ b.T).max(axis=1) for i in range(0, len(a), block)])


# ---- scoring ----------------------------------------------------------------------------
def log_volume(rows):
    return np.log([r["length_m"] * r["width_m"] * r["height_m"] for r in rows])


def predict_rows(bundle, rows, embeddings, with_size, checked):
    """(mu, sigma, weight) of ln(mass). checked=False: the head's own output.
    checked=True: after the familiarity check, i.e. what predict() returns."""
    if checked:
        mu, sigma, _, w = bundle.predict_rows(rows, embeddings, with_size)
        return mu, sigma, w
    if with_size:
        mu, sigma = bundle.heads[HEAD_WITH_SIZE].predict_log_mass(rows, embeddings)
    else:
        mu, sigma = bundle.heads[HEAD_WITHOUT_SIZE].predict(rows, embeddings)
    return mu, sigma, np.ones(len(rows))


def constant_density(rows):
    """Yardstick for the with-size path: one density for every object, namely
    this set's own median (so it needs the answers), times each object's box.
    A head that is given the size & cannot beat this has learned nothing about
    which objects are dense."""
    true = np.array([r["weight_kg"] for r in rows])
    log_density = np.log(true) - log_volume(rows)
    mu = np.median(log_density) + log_volume(rows)
    return score(mu, np.full(len(rows), log_density.std()), true)


def density_agreement(bundle, rows, embeddings):
    """The foam-or-steel number: correlation between the with-size head's
    predicted ln(density) & the true one, & the slope of predicted on true
    (1 = follows the truth fully, 0 = says the same density for everything)."""
    mu, _, _ = predict_rows(bundle, rows, embeddings, True, False)
    true = np.log([r["weight_kg"] for r in rows]) - log_volume(rows)
    pred = mu - log_volume(rows)
    return float(np.corrcoef(pred, true)[0, 1]), diagnose.slope(true, pred)


def evaluate_set(bundles, rows, embeddings, has_size):
    """[(row label, scores)] for one test set: yardsticks, then every bundle
    with & without the size, before & after the familiarity check."""
    true = [r["weight_kg"] for r in rows]
    out = [("yardstick: constant mass, this set's median (needs the answers)", constant_guess(true))]
    if has_size:
        out.append(("yardstick: constant density x the box (needs the answers)", constant_density(rows)))
    for name, bundle in bundles.items():
        for with_size in ([False, True] if has_size else [False]):
            for checked in (False, True):
                mu, sigma, w = predict_rows(bundle, rows, embeddings, with_size, checked)
                s = score(mu, sigma, true)
                if checked:
                    s["declined"], s["widened"] = float(np.mean(w == 0)), float(np.mean((w > 0) & (w < 1)))
                out.append((f"{name}, {'photo + size' if with_size else 'photo only'}"
                            f"{', familiarity check' if checked else ''}", s))
    return out


def print_set(title, results):
    print(f"\n**{title}**\n")
    print("| method | ADE (kg) | ALDE | MnRE | in 68% band | in 95% band | mean log error | correlation "
          "| declined / widened |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, s in results:
        check = f"{100 * s['declined']:.0f}% / {100 * s['widened']:.0f}%" if "declined" in s else ""
        print(f"| {name} | {s['ADE']:.3f} | {s['ALDE']:.3f} | {s['MnRE']:.3f} | {100 * s['in 68%']:.0f}% | "
              f"{100 * s['in 95%']:.0f}% | {s['bias']:+.2f} | {s['corr']:.2f} | {check} |")


# ---- training a bundle ---------------------------------------------------------------------
def train_bundle(folder, train, val, embeddings, densest, trained_on, log=print):
    """Train the two heads, calibrate them on val, build the familiarity
    check from the same training photos & save all three into folder."""
    for name, changes in ((HEAD_WITH_SIZE, WITH_SIZE), (HEAD_WITHOUT_SIZE, WITHOUT_SIZE)):
        t0 = time.time()
        head = train_head(train, val, HeadConfig(seed=0, **changes), embeddings)
        mu, sigma = head.predict_log_mass(val)
        true = np.log([r["weight_kg"] for r in val])
        head.sigma_scale = fit_scale(true, mu, sigma)
        alde = metrics.alde(np.exp(mu), np.exp(true))
        head.save(os.path.join(folder, name), info={
            "trained_on": trained_on, "validation": f"{len(val)} family-held-out products",
            "encoder": "google/siglip2-base-patch16-224", "validation_ALDE": alde,
            "restriction": RESTRICTION})
        log(f"  {folder} / {name}: validation ALDE {alde:.3f}, sigma scale {head.sigma_scale:.2f} "
            f"[{time.time() - t0:.0f}s]")
    fam = Familiarity.build(train, val, embeddings, densest)
    fam.info["restriction"] = RESTRICTION
    fam.save(os.path.join(folder, FAMILIARITY))
    low, high = (math.exp(fam.density_prior[0] + s * 1.96 * fam.density_prior[1]) for s in (-1, 1))
    log(f"  {folder} / familiarity: decline below {fam.low:.3f}, full trust from {fam.high:.3f}; "
        f"density prior {low:.0f} to {high:.0f} kg/m^3")


# ---- the separate fitting experiment ----------------------------------------------------------
def leave_one_dataset_out(pool, methods):
    """{dataset: [(method, scores)]}: each method fitted on the other
    datasets' objects & scored on this one."""
    names = sorted({r["dataset"] for r in pool})
    return {d: diagnose.transfer([r for r in pool if r["dataset"] != d],
                                 [r for r in pool if r["dataset"] == d], methods) for d in names}


def main():
    from physest.materials import default_table
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--abo", default="data/abo")
    ap.add_argument("--image2mass", default=image2mass.DEFAULT_DIR)
    ap.add_argument("--retrain", action="store_true", help="train the image2mass bundles even if saved")
    ap.add_argument("--out-image2mass", default=I2M_DIR, help="where the image2mass-only bundle is saved")
    ap.add_argument("--out-both", default=BOTH_DIR, help="where the ABO + image2mass bundle is saved")
    ap.add_argument("--drop-abo500-copies", action="store_true",
                    help="B32: also remove every training & validation product that is a near-copy of any "
                         "ABO-500 object (photo similarity >= 0.9 or the same title); trains & saves only the "
                         "ABO + image2mass bundle, then stops")
    a = ap.parse_args()
    t0 = time.time()
    densest = default_table().density_range()[1]

    # ---- training data
    sets = load_sets(a.abo)
    embeddings = load_embeddings(cache_path(a.abo))
    abo_pool = [r for r in sets["train"] + sets["val"] if r["item_id"] in embeddings]
    bench = [r for r in sets["benchmark"] if r["item_id"] in embeddings]
    abo_family = build_families(abo_pool + bench, embeddings)
    abo_train, abo_val = split_by_family(abo_pool, abo_family)

    i2m_embeddings = load_embeddings(cache_path(a.image2mass))
    if not i2m_embeddings:
        raise SystemExit("no image2mass embeddings; run physest.estimator.embed_image2mass first")
    i2m = [r for r in as_rows(image2mass.read_csv(os.path.join(a.image2mass, image2mass.CLEAN_CSV)))
           if r["item_id"] in i2m_embeddings]
    embeddings.update(i2m_embeddings)
    del i2m_embeddings
    i2m_test = [r for r in i2m if r["split"] == "test"]
    i2m_pool = [r for r in i2m if r["split"] != "test"]
    print(f"ABO: train {len(abo_train)}, validation {len(abo_val)}, ABO-500 {len(bench)}. "
          f"image2mass: {len(i2m_pool)} in its train & val folders, {len(i2m_test)} in its test folder "
          f"[{time.time() - t0:.0f}s]")

    # ---- test sets (rows + embeddings), each one photo per object unless said
    encoder = [None]
    tests = {}   # name -> (rows, embeddings, has_size)

    def add(name, rows, emb, has_size):
        rows = [r for r in rows if r["item_id"] in emb]
        tests[name] = (rows, emb, has_size)

    phys101.fetch_labels()
    for variant in ("full", "object"):
        emb = crops.embed_variant(fetch_phys101_photos(), phys101.DEFAULT_DIR, variant, encoder)
        add(f"Physics 101, {variant} photo", diagnose.external_rows("phys101"), emb, True)
    visphysquant.fetch_labels()
    frames, _ = fetch_visphysquant_frames()
    for variant in ("full", "centre60"):
        emb = crops.embed_variant(frames, visphysquant.DEFAULT_DIR, variant, encoder)
        add(f"VisPhysQuant, {variant} photo", diagnose.external_rows("visphysquant"), emb, False)

    hilo_records = hilo.load()
    hilo_rows = object_rows(hilo_records, "hilo", lambda r: r.info["class"])
    for row, rec in zip(hilo_rows, hilo_records):
        row["multipack"], row["ycb_lookalike"] = rec.info["multipack"] == "True", rec.info["ycb_lookalike"] == "True"
    views = hilo.fetch_views()
    hilo_emb = crops.embed_variant(views, hilo.DEFAULT_DIR, "full", encoder)
    add("HILO, all objects", hilo_rows, hilo_emb, True)
    add("HILO, without the multi-pack rows", [r for r in hilo_rows if not r["multipack"]], hilo_emb, True)

    hh_records = image2mass_household.load()
    hh_rows = object_rows(hh_records, "household")
    hh_photo_rows, hh_paths = per_photo_rows(hh_rows, hh_records)
    hh_paths = {k: os.path.join(image2mass_household.DEFAULT_DIR, v) for k, v in hh_paths.items()}
    hh_emb = crops.embed_variant(hh_paths, image2mass_household.DEFAULT_DIR, "full", encoder)
    add("image2mass household set, every photo", hh_photo_rows, hh_emb, True)
    add("image2mass test folder", i2m_test, embeddings, True)
    add("ABO-500 test split", [r for r in bench if r["abo500_split"] == "test"], embeddings, True)
    for name, (rows, _, _) in tests.items():
        print(f"test set: {name}: {len(rows)} rows")

    # ---- 1. look-alikes between image2mass's training photos & every test set
    print("\n**Look-alikes: image2mass training photos against each test set**\n")
    print("| test set | photos | nearest image2mass photo: median similarity | test photos with one at >= 0.95 "
          f"| at >= {LOOKALIKE} | image2mass photos removed from training |")
    print("|---|---|---|---|---|---|")
    drop = set()
    ref = stack(i2m_pool, embeddings)
    # ABO rows are listed for information only: nothing is removed for them,
    # so ABO-500 keeps B15's "standard" protocol (look-alikes left in).
    compared = {**tests, "ABO-500, all 500 (for information)": (bench, embeddings, True),
                "ABO training & validation products (for information)": (abo_pool, embeddings, True)}
    for name, (rows, emb, _) in compared.items():
        q = stack(rows, emb)
        best, close = np.zeros(len(q)), set()
        for i in range(0, len(ref), 20000):
            sims = q @ ref[i:i + 20000].T
            best = np.maximum(best, sims.max(axis=1))
            if not name.startswith("ABO"):
                close.update(i2m_pool[i + int(j)]["item_id"] for j in np.nonzero((sims >= LOOKALIKE).any(axis=0))[0])
        drop |= close
        print(f"| {name} | {len(q)} | {np.median(best):.3f} | {int((best >= 0.95).sum())} | "
              f"{int((best >= LOOKALIKE).sum())} | {len(close)} |")
    del ref
    i2m_pool = [r for r in i2m_pool if r["item_id"] not in drop]
    print(f"\nRemoved {len(drop)} image2mass photos that look like a test photo (similarity >= {LOOKALIKE}); "
          f"{len(i2m_pool)} remain.")

    # ---- training
    if a.retrain or not os.path.exists(os.path.join(a.out_both, FAMILIARITY + ".json")):
        t1 = time.time()
        i2m_family = build_families(i2m_pool, embeddings, block=1000)
        i2m_train, i2m_val = split_by_family(i2m_pool, i2m_family)
        if a.drop_abo500_copies:
            from physest.estimator import b32
            abo_train, abo_val, i2m_train, i2m_val = b32.drop_all(abo_train, abo_val, i2m_train, i2m_val,
                                                                 bench, embeddings)
        print(f"image2mass families (photo similarity >= 0.95): {len(set(i2m_family.values()))} for "
              f"{len(i2m_pool)} products; train {len(i2m_train)}, validation {len(i2m_val)} "
              f"[{time.time() - t1:.0f}s]")
        if not a.drop_abo500_copies:
            train_bundle(a.out_image2mass, i2m_train, i2m_val, embeddings, densest,
                         f"{len(i2m_train)} image2mass products (family-split, seed 0)")
        train_bundle(a.out_both, abo_train + i2m_train, abo_val + i2m_val, embeddings, densest,
                     f"{len(abo_train)} ABO + {len(i2m_train)} image2mass products (family-split, seed 0)"
                     + (", every ABO-500 near-copy removed" if a.drop_abo500_copies else ""))
        if a.drop_abo500_copies:
            print(f"saved {a.out_both} [{time.time() - t0:.0f}s in total]")
            return
    bundles = {"ABO (B15/B17)": Predictor(ABO_DIR), "image2mass": Predictor(a.out_image2mass),
               "ABO + image2mass": Predictor(a.out_both)}

    # ---- 2. the held-out tables
    for name, (rows, emb, has_size) in tests.items():
        print_set(f"{name} ({len(rows)})", evaluate_set(bundles, rows, emb, has_size))

    # The paper's own protocol on the household set scores every photo; people
    # guessed once per object. Their median guess, scored per object:
    guesses = np.array([[float(x) for x in r.info["human_guesses_kg"].split()] for r in hh_records])
    true = np.array([r.values["mass"] for r in hh_records])
    human = np.log(np.median(guesses, axis=1))
    print(f"\nHousehold set, people (from the authors' sheet, 56 objects, given photo & size): "
          f"median of four guesses ALDE {np.mean(np.abs(human - np.log(true))):.3f}; "
          f"single people {', '.join(f'{np.mean(np.abs(np.log(g) - np.log(true))):.3f}' for g in guesses.T)}. "
          "Paper, Table 1: their best single-photo model 0.465, 'human median' 0.459, 'human ensemble' 0.323.")

    # ---- 3. foam or steel?
    print("\n**Does predicted density follow true density? (with-size head, before the familiarity check)**\n")
    print("| test set | " + " | ".join(f"{b}: correlation / slope" for b in bundles) + " |")
    print("|---|" + "---|" * len(bundles))
    for name, (rows, emb, has_size) in tests.items():
        if has_size:
            cells = [density_agreement(b, rows, emb) for b in bundles.values()]
            print(f"| {name} | " + " | ".join(f"{c:.2f} / {s:.2f}" for c, s in cells) + " |")
    rows, emb, _ = tests["Physics 101, object photo"]
    print("\n**Physics 101 by material: true & predicted median density (kg/m^3)**\n")
    print("| material | objects | true | " + " | ".join(bundles) + " |")
    print("|---|---|---|" + "---|" * len(bundles))
    pred = {b: predict_rows(bundle, rows, emb, True, False)[0] - log_volume(rows) for b, bundle in bundles.items()}
    for cat in sorted({r["category"] for r in rows}, key=lambda c: np.median([r["density_kg_m3"] for r in rows if r["category"] == c])):
        m = np.array([r["category"] == cat for r in rows])
        print(f"| {phys101.MATERIALS.get(cat, cat)} | {int(m.sum())} | "
              f"{np.median([r['density_kg_m3'] for r in rows if r['category'] == cat]):.0f} | "
              + " | ".join(f"{np.exp(np.median(pred[b][m])):.0f}" for b in bundles) + " |")

    # ---- 4. SEPARATE experiment: fit a correction on a pool of bare objects
    pool_emb, pool = {}, []
    for dataset, rows, emb in (
            ("hilo", [r for r in hilo_rows if not r["ycb_lookalike"] and not r["multipack"]], hilo_emb),
            ("household", [r for r in hh_photo_rows if r["item_id"].endswith("_1")], hh_emb),
            ("phys101", [dict(r, dataset="phys101") for r in tests["Physics 101, object photo"][0]],
             tests["Physics 101, object photo"][1])):
        for r in rows:
            if r["item_id"] not in emb:     # 16 HILO objects appear in no scene photo
                continue
            key = f"{dataset}:{r['item_id']}"
            pool.append({**r, "item_id": key, "dataset": dataset, "category": f"{dataset}:{r.get('category', '')}"})
            pool_emb[key] = emb[r["item_id"]]
    print(f"\n**Separate experiment: a density correction fitted on bare objects.** Pool: "
          + ", ".join(f"{d} {sum(r['dataset'] == d for r in pool)}" for d in ("hilo", "household", "phys101"))
          + " (HILO without YCB look-alikes & multi-pack rows; one photo per household object; "
            "Physics 101 with a cube of its measured volume as the box).")
    head = bundles["ABO + image2mass"].heads[HEAD_WITH_SIZE]
    methods = [(n.replace("ABO head", "ABO + image2mass head"), m)
               for n, m in diagnose.adapt_methods(pool, pool_emb, head, use_volume=True)
               if "per-category" not in n]
    for dataset, results in leave_one_dataset_out(pool, methods).items():
        diagnose.table(f"Fitted on the other two datasets, tested on {dataset} "
                       f"({sum(r['dataset'] == dataset for r in pool)} objects)", "method", results)
    diagnose.table(f"Pooled, 5 folds by object ({len(pool)} objects; each object predicted by a model "
                   "that never saw it, but did see others from its dataset)", "method",
                   diagnose.cross_validate(pool, methods, diagnose.fold_ids(pool)))
    print(f"\n[{time.time() - t0:.0f}s in total]")


if __name__ == "__main__":
    main()
