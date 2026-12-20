"""Train / validation / test sets for the mass estimator, from the ABO table.

Three groups of products, which must never mix:

    train       ~90% of the usable non-benchmark products. The models learn here.
    validation  the other ~10%. Used to pick settings & stop training.
    benchmark   the 500 ABO-500 objects. Never trained on, never used to pick
                settings. Its 100 "test" ids give the headline numbers.

The train / validation choice is made per product from a hash of its item id &
a seed. That makes it reproducible without saving a file: the same product
always lands on the same side, whatever order the rows arrive in & whichever
other products are present.
"""

import hashlib
import math

import numpy as np

from physest.datasets.abo import Limits, build_table, load_abo500, read_listings
from physest.datasets.abo_download import listing_files

# Used only for benchmark objects. A benchmark is scored on every object in it,
# so we can't drop the ones whose listed size or weight looks wrong (16 of the
# 500 fail the normal limits). They are kept & flagged clean=False instead.
NO_LIMITS = Limits(min_kg=0.0, max_kg=math.inf, min_m=0.0, max_m=math.inf,
                   min_density=0.0, max_density=math.inf)


def in_validation(item_id, val_fraction=0.1, seed=0):
    """True if this product belongs to the validation set."""
    digest = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
    # First 8 bytes as a number in [0, 1): effectively a fixed random draw per id.
    return int.from_bytes(digest[:8], "big") / 2**64 < val_fraction


def split_train_val(rows, val_fraction=0.1, seed=0):
    """Split non-benchmark rows into (train, validation). Benchmark rows are
    refused outright, so they can't slip into training through this door."""
    if any(r["abo500_split"] for r in rows):
        raise ValueError("benchmark (ABO-500) rows passed to split_train_val; "
                         "filter them out with training_rows() first")
    train = [r for r in rows if not in_validation(r["item_id"], val_fraction, seed)]
    val = [r for r in rows if in_validation(r["item_id"], val_fraction, seed)]
    return train, val


def load_sets(abo_dir="data/abo", val_fraction=0.1, seed=0):
    """Read the ABO listings & return {"train", "val", "benchmark"} row lists.

    Benchmark rows carry abo500_split ("train" / "val" / "test": the
    benchmark's own names, all off limits to us) & clean (True if the row
    passes the normal sanity limits).
    """
    files = listing_files(abo_dir)
    if not files:
        raise SystemExit(f"no listing files under {abo_dir}; run "
                         "`uv run python -m physest.datasets.abo_download` first")
    abo500 = load_abo500()
    bench_listings = []

    def tap(listings):
        # Pass every listing through to build_table, keeping a copy of the
        # benchmark ones so they can be parsed again without limits.
        for d in listings:
            if d.get("item_id") in abo500:
                bench_listings.append(d)
            yield d

    rows, _ = build_table(tap(read_listings(files)), abo500)
    pool = [r for r in rows if not r["abo500_split"]]
    clean = {r["item_id"]: r for r in rows if r["abo500_split"]}
    loose, _ = build_table(bench_listings, abo500, NO_LIMITS)
    benchmark = []
    for r in loose:
        r = dict(clean.get(r["item_id"], r))
        r["clean"] = r["item_id"] in clean
        benchmark.append(r)
    train, val = split_train_val(pool, val_fraction, seed)
    return {"train": train, "val": val, "benchmark": benchmark}


def lookalikes(rows, benchmark, embeddings, threshold):
    """Which rows look almost the same as some benchmark object?

    ABO lists many variants of one product (other colours, sizes, marketplaces)
    under different item ids, often with the same photo & the same weight.
    Excluding the 500 benchmark ids therefore does not stop a near-copy of a
    benchmark object from sitting in the training data, where a model can
    simply memorise its weight. This finds those near-copies by comparing photo
    embeddings: cosine similarity is 1 for identical photos & falls towards 0
    for unrelated ones.

    Returns a list of booleans, one per row: True if the row's photo is at
    least `threshold` similar to any benchmark object's photo.
    """
    if not rows or not benchmark:
        return [False] * len(rows)

    def unit(some_rows):
        e = np.stack([embeddings[r["item_id"]] for r in some_rows]).astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    closest = (unit(rows) @ unit(benchmark).T).max(axis=1)
    return (closest >= threshold).tolist()
