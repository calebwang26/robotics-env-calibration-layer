"""Embed the image2mass photos with the same frozen encoder as ABO, once.

Same idea as embed.py (read that first): each photo goes through the frozen
SigLIP 2 encoder exactly once & the resulting vectors are cached. The only
difference is where the photos come from: they are read straight out of the
image2mass zip through the restricted reader in physest/datasets/image2mass.py
(never plain unpickling), & handed to the encoder as in-memory bytes, so no
photo is ever written to disk.

TERMS: the embeddings are derived from image2mass photos, so they are covered
by its non-commercial research terms (docs/image2mass.md). They are written
under data/image2mass/ (git-ignored) & must never be committed or uploaded.

About 150,000 photos at roughly 65 per second is about 40 minutes on an Apple
laptop GPU. Progress is saved in parts, so an interrupted run resumes.

Usage:
    uv run python -m physest.estimator.embed_image2mass --zip ~/Downloads/amazon_data.zip
"""

import argparse
import glob
import io
import os
import time
import zipfile

import numpy as np

from physest.datasets import image2mass
from physest.estimator import embed

PART_SIZE = 16384   # photos per saved part: a multiple of the batch size


def part_path(folder, k):
    return os.path.join(folder, "embeddings", "parts", f"part_{k:04d}.npz")


def embed_rows(zip_path, rows, folder, encoder, part_size=PART_SIZE, log=print):
    """Embed every row's photo; returns {item_id: vector}. rows come from the
    clean table (they carry `member`, the record's path inside the zip)."""
    done = {}
    for f in sorted(glob.glob(part_path(folder, 0).replace("0000", "*"))):
        done.update(embed.load_embeddings(f))
    todo = [r for r in rows if r["item_id"] not in done]
    log(f"{len(done)} already embedded, {len(todo)} to do")
    start, k = time.time(), len(glob.glob(part_path(folder, 0).replace("0000", "*")))
    with zipfile.ZipFile(zip_path) as z:
        for i in range(0, len(todo), part_size):
            chunk = todo[i:i + part_size]
            # The encoder opens each "file" with Pillow, which accepts in-memory bytes.
            photos = [io.BytesIO(image2mass.read_record(z.read(r["member"]))["image_data"]) for r in chunk]
            vectors = encoder.encode(photos)
            part = {r["item_id"]: v for r, v in zip(chunk, vectors)}
            embed.save_embeddings(part_path(folder, k), part)
            done.update(part)
            k += 1
            n = i + len(chunk)
            log(f"  {n}/{len(todo)}  {n / (time.time() - start):.0f} photos/s")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--dir", default=image2mass.DEFAULT_DIR)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (for timing)")
    a = ap.parse_args()
    rows = image2mass.read_csv(os.path.join(a.dir, image2mass.CLEAN_CSV))[:a.limit]
    vectors = embed_rows(a.zip, rows, a.dir, embed.Encoder())
    if a.limit is None:
        out = embed.cache_path(a.dir)
        embed.save_embeddings(out, vectors)
        print(f"wrote {out}: {len(vectors)} embeddings")


if __name__ == "__main__":
    main()
