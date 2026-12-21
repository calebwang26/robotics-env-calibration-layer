"""Stage 2: turn each product's main photo into a fixed vector, once.

A pretrained image encoder is a network that has already learned, from a huge
number of photos, to summarise an image as a list of numbers (an "embedding")
in which similar-looking things get similar numbers. We use it frozen: its
weights are never changed. Only the small head (head.py) is trained, on top of
these embeddings. Because the encoder never changes, each photo needs to go
through it exactly once; the results are cached on disk & reused.

Encoder: SigLIP 2 base, patch 16, 224 px (google/siglip2-base-patch16-224,
Apache 2.0). It was trained to match images with text descriptions, so its
embeddings carry what a thing is & what it looks like it is made of, which is
what density depends on. The "base" size runs comfortably on a laptop GPU.
Only its vision half is loaded.

Images: the 256-px copies from ABO (CC BY 4.0). Only the main photo of each
product we actually use is fetched (about 32k files, ~0.3 GB), one by one from
ABO's public bucket, instead of the 3.25 GB archive of all 398k images.

Everything is written under data/abo/ (git-ignored):
    images/metadata/images.csv.gz   ABO's image id -> file path table
    images/small/<xx>/<name>.jpg    the photos
    embeddings/<model>.npz          item ids & one embedding row per product

Usage:
    uv run python -m physest.estimator.embed --time-only   # fetch 500, time them, stop
    uv run python -m physest.estimator.embed               # everything
"""

import argparse
import concurrent.futures
import csv
import gzip
import os
import time
import urllib.request

import numpy as np

BASE_URL = "https://amazon-berkeley-objects.s3.amazonaws.com"
MODEL_NAME = "google/siglip2-base-patch16-224"
_HEADERS = {"User-Agent": "python-urllib"}


# ---- images -----------------------------------------------------------------
def load_image_index(abo_dir):
    """{image_id: relative path} from ABO's images.csv.gz (downloaded if absent)."""
    path = os.path.join(abo_dir, "images", "metadata", "images.csv.gz")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _download(f"{BASE_URL}/images/metadata/images.csv.gz", path)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return {r["image_id"]: r["path"] for r in csv.DictReader(f)}


def image_file(abo_dir, rel_path):
    return os.path.join(abo_dir, "images", "small", rel_path)


def _download(url, dest):
    """Fetch url to dest. Written to a .part file first so a broken download
    never leaves a half-written file under the final name."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r, open(dest + ".part", "wb") as f:
        f.write(r.read())
    os.replace(dest + ".part", dest)


def fetch_images(rows, abo_dir, index, workers=8):
    """Make sure each row's main photo is on disk. Returns {item_id: file path}
    for the rows whose photo is available; rows with no photo are left out."""
    paths, todo = {}, []
    for r in rows:
        rel = index.get(r["main_image_id"])
        if rel is None:
            continue
        dest = image_file(abo_dir, rel)
        paths[r["item_id"]] = dest
        if not os.path.exists(dest):
            todo.append((f"{BASE_URL}/images/small/{rel}", dest))

    def fetch(job):
        for attempt in range(3):  # brief retries for network hiccups
            try:
                return _download(*job)
            except OSError:
                time.sleep(1 + attempt)
        return job[1]  # gave up: report the path that is missing

    if todo:
        # A few parallel connections: the files are tiny (about 10 KB each), so
        # the time is almost all waiting on the network.
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            failed = {f for f in pool.map(fetch, todo) if f}
        paths = {i: p for i, p in paths.items() if p not in failed}
    return paths


# ---- encoder ----------------------------------------------------------------
def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple-silicon GPU
    return "cpu"


def open_rgb(path):
    """A photo as an upright RGB picture on white.

    Two things a plain convert("RGB") gets wrong: a phone stores a sideways
    photo plus a "turn me" tag (EXIF orientation), & a cut-out product photo
    has a transparent background whose hidden color is usually black. The
    encoder was trained on upright products on white, so the tag is applied &
    transparency is pasted onto white. Any other photo comes out exactly as
    convert("RGB") gives it.
    """
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in im.info:
            im = im.convert("RGBA")
            white = Image.new("RGBA", im.size, "white")
            return Image.alpha_composite(white, im).convert("RGB")
        return im.convert("RGB")


class Encoder:
    """The frozen image encoder. encode(files) -> array [n, 768]."""

    def __init__(self, name=MODEL_NAME, device=None):
        # Imported here so the rest of the package (& the tests) work without
        # loading transformers or downloading any weights.
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel
        self.torch = torch
        self.device = device or pick_device()
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = SiglipVisionModel.from_pretrained(name).eval().to(self.device)

    def encode(self, files, batch=64):
        out = []
        for i in range(0, len(files), batch):
            images = [open_rgb(f) for f in files[i:i + batch]]
            pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
            with self.torch.no_grad():  # no training, so no gradients needed
                emb = self.model(pixel_values=pixels.to(self.device)).pooler_output
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


# ---- cache ------------------------------------------------------------------
def cache_path(abo_dir, name=MODEL_NAME):
    return os.path.join(abo_dir, "embeddings", name.replace("/", "__") + ".npz")


def save_embeddings(path, embeddings):
    """embeddings: {item_id: vector}. Stored as float16 to halve the file; the
    precision lost is far below the noise in the labels."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ids = sorted(embeddings)
    tmp = path + ".part.npz"
    np.savez(tmp, item_ids=np.array(ids), emb=np.stack([embeddings[i] for i in ids]).astype(np.float16))
    os.replace(tmp, path)


def load_embeddings(path):
    """{item_id: float32 vector}, or {} if nothing is cached yet."""
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    return dict(zip(z["item_ids"].tolist(), z["emb"].astype(np.float32)))


def embed_rows(rows, abo_dir, encoder=None, chunk=2000, log=print):
    """Embed every row not already in the cache; returns {item_id: vector}.
    The cache is rewritten after each chunk, so an interrupted run resumes."""
    path = cache_path(abo_dir)
    cache = load_embeddings(path)
    todo = [r for r in rows if r["item_id"] not in cache]
    if not todo:
        return cache
    files = fetch_images(todo, abo_dir, load_image_index(abo_dir))
    todo = [r for r in todo if r["item_id"] in files]
    encoder = encoder or Encoder()
    t0 = time.time()
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        emb = encoder.encode([files[r["item_id"]] for r in part])
        cache.update({r["item_id"]: e for r, e in zip(part, emb)})
        save_embeddings(path, cache)
        log(f"  embedded {min(i + chunk, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s")
    return cache


def main():
    from physest.estimator.data import load_sets
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="data/abo")
    ap.add_argument("--time-only", action="store_true",
                    help="fetch & embed 500 images, print the speed & the estimate "
                         "for the full set, save nothing & stop")
    a = ap.parse_args()

    sets = load_sets(a.dir)
    # Benchmark first, so even a partial run covers every test object.
    rows = sets["benchmark"] + sets["val"] + sets["train"]
    if a.time_only:
        sample = rows[:500]
        t0 = time.time()
        files = fetch_images(sample, a.dir, load_image_index(a.dir))
        t_fetch = time.time() - t0
        encoder = Encoder()
        encoder.encode([files[r["item_id"]] for r in sample[:64] if r["item_id"] in files])  # warm-up
        t0 = time.time()
        emb = encoder.encode([files[r["item_id"]] for r in sample if r["item_id"] in files])
        t_embed = time.time() - t0
        n = len(emb)
        print(f"device {encoder.device}; embedding size {emb.shape[1]}")
        print(f"fetch: {n} images in {t_fetch:.1f}s (only the ones not already on disk)")
        print(f"embed: {n} images in {t_embed:.1f}s = {n / t_embed:.0f} images/s")
        print(f"estimate for all {len(rows)} products: {len(rows) / n * t_embed / 60:.1f} min of embedding")
        return
    t0 = time.time()
    cache = embed_rows(rows, a.dir)
    have = sum(1 for r in rows if r["item_id"] in cache)
    print(f"{have}/{len(rows)} products have an embedding; cache: {cache_path(a.dir)}; "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
