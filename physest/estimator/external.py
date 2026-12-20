"""First test outside ABO: score the saved heads on measured objects.

ABO's weights are typed in by sellers, & every ABO photo is a clean catalog
shot. These two datasets have masses measured by the people who made them &
photos that look nothing like a catalog:

  Physics 101    101 small objects (blocks, rings, toys of foam, wood, metal,
                 ...) with measured mass & volume. One tiny photo each.
  VisPhysQuant   221 household objects weighed on a scale, filmed with a phone.
                 No size or category labels.

Neither gives a bounding box, which the main head (photo + size) needs. So:

  - Both sets are scored with the photo-only head (predicts mass directly).
  - Physics 101 is also scored with the photo + size head, feeding it a CUBE
    with the object's measured volume as its "bounding box". That is the best
    stand-in available, & a kind one: a real bounding box is bigger than the
    object, so real-world use would be somewhat worse.

Getting the images cheaply: both archives are huge (4.8 GB & 14 GB) but allow
HTTP range requests (ask for bytes a to b only).
  - Physics 101's photos are ordinary members of its zip: fetched directly
    (about 1 MB in total).
  - VisPhysQuant's zip holds one phone recording (.r3d, itself a zip of ~800
    frames) per object. We fetch only the first few megabytes of each
    recording & unpack frames from that beginning (see frames_from_prefix).

Everything lands under data/ (git-ignored). Neither dataset states a licence:
evaluate on them, never redistribute them.

Each table is printed twice: the heads' raw output (as first reported in B15)
& what predict() returns now that it checks how familiar the photo is.

Usage (after run_v2 --save):
    uv run python -m physest.estimator.external
"""

import argparse
import os
import struct
import urllib.request
import zlib

import numpy as np

from physest.datasets import phys101, visphysquant
from physest.datasets.remote import HEADERS, fetch_zip_members, open_remote_zip
from physest.estimator import metrics
from physest.estimator.predict import DEFAULT_DIR, HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, Predictor

VISPHYSQUANT_ZIP = ("https://drive.usercontent.google.com/download"
                    "?id=1WXYOrB4HMEPkNWG3MQMnCn2PP_3gwG33&export=download&confirm=t")
_LOCAL_HEADER = b"PK\x03\x04"  # every file inside a zip starts with these 4 bytes
_DEFLATED = 8                  # zip's code for "compressed with deflate"


# ---- pulling frames out of the start of a recording -------------------------------
def _inflate(data):
    """Decompress as much of a deflate stream as `data` holds. A cut-off
    stream is fine: we get everything up to the cut."""
    return zlib.decompressobj(-15).decompress(data)


def _zip_entries(data):
    """Walk the files stored one after another at the start of a zip, yielding
    (name, method, compressed bytes) for each one that lies wholly inside
    `data`. A zip normally is read via its table of contents at the END of the
    file; here we only have the beginning, so we read each file's own small
    header instead, which also gives its name & size."""
    pos = 0
    while data[pos:pos + 4] == _LOCAL_HEADER and pos + 30 <= len(data):
        flags, method = struct.unpack("<HH", data[pos + 6:pos + 10])
        size, _, name_len, extra_len = struct.unpack("<IIHH", data[pos + 18:pos + 30])
        start = pos + 30 + name_len + extra_len
        if flags & 8 or start + size > len(data):
            return  # size not in the header, or the file runs past what we fetched
        yield data[pos + 30:pos + 30 + name_len].decode("utf-8", "replace"), method, data[start:start + size]
        pos = start + size


def frames_from_prefix(prefix, want=1):
    """JPEG frames found in the first bytes of one zipped .r3d recording.

    prefix is the start of the outer zip member: its header, then the
    (compressed) recording. Returns up to `want` (frame name, jpeg bytes).
    """
    name_len, extra_len = struct.unpack("<HH", prefix[26:30])
    method = struct.unpack("<H", prefix[8:10])[0]
    body = prefix[30 + name_len + extra_len:]
    recording = _inflate(body) if method == _DEFLATED else body
    frames = []
    for name, inner_method, blob in _zip_entries(recording):
        if name.lower().endswith(".jpg"):
            frames.append((name, _inflate(blob) if inner_method == _DEFLATED else blob))
            if len(frames) == want:
                break
    return frames


def fetch_visphysquant_frames(root=visphysquant.DEFAULT_DIR, limit=None, step_mb=3, max_mb=9,
                              log=print):
    """One RGB frame per object -> <root>/frames/<object id>.jpg. Returns
    {object id: path} & the megabytes transferred."""
    out_dir = os.path.join(root, "frames")
    os.makedirs(out_dir, exist_ok=True)
    ids = [r.object_id for r in visphysquant.load(root)][:limit]
    paths = {i: os.path.join(out_dir, i + ".jpg") for i in ids}
    todo = [i for i in ids if not os.path.exists(paths[i])]
    transferred = 0
    if todo:
        zf, raw = open_remote_zip(VISPHYSQUANT_ZIP)
        offsets = {os.path.splitext(os.path.basename(m.filename))[0]: m.header_offset
                   for m in zf.infolist() if m.filename.endswith(".r3d")}
        transferred += raw.bytes_fetched
        for n, oid in enumerate(todo, 1):
            size = step_mb
            while size <= max_mb:  # fetch a bit more if no whole frame was in the first part
                start = offsets[oid]
                req = urllib.request.Request(VISPHYSQUANT_ZIP, headers={
                    **HEADERS, "Range": f"bytes={start}-{start + size * 1_000_000}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    prefix = r.read()
                transferred += len(prefix)
                frames = frames_from_prefix(prefix)
                if frames:
                    with open(paths[oid], "wb") as f:
                        f.write(frames[0][1])
                    break
                size += step_mb
            if n % 25 == 0:
                log(f"  frames: {n}/{len(todo)}, {transferred / 1e6:.0f} MB so far")
    have = {i: p for i, p in paths.items() if os.path.exists(p)}
    return have, transferred / 1e6


def fetch_phys101_photos(root=phys101.DEFAULT_DIR):
    """The catalogue photo of each Physics 101 object -> {object id: path}."""
    records = phys101.load(root)
    members = {f"{phys101.ZIP_ROOT}/{r.files['image']}".replace(os.sep, "/"): r.files["image"]
               for r in records}
    fetch_zip_members(phys101.ZIP_URL, members, root)
    return {r.object_id: os.path.join(root, r.files["image"]) for r in records}


# ---- scoring ------------------------------------------------------------------
def cube_dims(volume_m3):
    """Sides of the cube with this volume: a stand-in bounding box."""
    side = volume_m3 ** (1 / 3)
    return (side, side, side)


def score(mu, sigma, true_kg):
    """Point metrics & coverage for predictions (mu, sigma) of ln(mass)."""
    true_kg = np.asarray(true_kg, float)
    out = metrics.point_metrics(np.exp(mu), true_kg)
    out["in 68%"] = metrics.coverage(np.log(true_kg), mu, sigma)
    out["in 95%"] = metrics.coverage(np.log(true_kg), mu, sigma, 1.96)
    out["bias"] = float(np.mean(np.asarray(mu) - np.log(true_kg)))  # + means guesses too heavy
    # Does the model at least put objects in the right order? Correlation of
    # predicted with true ln(mass): 1 = perfect ordering, 0 = none. A constant
    # guess has no ordering at all (reported as 0).
    out["corr"] = float(np.corrcoef(mu, np.log(true_kg))[0, 1]) if np.std(mu) > 1e-9 else 0.0
    return out


def constant_guess(true_kg):
    """Reference: guess the same mass for every object, namely this dataset's
    own median. It needs the answers, so it is not a method, only a yardstick:
    a model that can't beat it has learned nothing useful about this dataset."""
    true_kg = np.asarray(true_kg, float)
    mu = np.full(len(true_kg), np.log(np.median(true_kg)))
    sigma = np.full(len(true_kg), np.std(np.log(true_kg)))
    return score(mu, sigma, true_kg)


def evaluate(predictor, embeddings, masses, volumes=None, checked=False):
    """Score the saved heads on objects given as {id: embedding}, {id: kg} &
    optionally {id: m^3}. Returns [(row label, scores)].

    checked=False scores the heads' raw output (what B15 reported).
    checked=True scores what predict() returns now: the same output after the
    familiarity check has widened or replaced it (see familiarity.py). Each
    score then also carries "declined" & "widened", the share of objects
    handed the wide prior outright or blended with it.
    """
    ids = sorted(embeddings)
    true = [masses[i] for i in ids]
    rows = [{"item_id": i, "product_type": "", "length_m": 1.0, "width_m": 1.0, "height_m": 1.0}
            for i in ids]

    def run(with_size):
        if not checked:
            head = predictor.heads[HEAD_WITH_SIZE if with_size else HEAD_WITHOUT_SIZE]
            mu, sigma = head.predict_log_mass(rows, embeddings)
            return score(mu, sigma, true)
        mu, sigma, _, w = predictor.predict_rows(rows, embeddings, with_size)
        out = score(mu, sigma, true)
        out["declined"], out["widened"] = float(np.mean(w == 0)), float(np.mean((w > 0) & (w < 1)))
        return out

    results = [("constant guess: this dataset's own median mass (needs the answers)",
                constant_guess(true))]
    results.append(("photo only", run(with_size=False)))
    if volumes is not None:
        for r in rows:
            r["length_m"], r["width_m"], r["height_m"] = cube_dims(volumes[r["item_id"]])
        results.append(("photo + size (a cube of the measured volume)", run(with_size=True)))
    return results


def print_results(title, results):
    print(f"\n**{title}**\n")
    print("| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band | mean log error "
          "| correlation | declined / widened |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, s in results:
        check = f"{100 * s['declined']:.0f}% / {100 * s['widened']:.0f}%" if "declined" in s else ""
        print(f"| {name} | {s['ADE']:.3f} | {s['ALDE']:.3f} | {s['APE']:.2f} | {s['MnRE']:.3f} | "
              f"{100 * s['in 68%']:.0f}% | {100 * s['in 95%']:.0f}% | {s['bias']:+.2f} | {s['corr']:.2f} "
              f"| {check} |")


def main():
    from physest.estimator import crops
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoints", default=DEFAULT_DIR)
    ap.add_argument("--skip-visphysquant", action="store_true")
    a = ap.parse_args()
    predictor = Predictor(a.checkpoints)
    encoder = [predictor._encoder]  # filled in by crops.embed_variant only if something needs embedding

    def report(title, embeddings, masses, volumes=None):
        # "before": the heads' raw output, as in B15. "after": what predict() returns now.
        print_results(f"{title}: heads as they are", evaluate(predictor, embeddings, masses, volumes))
        print_results(f"{title}: with the familiarity check",
                      evaluate(predictor, embeddings, masses, volumes, checked=True)[1:])

    phys101.fetch_labels()
    records = phys101.load()
    masses = {r.object_id: r.values["mass"] for r in records}
    volumes = {r.object_id: r.values["volume_m3"] for r in records}
    paths = fetch_phys101_photos()
    for variant in ("full", "object"):
        emb = crops.embed_variant(paths, phys101.DEFAULT_DIR, variant, encoder)
        report(f"Physics 101 ({len(emb)} objects, measured mass & volume), {variant} photo",
               emb, masses, volumes)

    if not a.skip_visphysquant:
        visphysquant.fetch_labels()
        paths, mb = fetch_visphysquant_frames()
        print(f"\nVisPhysQuant frames on disk: {len(paths)}; transferred this run: {mb:.0f} MB")
        masses = {r.object_id: r.values["mass"] for r in visphysquant.load()}
        for variant in ("full", "centre60"):
            emb = crops.embed_variant(paths, visphysquant.DEFAULT_DIR, variant, encoder)
            report(f"VisPhysQuant ({len(emb)} objects, scale-weighed, one phone frame each), "
                   f"{variant} photo", emb, masses)


if __name__ == "__main__":
    main()
