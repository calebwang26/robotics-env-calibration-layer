"""Read the image2mass Amazon dataset safely & turn it into a clean table.

image2mass (Standley, Sener, Chen & Savarese, CoRL 2017) is about 150,000
Amazon products, each with one photo, a listed weight & listed dimensions.
It is obtained from the authors through a request form.

TERMS OF USE. The dataset's README limits it to "non-commercial research and
educational purposes", & colleagues may be given access only if they "first
agree to be bound by these terms". Consequences for this (public) repository:
  - Nothing from the dataset is ever committed or uploaded: no records, no
    images, no embeddings computed from its images, no weights of a model
    trained on it. All of those stay in the git-ignored data/ & checkpoints/.
  - A head trained on it carries the same non-commercial restriction.
  - The tests for this file use tiny made-up records built in the test itself.

SAFETY. Each record is a ".pklz" file: a Python pickle, compressed with lz4.
Unpickling data from outside can run arbitrary code, because a pickle may name
any importable function & ask for it to be called. So this file never calls
pickle.loads. Instead:
  1. `check_opcodes` reads the pickle's instructions without running them &
     refuses any instruction that is not on a short allow-list.
  2. `_SafeUnpickler` refuses to look up anything except three numpy names
     (what a saved array is made of), & even those are NOT given to the
     pickle: it gets inert stand-ins that only store their arguments. The
     array is then rebuilt by our own code from the stored shape, number type
     & raw bytes, with every piece checked.
  3. `read_record` checks the result is exactly the dictionary we expect.
A record that fails any check raises UnsafePickle or BadRecord; nothing is
skipped silently. The dataset's own read_data.py is never run.

What one record holds (learned by listing opcodes, which executes nothing):
    id              an integer
    weight          a string, pounds, e.g. "0.26"
    dimensions      three strings, inches, e.g. ("4.72", "3.35", "0.79")
    image_data      the photo as encoded bytes (WebP)
    thickness_mask  a 32 x 32 array of float32 (see docs/image2mass.md)
The file name adds a split folder & a descriptor: "train_data/28650_speaker
system carved.pklz".

Usage (reads straight from the zip; nothing is unpacked):
    uv run python -m physest.datasets.image2mass --zip ~/Downloads/amazon_data.zip
"""

import argparse
import collections
import csv
import hashlib
import io
import os
import pickle
import pickletools
import re
import zipfile

import numpy as np

from physest.datasets.abo import Limits, _percentile_line

DEFAULT_DIR = "data/image2mass"
CLEAN_CSV = "image2mass_clean.csv"
LB_TO_KG = 0.45359237
INCH_TO_M = 0.0254
SPLITS = {"train_data": "train", "val_data": "val", "test_data": "test"}
MAX_RECORD_BYTES = 64 * 1024 * 1024   # no real record is near this; refuse anything larger
MASS_BANDS = [(0.0, 0.01, "under 10 g"), (0.01, 0.1, "10 to 100 g"), (0.1, 1.0, "100 g to 1 kg"),
              (1.0, 10.0, "1 to 10 kg"), (10.0, float("inf"), "over 10 kg")]


class UnsafePickle(Exception):
    """The pickle asks for something outside the allow-list."""


class BadRecord(Exception):
    """The record unpickled safely but is not shaped like an image2mass record."""


# ---- step 1: the instructions a record may contain -------------------------------
# Every opcode seen in real records, plus a few that only make plain values
# (a float, a memo lookup). Notably absent: GLOBAL,
# INST, OBJ, NEWOBJ, NEWOBJ_EX, EXT*, PERSID (other ways to reach code).
ALLOWED_OPCODES = frozenset({
    "PROTO", "FRAME", "STOP", "MEMOIZE", "MARK", "BINGET", "LONG_BINGET",
    "EMPTY_DICT", "SETITEM", "SETITEMS", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE",
    "SHORT_BINUNICODE", "BINUNICODE", "SHORT_BINBYTES", "BINBYTES",
    "BININT", "BININT1", "BININT2", "BINFLOAT", "NONE", "NEWTRUE", "NEWFALSE",
    "STACK_GLOBAL", "REDUCE", "BUILD",
})
# The only names STACK_GLOBAL may ask for: the parts of a saved numpy array.
# ("numpy._core..." is how numpy 2 spells the same thing; the real records,
# written in 2018, use "numpy.core...". Both lead to our stand-in, never to numpy.)
ALLOWED_GLOBALS = frozenset({("numpy.core.multiarray", "_reconstruct"),
                             ("numpy._core.multiarray", "_reconstruct"),
                             ("numpy", "ndarray"), ("numpy", "dtype")})
# Number types an array may have: plain little-endian or single-byte numbers.
# No "O" (object) type, which would let an array hold arbitrary Python objects.
ALLOWED_DTYPES = frozenset({"f4", "f8", "u1", "i1", "i2", "i4", "i8", "u2", "u4", "b1"})


def check_opcodes(data):
    """Walk the pickle's instructions without executing them; raise
    UnsafePickle on the first one that is not allowed."""
    try:
        for op, _, pos in pickletools.genops(data):
            if op.name not in ALLOWED_OPCODES:
                raise UnsafePickle(f"opcode {op.name} at byte {pos} is not allowed")
    except UnsafePickle:
        raise
    except Exception as e:  # truncated or garbled data
        raise UnsafePickle(f"not a readable pickle: {e}") from e


# ---- step 2: stand-ins for the three numpy names ------------------------------------
class _NdarrayMarker:
    """Stands in for the numpy.ndarray class. Never instantiated."""


class _DtypeStub:
    """Stands in for numpy.dtype: records what it was called with."""

    def __init__(self, code, align=False, copy=True):
        self.code, self.byteorder = code, None

    def __setstate__(self, state):
        self.byteorder = state[1] if isinstance(state, tuple) and len(state) > 1 else None


class _ArrayStub:
    """Stands in for a numpy array being rebuilt: records shape, type & bytes."""

    def __init__(self):
        self.state = None

    def __setstate__(self, state):
        self.state = state

    def to_numpy(self):
        """The real array, built by us after checking every piece."""
        s = self.state
        if not (isinstance(s, tuple) and len(s) == 5):
            raise BadRecord("array state is not the 5 items numpy saves")
        _, shape, dtype, fortran, raw = s
        if not (isinstance(shape, tuple) and all(isinstance(n, int) and 0 <= n <= 4096 for n in shape)):
            raise BadRecord(f"array shape {shape!r} is not a small tuple of sizes")
        if not isinstance(dtype, _DtypeStub) or dtype.code not in ALLOWED_DTYPES:
            raise BadRecord(f"array number type {getattr(dtype, 'code', dtype)!r} is not allowed")
        if dtype.byteorder not in ("<", "|", "="):
            raise BadRecord(f"array byte order {dtype.byteorder!r} is not allowed")
        if fortran is not False or not isinstance(raw, bytes):
            raise BadRecord("array is not plain row-ordered bytes")
        np_dtype = np.dtype("<" + dtype.code)
        if len(raw) != int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize:
            raise BadRecord("array byte count does not match its shape")
        return np.frombuffer(raw, np_dtype).reshape(shape).copy()


def _reconstruct_stub(cls, shape, typecode):
    if cls is not _NdarrayMarker:
        raise UnsafePickle("_reconstruct called on something other than ndarray")
    return _ArrayStub()


_STAND_INS = {("numpy.core.multiarray", "_reconstruct"): _reconstruct_stub,
              ("numpy._core.multiarray", "_reconstruct"): _reconstruct_stub,
              ("numpy", "ndarray"): _NdarrayMarker, ("numpy", "dtype"): _DtypeStub}


class _SafeUnpickler(pickle.Unpickler):
    """pickle.Unpickler that can reach nothing but the stand-ins above."""

    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise UnsafePickle(f"pickle asks for {module}.{name}, which is not allowed")
        return _STAND_INS[(module, name)]

    def persistent_load(self, pid):
        raise UnsafePickle("pickle uses persistent ids, which are not allowed")


def safe_loads(data):
    """Unpickle `data` under the restrictions above. Arrays come back as real
    numpy arrays; anything unexpected raises."""
    check_opcodes(data)
    obj = _SafeUnpickler(io.BytesIO(data)).load()

    def convert(x):
        if isinstance(x, _ArrayStub):
            return x.to_numpy()
        if isinstance(x, dict):
            return {convert(k): convert(v) for k, v in x.items()}
        if isinstance(x, tuple):
            return tuple(convert(v) for v in x)
        if isinstance(x, (_DtypeStub, type)) or callable(x):
            raise UnsafePickle("pickle left a stand-in object in its result")
        return x
    return convert(obj)


# ---- step 3: one record ---------------------------------------------------------------
def decompress(blob):
    """Undo the lz4 "block" compression. The first 4 bytes state the size of
    the result; a hostile file could claim gigabytes, so that is checked first."""
    import lz4.block
    if len(blob) < 4:
        raise BadRecord("file too short to be an lz4 block")
    size = int.from_bytes(blob[:4], "little")
    if size > MAX_RECORD_BYTES:
        raise BadRecord(f"record claims to unpack to {size} bytes; refusing")
    try:
        return lz4.block.decompress(blob)
    except Exception as e:
        raise BadRecord(f"lz4 could not unpack the record: {e}") from e


def compress(data):
    """The inverse, used by the tests to build made-up records."""
    import lz4.block
    return lz4.block.compress(data)


def read_record(blob):
    """One .pklz file's bytes -> a checked dict with keys id, weight (str, lb),
    dimensions (3 strs, inches), image_data (bytes), thickness_mask (array)."""
    rec = safe_loads(decompress(blob))
    if not isinstance(rec, dict):
        raise BadRecord(f"record is a {type(rec).__name__}, not a dict")
    missing = {"id", "weight", "dimensions", "image_data", "thickness_mask"} - set(rec)
    if missing:
        raise BadRecord(f"record lacks {sorted(missing)}")
    dims = rec["dimensions"]
    if not (isinstance(rec["id"], int) and isinstance(rec["weight"], str)
            and isinstance(dims, tuple) and len(dims) == 3 and all(isinstance(d, str) for d in dims)
            and isinstance(rec["image_data"], bytes) and isinstance(rec["thickness_mask"], np.ndarray)):
        raise BadRecord("a record field has an unexpected type")
    return rec


# ---- the clean table ---------------------------------------------------------------------
REASONS = ["unreadable number", "zero or negative value", "weight out of range",
           "dimension out of range", "density out of range", "duplicate id"]
COLUMNS = ["item_id", "split", "descriptor", "weight_kg", "length_m", "width_m", "height_m",
           "bbox_volume_m3", "density_kg_m3", "image_sha256", "image_bytes", "mask_mean", "member"]
_FLOAT_COLUMNS = ["weight_kg", "length_m", "width_m", "height_m", "bbox_volume_m3",
                  "density_kg_m3", "mask_mean"]
_NAME = re.compile(r"^(?P<folder>[a-z]+_data)/(?P<id>\d+)_(?P<descriptor>.*)\.pklz$")


def parse_name(member):
    """("train", 28650, "speaker system carved") from a path inside the zip,
    or None if it is not a record."""
    m = _NAME.match(member)
    if not m or m["folder"] not in SPLITS:
        return None
    return SPLITS[m["folder"]], int(m["id"]), m["descriptor"]


def to_row(member, rec, limits=Limits()):
    """(row, None) for a usable record, or (None, reason) for one that is dropped.
    Weights are converted from pounds to kg & sizes from inches to meters. The
    three sizes are kept in the order given: the paper says their bounding
    boxes are not aligned with any known axis, so "length" is just "first"."""
    split, file_id, descriptor = parse_name(member)
    try:
        kg = float(rec["weight"]) * LB_TO_KG
        dims = [float(d) * INCH_TO_M for d in rec["dimensions"]]
    except ValueError:
        return None, "unreadable number"
    if not (kg > 0 and all(d > 0 for d in dims)) or any(np.isnan([kg] + dims)):
        return None, "zero or negative value"
    if not limits.min_kg <= kg <= limits.max_kg:
        return None, "weight out of range"
    if not all(limits.min_m <= d <= limits.max_m for d in dims):
        return None, "dimension out of range"
    volume = dims[0] * dims[1] * dims[2]
    if not limits.min_density <= kg / volume <= limits.max_density:
        return None, "density out of range"
    image = rec["image_data"]
    return {"item_id": f"i2m_{split}_{file_id}", "split": split, "descriptor": descriptor,
            "weight_kg": kg, "length_m": dims[0], "width_m": dims[1], "height_m": dims[2],
            "bbox_volume_m3": volume, "density_kg_m3": kg / volume,
            "image_sha256": hashlib.sha256(image).hexdigest(), "image_bytes": len(image),
            "mask_mean": float(rec["thickness_mask"].mean()), "member": member}, None


def iter_records(zip_path, limit=None):
    """Yield (member name, checked record) straight from the zip, in the
    zip's order. Nothing is written to disk."""
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if parse_name(n)]
        for member in members[:limit]:
            yield member, read_record(z.read(member))


def build_table(records, limits=Limits()):
    """records: iterable of (member, record). Returns (rows, counts), where
    counts says how many records were read, kept & dropped for each reason."""
    counts, rows, seen = collections.Counter(), [], set()
    for member, rec in records:
        counts["records read"] += 1
        row, reason = to_row(member, rec, limits)
        if row is not None and row["item_id"] in seen:
            row, reason = None, "duplicate id"
        if row is None:
            counts[reason] += 1
            continue
        seen.add(row["item_id"])
        rows.append(row)
    counts["kept"] = len(rows)
    return rows, counts


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in _FLOAT_COLUMNS:
            r[c] = float(r[c])
        r["image_bytes"] = int(r["image_bytes"])
    return rows


def category(descriptor):
    """A coarse category from the file name's descriptor. Long descriptors are
    an Amazon category path ("Tools & Home Improvement Electrical Door Chimes
    & Bells wooden") & start with one of Amazon's departments; short ones are
    a search phrase ("alarm clock full"). The last word is dropped either way:
    it is an adjective, not part of the product kind."""
    words = descriptor.split()
    kind = " ".join(words[:-1]) if len(words) > 1 else descriptor
    for dept in DEPARTMENTS:
        if kind.startswith(dept):
            return dept
    return "(search phrase) " + kind


DEPARTMENTS = ["Tools & Home Improvement", "Home & Kitchen", "Electronics", "Sports & Outdoors",
               "Toys & Games", "Office Products", "Automotive", "Industrial & Scientific",
               "Patio, Lawn & Garden", "Health & Household", "Health & Personal Care", "Beauty",
               "Baby", "Pet Supplies", "Grocery & Gourmet Food", "Musical Instruments",
               "Arts, Crafts & Sewing", "Cell Phones & Accessories", "Clothing, Shoes & Jewelry",
               "Kitchen & Dining", "Appliances", "Video Games", "Computers & Accessories",
               "Camera & Photo", "Home Improvement"]


def format_report(rows, counts, limits=Limits(), top=20):
    """The statistics as text. rows are the kept rows."""
    out = [f"records read: {counts['records read']}", f"kept: {counts['kept']} "
           f"({100 * counts['kept'] / max(counts['records read'], 1):.1f}%)"]
    out += [f"  dropped, {r}: {counts[r]}" for r in REASONS if counts[r]]
    by_split = collections.Counter(r["split"] for r in rows)
    out.append("by split: " + ", ".join(f"{s} {by_split[s]}" for s in ("train", "val", "test")))
    kg = np.array([r["weight_kg"] for r in rows])
    out.append("\nmass bands:")
    for low, high, label in MASS_BANDS:
        n = int(np.sum((kg >= low) & (kg < high)))
        out.append(f"  {label:<14} {n:>7}  {100 * n / max(len(kg), 1):5.1f}%")
    out.append("")
    out.append(_percentile_line("weight (kg)", kg))
    for c, label in (("length_m", "1st size (m)"), ("width_m", "2nd size (m)"), ("height_m", "3rd size (m)")):
        out.append(_percentile_line(label, [r[c] for r in rows]))
    out.append(_percentile_line("density (kg/m^3)", [r["density_kg_m3"] for r in rows]))
    out.append(_percentile_line("mask mean", [r["mask_mean"] for r in rows]))
    shapes = collections.Counter(tuple(sorted((r["length_m"], r["width_m"], r["height_m"]))) == (r["height_m"], r["width_m"], r["length_m"]) for r in rows)
    out.append(f"sizes listed largest first: {100 * shapes[True] / max(len(rows), 1):.1f}% of rows")
    weights = collections.Counter(round(r["weight_kg"] / LB_TO_KG, 2) for r in rows)
    out.append("most common listed weights (lb): " + ", ".join(f"{w:g} ({n})" for w, n in weights.most_common(8)))
    hashes = collections.Counter(r["image_sha256"] for r in rows)
    out.append(f"distinct photos (by exact bytes): {len(hashes)}; rows sharing a photo with another row: "
               f"{sum(n for n in hashes.values() if n > 1)}")
    cats = collections.Counter(category(r["descriptor"]) for r in rows)
    phrase = sum(n for c, n in cats.items() if c.startswith("(search phrase)"))
    out.append(f"\ndescriptors: {len({r['descriptor'] for r in rows})} distinct; "
               f"{phrase} rows ({100 * phrase / max(len(rows), 1):.1f}%) have a short search phrase, "
               "the rest an Amazon category path")
    out.append(f"top {top} categories:")
    for c, n in cats.most_common(top):
        d = np.median([r["density_kg_m3"] for r in rows if category(r["descriptor"]) == c]) if n < 20000 else float("nan")
        out.append(f"  {n:>7}  {c}" + (f"   (median density {d:.0f})" if d == d else ""))
    return "\n".join(out)


def image_report(zip_path, rows, sample=2000):
    """Look at an evenly spaced sample of the photos & thickness masks:
    format, pixel size, how many sit on a white background, & what the mask
    values look like. Decoding uses Pillow, the same as for any other photo."""
    from PIL import Image
    picked = rows[::max(1, len(rows) // sample)][:sample]
    formats, sizes, modes, white = collections.Counter(), collections.Counter(), collections.Counter(), 0
    mask_shapes, mask_max, mask_filled, corr_a, corr_b = collections.Counter(), [], [], [], []
    with zipfile.ZipFile(zip_path) as z:
        for r in picked:
            rec = read_record(z.read(r["member"]))
            with Image.open(io.BytesIO(rec["image_data"])) as im:
                formats[im.format] += 1
                sizes[im.size] += 1
                modes[im.mode] += 1
                px = np.asarray(im.convert("RGB"))
            corners = np.stack([px[0, 0], px[0, -1], px[-1, 0], px[-1, -1]])
            white += bool((corners >= 250).all())
            m = rec["thickness_mask"]
            mask_shapes[m.shape] += 1
            mask_max.append(float(m.max()))
            mask_filled.append(float((m > 0).mean()))
            # Is the mask's total (a rough "how much object") related to how
            # full the bounding box is? Compare with the listed density.
            corr_a.append(np.log(max(float(m.mean()), 1e-6)))
            corr_b.append(np.log(r["density_kg_m3"]))
    n = len(picked)
    out = [f"\nphotos & masks, from an evenly spaced sample of {n} kept records:",
           "  format: " + ", ".join(f"{k} {v}" for k, v in formats.most_common()),
           "  colour mode: " + ", ".join(f"{k} {v}" for k, v in modes.most_common()),
           "  pixel size: " + ", ".join(f"{w}x{h} {v}" for (w, h), v in sizes.most_common(5))
           + f" ({len(sizes)} distinct)",
           f"  all four corners white (>= 250): {100 * white / n:.1f}%",
           "  mask shape: " + ", ".join(f"{k} {v}" for k, v in mask_shapes.most_common()),
           _percentile_line("mask max", mask_max), _percentile_line("mask share > 0", mask_filled),
           "  correlation of ln(mask mean) with ln(listed density): "
           + (f"{np.corrcoef(corr_a, corr_b)[0, 1]:.2f}" if np.std(corr_a) > 0 and np.std(corr_b) > 0
              else "n/a (no variation in the sample)")]
    return "\n".join(out)


def exact_overlap(rows, folders):
    """How many image2mass photos are byte-for-byte identical to a file in the
    given folders (our other datasets' photos)? {folder: (files, matches)}.
    Only catches exact copies; look-alikes need embeddings (the estimator's job)."""
    ours = {r["image_sha256"] for r in rows}
    out = {}
    for folder in folders:
        files = matches = 0
        for base, _, names in os.walk(folder):
            for name in names:
                if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    files += 1
                    with open(os.path.join(base, name), "rb") as f:
                        matches += hashlib.sha256(f.read()).hexdigest() in ours
        out[folder] = (files, matches)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True, help="path to amazon_data.zip (read, never changed)")
    ap.add_argument("--dir", default=DEFAULT_DIR, help="where the clean table is written (git-ignored)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N records, for a quick look")
    ap.add_argument("--images", type=int, default=2000,
                    help="how many photos & masks to open for the image statistics (0 = none)")
    ap.add_argument("--compare", nargs="*", default=[], metavar="FOLDER",
                    help="folders of other datasets' photos to check for exact copies")
    a = ap.parse_args()
    rows, counts = build_table(iter_records(a.zip, a.limit))
    path = os.path.join(a.dir, CLEAN_CSV)
    write_csv(rows, path)
    print(format_report(rows, counts))
    if a.images:
        print(image_report(a.zip, rows, a.images))
    for folder, (files, matches) in exact_overlap(rows, a.compare).items():
        print(f"exact photo copies shared with {folder}: {matches} of its {files} image files")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
