"""Download the ABO (Amazon Berkeley Objects) listings metadata.

ABO is a public dataset of ~148k Amazon product listings. Each listing can
carry a weight & dimensions, which is exactly the "photos + correct answer"
data the mass predictor needs. This script fetches ONLY the listings metadata
(product text & numbers, about 87 MB). The image & 3D-model archives are
3 GB to 290 GB each & are never touched here.

What it does:
  1. Asks the server for the archive's size first (an HTTP HEAD request, which
     returns headers but no data) & refuses if it is bigger than --max-mb.
  2. Downloads the tar archive to <out>/abo-listings.tar.
  3. Unpacks the 16 files listings/metadata/listings_<i>.json.gz next to it.

Everything lands in data/abo/, which is git-ignored: downloaded data must
never be committed.

Licence: ABO is CC BY 4.0 (credit Amazon.com; see the LICENSE file that is
unpacked with the data). Dataset home:
https://amazon-berkeley-objects.s3.amazonaws.com/index.html

Usage: uv run python -m physest.datasets.abo_download
"""

import argparse
import os
import shutil
import tarfile
import urllib.request

BASE_URL = "https://amazon-berkeley-objects.s3.amazonaws.com"
LISTINGS_ARCHIVE = "archives/abo-listings.tar"
# Every other archive on the ABO index. Listed only so `--sizes` can report
# how big they are; nothing in this file downloads them.
OTHER_ARCHIVES = [
    "archives/abo-images-small.tar",
    "archives/abo-images-original.tar",
    "archives/abo-spins.tar",
    "archives/abo-3dmodels.tar",
    "archives/abo-benchmark-material.tar",
    "archives/abo-part-labels.tar",
]
_HEADERS = {"User-Agent": "python-urllib"}  # generic client name, no personal details


def remote_size(path):
    """Size in bytes of a file on the ABO server, without downloading it."""
    req = urllib.request.Request(f"{BASE_URL}/{path}", method="HEAD", headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def check_size(size_bytes, max_mb):
    """Stop before a download that is larger than we agreed to."""
    if size_bytes > max_mb * 1e6:
        raise SystemExit(
            f"archive is {size_bytes / 1e6:.0f} MB, over the {max_mb} MB limit. "
            "Not downloading. Raise --max-mb only after checking with the owner.")


def extract_listings(tar_path, out_dir):
    """Unpack the archive into out_dir & return the listing file paths."""
    with tarfile.open(tar_path) as tar:
        # filter="data" refuses unsafe entries (absolute paths, "..", links
        # pointing outside out_dir), so a bad archive can't write elsewhere.
        tar.extractall(out_dir, filter="data")
    return listing_files(out_dir)


def listing_files(out_dir):
    """The unpacked listings_<i>.json.gz files, in a stable order."""
    folder = os.path.join(out_dir, "listings", "metadata")
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.startswith("listings_") and f.endswith(".json.gz"))


def download_listings(out_dir, max_mb=500):
    """HEAD, size check, download, unpack. Skips work that is already done."""
    os.makedirs(out_dir, exist_ok=True)
    tar_path = os.path.join(out_dir, os.path.basename(LISTINGS_ARCHIVE))
    size = remote_size(LISTINGS_ARCHIVE)
    print(f"{LISTINGS_ARCHIVE}: {size / 1e6:.1f} MB")
    check_size(size, max_mb)
    if os.path.exists(tar_path) and os.path.getsize(tar_path) == size:
        print(f"already downloaded: {tar_path}")
    else:
        # Download to a .part file & rename at the end, so an interrupted
        # download is never mistaken for a complete one.
        req = urllib.request.Request(f"{BASE_URL}/{LISTINGS_ARCHIVE}", headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as r, open(tar_path + ".part", "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        if os.path.getsize(tar_path + ".part") != size:
            raise SystemExit("download incomplete: size does not match; run again")
        os.replace(tar_path + ".part", tar_path)
        print(f"downloaded {tar_path}")
    files = extract_listings(tar_path, out_dir)
    print(f"unpacked {len(files)} listing files into {os.path.join(out_dir, 'listings', 'metadata')}")
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/abo")
    ap.add_argument("--max-mb", type=float, default=500,
                    help="refuse to download an archive larger than this")
    ap.add_argument("--sizes", action="store_true",
                    help="only print the size of every ABO archive; download nothing")
    a = ap.parse_args()
    if a.sizes:
        for p in [LISTINGS_ARCHIVE] + OTHER_ARCHIVES:
            print(f"{remote_size(p) / 1e9:9.3f} GB  {p}")
    else:
        download_listings(a.out, a.max_mb)
