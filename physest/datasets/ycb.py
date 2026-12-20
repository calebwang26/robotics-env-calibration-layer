"""YCB object set: mass & rough dimensions of 77 standard robotics objects.

What it is: the Yale-CMU-Berkeley object set is a box of ordinary items (a
cracker box, a mustard bottle, a power drill, ...) that many robotics labs own
identical copies of. Its website has 3D scans & photos of most of them. The
mass & dimensions are NOT in any data file: they are printed in Table 2 of
the paper (Calli et al., "Benchmarking in Manipulation Research", IEEE
Robotics & Automation Magazine, Sept 2015), which is free to download as a PDF.

So this loader has an unusual first step: turn the PDF's table into a CSV.
    1. download the PDF (3.2 MB)
    2. extract its text with the `pypdf` library. pypdf is NOT a project
       dependency; it is borrowed for one command with `uv run --with pypdf`.
    3. `parse_table_text` reads the rows out of that text.
The resulting CSV stays in the git-ignored data/ folder.

What the numbers are worth: the paper says the set comes "together with their
physical properties (i.e., major dimensions and mass)" but never says how
mass was measured, or whether the food packages were full. Lab copies also
vary (products change over the years). Good as a mass answer key for
well-known objects with scans; not precision data.

Rows that cannot be used as one object's mass are kept in the CSV with an
empty mass & skipped by `load`: sets of several pieces (nails, washers, cups
list one mass per piece) & "N/A" entries (marbles).

Dimensions are given as 1, 2 or 3 numbers in mm with no statement of which is
which (a can is "diameter x height", a box is three sides). They are passed
through as `dim_1_m`, `dim_2_m`, ... in the order printed.

Licence: the YCB data set is CC BY 4.0 (stated on the dataset website). The
numbers come from the paper's table; cite the paper.

Usage:
    uv run --with pypdf python -m physest.datasets.ycb --fetch   # PDF -> CSV
    uv run python -m physest.datasets.ycb                        # print the table
"""

import argparse
import csv
import json
import os
import re

from physest.datasets.answer_keys import G_TO_KG, MM_TO_M, AnswerKey
from physest.datasets.remote import download

PAPER_URL = "https://www.eng.yale.edu/grablab/pubs/Calli_RAM2015.pdf"
# The website's list of scanned objects, e.g. "003_cracker_box". Used to attach
# a scan folder name to a table row; only about 75 of the 77 rows have scans.
OBJECTS_URL = "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/objects.json"
SCAN_URL = "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data"
DEFAULT_DIR = "data/ycb"
CSV_NAME = "ycb_table2.csv"
N_OBJECTS = 77

_HOW_MASS = ("measured: mass in grams from Table 2 of Calli et al. 2015 "
             "(instrument & whether packages were full are not stated)")
_HOW_DIM = ("measured: dimension in mm from Table 2 of Calli et al. 2015 "
            "(the paper does not say which side each number is)")

# The table's first column groups objects into classes; in the extracted text
# the class name lands between the id & the object name ("1 Food items Chips
# can 205 ..."), so it is stripped before the name is read.
_CLASS = re.compile(r"^(Food|Kitchen|Tool|Shape|Task)\s+items\s+")
# The column headings are repeated half-way down, where the table wraps into
# its second column on the page.
_HEADING = re.compile(r"Identi-\s*fication\s+Number\s+Class\s+Object\s+Mass\s+\(g\)\s+"
                      r"Dimensions\s+\(mm\)")
# name, then mass, then dimensions. Mass & dimensions are each one of:
#   a bracketed list "[2, 2.7, 4.8]"  (a set of pieces)
#   "N/A"
#   a number, possibly with a thousands comma or a stray unit: "1,131", "33g"
# & for dimensions, numbers joined by "#": the PDF's multiplication sign comes
# out of text extraction as "#", so "60 # 158 # 210" means 60 x 158 x 210.
_NUM = r"\d[\d,]*(?:\.\d+)?"
_ROW = re.compile(
    rf"^(?P<name>[^\d\[]+?)\s+"
    rf"(?P<mass>\[[^\]]*\]|N/A|{_NUM}g?)\s+"
    rf"(?P<dims>\[[^\]]*\]|N/A|{_NUM}(?:\s*#\s*{_NUM})*)")


def _number(text):
    """"1,131" -> 1131.0 (the comma is a thousands separator)."""
    return float(text.replace(",", ""))


def parse_table_text(text):
    """Text extracted from the paper -> list of 77 row dicts.

    Each row: {"id": int, "name": str, "mass_g": float or None,
               "dims_mm": tuple of floats (may be empty), "note": str}.

    How it finds rows: object ids run 1, 2, ..., 77 in order, each at the start
    of a line. We look for "1 " at a line start after the table title, then
    "2 " after that, & so on; the text between two starts is one row, however
    many lines the PDF wrapped it over. Searching for the ids in sequence is
    what keeps stray numbers inside a row ("4 # 63]") from being mistaken for
    a new row. Raises ValueError if any id is missing: a silent short table
    would be worse than a crash.
    """
    title = text.find("Table 2. Object set items and properties")
    if title < 0:
        raise ValueError("could not find 'Table 2. Object set items and properties'")
    starts, pos = [], title
    for n in range(1, N_OBJECTS + 1):
        m = re.compile(rf"^{n}\s", re.MULTILINE).search(text, pos)
        if not m:
            raise ValueError(f"could not find the row for object {n}")
        starts.append((n, m.end()))
        pos = m.end()

    rows = []
    for k, (n, begin) in enumerate(starts):
        # The last row has no following id to stop at; 300 characters is more
        # than any row needs, & the row pattern ignores whatever follows.
        end = starts[k + 1][1] - len(str(n + 1)) - 1 if k + 1 < len(starts) else begin + 300
        cell = " ".join(_HEADING.sub(" ", " ".join(text[begin:end].split())).split())
        cell = _CLASS.sub("", cell)
        m = _ROW.match(cell)
        if not m:
            raise ValueError(f"object {n}: cannot read row text {cell!r}")
        mass_text, dims_text = m["mass"], m["dims"]
        mass, dims, notes = None, (), []
        if mass_text.startswith("["):
            notes.append(f"set of pieces, masses {mass_text}")
        elif mass_text == "N/A":
            notes.append("mass N/A in the paper")
        else:
            mass = _number(mass_text.rstrip("g"))
        if dims_text.startswith("["):
            notes.append(f"dimensions per piece {dims_text}")
        elif dims_text != "N/A":
            dims = tuple(_number(d) for d in dims_text.split("#"))
        rows.append({"id": n, "name": m["name"].strip(), "mass_g": mass,
                     "dims_mm": dims, "note": "; ".join(notes)})
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "mass_g", "dims_mm", "note"])
        for r in rows:
            w.writerow([r["id"], r["name"],
                        "" if r["mass_g"] is None else repr(r["mass_g"]),
                        "x".join(repr(d) for d in r["dims_mm"]), r["note"]])


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"id": int(r["id"]), "name": r["name"],
                 "mass_g": float(r["mass_g"]) if r["mass_g"] else None,
                 "dims_mm": tuple(float(d) for d in r["dims_mm"].split("x") if d),
                 "note": r["note"]} for r in csv.DictReader(f)]


def scan_names(objects_json_path):
    """objects.json from the YCB website -> {id number: scan folder name}.

    Scan folders are named "<3-digit id>_<name>" ("003_cracker_box"). Sets have
    several folders ("065-a_cups", "065-b_cups", ...); those are skipped since
    the table has no single mass for them anyway.
    """
    with open(objects_json_path, encoding="utf-8") as f:
        names = json.load(f)["objects"]
    out = {}
    for name in names:
        m = re.match(r"^(\d{3})[_-](?![a-z]_)", name)
        if m:
            out[int(m[1])] = name
    return out


def load(root=DEFAULT_DIR):
    """One AnswerKey per table row that has a single mass.

    If objects.json is present next to the CSV, rows that have 3D scans get
    pointers to the scan archives on the YCB website.
    """
    rows = read_csv(os.path.join(root, CSV_NAME))
    objects_json = os.path.join(root, "objects.json")
    scans = scan_names(objects_json) if os.path.exists(objects_json) else {}
    records = []
    for r in rows:
        if r["mass_g"] is None:
            continue
        values, how = {"mass": r["mass_g"] * G_TO_KG}, {"mass": _HOW_MASS}
        for k, d in enumerate(r["dims_mm"], 1):
            values[f"dim_{k}_m"] = d * MM_TO_M
            how[f"dim_{k}_m"] = _HOW_DIM
        files = {}
        scan = scans.get(r["id"])
        if scan:
            # Archive names follow the website's download table. Not every
            # object has every archive, so check before relying on one.
            base = f"{SCAN_URL}/berkeley/{scan}/{scan}_berkeley"
            files = {"photos_url": base + "_rgb_highres.tgz", "rgbd_url": base + "_rgbd.tgz",
                     "mesh_url": base + "_meshes.tgz"}
        records.append(AnswerKey(
            dataset="ycb", object_id=scan or f"{r['id']:03d}", label=r["name"],
            values=values, how=how,
            info={"table_id": str(r["id"]), "licence": "CC BY 4.0 (data set); cite the paper"},
            files=files))
    return records


def extract_pdf_text(pdf_path):
    """All text of a PDF, pages joined. Needs pypdf (see the module docstring)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SystemExit("pypdf is needed for this one step. Run:\n"
                         "  uv run --with pypdf python -m physest.datasets.ycb --fetch") from None
    return "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)


def fetch(root=DEFAULT_DIR):
    """Download the paper & the object list, & build the CSV from the PDF."""
    pdf = download(PAPER_URL, os.path.join(root, "Calli_RAM2015.pdf"), max_mb=10)
    download(OBJECTS_URL, os.path.join(root, "objects.json"), max_mb=1)
    rows = parse_table_text(extract_pdf_text(pdf))
    write_csv(rows, os.path.join(root, CSV_NAME))
    print(f"wrote {len(rows)} rows to {os.path.join(root, CSV_NAME)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--fetch", action="store_true",
                    help="download the paper & build the CSV (needs --with pypdf)")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.dir)
    recs = load(a.dir)
    print(f"{len(recs)} objects with a single mass, "
          f"{sum(1 for r in recs if r.files)} of them with 3D scans")
    for r in recs:
        dims = " x ".join(f"{r.values[k] * 1000:g}" for k in sorted(r.values) if k.startswith("dim_"))
        print(f"  {r.object_id:28s} {r.values['mass']:.4f} kg   {dims} mm")
