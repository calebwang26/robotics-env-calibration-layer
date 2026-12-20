"""Check that every quote in contents.csv is really on the page it cites.

The contents table stores the sources' own words (see contents.py). This
script is what keeps that honest:

    fetch   download each source page into its own folder under
            data/containers/sources/<key>/ (git-ignored) & turn it into text
    check   for every quote in contents.csv, look for it in that text,
            ignoring case & runs of whitespace

    uv run --locked python -m physest.containers.sourcecheck fetch
    uv run --locked python -m physest.containers.sourcecheck check

Two of the sources are PDFs. Reading text out of a PDF needs a library this
project does not depend on, so `fetch` skips that step unless `pypdf` happens
to be importable; run it as

    uv run --locked --with pypdf python -m physest.containers.sourcecheck fetch

to convert them (the extra package is used for that one command & is not
added to the project).

The downloaded pages are untrusted files: they are only ever read as text.
"""

import argparse
import os
import sys

from physest.containers import contents
from physest.search import units
from physest.search.fetch import html_to_text, http_get

DEFAULT_DIR = os.path.join("data", "containers", "sources")
USER_AGENT = "Mozilla/5.0 (compatible; product-spec-research/0.1)"


def _download(url):
    import urllib.request
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def pdf_to_text(path):
    """Text of every page of a PDF, or None if pypdf is not installed."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)


def fetch(out_dir=DEFAULT_DIR, download=_download, get_html=http_get):
    """Save each source as <out_dir>/<key>/page.txt. Skips ones already there."""
    for key, source in contents.load_sources().items():
        folder = os.path.join(out_dir, key)
        text_path = os.path.join(folder, "page.txt")
        if os.path.exists(text_path):
            print(f"{key}: already saved")
            continue
        os.makedirs(folder, exist_ok=True)
        if source.saved_as == "html":
            _title, text = html_to_text(get_html(source.url))
        else:
            raw_path = os.path.join(folder, "page")
            with open(raw_path, "wb") as f:
                f.write(download(source.url))
            text = pdf_to_text(raw_path)
            if text is None:
                print(f"{key}: PDF saved, but pypdf is not installed so it was not "
                      "turned into text (see this file's docstring)")
                continue
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{key}: saved, {len(text):,} characters")


def check(out_dir=DEFAULT_DIR):
    """Returns (n_found, missing, unsaved): `missing` lists (row, source key,
    quote) for quotes that are not on their page; `unsaved` the source keys
    with no saved text."""
    pages, unsaved = {}, []
    for key in contents.load_sources():
        path = os.path.join(out_dir, key, "page.txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                pages[key] = units.normalize(f.read())
        else:
            unsaved.append(key)
    found, missing = 0, []
    for row in contents.load_contents().values():
        for quote in row.quotes:
            if quote.source.key not in pages:
                continue
            if units.normalize(quote.text) in pages[quote.source.key]:
                found += 1
            else:
                missing.append((row.name, quote.source.key, quote.text))
    return found, missing, unsaved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("fetch", "check"))
    ap.add_argument("--dir", default=DEFAULT_DIR)
    args = ap.parse_args(argv)
    if args.command == "fetch":
        fetch(args.dir)
        return
    found, missing, unsaved = check(args.dir)
    print(f"{found} quotes found on their source page")
    for name, key, text in missing:
        print(f"NOT FOUND  {name}  [{key}]  {text!r}")
    for key in unsaved:
        print(f"NO SAVED PAGE for {key}: run the fetch command first")
    if missing or unsaved:
        sys.exit(1)


if __name__ == "__main__":
    main()
