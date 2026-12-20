"""Small download helpers shared by the answer-key dataset loaders.

Why this exists: most answer-key datasets ship their labels (a few kilobytes of
CSV or JSON) inside archives that are hundreds of megabytes to tens of
gigabytes of images & video. We only want the labels. Two tricks make that
cheap, & both live here so every loader uses the same, tested code:

  1. HEAD first. `remote_size` asks the server how big a file is without
     downloading it, & `check_size` refuses anything over an agreed limit.
  2. Read single files out of a remote zip. A zip keeps its table of contents
     at the END of the file, so with HTTP "Range" requests (ask for bytes
     a to b only) we can fetch the table of contents, then just the bytes of
     the one member we want. `HttpRangeFile` makes a URL look like a local
     file that Python's own `zipfile` module can seek around in.

Only the standard library is used. Everything downloaded goes under the
git-ignored `data/` folder: downloaded data is never committed.
"""

import io
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile

# A generic client name: no personal details are sent to any server.
HEADERS = {"User-Agent": "python-urllib"}


def remote_size(url):
    """Size in bytes of a remote file, from a HEAD request (no data is sent)."""
    req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def check_size(size_bytes, max_mb):
    """Stop before a download that is larger than we agreed to."""
    if size_bytes > max_mb * 1e6:
        raise SystemExit(
            f"file is {size_bytes / 1e6:.0f} MB, over the {max_mb} MB limit. "
            "Not downloading. Raise the limit only after checking with the owner.")


def download(url, path, max_mb, attempts=4):
    """Download url to path, unless it is already there. Returns path.

    The size is checked against max_mb while the data streams in (some servers
    do not answer HEAD requests, so we cannot rely on asking first). The data
    goes to a .part file that is renamed at the end, so an interrupted download
    is never mistaken for a complete one. A dropped connection is retried a
    few times with a growing pause: when fetching hundreds of small files in a
    row, the occasional reset is normal & should not abort the whole run.
    """
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            _download_once(url, path, max_mb)
            return path
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            # HTTPError (404, 403, ...) is a URLError too, but retrying will
            # not fix a missing file, so let it through at once.
            if isinstance(e, urllib.error.HTTPError) or attempt == attempts:
                raise
            time.sleep(3 * attempt)
    return path


def _download_once(url, path, max_mb):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r:
        declared = r.headers.get("Content-Length")
        if declared is not None:
            check_size(int(declared), max_mb)
        got = 0
        with open(path + ".part", "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                got += len(chunk)
                check_size(got, max_mb)
                f.write(chunk)
    if declared is not None and got != int(declared):
        raise ConnectionError(f"download incomplete for {url}: got {got} of {declared} bytes")
    os.replace(path + ".part", path)


class HttpRangeFile(io.RawIOBase):
    """A read-only "file" whose bytes live at a URL, fetched on demand.

    `zipfile.ZipFile` only needs read / seek / tell. Each read becomes one HTTP
    request with a Range header, so opening a 5 GB zip to pull out a 2 KB label
    file transfers a few hundred kilobytes, not 5 GB.

    `fetch` is the function that actually gets bytes: fetch(start, end) returns
    bytes start..end inclusive. It is a parameter so the tests can swap in a
    local byte string & run without the network.
    """

    def __init__(self, url=None, fetch=None, size=None):
        self.pos = 0
        self.bytes_fetched = 0   # running total, so callers can report the cost
        if fetch is not None:
            self._fetch, self.size = fetch, size
            return
        # Ask for one byte: the reply's Content-Range header ("bytes 0-0/12345")
        # gives the total size & proves the server supports ranges. Redirects
        # are followed here once & the final URL is reused for later requests.
        req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            content_range = r.headers.get("Content-Range")
            if r.status != 206 or not content_range:
                raise OSError(f"{url}: server does not support range requests")
            self.size = int(content_range.split("/")[1])
            final_url = r.geturl()

        def http_fetch(start, end):
            rq = urllib.request.Request(
                final_url, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(rq, timeout=120) as resp:
                return resp.read()

        self._fetch = http_fetch

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            self.pos = offset
        elif whence == os.SEEK_CUR:
            self.pos += offset
        else:  # os.SEEK_END: offset is negative or zero, counted from the end
            self.pos = self.size + offset
        return self.pos

    def readinto(self, buffer):
        want = min(len(buffer), self.size - self.pos)
        if want <= 0:
            return 0
        data = self._fetch(self.pos, self.pos + want - 1)
        buffer[:len(data)] = data
        self.pos += len(data)
        self.bytes_fetched += len(data)
        return len(data)


def open_remote_zip(url):
    """Open a zip that lives at a URL. Returns (zipfile.ZipFile, HttpRangeFile).

    The BufferedReader groups zipfile's many tiny reads into 1 MB requests.
    """
    raw = HttpRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20)), raw


def fetch_zip_members(url, members, out_dir, max_member_mb=50):
    """Copy chosen files out of a remote zip into out_dir, skipping ones we have.

    members maps the path inside the zip to the path under out_dir to write.
    Returns the list of local paths. A member bigger than max_member_mb is
    refused: this function is for label files, not for image or video archives.
    """
    todo = {m: os.path.join(out_dir, rel) for m, rel in members.items()}
    missing = {m: p for m, p in todo.items() if not os.path.exists(p)}
    if missing:
        zf, raw = open_remote_zip(url)
        with zf:
            for member, path in missing.items():
                check_size(zf.getinfo(member).file_size, max_member_mb)
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                with zf.open(member) as src, open(path + ".part", "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(path + ".part", path)
        print(f"fetched {len(missing)} file(s) from a {raw.size / 1e6:.0f} MB zip "
              f"using {raw.bytes_fetched / 1e6:.2f} MB of transfer")
    return list(todo.values())
