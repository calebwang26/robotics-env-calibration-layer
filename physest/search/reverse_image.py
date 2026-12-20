"""Reverse image search (tracker item B28): photo -> web pages showing that photo.

Why it exists: search.py starts from words, & an object with no brand or logo
has no words that single it out. On the held-out test none of the 6 unbranded
objects had the right page among its candidates. This step sends the photo
itself to Google Cloud Vision's "web detection", which answers with pages
whose images match it. pipeline.py can add those pages to the ones the text
search found; it is OFF unless `reverse_image=True`.

Official docs, read on 2026-12-20:
    what it returns   https://docs.cloud.google.com/vision/docs/detecting-web
    request format    https://docs.cloud.google.com/vision/docs/reference/rest/v1/images/annotate
    response fields   https://docs.cloud.google.com/vision/docs/reference/rest/v1/AnnotateImageResponse
    API key allowed   https://docs.cloud.google.com/vision/docs/request
    key in a header   https://docs.cloud.google.com/docs/authentication/api-keys-use
    size limits       https://docs.cloud.google.com/vision/quotas
    price             https://cloud.google.com/vision/pricing
    what Google keeps https://docs.cloud.google.com/vision/docs/data-usage

What comes back, & what is used:

  pagesWithMatchingImages   each becomes a Candidate: its address, title & the
                            matching image addresses. Pages with a full match
                            (the same picture, perhaps resized) go first.
  bestGuessLabels,          Google's guess at what the photo shows. Joined into
  webEntities               the snippet, which only orders the reading & is
                            never read as a source of specs.
  visuallySimilarImages     not used: these are addresses of picture files,
                            with no page to read. A phone photo of a plain
                            object may get only these, & so no candidates.

Before a photo is sent it is rebuilt from its pixels (clean_photo), so the
location, time, camera & any comment stored in the file stay here.

The API key is read from GOOGLE_CLOUD_VISION_API_KEY & sent in the
`x-goog-api-key` header. It is never put in an address, the cache, the ledger
or an error message.

Google spend has its own ledger, <cache dir>/google_usage.jsonl, so that it
never mixes with the Anthropic totals in usage.jsonl (ledger.py).
"""

import base64
import hashlib
import html
import http.client
import io
import json
import os
import re
import urllib.error
import urllib.request

from PIL import Image, ImageOps

from physest.search.cache import now_iso
from physest.search.search import dedupe, is_blocked
from physest.search.types import Candidate

ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
KEY_VARIABLE = "GOOGLE_CLOUD_VISION_API_KEY"
TIMEOUT_S = 60

STEP = "reverse_image"
# Stands where the cache expects a model name. Change it if the request
# changes in a way that should invalidate saved answers.
SERVICE = "google-vision-web-detection-v1"
# `Candidate.query` of every page found this way: how the trace tells them apart.
QUERY_LABEL = "(reverse image search)"

MAX_RESULTS = 20  # Google's default is 10; the price is per photo, not per result
# A JSON request may be 10 MB at most & base64 makes a file 4/3 bigger, so the
# file itself must stay under 7.5 MB, less a little for the rest of the JSON.
MAX_IMAGE_BYTES = 7_400_000

# $3.50 per 1,000 photos after the first 1,000 units of a month, which are
# free. The ledger ignores the free ones, so it can only overstate the bill.
# The price page doesn't say whether failed requests are billed, so they are
# counted too.
USD_PER_PHOTO = 3.50 / 1000
LEDGER_NAME = "google_usage.jsonl"


class ReverseImageError(RuntimeError):
    """This photo got no usable answer. The message says why, without the key."""


class MissingKeyError(RuntimeError):
    """The step was turned on but no usable API key is set. Not a
    ReverseImageError on purpose: the pipeline carries on after one of those,
    but a missing key should stop the run."""


# ---- the Google ledger -----------------------------------------------------------
def ledger_path(cache_dir):
    return os.path.join(str(cache_dir), LEDGER_NAME)


def record_call(cache_dir, image_sha256, status):
    """Append one line for one request sent. `status` is the HTTP status, or
    0 if no answer came back."""
    entry = {"time": now_iso(), "provider": "google", "step": STEP, "service": SERVICE,
             "image_sha256": image_sha256, "status": status, "cost_usd": USD_PER_PHOTO}
    os.makedirs(str(cache_dir), exist_ok=True)
    with open(ledger_path(cache_dir), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def read_ledger(cache_dir):
    """All lines, oldest first. Empty list if nothing was sent."""
    p = ledger_path(cache_dir)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def total(cache_dir, since=0):
    """Requests & estimated dollars, skipping the `since` earliest lines."""
    entries = read_ledger(cache_dir)[since:]
    return {"requests": len(entries), "cost_usd": sum(e["cost_usd"] for e in entries)}


def format_total(t):
    """One line a person can read."""
    return (f"Google Cloud Vision (separate from the Anthropic spend): {t['requests']} requests, "
            f"about ${t['cost_usd']:.4f} before the monthly free units")


# ---- the photo --------------------------------------------------------------------
def clean_photo(data):
    """The same picture as a new file with no metadata: no GPS, time, camera
    name, comment or embedded thumbnail. Raises ReverseImageError if the bytes
    can't be read as a picture, so that nothing unchecked is ever sent.

    A phone often saves a turned picture plus a note saying how to turn it
    back. That note is metadata too, so the turn is applied to the pixels
    first. The colour profile stays: without it the colours would shift, & it
    describes a colour space, not a person or a place.

    PNG & GIF stay lossless (PNG); the rest become a high-quality JPEG.
    """
    try:
        with Image.open(io.BytesIO(data)) as im:
            kind, profile = im.format, im.info.get("icc_profile")
            im = ImageOps.exif_transpose(im)
            see_through = im.has_transparency_data
            if see_through:
                im = im.convert("RGBA")
            elif im.mode not in ("RGB", "L"):
                # A profile describes the old mode (CMYK, say), so it goes too.
                profile = profile if im.mode == "P" else None
                im = im.convert("RGB")
            im.info = {}  # Pillow writes some of these back out, comments for one
            out = io.BytesIO()
            if see_through or kind in ("PNG", "GIF"):
                im.save(out, "PNG", icc_profile=profile)
            else:
                im.save(out, "JPEG", quality=92, icc_profile=profile)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise ReverseImageError(f"photo can't be read as a picture, so it was not sent "
                                f"({type(e).__name__})") from None
    return out.getvalue()


# ---- the request ------------------------------------------------------------------
def api_key():
    """The key from the environment. Raises MissingKeyError, never showing it."""
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if not key:
        raise MissingKeyError(
            f"reverse image search is on but {KEY_VARIABLE} is not set. Put it in .env & run "
            "with `uv run --env-file .env ...`, or turn the step off.")
    if not re.fullmatch(r"[\x21-\x7e]+", key):
        # Python's HTTP library would refuse it with an error that quotes it.
        raise MissingKeyError(f"{KEY_VARIABLE} has a space or another character that "
                              "can't be part of a key")
    return key


def build_request(image_bytes):
    """The JSON body for one photo."""
    return {"requests": [{
        "image": {"content": base64.standard_b64encode(image_bytes).decode("ascii")},
        "features": [{"type": "WEB_DETECTION", "maxResults": MAX_RESULTS}],
    }]}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Treat a redirect as an error: following it would send the key along."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def http_post(url, headers, body):
    """One POST. Returns (status, response bytes), for error statuses too.
    Raises OSError when no answer came back."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=TIMEOUT_S) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _ask_google(image_bytes, digest, cache_dir, post):
    """Send one photo & return its AnnotateImageResponse as a dict."""
    key = api_key()

    def fail(why):
        # Google's own messages can quote the key ("Consumer 'api_key:...'").
        # `from None` keeps the original error out of the traceback as well.
        raise ReverseImageError("Google Cloud Vision: " + why.replace(key, "[key]")) from None

    headers = {"Content-Type": "application/json; charset=utf-8", "x-goog-api-key": key}
    body = json.dumps(build_request(image_bytes)).encode("utf-8")
    status, raw = 0, b""
    try:
        status, raw = post(ENDPOINT, headers, body)
    except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, a cut-off reply
        fail(f"no answer ({type(e).__name__}: {e})")
    finally:
        record_call(cache_dir, digest, status)  # whatever happened, it was sent

    try:
        answer = json.loads(raw)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        fail(f"HTTP {status}, & the answer is not a JSON object")
    if status != 200:
        fail(f"HTTP {status}: {(answer.get('error') or {}).get('message', 'no message')}")
    results = answer.get("responses")
    if not results:
        fail("the answer holds no result")
    if results[0].get("error"):  # a per-photo failure inside an HTTP 200
        fail(results[0]["error"].get("message", "error without a message"))
    return results[0]


# ---- the answer ------------------------------------------------------------------
def parse_response(response, retrieved_at="", blocked_domains=()):
    """One photo's response -> Candidates, full matches first, blocked sites
    removed (both pages & image addresses)."""
    web = response.get("webDetection") or {}

    def urls(images):
        return [i["url"] for i in images or []
                if i.get("url") and not is_blocked(i["url"], blocked_domains)]

    guesses = [g["label"] for g in web.get("bestGuessLabels") or [] if g.get("label")]
    entities = [e["description"] for e in web.get("webEntities") or [] if e.get("description")]
    hint = "; ".join(part for part in (
        "best guess: " + ", ".join(guesses) if guesses else "",
        "related: " + ", ".join(entities[:5]) if entities else "") if part)

    full, partial = [], []
    for page in web.get("pagesWithMatchingImages") or []:
        url = page.get("url") or ""
        if not url or is_blocked(url, blocked_domains):
            continue
        # The docs warn that a title "may contain HTML markups".
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", "", page.get("pageTitle") or "")).split())
        same = page.get("fullMatchingImages")
        (full if same else partial).append(Candidate(
            url=url, title=title, snippet=hint,
            image_urls=tuple(urls(same) + urls(page.get("partialMatchingImages"))),
            query=QUERY_LABEL, retrieved_at=retrieved_at))
    return full + partial


def reverse_image_search(image_paths, cache, blocked_domains=(), post=None, errors=None):
    """Look every photo up (one billed unit each) & return de-duplicated Candidates.

    cache   the shared Cache. An answer is saved under the hash of the photo
            file as given, not of the cleaned copy that is sent: the copy's
            bytes could change with the version of the imaging library. A
            failure is not saved, so a rerun asks again. A saved answer
            needs no key.
    post    `post(url, headers, body) -> (status, bytes)`; tests pass a fake
    errors  optional list; a photo that failed adds a message & is skipped
    """
    found = []
    for path in image_paths:
        with open(path, "rb") as f:
            data = f.read()
        digest = hashlib.sha256(data).hexdigest()
        inputs = {"image_sha256": digest, "feature": "WEB_DETECTION", "max_results": MAX_RESULTS}

        def ask():  # runs at once, & only if there is no saved answer
            clean = clean_photo(data)
            if len(clean) > MAX_IMAGE_BYTES:
                raise ReverseImageError(f"photo is {len(clean) / 1e6:.1f} MB, over the "
                                        f"{MAX_IMAGE_BYTES / 1e6:.1f} MB limit")
            return _ask_google(clean, digest, cache.root, post or http_post)

        try:
            record, _hit = cache.call(STEP, SERVICE, inputs, inputs, ask)
        except ReverseImageError as e:
            if errors is not None:
                errors.append(f"reverse image search: {e}")
            continue
        found += parse_response(record["response"], record.get("created_at", ""), blocked_domains)
    return dedupe(found)
