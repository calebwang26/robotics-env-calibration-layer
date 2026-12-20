"""Fetch one web page over plain HTTP & reduce it to readable text.

Why this exists: the search step (search.py) asks Claude's web-fetch tool for
the text of a few result pages, but that text is capped at about 5,000 tokens
per page & most results are not fetched at all. A product's spec table often
sits below that cut. So the pipeline (pipeline.py) fetches a page itself when
search's text is missing or looks cut off.

"Plain HTTP" means one ordinary GET request, like a browser's first request
but without running the page's JavaScript. Consequences worth knowing:

  * A page that fills in its specs with JavaScript after loading comes back
    without them.
  * Some shops refuse requests that don't come from a real browser (HTTP 403).
    That is reported as a failure, not worked around.

Every fetch goes through the shared on-disk cache (cache.py, step "fetch"),
so a rerun never contacts the site again & an experiment can be repeated on
exactly the same text. Fetching is free, so nothing is written to the ledger.
"""

import html
import http.client
import re
import urllib.error
import urllib.parse
import urllib.request

# A descriptive, generic client name: no personal or project details.
USER_AGENT = "Mozilla/5.0 (compatible; product-spec-research/0.1)"

TIMEOUT_S = 30
# Stop reading a response after this many bytes. Real product pages are 0.1
# to 2 MB of HTML; this only guards against being sent a huge file.
MAX_BYTES = 5_000_000

# The cache files a record under (step, model, inputs). A fetch has no model;
# this fixed label stands in, & doubles as a version: change it if
# html_to_text changes in a way that should invalidate saved pages.
FETCH_STEP = "fetch"
FETCH_VERSION = "plain-http-v1"


class FetchError(RuntimeError):
    """The page could not be fetched or is not a web page. Message says why."""


_BLOCK_END = r"(?i)<(br|/p|/div|/li|/tr|/h\d|/td|/th|/dt|/dd|/section)[^>]*>"


def html_to_text(page_html):
    """HTML -> (title, readable text).

    Drops scripts, styles & comments, turns the ends of block elements
    (paragraphs, table cells, list items) into line breaks, removes every
    remaining tag & collapses blank space. Crude but predictable: a spec
    table comes out as one label or value per line, which is what the spec
    extractor's patterns expect.
    """
    text = re.sub(r"(?is)<(script|style|noscript|svg|template)\b.*?</\1>", " ", page_html)
    text = re.sub(r"(?is)<!--.*?-->", " ", text)
    title = re.search(r"(?is)<title[^>]*>(.*?)</title>", text)
    text = re.sub(_BLOCK_END, "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    title_text = " ".join(html.unescape(title.group(1)).split()) if title else ""
    return title_text, text


def http_get(url):
    """One GET request. Returns the body as text. Raises FetchError."""
    if not url.lower().startswith(("http://", "https://")):
        raise FetchError(f"not an http(s) URL: {url!r}")
    # Search results sometimes carry a raw space or an accented letter in the
    # address ("/search?q=Alesto Amêndoas"), which the HTTP library refuses
    # outright. Percent-encode those; "%" stays, so an address that is
    # already encoded is not encoded twice.
    url = urllib.parse.quote(url, safe=":/?#[]@!$&'()*+,;=%~")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            kind = response.headers.get_content_type()
            # Only HTML & plain text are page text. A PDF or an image is not.
            if kind not in ("text/html", "application/xhtml+xml", "text/plain"):
                raise FetchError(f"not a web page (content type {kind})")
            body = response.read(MAX_BYTES + 1)
            charset = response.headers.get_content_charset() or "utf-8"
    except FetchError:
        raise
    except urllib.error.HTTPError as e:
        raise FetchError(f"HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise FetchError(f"{type(e).__name__}: {getattr(e, 'reason', e)}") from e
    except (ValueError, http.client.HTTPException) as e:
        # A malformed address or a broken reply: one unreadable page, never a
        # crash of the whole run.
        raise FetchError(f"{type(e).__name__}: {e}") from e
    if len(body) > MAX_BYTES:
        raise FetchError(f"page is larger than {MAX_BYTES:,} bytes")
    try:
        return body.decode(charset, errors="replace")
    except LookupError:  # the site named a character set Python doesn't know
        return body.decode("utf-8", errors="replace")


def fetch_page(url, cache, get=None):
    """Readable text of one page, through the cache.

    Returns (title, text). A failure is cached too (so a blocked site isn't
    retried on every rerun) & raised as FetchError each time.

    url    the page
    cache  the shared Cache; in offline mode an unsaved page raises CacheMiss
    get    the function that does the HTTP request, `get(url) -> html text`.
           Tests pass a fake; the default is http_get above.
    """
    get = get or http_get
    inputs = {"url": url}

    def real_fetch():
        try:
            title, text = html_to_text(get(url))
        except FetchError as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "title": title, "text": text}

    record, _hit = cache.call(FETCH_STEP, FETCH_VERSION, inputs, inputs, real_fetch)
    response = record["response"]
    if not response.get("ok"):
        raise FetchError(response.get("error", "unknown error"))
    return response["title"], response["text"]
