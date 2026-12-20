"""Step B3, search: ObjectDescription -> candidate product pages.

Each of the description's text queries is run through Claude's server-side
web search tool: we send one API request per query, Anthropic's servers run
the search & hand the results to the model, & the whole exchange comes back
in one response. Docs:
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool

Where each Candidate field comes from:

  url, title   the search engine's own result list in the response (NOT text
               the model typed), so a URL can't be made up by the model.
  page_text    the web fetch tool: the model may open a few of the results
               & the readable text of each page is returned to us.
  snippet      the search engine's result text is encrypted in the API
               response, so the model is asked to write one short factual
               summary per result as JSON. Treat a snippet as a hint, not
               evidence: step B5 must quote page_text.

Cost (2026-12-19): $0.01 per search plus tokens; search results & fetched
pages count as input tokens. Fetching pages has no extra fee. The ledger
(ledger.py) records every request.

Blocked domains: evaluation on ABO (Amazon's own listings) must not be
allowed to simply find the source listing, so `blocked_domains` is enforced
twice: it is sent to the API so the search engine drops those sites, & every
URL that comes back is checked again here.

Reverse image search is not done here: the API has no such tool. It is a
separate, optional step (reverse_image.py).
"""

import fnmatch
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text
from physest.search.types import Candidate, ObjectDescription

DEFAULT_MODEL = "claude-haiku-5-5"  # cheapest; it only has to run a search & summarise
MAX_TOKENS = 6000

# Tool versions, from the docs linked above. "allowed_callers": ["direct"]
# (set in build_request) makes the model call the tools itself, so the raw
# result blocks appear in the response for us to read. Without it these
# versions run searches inside a hidden code sandbox first.
WEB_SEARCH_TOOL = "web_search_20260318"
WEB_FETCH_TOOL = "web_fetch_20260318"

DEFAULT_MAX_QUERIES = 2          # each query is one paid search
DEFAULT_FETCH_PAGES = 2          # pages opened per query for page_text
MAX_CONTENT_TOKENS = 5000        # cap on each fetched page (each token is billed)
MAX_PAGE_TEXT_CHARS = 20000      # cap on what we keep per page
MAX_SNIPPET_CHARS = 400

# Amazon's own sites & link shorteners, for evaluation on ABO:
#     search(description, blocked_domains=AMAZON_DOMAINS)
# "amazon.*" means amazon.com, amazon.co.uk, amazon.de & so on.
AMAZON_DOMAINS = ("amazon.*", "amzn.to", "amzn.com", "a.co",
                  "media-amazon.com", "ssl-images-amazon.com")

# Shops that re-publish Amazon listings word for word. Seen in the first smoke
# test (2026-12-19): desertcart returned the source listing of an ABO product
# with Amazon itself blocked. This list is a start, NOT complete: an
# evaluation on ABO should block these too & check candidates for more.
AMAZON_MIRROR_DOMAINS = ("desertcart.*",)

# The API takes plain domains only (no "*" in the domain), so a pattern like
# "amazon.*" is sent as one entry per ending below. The check on our side
# (is_blocked) uses the pattern itself & so also catches endings not listed.
COMMON_TLDS = ("com", "co.uk", "de", "fr", "it", "es", "ca", "com.au", "co.jp",
               "in", "com.mx", "com.br", "nl", "se", "pl", "sg", "ae", "sa",
               "com.tr", "eg", "cn", "com.be", "ie", "co.za")

# Query-string keys that only track where a click came from. Two URLs that
# differ only in these are the same page.
TRACKING_PARAMS = {"gclid", "fbclid", "msclkid", "srsltid", "ref", "ref_", "mc_cid", "mc_eid"}

# The model's summary of the results. The API guarantees this shape.
SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "url": {"type": "string",
                            "description": "A result URL, copied exactly from the search results."},
                    "snippet": {"type": "string",
                                "description": "1-2 factual sentences: what the page offers, "
                                               "with any weight or dimensions it states."},
                },
                "required": ["url", "snippet"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["results"],
    "additionalProperties": False,
}

PROMPT = """\
We are trying to find the product page for one specific physical object, to \
look up its weight & dimensions.

What is known about the object:
{description}

Do exactly this:
1. Call web_search once, with exactly this query: {query}
{fetch_step}
Then answer with JSON only: one entry in "results" per search result, in the \
order returned. For each, copy its URL exactly & write a snippet of 1-2 \
factual sentences saying what the page offers (product name, brand, seller \
or type of page) plus any weight or dimensions you saw for it. Do not add \
URLs that were not in the search results. If the search returned nothing, \
answer with an empty list."""

FETCH_STEP = """\
2. Call web_fetch on the {n} results most likely to be a page about this \
exact product (same brand, name & size), preferring manufacturer & shop \
pages that list specifications. Skip forums, videos, image pages & category \
listings. Fetch none only if no result is about this product at all."""


def host_of(url):
    """Lower-case host name of a URL, without port; "" if there isn't one."""
    try:
        host = (urlsplit(url if "//" in url else "//" + url).hostname or "").lower()
    except ValueError:
        return ""
    # A real host is letters, digits, dots & hyphens with at least one dot.
    return host if re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", host) else ""


def is_blocked(url, blocked_domains):
    """True if the URL's site is covered by any blocked entry.

    An entry covers the domain itself & every subdomain, so "amazon.com"
    blocks www.amazon.com. "*" matches anything: "amazon.*" blocks
    amazon.co.uk & smile.amazon.de. A URL with no readable host is blocked,
    because we can't show it is allowed.
    """
    host = host_of(url)
    if not host:
        return True
    labels = host.split(".")
    # Every "tail" of the host: www.amazon.co.uk -> www.amazon.co.uk,
    # amazon.co.uk, co.uk, uk. A blocked entry matching any tail blocks it.
    tails = [".".join(labels[i:]) for i in range(len(labels))]
    for entry in blocked_domains:
        pattern = host_of(entry) if "/" in entry else entry.strip().lower().lstrip(".")
        if pattern and any(fnmatch.fnmatchcase(t, pattern) for t in tails):
            return True
    return False


def api_blocked_domains(blocked_domains):
    """The block list in the form the API accepts: plain domains, no wildcards.

    "name.*" is expanded over COMMON_TLDS. Any other wildcard pattern can't be
    expressed to the API & is enforced only by is_blocked on our side.
    """
    out = []
    for entry in blocked_domains:
        entry = entry.strip().lower().lstrip(".")
        if entry.endswith(".*") and "*" not in entry[:-2]:
            out.extend(f"{entry[:-2]}.{tld}" for tld in COMMON_TLDS)
        elif "*" not in entry and entry:
            out.append(entry)
    return sorted(set(out))


def normalize_url(url):
    """A canonical form used ONLY to decide whether two URLs are the same page.

    Lower-cases the scheme & host, drops "www.", the #fragment, tracking
    parameters & a trailing slash, treats http & https as the same & sorts
    the remaining parameters.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    params = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                    if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_"))
    path = parts.path.rstrip("/")
    return urlunsplit(("https", host, path, urlencode(params), ""))


def dedupe(candidates):
    """Drop repeats of the same page, keeping the first (best-ranked) one.

    If a later repeat carries something the first lacks (usually page_text,
    when only the second query's request fetched that page), it is merged in.
    """
    by_key = {}
    for c in candidates:
        key = normalize_url(c.url)
        if key not in by_key:
            by_key[key] = c
            continue
        first = by_key[key]
        by_key[key] = Candidate(
            url=first.url,
            title=first.title or c.title,
            snippet=first.snippet or c.snippet,
            page_text=first.page_text or c.page_text,
            image_urls=first.image_urls or c.image_urls,
            query=first.query,
            retrieved_at=first.retrieved_at,
        )
    return list(by_key.values())


def describe_for_prompt(d: ObjectDescription):
    """The description as a few plain lines for the search prompt."""
    lines = [f"- category: {d.category}"]
    if d.brand:
        lines.append(f"- brand: {d.brand}")
    if d.model_text:
        lines.append(f"- printed text / model: {d.model_text}")
    if d.materials:
        lines.append(f"- materials: {', '.join(d.materials)}")
    if d.features:
        lines.append(f"- features: {'; '.join(d.features)}")
    return "\n".join(lines)


def build_request(description, query, blocked_domains=(), fetch_pages=DEFAULT_FETCH_PAGES,
                  model=DEFAULT_MODEL):
    """Keyword arguments for messages.create for ONE query."""
    api_blocked = api_blocked_domains(blocked_domains)
    search_tool = {"type": WEB_SEARCH_TOOL, "name": "web_search",
                   "max_uses": 1,                   # one paid search per request
                   "allowed_callers": ["direct"]}
    tools = [search_tool]
    if fetch_pages > 0:
        tools.append({"type": WEB_FETCH_TOOL, "name": "web_fetch",
                      "max_uses": fetch_pages,
                      "max_content_tokens": MAX_CONTENT_TOKENS,
                      "allowed_callers": ["direct"]})
    if api_blocked:
        for tool in tools:
            tool["blocked_domains"] = api_blocked
    fetch_step = FETCH_STEP.format(n=fetch_pages) if fetch_pages > 0 else ""
    prompt = PROMPT.format(description=describe_for_prompt(description),
                           query=json.dumps(query), fetch_step=fetch_step)
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "tools": tools,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
    }


def _model_snippets(response):
    """{normalised url: snippet} from the model's JSON answer; {} if unusable.

    The snippet is a convenience, so a missing or broken answer (for example
    a turn cut off by max_tokens) loses snippets but never the candidates.
    """
    try:
        data = json.loads(final_text(response))
        items = data["results"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}
    out = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("url"), str):
            snippet = " ".join(str(item.get("snippet") or "").split())
            out.setdefault(normalize_url(item["url"]), snippet[:MAX_SNIPPET_CHARS])
    return out


def parse_response(response, query, retrieved_at="", blocked_domains=()):
    """Turn one search response into Candidates (blocked sites removed).

    Returns (candidates, errors); errors are tool error codes such as
    "max_uses_exceeded", reported by the API inside a normal response.
    """
    results, pages, errors = [], {}, []
    for block in response.get("content") or []:
        kind, content = block.get("type"), block.get("content")
        if kind == "web_search_tool_result":
            # A list of results on success; a single error object on failure.
            if isinstance(content, list):
                results.extend(r for r in content if r.get("type") == "web_search_result")
            elif isinstance(content, dict):
                errors.append(f"web_search: {content.get('error_code', 'unknown error')}")
        elif kind == "web_fetch_tool_result" and isinstance(content, dict):
            if content.get("type") != "web_fetch_result":
                errors.append(f"web_fetch: {content.get('error_code', 'unknown error')}")
                continue
            document = content.get("content") or {}
            source = document.get("source") or {}
            # Only keep readable text. A fetched PDF arrives as base64 bytes,
            # which is not page text.
            if source.get("type") == "text" and isinstance(source.get("data"), str):
                pages[normalize_url(content.get("url", ""))] = (
                    source["data"][:MAX_PAGE_TEXT_CHARS], document.get("title") or "")

    snippets = _model_snippets(response)
    candidates = []
    for r in results:
        url = r.get("url") or ""
        if not url or is_blocked(url, blocked_domains):
            continue
        key = normalize_url(url)
        page_text, page_title = pages.get(key, ("", ""))
        candidates.append(Candidate(
            url=url,
            title=r.get("title") or page_title,
            snippet=snippets.get(key, ""),
            page_text=page_text,
            query=query,
            retrieved_at=retrieved_at,
        ))
    return candidates, errors


def search(description: ObjectDescription, blocked_domains=(), max_queries=DEFAULT_MAX_QUERIES,
           fetch_pages=DEFAULT_FETCH_PAGES, model=DEFAULT_MODEL, cache=None, client=None,
           errors=None):
    """Run the description's best queries & return de-duplicated Candidates.

    blocked_domains  sites that must not appear, e.g. AMAZON_DOMAINS.
    max_queries      how many of description.search_queries to run (one paid
                     search each), best first.
    fetch_pages      pages the model may open per query to fill page_text;
                     0 turns fetching off.
    errors           optional list; tool error messages are appended to it.
    """
    cache = cache if cache is not None else Cache()
    blocked_domains = tuple(blocked_domains)
    found = []
    for query in description.search_queries[:max_queries]:
        request = build_request(description, query, blocked_domains, fetch_pages, model)
        record, _hit = call_claude("search", request, cache, client)
        candidates, errs = parse_response(record["response"], query,
                                          record.get("created_at", ""), blocked_domains)
        found.extend(candidates)
        if errors is not None:
            errors.extend(f"{query!r}: {e}" for e in errs)
    return dedupe(found)
