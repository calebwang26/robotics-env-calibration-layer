"""Usage ledger: a running record of what the search layer has spent.

Every REAL API request (never a cache hit) appends one line to
<cache dir>/usage.jsonl with the tokens & web searches it used. JSON-lines
means one JSON object per line, so the file can be appended to forever &
read back line by line.

`total()` adds the lines up & turns them into estimated US dollars using the
PRICES table below. It is an estimate: the bill in the Claude Console is the
truth.

Prices were copied on 2026-12-19 from
    https://platform.claude.com/docs/en/about-claude/pricing
To update: edit PRICES / WEB_SEARCH_USD_PER_SEARCH & the date above.
"""

import json
import os
import threading

from physest.search.cache import now_iso

LEDGER_NAME = "usage.jsonl"
_WRITING = threading.Lock()     # one line at a time: on Windows, threads appending together can lose a line

# US dollars per million tokens. "cache_write" is the 5-minute prompt-cache
# write price & "cache_read" the cache-hit price (prompt caching is an API
# feature unrelated to our on-disk cache; we don't use it yet, but the API
# reports those token counts separately so they are priced separately).
PRICES = {
    "claude-haiku-5-5":  {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.10},
    "claude-opus-5-5":   {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20},
}
# Claude Haiku 5.5 charges more for a request whose prompt (all input tokens,
# cached or not) is over 100,000 tokens. The other models have one price.
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICES = {
    "claude-haiku-5-5": {"input": 0.50, "output": 2.50, "cache_write": 0.625, "cache_read": 0.05},
}
# Server-side web search: $10 per 1,000 searches, on top of tokens. A search
# that fails with an error is not billed. Web fetch has no extra charge: the
# fetched page text is simply billed as input tokens.
WEB_SEARCH_USD_PER_SEARCH = 10.0 / 1000


def usage_fields(usage):
    """Pull the numbers we bill on out of an API response's `usage` dict."""
    usage = usage or {}
    server = usage.get("server_tool_use") or {}
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
        "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
        "web_search_requests": int(server.get("web_search_requests") or 0),
        "web_fetch_requests": int(server.get("web_fetch_requests") or 0),
    }


def cost_usd(model, entry):
    """Estimated dollars for one ledger entry. Raises on an unpriced model.

    Raising (instead of guessing $0) is deliberate: a silent zero would make
    the spend report wrong without anyone noticing.
    """
    if model not in PRICES:
        raise KeyError(f"no price for model '{model}': add it to PRICES in "
                       "physest/search/ledger.py from the pricing page")
    prompt = (entry["input_tokens"] + entry["cache_creation_input_tokens"]
              + entry["cache_read_input_tokens"])
    price = PRICES[model]
    if prompt > LONG_PROMPT_TOKENS and model in LONG_PROMPT_PRICES:
        price = LONG_PROMPT_PRICES[model]
    tokens = (entry["input_tokens"] * price["input"]
              + entry["output_tokens"] * price["output"]
              + entry["cache_creation_input_tokens"] * price["cache_write"]
              + entry["cache_read_input_tokens"] * price["cache_read"]) / 1e6
    return tokens + entry["web_search_requests"] * WEB_SEARCH_USD_PER_SEARCH


def ledger_path(cache_dir):
    return os.path.join(str(cache_dir), LEDGER_NAME)


def record(cache_dir, step, model, usage, key=""):
    """Append one real API request to the ledger & return the entry."""
    entry = {"time": now_iso(), "step": step, "model": model, "key": key}
    entry.update(usage_fields(usage))
    os.makedirs(str(cache_dir), exist_ok=True)
    with _WRITING, open(ledger_path(cache_dir), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read(cache_dir):
    """All ledger entries, oldest first. Empty list if nothing was spent."""
    p = ledger_path(cache_dir)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def total(cache_dir, since=0):
    """Sum the ledger: requests, tokens, searches & estimated dollars.

    `since` skips that many earliest entries, so a caller can note
    len(read(dir)) before a run & get the cost of just that run after.
    """
    out = {"requests": 0, "input_tokens": 0, "output_tokens": 0,
           "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
           "web_search_requests": 0, "web_fetch_requests": 0, "cost_usd": 0.0}
    for entry in read(cache_dir)[since:]:
        out["requests"] += 1
        for k in out:
            if k not in ("requests", "cost_usd"):
                out[k] += entry.get(k, 0)
        out["cost_usd"] += cost_usd(entry["model"], {**usage_fields(None), **entry})
    return out


def format_total(t):
    """One line a person can read."""
    return (f"{t['requests']} API requests, {t['input_tokens']:,} input & "
            f"{t['output_tokens']:,} output tokens, {t['web_search_requests']} web "
            f"searches, {t['web_fetch_requests']} page fetches: "
            f"about ${t['cost_usd']:.4f}")
