"""The one place where the search layer talks to the Claude API.

describe.py (B2) & search.py (B3) both build a request & hand it to
`call_claude` here, which

  1. looks in the on-disk cache first (cache.py), so a repeat costs nothing;
  2. on a miss, sends the request with the official `anthropic` SDK;
  3. writes tokens & searches used to the usage ledger (ledger.py);
  4. saves the request & response to the cache.

The API key is read from the environment (ANTHROPIC_API_KEY) by the SDK
itself. Nothing in this repo reads, stores or prints it. Run with
`uv run --env-file .env ...` to put the key in the environment.

Tests pass a fake `client`, so they never need a key or the network.
"""

import copy
import hashlib
import json

from physest.search import ledger

# A request that uses server-side tools (web search, web fetch) can come back
# "paused" on a long turn; we send it back to let it finish. This caps how
# many times, so a misbehaving turn can't loop (& bill) forever.
MAX_RESUMES = 3


def default_client():
    """A real API client. The SDK reads ANTHROPIC_API_KEY from the environment."""
    import anthropic  # imported here so the rest of the layer loads without it
    return anthropic.Anthropic()


def _to_dict(response):
    """SDK response object (or a test's plain dict) -> plain JSON-safe dict."""
    if isinstance(response, dict):
        return response
    return json.loads(response.to_json())


def redact_images(request):
    """Copy of a request with each image's bytes replaced by their hash.

    Base64 image data is large & is a copy of a file we already have, so the
    cache stores "sha256:<hash>" in its place. The hash still changes when
    the photo changes, which is what the cache key needs.
    """
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "base64" and isinstance(node.get("data"), str):
                digest = hashlib.sha256(node["data"].encode("ascii")).hexdigest()
                return {**node, "data": "sha256:" + digest}
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(v) for v in node]
        return node
    return walk(copy.deepcopy(request))


def call_claude(step, request, cache, client=None):
    """Send `request` (keyword arguments for messages.create) through the cache.

    Returns (record, was_cache_hit); record["response"] is the response as a
    dict & record["created_at"] is when it was really fetched.
    """
    model = request["model"]
    # The cache key covers the whole request (model, prompt, schema, tools,
    # blocked domains, ...), so changing any of them is a new entry.
    inputs = redact_images(request)

    def real_call():
        api = client if client is not None else default_client()
        messages = list(request["messages"])
        contents = []
        for _ in range(MAX_RESUMES + 1):
            raw = api.messages.create(**{**request, "messages": messages})
            response = _to_dict(raw)
            # One ledger line per real HTTP request, written straight away so
            # spending is recorded even if a later step fails.
            ledger.record(cache.root, step, model, response.get("usage"))
            contents.extend(response.get("content") or [])
            if response.get("stop_reason") != "pause_turn":
                break
            # Paused: send the assistant's content back unchanged (no extra
            # user message) & the server carries on where it stopped.
            content = raw["content"] if isinstance(raw, dict) else raw.content
            messages.append({"role": "assistant", "content": content})
        else:
            raise RuntimeError(f"'{step}' turn still paused after {MAX_RESUMES} resumes")
        # Keep the last response's metadata but the content of every part.
        return {**response, "content": contents}

    return cache.call(step, model, inputs, inputs, real_call)


def final_text(response):
    """The model's final answer text.

    A response is a list of blocks: thinking, text, tool calls, tool results.
    With tools the model may write a remark before searching ("I'll look
    that up"); the answer is the text that comes after the last tool block.
    """
    blocks = response.get("content") or []
    last_tool = -1
    for i, b in enumerate(blocks):
        kind = b.get("type", "")
        if kind.endswith("tool_use") or kind.endswith("tool_result"):
            last_tool = i
    return "".join(b.get("text", "") for b in blocks[last_tool + 1:]
                   if b.get("type") == "text")
