"""On-disk cache for every model call & web search in the search layer.

Why it exists: each call to the Claude API costs money & can return something
different tomorrow (search results change). Saving every request & response
means a rerun costs nothing & an experiment can be reproduced exactly.

How it works: one plain JSON file per call, at

    <root>/<step>/<key>.json

where <key> is a hash of (step, model, inputs). Same inputs -> same file ->
the saved response is returned & the API is never contacted. Each file holds
the full request parameters, the full response & a timestamp, so it can be
read by a person.

The default root, data/search_cache/, is covered by the `data/` rule in
.gitignore: cached pages & results must never be committed.

Three modes:
  normal   use a saved response if there is one, otherwise make the call.
  refresh  ignore saved responses, make the call & overwrite (--no-cache).
  offline  never make a call; raise CacheMiss if nothing is saved. Tests use
           this with a temporary directory so they can't touch the network.
"""

import hashlib
import json
import os
from datetime import datetime, timezone

DEFAULT_CACHE_DIR = os.path.join("data", "search_cache")


class CacheMiss(Exception):
    """Offline mode was asked for something that isn't saved on disk."""


def now_iso():
    """Current time as ISO 8601 text in UTC, e.g. 2026-12-19T10:30:00+00:00."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cache_key(step, model, inputs):
    """Stable hash of what was asked.

    `inputs` must be JSON-serialisable. sort_keys makes the text (& so the
    hash) the same no matter what order a dict was built in.
    """
    text = json.dumps({"step": step, "model": model, "inputs": inputs},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Cache:
    """A folder of saved calls. See the module docstring for the modes."""

    def __init__(self, root=DEFAULT_CACHE_DIR, refresh=False, offline=False):
        if refresh and offline:
            raise ValueError("refresh & offline contradict each other: "
                             "refresh must call the API, offline must not")
        self.root = str(root)
        self.refresh = refresh
        self.offline = offline

    def path(self, step, key):
        return os.path.join(self.root, step, key + ".json")

    def get(self, step, model, inputs):
        """The saved record for these inputs, or None."""
        p = self.path(step, cache_key(step, model, inputs))
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def put(self, step, model, inputs, request, response):
        """Save one call & return the record that was written."""
        key = cache_key(step, model, inputs)
        record = {
            "key": key,
            "step": step,
            "model": model,
            "created_at": now_iso(),
            "inputs": inputs,      # what the key was computed from
            "request": request,    # the full parameters sent to the API
            "response": response,  # everything that came back
        }
        p = self.path(step, key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        # Write to a temporary file & rename, so a crash mid-write can never
        # leave a half-written file that later looks like a valid cache hit.
        tmp = p + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
        return record

    def call(self, step, model, inputs, request, fn):
        """Return (record, was_cache_hit). `fn()` makes the real call.

        `fn` is only run on a miss (or always in refresh mode) & must return a
        JSON-serialisable response.
        """
        if not self.refresh:
            record = self.get(step, model, inputs)
            if record is not None:
                return record, True
        if self.offline:
            raise CacheMiss(
                f"offline mode: no saved '{step}' call for these inputs under "
                f"{self.root} (key {cache_key(step, model, inputs)[:12]}...)")
        response = fn()
        return self.put(step, model, inputs, request, response), False
