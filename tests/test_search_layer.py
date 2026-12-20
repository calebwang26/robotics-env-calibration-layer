"""Tests for the describe & search steps (B2, B3), their cache & the ledger.

Nothing here touches the network or needs an API key: a FakeClient stands in
for the Claude API & returns responses shaped like the real ones (the shapes
are copied from the API docs & from a real run).
"""

import json

import pytest

from physest.search import ledger
from physest.search.cache import Cache, CacheMiss, cache_key
from physest.search.describe import (DescribeError, build_request, describe,
                                     parse_description)
from physest.search.llm import call_claude, final_text, redact_images
from physest.search.run import main as run_main
from physest.search.search import (AMAZON_DOMAINS, api_blocked_domains, dedupe,
                                   is_blocked, normalize_url, parse_response, search)
from physest.search.types import Candidate, ObjectDescription, ObjectQuery

# ---------- fakes ----------

GOOD_DESCRIPTION = {
    "category": "fruit spread jar", "brand": "Acme", "model_text": "ORANGE 10 OZ",
    "materials": ["glass", "steel"], "features": ["black lid"],
    "search_queries": ["Acme orange marmalade 10 oz", "Acme marmalade jar"],
    "confidence": 0.8,
}


def text_response(payload, stop_reason="end_turn", usage=None):
    """A fake API response whose answer is `payload` as JSON text."""
    return {"stop_reason": stop_reason,
            "content": [{"type": "thinking", "thinking": ""},
                        {"type": "text", "text": json.dumps(payload)}],
            "usage": usage or {"input_tokens": 1000, "output_tokens": 200}}


def search_response(results, fetched=(), snippets=(), stop_reason="end_turn"):
    """A fake web-search response: tool call, result list, fetches, JSON answer."""
    content = [
        {"type": "text", "text": "I'll search for that."},
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
         "input": {"query": "q"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
         "content": [{"type": "web_search_result", "url": u, "title": t,
                      "encrypted_content": "xxx"} for u, t in results]},
    ]
    for url, text in fetched:
        content.append({"type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_2",
                        "content": {"type": "web_fetch_result", "url": url,
                                    "content": {"type": "document", "title": "Fetched",
                                                "source": {"type": "text",
                                                           "media_type": "text/plain",
                                                           "data": text}}}})
    content.append({"type": "text", "text": json.dumps(
        {"results": [{"url": u, "snippet": s} for u, s in snippets]})})
    return {"stop_reason": stop_reason, "content": content,
            "usage": {"input_tokens": 9000, "output_tokens": 500,
                      "server_tool_use": {"web_search_requests": 1,
                                          "web_fetch_requests": len(fetched)}}}


class FakeClient:
    """Stands in for anthropic.Anthropic(): hands out queued responses in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self  # so client.messages.create(...) works

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


@pytest.fixture
def photo(tmp_path):
    """A tiny file standing in for a photo (the fake API never decodes it)."""
    p = tmp_path / "obj.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg bytes")
    return str(p)


# ---------- cache ----------

def test_cache_key_is_stable_and_sensitive():
    a = cache_key("describe", "m", {"x": 1, "y": 2})
    assert a == cache_key("describe", "m", {"y": 2, "x": 1})  # dict order ignored
    assert a != cache_key("search", "m", {"x": 1, "y": 2})    # step matters
    assert a != cache_key("describe", "m2", {"x": 1, "y": 2})  # model matters
    assert a != cache_key("describe", "m", {"x": 1, "y": 3})   # inputs matter


def test_cache_miss_then_hit(tmp_path):
    cache = Cache(tmp_path)
    calls = []

    def fn():
        calls.append(1)
        return {"answer": 42}

    rec1, hit1 = cache.call("step", "m", {"q": "a"}, {"q": "a"}, fn)
    rec2, hit2 = cache.call("step", "m", {"q": "a"}, {"q": "a"}, fn)
    assert (hit1, hit2) == (False, True)
    assert len(calls) == 1  # the second time the function was not run
    assert rec2["response"] == {"answer": 42}
    # The saved file is plain JSON holding request, response & a timestamp.
    saved = json.loads((tmp_path / "step" / (rec1["key"] + ".json")).read_text())
    assert saved["request"] == {"q": "a"} and saved["created_at"] and saved["model"] == "m"


def test_cache_refresh_calls_again_and_overwrites(tmp_path):
    Cache(tmp_path).call("step", "m", {"q": "a"}, {}, lambda: {"v": 1})
    rec, hit = Cache(tmp_path, refresh=True).call("step", "m", {"q": "a"}, {}, lambda: {"v": 2})
    assert hit is False and rec["response"] == {"v": 2}
    assert Cache(tmp_path).get("step", "m", {"q": "a"})["response"] == {"v": 2}


def test_cache_offline_raises_on_miss_and_serves_hits(tmp_path):
    def must_not_run():
        raise AssertionError("offline mode must never make the call")

    with pytest.raises(CacheMiss):
        Cache(tmp_path, offline=True).call("step", "m", {"q": "a"}, {}, must_not_run)
    Cache(tmp_path).call("step", "m", {"q": "a"}, {}, lambda: {"v": 1})
    rec, hit = Cache(tmp_path, offline=True).call("step", "m", {"q": "a"}, {}, must_not_run)
    assert hit and rec["response"] == {"v": 1}


def test_cache_refresh_and_offline_together_rejected(tmp_path):
    with pytest.raises(ValueError):
        Cache(tmp_path, refresh=True, offline=True)


# ---------- the shared API-call helper ----------

def test_redact_images_replaces_bytes_with_hash():
    req = {"messages": [{"content": [{"type": "image", "source": {
        "type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}]}]}
    red = redact_images(req)
    data = red["messages"][0]["content"][0]["source"]["data"]
    assert data.startswith("sha256:") and "QUJD" not in json.dumps(red)
    assert req["messages"][0]["content"][0]["source"]["data"] == "QUJD"  # original untouched


def test_call_claude_resumes_a_paused_turn(tmp_path):
    paused = {"stop_reason": "pause_turn", "usage": {"input_tokens": 10, "output_tokens": 1},
              "content": [{"type": "server_tool_use", "id": "s1", "name": "web_search",
                           "input": {"query": "q"}}]}
    done = {"stop_reason": "end_turn", "usage": {"input_tokens": 20, "output_tokens": 2},
            "content": [{"type": "text", "text": "ok"}]}
    client = FakeClient([paused, done])
    request = {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}]}
    record, hit = call_claude("search", request, Cache(tmp_path), client)
    assert not hit and len(client.requests) == 2
    # The resume sent the paused assistant content back, with no new user turn.
    assert client.requests[1]["messages"][-1] == {"role": "assistant",
                                                  "content": paused["content"]}
    assert [b["type"] for b in record["response"]["content"]] == ["server_tool_use", "text"]
    assert ledger.total(tmp_path)["requests"] == 2  # both real requests were logged


def test_final_text_takes_text_after_the_last_tool_block():
    resp = search_response([("https://a.com", "A")], snippets=[("https://a.com", "s")])
    assert json.loads(final_text(resp)) == {"results": [{"url": "https://a.com", "snippet": "s"}]}


# ---------- describe (B2) ----------

def test_parse_description_good():
    d = parse_description(GOOD_DESCRIPTION)
    assert d == ObjectDescription(
        category="fruit spread jar", brand="Acme", model_text="ORANGE 10 OZ",
        materials=("glass", "steel"), features=("black lid",),
        search_queries=("Acme orange marmalade 10 oz", "Acme marmalade jar"), confidence=0.8)


def test_parse_description_cleans_and_clamps():
    d = parse_description({
        "category": "  office   chair ", "brand": "  ", "model_text": "",
        "materials": ["steel", "Steel", "", " mesh "],  # repeat & empty dropped
        "features": ["f%d" % i for i in range(20)],     # capped
        "search_queries": ["q%d" % i for i in range(20)],
        "confidence": 7,                                # clamped to 1
    })
    assert d.category == "office chair"
    assert d.brand is None and d.model_text is None  # empty text means "unknown"
    assert d.materials == ("steel", "mesh")
    assert len(d.features) == 6 and len(d.search_queries) == 4
    assert d.confidence == 1.0
    assert parse_description({**GOOD_DESCRIPTION, "confidence": -3}).confidence == 0.0


@pytest.mark.parametrize("bad", [
    {k: v for k, v in GOOD_DESCRIPTION.items() if k != "brand"},  # missing field
    {**GOOD_DESCRIPTION, "category": ""},                          # empty category
    {**GOOD_DESCRIPTION, "confidence": "high"},                    # not a number
    {**GOOD_DESCRIPTION, "confidence": True},                      # bool is not a number
    {**GOOD_DESCRIPTION, "materials": "glass"},                    # not a list
    {**GOOD_DESCRIPTION, "features": [1, 2]},                      # list of non-text
    ["not", "an", "object"],
])
def test_parse_description_rejects_bad_shapes(bad):
    with pytest.raises(DescribeError):
        parse_description(bad)


def test_build_request_has_image_size_and_schema(photo):
    req = build_request(ObjectQuery(id="o", image_paths=(photo,), dimensions_m=(0.1, 0.2, 0.3)))
    content = req["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert "10.0 x 20.0 x 30.0 cm" in content[-1]["text"]
    assert req["output_config"]["format"]["type"] == "json_schema"
    no_size = build_request(ObjectQuery(id="o", image_paths=(photo,)))
    assert "Measured size" not in no_size["messages"][0]["content"][-1]["text"]


def test_build_request_rejects_no_or_unsupported_images(tmp_path):
    with pytest.raises(ValueError):
        build_request(ObjectQuery(id="o", image_paths=()))
    bad = tmp_path / "x.tiff"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        build_request(ObjectQuery(id="o", image_paths=(str(bad),)))


def test_describe_uses_cache_and_ledger(tmp_path, photo):
    client = FakeClient([text_response(GOOD_DESCRIPTION)])
    query = ObjectQuery(id="o", image_paths=(photo,))
    first = describe(query, cache=Cache(tmp_path), client=client)
    # Second call: offline & with a client that has nothing left to give, so
    # it can only succeed by reading the cache.
    second = describe(query, cache=Cache(tmp_path, offline=True), client=FakeClient([]))
    assert first == second and first.brand == "Acme"
    assert len(client.requests) == 1
    assert ledger.total(tmp_path)["requests"] == 1  # the cache hit was not billed
    # The cached request holds the image's hash, not its bytes.
    saved = next((tmp_path / "describe").glob("*.json")).read_text()
    assert "sha256:" in saved


def test_describe_offline_miss_raises(tmp_path, photo):
    with pytest.raises(CacheMiss):
        describe(ObjectQuery(id="o", image_paths=(photo,)),
                 cache=Cache(tmp_path, offline=True), client=FakeClient([]))


def test_describe_rejects_cut_off_or_refused_reply(tmp_path, photo):
    for i, reason in enumerate(["max_tokens", "refusal"]):
        client = FakeClient([text_response(GOOD_DESCRIPTION, stop_reason=reason)])
        with pytest.raises(DescribeError):
            describe(ObjectQuery(id="o", image_paths=(photo,)),
                     cache=Cache(tmp_path / str(i)), client=client)


# ---------- search (B3) ----------

def test_normalize_url():
    same = ["https://www.Shop.com/p/1/?utm_source=x&b=2&a=1#reviews",
            "http://shop.com/p/1?a=1&b=2&gclid=zzz"]
    assert normalize_url(same[0]) == normalize_url(same[1])
    assert normalize_url("https://shop.com/p/1") != normalize_url("https://shop.com/p/2")
    assert normalize_url("https://shop.com/p?id=1") != normalize_url("https://shop.com/p?id=2")


def test_dedupe_keeps_first_and_merges_page_text():
    a = Candidate(url="https://www.shop.com/p/1", title="First", query="q1")
    b = Candidate(url="https://shop.com/p/1/?utm_campaign=x", title="Second",
                  page_text="weight 2 kg", query="q2")
    c = Candidate(url="https://other.com/x", title="Other", query="q2")
    out = dedupe([a, b, c])
    assert [x.url for x in out] == ["https://www.shop.com/p/1", "https://other.com/x"]
    assert out[0].title == "First" and out[0].query == "q1"
    assert out[0].page_text == "weight 2 kg"  # filled in from the repeat


@pytest.mark.parametrize("url,blocked", [
    ("https://www.amazon.com/dp/B0", True),
    ("https://amazon.co.uk/dp/B0", True),
    ("https://smile.amazon.de/x", True),
    ("https://amazon.com.zz/x", True),           # ending not in COMMON_TLDS, still caught
    ("https://amzn.to/abc", True),
    ("https://m.media-amazon.com/images/I/x.jpg", True),
    ("https://notamazon.com/x", False),          # a different site
    ("https://amazon.example.org/x", True),      # "amazon.*" pattern also covers this
    ("https://www.target.com/amazon", False),    # path doesn't count
    ("not a url", True),                         # unreadable host: blocked to be safe
])
def test_is_blocked_amazon(url, blocked):
    assert is_blocked(url, AMAZON_DOMAINS) is blocked


def test_is_blocked_plain_entries():
    assert is_blocked("https://sub.example.com/a", ["example.com"])
    assert not is_blocked("https://example.org/a", ["example.com"])
    assert not is_blocked("https://example.com/a", [])


def test_mirror_domains_block_country_sites():
    from physest.search.search import AMAZON_MIRROR_DOMAINS
    assert is_blocked("https://www.desertcart.com.om/products/1", AMAZON_MIRROR_DOMAINS)
    assert is_blocked("https://belize.desertcart.com/products/1", AMAZON_MIRROR_DOMAINS)
    assert not is_blocked("https://www.ebay.com/itm/1", AMAZON_MIRROR_DOMAINS)


def test_api_blocked_domains_expands_wildcards_to_plain_domains():
    out = api_blocked_domains(AMAZON_DOMAINS)
    assert "amazon.com" in out and "amazon.co.uk" in out and "amzn.to" in out
    assert not any("*" in d for d in out)  # the API rejects wildcards in a domain


def _description(queries=("q one", "q two", "q three")):
    return ObjectDescription(category="jar", brand="Acme", search_queries=queries)


def test_parse_response_builds_candidates():
    resp = search_response(
        results=[("https://shop.com/jar", "Acme Jar"), ("https://blog.com/post", "A post")],
        fetched=[("https://shop.com/jar/", "Acme jar. Weight 300 g.")],
        snippets=[("https://shop.com/jar", "Shop page, 300 g."),
                  ("https://made-up.com/x", "not in the results")])
    cands, errors = parse_response(resp, "q one", "2026-12-19T00:00:00+00:00")
    assert errors == []
    assert [c.url for c in cands] == ["https://shop.com/jar", "https://blog.com/post"]
    assert cands[0].title == "Acme Jar" and cands[0].snippet == "Shop page, 300 g."
    assert cands[0].page_text == "Acme jar. Weight 300 g."  # matched despite the slash
    assert cands[0].query == "q one" and cands[0].retrieved_at.startswith("2026-12-19")
    assert cands[1].page_text == "" and cands[1].snippet == ""
    # A URL that only the model wrote (not in the search results) is ignored.
    assert all("made-up" not in c.url for c in cands)


def test_parse_response_reports_tool_errors_and_survives_bad_json():
    resp = {"stop_reason": "max_tokens", "usage": {}, "content": [
        {"type": "web_search_tool_result", "tool_use_id": "s1",
         "content": {"type": "web_search_tool_result_error", "error_code": "too_many_requests"}},
        {"type": "web_search_tool_result", "tool_use_id": "s2",
         "content": [{"type": "web_search_result", "url": "https://a.com", "title": "A"}]},
        {"type": "web_fetch_tool_result", "tool_use_id": "s3",
         "content": {"type": "web_fetch_tool_result_error", "error_code": "url_not_accessible"}},
        {"type": "text", "text": '{"results": [{"url": "https://a.c'},  # cut off mid-JSON
    ]}
    cands, errors = parse_response(resp, "q")
    assert [c.url for c in cands] == ["https://a.com"]  # candidate kept without a snippet
    assert errors == ["web_search: too_many_requests", "web_fetch: url_not_accessible"]


def test_search_respects_blocked_domains(tmp_path):
    resp = search_response(results=[("https://www.amazon.com/dp/B0", "Source listing"),
                                    ("https://amazon.co.jp/dp/B0", "Source listing JP"),
                                    ("https://shop.com/jar", "Acme Jar")])
    client = FakeClient([resp])
    cands = search(_description(), blocked_domains=AMAZON_DOMAINS, max_queries=1,
                   cache=Cache(tmp_path), client=client)
    assert [c.url for c in cands] == ["https://shop.com/jar"]
    # The block list was also sent to the API, on both tools, as plain domains.
    for tool in client.requests[0]["tools"]:
        assert "amazon.com" in tool["blocked_domains"]
        assert not any("*" in d for d in tool["blocked_domains"])


def test_search_runs_queries_dedupes_and_caches(tmp_path):
    r1 = search_response(results=[("https://shop.com/jar", "Acme Jar"),
                                  ("https://b.com/1", "B")])
    r2 = search_response(results=[("https://www.shop.com/jar/?utm_source=g", "Acme Jar again"),
                                  ("https://c.com/1", "C")],
                         fetched=[("https://www.shop.com/jar/?utm_source=g", "page text")])
    client = FakeClient([r1, r2])
    cands = search(_description(), max_queries=2, cache=Cache(tmp_path), client=client)
    assert [c.url for c in cands] == ["https://shop.com/jar", "https://b.com/1", "https://c.com/1"]
    assert cands[0].page_text == "page text" and cands[0].query == "q one"
    assert len(client.requests) == 2  # max_queries=2 of the 3 queries
    assert '"q one"' in client.requests[0]["messages"][0]["content"]
    assert ledger.total(tmp_path)["web_search_requests"] == 2
    # Rerun offline: same answer, no API calls, nothing more on the ledger.
    again = search(_description(), max_queries=2, cache=Cache(tmp_path, offline=True),
                   client=FakeClient([]))
    assert again == cands and ledger.total(tmp_path)["requests"] == 2
    # A different block list is a different request, so offline it is a miss.
    with pytest.raises(CacheMiss):
        search(_description(), blocked_domains=["b.com"], max_queries=1,
               cache=Cache(tmp_path, offline=True), client=FakeClient([]))


def test_search_fetch_pages_zero_sends_no_fetch_tool(tmp_path):
    client = FakeClient([search_response(results=[])])
    assert search(_description(), max_queries=1, fetch_pages=0,
                  cache=Cache(tmp_path), client=client) == []
    assert [t["name"] for t in client.requests[0]["tools"]] == ["web_search"]


# ---------- ledger ----------

def test_ledger_totals_and_cost(tmp_path):
    assert ledger.total(tmp_path)["cost_usd"] == 0.0  # no file yet
    ledger.record(tmp_path, "describe", "claude-haiku-5-5",
                  {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    ledger.record(tmp_path, "search", "claude-haiku-5-5",
                  {"input_tokens": 10_000, "output_tokens": 2_000,
                   "server_tool_use": {"web_search_requests": 3, "web_fetch_requests": 2}})
    t = ledger.total(tmp_path)
    assert t["requests"] == 2
    assert t["input_tokens"] == 1_010_000 and t["output_tokens"] == 1_002_000
    assert t["web_search_requests"] == 3 and t["web_fetch_requests"] == 2
    # First line: prompt over 100k tokens -> Haiku's higher prices, $0.50 + $2.50.
    # Second: 10k * $0.10/M + 2k * $0.50/M + 3 searches * $0.01.
    assert t["cost_usd"] == pytest.approx(3.00 + 0.001 + 0.001 + 0.03)
    # `since` reports only the later entries (one run's cost).
    assert ledger.total(tmp_path, since=1)["cost_usd"] == pytest.approx(0.032)
    assert "3 web searches" in ledger.format_total(t)


def test_ledger_prices_cache_tokens_and_other_models():
    entry = ledger.usage_fields({"input_tokens": 1_000_000, "output_tokens": 0,
                                 "cache_creation_input_tokens": 1_000_000,
                                 "cache_read_input_tokens": 1_000_000})
    # Sonnet 5.5 has no long-prompt tier: $2 + $2.50 + $0.10.
    assert ledger.cost_usd("claude-sonnet-5-5", entry) == pytest.approx(4.60)


def test_ledger_refuses_unknown_model():
    with pytest.raises(KeyError):
        ledger.cost_usd("some-new-model", ledger.usage_fields({"input_tokens": 1}))


# ---------- command line ----------

def test_cli_end_to_end_offline(tmp_path, photo, capsys, monkeypatch):
    # Fill the cache with fakes through the library, then run the CLI offline:
    # it must print the same result without any client at all.
    cache = Cache(tmp_path)
    q = ObjectQuery(id="obj", image_paths=(photo,), dimensions_m=(0.1, 0.1, 0.2))
    d = describe(q, cache=cache, client=FakeClient([text_response(GOOD_DESCRIPTION)]))
    search(d, blocked_domains=("amazon.com",), max_queries=1, cache=cache,
           client=FakeClient([search_response(
               results=[("https://shop.com/jar", "Acme Jar")],
               snippets=[("https://shop.com/jar", "Shop page.")])]))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    run_main(["--image", photo, "--dims", "0.1", "0.1", "0.2", "--block", "amazon.com",
              "--max-queries", "1", "--cache-dir", str(tmp_path), "--offline"])
    out = capsys.readouterr().out
    assert "brand:      Acme" in out and "https://shop.com/jar" in out and "Shop page." in out
    assert "this run:  0 API requests" in out
    # Without the saved search (a different block list) the CLI stops cleanly.
    with pytest.raises(SystemExit):
        run_main(["--image", photo, "--dims", "0.1", "0.1", "0.2",
                  "--max-queries", "1", "--cache-dir", str(tmp_path), "--offline"])
