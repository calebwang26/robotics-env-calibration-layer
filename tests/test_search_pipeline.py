"""The search layer end to end (physest/search/pipeline.py), with fakes.

Nothing here touches the network or needs an API key. Three things are faked:

  FakeClient   stands in for the Claude API: hands back queued responses for
               the describe, search & extract calls, in the order they happen
  fake pages   a dict of url -> text stands in for our own HTTP fetches
  the photo    a few bytes in a temporary file (the fake API never looks at it)

Each test builds a tiny "web" for one object & checks the estimate AND the
trace, since the trace is how a person checks the estimate.
"""

import dataclasses
import json
import math
import statistics

import pytest

from estimates import format as est_format
from physest import materials
from physest.containers import allowance
from physest.search import extract, fetch, pipeline, to_estimate
from physest.search.cache import Cache, CacheMiss
from physest.search.fuse import log_parts, median_and_spread
from physest.search.types import Candidate, ObjectQuery
from physest.search.verify import PhotoCheck, Revision

LB = 0.45359237
IN = 0.0254
HALF_DIGIT = 0.05 * LB     # "1.9 lb" is printed to 0.1 lb


def mid(mass):
    """The weight the page lists: the estimate's median, not its mean."""
    return median_and_spread(mass)[0]


def spread(mass):
    """One std around that median, in kg."""
    return median_and_spread(mass)[1]


# Our object: a kettle measured at 24.1 x 21.0 x 17.8 cm (9.5 x 8.25 x 7 in).
OURS = (9.5 * IN, 8.25 * IN, 7 * IN)

DESCRIPTION = {
    "category": "kettle", "brand": "Acme", "model_text": "KT-200",
    "materials": ["stainless steel"], "features": ["brushed finish"],
    "search_queries": ["Acme KT-200 kettle"], "confidence": 0.9,
}

MAKER_URL = "https://acme.example/kt-200"
MAKER_PAGE = """\
Acme Stovetop Kettle KT-200
Specifications
Item Weight
1.9 lb
Shipping Weight
2.8 lb
Product Dimensions
9.5" x 8.25" x 7"
Material
Stainless steel
"""
MAKER_ANSWER = {
    "item_weights": [{"value": 1.9, "unit": "lb", "quote": "Item Weight\n1.9 lb", "variant": ""}],
    "shipping_weight": {"value": 2.8, "unit": "lb", "quote": "Shipping Weight\n2.8 lb"},
    "dimensions": [{"value": v, "unit": '"', "quote": '9.5" x 8.25" x 7"'}
                   for v in (9.5, 8.25, 7)],
    "materials": [{"name": "stainless steel", "quote": "Stainless steel"}],
    "capacity": None, "max_load": None,
}
EMPTY_ANSWER = {"item_weights": [], "shipping_weight": None, "dimensions": [],
                "materials": [], "capacity": None, "max_load": None}


# ---------- fakes ----------
def text_response(payload, usage=None):
    """A fake API response whose answer is `payload` as JSON text."""
    return {"stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "usage": usage or {"input_tokens": 1000, "output_tokens": 200}}


def search_response(results, fetched=(), snippets=()):
    """A fake web-search response: result list, pages search opened, snippets."""
    content = [{"type": "web_search_tool_result", "tool_use_id": "s1",
                "content": [{"type": "web_search_result", "url": u, "title": t,
                             "encrypted_content": "x"} for u, t in results]}]
    for url, text in fetched:
        content.append({"type": "web_fetch_tool_result", "tool_use_id": "f1",
                        "content": {"type": "web_fetch_result", "url": url,
                                    "content": {"type": "document", "title": "",
                                                "source": {"type": "text", "data": text}}}})
    content.append({"type": "text", "text": json.dumps(
        {"results": [{"url": u, "snippet": s} for u, s in snippets]})})
    return {"stop_reason": "end_turn", "content": content,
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


def fake_fetch(pages):
    """`fetch(url)` backed by a dict; a missing url fails like a blocked site."""
    def fetch_one(url):
        fetch_one.calls.append(url)
        if url not in pages:
            raise fetch.FetchError("HTTP 403")
        return "", pages[url]
    fetch_one.calls = []
    return fetch_one


def fake_complete(answers):
    """`complete(prompt, schema)` that answers by the page URL in the prompt."""
    def complete(prompt, schema):
        for url, answer in answers.items():
            if f"Page URL: {url}\n" in prompt:
                complete.prompts.append(prompt)
                return answer
        raise AssertionError("extraction asked about a page the test did not expect")
    complete.prompts = []
    return complete


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "kettle.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg bytes")
    return str(p)


SAME_REPLY = {"visible_evidence": "KT-200 is printed on the base", "relation": "same"}


def fake_check(relations=None):
    """A photo check that answers by page URL ("same" unless told otherwise)."""
    def check(query, description, title, url, specs):
        check.calls.append(url)
        return PhotoCheck((relations or {}).get(url, "same"), "fake evidence")
    check.calls = []
    return check


def no_revision(query, description, pages):
    """A second reading that has nothing to add."""
    return Revision(changed=False, reason="nothing new")


def run(tmp_path, photo, results, answers, fetched=(), pages=None, snippets=(),
        description=DESCRIPTION, dims=OURS, **kwargs):
    """One pipeline run over a fake web. Returns (estimate, trace, fetcher).

    The photo check says "same" & the second reading changes nothing, unless
    a test passes its own `check` or `revise`."""
    kwargs.setdefault("check", fake_check())
    kwargs.setdefault("revise", no_revision)
    # The learned-estimator fallback is off unless a test asks for it: with it
    # on, "no mass" would depend on whether trained heads are on this machine.
    kwargs.setdefault("estimator", False)
    # The third response is for the one extra search the pipeline may run
    # (a corrected name, or no page gave a weight): it finds nothing.
    client = FakeClient([text_response(description),
                         search_response(results, fetched, snippets),
                         search_response([])])
    fetcher = fake_fetch(pages or {})
    query = ObjectQuery(id="kettle_01", image_paths=(photo,), dimensions_m=dims)
    estimate, trace = pipeline.run_pipeline(
        query, cache=Cache(tmp_path / "cache"), client=client, fetch=fetcher,
        complete=fake_complete(answers), **kwargs)
    return estimate, trace, fetcher


# ---------- the four verdict paths ----------
def test_exact_match_path(tmp_path, photo):
    est, trace, fetcher = run(
        tmp_path, photo, results=[(MAKER_URL, "Acme Stovetop Kettle KT-200")],
        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER})

    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(1.9 * LB)
    assert spread(mass) == pytest.approx(math.hypot(1.9 * LB * to_estimate.EXACT_REL_STD, HALF_DIGIT))
    assert mass.source == "exact_match" and mass.reference == MAKER_URL and mass.note is None
    # Friction from the material table, center of mass from the shared default.
    assert est.params["friction"].source == "material_table"
    assert trace.material == "stainless_steel"
    assert est.params["com_x"].source == est.params["com_y"].source == "default"
    from physest.estimator.estimate import COM_STD_FRACTION
    assert est.params["com_x"].std == pytest.approx(COM_STD_FRACTION * OURS[0])
    assert est.params["com_y"].std == pytest.approx(COM_STD_FRACTION * OURS[1])
    assert est.dimensions_m == pytest.approx(OURS)
    assert est.label == "Acme KT-200 kettle"
    # It is a valid shared-format record.
    assert est_format.from_dict(est_format.to_dict(est)) == est

    # The trace says what happened.
    assert trace.description.brand == "Acme"
    assert trace.candidates_found == 1 and trace.chosen == 0
    chosen = trace.candidates[0]
    assert chosen.text_source == "search fetch" and fetcher.calls == []
    assert chosen.verdict.level == "exact"
    assert chosen.specs.item_weight.quote == "Item Weight\n1.9 lb"
    assert "exact" in trace.chosen_why
    assert any("density check passed" in n for n in trace.notes)
    assert trace.flags == []
    assert trace.cost["requests"] == 2          # describe + search (extract was faked)
    assert trace.cost["web_search_requests"] == 1


def test_near_match_path(tmp_path, photo):
    # Another brand's kettle, 15% bigger on every side: similar, not ours.
    url = "https://shop.example/borealis-kettle"
    page = "Borealis Whistling Kettle\nItem Weight: 1.4 kg\nSize: 27.7 x 24.1 x 20.4 cm\n"
    answer = {**EMPTY_ANSWER,
              "item_weights": [{"value": 1.4, "unit": "kg", "quote": "Item Weight: 1.4 kg",
                                "variant": ""}],
              "dimensions": [{"value": v, "unit": "cm", "quote": "Size: 27.7 x 24.1 x 20.4 cm"}
                             for v in (27.7, 24.1, 20.4)]}
    est, trace, _ = run(tmp_path, photo, results=[(url, "Borealis Whistling Kettle")],
                        fetched=[(url, page)], answers={url: answer},
                        check=fake_check({url: "sibling"}))
    mass = est.params["mass"]
    assert trace.candidates[0].verdict.level == "near"
    assert mass.source == "near_match"
    ratio = (OURS[0] * OURS[1] * OURS[2]) / (0.277 * 0.241 * 0.204)
    assert mid(mass) == pytest.approx(1.4 * ratio)            # scaled to our size
    assert spread(mass) == pytest.approx(mid(mass) * math.hypot(
        to_estimate.NEAR_REL_STD, to_estimate.SCALE_STD_SHARE * (1 - ratio), 0.05 / 1.4))
    # A near match's page is about a different product, so the material seen
    # in OUR photo is used for friction.
    assert trace.material == "stainless_steel"


def test_shipping_weight_only_path(tmp_path, photo):
    page = MAKER_PAGE.replace("Item Weight\n1.9 lb\n", "")
    answer = {**MAKER_ANSWER, "item_weights": []}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer})
    mass = est.params["mass"]
    parcel = 2.8 * LB
    assert mid(mass) == pytest.approx(parcel * to_estimate.SHIPPING_ITEM_FRACTION)
    assert mid(mass) + spread(mass) == pytest.approx(parcel, rel=2e-3)      # the bound is 1 std up
    assert mass.source == "exact_match" and mass.reference == MAKER_URL
    assert "upper bound" in mass.note
    assert "only a shipping weight" in trace.chosen_why


def test_no_match_path(tmp_path, photo):
    url = "https://shop.example/hose-reel"
    page = "Garden hose reel\nItem Weight: 3 kg\nSize: 40 x 30 x 30 cm\n"
    answer = {**EMPTY_ANSWER,
              "item_weights": [{"value": 3, "unit": "kg", "quote": "Item Weight: 3 kg",
                                "variant": ""}]}
    est, trace, _ = run(tmp_path, photo, results=[(url, "Garden hose reel")],
                        fetched=[(url, page)], answers={url: answer})
    assert "mass" not in est.params                           # caller falls back
    assert trace.candidates[0].verdict.level == "none"
    assert "no candidate matched" in trace.chosen_why
    # Friction & center of mass are still filled in, from the photo's material.
    assert est.params["friction"].source == "material_table"
    assert {"com_x", "com_y"} <= set(est.params)
    assert est_format.from_dict(est_format.to_dict(est)) == est


def test_no_candidates_at_all(tmp_path, photo):
    est, trace, _ = run(tmp_path, photo, results=[], answers={})
    assert "mass" not in est.params and trace.chosen is None
    assert trace.chosen_why == "no candidate page could be read"


# ---------- choosing between pages ----------
def test_exact_page_beats_near_page_whatever_the_search_order(tmp_path, photo):
    near_url = "https://shop.example/borealis-kettle"
    near_page = "Borealis Kettle\nItem Weight: 1.4 kg\nSize: 27.7 x 24.1 x 20.4 cm\n"
    near_answer = {**EMPTY_ANSWER,
                   "item_weights": [{"value": 1.4, "unit": "kg", "variant": "",
                                     "quote": "Item Weight: 1.4 kg"}],
                   "dimensions": [{"value": v, "unit": "cm",
                                   "quote": "Size: 27.7 x 24.1 x 20.4 cm"}
                                  for v in (27.7, 24.1, 20.4)]}
    est, trace, _ = run(
        tmp_path, photo,
        results=[(near_url, "Borealis Kettle"), (MAKER_URL, "Acme Kettle KT-200")],
        fetched=[(near_url, near_page), (MAKER_URL, MAKER_PAGE)],
        answers={near_url: near_answer, MAKER_URL: MAKER_ANSWER})
    assert trace.candidates[trace.chosen].url == MAKER_URL
    assert est.params["mass"].source == "exact_match"
    assert [t.verdict.level for t in trace.candidates].count("near") == 1


def test_labelled_item_weight_beats_a_bare_weight_label(tmp_path, photo):
    # Two exact pages: the first says only "Weight", the second "Item Weight".
    vague_url = "https://shop.example/acme-kt-200"
    vague_page = MAKER_PAGE.replace("Item Weight\n1.9 lb", "Weight\n1.95 lb").replace(
        "Shipping Weight\n2.8 lb\n", "")
    vague_answer = {**MAKER_ANSWER, "shipping_weight": None,
                    "item_weights": [{"value": 1.95, "unit": "lb", "variant": "",
                                      "quote": "Weight\n1.95 lb"}]}
    est, trace, _ = run(
        tmp_path, photo,
        results=[(vague_url, "Acme KT-200 kettle"), (MAKER_URL, "Acme Kettle KT-200")],
        fetched=[(vague_url, vague_page), (MAKER_URL, MAKER_PAGE)],
        answers={vague_url: vague_answer, MAKER_URL: MAKER_ANSWER})
    assert [t.verdict.level for t in trace.candidates] == ["exact", "exact"]
    assert trace.candidates[trace.chosen].url == MAKER_URL


def test_two_exact_pages_that_disagree_are_flagged(tmp_path, photo):
    other = "https://shop.example/acme-kt-200"
    other_page = MAKER_PAGE.replace("1.9 lb", "3.1 lb")
    other_answer = {**MAKER_ANSWER,
                    "item_weights": [{"value": 3.1, "unit": "lb", "variant": "",
                                      "quote": "Item Weight\n3.1 lb"}]}
    est, trace, _ = run(
        tmp_path, photo,
        results=[(MAKER_URL, "Acme Kettle KT-200"), (other, "Acme KT-200 kettle")],
        fetched=[(MAKER_URL, MAKER_PAGE), (other, other_page)],
        answers={MAKER_URL: MAKER_ANSWER, other: other_answer})
    assert any("another exact match disagrees" in f for f in trace.flags)


def test_max_candidates_limits_how_many_pages_are_read(tmp_path, photo):
    results = [(f"https://shop.example/p{i}", f"Acme kettle {i}") for i in range(5)]
    pages = {u: "Acme kettle. No specs here." for u, _ in results}
    est, trace, fetcher = run(tmp_path, photo, results=results, pages=pages,
                              answers={u: EMPTY_ANSWER for u in pages}, max_candidates=2)
    assert trace.candidates_found == 5 and len(trace.candidates) == 2
    assert len(fetcher.calls) == 2


def test_repeat_listings_of_one_page_are_read_once(tmp_path, photo):
    # A shop lists one product under several addresses (a "?variant=" per
    # colour, a second path with the same title). Reading it once is enough;
    # the slots saved go to other pages.
    shop = "https://shop.example/products/acme-kt-200"
    results = [(shop, "Acme Kettle KT-200"),
               (shop + "?variant=2", "Acme Kettle KT-200 in red"),
               ("https://shop.example/collections/kettles/products/acme-kt-200",
                "Acme Kettle KT-200"),
               (MAKER_URL, "Acme Kettle KT-200")]
    pages = {u: "Acme Kettle KT-200. No specs here." for u, _ in results[:3]}
    pages[MAKER_URL] = MAKER_PAGE
    est, trace, fetcher = run(
        tmp_path, photo, results=results, pages=pages,
        answers={**{u: EMPTY_ANSWER for u in pages}, MAKER_URL: MAKER_ANSWER},
        max_candidates=3)
    assert sorted(t.url for t in trace.candidates) == sorted([MAKER_URL, shop])
    assert any("2 search result(s) skipped as repeats" in n for n in trace.notes)
    assert len(trace.candidates_all) == 4                    # still all recorded


def test_only_the_first_maker_pages_jump_the_reading_queue():
    from physest.search.describe import parse_description
    d = parse_description(DESCRIPTION)
    makers = [Candidate(url=f"https://www.acme.example/page{i}", title=f"Acme page {i}")
              for i in range(4)]
    shop = Candidate(url="https://shop.example/acme-kt-200", title="Acme KT-200 kettle",
                     page_text="text")
    order = pipeline.reading_order([shop] + makers, d)
    n = pipeline.MAKER_FIRST_PAGES
    assert order[:n] == makers[:n] and order[n] is shop


def test_a_page_the_photo_check_calls_a_sibling_drops_behind_unchecked_ones(tmp_path, photo):
    # Two pages at the same match level ("near": neither lists a size). The
    # first is checked & called a sibling, so the second is checked next &,
    # being "same", is chosen.
    a, b = "https://shop.example/a", "https://other.example/b"
    page = MAKER_PAGE.replace('Product Dimensions\n9.5" x 8.25" x 7"\n', "")
    answer = {**MAKER_ANSWER, "dimensions": []}
    check = fake_check({a: "sibling"})
    est, trace, _ = run(
        tmp_path, photo, results=[(a, "Acme Kettle KT-200"), (b, "Acme Kettle KT-200")],
        fetched=[(a, page), (b, page.replace("1.9 lb", "2.0 lb"))],
        answers={a: answer, b: {**answer, "item_weights": [
            {"value": 2.0, "unit": "lb", "variant": "", "quote": "Item Weight\n2.0 lb"}]}},
        check=check)
    assert check.calls == [a, b]
    assert trace.candidates[trace.chosen].url == b
    assert mid(est.params["mass"]) == pytest.approx(2.0 * LB)


# ---------- which page text is read ----------
def test_snippet_is_never_a_source_for_specs(tmp_path, photo):
    # The model-written snippet claims a weight; the page itself has none. An
    # extraction that quotes the snippet must be rejected.
    page = "Acme Stovetop Kettle KT-200\nA fine kettle.\n"
    answer = {**EMPTY_ANSWER,
              "item_weights": [{"value": 9, "unit": "lb", "variant": "",
                                "quote": "The kettle weighs 9 lb"}]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer},
                        snippets=[(MAKER_URL, "The kettle weighs 9 lb")])
    assert "mass" not in est.params
    assert trace.candidates[0].specs.item_weight is None
    assert any("quote not found" in d for d in trace.candidates[0].dropped)


def test_page_not_fetched_by_search_is_fetched_by_us(tmp_path, photo):
    est, trace, fetcher = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                              pages={MAKER_URL: MAKER_PAGE}, answers={MAKER_URL: MAKER_ANSWER})
    t = trace.candidates[0]
    assert fetcher.calls == [MAKER_URL]
    assert t.text_source == "own fetch" and "search did not fetch" in t.text_note
    assert mid(est.params["mass"]) == pytest.approx(1.9 * LB)


def test_cut_off_search_text_is_replaced_by_our_longer_copy(tmp_path, photo):
    # Search's copy stops (at its cap) before the spec table.
    cut = "Acme Stovetop Kettle KT-200\n" + "Marketing text. " * 1200
    assert len(cut) >= pipeline.SEARCH_TEXT_PROBABLY_CUT_CHARS
    full = cut + "\n" + MAKER_PAGE
    est, trace, fetcher = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                              fetched=[(MAKER_URL, cut)], pages={MAKER_URL: full},
                              answers={MAKER_URL: MAKER_ANSWER})
    t = trace.candidates[0]
    assert t.text_source == "own fetch" and "cut off" in t.text_note
    assert t.text_chars == len(full)
    assert est.params["mass"].source == "exact_match"


def test_cut_off_search_text_is_kept_when_our_fetch_fails(tmp_path, photo):
    cut = MAKER_PAGE + "Marketing text. " * 1200
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, cut)], pages={}, answers={MAKER_URL: MAKER_ANSWER})
    t = trace.candidates[0]
    assert t.text_source == "search fetch"
    assert "own fetch failed (HTTP 403)" in t.text_note
    assert "mass" in est.params


def test_unreadable_page_is_skipped_with_a_reason(tmp_path, photo):
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        pages={}, answers={})
    t = trace.candidates[0]
    assert t.specs is None and "own fetch failed (HTTP 403)" in t.skipped
    assert "mass" not in est.params


def test_blocked_domains_reach_search_and_stop_our_own_fetch(tmp_path, photo):
    # Search drops blocked results itself ...
    blocked_url = "https://www.amazon.com/dp/B000"
    est, trace, fetcher = run(
        tmp_path, photo,
        results=[(blocked_url, "Acme Kettle KT-200"), (MAKER_URL, "Acme Kettle KT-200")],
        pages={blocked_url: MAKER_PAGE, MAKER_URL: MAKER_PAGE},
        answers={MAKER_URL: MAKER_ANSWER}, blocked_domains=("amazon.*",))
    assert trace.candidates_found == 1 and fetcher.calls == [MAKER_URL]
    assert trace.blocked_domains == ("amazon.*",)
    # ... & page_text_for refuses on its own, should a blocked URL ever arrive.
    fetcher = fake_fetch({blocked_url: MAKER_PAGE})
    _, text, source, note = pipeline.page_text_for(
        Candidate(url=blocked_url), fetcher, ("amazon.*",))
    assert (text, source) == ("", "none") and "blocked" in note and fetcher.calls == []


def test_reading_order_puts_search_fetched_and_relevant_pages_first():
    from physest.search.describe import parse_description
    d = parse_description(DESCRIPTION)
    cands = [Candidate(url="https://x.example/forum", title="Kettle forum thread"),
             Candidate(url="https://x.example/acme", title="Acme KT-200 kettle"),
             Candidate(url="https://x.example/fetched", title="Some page", page_text="text")]
    assert [c.url.rsplit("/", 1)[1] for c in pipeline.reading_order(cands, d)] == [
        "fetched", "acme", "forum"]


# ---------- materials ----------
def test_unknown_material_falls_back_to_the_default_friction(tmp_path, photo):
    description = {**DESCRIPTION, "materials": ["unobtainium"]}
    page = MAKER_PAGE.replace("Material\nStainless steel\n", "")
    answer = {**MAKER_ANSWER, "materials": []}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer},
                        description=description)
    assert est.params["friction"].source == "default"
    assert trace.material is None
    assert any("wide default" in n for n in trace.notes)


def test_page_material_fills_in_when_the_description_has_none(tmp_path, photo):
    description = {**DESCRIPTION, "materials": []}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                        description=description)
    assert trace.material == "stainless_steel"
    assert est.params["friction"].source == "material_table"


def test_friction_derived_from_similar_materials_keeps_its_own_source(tmp_path, photo):
    # The table has no sourced friction for bamboo itself; it derives a value
    # from related materials & labels it `similar_material`, with the tier in
    # the estimate's note. The pipeline passes that through unchanged.
    friction, material, note = pipeline.friction_from_materials(["bamboo"])
    assert friction.source == "similar_material" and material == "bamboo"
    assert "tier 4" in note and friction.note
    # A known counter-surface is handed to the table.
    with_surface, _, _ = pipeline.friction_from_materials(["stainless steel"], against="oak")
    assert with_surface.source in ("material_table", "similar_material")


def test_a_recognised_support_surface_is_optional_and_changes_only_friction(tmp_path, photo):
    from physest.surface import SurfaceCandidate, SurfaceEstimate, friction_with_surface

    rubber = SurfaceEstimate(candidates=(SurfaceCandidate("rubber", "rubbery", 0.9),),
                             classes=(("rubbery", 0.9),), unknown=0.1,
                             what_it_is="black rubber mat")
    kwargs = dict(results=[(MAKER_URL, "Acme Kettle KT-200")], fetched=[(MAKER_URL, MAKER_PAGE)],
                  answers={MAKER_URL: MAKER_ANSWER})
    before, _, _ = run(tmp_path / "a", photo, **kwargs)
    after, trace, _ = run(tmp_path / "b", photo, surface=rubber, **kwargs)
    assert after.params["friction"] == friction_with_surface(trace.material, rubber)
    assert after.params["friction"] != before.params["friction"]
    assert any("black rubber mat" in n for n in trace.notes)
    ours = ("friction", "friction_static")
    assert {k: v for k, v in after.params.items() if k not in ours} == {
        k: v for k, v in before.params.items() if k not in ours}
    # Static friction is carried next to it (B37): stainless steel has static rows.
    static = after.params["friction_static"]
    assert static == friction_with_surface(trace.material, rubber, state="static")
    assert before.params["friction_static"] == materials.friction_estimate(
        trace.material, state="static")
    assert before.params["friction"] == materials.friction_estimate(trace.material)
    # A surface the caller states outright beats a recognised one.
    stated, _, _ = pipeline.friction_from_materials(["stainless steel"], against="oak")
    both, _, _ = pipeline.friction_from_materials(["stainless steel"], against="oak",
                                                  surface=rubber)
    assert both == stated
    # No material the table knows: the wide default, not the surface alone (C17).
    default, material, note = pipeline.friction_from_materials(["unobtainium"], surface=rubber)
    assert material is None and default.source == "default"
    assert default.mean == pipeline.friction_from_materials(["unobtainium"])[0].mean
    assert "black rubber mat" in note and "alone is not used" in note
    # Looking the surface up alone (rule R4) has to be asked for.
    alone, material, note = pipeline.friction_from_materials(["unobtainium"], surface=rubber,
                                                             surface_alone=True)
    assert material is None and alone == friction_with_surface(None, rubber)
    assert "support surface alone" in note


def test_static_friction_is_absent_without_a_published_static_value():
    static = pipeline.static_friction_from_materials
    assert materials.friction_lookup("abs", state="static").converted     # kinetic rows only
    assert static(["abs"], "abs") is None
    assert static(["unobtainium"], None) is None
    assert static(["bamboo"], "bamboo") is None                           # family-derived
    assert static(["cardboard"], "cardboard") == materials.friction_estimate(
        "cardboard", state="static")
    # Wood has published wet static rows; glass has none.
    assert "wet" in static(["wood"], "wood", against="wet plywood").note
    assert static(["glass"], "glass", against="wet unobtainium") is None


def test_a_wet_surface_is_not_answered_as_dry(tmp_path, photo):
    from physest.surface import SurfaceCandidate, SurfaceEstimate

    lookup = pipeline.friction_from_materials
    for against in ("wet wood", "wet wood table"):    # the second needs resolve_material
        assert lookup(["pvc"], against=against)[0].mean == pytest.approx(0.324)
    dry, wet = lookup(["glass"])[0], lookup(["wet glass"])[0]
    assert wet.std > dry.std and "WET CONTACT" in wet.note
    floor = SurfaceEstimate(candidates=(SurfaceCandidate("ceramic", "hard", 0.9),),
                            classes=(("hard", 0.9),), unknown=0.1, what_it_is="wet tiled floor")
    wet, _, _ = lookup(["glass"], surface=floor)
    dry, _, _ = lookup(["glass"], surface=dataclasses.replace(floor, what_it_is="tiled floor"))
    assert wet.std / wet.mean > dry.std / dry.mean and "WET CONTACT" in wet.note
    for surface, flagged in ((floor, True), (dataclasses.replace(floor, what_it_is="tiled floor"), False)):
        _, trace, _ = run(tmp_path / str(flagged), photo, surface=surface,
                          results=[(MAKER_URL, "Acme Kettle KT-200")],
                          fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER})
        assert any("described as wet" in f for f in trace.flags) == flagged


def test_resolve_material_reads_through_extra_words():
    assert pipeline.resolve_material("18/8 stainless steel").name == "stainless_steel"
    assert pipeline.resolve_material("BPA-free polypropylene lid").name == "polypropylene"
    assert pipeline.resolve_material("unobtainium") is None


def test_mass_denser_than_steel_is_blocked(tmp_path, photo):
    # 250 lb in a kettle-sized box is denser than solid steel: not this object.
    page = MAKER_PAGE.replace("1.9 lb", "250 lb")
    answer = {**MAKER_ANSWER,
              "item_weights": [{"value": 250, "unit": "lb", "variant": "",
                                "quote": "Item Weight\n250 lb"}]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer})
    assert "mass" not in est.params
    assert any("BLOCKED" in f and "above solid" in f for f in trace.flags)
    assert trace.candidates[0].mass is None


def test_mass_too_heavy_for_the_material_is_flagged_and_downgraded(tmp_path, photo):
    # 33 lb in a kettle-sized box (9 litres) is 1.8 times solid polypropylene:
    # too heavy for an all-plastic kettle, but a size or a material may be the
    # wrong number, so the mass is kept with a wide std & a flag.
    page = MAKER_PAGE.replace("1.9 lb", "33 lb")
    answer = {**MAKER_ANSWER, "materials": [],
              "item_weights": [{"value": 33, "unit": "lb", "variant": "",
                                "quote": "Item Weight\n33 lb"}]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer},
                        description={**DESCRIPTION, "materials": ["polypropylene"]})
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(33 * LB)                  # reported as found ...
    assert any("density check FAILED" in f and "above solid" in f for f in trace.flags)
    # ... but no longer as an exact match, & with a wide std.
    assert trace.candidates[trace.chosen].verdict.level == "exact"
    assert mass.source == "near_match" and "sanity check failed" in mass.note
    assert spread(mass) == pytest.approx(pipeline.SANITY_FAIL_REL_STD * mid(mass))


def test_density_check_bounds():
    box = (0.1, 0.1, 0.1)                                    # one litre
    note, flag = pipeline.density_check(1.0, box, ["stainless steel"])
    assert "passed" in note and flag == ""                   # 1,000 kg/m^3: hollow steel
    note, flag = pipeline.density_check(12.0, box, ["stainless steel"])
    assert note == "" and "above solid steel" in flag and "BLOCKED" in flag   # 12,000 > 8,050 x 1.2
    assert "BLOCKED" in pipeline.density_check(12.0, box, ["unobtainium"])[1]  # any material
    note, flag = pipeline.density_check(0.05, box, ["stainless steel"])
    assert "under 1%" in flag                                # 50 kg/m^3: thinner than foil
    # A dense part is allowed if ANY named material is dense enough.
    note, flag = pipeline.density_check(3.0, box, ["polypropylene", "stainless steel"])
    assert "passed" in note
    # No material, size or mass: no check, no claim.
    assert pipeline.density_check(1.0, box, ["unobtainium"]) == ("", "")
    assert pipeline.density_check(1.0, None, ["glass"]) == ("", "")


def test_center_of_mass_default_without_dimensions():
    com = pipeline.default_center_of_mass(None)
    assert com["com_x"].std == pipeline.COM_STD_M_WITHOUT_SIZE
    assert com["com_x"].mean == 0.0 and "no measured size" in com["com_x"].note


def test_center_of_mass_default_matches_the_learned_estimator():
    # Search & the learned estimator must hand Part A the same default.
    from physest.estimator.estimate import object_estimate
    dims = (0.3, 0.2, 0.1)
    theirs = object_estimate("x", dims, mu_log_density=6.0, sigma_log=0.5).params
    ours = pipeline.default_center_of_mass(dims)
    for name in ("com_x", "com_y"):
        assert ours[name] == theirs[name]


# ---------- the variant rule, through the pipeline ----------
VARIANT_PAGE = """\
Acme Kettle KT-200 family
Weight
KT-200: 1.9 lb
KT-200 XL: 2.6 lb
"""
VARIANT_ANSWER = {**EMPTY_ANSWER, "item_weights": [
    {"value": 1.9, "unit": "lb", "quote": "KT-200: 1.9 lb", "variant": "KT-200"},
    {"value": 2.6, "unit": "lb", "quote": "KT-200 XL: 2.6 lb", "variant": "KT-200 XL"}]}


def test_variant_named_by_the_description_is_chosen(tmp_path, photo):
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme kettles")], dims=None,
                        fetched=[(MAKER_URL, VARIANT_PAGE)], answers={MAKER_URL: VARIANT_ANSWER})
    specs = trace.candidates[0].specs
    assert specs.item_weight.value == pytest.approx(1.9 * LB)
    assert "chose 'KT-200'" in specs.item_weight.note
    # Both options stay visible, & no spread is added when the choice is clear.
    assert specs.item_weight_options[1].value == pytest.approx(2.6 * LB)
    assert specs.item_weight_spread is None and specs.other == {}
    assert mid(est.params["mass"]) == pytest.approx(1.9 * LB)

    xl = {**DESCRIPTION, "model_text": "KT-200 XL"}
    est, trace, _ = run(tmp_path / "xl", photo, results=[(MAKER_URL, "Acme kettles")],
                        dims=None, fetched=[(MAKER_URL, VARIANT_PAGE)],
                        answers={MAKER_URL: VARIANT_ANSWER}, description=xl)
    assert mid(est.params["mass"]) == pytest.approx(2.6 * LB)


def test_undecidable_variants_give_the_midpoint_and_a_wider_std(tmp_path, photo):
    page = ("Acme Kettle KT-200\nWeight\nIncluding lid\n2.2 lb\nExcluding lid\n1.8 lb\n"
            'Product Dimensions\n9.5" x 8.25" x 7"\n')
    answer = {**MAKER_ANSWER, "shipping_weight": None, "materials": [], "item_weights": [
        {"value": 2.2, "unit": "lb", "quote": "Including lid\n2.2 lb", "variant": "Including lid"},
        {"value": 1.8, "unit": "lb", "quote": "Excluding lid\n1.8 lb", "variant": "Excluding lid"}]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer})
    mass, specs = est.params["mass"], trace.candidates[0].specs
    assert mid(mass) == pytest.approx(2.0 * LB)                       # the midpoint
    assert specs.item_weight_spread == pytest.approx(0.2 * LB)
    # Exact-match std, the half-range & the rounding, combined as independent errors.
    assert spread(mass) == pytest.approx(math.hypot(2.0 * LB * 0.10, 0.2 * LB, HALF_DIGIT))
    assert mid(mass) - spread(mass) < 1.8 * LB and mid(mass) + spread(mass) > 2.2 * LB
    assert "several item weights" in mass.note and mass.reference == MAKER_URL
    assert "midpoint" in specs.item_weight.note


# ---------- cache ----------
def test_rerun_is_served_entirely_from_the_cache(tmp_path, photo):
    query = ObjectQuery(id="kettle_01", image_paths=(photo,), dimensions_m=OURS)
    cache_dir = tmp_path / "cache"

    def get(url):
        return f"<html><title>Acme Kettle KT-200</title><body><pre>{MAKER_PAGE}</pre></body></html>"

    # First run: describe, search & extract all go to the (fake) API, & the
    # page is fetched by us because search did not open it.
    client = FakeClient([text_response(DESCRIPTION),
                         search_response([(MAKER_URL, "Acme Kettle KT-200")]),
                         text_response(MAKER_ANSWER), text_response(SAME_REPLY)])
    cache = Cache(cache_dir)
    first, trace1 = pipeline.run_pipeline(
        query, estimator=False, cache=cache, client=client,
        fetch=lambda u: fetch.fetch_page(u, cache, get=get))
    assert client.responses == [] and trace1.cost["requests"] == 4   # + the photo check
    assert trace1.cost["cost_usd"] > 0
    assert mid(first.params["mass"]) == pytest.approx(1.9 * LB)
    # The extract call went through the shared path: cached under its own step.
    assert (cache_dir / "extract").is_dir() and (cache_dir / "fetch").is_dir()
    assert (cache_dir / "verify").is_dir()

    # Second run, offline: no API client responses & an HTTP function that
    # must not be called. Same estimate, nothing spent.
    def must_not_fetch(url):
        raise AssertionError("the page should have come from the cache")
    offline = Cache(cache_dir, offline=True)
    second, trace2 = pipeline.run_pipeline(
        query, estimator=False, cache=offline, client=FakeClient([]),
        fetch=lambda u: fetch.fetch_page(u, offline, get=must_not_fetch))
    assert second == first
    assert trace2.cost["requests"] == 0 and trace2.cost["cost_usd"] == 0


def test_offline_with_an_empty_cache_raises(tmp_path, photo):
    query = ObjectQuery(id="k", image_paths=(photo,))
    with pytest.raises(CacheMiss):
        pipeline.run_pipeline(query, estimator=False, cache=Cache(tmp_path / "c", offline=True),
                              client=FakeClient([]))


def test_a_failed_fetch_is_cached_too(tmp_path):
    cache, calls = Cache(tmp_path), []

    def get(url):
        calls.append(url)
        raise fetch.FetchError("HTTP 403")
    for _ in range(2):
        with pytest.raises(fetch.FetchError, match="HTTP 403"):
            fetch.fetch_page("https://x.example/p", cache, get=get)
    assert calls == ["https://x.example/p"]      # the site was contacted once


@pytest.mark.parametrize("error", ["HTTP 503", "HTTP 429", "TimeoutError: timed out",
                                   "URLError: connection reset"])
def test_a_transient_failure_is_retried_but_still_replays_offline(tmp_path, error):
    cache, calls = Cache(tmp_path), []

    def get(url):
        calls.append(url)
        if len(calls) == 1:
            raise fetch.FetchError(error)
        return "<title>Kettle</title><p>1.9 lb</p>"
    url = "https://x.example/p"
    with pytest.raises(fetch.FetchError, match=error):
        fetch.fetch_page(url, cache, get=get)
    # Offline, the run is repeated as it happened: the failure, not a crash.
    with pytest.raises(fetch.FetchError, match=error):
        fetch.fetch_page(url, Cache(tmp_path, offline=True), get=get)
    assert len(calls) == 1
    # Online, the site is asked again, & the good answer is then kept.
    assert "1.9 lb" in fetch.fetch_page(url, cache, get=get)[1]
    assert "1.9 lb" in fetch.fetch_page(url, cache, get=get)[1]
    assert len(calls) == 2


AMAZON_WALL = ("Amazon.com \n Click the button below to continue shopping\n Continue shopping \n "
               "Conditions of Use \n Privacy Policy \n \u00a9 1996-2025, Amazon.com, Inc. or its affiliates")
WALMART_WALL = ("Robot or human? \n Robot or human?\n Activate and hold the button to confirm that "
                "you\u2019re human. Thank You!\n Terms of Use \n Privacy Policy")


def test_a_bot_wall_is_recognised_but_a_product_page_is_not():
    assert fetch.is_challenge_page(AMAZON_WALL) and fetch.is_challenge_page(WALMART_WALL)
    assert not fetch.is_challenge_page(MAKER_PAGE) and not fetch.is_challenge_page("")
    # A real page that happens to contain such words is long.
    assert not fetch.is_challenge_page(MAKER_PAGE + "A toy: robot or human? " * 100)


def test_bot_walls_do_not_use_up_reading_slots(tmp_path, photo):
    walls = [("https://a.example/1", "Acme Kettle KT-200"), ("https://b.example/2", "Acme Kettle KT-200")]
    shop = "https://shop.example/acme-kt-200"
    est, trace, _ = run(
        tmp_path, photo, results=walls + [(shop, "Acme Kettle KT-200")],
        fetched=[(walls[0][0], AMAZON_WALL)],              # search's own copy can be a wall too
        pages={walls[0][0]: AMAZON_WALL, walls[1][0]: WALMART_WALL, shop: MAKER_PAGE},
        answers={shop: MAKER_ANSWER}, max_candidates=1)
    assert [bool(t.skipped) for t in trace.candidates] == [True, True, False]
    assert all("bot check" in t.skipped for t in trace.candidates[:2])
    assert est.params["mass"].source == "exact_match"


def test_search_text_near_the_token_cap_counts_as_cut_off():
    # Search's 5,000-token cap was seen to bite from about 12,000 characters.
    url, cut = "https://x.example/p", "x" * 12_000
    _, text, source, _ = pipeline.page_text_for(
        Candidate(url=url, page_text=cut), fake_fetch({url: cut + " 1.9 lb"}))
    assert source == "own fetch" and text.endswith("1.9 lb")


# ---------- fetch helpers ----------
def test_html_to_text_keeps_table_cells_on_their_own_lines():
    page = ("<html><head><title>Acme &amp; Co</title><style>p{}</style></head><body>"
            "<script>var weight='9 lb'</script><table><tr><th>Item Weight</th>"
            "<td>1.9&nbsp;lb</td></tr></table><!-- 5 lb --></body></html>")
    title, text = fetch.html_to_text(page)
    assert title == "Acme & Co"
    assert text.split("\n")[-2:] == ["Item Weight", " 1.9\xa0lb"] or "1.9" in text
    assert "9 lb'" not in text and "5 lb" not in text    # script & comment are gone
    assert extract.extract_specs_regex(
        Candidate(url="u", page_text=text)).item_weight.value == pytest.approx(1.9 * LB)


def test_http_get_survives_a_malformed_address(monkeypatch):
    # A raw space & an accented letter in the address: encoded, not a crash.
    seen = []

    def urlopen(request, timeout):
        seen.append(request.full_url)
        raise fetch.http.client.InvalidURL("still refused")
    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    with pytest.raises(fetch.FetchError, match="InvalidURL"):
        fetch.http_get("https://shop.example/search?q=Alesto Am\u00eandoas&x=%20y")
    assert seen == ["https://shop.example/search?q=Alesto%20Am%C3%AAndoas&x=%20y"]


def test_http_get_rejects_non_http_urls():
    with pytest.raises(fetch.FetchError, match="not an http"):
        fetch.http_get("file:///etc/hosts")


# ---------- describe failure ----------
def test_unusable_description_still_returns_a_valid_estimate(tmp_path, photo):
    bad = {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "{"}],
           "usage": {"input_tokens": 10, "output_tokens": 10}}
    query = ObjectQuery(id="k", image_paths=(photo,), dimensions_m=OURS)
    est, trace = pipeline.run_pipeline(query, estimator=False, cache=Cache(tmp_path / "c"),
                                       client=FakeClient([bad]))
    assert "mass" not in est.params and est.params["friction"].source == "default"
    assert any("describe failed" in e for e in trace.errors)
    assert est_format.from_dict(est_format.to_dict(est)) == est


# ---------- printing & the command line ----------
def test_format_trace_shows_the_evidence(tmp_path, photo):
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER})
    text = pipeline.format_trace(est, trace)
    for expected in ("== 1. Description ==", "<== CHOSEN", "text: search fetch",
                     "item weight: 0.8618 kg", "'Item Weight\\n1.9 lb'", "verdict: exact",
                     "dimensions agree", "[exact_match]", "[material_table]",
                     "== 5. Cost of this run =="):
        assert expected in text
    json.dumps(pipeline.trace_to_dict(trace))    # the trace can be saved as JSON


def test_cli_offline_prints_the_trace_and_writes_the_estimate(tmp_path, photo, capsys):
    # Fill the cache through the library with fakes, then run the real CLI offline.
    cache_dir = tmp_path / "cache"
    client = FakeClient([text_response(DESCRIPTION),
                         search_response([(MAKER_URL, "Acme Kettle KT-200")],
                                         fetched=[(MAKER_URL, MAKER_PAGE)]),
                         text_response(MAKER_ANSWER), text_response(SAME_REPLY)])
    dims = [f"{d:.6f}" for d in OURS]
    query = ObjectQuery(id="kettle", image_paths=(photo,),
                        dimensions_m=tuple(float(d) for d in dims))
    pipeline.run_pipeline(query, estimator=False, blocked_domains=("amazon.com",),
                          cache=Cache(cache_dir), client=client)
    out, trace_out = tmp_path / "out" / "kettle.json", tmp_path / "out" / "trace.json"
    pipeline.main(["--image", photo, "--dims", *dims, "--block", "amazon.com",
                   "--cache-dir", str(cache_dir), "--offline", "--no-estimator",
                   "--out", str(out), "--trace-out", str(trace_out)])
    printed = capsys.readouterr().out
    assert "verdict: exact" in printed and f"estimate written to {out}" in printed
    loaded = est_format.load(out)
    assert loaded.params["mass"].source == "exact_match"
    assert json.loads(trace_out.read_text())["chosen"] == 0


# ---------- the photo check ----------
def test_photo_check_caps_an_exact_page_at_near(tmp_path, photo):
    # Size & text say "exact", but the photo check says this is a sibling
    # variant: the estimate is a near match with the wider std.
    check = fake_check({MAKER_URL: "sibling"})
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                        check=check)
    t = trace.candidates[0]
    assert t.photo_check.relation == "sibling" and t.verdict.level == "near"
    mass = est.params["mass"]
    assert mass.source == "near_match"
    assert spread(mass) == pytest.approx(math.hypot(mid(mass) * to_estimate.NEAR_REL_STD, HALF_DIGIT))
    assert "photo check: sibling" in pipeline.format_trace(est, trace)


def test_photo_check_moves_on_to_the_next_best_page(tmp_path, photo):
    # The best page is rejected by the photo check, so the runner-up is
    # checked too & becomes the choice.
    other = "https://shop.example/acme-kt-200"
    check = fake_check({MAKER_URL: "different"})
    est, trace, _ = run(
        tmp_path, photo,
        results=[(MAKER_URL, "Acme Kettle KT-200"), (other, "Acme KT-200 kettle")],
        fetched=[(MAKER_URL, MAKER_PAGE), (other, MAKER_PAGE)],
        answers={MAKER_URL: MAKER_ANSWER, other: MAKER_ANSWER}, check=check)
    assert check.calls == [MAKER_URL, other]
    assert trace.candidates[0].verdict.level == "none"
    assert trace.candidates[trace.chosen].url == other
    assert est.params["mass"].source == "exact_match"


def test_photo_check_can_be_turned_off_and_only_pages_with_a_mass_are_checked(tmp_path, photo):
    check = fake_check()
    run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
        check=check, photo_checks=0)
    assert check.calls == []
    # A page with no weight gives no mass: not worth a call.
    run(tmp_path / "b", photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
        fetched=[(MAKER_URL, "Acme Kettle KT-200. No specs.")],
        answers={MAKER_URL: EMPTY_ANSWER}, check=check)
    assert check.calls == []


def test_failed_photo_check_counts_as_unclear(tmp_path, photo):
    from physest.search.verify import VerifyError

    def broken(query, description, title, url, specs):
        raise VerifyError("model stopped early (max_tokens)")
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                        check=broken)
    assert trace.candidates[0].verdict.level == "near"       # never left as "exact"
    assert any("photo check failed" in e for e in trace.errors)


# ---------- the second reading ----------
XL_URL = "https://acme.example/kt-200-xl"
XL_PAGE = MAKER_PAGE.replace("KT-200", "KT-200 XL")


def test_second_reading_corrects_the_description_and_searches_again(tmp_path, photo):
    # The first reading says "KT-100", a smaller sibling. Its page is 30%
    # smaller than our object, so it is only a near match. The second reading
    # names the KT-200 & one more search finds its page: an exact match.
    small_url = "https://acme.example/kt-100"
    small_page = ("Acme Stovetop Kettle KT-100\nItem Weight\n1.2 lb\n"
                  'Product Dimensions\n6.65" x 5.78" x 4.9"\n')
    small_answer = {**EMPTY_ANSWER,
                    "item_weights": [{"value": 1.2, "unit": "lb", "variant": "",
                                      "quote": "Item Weight\n1.2 lb"}],
                    "dimensions": [{"value": v, "unit": '"', "quote": '6.65" x 5.78" x 4.9"'}
                                   for v in (6.65, 5.78, 4.9)]}
    seen = {}

    def revise(query, description, pages):
        seen["pages"] = pages
        return Revision(changed=True, brand="Acme", model_text="KT-200",
                        query="Acme KT-200 kettle", reason="measured size fits the KT-200")

    client = FakeClient([
        # Nothing is printed on the object: "KT-100" is only the describer's guess.
        text_response({**DESCRIPTION, "model_text": "", "search_queries": ["Acme KT-100 kettle"]}),
        search_response([(small_url, "Acme Kettle KT-100")], fetched=[(small_url, small_page)]),
        search_response([(small_url, "Acme Kettle KT-100"), (MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)]),
    ])
    query = ObjectQuery(id="kettle_01", image_paths=(photo,), dimensions_m=OURS)
    est, trace = pipeline.run_pipeline(
        query, estimator=False, cache=Cache(tmp_path / "cache"), client=client,
        fetch=fake_fetch({}),
        complete=fake_complete({small_url: small_answer, MAKER_URL: MAKER_ANSWER}),
        check=fake_check(), revise=revise)

    # The second reading was shown the page read so far, with its stated size.
    assert [p[1] for p in seen["pages"]] == [small_url]
    assert trace.revision.changed and trace.revised_description.model_text == "KT-200"
    # Its search used the corrected query, & only the NEW page was read.
    assert "Acme KT-200 kettle" in str(client.requests[2]["messages"])
    assert [(t.url, t.round) for t in trace.candidates] == [(small_url, 1), (MAKER_URL, 2)]
    assert trace.candidates_found == 2
    assert trace.candidates[trace.chosen].url == MAKER_URL
    assert est.params["mass"].source == "exact_match"
    assert mid(est.params["mass"]) == pytest.approx(1.9 * LB)
    assert est.label == "Acme KT-200 kettle"
    assert "Second reading" in pipeline.format_trace(est, trace)


def test_second_reading_is_skipped_when_a_page_is_exact(tmp_path, photo):
    def must_not_run(query, description, pages):
        raise AssertionError("an exact match needs no second reading")
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                        revise=must_not_run)
    assert trace.revision is None and est.params["mass"].source == "exact_match"


def test_second_reading_with_nothing_new_changes_nothing(tmp_path, photo):
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                        check=fake_check({MAKER_URL: "unclear"}))
    assert trace.revision is not None and not trace.revision.changed
    assert trace.revised_description is None and len(trace.candidates) == 1


# ---------- the maker's own page ----------
def test_makers_page_is_preferred_and_a_disagreeing_reseller_widens_the_std(tmp_path, photo):
    # The reseller comes first in the search results & says 2.4 lb; the
    # maker's own site says 1.9 lb. Both pass as exact.
    reseller = "https://shop.example/acme-kt-200"
    reseller_page = MAKER_PAGE.replace("1.9 lb", "2.4 lb")
    reseller_answer = {**MAKER_ANSWER,
                       "item_weights": [{"value": 2.4, "unit": "lb", "variant": "",
                                         "quote": "Item Weight\n2.4 lb"}]}
    est, trace, _ = run(
        tmp_path, photo,
        results=[(reseller, "Acme KT-200 kettle"), (MAKER_URL, "Acme Kettle KT-200")],
        fetched=[(reseller, reseller_page), (MAKER_URL, MAKER_PAGE)],
        answers={reseller: reseller_answer, MAKER_URL: MAKER_ANSWER})
    chosen = trace.candidates[trace.chosen]
    assert chosen.url == MAKER_URL and chosen.maker
    # The maker's page is also read first, whatever order search listed them in.
    assert [t.maker for t in trace.candidates] == [True, False]
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(1.9 * LB)                 # the maker's value
    assert spread(mass) == pytest.approx(0.5 * LB)                  # widened to reach 2.4 lb
    assert "disagrees with the maker's page" in mass.note and reseller in mass.note
    assert mass.reference == MAKER_URL
    assert "maker's own site" in trace.chosen_why


def test_a_reseller_exact_page_still_beats_a_near_maker_page(tmp_path, photo):
    reseller = "https://shop.example/acme-kt-200"
    maker_no_size = MAKER_PAGE.replace('Product Dimensions\n9.5" x 8.25" x 7"\n', "")
    est, trace, _ = run(
        tmp_path, photo,
        results=[(MAKER_URL, "Acme Kettle KT-200"), (reseller, "Acme KT-200 kettle")],
        fetched=[(MAKER_URL, maker_no_size), (reseller, MAKER_PAGE)],
        answers={MAKER_URL: {**MAKER_ANSWER, "dimensions": []}, reseller: MAKER_ANSWER})
    assert trace.candidates[trace.chosen].url == reseller


# ---------- the contact material ----------
def test_friction_uses_the_contact_material_before_the_page_materials(tmp_path, photo):
    # A steel kettle on a rubber base: the exact page lists stainless steel,
    # but the describer said the surface on the table is rubber.
    description = {**DESCRIPTION, "materials": ["stainless steel"], "contact_material": "rubber"}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                        description=description)
    assert trace.description.materials == ("rubber", "stainless steel")
    assert trace.material == "rubber"
    # The density check still sees every material, so steel keeps it sane.
    assert any("density check passed" in n for n in trace.notes)


def test_every_search_result_is_kept_in_the_trace(tmp_path, photo):
    results = [(f"https://shop.example/p{i}", f"Acme kettle {i}") for i in range(5)]
    pages = {u: "Acme kettle. No specs here." for u, _ in results}
    est, trace, _ = run(tmp_path, photo, results=results, pages=pages,
                        answers={u: EMPTY_ANSWER for u in pages}, max_candidates=2)
    assert trace.candidates_all == results and len(trace.candidates) == 2


def test_unreadable_pages_do_not_use_up_reading_slots(tmp_path, photo):
    # Two dead links come first; with one slot, the third page is still read.
    dead = [("https://dead.example/a", "Acme Kettle KT-200"),
            ("https://dead.example/b", "Acme Kettle KT-200")]
    shop = "https://shop.example/acme-kt-200"
    est, trace, fetcher = run(tmp_path, photo, results=dead + [(shop, "Acme Kettle KT-200")],
                              pages={shop: MAKER_PAGE}, answers={shop: MAKER_ANSWER},
                              max_candidates=1)
    assert [bool(t.skipped) for t in trace.candidates] == [True, True, False]
    assert est.params["mass"].source == "exact_match"


def test_no_weight_anywhere_triggers_one_search_for_the_spec_sheet(tmp_path, photo):
    # The first page names the product but lists no weight; the second
    # reading has nothing to add. One extra search for "... weight
    # specifications" finds a page that does.
    shop = "https://shop.example/acme-kt-200"
    client = FakeClient([
        text_response(DESCRIPTION),
        search_response([(shop, "Acme Kettle KT-200")],
                        fetched=[(shop, "Acme Kettle KT-200. A fine kettle.")]),
        search_response([(MAKER_URL, "Acme Kettle KT-200 specifications")],
                        fetched=[(MAKER_URL, MAKER_PAGE)]),
    ])
    query = ObjectQuery(id="kettle_01", image_paths=(photo,), dimensions_m=OURS)
    est, trace = pipeline.run_pipeline(
        query, estimator=False, cache=Cache(tmp_path / "cache"), client=client,
        fetch=fake_fetch({}),
        complete=fake_complete({shop: EMPTY_ANSWER, MAKER_URL: MAKER_ANSWER}),
        check=fake_check(), revise=no_revision)
    assert trace.extra_query == "Acme KT-200 kettle weight specifications"
    assert trace.extra_query in str(client.requests[2]["messages"])
    assert trace.revised_description is None
    assert est.params["mass"].source == "exact_match"


def test_reading_order_puts_the_makers_site_first():
    from physest.search.describe import parse_description
    d = parse_description(DESCRIPTION)
    cands = [Candidate(url="https://shop.example/acme-kt-200", title="Acme KT-200 kettle",
                       page_text="text"),
             Candidate(url="https://www.acme.example/kt-200", title="KT-200")]
    assert pipeline.reading_order(cands, d)[0].url == "https://www.acme.example/kt-200"


# ---------- limits on the second reading ----------
def described(**changes):
    from physest.search.describe import parse_description
    return parse_description({**DESCRIPTION, **changes})


def page_row(dims=None):
    from physest.search.types import ProductSpecs
    return ("title", "https://shop.example/p", ProductSpecs(url="https://shop.example/p",
                                                            dimensions_m=dims), None)


def test_quantities_are_read_the_same_however_they_are_written():
    assert pipeline.quantities("Quencher 40 oz, 1.18 L (40OZ)") == {"40 oz", "1.18 l"}
    assert pipeline.quantities('18oz bottle, 1.0 Litre, 7" wide') == {"18 oz", "1 l", "7 in"}
    assert pipeline.quantities("HERO12 Black KT-200") == set()       # model numbers are not sizes


def test_second_reading_may_not_drop_text_printed_on_the_object():
    d = described(model_text="KT-200 40 oz")
    r = Revision(changed=True, brand="Acme", model_text="KT-200 30 oz", query="Acme KT-200 30 oz")
    assert "'40 oz'" in pipeline.revision_problem(d, r, [page_row(OURS)], OURS)
    keeps = Revision(changed=True, brand="Acme", model_text="Acme KT-200 kettle, 40 oz",
                     query="Acme KT-200 40 oz kettle")
    assert pipeline.revision_problem(d, keeps, [], OURS) == ""


def test_second_reading_needs_a_matching_page_to_name_a_new_size():
    d = described(model_text="", search_queries=["Acme kettle 18 oz"])
    r = Revision(changed=True, brand="Acme", model_text="Acme kettle 20 oz",
                 query="Acme kettle 20 oz")
    off = tuple(1.4 * x for x in OURS)
    assert "without a page" in pipeline.revision_problem(d, r, [page_row(OURS)], OURS)
    cites = dataclasses.replace(r, support_page=1)
    assert "off the measured size" in pipeline.revision_problem(d, cites, [page_row(off)], OURS)
    assert "states no size" in pipeline.revision_problem(d, cites, [page_row()], OURS)
    assert "no measured size" in pipeline.revision_problem(d, cites, [page_row(OURS)], None)
    assert pipeline.revision_problem(d, cites, [page_row(OURS)], OURS) == ""
    # Naming the product without a new size needs no support.
    named = Revision(changed=True, brand="Acme", model_text="Acme Voyager", query="Acme Voyager")
    assert pipeline.revision_problem(d, named, [], OURS) == ""


def test_a_refused_correction_is_recorded_and_not_used(tmp_path, photo):
    url = "https://shop.example/acme-kettle"
    page = MAKER_PAGE.replace('Product Dimensions\n9.5" x 8.25" x 7"\n', "")

    def revise(query, description, pages):
        return Revision(changed=True, brand="Acme", model_text="KT-200 2 qt",
                        query="Acme KT-200 2 qt kettle", reason="looks bigger")

    est, trace, _ = run(tmp_path, photo, results=[(url, "Acme Kettle KT-200")],
                        fetched=[(url, page)], answers={url: {**MAKER_ANSWER, "dimensions": []}},
                        revise=revise)
    assert not trace.revision.changed and "2 qt" in trace.revision.rejected
    assert trace.revised_description is None and trace.extra_query == ""
    assert "REFUSED" in pipeline.format_trace(est, trace)


# ---------- editions of one model on the same site ----------
def test_editions_on_one_site_give_the_midpoint_with_their_spread(tmp_path, photo):
    other = "https://acme.example/kt-200-anniversary"
    other_answer = {**MAKER_ANSWER, "item_weights": [
        {"value": 2.1, "unit": "lb", "variant": "", "quote": "Item Weight\n2.1 lb"}]}
    check = fake_check()
    est, trace, _ = run(
        tmp_path, photo,
        results=[(MAKER_URL, "Acme Kettle KT-200"), (other, "Acme Kettle KT-200 Anniversary")],
        fetched=[(MAKER_URL, MAKER_PAGE), (other, MAKER_PAGE.replace("1.9 lb", "2.1 lb"))],
        answers={MAKER_URL: MAKER_ANSWER, other: other_answer}, check=check)
    assert check.calls == [MAKER_URL]                      # the photo is not asked to pick one
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(2.0 * LB)
    assert mass.std >= 0.1 * LB and "colours or editions" in mass.note
    assert any("colours or editions" in f for f in trace.flags)


# ---------- the data sanity check ----------
def test_page_density_flag_catches_a_page_that_contradicts_itself():
    from physest.search.types import ProductSpecs, SpecValue
    heavy = ProductSpecs(url="u", item_weight=SpecValue(50.0, "kg", "50 kg"),
                         dimensions_m=(0.1, 0.1, 0.1))            # 50,000 kg/m^3
    assert "page data check FAILED" in pipeline.page_density_flag(heavy, ("stainless steel",))
    fine = dataclasses.replace(heavy, item_weight=SpecValue(1.0, "kg", "1 kg"))
    assert pipeline.page_density_flag(fine, ("stainless steel",)) == ""
    assert pipeline.page_density_flag(heavy, ("unobtainium",)) == ""      # unknown material


def test_a_page_with_an_impossible_weight_loses_to_a_sane_one(tmp_path, photo):
    # The first page says 0.28 g for a kettle; the second, same match level, 1.9 lb.
    bad, good = "https://shop.example/a", "https://other.example/b"
    page = MAKER_PAGE.replace('Product Dimensions\n9.5" x 8.25" x 7"\n', "")
    answer = {**MAKER_ANSWER, "dimensions": []}
    bad_answer = {**answer, "item_weights": [
        {"value": 0.28, "unit": "g", "variant": "", "quote": "Item Weight\n0.28 g"}]}
    est, trace, _ = run(
        tmp_path, photo, results=[(bad, "Acme Kettle KT-200"), (good, "Acme Kettle KT-200")],
        fetched=[(bad, page.replace("1.9 lb", "0.28 g")), (good, page)],
        answers={bad: bad_answer, good: answer})
    assert "density check FAILED" in trace.candidates[0].insane
    assert trace.candidates[trace.chosen].url == good
    assert mid(est.params["mass"]) == pytest.approx(1.9 * LB) and trace.flags == []
    assert "SANITY" in pipeline.format_trace(est, trace)


def test_without_a_brand_a_near_match_is_a_lookalike_with_a_wide_std(tmp_path, photo):
    url = "https://shop.example/some-kettle"
    est, trace, _ = run(tmp_path, photo, results=[(url, "Stovetop kettle")],
                        fetched=[(url, MAKER_PAGE.replace("Acme ", "").replace("KT-200", ""))],
                        answers={url: MAKER_ANSWER},
                        description={**DESCRIPTION, "brand": "", "model_text": "",
                                     "search_queries": ["steel stovetop kettle"]})
    mass = est.params["mass"]
    assert trace.candidates[0].photo_check.relation == "same"      # the fake says "same" ...
    assert mass.source == "near_match" and "look-alike" in mass.note
    assert spread(mass) == pytest.approx(
        math.hypot(mid(mass) * to_estimate.NEAR_NO_DIMS_REL_STD, HALF_DIGIT))


# ---------- packaged consumables: net weight, packs, no dimensions ----------
GROCERY = {"category": "canned meat", "brand": "Brandt", "model_text": "Classic Luncheon NET WT 12 OZ (340g)",
           "materials": ["steel"], "features": ["blue can"],
           "search_queries": ["Brandt Classic Luncheon meat 12 oz can"], "confidence": 0.9}
CAN = (0.10, 0.06, 0.08)
NET_ANSWER = {**EMPTY_ANSWER, "net_content_weight": {
    "value": 12, "unit": "OZ", "quote": "NET WT 12 OZ (340g)"}}


def grocery_run(tmp_path, photo, title, page, answer, **kwargs):
    url = "https://grocer.example/brandt-luncheon"
    est, trace, _ = run(tmp_path, photo, results=[(url, title)], fetched=[(url, page)],
                        answers={url: answer}, description=GROCERY, dims=CAN, **kwargs)
    return est, trace


def test_net_weight_gets_a_packaging_allowance_and_can_be_exact_without_dimensions(tmp_path, photo):
    title = "Brandt Classic Luncheon Meat, NET WT 12 OZ (340g)"
    est, trace = grocery_run(tmp_path, photo, title, title + "\nCanned meat.", NET_ANSWER)
    t = trace.candidates[0]
    assert t.specs.net_weight.value == pytest.approx(12 * LB / 16) and t.specs.item_weight is None
    assert t.verdict.level == "exact" and "lists no dimensions" in t.verdict.reasons[-1]
    mass = est.params["mass"]
    net = 12 * LB / 16
    # The describer saw a "blue can": B26's food-can line supplies the shell & its scatter.
    shell, shell_std, _ = allowance.shell_mass("food_can", net)
    assert mid(mass) == pytest.approx(net + shell)
    assert spread(mass) == pytest.approx(math.hypot(
        shell_std, to_estimate.EXACT_REL_STD * mid(mass), 0.0005))     # "340g": rounded to 1 g
    assert "food_can" in mass.note and "'blue can'" in mass.note
    assert mass.source == "exact_match" and "net weight of the contents" in mass.note
    assert "net weight of the contents" in trace.chosen_why


def test_exact_without_dimensions_needs_the_photo_check_and_the_stated_size(tmp_path, photo):
    title = "Brandt Classic Luncheon Meat, NET WT 12 OZ (340g)"
    # The photo check does not say "same": near.
    url = "https://grocer.example/brandt-luncheon"
    est, trace = grocery_run(tmp_path, photo, title, title, NET_ANSWER,
                             check=fake_check({url: "unclear"}))
    assert trace.candidates[0].verdict.level == "near"
    # Another size of the same product: near, whatever the photo check says.
    big = "Brandt Classic Luncheon Meat, NET WT 25 OZ (708g)"
    big_answer = {**EMPTY_ANSWER, "net_content_weight": {
        "value": 25, "unit": "OZ", "quote": "NET WT 25 OZ (708g)"}}
    est, trace = grocery_run(tmp_path / "b", photo, big, big, big_answer)
    assert trace.candidates[0].verdict.level == "near"


def test_a_pack_listing_is_divided_by_its_stated_count(tmp_path, photo):
    title = "Brandt Classic Luncheon Meat 12 oz (Pack of 12)"
    answer = {**EMPTY_ANSWER, "item_weights": [
        {"value": 9.6, "unit": "lb", "variant": "", "quote": "Item Weight: 9.6 lb"}]}
    est, trace = grocery_run(tmp_path, photo, title, title + "\nItem Weight: 9.6 lb", answer)
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(9.6 * LB / 12)
    assert "divided by 12" in mass.note and "divided by 12" in trace.candidates[0].pack
    assert mass.std / mid(mass) > to_estimate.PACK_REL_STD


def test_a_pack_listing_without_a_count_gives_no_mass(tmp_path, photo):
    title = "Brandt Classic Luncheon Meat 12 oz, case pack"
    answer = {**EMPTY_ANSWER, "item_weights": [
        {"value": 9.6, "unit": "lb", "variant": "", "quote": "Item Weight: 9.6 lb"}]}
    est, trace = grocery_run(tmp_path, photo, title, title + "\nItem Weight: 9.6 lb", answer)
    assert "mass" not in est.params
    assert any("count not stated" in n for n in trace.notes)


def test_our_object_being_the_pack_is_not_divided(tmp_path, photo):
    title = "Brandt Classic Luncheon Meat 12 oz (Pack of 12)"
    answer = {**EMPTY_ANSWER, "item_weights": [
        {"value": 9.6, "unit": "lb", "variant": "", "quote": "Item Weight: 9.6 lb"}]}
    url = "https://grocer.example/brandt-luncheon"
    est, trace, _ = run(tmp_path, photo, results=[(url, title)],
                        fetched=[(url, title + "\nItem Weight: 9.6 lb")], answers={url: answer},
                        description={**GROCERY, "search_queries": ["Brandt Luncheon 12 pack case"]},
                        dims=(0.4, 0.3, 0.1))
    assert mid(est.params["mass"]) == pytest.approx(9.6 * LB)
    assert trace.candidates[0].pack == ""


def test_another_size_of_a_packaged_product_gives_no_mass(tmp_path, photo):
    big = "Brandt Classic Luncheon Meat, NET WT 25 OZ (708g)"
    big_answer = {**EMPTY_ANSWER, "net_content_weight": {
        "value": 25, "unit": "OZ", "quote": "NET WT 25 OZ (708g)"}}
    est, trace = grocery_run(tmp_path, photo, big, big, big_answer)
    assert "mass" not in est.params
    assert "another size" in trace.candidates[0].pack


def test_a_box_denser_than_cardboard_is_fine_when_it_is_full_of_food(tmp_path, photo):
    # 1 lb of sugar in a 0.48 litre box is denser than solid cardboard.
    note, flag = pipeline.density_check(0.535, CAN, ["cardboard"], packaged=True)
    assert note and not flag
    assert "FAILED" in pipeline.density_check(0.535, CAN, ["cardboard"])[1]
    # ... but nothing is denser than steel, & that holds with no material at all.
    assert "BLOCKED" in pipeline.density_check(6.0, CAN, [], packaged=True)[1]
    # A few times the described material is downgraded, not blocked.
    flag = pipeline.density_check(1.3, CAN, ["rubber"])[1]
    assert "FAILED" in flag and "BLOCKED" not in flag


def test_a_mass_far_denser_than_the_material_is_blocked(tmp_path, photo):
    # 6 lb "for" a small steel can: 5,700 kg/m^3 would pass, so use 30 lb.
    title = "Brandt Classic Luncheon Meat 12 oz"
    answer = {**EMPTY_ANSWER, "item_weights": [
        {"value": 30, "unit": "lb", "variant": "", "quote": "Item Weight: 30 lb"}]}
    est, trace = grocery_run(tmp_path, photo, title, title + "\nItem Weight: 30 lb", answer)
    assert "mass" not in est.params
    assert any("BLOCKED" in f for f in trace.flags)
    assert "BLOCKED" in trace.candidates[0].insane


# ---------- the fallback: the learned estimator, when search gives no mass ----------
from estimates import ObjectEstimate as _Estimate, ParamEstimate as _Param  # noqa: E402
from physest.search import fallback  # noqa: E402

NO_WEIGHT_URL = "https://shop.example/kettle"


def fake_predict(source="learned_estimator", std=0.9, calls=None):
    """Stands in for physest.estimator.predict.predict."""
    def predict(image_path, dimensions_m, **extras):
        if calls is not None:
            calls.append((image_path, dimensions_m, extras))
        mass = _Param(mean=1.5, std=std, units="kg", source=source, reference=None,
                      note="the estimator's own note")
        return _Estimate(id=extras.get("item_id", "x"), label="", dimensions_m=dimensions_m,
                         params={"mass": mass})
    return predict


def no_weight_run(tmp_path, photo, **kwargs):
    """A run where the only page matches but lists no weight. The vision call (C1) is off unless a test asks."""
    kwargs.setdefault("vision", False)
    return run(tmp_path, photo, results=[(NO_WEIGHT_URL, "Acme Kettle KT-200")],
               fetched=[(NO_WEIGHT_URL, "Acme Kettle KT-200. A kettle.")],
               answers={NO_WEIGHT_URL: EMPTY_ANSWER}, **kwargs)


def test_no_mass_from_search_calls_the_learned_estimator(tmp_path, photo):
    calls = []
    est, trace, _ = no_weight_run(tmp_path, photo, estimator=fake_predict(calls=calls),
                                  estimator_checkpoints="some/folder")
    mass = est.params["mass"]
    # The estimator's answer, exactly as it gave it.
    assert (mass.mean, mass.std, mass.source, mass.note) == (
        1.5, 0.9, "learned_estimator", "the estimator's own note")
    # It was given the photo, the measured size & the checkpoint folder.
    (image, dims, extras), = calls
    assert image == photo and dims == OURS and extras["checkpoint_dir"] == "some/folder"
    # The trace says why search failed.
    assert "search gave no mass" in trace.fallback and "lists a weight" in trace.fallback
    assert "FALLBACK" in pipeline.format_trace(est, trace)
    assert est_format.from_dict(est_format.to_dict(est)) == est


def test_the_estimators_decline_signal_passes_through_untouched(tmp_path, photo):
    # When the estimator declines it answers with a wide prior & source
    # "default"; the pipeline must not relabel or narrow it.
    est, trace, _ = no_weight_run(tmp_path, photo,
                                  estimator=fake_predict(source="default", std=40.0))
    mass = est.params["mass"]
    assert mass.source == "default" and mass.std == 40.0
    assert "source 'default'" in trace.fallback


def test_missing_checkpoint_degrades_to_no_mass_with_a_note(tmp_path, photo):
    # The real predict, pointed at a folder with no trained heads.
    est, trace, _ = no_weight_run(tmp_path, photo, estimator=None,
                                  estimator_checkpoints=str(tmp_path / "no_heads"))
    assert "mass" not in est.params
    assert "learned estimator not available" in trace.fallback
    assert "run_v2 --save" in trace.fallback and "search gave no mass" in trace.fallback
    assert est_format.from_dict(est_format.to_dict(est)) == est


def test_a_crashing_estimator_never_crashes_the_pipeline(tmp_path, photo):
    def broken(image_path, dimensions_m, **extras):
        raise RuntimeError("encoder exploded")
    est, trace, _ = no_weight_run(tmp_path, photo, estimator=broken)
    assert "mass" not in est.params
    assert "learned estimator failed (RuntimeError: encoder exploded)" in trace.fallback


def test_estimator_is_not_asked_when_turned_off(tmp_path, photo):
    est, trace, _ = no_weight_run(tmp_path, photo, estimator=False)
    assert "mass" not in est.params and trace.fallback == ""
    # The search-only scoring (eval/answer_keys/ycb_mass.py) relies on this.
    est, trace, _ = run(tmp_path / "near", photo, **near_pages(1.9), estimator=False, vision=True)
    assert est.params["mass"] == trace.candidates[0].mass and trace.fusion == ""


def test_a_blocked_mass_falls_back_and_says_why(tmp_path, photo):
    page = MAKER_PAGE.replace("1.9 lb", "250 lb")
    answer = {**MAKER_ANSWER,
              "item_weights": [{"value": 250, "unit": "lb", "variant": "",
                                "quote": "Item Weight\n250 lb"}]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer},
                        estimator=fake_predict())
    assert est.params["mass"].source == "learned_estimator"
    assert "search gave no mass" in trace.fallback


def test_learned_mass_without_a_photo_file():
    query = ObjectQuery(id="x", image_paths=("/no/such/photo.jpg",), dimensions_m=None)
    assert fallback.learned_mass(query, predict_fn=fake_predict()) == (
        None, "learned estimator not used: photo /no/such/photo.jpg does not exist")


def test_the_pipeline_fallback_is_c1_unless_vision_is_off(tmp_path, photo, monkeypatch):
    # B32: the estimator's answer combined with one vision-model call; the trace says so.
    from physest.estimator import b29
    monkeypatch.setattr(b29, "ask", lambda kind, item, cache, client=None: {
        "mass_kg": 6.0, "low_kg": 3.0, "high_kg": 12.0})
    est, trace, _ = no_weight_run(tmp_path, photo, estimator=fake_predict(), vision=True)
    mass = est.params["mass"]
    assert mass.note.startswith("C1:") and mid(mass) > 1.5 and mass.source == "learned_estimator"
    assert "C1" in trace.fallback
    est, trace, _ = no_weight_run(tmp_path / "off", photo, estimator=fake_predict(), vision=False)
    assert est.params["mass"].mean == 1.5 and "unchanged" in trace.fallback


# ---------- B34: near pages that disagree, light objects, packs, the second reading ----------
NO_SIZE_PAGE = MAKER_PAGE.replace('Product Dimensions\n9.5" x 8.25" x 7"\n', "")


def near_pages(*pounds):
    """Pages that name the product but no size (so "near"), one per weight."""
    urls = [f"https://shop{i}.example/kt-200" for i in range(len(pounds))]
    return dict(
        results=[(u, "Acme Kettle KT-200") for u in urls],
        fetched=[(u, NO_SIZE_PAGE.replace("1.9 lb", f"{w} lb")) for u, w in zip(urls, pounds)],
        answers={u: {**MAKER_ANSWER, "dimensions": [], "item_weights": [
            {"value": w, "unit": "lb", "variant": "", "quote": f"Item Weight\n{w} lb"}]}
            for u, w in zip(urls, pounds)})


def test_near_pages_that_disagree_give_their_log_median_with_the_spread(tmp_path, photo):
    est, trace, _ = run(tmp_path, photo, **near_pages(4.0, 1.5, 2.0))
    alone = trace.candidates[trace.chosen].mass
    mass = est.params["mass"]
    assert mass.source == "near_match" and mid(mass) == pytest.approx(2.0 * LB)
    logs = [math.log(w) for w in (4.0, 1.5, 2.0)]
    scatter = statistics.stdev(logs)
    assert log_parts(mass)[1] == pytest.approx(math.hypot(log_parts(alone)[1], scatter))
    assert "3 near pages" in mass.note and any("3 near pages" in f for f in trace.flags)
    assert all(u in mass.reference for u, _ in near_pages(4.0, 1.5, 2.0)["results"])
    # Pages that agree leave the chosen page's estimate alone.
    est, trace, _ = run(tmp_path / "b", photo, **near_pages(1.9, 2.0))
    assert est.params["mass"] == trace.candidates[trace.chosen].mass


def test_a_light_open_object_is_flagged_but_not_demoted(tmp_path, photo):
    # An aluminium chair: 3.175 kg in 168 litres is 18.9 kg/m^3, under 1% of
    # solid aluminium, & right.
    dims = (15.5 * IN, 19.5 * IN, 34 * IN)
    quote = '15.5" x 19.5" x 34"'
    page = f"Acme Chair CH-100\nItem Weight\n3.175 kg\nDimensions\n{quote}\n"
    answer = {**EMPTY_ANSWER,
              "item_weights": [{"value": 3.175, "unit": "kg", "variant": "",
                                "quote": "Item Weight\n3.175 kg"}],
              "dimensions": [{"value": v, "unit": '"', "quote": quote} for v in (15.5, 19.5, 34)]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme Chair CH-100")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer}, dims=dims,
                        description={**DESCRIPTION, "category": "chair", "model_text": "CH-100",
                                     "materials": ["aluminium"]})
    mass = est.params["mass"]
    assert mass.source == "exact_match" and spread(mass) < 0.06 * mid(mass)
    assert any("under 1%" in f for f in trace.flags) and trace.candidates[0].insane == ""


def test_page_density_flag_uses_the_weight_of_one_unit():
    from physest.search.types import ProductSpecs, SpecValue
    # 21 clamps weigh 0.44 kg together; the listed size is one clamp's.
    specs = ProductSpecs(url="u", item_weight=SpecValue(0.44, "kg", "0.44 kg"),
                         dimensions_m=(0.0889, 0.0711, 0.0183))
    assert "FAILED" in pipeline.page_density_flag(specs, ["nylon"])
    assert pipeline.page_density_flag(specs, ["nylon"], units=21) == ""


def test_a_pack_page_is_not_called_insane_for_the_weight_of_the_whole_pack(tmp_path, photo):
    dims, quote = (0.089, 0.071, 0.018), "Size: 8.9 x 7.1 x 1.8 cm"
    page = f"Acme clamp KT-200 pack of 20\nItem Weight\n440 g\n{quote}\n"
    answer = {**EMPTY_ANSWER,
              "item_weights": [{"value": 440, "unit": "g", "variant": "",
                                "quote": "Item Weight\n440 g"}],
              "dimensions": [{"value": v, "unit": "cm", "quote": quote} for v in (8.9, 7.1, 1.8)]}
    est, trace, _ = run(tmp_path, photo, results=[(MAKER_URL, "Acme clamp KT-200, pack of 20")],
                        fetched=[(MAKER_URL, page)], answers={MAKER_URL: answer}, dims=dims,
                        description={**DESCRIPTION, "category": "clamp", "materials": ["nylon"]})
    assert mid(est.params["mass"]) == pytest.approx(0.022) and trace.flags == []
    assert est.params["mass"].source == "exact_match" and trace.candidates[0].insane == ""


def test_a_title_copied_by_the_second_reading_does_not_identify_that_page(tmp_path, photo):
    # Nothing is printed on the object & no brand was seen. The second reading
    # copies a page's title; that page must not become "exact" through it.
    title = "Borealis Kettle 2000 Steel"
    page = f"{title}\nItem Weight\n1.9 lb\nSize 9.5\" x 8.25\" x 7\"\n"
    quote = '9.5" x 8.25" x 7"'
    answer = {**EMPTY_ANSWER,
              "item_weights": [{"value": 1.9, "unit": "lb", "variant": "",
                                "quote": "Item Weight\n1.9 lb"}],
              "dimensions": [{"value": v, "unit": '"', "quote": quote} for v in (9.5, 8.25, 7)]}

    def revise(query, description, pages):
        return Revision(changed=True, brand="Borealis", model_text=title, query=title,
                        reason="page 1 fits", support_page=1)
    url = "https://shop.example/k"
    est, trace, _ = run(tmp_path, photo, results=[(url, title)], fetched=[(url, page)],
                        answers={url: answer}, revise=revise,
                        description={**DESCRIPTION, "brand": "", "model_text": "",
                                     "search_queries": ["steel kettle"]})
    assert trace.revision.changed and trace.revised_description.model_text == title
    assert trace.candidates[0].verdict.level == "near"
    assert est.params["mass"].source == "near_match" and "look-alike" in est.params["mass"].note
    # The corrected name still does its job: the search & the label.
    assert trace.extra_query == title and title in est.label


def test_pages_that_all_miss_trigger_the_spec_sheet_search_too(tmp_path, photo):
    url = "https://shop.example/hose-reel"
    est, trace, _ = run(tmp_path, photo, results=[(url, "Garden hose reel")],
                        fetched=[(url, "Garden hose reel.")], answers={url: EMPTY_ANSWER})
    assert trace.candidates[0].verdict.level == "none"
    assert trace.extra_query == "Acme KT-200 kettle weight specifications"
    # One extra search, not one per page, & none when the second reading is off.
    assert trace.cost["web_search_requests"] == 2
    est, trace, _ = run(tmp_path / "b", photo, results=[(url, "Garden hose reel")],
                        fetched=[(url, "Garden hose reel.")], answers={url: EMPTY_ANSWER},
                        second_reading=False)
    assert trace.extra_query == ""


# ---------- B34: a search mass is combined with the photo estimate ----------
def test_a_near_mass_is_fused_with_the_photo_estimate(tmp_path, photo):
    from physest.search.fuse import fuse
    calls = []
    est, trace, _ = run(tmp_path, photo, **near_pages(1.9), vision=False,
                        estimator=fake_predict(std=0.5, calls=calls))
    alone, mass = trace.candidates[0].mass, est.params["mass"]
    assert len(calls) == 1 and calls[0][0] == photo
    guess = _Param(mean=1.5, std=0.5, units="kg", source="learned_estimator",
                   note="the estimator's own note")
    assert mass == fuse(alone, guess)[0] and mid(alone) < mid(mass) < mid(guess)
    assert mass.source == "near_match" and "the estimator's own note" in mass.note
    assert "fused" in trace.fusion and trace.fallback == ""
    assert trace.fusion in pipeline.format_trace(est, trace)
    assert est_format.from_dict(est_format.to_dict(est)) == est


def test_an_exact_mass_is_not_moved_by_the_photo_estimate(tmp_path, photo):
    kwargs = dict(results=[(MAKER_URL, "Acme Kettle KT-200")], vision=False,
                  fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER})
    est, trace, _ = run(tmp_path, photo, estimator=fake_predict(), **kwargs)
    assert est.params["mass"] == trace.candidates[0].mass and "agrees" in trace.fusion
    est, trace, _ = run(tmp_path / "b", photo, estimator=fake_predict(std=0.1), **{
        **kwargs, "fetched": [(MAKER_URL, MAKER_PAGE.replace("1.9 lb", "0.5 lb"))],
        "answers": {MAKER_URL: {**MAKER_ANSWER, "item_weights": [
            {"value": 0.5, "unit": "lb", "variant": "", "quote": "Item Weight\n0.5 lb"}]}}})
    mass = est.params["mass"]
    assert mid(mass) == pytest.approx(0.5 * LB) and mass.source == "exact_match"
    assert spread(mass) > spread(trace.candidates[0].mass) and "contradicts" in mass.note
    assert any("contradicts" in f for f in trace.flags)


def test_a_missing_or_declining_photo_estimate_leaves_the_search_mass(tmp_path, photo):
    def broken(image_path, dimensions_m, **extras):
        raise RuntimeError("encoder exploded")
    est, trace, _ = run(tmp_path, photo, **near_pages(1.9), vision=False, estimator=broken)
    assert est.params["mass"] == trace.candidates[0].mass and "encoder exploded" in trace.fusion
    est, trace, _ = run(tmp_path / "b", photo, **near_pages(1.9), vision=False,
                        estimator=fake_predict(source="default"))
    assert est.params["mass"] == trace.candidates[0].mass and "default" in trace.fusion


def test_the_vision_call_for_fusion_follows_the_vision_switch(tmp_path, photo, monkeypatch):
    from physest.estimator import b29
    asked = []

    def ask(kind, item, cache, client=None):
        asked.append(kind)
        return {"mass_kg": 6.0, "low_kg": 3.0, "high_kg": 12.0}
    monkeypatch.setattr(b29, "ask", ask)
    run(tmp_path, photo, **near_pages(1.9), estimator=fake_predict(), vision=False)
    assert asked == []
    est, _, _ = run(tmp_path / "b", photo, **near_pages(1.9), estimator=fake_predict(), vision=True)
    assert asked == ["direct"] and "C1:" in est.params["mass"].note
