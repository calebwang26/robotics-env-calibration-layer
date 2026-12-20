"""The photo check & the second reading (physest/search/verify.py), with a fake API."""

import json

import pytest

from physest.search import ledger, verify
from physest.search.cache import Cache
from physest.search.describe import parse_description
from physest.search.types import ObjectDescription, ObjectQuery, ProductSpecs, SpecValue

DESCRIPTION = ObjectDescription(category="kettle", brand="Acme", model_text="KT-100")
SPECS = ProductSpecs(
    url="https://acme.example/kt-200", dimensions_m=(0.241, 0.210, 0.178),
    capacity=SpecValue(0.0019, "m^3"),
    item_weight_options=(SpecValue(0.86, "kg", "KT-200: 1.9 lb", "KT-200"),
                         SpecValue(1.18, "kg", "KT-200 XL: 2.6 lb", "KT-200 XL")))


class FakeClient:
    """Stands in for the API client: hands out queued responses in order."""

    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def reply(payload, stop_reason="end_turn"):
    return {"stop_reason": stop_reason,
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "usage": {"input_tokens": 1500, "output_tokens": 100}}


@pytest.fixture
def query(tmp_path):
    p = tmp_path / "kettle.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg bytes")
    return ObjectQuery(id="k", image_paths=(str(p),), dimensions_m=(0.241, 0.210, 0.178))


def test_check_photo_sends_the_photo_and_the_page_facts(tmp_path, query):
    client = FakeClient([reply({"visible_evidence": "  'KT-200' is printed\non the base ",
                                "relation": "sibling"})])
    cache = Cache(tmp_path / "cache")
    result = verify.check_photo(query, DESCRIPTION, "Acme Kettle KT-200", SPECS.url, SPECS,
                                cache=cache, client=client)
    assert result == verify.PhotoCheck("sibling", "'KT-200' is printed on the base")

    content = client.requests[0]["messages"][0]["content"]
    assert content[0]["type"] == "image"
    text = content[-1]["text"]
    for expected in ("measured size: 24.1 x 21.0 x 17.8 cm", "title: Acme Kettle KT-200",
                     "stated size: 24.1 x 21.0 x 17.8 cm", "stated capacity: 1.9 litres",
                     "KT-200, KT-200 XL", "Acme KT-100 kettle"):
        assert expected in text
    # Costed under its own step, & free the second time.
    assert [r["step"] for r in ledger.read(cache.root)] == ["verify"]
    again = verify.check_photo(query, DESCRIPTION, "Acme Kettle KT-200", SPECS.url, SPECS,
                               cache=cache, client=FakeClient([]))
    assert again == result and len(ledger.read(cache.root)) == 1


def test_check_photo_rejects_unusable_replies(tmp_path, query):
    cache = Cache(tmp_path / "cache")
    with pytest.raises(verify.VerifyError, match="max_tokens"):
        verify.check_photo(query, DESCRIPTION, "t", SPECS.url, SPECS, cache=cache,
                           client=FakeClient([reply({}, stop_reason="max_tokens")]))
    with pytest.raises(verify.VerifyError, match="unknown relation"):
        verify.check_photo(query, DESCRIPTION, "t2", SPECS.url, SPECS, cache=cache,
                           client=FakeClient([reply({"visible_evidence": "", "relation": "yes"})]))


def test_revise_description_lists_the_pages_and_returns_the_correction(tmp_path, query):
    client = FakeClient([reply({"reason": "24 cm fits the KT-200, not the KT-100",
                                "changed": True, "brand": "Acme", "model_text": "KT-200",
                                "query": "Acme KT-200 kettle"})])
    pages = [("Acme Kettle KT-100", "https://acme.example/kt-100",
              ProductSpecs(url="u", dimensions_m=(0.169, 0.147, 0.124)), "sibling")]
    r = verify.revise_description(query, DESCRIPTION, pages, cache=Cache(tmp_path / "c"),
                                  client=client)
    assert r.changed and (r.brand, r.model_text, r.query) == ("Acme", "KT-200",
                                                              "Acme KT-200 kettle")
    text = client.requests[0]["messages"][0]["content"][-1]["text"]
    assert "[1] title: Acme Kettle KT-100" in text and "compared to the photo: sibling" in text
    assert "stated size: 16.9 x 14.7 x 12.4 cm" in text


def test_revise_description_unchanged_or_without_a_query_is_no_change(tmp_path, query):
    cache = Cache(tmp_path / "c")
    blank = {"reason": "no better", "changed": False, "brand": "", "model_text": "", "query": ""}
    r = verify.revise_description(query, DESCRIPTION, [], cache=cache, client=FakeClient([reply(blank)]))
    assert not r.changed and r.reason == "no better"
    no_query = {**blank, "changed": True, "model_text": "KT-200"}
    r = verify.revise_description(query, DESCRIPTION, [("t", "u", ProductSpecs(url="u"), None)],
                                  cache=cache, client=FakeClient([reply(no_query)]))
    assert not r.changed


# ---------- the describer's contact material ----------
BASE = {"category": "kettle", "brand": "Acme", "model_text": "", "features": [],
        "search_queries": ["Acme kettle"], "confidence": 0.5}


def test_contact_material_goes_first_in_materials():
    d = parse_description({**BASE, "materials": ["stainless steel", "Rubber", "plastic"],
                           "contact_material": "rubber"})
    assert d.contact_material == "rubber"
    assert d.materials == ("rubber", "stainless steel", "plastic")
    d = parse_description({**BASE, "materials": ["steel"], "contact_material": "felt"})
    assert d.contact_material == "felt" and d.materials == ("felt", "steel")


def test_description_without_a_contact_material_still_parses():
    # Replies saved before the field existed, or an empty answer.
    d = parse_description({**BASE, "materials": ["steel"]})
    assert d.materials == ("steel",) and d.contact_material == ""
    assert parse_description({**BASE, "materials": ["steel"],
                              "contact_material": ""}).materials == ("steel",)


def test_contact_material_defaults_to_empty_in_the_contract():
    from physest.search.types import ObjectDescription
    assert ObjectDescription(category="kettle").contact_material == ""


def test_product_specs_variant_fields_default_to_empty():
    specs = ProductSpecs(url="u")
    assert specs.item_weight_options == () and specs.item_weight_spread is None
