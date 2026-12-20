"""The scoring helpers of the live check (physest/search/smoke_pipeline.py).

The live check itself needs the network & a key, so it is not a test. These
tests cover only the parts that turn a finished run into the report's
"right page" columns, & the make-up of the held-out product list.
"""

from physest.search.search import is_blocked
from physest.search import smoke_pipeline as smoke
from physest.search.pipeline import CandidateTrace, PipelineTrace
from physest.search.types import ObjectQuery

SKELETOOL = next(p for p in smoke.HELDOUT if p["id"] == "leatherman_skeletool")
RIGHT = ("https://shop.example/skeletool", "Leatherman Skeletool Multi-Tool")
SIBLING = ("https://shop.example/skeletool-cx", "Leatherman Skeletool CX")


def trace_with(found, read=(), chosen=None, mass=True):
    t = PipelineTrace(query=ObjectQuery(id="x", image_paths=("p.jpg",)))
    t.candidates_all = list(found)
    t.candidates = [CandidateTrace(url=u, title=title, query="q") for u, title in read]
    if chosen is not None:
        t.chosen = chosen
        t.candidates[chosen].mass = object() if mass else None
    return t


def test_same_product_needs_every_group_and_no_excluded_word():
    assert smoke.same_product(SKELETOOL, *reversed(RIGHT))
    assert not smoke.same_product(SKELETOOL, *reversed(SIBLING))      # an excluded word
    assert not smoke.same_product(SKELETOOL, "Leatherman Wave+", "https://shop.example/w")


def test_right_page_status_tells_the_four_cases_apart():
    assert smoke.right_page_status(SKELETOOL, trace_with([SIBLING])) == "not found"
    assert smoke.right_page_status(
        SKELETOOL, trace_with([RIGHT, SIBLING], read=[SIBLING], chosen=0)) == "found, not read"
    assert smoke.right_page_status(
        SKELETOOL, trace_with([RIGHT, SIBLING], read=[SIBLING, RIGHT], chosen=0)
    ) == "read, not chosen"
    assert smoke.right_page_status(
        SKELETOOL, trace_with([RIGHT], read=[RIGHT], chosen=0)) == "chosen"
    # Chosen as the closest page but without a mass does not count as chosen.
    assert smoke.right_page_status(
        SKELETOOL, trace_with([RIGHT], read=[RIGHT], chosen=0, mass=False)) == "read, not chosen"


def test_heldout_list_keeps_its_promises():
    held = smoke.HELDOUT
    assert len(held) == 20 and len({p["id"] for p in held}) == 20
    assert not {p["id"] for p in held} & {p["id"] for p in smoke.DEV}
    unbranded = [p for p in held if "unbranded" in p["tags"]]
    assert len(unbranded) >= 6 and all(p["block"] for p in unbranded)
    assert sum("siblings" in p["tags"] for p in held) >= 6
    # Every product's rule accepts a page titled with its own name.
    assert all(p["kg"] > 0 and p["must"] for p in held)


def test_second_heldout_list_is_new():
    ids = {p["id"] for p in smoke.HELDOUT2}
    assert len(smoke.HELDOUT2) == 10 == len(ids)
    assert not ids & ({p["id"] for p in smoke.DEV} | {p["id"] for p in smoke.HELDOUT})


def test_third_heldout_list_is_new():
    ids = {p["id"] for p in smoke.HELDOUT3}
    assert len(smoke.HELDOUT3) == 10 == len(ids)
    earlier = smoke.DEV + smoke.HELDOUT + smoke.HELDOUT2
    assert not ids & {p["id"] for p in earlier}
    assert all(0 < p["kg"] < 2 for p in smoke.HELDOUT3)


def test_fourth_heldout_list_follows_the_reverse_image_protocol():
    held, ids = smoke.HELDOUT4, {p["id"] for p in smoke.HELDOUT4}
    assert len(held) == 10 == len(ids)
    earlier = smoke.DEV + smoke.HELDOUT + smoke.HELDOUT2 + smoke.HELDOUT3
    assert not ids & {p["id"] for p in earlier}
    assert not {p["photo"] for p in held} & {p["photo"] for p in earlier}
    kinds = ["ordinary photo" in p["tags"] for p in held]
    assert sum(kinds) >= 5
    assert all(("catalogue photo" in p["tags"]) != k for p, k in zip(held, kinds))
    assert all("unbranded" in p["tags"] and p["block"] and p["kg"] > 0 for p in held)
    # An ordinary photo's own site is blocked, whatever else is.
    assert all(is_blocked(p["photo"], p["block"]) for p, k in zip(held, kinds) if k)
