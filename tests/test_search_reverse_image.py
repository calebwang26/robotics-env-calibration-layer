"""Reverse image search (physest/search/reverse_image.py) with a fake HTTP layer.

No test touches the network or needs a key: `FakePost` stands in for the one
function that sends a request, & the key is a made-up string. Several tests
check that this string never ends up anywhere it could be read.
"""

import base64
import hashlib
import io
import json
import os
import traceback
import urllib.error

import pytest
from PIL import Image

from physest.search import ledger, pipeline, reverse_image as ri
from physest.search.cache import Cache, CacheMiss
from physest.search.types import ObjectQuery
from tests.test_search_pipeline import (DESCRIPTION, MAKER_ANSWER, MAKER_PAGE, MAKER_URL, OURS,
                                        FakeClient, fake_check, fake_complete, fake_fetch,
                                        no_revision, search_response, text_response)

KEY = "FAKE-key_not.real"


def picture(kind="JPEG", size=(40, 20), mode="RGB", **save):
    """A small real picture file: left half red, right half blue."""
    im = Image.new("RGB", size, (200, 0, 0))
    im.paste((0, 0, 200), (size[0] // 2, 0, size[0], size[1]))
    out = io.BytesIO()
    im.convert(mode).save(out, kind, **save)
    return out.getvalue()


PHOTO_BYTES = picture()

# The shape of the sample answer in Google's docs, for a made-up mug.
WEB = {
    "webEntities": [{"entityId": "/m/1", "score": 1.2, "description": "Mug"},
                    {"entityId": "/m/2", "score": 0.4}],  # some have no description
    "bestGuessLabels": [{"label": "stoneware mug", "languageCode": "en"}],
    "fullMatchingImages": [{"url": "https://img.example/mug.jpg"}],
    "visuallySimilarImages": [{"url": "https://similar.example/other.jpg"}],
    "pagesWithMatchingImages": [
        {"url": "https://blog.example/mugs", "pageTitle": "Ten mugs",
         "partialMatchingImages": [{"url": "https://blog.example/crop.jpg"}]},
        {"url": "https://shop.example/mug", "pageTitle": "Plain <b>Mug</b> &amp; saucer",
         "fullMatchingImages": [{"url": "https://shop.example/mug.jpg"},
                                {"url": "https://m.media-amazon.com/mug.jpg"}]},
        {"url": "https://www.amazon.co.uk/dp/1", "pageTitle": "Mug",
         "fullMatchingImages": [{"url": "https://shop.example/mug.jpg"}]},
        {"pageTitle": "no address"},
    ],
}


class FakePost:
    """Stands in for http_post: records each request & returns a fixed answer."""

    def __init__(self, web=WEB, status=200, answer=None, error=None):
        self.answer = answer if answer is not None else {"responses": [{"webDetection": web}]}
        self.status, self.error, self.calls = status, error, []

    def __call__(self, url, headers, body):
        self.calls.append((url, headers, json.loads(body)))
        if self.error:
            raise self.error
        raw = self.answer if isinstance(self.answer, bytes) else json.dumps(self.answer).encode()
        return self.status, raw


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "mug.jpg"
    p.write_bytes(PHOTO_BYTES)
    return str(p)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(ri.KEY_VARIABLE, KEY)


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache")


def files_text(cache):
    """Everything written under the cache folder, as one string."""
    out = ""
    for folder, _, names in os.walk(cache.root):
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                out += name + f.read()
    return out


# ---------- request & answer ----------
def test_request_shape_and_key_only_in_the_header(photo, key, cache):
    post = FakePost()
    ri.reverse_image_search([photo], cache, post=post)
    (url, headers, body), = post.calls
    assert url == "https://vision.googleapis.com/v1/images:annotate"
    assert headers["x-goog-api-key"] == KEY
    assert KEY not in url and KEY not in json.dumps(body)
    request, = body["requests"]
    assert base64.b64decode(request["image"]["content"]) == ri.clean_photo(PHOTO_BYTES)
    assert request["features"] == [{"type": "WEB_DETECTION", "maxResults": ri.MAX_RESULTS}]


def test_pages_become_candidates_full_matches_first(photo, key, cache):
    found = ri.reverse_image_search([photo], cache, post=FakePost())
    assert [c.url for c in found] == ["https://shop.example/mug", "https://www.amazon.co.uk/dp/1",
                                      "https://blog.example/mugs"]
    shop, _, blog = found
    assert shop.title == "Plain Mug & saucer"
    assert shop.image_urls == ("https://shop.example/mug.jpg",
                               "https://m.media-amazon.com/mug.jpg")
    assert blog.image_urls == ("https://blog.example/crop.jpg",)
    assert shop.snippet == "best guess: stoneware mug; related: Mug"
    assert shop.page_text == "" and shop.query == ri.QUERY_LABEL and shop.retrieved_at


def test_blocked_domains_drop_pages_and_images(photo, key, cache):
    found = ri.reverse_image_search([photo], cache, blocked_domains=pipeline.AMAZON_DOMAINS,
                                    post=FakePost())
    assert [c.url for c in found] == ["https://shop.example/mug", "https://blog.example/mugs"]
    assert found[0].image_urls == ("https://shop.example/mug.jpg",)


def test_no_matching_pages_is_an_empty_list_not_an_error(photo, key, cache):
    errors = []
    only_similar = {"visuallySimilarImages": WEB["visuallySimilarImages"]}
    assert ri.reverse_image_search([photo], cache, post=FakePost(only_similar), errors=errors) == []
    nothing = FakePost(answer={"responses": [{}]})
    assert ri.reverse_image_search([photo], Cache(cache.root, refresh=True), post=nothing,
                                   errors=errors) == []
    assert errors == []


# ---------- metadata ----------
def private_exif(orientation=1):
    """What a phone stores: where, with what & which way up."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "SecretPhoneMaker"
    exif[0x9286] = "SecretUserComment"
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2], gps[3], gps[4] = "N", (37.0, 46.0, 30.0), "W", (122.0, 25.0, 9.0)
    return exif


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP"])
def test_location_and_other_metadata_never_leave(tmp_path, key, cache, kind):
    extra = {"comment": b"SecretComment"} if kind == "JPEG" else {}
    data = picture(kind, exif=private_exif(), xmp=b"<x>SecretXmp</x>", **extra)
    if kind != "PNG":
        assert b"Secret" in data  # the test photo does carry them
    with Image.open(io.BytesIO(data)) as im:
        assert im.getexif().get_ifd(0x8825)
    path = tmp_path / "phone photo"
    path.write_bytes(data)
    post = FakePost()
    ri.reverse_image_search([str(path)], cache, post=post)
    sent = base64.b64decode(post.calls[0][2]["requests"][0]["image"]["content"])
    assert b"Secret" not in sent and b"Exif" not in sent and b"eXIf" not in sent
    with Image.open(io.BytesIO(sent)) as im:
        assert not im.getexif() and im.size == (40, 20)
        assert not set(im.info) & {"exif", "xmp", "comment", "XML:com.adobe.xmp"}


def test_a_turned_photo_is_sent_the_right_way_up():
    # Orientation 6: "turn me a quarter clockwise to view". Red was on the
    # left, so it must end up on top.
    with Image.open(io.BytesIO(ri.clean_photo(picture(exif=private_exif(6))))) as im:
        assert im.size == (20, 40)
        top, bottom = im.getpixel((10, 5)), im.getpixel((10, 35))
    assert top[0] > 150 > top[2] and bottom[2] > 150 > bottom[0]


def test_pixels_colour_profile_and_transparency_survive():
    original = picture("PNG", icc_profile=b"a colour profile")
    with Image.open(io.BytesIO(ri.clean_photo(original))) as im, \
            Image.open(io.BytesIO(original)) as before:
        assert im.tobytes() == before.tobytes()  # PNG is lossless
        assert im.info["icc_profile"] == b"a colour profile"
    with Image.open(io.BytesIO(ri.clean_photo(picture("PNG", mode="RGBA")))) as im:
        assert im.mode == "RGBA"
    with Image.open(io.BytesIO(ri.clean_photo(picture(mode="CMYK")))) as im:
        assert im.mode == "RGB"


def test_an_unreadable_photo_is_not_sent(tmp_path, key, cache):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"\xff\xd8\xff not a picture")
    post, errors = FakePost(), []
    assert ri.reverse_image_search([str(path)], cache, post=post, errors=errors) == []
    assert "not sent" in errors[0] and post.calls == [] and ri.read_ledger(cache.root) == []


# ---------- cache & ledger ----------
def test_second_lookup_is_a_cache_hit_by_photo_content(tmp_path, photo, key, cache, monkeypatch):
    post = FakePost()
    first = ri.reverse_image_search([photo], cache, post=post)
    copy = tmp_path / "same photo, other name.jpg"
    copy.write_bytes(PHOTO_BYTES)
    monkeypatch.delenv(ri.KEY_VARIABLE)  # a saved answer needs no key
    # Blocking is applied to the saved answer, so it needs no new request.
    again = ri.reverse_image_search([str(copy)], cache, blocked_domains=("blog.example",), post=post)
    assert again == [c for c in first if "blog" not in c.url]
    assert len(post.calls) == 1 and len(ri.read_ledger(cache.root)) == 1


def test_one_ledger_line_apart_from_the_anthropic_ledger(photo, key, cache):
    ri.reverse_image_search([photo], cache, post=FakePost())
    line, = ri.read_ledger(cache.root)
    assert line["provider"] == "google" and line["step"] == "reverse_image"
    assert line["status"] == 200 and line["cost_usd"] == pytest.approx(0.0035)
    assert line["image_sha256"] == hashlib.sha256(PHOTO_BYTES).hexdigest()
    assert ri.total(cache.root) == {"requests": 1, "cost_usd": pytest.approx(0.0035)}
    assert ri.total(cache.root, since=1)["requests"] == 0
    assert ledger.read(cache.root) == []
    assert KEY not in files_text(cache)


def test_offline_mode_never_sends(photo, key, cache):
    post = FakePost()
    with pytest.raises(CacheMiss):
        ri.reverse_image_search([photo], Cache(cache.root, offline=True), post=post)
    assert post.calls == []


# ---------- failures ----------
@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_key_says_what_to_do(photo, cache, monkeypatch, value):
    monkeypatch.delenv(ri.KEY_VARIABLE, raising=False)
    if value is not None:
        monkeypatch.setenv(ri.KEY_VARIABLE, value)
    post = FakePost()
    with pytest.raises(ri.MissingKeyError, match="GOOGLE_CLOUD_VISION_API_KEY is not set"):
        ri.reverse_image_search([photo], cache, post=post)
    assert post.calls == [] and ri.read_ledger(cache.root) == []


def test_malformed_key_is_refused_without_showing_it(photo, cache, monkeypatch):
    monkeypatch.setenv(ri.KEY_VARIABLE, KEY + "\nsecond-line")
    with pytest.raises(ri.MissingKeyError) as e:
        ri.reverse_image_search([photo], cache, post=FakePost())
    assert KEY not in str(e.value)


@pytest.mark.parametrize("post, expected", [
    (FakePost(status=403, answer={"error": {"message": f"Consumer 'api_key:{KEY}' suspended"}}),
     "HTTP 403: Consumer 'api_key:[key]' suspended"),
    (FakePost(status=502, answer=b"<html>bad gateway</html>"), "HTTP 502"),
    (FakePost(answer={"responses": [{"error": {"code": 3, "message": "Bad image data."}}]}),
     "Bad image data."),
    (FakePost(answer={}), "no result"),
    (FakePost(error=urllib.error.URLError(f"timed out {KEY}")), "no answer"),
])
def test_failures_are_reported_logged_not_cached_and_hide_the_key(photo, key, cache, post, expected):
    errors = []
    assert ri.reverse_image_search([photo], cache, post=post, errors=errors) == []
    assert expected in errors[0] and KEY not in errors[0]
    assert len(ri.read_ledger(cache.root)) == 1  # it was sent, so it is counted
    assert KEY not in files_text(cache)
    # Not saved: the next run asks again.
    assert len(ri.reverse_image_search([photo], cache, post=FakePost())) == 3


def test_failure_traceback_does_not_hold_the_key(photo, key, cache):
    with pytest.raises(ri.ReverseImageError) as e:
        ri._ask_google(b"x", "digest", cache.root, FakePost(error=OSError(f"boom {KEY}")))
    assert KEY not in "".join(traceback.format_exception(e.value))


def test_photo_over_the_size_limit_is_not_sent(photo, key, cache, monkeypatch):
    monkeypatch.setattr(ri, "MAX_IMAGE_BYTES", 5)
    post, errors = FakePost(), []
    assert ri.reverse_image_search([photo], cache, post=post, errors=errors) == []
    assert "limit" in errors[0] and post.calls == []


def test_http_post_returns_error_statuses_and_refuses_redirects(monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b"{}"))
    monkeypatch.setattr(ri._OPENER, "open", refuse)
    assert ri.http_post(ri.ENDPOINT, {"x-goog-api-key": KEY}, b"{}") == (400, b"{}")
    assert ri._NoRedirect().redirect_request(None, None, 302, "", {}, "https://x.example") is None


# ---------- the pipeline path ----------
def run(cache, photo, results=(), fetched=(), pages=None, answers=None, client=None, **kwargs):
    """One pipeline run whose text search returns `results`."""
    client = client or FakeClient([text_response(DESCRIPTION),
                                   search_response(list(results), fetched), search_response([])])
    return pipeline.run_pipeline(
        ObjectQuery(id="kettle_01", image_paths=(photo,), dimensions_m=OURS), cache=cache, client=client, fetch=fake_fetch(pages or {}),
        complete=fake_complete(answers or {}), check=fake_check(), revise=no_revision,
        estimator=False, **kwargs)


MAKER_WEB = {"pagesWithMatchingImages": [
    {"url": MAKER_URL, "pageTitle": "Acme Stovetop Kettle KT-200",
     "fullMatchingImages": [{"url": "https://acme.example/kt.jpg"}]}]}


def test_a_page_only_the_photo_led_to_gives_the_mass(photo, key, cache):
    est, trace = run(cache, photo, pages={MAKER_URL: MAKER_PAGE},
                     answers={MAKER_URL: MAKER_ANSWER}, reverse_image=True,
                     image_post=FakePost(MAKER_WEB))
    assert est.params["mass"].source == "exact_match"
    assert est.params["mass"].reference == MAKER_URL
    chosen = trace.candidates[trace.chosen]
    assert chosen.query == ri.QUERY_LABEL and chosen.text_source == "own fetch"
    assert trace.reverse_image_pages == [(MAKER_URL, "Acme Stovetop Kettle KT-200")]
    assert (MAKER_URL, "Acme Stovetop Kettle KT-200") in trace.candidates_all
    assert trace.reverse_image_cost == {"requests": 1, "cost_usd": pytest.approx(0.0035)}
    assert trace.cost["requests"] == 2  # describe & search: Google is not in here
    text = pipeline.format_trace(est, trace)
    assert "(reverse image search)" in text and "Google Cloud Vision" in text
    assert KEY not in text + json.dumps(pipeline.trace_to_dict(trace))


def test_a_page_both_searches_found_keeps_its_text_search_entry(photo, key, cache):
    _, trace = run(cache, photo, results=[(MAKER_URL + "?utm_source=x", "Acme Kettle KT-200")],
                   fetched=[(MAKER_URL, MAKER_PAGE)],
                   answers={MAKER_URL + "?utm_source=x": MAKER_ANSWER},
                   reverse_image=True, image_post=FakePost(MAKER_WEB))
    assert trace.candidates_found == 1
    assert trace.candidates[0].query == DESCRIPTION["search_queries"][0]


def test_off_by_default_sends_nothing_and_needs_no_key(photo, cache, monkeypatch):
    monkeypatch.delenv(ri.KEY_VARIABLE, raising=False)
    post = FakePost(MAKER_WEB)
    est, trace = run(cache, photo, image_post=post)
    assert post.calls == [] and trace.reverse_image_pages is None
    assert "reverse image" not in pipeline.format_trace(est, trace)


def test_on_without_a_key_stops_before_any_paid_call(photo, cache, monkeypatch):
    monkeypatch.delenv(ri.KEY_VARIABLE, raising=False)
    client = FakeClient([])
    with pytest.raises(ri.MissingKeyError):
        run(cache, photo, client=client, reverse_image=True)
    assert client.requests == []
    with pytest.raises(SystemExit, match="GOOGLE_CLOUD_VISION_API_KEY is not set"):
        pipeline.main(["--image", photo, "--reverse-image", "--cache-dir", cache.root])


def test_a_google_failure_leaves_the_text_search_working(photo, key, cache):
    est, trace = run(cache, photo, results=[(MAKER_URL, "Acme Kettle KT-200")],
                     fetched=[(MAKER_URL, MAKER_PAGE)], answers={MAKER_URL: MAKER_ANSWER},
                     reverse_image=True, image_post=FakePost(status=500, answer={}))
    assert est.params["mass"].source == "exact_match"
    assert any("HTTP 500" in e for e in trace.errors) and trace.reverse_image_pages == []
