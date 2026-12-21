"""B35: the photo guess's fixes in the estimator (photo loading, impossible sizes, unfamiliar photos, C1's live range).

All with made-up pictures & numbers: no network, no trained weights."""
import base64
import hashlib
import io
import math

import numpy as np
import pytest
from PIL import Image

from physest.estimator import b29, b30, b32
from physest.estimator.embed import open_rgb
from physest.estimator.estimate import size_problem
from physest.search.llm import redact_images
from tests.test_estimator_familiarity import strict_predictor, tiny_familiarity  # noqa: F401  (a fixture)


# ---- photos ------------------------------------------------------------------------------
def test_transparent_background_becomes_white_not_black(tmp_path):
    pixels = np.zeros((10, 10, 4), np.uint8)          # fully transparent black ...
    pixels[3:6, 3:6] = (200, 0, 0, 255)               # ... around an opaque red square
    for name, image in (("rgba.png", Image.fromarray(pixels)),
                        ("la.png", Image.fromarray(pixels).convert("LA"))):
        image.save(tmp_path / name)
        out = np.asarray(open_rgb(tmp_path / name))
        assert out.shape == (10, 10, 3) and (out[0, 0] == 255).all() and out[4, 4].min() < 100
    palette = Image.new("P", (4, 4), 0)
    palette.putpalette([0, 0, 0, 200, 0, 0])
    palette.putpixel((1, 1), 1)
    palette.save(tmp_path / "p.png", transparency=0)
    out = np.asarray(open_rgb(tmp_path / "p.png"))
    assert (out[0, 0] == 255).all() and tuple(out[1, 1]) == (200, 0, 0)


def test_exif_rotation_is_applied(tmp_path):
    im = Image.new("RGB", (40, 20), "white")
    exif = Image.Exif()
    exif[274] = 6                                     # "turn me a quarter to see me upright"
    im.save(tmp_path / "r.jpg", exif=exif)
    assert open_rgb(tmp_path / "r.jpg").size == (20, 40)


def test_a_plain_photo_is_read_exactly_as_before(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (16, 24, 3), np.uint8)
    for name in ("a.jpg", "a.png"):
        Image.fromarray(noise).save(tmp_path / name)
        with Image.open(tmp_path / name) as im:
            assert (np.asarray(open_rgb(tmp_path / name)) == np.asarray(im.convert("RGB"))).all()


def test_box_crop_uses_the_upright_white_backed_photo(strict_predictor, tmp_path):  # noqa: F811
    predictor, train, emb, _ = strict_predictor
    Image.new("RGBA", (40, 20), (0, 0, 0, 0)).save(tmp_path / "t.png")

    class Looking:
        def encode(self, files, batch=64):
            self.pixels = np.asarray(Image.open(files[0]))
            return np.stack([emb[train[0]["item_id"]]])
    looking, saved = Looking(), predictor._encoder
    predictor._encoder = looking
    try:
        predictor.predict(str(tmp_path / "t.png"), (0.1, 0.1, 0.1), box=(0, 0, 10, 10))
    finally:
        predictor._encoder = saved
    assert looking.pixels.min() == 255


# ---- what the vision model is sent -------------------------------------------------------
def image_source(request):
    return request["messages"][0]["content"][0]["source"]


@pytest.mark.parametrize("name, media", [("a.jpg", "image/jpeg"), ("a.JPEG", "image/jpeg"), ("a.png", "image/png")])
def test_jpeg_and_png_bytes_are_sent_unchanged_so_old_cache_keys_hit(tmp_path, name, media):
    # Even a transparent PNG & a rotated JPEG: changing one byte would change the cache key.
    exif = Image.Exif()
    exif[274] = 6
    if media == "image/png":
        Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / name)
    else:
        Image.new("RGB", (8, 4), "red").save(tmp_path / name, exif=exif)
    raw = (tmp_path / name).read_bytes()
    data = base64.standard_b64encode(raw).decode("ascii")
    for request in (b29.build_request("direct", str(tmp_path / name), [0.1, 0.1, 0.1]),
                    b29.build_request("classify", str(tmp_path / name)),
                    b32.photo_request(str(tmp_path / name))):
        assert image_source(request) == {"type": "base64", "media_type": media, "data": data}
        # What the cache key is made of: the hash of exactly those bytes.
        assert image_source(redact_images(request))["data"] == (
            "sha256:" + hashlib.sha256(data.encode("ascii")).hexdigest())


@pytest.mark.parametrize("name", ["a.webp", "webp_named.jpg"])
def test_webp_is_sent_as_an_upright_jpeg(tmp_path, name):
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / name, format="WEBP", lossless=True)
    for request in (b29.build_request("direct", str(tmp_path / name), [0.1, 0.1, 0.1]),
                    b32.photo_request(str(tmp_path / name))):
        source = image_source(request)
        assert source["media_type"] == "image/jpeg"
        with Image.open(io.BytesIO(base64.b64decode(source["data"]))) as im:
            assert im.format == "JPEG" and np.asarray(im).min() > 250


# ---- unfamiliar photos: the center stays, the range widens -------------------------------
def test_widen_keeps_the_center_and_gives_the_old_range():
    fam = tiny_familiarity()
    mu, sigma, sims = np.array([0.0, 0.0, 0.0]), np.full(3, 0.3), [0.95, 0.7, 0.2]
    volume = np.log([0.001] * 3)
    for v in (volume, None):
        new_mu, new_sigma, w = fam.widen(mu, sigma, sims, v)
        old_mu, old_sigma, old_w = fam.adjust(mu, sigma, sims, v)
        assert (new_mu == mu).all() and (new_sigma == old_sigma).all() and (w == old_w).all()
        assert new_sigma[0] < new_sigma[2]
    assert fam.adjust(mu, sigma, sims, volume)[0][2] != 0.0      # the published rule still pulls the center


def test_predict_as_published_gives_the_old_numbers(strict_predictor):  # noqa: F811
    predictor, train, emb, fam = strict_predictor
    strange, dims = -emb[train[0]["item_id"]], (0.2, 0.3, 0.4)
    mass = predictor.predict("b.jpg", dims, embedding=strange, as_published=True).params["mass"]
    s2 = math.log1p((mass.std / mass.mean) ** 2)
    prior = fam.density_prior[0] + math.log(0.2 * 0.3 * 0.4)
    assert math.log(mass.mean) - s2 / 2 == pytest.approx(prior) and mass.source == "default"
    assert "before B35" in mass.note


def test_the_frozen_benchmark_answers_ask_for_the_published_rule(monkeypatch):
    from types import SimpleNamespace

    from physest.estimator import predict as module
    seen = []

    def fake(photo, dims, **extras):
        seen.append(extras.get("as_published"))
        return SimpleNamespace(params={"mass": SimpleNamespace(mean=1.0, std=0.5)})
    monkeypatch.setattr(module, "predict", fake)
    item = {"photo": "x.jpg", "dims": [0.1] * 3, "id": "x"}
    b29.estimator_answer(item)
    b32.estimator_answer(item, True)
    b32.estimator_answer(item, False)
    assert seen == [True, True, True]


# ---- impossible sizes --------------------------------------------------------------------
@pytest.mark.parametrize("dims", [(0.0008,) * 3, (180.0, 0.5, 0.5), (0.1, 0.0, 0.1), (0.1, -0.2, 0.1),
                                  (0.1, float("nan"), 0.1), (float("inf"), 0.1, 0.1)])
def test_impossible_sizes_are_ignored_and_the_note_says_so(strict_predictor, dims):  # noqa: F811
    predictor, train, emb, _ = strict_predictor
    row = train[0]
    assert size_problem(dims)
    est = predictor.predict("a.jpg", dims, embedding=emb[row["item_id"]])
    photo_only = predictor.predict("a.jpg", None, embedding=emb[row["item_id"]])
    assert est.dimensions_m is None
    assert (est.params["mass"].mean, est.params["mass"].std) == (
        photo_only.params["mass"].mean, photo_only.params["mass"].std)
    assert "SIZE IGNORED" in est.params["mass"].note and "SIZE IGNORED" not in photo_only.params["mass"].note


def test_ordinary_sizes_are_used():
    for dims in ((0.001, 0.2, 0.3), (5.0, 2.0, 1.0), (0.1, 0.1, 0.1)):
        assert size_problem(dims) == ""


# ---- C1's range in the live path ---------------------------------------------------------
def answer(median, s):
    return [median, median * math.exp(-s), median * math.exp(s)]


def test_live_c1_has_the_old_center_and_a_range_that_grows_with_disagreement():
    est, direct = answer(1.0, 0.4), answer(4.0, 0.2)
    live, note = b30.combine_live(est, direct)
    assert note == "" and live[0] == pytest.approx(b30.combine(est, direct)[0][0]) == pytest.approx(2.0)
    s = b30.parts(live)[1]
    assert s == pytest.approx(math.sqrt(0.4 ** 2 / 2 + math.log(4) ** 2 / 4))
    agree = b30.parts(b30.combine_live(est, answer(1.0, 0.2))[0])[1]
    assert agree == pytest.approx(0.4 / math.sqrt(2)) and agree < s


def test_live_c1_with_one_answer_missing_is_the_other_alone():
    est = answer(1.0, 0.4)
    assert b30.combine_live(est, None) == (est, "direct_missing")
    assert b30.combine_live(None, est) == (est, "estimator_missing")
    assert b30.combine_live(None, None) == (None, "both_missing")
    # A vision range of zero width is fine: only its median is used.
    assert b30.combine_live(est, [2.0, 2.0, 2.0])[0][0] == pytest.approx(math.sqrt(2.0))
