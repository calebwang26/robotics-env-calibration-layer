"""B32 PR 2: the fallback answers with C1 (estimator + one vision-model call) unless told not to.

All with fakes: no API call, no trained heads."""
import json
import math

import pytest

from estimates import ObjectEstimate, ParamEstimate
from physest.search import fallback
from physest.search.cache import Cache
from physest.search.types import ObjectQuery

DIMS = (0.1, 0.1, 0.1)


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "thing.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg bytes")
    return str(p)


def fake_predict(mean=1.0, std=0.5):
    def predict(image_path, dimensions_m, **extras):
        mass = ParamEstimate(mean=mean, std=std, units="kg", source="learned_estimator", reference=None,
                             note="the estimator's own note")
        return ObjectEstimate(id="x", label="", dimensions_m=dimensions_m, params={"mass": mass})
    return predict


def fake_ask(mass_kg, calls=None):
    def ask(kind, item, cache, client=None):
        if calls is not None:
            calls.append((kind, item))
        return {"mass_kg": mass_kg, "low_kg": mass_kg / 2, "high_kg": mass_kg * 2}
    return ask


def query(photo, dims=DIMS):
    return ObjectQuery(id="x", image_paths=(photo,), dimensions_m=dims)


def test_c1_is_the_mean_of_log_masses_with_a_range_that_grows_with_disagreement(tmp_path, photo):
    calls = []
    mass, problem = fallback.learned_mass(query(photo), predict_fn=fake_predict(1.0, 0.5), client=object(),
                                          cache=Cache(tmp_path / "c"), ask_fn=fake_ask(4.0, calls))
    assert problem == ""
    # estimator: mean 1, std 0.5 -> lognormal median m; vision 4 kg. C1 median = sqrt(m * 4).
    s2 = math.log1p(0.25)
    median_est = math.exp(math.log(1.0) - s2 / 2)
    median_c1 = math.sqrt(median_est * 4.0)
    v = s2 / 2 + (math.log(median_est) - math.log(4.0)) ** 2 / 4     # B35: variance in log units
    assert mass.mean == pytest.approx(median_c1 * math.exp(v / 2))
    assert mass.std / mass.mean == pytest.approx(math.sqrt(math.expm1(v)))
    assert mass.note.startswith(fallback.C1_MARK) and "the estimator's own note" in mass.note
    assert mass.source == "learned_estimator"
    (kind, item), = calls                                      # one call: B29's direct prompt
    assert kind == "direct" and item["photo"] == photo and item["dims"] == list(DIMS)


def test_vision_false_leaves_the_estimator_untouched_and_makes_no_call(tmp_path, photo):
    calls = []
    mass, _ = fallback.learned_mass(query(photo), predict_fn=fake_predict(), client=object(), vision=False,
                                    cache=Cache(tmp_path / "c"), ask_fn=fake_ask(4.0, calls))
    assert (mass.mean, mass.std, mass.note) == (1.0, 0.5, "the estimator's own note") and not calls


def test_no_client_and_no_api_key_means_the_estimator_alone(tmp_path, photo, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    calls = []
    mass, _ = fallback.learned_mass(query(photo), predict_fn=fake_predict(), cache=Cache(tmp_path / "c"),
                                    ask_fn=fake_ask(4.0, calls))
    assert mass.mean == 1.0 and mass.note == "the estimator's own note" and not calls


def test_an_api_key_in_the_environment_turns_the_call_on(tmp_path, photo, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    calls = []
    mass, _ = fallback.learned_mass(query(photo), predict_fn=fake_predict(), cache=Cache(tmp_path / "c"),
                                    ask_fn=fake_ask(4.0, calls))
    assert mass.note.startswith(fallback.C1_MARK) and len(calls) == 1


def test_a_failing_vision_call_falls_back_to_the_estimator_with_a_note(tmp_path, photo):
    def broken(kind, item, cache, client=None):
        raise RuntimeError("no network")
    mass, problem = fallback.learned_mass(query(photo), predict_fn=fake_predict(), client=object(),
                                          cache=Cache(tmp_path / "c"), ask_fn=broken)
    assert problem == "" and mass.mean == 1.0 and not mass.note.startswith(fallback.C1_MARK)
    assert "Not C1" in mass.note and "no network" in mass.note


@pytest.mark.parametrize("dims", [None, (0.0008,) * 3, (180.0, 0.5, 0.5)])
def test_without_a_usable_size_the_photo_only_question_is_asked(tmp_path, photo, dims):
    calls = []
    mass, _ = fallback.learned_mass(query(photo, dims=dims), predict_fn=fake_predict(), client=object(),
                                    cache=Cache(tmp_path / "c"), ask_fn=fake_ask(4.0, calls))
    assert mass.note.startswith(fallback.C1_MARK) and "photo-only prompt" in mass.note
    (kind, item), = calls
    assert kind == "photo" and item == {"photo": photo}        # no size is passed on


def test_a_declined_estimate_keeps_its_source_through_c1(tmp_path, photo):
    def declined(image_path, dimensions_m, **extras):
        est = fake_predict(1.0, 3.0)(image_path, dimensions_m)
        mass = est.params["mass"]
        return ObjectEstimate(id="x", label="", dimensions_m=dimensions_m,
                              params={"mass": ParamEstimate(mass.mean, mass.std, "kg", "default", note="low-trust guess")})
    mass, _ = fallback.learned_mass(query(photo), predict_fn=declined, client=object(),
                                    cache=Cache(tmp_path / "c"), ask_fn=fake_ask(4.0))
    assert mass.source == "default" and "low-trust guess" in mass.note


def test_the_real_ask_goes_through_the_cached_client(tmp_path, photo):
    """b29.ask with a fake API client: one call, then the cache answers the second time."""
    reply = {"parts_and_materials": "steel", "mass_kg": 2.0, "low_kg": 1.0, "high_kg": 4.0}

    class Client:
        calls = 0
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            Client.calls += 1
            return {"stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps(reply)}],
                    "usage": {"input_tokens": 100, "output_tokens": 50}}
    cache, client = Cache(tmp_path / "c"), Client()
    for _ in range(2):
        mass, _ = fallback.learned_mass(query(photo), predict_fn=fake_predict(), client=client, cache=cache)
        assert mass.note.startswith(fallback.C1_MARK)
    assert Client.calls == 1


@pytest.mark.parametrize("dims, step", [(DIMS, "b29_direct"), (None, "b32_photo")])
def test_the_real_calls_use_the_steps_whose_answers_are_already_cached(tmp_path, photo, dims, step):
    """The request is the benchmark's own, so an answer the benchmark paid for is found again."""
    from physest.estimator import b29, b32
    from physest.search.llm import call_claude
    reply = {"parts_and_materials": "steel", "mass_kg": 2.0, "low_kg": 1.0, "high_kg": 4.0}

    class Client:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            return {"stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps(reply)}],
                    "usage": {"input_tokens": 100, "output_tokens": 50}}

    class NoCalls:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            raise AssertionError("a paid call was made")
    cache = Cache(tmp_path / "c")
    request = b32.photo_request(photo) if dims is None else b29.build_request("direct", photo, dims)
    call_claude(step, request, cache, Client())
    mass, _ = fallback.learned_mass(query(photo, dims=dims), predict_fn=fake_predict(), client=NoCalls(), cache=cache)
    assert mass.note.startswith(fallback.C1_MARK)
