"""The fallback for mass: when search finds no weight, ask the learned estimator.

What it is: one function, `learned_mass`, that hands the object's photo & size
to `physest.estimator.predict.predict` (a small model trained on product
photos & weights) & returns the mass it predicts.

Why it exists: the search chain gives no mass at all when no page matches,
when no matching page lists a weight, or when the only weight found failed
the sanity checks. That is every unbranded object so far. A wide, honest
guess is more useful to the simulator than nothing.

B32: unless told `vision=False`, or when no API key is available, the estimator's
answer is combined with one vision-model call (C1 of B30: the mean of the two log
masses, the estimator's own range; B29's direct prompt through the cached &
ledgered client). C1 scored best on ABO-500 & the pooled sets (RESULTS.md, B30 &
B31). The note says "C1:". With `vision=False` the rest of this text holds as is.

What it connects to: `pipeline.run_pipeline` calls it at the very end, only
when search produced no mass. Without C1 the estimator's answer is passed through
UNTOUCHED: its mean, its std, its source & its note are the estimator's own.
In particular, when the estimator declines (the photo is unlike anything it
was trained on, so it answers with a wide prior) it marks the mass with
source "default" instead of "learned_estimator", & this module leaves that
as it is. The pipeline only adds, in its trace, why search failed.

It never raises. The trained heads live in a git-ignored folder that a fresh
checkout does not have; without them, or if the estimator fails for any
other reason, the answer is "no mass" plus a note that says what to run.

Known limit (RESULTS.md, B15 & B17): the estimator was trained on Amazon
catalogue products & is badly wrong on small everyday objects outside that
catalogue. Its std & its decline rule are the guard against that, which is
the reason they are not touched here.
"""

import dataclasses
import math
import os

# A mass note that starts with this was made by combining the estimator with one vision-model call (C1).
C1_MARK = "C1:"

# The command that creates the trained heads (see physest/estimator/predict.py).
CREATE_HINT = "uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator"


def vision_wanted(vision, client):
    """Whether to add the vision-model call. vision=False: never. None (the default) or True: yes, when a
    client was handed in or an API key is in the environment (ANTHROPIC_API_KEY); with neither there is
    nothing to call, so the estimator answers alone."""
    return vision is not False and (client is not None or bool(os.environ.get("ANTHROPIC_API_KEY")))


def combine_with_vision(mass, query, cache, client=None, ask_fn=None):
    """C1 (B30): the estimator's mass combined with one vision-model guess.

    The vision model sees the first photo & the measured size & is asked for a weight with B29's direct prompt
    (unchanged; the call goes through the cached & ledgered client). The two log masses are averaged; the range is
    the estimator's own (its relative std is kept). Returns (mass, problem): `mass` is the estimator's own
    answer, untouched, when the vision call is impossible or fails, & `problem` says why ("" on success).
    """
    from physest.estimator import b30
    from physest.estimator.b29 import ask
    if not query.dimensions_m or not query.image_paths:
        return mass, "no vision call: the query has no size or no photo"
    s2 = math.log1p((mass.std / mass.mean) ** 2) if mass.mean > 0 else 0.0
    mu, sigma = math.log(mass.mean) - s2 / 2, math.sqrt(s2)
    est = (math.exp(mu), math.exp(mu - sigma), math.exp(mu + sigma))
    try:
        d = (ask_fn or ask)("direct", {"photo": query.image_paths[0], "dims": list(query.dimensions_m)},
                            cache, client)
        direct = (float(d["mass_kg"]), float(d["low_kg"]), float(d["high_kg"]))
    except Exception as error:  # noqa: BLE001 (a fallback must never crash the pipeline)
        return mass, f"vision call failed ({type(error).__name__}: {error})"
    c1, _, note = b30.combine(est, direct)
    if c1 is None or note in ("direct_missing", "both_missing"):
        return mass, "vision answer unusable"
    mu_c = math.log(c1[0])
    sigma_c = (math.log(c1[2]) - math.log(c1[1])) / 2
    mean = math.exp(mu_c + sigma_c ** 2 / 2)
    std = mean * math.sqrt(math.expm1(sigma_c ** 2))
    note = (f"{C1_MARK} mean of the log masses of the learned estimator (median {est[0]:.3g} kg) & one "
            f"vision-model guess ({direct[0]:.3g} kg, B29 direct prompt), with the estimator's range. "
            f"The estimator's note: {mass.note}")
    return dataclasses.replace(mass, mean=mean, std=std, note=note), ""


def learned_mass(query, material=None, checkpoint_dir=None, predict_fn=None, vision=None, cache=None,
                 client=None, ask_fn=None):
    """Ask the learned estimator for this object's mass.

    vision          None (default) or True: combine the estimator's answer with one vision-model call (C1),
                    when a client or an API key is available; False: the estimator alone (replays of cached
                    runs & anything that must not call the API pass False)
    cache, client   the cached & ledgered client for that call (a Cache; None for the default one)
    ask_fn          a stand-in for physest.estimator.b29.ask (tests)

    query           the ObjectQuery: its first photo & its dimensions are used
    material        the object's material if known (the estimator uses it only
                    for its own friction lookup; passed for completeness)
    checkpoint_dir  folder with the trained heads; None for the estimator's default
    predict_fn      a stand-in for physest.estimator.predict.predict (tests)

    Returns (mass, note): `mass` is the estimator's own ParamEstimate, or None
    with `note` saying why there is none.
    """
    if not query.image_paths:
        return None, "learned estimator not used: the query has no photo"
    photo = query.image_paths[0]
    if not os.path.exists(photo):
        return None, f"learned estimator not used: photo {photo} does not exist"
    try:
        if predict_fn is None:
            # Imported here, not at the top: it pulls in the image encoder's
            # libraries, which the search chain itself does not need.
            from physest.estimator.predict import predict as predict_fn
        extras = {"item_id": query.id}
        if material:
            extras["material"] = material
        if checkpoint_dir is not None:
            extras["checkpoint_dir"] = checkpoint_dir
        estimate = predict_fn(photo, query.dimensions_m, **extras)
    except FileNotFoundError as error:
        return None, (f"learned estimator not available: {error}. Its trained heads are "
                      f"missing; create them with `{CREATE_HINT}`")
    except Exception as error:  # noqa: BLE001 (a fallback must never crash the pipeline)
        return None, f"learned estimator failed ({type(error).__name__}: {error})"
    mass = getattr(estimate, "params", {}).get("mass")
    if mass is None:
        return None, "learned estimator returned no mass"
    if vision_wanted(vision, client):
        if cache is None:
            from physest.search.cache import Cache
            cache = Cache()
        mass, problem = combine_with_vision(mass, query, cache, client, ask_fn)
        if problem:
            mass = dataclasses.replace(
                mass, note=f"{mass.note}. Not C1 ({problem}); this is the estimator alone")
    return mass, ""
