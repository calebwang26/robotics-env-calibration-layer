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
masses, through the cached & ledgered client). C1 scored best on ABO-500 & the
pooled sets (RESULTS.md, B30 & B31). The note says "C1:". With `vision=False` the
rest of this text holds as is.

B35 changed two things about C1 here (the benchmarks' own b30.combine is frozen):
its range now grows when the two guesses disagree (b30.combine_live), & an object
with no size, or an impossible one, gets a combined guess too, from B32's
photo-only prompt.

What it connects to: `pipeline.run_pipeline` calls it at the very end, only
when search produced no mass. Without C1 the estimator's answer is passed through
UNTOUCHED: its mean, its std, its source & its note are the estimator's own.
In particular, when the photo is unlike anything the estimator was trained on,
it answers with a very wide, low-trust guess & marks the mass with source
"default" instead of "learned_estimator", & this module leaves that as it is
(also through C1). The pipeline only adds, in its trace, why search failed.

It never raises. The trained heads live in a git-ignored folder that a fresh
checkout does not have; without them, or if the estimator fails for any
other reason, the answer is "no mass" plus a note that says what to run; for
missing heads that is also raised as a Python warning, since it is a setup
problem that would otherwise silently cost every unbranded object its mass.

Known limit (RESULTS.md, B15 & B17): the estimator was trained on Amazon
catalogue products & is badly wrong on small everyday objects outside that
catalogue. Its wide std on unfamiliar photos is the guard against that.
"""

import dataclasses
import math
import os
import warnings

# A mass note that starts with this was made by combining the estimator with one vision-model call (C1).
C1_MARK = "C1:"


def vision_wanted(vision, client):
    """Whether to add the vision-model call. vision=False: never. None (the default) or True: yes, when a
    client was handed in or an API key is in the environment (ANTHROPIC_API_KEY); with neither there is
    nothing to call, so the estimator answers alone."""
    return vision is not False and (client is not None or bool(os.environ.get("ANTHROPIC_API_KEY")))


def combine_with_vision(mass, query, cache, client=None, ask_fn=None):
    """C1 (B30): the estimator's mass combined with one vision-model guess.

    With a usable size the vision model sees the first photo & the size & gets B29's direct prompt; with no size, or
    one the estimator refused as impossible, it sees the photo alone & gets B32's photo-only prompt. Both prompts are
    unchanged, so answers cached by the benchmarks are reused. The two log masses are averaged; the range is
    b30.combine_live's. `ask_fn` (tests) is called as ask_fn("direct" or "photo", item, cache, client).
    Returns (mass, problem): `mass` is the estimator's own answer, untouched, when the vision call is impossible or
    fails, & `problem` says why ("" on success).
    """
    from physest.estimator import b30
    from physest.estimator.estimate import lognormal_mean_std, size_problem
    if not query.image_paths:
        return mass, "no vision call: the query has no photo"
    item = {"photo": query.image_paths[0]}
    kind, prompt = "photo", "B32 photo-only prompt"
    if query.dimensions_m and not size_problem(query.dimensions_m):
        item["dims"] = list(query.dimensions_m)
        kind, prompt = "direct", "B29 direct prompt"
    s2 = math.log1p((mass.std / mass.mean) ** 2) if mass.mean > 0 else 0.0
    mu, sigma = math.log(mass.mean) - s2 / 2, math.sqrt(s2)
    est = (math.exp(mu), math.exp(mu - sigma), math.exp(mu + sigma))
    try:
        if ask_fn is not None:
            d = ask_fn(kind, item, cache, client)
        elif kind == "direct":
            from physest.estimator.b29 import ask
            d = ask("direct", item, cache, client)
        else:
            from physest.estimator.b32 import ask_photo
            d = ask_photo(item, cache, client)
        direct = (float(d["mass_kg"]), float(d["low_kg"]), float(d["high_kg"]))
    except Exception as error:  # noqa: BLE001 (a fallback must never crash the pipeline)
        return mass, f"vision call failed ({type(error).__name__}: {error})"
    c1, note = b30.combine_live(est, direct)
    if c1 is None or note in ("direct_missing", "both_missing"):
        return mass, "vision answer unusable"
    mean, std = lognormal_mean_std(*b30.parts(c1))
    note = (f"{C1_MARK} mean of the log masses of the learned estimator (median {est[0]:.3g} kg) & one "
            f"vision-model guess ({direct[0]:.3g} kg, {prompt}); the range widens with their disagreement. "
            f"The estimator's note: {mass.note}")
    return dataclasses.replace(mass, mean=mean, std=std, note=note), ""


def learned_mass(query, material=None, checkpoint_dir=None, predict_fn=None, vision=None, cache=None,
                 client=None, ask_fn=None):
    """Ask the learned estimator for this object's mass.

    vision          None (default) or True: combine the estimator's answer with one vision-model call (C1),
                    when a client or an API key is available; False: the estimator alone (replays of cached
                    runs & anything that must not call the API pass False)
    cache, client   the cached & ledgered client for that call (a Cache; None for the default one)
    ask_fn          a stand-in for the vision call (tests; see combine_with_vision)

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
        problem = (f"NO WEIGHT GUESS: learned estimator not available, its trained model is not on this "
                   f"computer: {error}")
        warnings.warn(problem, RuntimeWarning, stacklevel=2)
        return None, problem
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
