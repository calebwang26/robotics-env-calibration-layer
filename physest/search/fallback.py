"""The fallback for mass: when search finds no weight, ask the learned estimator.

What it is: one function, `learned_mass`, that hands the object's photo & size
to `physest.estimator.predict.predict` (a small model trained on product
photos & weights) & returns the mass it predicts.

Why it exists: the search chain gives no mass at all when no page matches,
when no matching page lists a weight, or when the only weight found failed
the sanity checks. That is every unbranded object so far. A wide, honest
guess is more useful to the simulator than nothing.

What it connects to: `pipeline.run_pipeline` calls it at the very end, only
when search produced no mass. The estimator's answer is passed through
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

import os

# The command that creates the trained heads (see physest/estimator/predict.py).
CREATE_HINT = "uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator"


def learned_mass(query, material=None, checkpoint_dir=None, predict_fn=None):
    """Ask the learned estimator for this object's mass.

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
    return mass, ""
