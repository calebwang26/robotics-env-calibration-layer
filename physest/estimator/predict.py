"""Predict one object: photo (+ size) in, ObjectEstimate out.

This is the door other code uses. The search pipeline calls it when search
finds no weight; a person can call it from the command line.

It needs a "bundle" of trained heads on disk. A bundle is one folder with:
    image_dims    photo + measured size -> density -> mass     (used when size is known)
    image_only    photo -> mass directly                       (used when it is not)
    familiarity   the training photos' embeddings & thresholds, used to notice a
                  photo unlike anything in training (see familiarity.py)

Which bundle is used (owner's decision, 2026-12-20):

  1. DEFAULT: "ABO + image2mass", in checkpoints/physest_estimator_abo_image2mass.
     Trained on ABO & on the image2mass dataset. It is the more accurate one on
     every test with a size (RESULTS.md, B20 part 2).
     NON-COMMERCIAL RESEARCH USE ONLY: image2mass's terms (docs/image2mass.md)
     cover anything trained on it. The folder is git-ignored & must never be
     committed or uploaded, so a fresh clone does not have it. Building it
     needs the image2mass archive (obtained from its authors by request):
         uv run python -m physest.datasets.image2mass --zip <amazon_data.zip>
         uv run python -m physest.estimator.embed_image2mass --zip <amazon_data.zip>
         uv run python -m physest.estimator.run_image2mass
     (the last also needs the ABO bundle below, & fetches its test sets).
     Known weakness: its uncertainty bands are too narrow for objects of
     unusual material. On Physics 101 (foam, solid metal ...) 58 to 65% of
     true masses fell inside its 68% band & 80 to 86% inside its 95% band.
     Treat its std as optimistic for anything very light or very dense for
     its size.

  2. FALLBACK: "ABO only", in checkpoints/physest_estimator, used when bundle 1
     is not on disk. Trained on ABO alone (CC BY 4.0 data, no usage
     restriction from image2mass). Build it with:
         uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator
     It is less accurate on small everyday objects (RESULTS.md, B15 & B17).

Every estimate says which bundle made it: the mass note ends with the bundle's
name, its restriction if it has one, &, when the fallback was used, that the
default was missing & how to build it. Passing checkpoint_dir yourself skips
all of this & loads exactly that folder.

The function to call:

    predict(image_path, dimensions_m, product_type=None) -> ObjectEstimate

  image_path     a photo of the object (any format Pillow opens)
  dimensions_m   (length, width, height) of its bounding box in meters, or None.
                 Give it whenever it is known: without a size the photo cannot
                 tell a small object from a large one. A size no real object
                 has (a side under 1 mm or over 5 m) is ignored: the answer is
                 then the photo-only one & its note says "SIZE IGNORED".
  product_type   accepted for later use & currently ignored: in B7 the product
                 type added nothing once the photo was available, & a caller
                 outside ABO has no ABO product type to give

When the photo is unlike the training photos, the mass keeps the head's center
but gets a wider range, up to a wide prior's (then with source "default": a
low-trust guess) when it is very unlike; the mass note says which & why.
Check `est.params["mass"].source`.

The first call loads the image encoder (about 10 s & 0.4 GB of memory); later
calls in the same process reuse it.

Usage:
    uv run python -m physest.estimator.predict --image chair.jpg --dims 0.5 0.5 0.9
    uv run python -m physest.estimator.predict --image mug.jpg --box 120 80 400 380
"""

import argparse
import dataclasses
import json
import math
import os

import numpy as np

from estimates import to_dict
from physest.estimator.estimate import object_estimate, object_estimate_without_size, size_problem
from physest.estimator.familiarity import Familiarity
from physest.estimator.head import TrainedHead

ABO_DIR = "checkpoints/physest_estimator"                        # ABO only; no image2mass restriction
COMBINED_DIR = "checkpoints/physest_estimator_abo_image2mass"    # ABO + image2mass; non-commercial only
DEFAULT_DIR = COMBINED_DIR                                       # what predict() loads when it is on disk
BUILD_ABO = "uv run python -m physest.estimator.run_v2 --save " + ABO_DIR
BUILD_DATA = ("uv run python -m physest.datasets.abo_download && uv run python -m physest.datasets.abo "
              "--dir data/abo --out data/abo/abo_clean.csv")     # what BUILD_ABO trains on
BUILD_COMBINED = ("uv run python -m physest.estimator.run_image2mass (after embed_image2mass; needs "
                  "the image2mass archive, see docs/image2mass.md)")
BUNDLE_NAMES = {ABO_DIR: "ABO only", COMBINED_DIR: "ABO + image2mass"}
HEAD_WITH_SIZE = "image_dims"
HEAD_WITHOUT_SIZE = "image_only"
FAMILIARITY = "familiarity"


class Predictor:
    """Holds the loaded heads, the familiarity check & the image encoder, so
    many objects can be predicted without reloading anything."""

    def __init__(self, checkpoint_dir=None, encoder=None):
        """checkpoint_dir=None: the default bundle if it is on disk, otherwise
        the ABO-only one (see the module docstring). A folder: exactly that."""
        fallback_note = ""
        if checkpoint_dir is None:
            checkpoint_dir, fallback_note = default_bundle()
        self.checkpoint_dir = checkpoint_dir
        self.heads = {}
        for name in (HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, FAMILIARITY):
            prefix = os.path.join(checkpoint_dir, name)
            if not os.path.exists(prefix + ".json"):
                how = BUILD_COMBINED if checkpoint_dir == COMBINED_DIR else (
                    f"uv run python -m physest.estimator.run_v2 --save {checkpoint_dir}")
                raise FileNotFoundError(f"nothing saved at {prefix}.json; create it with `{how}`")
            if name != FAMILIARITY:
                self.heads[name] = TrainedHead.load(prefix)
        self.familiarity = Familiarity.load(os.path.join(checkpoint_dir, FAMILIARITY))
        self._encoder = encoder  # loaded on first use; tests pass a stand-in
        # The restriction a bundle carries is saved inside it by whatever
        # trained it (run_image2mass writes "non-commercial research use
        # only"); the ABO-only bundle has none.
        self.restriction = next((h.info.get("restriction") for h in self.heads.values()
                                 if getattr(h, "info", None) and h.info.get("restriction")), "")
        name = BUNDLE_NAMES.get(checkpoint_dir, "")
        self.bundle_note = (f"Bundle: {name + ', ' if name else ''}{checkpoint_dir}"
                            + (f" [{self.restriction}]" if self.restriction else "")
                            + (f". {fallback_note}" if fallback_note else ""))

    def _label(self, estimate, remark=""):
        """The estimate with any remark (e.g. that the size was ignored) & the
        bundle's name (& restriction, & any fallback notice) added to the end
        of the mass note, so whoever reads the number can see which model it
        came from."""
        mass = estimate.params["mass"]
        params = dict(estimate.params)
        params["mass"] = dataclasses.replace(mass, note=". ".join(
            part for part in (mass.note, remark, self.bundle_note) if part))
        return dataclasses.replace(estimate, params=params)

    def embed(self, image_path, box=None):
        """The frozen encoder's embedding of one photo, optionally of just the
        part inside box = (left, top, right, bottom) in pixels of the upright photo."""
        if self._encoder is None:
            from physest.estimator.embed import Encoder
            self._encoder = Encoder()
        if box is None:
            return self._encoder.encode([image_path])[0]
        # The encoder reads files, so the cropped part is written to a
        # temporary file first.
        import tempfile
        from physest.estimator.embed import open_rgb
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "crop.png")
            open_rgb(image_path).crop(tuple(int(v) for v in box)).save(path)
            return self._encoder.encode([path])[0]

    def predict_rows(self, rows, embeddings, with_size, as_published=False):
        """ln(mass) for many objects at once, after the familiarity check.
        Returns (mu, sigma, similarity, weight). Used by the evaluation
        scripts, so they score exactly what predict() would return.
        as_published=True: the rule used until B35 (the center is pulled toward
        the prior too), which reproduces the tables published before it."""
        vectors = np.stack([embeddings[r["item_id"]] for r in rows])
        similarity = self.familiarity.similarity(vectors)
        if with_size:
            mu, sigma = self.heads[HEAD_WITH_SIZE].predict_log_mass(rows, embeddings)
            volume = np.log([r["length_m"] * r["width_m"] * r["height_m"] for r in rows])
        else:
            mu, sigma = self.heads[HEAD_WITHOUT_SIZE].predict(rows, embeddings)
            volume = None
        check = self.familiarity.adjust if as_published else self.familiarity.widen
        mu, sigma, weight = check(mu, sigma, similarity, volume)
        return mu, sigma, similarity, weight

    def predict(self, image_path, dimensions_m=None, product_type=None, *, item_id=None,
                label="", material=None, embedding=None, box=None, as_published=False):
        """One object -> ObjectEstimate. See the module docstring.

        Keyword extras: item_id & label are copied into the estimate (item_id
        defaults to the photo's file name); material, if known, is used for the
        friction lookup; embedding skips the encoder when the caller already
        has the photo's embedding; box = (left, top, right, bottom) in pixels
        crops the photo to the object first, which helps in cluttered scenes;
        as_published=True answers as before B35 (the center pulled toward the
        prior, any positive size accepted), for the frozen benchmarks only.
        """
        if as_published:
            if dimensions_m is not None and min(dimensions_m) <= 0:
                raise ValueError(f"dimensions_m must be three positive numbers, got {dimensions_m!r}")
            remark = "Rule used before B35: the center is pulled toward the prior when the photo is unfamiliar"
        else:
            problem = "" if dimensions_m is None else size_problem(dimensions_m)
            remark = f"SIZE IGNORED: {problem}, so this is the photo-only answer" if problem else ""
            if problem:
                dimensions_m = None
        item_id = item_id or os.path.splitext(os.path.basename(str(image_path)))[0] or "object"
        emb = {item_id: self.embed(image_path, box) if embedding is None else embedding}
        row = {"item_id": item_id, "product_type": product_type or ""}
        if dimensions_m is None:
            # Placeholder sizes: this head doesn't look at them (use_dims is off).
            row.update(length_m=1.0, width_m=1.0, height_m=1.0)
            mu, sigma, sim, w = self.predict_rows([row], emb, False, as_published)
            return self._label(object_estimate_without_size(
                item_id, float(mu[0]), float(sigma[0]), label=label, material=material,
                familiarity={"similarity": float(sim[0]), "weight": float(w[0])}), remark)
        length, width, height = (float(d) for d in dimensions_m)
        row.update(length_m=length, width_m=width, height_m=height)
        mu, sigma, sim, w = self.predict_rows([row], emb, True, as_published)
        log_density = float(mu[0]) - math.log(length * width * height)
        return self._label(object_estimate(
            item_id, (length, width, height), log_density, float(sigma[0]), label=label,
            material=material, familiarity={"similarity": float(sim[0]), "weight": float(w[0])}), remark)


def bundle_on_disk(folder):
    """True if all three parts of a bundle are in folder."""
    return all(os.path.exists(os.path.join(folder, name + ".json"))
               for name in (HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, FAMILIARITY))


def default_bundle():
    """(folder, note): the bundle to use when the caller names none. The
    default (ABO + image2mass) if it is on disk; otherwise the ABO-only one,
    with a note saying so that ends up in every estimate. If neither is
    there, the default's folder is returned & loading it raises the usual
    FileNotFoundError, whose message names both build commands."""
    if bundle_on_disk(DEFAULT_DIR):
        return DEFAULT_DIR, ""
    if bundle_on_disk(ABO_DIR):
        return ABO_DIR, (f"FALLBACK: the default bundle ({BUNDLE_NAMES.get(DEFAULT_DIR, 'default')}) is not at "
                         f"{DEFAULT_DIR}, so the less accurate ABO-only bundle was used; build the "
                         f"default with `{BUILD_COMBINED}`")
    raise FileNotFoundError(
        f"no trained heads: neither {DEFAULT_DIR} nor {ABO_DIR} holds a bundle (looked in {os.getcwd()}; "
        f"bundles are git-ignored, so a fresh clone has none). Build the ABO-only one with "
        f"`{BUILD_DATA}`, then `{BUILD_ABO}`; or the more accurate default with `{BUILD_COMBINED}`")


_predictors = {}


def predict(image_path, dimensions_m, product_type=None, *, checkpoint_dir=None, **extras):
    """Photo (+ size) -> ObjectEstimate.

    checkpoint_dir=None (the normal call) uses the default bundle, "ABO +
    image2mass", & falls back to the ABO-only bundle when the default is not
    on disk; the mass note says which was used & why. The default bundle is
    trained on image2mass & is for NON-COMMERCIAL RESEARCH USE ONLY; its
    bands are too narrow for objects of unusual material (see the module
    docstring). Give checkpoint_dir to load one particular folder instead.

    The plain-function form of Predictor.predict; the predictor is created on
    the first call & kept for the rest of the process. extras are passed on
    (item_id, label, material, embedding, box).
    """
    if checkpoint_dir not in _predictors:
        _predictors[checkpoint_dir] = Predictor(checkpoint_dir)
    return _predictors[checkpoint_dir].predict(image_path, dimensions_m, product_type, **extras)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True, help="photo of the object")
    ap.add_argument("--dims", type=float, nargs=3, metavar=("LENGTH", "WIDTH", "HEIGHT"),
                    help="bounding box in meters; leave out if unknown")
    ap.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                    help="crop the photo to this pixel box around the object first")
    ap.add_argument("--material", help="material, if known (used for friction)")
    ap.add_argument("--label", default="")
    ap.add_argument("--checkpoints", default=None,
                    help=f"bundle folder (default: {DEFAULT_DIR}, else {ABO_DIR})")
    a = ap.parse_args()
    est = predict(a.image, a.dims, checkpoint_dir=a.checkpoints, label=a.label, material=a.material,
                  box=a.box)
    print(json.dumps(to_dict(est), indent=2))


if __name__ == "__main__":
    main()
