"""Predict one object: photo (+ size) in, ObjectEstimate out.

This is the door other code uses. The search pipeline calls it when search
finds no weight; a person can call it from the command line.

It needs trained heads on disk. Make them once with
    uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator
which writes two heads into that (git-ignored) folder:
    image_dims   photo + measured size -> density -> mass     (used when size is known)
    image_only   photo -> mass directly                       (used when it is not)

The function to call:

    predict(image_path, dimensions_m, product_type=None) -> ObjectEstimate

  image_path     a photo of the object (any format Pillow opens)
  dimensions_m   (length, width, height) of its bounding box in meters, or None
  product_type   accepted for later use & currently ignored: in B7 the product
                 type added nothing once the photo was available, & a caller
                 outside ABO has no ABO product type to give

The first call loads the image encoder (about 10 s & 0.4 GB of memory); later
calls in the same process reuse it.

Usage:
    uv run python -m physest.estimator.predict --image chair.jpg --dims 0.5 0.5 0.9
    uv run python -m physest.estimator.predict --image mug.jpg
"""

import argparse
import json
import os

from estimates import to_dict
from physest.estimator.estimate import object_estimate, object_estimate_without_size
from physest.estimator.head import TrainedHead

DEFAULT_DIR = "checkpoints/physest_estimator"
HEAD_WITH_SIZE = "image_dims"
HEAD_WITHOUT_SIZE = "image_only"


class Predictor:
    """Holds the loaded heads & the image encoder, so many objects can be
    predicted without reloading anything."""

    def __init__(self, checkpoint_dir=DEFAULT_DIR, encoder=None):
        self.heads = {}
        for name in (HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE):
            prefix = os.path.join(checkpoint_dir, name)
            if not os.path.exists(prefix + ".json"):
                raise FileNotFoundError(
                    f"no trained head at {prefix}.json; create it with "
                    f"`uv run python -m physest.estimator.run_v2 --save {checkpoint_dir}`")
            self.heads[name] = TrainedHead.load(prefix)
        self._encoder = encoder  # loaded on first use; tests pass a stand-in

    def embed(self, image_path):
        """The frozen encoder's embedding of one photo."""
        if self._encoder is None:
            from physest.estimator.embed import Encoder
            self._encoder = Encoder()
        return self._encoder.encode([image_path])[0]

    def predict(self, image_path, dimensions_m=None, product_type=None, *, item_id=None,
                label="", material=None, embedding=None):
        """One object -> ObjectEstimate. See the module docstring.

        Keyword extras: item_id & label are copied into the estimate (item_id
        defaults to the photo's file name); material, if known, is used for the
        friction lookup; embedding skips the encoder when the caller already
        has the photo's embedding.
        """
        item_id = item_id or os.path.splitext(os.path.basename(str(image_path)))[0] or "object"
        emb = {item_id: self.embed(image_path) if embedding is None else embedding}
        row = {"item_id": item_id, "product_type": product_type or ""}
        if dimensions_m is None:
            # Placeholder sizes: this head doesn't look at them (use_dims is off).
            row.update(length_m=1.0, width_m=1.0, height_m=1.0)
            mu, sigma = self.heads[HEAD_WITHOUT_SIZE].predict([row], emb)
            return object_estimate_without_size(item_id, float(mu[0]), float(sigma[0]),
                                                label=label, material=material)
        length, width, height = (float(d) for d in dimensions_m)
        if min(length, width, height) <= 0:
            raise ValueError(f"dimensions_m must be three positive numbers, got {dimensions_m!r}")
        row.update(length_m=length, width_m=width, height_m=height)
        mu, sigma = self.heads[HEAD_WITH_SIZE].predict([row], emb)
        return object_estimate(item_id, (length, width, height), float(mu[0]), float(sigma[0]),
                               label=label, material=material)


_predictors = {}


def predict(image_path, dimensions_m, product_type=None, *, checkpoint_dir=DEFAULT_DIR, **extras):
    """Photo (+ size) -> ObjectEstimate, using the heads saved in checkpoint_dir.

    The plain-function form of Predictor.predict; the predictor is created on
    the first call & kept for the rest of the process. extras are passed on
    (item_id, label, material, embedding).
    """
    if checkpoint_dir not in _predictors:
        _predictors[checkpoint_dir] = Predictor(checkpoint_dir)
    return _predictors[checkpoint_dir].predict(image_path, dimensions_m, product_type, **extras)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True, help="photo of the object")
    ap.add_argument("--dims", type=float, nargs=3, metavar=("LENGTH", "WIDTH", "HEIGHT"),
                    help="bounding box in meters; leave out if unknown")
    ap.add_argument("--material", help="material, if known (used for friction)")
    ap.add_argument("--label", default="")
    ap.add_argument("--checkpoints", default=DEFAULT_DIR)
    a = ap.parse_args()
    est = predict(a.image, a.dims, checkpoint_dir=a.checkpoints, label=a.label, material=a.material)
    print(json.dumps(to_dict(est), indent=2))


if __name__ == "__main__":
    main()
