"""Crop a photo down to the object, so it looks more like a catalog shot.

Why: the estimator was trained on ABO catalog photos, where the product fills
the frame on a white background. The photos of measured objects (Physics 101,
VisPhysQuant) show a small object in a wider scene. This module makes cropped
copies so we can test whether that difference is what hurts (tracker item B17).

Neither dataset gives a bounding box for its objects, so the crops are simple
guesses that need no extra model:

  full      the photo as it is (no crop)
  centre60  the middle 60% of the width & height
  centre40  the middle 40%
  object    for plain backgrounds only: find the pixels whose colour differs
            from the background, take the box around them, add a margin & pad
            it to a square with the background colour (see object_box)

In both datasets the object sits near the middle of the frame, which is why
centre crops are a fair stand-in. "object" is used for Physics 101 only (plain
tabletop); VisPhysQuant scenes are too cluttered for a colour rule.

Cropped copies & their embeddings are cached under the dataset's data folder
(git-ignored).
"""

import os

import numpy as np

VARIANTS = ("full", "centre60", "centre40", "object")


def centre_box(width, height, fraction):
    """(left, top, right, bottom) of the middle `fraction` of an image."""
    w, h = width * fraction, height * fraction
    left, top = (width - w) / 2, (height - h) / 2
    return (round(left), round(top), round(left + w), round(top + h))


def object_box(pixels, threshold=40.0, margin=0.15):
    """Box around whatever stands out from a plain background, or None.

    pixels is the image as an array [height, width, 3] with values 0..255.
    The background colour is taken as the median colour of the outer 5% of the
    image. A pixel "stands out" if its colour is more than `threshold` away
    from that (straight-line distance in RGB). The box spans the 2nd to 98th
    percentile of those pixels' positions (so a few stray specks don't stretch
    it) & is grown by `margin` of its size on every side.

    Returns None when under 0.2% or over 60% of pixels stand out: then the
    rule has clearly failed (nothing found, or the background isn't plain) &
    the caller should fall back to something else.
    """
    pixels = np.asarray(pixels, float)
    h, w = pixels.shape[:2]
    b = max(1, round(0.05 * min(h, w)))
    border = np.concatenate([pixels[:b].reshape(-1, 3), pixels[-b:].reshape(-1, 3),
                             pixels[:, :b].reshape(-1, 3), pixels[:, -b:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    out = np.linalg.norm(pixels - background, axis=2) > threshold
    if not 0.002 <= out.mean() <= 0.6:
        return None
    ys, xs = np.nonzero(out)
    left, right = np.percentile(xs, [2, 98])
    top, bottom = np.percentile(ys, [2, 98])
    mx, my = margin * (right - left + 1), margin * (bottom - top + 1)
    return (max(0, round(left - mx)), max(0, round(top - my)),
            min(w, round(right + mx) + 1), min(h, round(bottom + my) + 1))


def crop(image, variant):
    """A cropped copy of a PIL image. See the module docstring for variants."""
    from PIL import Image
    if variant == "full":
        return image.copy()
    if variant.startswith("centre"):
        return image.crop(centre_box(*image.size, int(variant[len("centre"):]) / 100))
    if variant == "object":
        pixels = np.asarray(image.convert("RGB"))
        box = object_box(pixels)
        if box is None:
            return crop(image, "centre60")
        cut = image.crop(box)
        # Pad to a square with the background colour, so the encoder's resize
        # to a square doesn't stretch the object.
        side = max(cut.size)
        colour = tuple(int(c) for c in np.median(pixels[:5].reshape(-1, 3), axis=0))
        square = Image.new("RGB", (side, side), colour)
        square.paste(cut, ((side - cut.size[0]) // 2, (side - cut.size[1]) // 2))
        return square
    raise ValueError(f"unknown crop variant {variant!r}; choose from {VARIANTS}")


def write_crops(paths, out_dir, variant):
    """Save a cropped copy of every photo. paths: {object id: file}.
    Returns {object id: cropped file}; existing files are kept."""
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for oid, path in paths.items():
        out[oid] = os.path.join(out_dir, oid + ".jpg")
        if not os.path.exists(out[oid]):
            with Image.open(path) as im:
                crop(im.convert("RGB"), variant).save(out[oid], quality=95)
    return out


def embed_variant(paths, root, variant, encoder_holder):
    """{object id: embedding} for one crop variant of a dataset's photos,
    cached in <root>/embeddings/<variant>.npz.

    encoder_holder is a one-item list holding the image encoder, or [None]:
    the encoder is loaded only if something actually has to be embedded, &
    then kept in the list for the next call.
    """
    from physest.estimator.embed import Encoder, load_embeddings, save_embeddings
    cache = os.path.join(root, "embeddings", variant + ".npz")
    have = load_embeddings(cache) if os.path.exists(cache) else {}
    if set(paths) <= set(have):
        return {i: have[i] for i in paths}
    files = paths if variant == "full" else write_crops(paths, os.path.join(root, "crops", variant), variant)
    if encoder_holder[0] is None:
        encoder_holder[0] = Encoder()
    ids = sorted(files)
    have = dict(zip(ids, encoder_holder[0].encode([files[i] for i in ids])))
    save_embeddings(cache, have)
    return load_embeddings(cache)  # re-read, so results don't depend on whether the cache was warm
