# image2mass: terms of use, safe reading & what is in it

Tracker item B20. Checked on 2026-12-19. Loader: `physest/datasets/image2mass.py`.

image2mass is the Amazon product dataset from Standley, Sener, Chen & Savarese, "image2mass: Estimating the Mass of an Object from Its Image" (CoRL 2017, https://proceedings.mlr.press/v78/standley17a.html). It is not a public download: the authors send it after a request form (linked from https://github.com/tstandley/image2mass).

## Terms of use (read this first)

The archive's `README` is a licence agreement. The two clauses that bind this project:

> "Researcher shall use the Database only for non-commercial research and educational purposes."

> "Researcher may provide research associates and colleagues with access to the Database provided that they first agree to be bound by these terms and conditions."

This repository is public, so:

- **Nothing from image2mass is committed or uploaded anywhere.** Not the records, not the photos, not embeddings computed from the photos, not the weights of any model trained on them. They live only in the git-ignored `data/` & `checkpoints/` folders of whoever was granted access.
- **A head trained on image2mass carries the non-commercial restriction.** It is for research results only, & every results table that uses such a head says so.
- **Tests use made-up records** built inside `tests/test_image2mass.py`. No real record is needed to run them.
- Anyone else who wants to reproduce the numbers must request the dataset themselves & accept the same terms.

## Safe reading

Each record is a `.pklz` file: a Python pickle compressed with lz4. A pickle is a small program: it can name any importable function & have it called, so opening an untrusted pickle with `pickle.loads` can run arbitrary code. The loader therefore never does that. It has three locks, described at the top of `physest/datasets/image2mass.py`:

1. an opcode check that reads the pickle's instructions without executing them & refuses anything off a short allow-list;
2. an unpickler whose only reachable names are the three parts of a saved numpy array, & which hands the pickle inert stand-ins for them rather than numpy itself; the array is rebuilt by our own code from the shape, number type & raw bytes;
3. a shape check on the result (exactly the five expected fields, with the expected types).

Anything else raises an error & stops the read. All 149,914 records passed. The archive's own `read_data.py` (which uses plain `pickle.loads`) is never run. The loader reads straight out of the zip; nothing is unpacked.

## What is in the archive

| | |
|---|---|
| Records | 149,914: 141,950 train, 6,529 validation, 1,435 test |
| Fields | `id` (int), `weight` (text, pounds), `dimensions` (three texts, inches), `image_data` (photo bytes), `thickness_mask` (32 x 32 float32 array) |
| File name | `<split>_data/<id>_<descriptor>.pklz` |
| Photos | WebP, RGB, 512 x 512, white background (all 2,000 sampled); one per product; no two records share a photo |
| Not in it | product name, ASIN, category field, material, price, the 56-object household test set |

- **The test folder is bigger than the paper's test set.** The paper reports 924 hand-cleaned test items; the folder has 1,435. We could not tell which 924 they kept, so scores on this folder are not directly comparable to the paper's Table 2.
- **Descriptors.** 78% of file names end in a search phrase ("alarm clock full": a noun plus an adjective, matching the paper's "physical nouns" combined with "adjectives taken from WordNet"); 22% carry an Amazon category path instead ("Tools & Home Improvement Hardware Door Hardware & Locks Hinges little"). There are 16,637 distinct nouns, none with more than 93 products. The descriptor is the query that found the product, not a label of what it is: "music stand nice" is a small ornament, "B battery silly" a toy drum.
- **Hard limits.** Every record is within 0.01 to 14 lb (4.5 g to 6.35 kg), 0.26 to 30 inches per side, & 10 to 2,500 kg/m3 of weight per bounding-box volume. These cut-offs are not mentioned in the paper; they are visible in the data. Nothing is heavier than 6.35 kg.
- **Weights are listing values.** 60% are a multiple of 0.05 lb, & the commonest are 2, 0.5, 0.2 & 0.25 lb.
- **Sizes have no fixed order.** The largest size is listed first in only 48% of records, & 2.3% have three equal sizes. The paper says the same: "dimensions are listed on Amazon with respect to a bounding box that is aligned with an unknown coordinate system."

## What the paper says about where the weights come from

All from section 3.1, "Large-Scale Amazon.com Data":

> "Using the Amazon Marketplace Web Service (MWS) API, we collected the images of ∼3 million products, together with their listed weights and dimensions."

The problems they filtered for:

> "The number of objects pictured does not match the number sold." / "The product is shown in its box." / "The product is not easy to segment from its background." / "The weight or measurements are inaccurate." / "The listed weight or measurements do not match what is pictured in the image."

> "The first ten stages of this pipeline use heuristics (e.g., discard products listed as containing multiple objects) to filter out about 90% of items that have one of the above problems. The final stage of the pipeline uses a binary classifier to remove any item that recognizably falls under one of the above categories but wasn't removed by the prior stages."

> "we chose a random subset of the 150k images and manually removed problematic samples. [...] This process resulted in 924 test samples from the initial subset."

What the paper does **not** say: whether "listed weight" is Amazon's item weight or its shipping weight, who entered it, or whether it includes packaging. The record's field is just `weight`. So the bare-versus-boxed question is answered only indirectly: boxed *photos* were filtered out, & the density comparison in `RESULTS.md` (B20) is consistent with mostly bare items, but nothing proves the weight excludes packaging.

## The thickness mask

> "A thickness mask is an estimate of the thickness of the object at each pixel in the image. It is distinct from a depth mask in that it captures hollowness and the extent of the back face." (section 4.1)

It is **a prediction, not a measurement**: the output of the authors' own network, trained on renders of ShapeNet 3D models, then "pre-computed for the training set" (section 6.2). The paper describes a 19 x 19 mask; the stored one is 32 x 32. Looked at next to the photos it is a blurry silhouette, brighter where the object looks deeper. We do not use it: it is another model's guess, it would not exist for a new photo unless we also ran their network, & its mean has no relation to listed density (correlation -0.06 in log space over 2,000 records).

## The household test set is elsewhere

The paper's second test set ("423 images of 56 household objects", "manually weighed on an appropriate scale and their dimensions were measured", section 3.2) is not in this archive. Its photos are in the authors' public GitHub repository under `test_set_images/` & its weights & sizes are in a Google Sheet linked from that repository's README. Neither states a licence.

## Models trained on it (B20, part 2)

`physest/estimator/embed_image2mass.py` embeds the photos (read from the zip in memory; no photo is written to disk) & `physest/estimator/run_image2mass.py` trains two bundles of heads:

| Folder (git-ignored) | Trained on |
|---|---|
| `checkpoints/physest_estimator_image2mass/` | image2mass only |
| `checkpoints/physest_estimator_abo_image2mass/` | ABO + image2mass |

Both, & the cached embeddings under `data/image2mass/embeddings/`, are derived from image2mass & so are **non-commercial research only & never committed or uploaded**. The restriction is written into each saved head's `info` & into the familiarity file.

## The default bundle is the ABO + image2mass one (owner's decision, 2026-12-20)

`physest.estimator.predict.predict()` now loads `checkpoints/physest_estimator_abo_image2mass/` when it is on disk. What that means:

- **Anything `predict()` returns from that bundle is non-commercial research output.** Every estimate says so: the mass note ends with `Bundle: ABO + image2mass, <folder> [trained on image2mass: non-commercial research use only; never commit or upload]`. The search chain's fallback (`physest/search/fallback.py`) passes that note through unchanged.
- **A fresh clone does not have the bundle** (it is git-ignored & may not be shared). `predict()` then falls back to the ABO-only bundle in `checkpoints/physest_estimator/` & the mass note says `FALLBACK: the default bundle (ABO + image2mass) is not at ...`, with the command to build it. If neither bundle exists, the error names both build commands.
- **Building it** needs the image2mass archive, which each user must request from the authors & accept the terms for:

  ```
  uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator   # the ABO-only bundle, needed first
  uv run python -m physest.datasets.image2mass --zip <amazon_data.zip>              # clean table
  uv run python -m physest.estimator.embed_image2mass --zip <amazon_data.zip>       # about 40 minutes
  uv run python -m physest.estimator.run_image2mass                                 # trains & saves both image2mass bundles
  ```

- **To stay clear of the restriction**, pass `checkpoint_dir="checkpoints/physest_estimator"` (or `--checkpoints` on the command line): that loads the ABO-only bundle (CC BY 4.0 data) by name, with no fallback notice.
- **Known weakness, unchanged:** the default bundle's bands are too narrow for objects of unusual material. On Physics 101, 58 to 65% of true masses fell inside its 68% band & 80 to 86% inside its 95% band (RESULTS.md, B20 part 2). The decline rule was not retuned: every outside set we have has already been scored, so refitting against them would be fitting to the test. It should be refitted only on bare-object data not yet looked at.
