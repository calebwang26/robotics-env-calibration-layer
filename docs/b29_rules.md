# B29 rules: which way of guessing weight is best on objects nobody looked up?

Written & committed BEFORE any paid call & before any prediction was looked at.
Code: `physest/estimator/b29.py`. Results: the "B29" section at the end of Part B in `RESULTS.md`.

## The three methods (existing models only)

1. **Estimator.** `physest.estimator.predict` with its default bundle (ABO + image2mass; the folder
   `checkpoints/physest_estimator_abo_image2mass`), given the photo & the measured size. Its answer is the
   median `exp(mu)` of its log-normal; its range is `exp(mu -/+ sigma)` (about 68%). `mu` & `sigma` are
   recovered from the mean & std the estimate stores. Whatever the familiarity check does inside `predict`
   (widening toward the prior) is kept: this is "the current estimator" as shipped.
2. **Classify, then weigh.** One vision call sees ONLY the photo (no size, no weight) & returns a fine-grained
   `category` & `materials` ("sleeper sofa" / "fabric over metal fold-out frame"). Weight = a typical
   effective density (mass / bounding-box volume) for that category x the measured box volume.
   The densities come ONLY from training data: ABO listings (`data/abo/abo_clean.csv`) with weight & size,
   benchmark rows (ABO-500) removed & the 10% validation split removed (`split_train_val`, seed 0), i.e. the
   rows the estimator itself trained on. image2mass has no titles, so it is not used.
   **Matching rule:** embed the string `"<category>, <materials>"` & every training listing's title with the
   text tower of SigLIP 2 (`google/siglip2-base-patch16-224`, the model already used for photos), L2-normalise,
   take the k = 30 training listings with the highest cosine similarity. Density = the median of their
   densities; range = their 16th to 84th percentiles (about 68%, the same nominal level as method 1).
   Mass = density x box volume (range likewise). k = 30 is fixed here & not tuned.
3. **Direct reasoning.** A separate vision call sees the photo & the measured size (cm) & is asked to reason
   about the parts & materials, then give `mass_kg` & a range `low_kg` to `high_kg` it is about 68% sure the
   true weight falls inside. Structured (JSON schema) output. It is a separate call from method 2's, made
   from a different prompt, & it never sees method 2's category or the density table, so the two are independent.

All three use the measured size. The vision model is `claude-haiku-5-5`, through `physest/search/llm.py`
(on-disk cache + ledger). No labels, file names, material names or dataset names are shown to it.

## Test sets (answer keys only; nothing here is trained or tuned on)

- **HILO**: every object with a view photo (`hilo.fetch_views`), the measured box from the answer key.
  Objects are coated matte white: no material cues. Includes multi-packs & YCB look-alikes (all reported).
- **Physics 101**: every object, its catalogue photo; the box is the cube of the measured volume (the same
  stand-in the earlier estimator tests used; the real box is not in the data).
- **image2mass household**: every object, its first photo (`*_1`), the measured box.
- No subsets: Haiku is cheap enough for the full sets. If the 3-object cost check says the full run would
  exceed $5, take a fixed random subset per set with `random.Random(0)` & say so.

## Prompts

The exact prompts are the constants `CLASSIFY_PROMPT` & `DIRECT_PROMPT` in `physest/estimator/b29.py`
(committed with the code, before the run). They are not changed after results are seen; only a crash
fix is allowed, & it will be stated.

## Metrics (per set & pooled over all objects)

For prediction p & truth t: e = |ln(p / t)|.
- median e & mean e (0 = perfect; ln 2 = 0.69 is a factor of 2),
- share within 1.5x (e <= ln 1.5) & within 2x (e <= ln 2),
- share of objects whose truth is inside the method's stated range.

Only objects where all three methods gave an answer are scored (the count is printed; failures are listed).
Pooled = all objects together (so bigger sets weigh more).
