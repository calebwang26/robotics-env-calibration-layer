# B32 rules: a clean ABO-500 comparison, with & without the size

Written & committed BEFORE any paid call & before any score on ABO-500 was computed. Code:
`physest/estimator/b32.py` (reuses `b29.py`, `b30.py`, `b31.py` unchanged) & the `--drop-abo500-copies` flag in
`physest/estimator/run_image2mass.py`. Results: the "B32" section at the end of Part B in `RESULTS.md`.

## Why

B31 found that 82 of the 100 ABO-500 test objects had a near-copy (same product, other id; SigLIP photo similarity
>= 0.9) in the default estimator's training data. On the 18 without, the estimator scored 0.525 ALDE, the vision
model 0.488, C1 0.439. B32 retrains the estimator with every such near-copy removed, so all 100 (& all 500) objects
are unseen products, & scores again.

## 1. The clean bundle

Same recipe & seeds as the default bundle (`run_image2mass.main`, B20): ABO train & validation products outside
ABO-500 plus image2mass; image2mass photos >= 0.9 similar to a test photo of the other test sets already removed;
families by photo similarity >= 0.95; family-held-out split with seed 0; the same head, settings & seed (0); the
familiarity check built from the new bundle's own training photos. The only change: after the split, from all four
pools (ABO train, ABO validation, image2mass train, image2mass validation) remove every product that is
- a near-copy of **any of the 500** ABO-500 objects: cosine similarity of SigLIP 2 photo embeddings >= 0.9 (B31's
  rule, `LOOKALIKE = 0.9`) to any ABO-500 photo, or
- listed under exactly the same title as an ABO-500 product (ABO rows only; image2mass has no titles).

Removing after the split keeps the rest of the default split unchanged. The counts removed per pool & reason are
printed & saved (`data/b32/removed.json`). The bundle is saved to `checkpoints/b32_clean` (git-ignored; it is trained on
image2mass, so non-commercial research use only; never committed or uploaded).

## 2. Scoring

Objects, photos, sizes & truths exactly as B31 (`b31.items()`): all 500, scored on the 100 test split (headline) &
all 500. Every object is scored (no filtering by near-copy now: none remain by the rule).

**Version A, size given (B31's setup).** Estimator: the clean bundle's with-size head (`predict`, familiarity widening
kept); range exp(mu -/+ sigma). Vision model: B29's `DIRECT_PROMPT`, unchanged (same cached answers as B31, no new
calls). C1: `b30.combine`, geometric mean of the two, the estimator's range.

**Version B, size not given.** Estimator: the photo-only head (`predict(photo, None)`). Vision model
(`claude-haiku-5-5`, cached & ledgered) gets the photo alone & this prompt, written here before any call:

> Estimate the weight of the object in the photo.
> You are not told its size: judge the size from what you see (the object's usual proportions, & any visible scale cue such as a hand, text, or a familiar item).
> Reason about its parts & materials, whether it is hollow or solid, & roughly how much of its outline it fills.
> Do not try to look up a product: reason from what you see.
> Give your best estimate in kilograms, & a range low_kg to high_kg that you are about 68% sure (roughly two chances in three) contains the true weight.

with B29's `DIRECT_SCHEMA` (mass_kg, low_kg, high_kg, parts_and_materials) & B29's retry rule (max_tokens 600, then 3000 on
an unparsable answer). C1: the same `b30.combine` of the photo-only estimator & this answer.

Run once: cost check on 3 objects, then all 500 (budget at most $1; expected well under $0.40, since version A's calls are
cached). Prompts & code are not changed after any score is seen; only crash fixes, which will be stated.

## 3. Metrics & statistics

As B31: ALDE, ADE, APE, MnRE (NeRF2Physics' definitions, `metrics.py`), plus median |ln(p/t)| & share of truths inside
the stated range. The paired bootstrap for C1 vs estimator & C1 vs vision model: mean difference of per-object |ln(p/t)|
over objects where all three answered, percentile 95% interval, resampling objects, seed 0, 4000 draws (`b30.paired`).

## 4. Comparison with published rows

The table puts B31's published rows (NeRF2Physics, PUGS, VoMP, Gen2Physics, Image2mass; copied in
`docs/b31_rules.md`) next to ours. The verdict on comparability is written in RESULTS.md after the numbers, & covers: what
inputs they use (multi-view images vs one catalogue photo), whether size is given, & that our estimator is trained on
Amazon listings of the same catalogue as ABO-500 (products removed, but the same kind of listing & photo style).
