# Results

## A5: first full training run (2026-12-19)

**The editor learns the task, but a per-environment CMA-ES search is still about twice as accurate.** The editor cuts mean parameter error from 25.2% (always guessing the middle of the range) to 13.9%, & box-path error from 8.37 cm to 3.21 cm. It takes 2 ms per environment; CMA-ES takes about 1 s.

### Setup

| | |
|---|---|
| Code | commit `64adc75` |
| Data | 20,000 training pairs (19,000 train, 1,000 validation), seed 0, 3 random pushes each |
| Training | 30 epochs, default settings, one run with one seed |
| Test | 1,000 new environments from a separate random stream, same box & parameter ranges |
| Hardware | RTX 5060 Ti, Core i7-13700KF, Windows 11 |
| Versions | Python 3.12.11, torch 2.16.0+cu132, mujoco 4.2.0, numpy 2.5.5, cma 4.6.0 |
| Time | 15 s to generate data, 79 s to train |

```
uv run python -m datagen.generate --n 20000 --out data/train.npz
uv run python -m editor.train --data data/train.npz --epochs 30
uv run python -m eval.run_phase1
```

### Scoreboard

Parameter columns are mean absolute error as % of that parameter's range. Trajectory error is the distance between the re-simulated & the true box position, averaged over time. Time is for one environment at a time on CPU.

**Table A: cheap methods.** Parameter error on 1,000 environments, trajectory error on the first 200.

| method | friction | mass | com_x | com_y | mean | traj err (cm) | time / env |
|---|---|---|---|---|---|---|---|
| no edit (keep nominal) | 33.2 | 33.1 | 32.4 | 33.4 | 33.0 | 11.04 | 0 |
| mean prior (range center) | 25.8 | 25.3 | 24.8 | 24.7 | 25.2 | 8.37 | 0 |
| random guess | 34.7 | 33.1 | 33.0 | 33.0 | 33.5 | 10.82 | 0 |
| **editor (1 forward pass)** | 16.2 | 9.3 | 12.6 | 17.4 | 13.9 | 3.21 | 2 ms |

**Table B: every method on the same 30 environments.** A small sample, so small differences here mean little.

| method | friction | mass | com_x | com_y | mean | traj err (cm) | time / env |
|---|---|---|---|---|---|---|---|
| no edit (keep nominal) | 32.1 | 34.5 | 31.9 | 39.8 | 34.6 | 10.17 | 0 |
| mean prior (range center) | 28.3 | 22.2 | 24.9 | 27.0 | 25.6 | 6.92 | 0 |
| random guess | 29.8 | 30.3 | 35.5 | 31.7 | 31.8 | 8.50 | 0 |
| **editor (1 forward pass)** | 16.1 | 11.6 | 14.7 | 14.0 | 14.1 | 2.88 | 2 ms |
| CMA-ES per env (~304 sims) | 12.7 | 6.8 | 3.7 | 7.0 | 7.5 | 0.40 | 1.0 s |

### Is the editor's uncertainty honest?

Slightly overconfident. The truth should fall within 1 std about 68% of the time:

| friction | mass | com_x | com_y |
|---|---|---|---|
| 59% | 55% | 64% | 62% |

### Extra checks

These came from one-off scripts that are not in the repo.

- **Mild overfitting.** With the final weights, mean parameter error is 11.8% on 5,000 training pairs & 13.9% on the validation pairs (loss -1.51 vs -1.28). More data may help.
- **Friction stays hard even with more search.** Giving CMA-ES four times the budget (~1,208 sims, same 30 environments) only moves its mean friction error from 12.7% to 10.9%. The median drops from 8.5% to 4.6%, so a few hard environments dominate the mean.
- **Some pushes reveal little.** Over 1,800 random pushes, 6% moved the box less than 1 cm. Where sliding friction was above 8 N (heavy box, high friction), it was 18%.
- **The box sometimes tips.** In about 1.5% of 600 environments the box tilted more than 45 degrees. The observations record yaw but not tilt, so the editor can't see this happen.
- **Trajectory-error floor.** Re-simulating with the true parameters gives 0.007 cm on average (worst 0.39 cm) over 200 environments, because the saved inputs are rounded to float32. This is far below every error in the tables.

### Limits of this result

- **Sim-to-sim only.** The "real" system is the same simulator with different numbers, so a perfect match always exists. That favors CMA-ES, & says nothing yet about real objects.
- **Observations are noise-free.**
- **One shape.** Held-out shapes are A6.
- **Inertia is simplified.** It stays that of a uniform box when the center of mass shifts.
- **The nominal guess is uninformative.** Nominal & real parameters are drawn independently; in the full pipeline Part B would supply a better starting guess.

### What this suggests next

1. Start a search from the editor's guess, to see if it reaches CMA-ES accuracy with far fewer simulations. This is a cheap first test of the idea behind A10.
2. Add observation noise before drawing conclusions about editor vs search.
3. Choose more informative pushes (A8), mainly for friction.
4. Train on more pairs. At this speed, 100k pairs should take roughly 75 s to generate on CPU, so A7 (GPU generation) isn't needed for this scene.

## Part B

### B7: learned mass estimator on ABO (2026-12-19)

**A photo plus the measured size predicts mass to within a factor of about 1.5 on objects unlike anything in training, & within about 1.35 when a near-copy of the object is in the training data.** The second number is the one the standard benchmark split gives, & it flatters the model: half of the benchmark objects have a colour or size variant of themselves in the training set. With those variants removed the model is still clearly better than the no-image baselines, but its stated uncertainty becomes too narrow.

("Within a factor of F" is ALDE, the mean absolute log error, turned back into a ratio: F = e^ALDE. ALDE 0.30 is a factor of 1.35, 0.43 is 1.53, 0.55 is 1.73.)

#### Setup

| | |
|---|---|
| Code | commit `26db8eb` |
| Data | ABO listings (CC BY 4.0, credit Amazon.com). 31,993 usable products from the B1 loader |
| Target | effective density = weight / bounding-box volume, predicted as a bell curve over ln(density); mass = density x measured volume |
| Train / validation | 28,320 / 3,160 non-benchmark products, split by a hash of the item id (seed 0, 10% validation). 13 products with no retrievable photo left out |
| Test | the ABO-500 benchmark (500 objects, never trained on). Headline: its 100 "test" ids, the split NeRF2Physics reports |
| Image encoder | SigLIP 2 base, patch 16, 224 px (`google/siglip2-base-patch16-224`, Apache 2.0), frozen; one 768-number embedding per product from its main catalog photo (256 px copy) |
| Head | MLP, 2 hidden layers of 256, Gaussian negative log-likelihood, early stopping on validation. One fixed setting, no sweep. Each row is the average of 3 training runs (seeds 0, 1, 2) |
| Hardware | MacBook Pro M1 Pro. Embedding on the Apple GPU (MPS), head training on one CPU thread |
| Time | photos: 26 min to fetch 27,750 files (243 MB), 8.7 min to embed 31,980 products (65 images/s). Results run: 7.6 min for all 6 networks x 3 seeds |
| Versions | Python 3.12, torch 2.16.0, transformers 5.27.1, pillow 13.0.0, numpy 2.5.5 |

```
uv run python -m physest.datasets.abo_download        # listings metadata, 87.5 MB
uv run python -m physest.estimator.embed              # photos & embeddings, cached under data/abo/
uv run python -m physest.estimator.run                # Table 1
uv run python -m physest.estimator.run --drop-lookalikes 0.9   # Table 2
uv run python -m physest.estimator.run --drop-lookalikes 0.8   # Table 2
```

Metrics are the four NeRF2Physics & PUGS report, taken from the definitions in NeRF2Physics' `evaluation.py`. p is predicted mass, t is true mass. **ADE** = mean |p - t| in kg (dominated by the heaviest objects). **ALDE** = mean |ln p - ln t|. **APE** = mean |p - t| / t (dominated by overestimates of light objects). **MnRE** = mean of min(p/t, t/p), where 1.0 is perfect & higher is better. Lower is better for the other three. ALDE & MnRE treat "twice too heavy" & "twice too light" alike, so they are the ones to read first. Our best guess for mass is the median of the predicted distribution.

#### Table 1: standard split (ABO-500 test, 100 objects)

| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |
|---|---|---|---|---|---|---|
| global median density | 227.83 | 1.397 | 13.79 | 0.382 | 58% | 90% |
| per-type median density | 193.75 | 1.087 | 12.65 | 0.521 | 67% | 90% |
| MLP: dims | 8.97 | 0.724 | 1.12 | 0.569 | 66% | 88% |
| MLP: dims + type | 9.66 | 0.543 | 0.81 | 0.648 | 66% | 91% |
| MLP: image only, no sizes (predicts mass directly) | 3.84 | 0.422 | 0.52 | 0.707 | 65% | 89% |
| MLP: image -> density (size used only for volume) | 24.93 | 0.597 | 1.70 | 0.661 | 64% | 89% |
| MLP: image + dims | 3.06 | 0.312 | 0.37 | 0.761 | 67% | 88% |
| **MLP: image + dims + type** | 3.21 | 0.297 | 0.34 | 0.767 | 68% | 90% |
| *NeRF2Physics (published)* | 8.73 | 0.771 | 1.06 | 0.552 | n/a | n/a |
| *Image2mass (published, same table)* | 12.50 | 1.792 | 0.98 | 0.341 | n/a | n/a |

The same methods on all 500 ABO-500 objects, the set PUGS reports on:

| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |
|---|---|---|---|---|---|---|
| per-type median density | 106.28 | 1.154 | 8.75 | 0.514 | 64% | 91% |
| MLP: dims + type | 9.19 | 0.672 | 0.79 | 0.626 | 64% | 91% |
| MLP: image only, no sizes | 4.10 | 0.369 | 0.39 | 0.732 | 69% | 92% |
| **MLP: image + dims + type** | 3.30 | 0.369 | 0.36 | 0.775 | 70% | 92% |
| *PUGS (published)* | 9.46 | 0.661 | 0.77 | 0.576 | n/a | n/a |
| *NeRF2Physics as re-run by PUGS (published)* | 12.72 | 0.736 | 1.04 | 0.564 | n/a | n/a |

Published rows: NeRF2Physics, arXiv 2404.04242, Table 1; PUGS, arXiv 2502.12231, Table I.

**What the comparison to prior work does & does not show.** It is context, not a like-for-like win, for three reasons:

1. *They are zero-shot; we train on ABO.* NeRF2Physics & PUGS never see an ABO weight. Our models learn from 28k other ABO listings written by the same sellers in the same style, including near-copies of the test objects (next section).
2. *They measure size themselves; we are handed it.* Their object size comes from a 3D reconstruction of about 30 rendered views. Ours (every row except "image only, no sizes") reads the seller-entered dimensions from the same listing the true weight comes from.
3. *Different images.* They use multi-view renders of the 3D model; we use one catalog photo.

What it does show: for products of the kind ABO contains, a small trained model on a catalog photo & listed size is a far stronger prior than the per-type median, & in the same range as or better than published zero-shot methods on their own metrics. That is the setting Part B is in when search finds no match.

#### Table 2: with look-alikes of the benchmark removed from training

ABO lists the same product in other colours, sizes & marketplaces under different item ids, often with the same photo & weight. Excluding the 500 benchmark ids does not exclude those. Measured on photo embeddings: 60 of the 500 benchmark objects share their exact main photo with a training product, & 243 (50 of the 100 test objects) have a training product with cosine similarity of 0.95 or more, typically with an identical or near-identical weight. A model can score well on those by remembering.

For a stricter test, every training & validation product whose photo is at least X similar to any benchmark object's photo was removed before training. ABO-500 test, 100 objects:

| method | training data | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |
|---|---|---|---|---|---|---|---|
| per-type median density | all (28,320) | 193.75 | 1.087 | 12.65 | 0.521 | 67% | 90% |
| | similarity >= 0.9 removed (25,340) | 214.55 | 1.186 | 13.86 | 0.472 | 65% | 87% |
| | similarity >= 0.8 removed (19,998) | 299.99 | 1.394 | 17.73 | 0.407 | 58% | 80% |
| MLP: dims + type | all | 9.66 | 0.543 | 0.81 | 0.648 | 66% | 91% |
| | >= 0.9 removed | 7.53 | 0.622 | 0.72 | 0.616 | 61% | 92% |
| | >= 0.8 removed | 10.55 | 0.740 | 0.81 | 0.554 | 59% | 90% |
| MLP: image only, no sizes | all | 3.84 | 0.422 | 0.52 | 0.707 | 65% | 89% |
| | >= 0.9 removed | 6.68 | 0.597 | 0.64 | 0.614 | 48% | 77% |
| | >= 0.8 removed | 7.60 | 0.801 | 0.68 | 0.543 | 50% | 69% |
| **MLP: image + dims + type** | all | 3.21 | 0.297 | 0.34 | 0.767 | 68% | 90% |
| | >= 0.9 removed | 4.91 | 0.428 | 0.47 | 0.684 | 52% | 79% |
| | >= 0.8 removed | 6.82 | 0.548 | 0.56 | 0.621 | 41% | 67% |

On all 500 benchmark objects the full model's ALDE goes 0.369 -> 0.474 -> 0.610.

Reading it:

- **The honest number for a new, unfamiliar object is the 0.9 row, not the top row.** ALDE rises from 0.30 to 0.43 (a factor of 1.35 to 1.53). A household object Part B meets will not have a twin in ABO.
- **The 0.8 row is a stress test & is pessimistic.** It removes 29% of the training data, including whole product families the benchmark is drawn from, so the benchmark becomes unlike the training set.
- **The image is still worth having.** In every row the full model beats dims + type (0.43 vs 0.62 at 0.9; 0.55 vs 0.74 at 0.8).
- **The image-only model depends most on look-alikes.** It falls from 0.42 to 0.80, to about the level of the published zero-shot methods. Its strong showing in Table 1 is largely recognition of products it has seen.
- **Product type adds almost nothing once the image is there** (0.428 vs 0.436 at 0.9; the difference is within seed noise).

#### Is the uncertainty honest?

A well-calibrated model has the true mass inside its 68% band 68% of the time, & inside its 95% band 95% of the time.

- On the standard split it is close: 68% & 90% for the full model on the test split, 73% & 93% on validation.
- With look-alikes removed, the image models become **overconfident**: 52% & 79% at 0.9, 41% & 67% at 0.8. The model has learned how sure to be from data full of near-duplicates, & keeps that confidence on objects it has not seen the like of.
- The models without the image stay roughly calibrated (61% & 92% for dims + type at 0.9).

Until this is fixed, Part A should treat the mass std from the image model as too small for unfamiliar objects, by very roughly a factor of 1.5 (an estimate from the coverage numbers, not a fitted value).

#### What Part A receives

`physest.estimator.estimate.object_estimate` returns an `ObjectEstimate` covering all four parameters Part A corrects. For the test object with the median error (a chest of drawers, true weight 40.0 kg):

| parameter | value | source | how |
|---|---|---|---|
| mass | 32.7 ± 6.1 kg | `learned_estimator` | mean & std of the predicted lognormal (median 32.1 kg) |
| friction | 0.38 ± 0.076 | `material_table` | `physest.materials.friction_estimate("Wood")`, from the listing's material field |
| com_x | 0 ± 0.064 m | `default` | 14.4% of the 0.44 m length |
| com_y | 0 ± 0.120 m | `default` | 14.4% of the 0.83 m width |

Choices behind the defaults:

- **Center of mass:** no model & no data, so mean 0 (the geometric center) with std = 0.144 x the matching dimension. That is the std of a flat spread over ± a quarter of the object's size, which is exactly the range Part A's editor calibrates over. Length is taken as x & width as y.
- **Friction:** when the listing names exactly one material, the material table is asked for it; it returns a sourced value if it knows the material & its own labelled wide default (0.38 ± 0.22) if not. No material, or several, gives the wide default, because we can't tell which material touches the table. Only 36% of training rows have any material text, & many of those values ("Plastic", "Engineered Wood") are not in the table yet.
- **Mass** is reported as the lognormal's true mean & std, because the shared format stores a plain mean & std. For wide predictions the mean is noticeably above the median; the median is recorded in the note.

#### Caveats

- **Variant leakage** is the main one; see Table 2. It also affects our own validation split (variants of one product can fall on both sides), so validation numbers are optimistic & early stopping is tuned on partly-seen products.
- **Label noise.** Weights & dimensions are seller-entered. Round values are common (1.0 lb is the most frequent weight), item weight can't be told from packaged weight, & listed dimensions are sometimes the box or the unfolded product. Five of the 100 test objects fail basic sanity limits on their listed size; they are kept in the headline tables (a benchmark is scored on all of its objects) & they are why ADE & APE are so large for the median baselines & for "image -> density". On the 95 clean objects the full model scores ADE 2.84, ALDE 0.291.
- **Small test set.** 100 objects. Differences of a few hundredths in ALDE between neighbouring rows mean little; seed-to-seed spread of ALDE on the test split is 0.005 to 0.03.
- **Category skew.** ABO is Amazon's own brands: furniture, grocery, home goods. 235 of 493 product types have fewer than 10 examples. Nothing here says how the model does on tools, toys, electronics or anything else thin in ABO.
- **Catalog photos only.** Clean white-background product shots. Photos from a scan of a real room will look different, & the encoder was not tested on them.
- **Dimensions are trusted.** The model is given measured size, & mass scales with volume, so an error in the size passes straight into the mass.
- **Friction & center of mass are not learned.** ABO has no labels for either.
- **One encoder, one head setting, no sweep.** DINOv2 or a larger SigLIP may do better or worse; not tried.

#### What this suggests next

- Deduplicate product families before splitting (group by photo similarity or shared name), so validation & early stopping see genuinely new products. This should also repair most of the overconfidence.
- Re-check calibration on that split, & widen sigma after the fact if it is still too narrow.
- Test on objects outside ABO before trusting the numbers for real scenes.
