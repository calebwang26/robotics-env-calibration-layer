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

### B9, part 1: the material table's friction against measured friction (2026-12-19)

**The material table does not beat "always answer the wide default", & its uncertainties are too narrow.** On the 26 IDPP pairs it could be asked about, its mean absolute error is 0.191 against the default's 0.173, & the measured value falls inside its ±1 std for 6 of 26 (23%; a calibrated estimate gives about 68%) & inside ±2 std for 17 of 26 (65%; about 95%). The default's own ±1 & ±2 std cover 73% & 100%. Both run high on IDPP: its measured coefficients (median 0.18) sit well below handbook values.

There is real signal underneath that average. Where the table has a kinetic row for the material (tier 2), it beats the default (0.137 vs 0.153, relative error 55% vs 83%). The loss comes from one entry: cardboard has only static rows, mostly against rubber, & answers 0.515 for kinetic questions whose measured answers are 0.11 to 0.29.

Code: `eval/answer_keys/` (`friction.py`, `friction_mapping.csv`). Reproduce with `uv run python -m eval.answer_keys.friction`. No API calls. Run on main commit `8f6897d` plus this branch.

#### Setup

- **Answer keys** (details & sources in `docs/answer_keys.md`):
  - IDPP real friction split: 28 object-surface pairs, kinetic, spring dynamometer. The main test.
  - NeRF2Physics: 6 surfaces, kinetic, against a felt pad.
  - SMDRA: 8 materials (mean of 68 layouts each). Whether static or kinetic, & what the probe is made of, could not be verified, so absolute numbers are weak evidence; only the ranking is safe.
- **Mapping.** `friction_mapping.csv` says which table entry each dataset name stands for, with a reason per row. It was written from the papers' words & photos before scoring. A name is left unmapped when the source does not say what it is made of ("plastic disk", "metal pencil box", the thin white "tablecloth") or the table has no such entry (brick, carpet, concrete, sand, grass, felt, painted metal). 14 of 27 names are mapped.
- **The question asked.** `friction_lookup(object material, against=surface material, state=...)` in the state the dataset measured: kinetic for IDPP & NeRF2Physics, "combined" (state unknown) for SMDRA. If the object is unmapped, the surface's material is asked about instead. If neither is mapped, the case is counted & not scored.
- **Baseline.** The table's own default for that state (kinetic 0.38 ± 0.224), which ignores the material. Shown on the same cases the table answered, & on all cases.
- "Inside 1 std" means |estimate − measured| ≤ the estimate's std.

#### Scoreboard

| dataset | mapped | estimator | mean abs error | mean rel error | bias | inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|---|
| IDPP (kinetic) | 26 of 28 | material table | 0.191 | 103% | +0.149 | 6/26 (23%) | 17/26 (65%) |
| | | default, same 26 | 0.173 | 104% | +0.160 | 19/26 (73%) | 26/26 (100%) |
| | | default, all 28 | 0.178 | 109% | +0.166 | 20/28 (71%) | 28/28 (100%) |
| NeRF2Physics (kinetic) | 2 of 6 | material table | 0.315 | 51% | −0.117 | 0/2 | 1/2 |
| | | default, same 2 | 0.282 | 33% | −0.259 | 1/2 | 1/2 |
| | | default, all 6 | 0.206 | 39% | −0.115 | 4/6 | 5/6 |
| SMDRA (state unknown) | 4 of 8 | material table | 0.222 | 85% | +0.222 | 0/4 | 4/4 |
| | | default, same 4 | 0.153 | 69% | +0.125 | 4/4 | 4/4 |
| | | default, all 8 | 0.221 | 184% | +0.206 | 6/8 | 8/8 |
| IDPP & NeRF2Physics pooled | 28 of 34 | material table | 0.200 | 99% | +0.130 | 6/28 (21%) | 18/28 (64%) |
| | | default, same 28 | 0.181 | 99% | +0.130 | 20/28 (71%) | 27/28 (96%) |

With 26 cases the shares are rough: 6 of 26 is compatible with a true rate anywhere from 11% to 42%, & 17 of 26 with 46% to 81% (95% Wilson intervals). Both ranges are clearly below 68% & 95%. NeRF2Physics (2 scored) & SMDRA (4 scored) are too small to conclude anything alone; they agree in direction.

For scale: IDPP's 28 measured values run from 0.105 to 0.544 with mean 0.214. An estimator that always said 0.214 would have a mean absolute error of 0.071. Neither the table nor its default is near that, because both are centred on handbook values around 0.4.

#### IDPP by lookup tier, grade & material asked about

Each row compares the table with the default on the same cases.

| group | n | table: mean abs error | default: mean abs error | table: mean rel error | default: mean rel error | table inside 1 / 2 std |
|---|---|---|---|---|---|---|
| tier 2 (kinetic rows for this material) | 16 | 0.137 | 0.153 | 55% | 83% | 5 / 13 |
| tier 3 (no kinetic row; static & kinetic combined) | 10 | 0.278 | 0.206 | 179% | 138% | 1 / 4 |
| grade A (2 or more independent sources) | 14 | 0.239 | 0.162 | 143% | 96% | 2 / 7 |
| grade C (one source) | 12 | 0.136 | 0.187 | 56% | 113% | 4 / 10 |
| asked about ABS | 6 | 0.098 | 0.212 | 31% | 133% | 3 / 5 |
| asked about paper | 2 | 0.049 | 0.229 | 38% | 162% | 1 / 2 |
| asked about wood | 6 | 0.110 | 0.110 | 48% | 48% | 2 / 5 |
| asked about fabric | 4 | 0.236 | 0.128 | 103% | 58% | 0 / 3 |
| asked about cardboard | 8 | 0.335 | 0.200 | 214% | 131% | 0 / 2 |
| everything except cardboard | 18 | 0.127 | 0.161 | 54% | 91% | 6 / 15 |

No lookup reached tier 1 (an exact pair row), tier 4 or tier 5: the table has no row for any of these pairs, so every answer is "this material against anything".

- **Tier matters, in the expected direction.** Kinetic rows for the material beat the default; a combined range standing in for a missing kinetic row loses to it.
- **Grade does not track accuracy here; it runs backwards.** Grade A answers are worse than grade C ones. Grade counts independent sources, & the grade A answers are cardboard (three static rows from two sources) & wood (many rows, wide range). The grade C answers are single rows that happen to be relevant (stainless steel on ABS). The std multiplier that widens grade C & leaves grade A alone therefore widens the wrong ones on this data.
- **Which side is asked about barely changes the total.** Asking about the surface first (`--subject surface`) gives 0.195 mean absolute error, 5 of 26 inside 1 std & 16 of 26 inside 2 std.

#### Every case

IDPP, as asked (object first):

| object on surface | measured | table asked for | tier | grade | table says | error | stds off |
|---|---|---|---|---|---|---|---|
| disk on gray-towel | 0.333 | fabric | 2 | C | 0.487 ± 0.146 | +0.154 | 1.1 |
| disk on kitchen-paper | 0.181 | paper | 3 | C | 0.200 ± 0.060 | +0.019 | 0.3 |
| disk on plastic-paperboard | 0.143 | cardboard | 3 | A | 0.515 ± 0.145 | +0.372 | 2.6 |
| disk on red-towel | 0.250 | fabric | 2 | C | 0.487 ± 0.146 | +0.237 | 1.6 |
| disk on table | 0.236 | wood | 2 | A | 0.380 ± 0.076 | +0.144 | 1.9 |
| disk on table-cloth | 0.167 | (unmapped) | - | - | - | - | - |
| lego on gray-towel | 0.544 | abs against fabric | 2 | C | 0.140 ± 0.042 | −0.404 | 9.6 |
| lego on kitchen-paper | 0.128 | abs against paper | 2 | C | 0.140 ± 0.042 | +0.012 | 0.3 |
| lego on plastic-paperboard | 0.107 | abs against cardboard | 2 | C | 0.140 ± 0.042 | +0.033 | 0.8 |
| lego on red-towel | 0.192 | abs against fabric | 2 | C | 0.140 ± 0.042 | −0.052 | 1.2 |
| lego on table | 0.208 | abs against wood | 2 | C | 0.140 ± 0.042 | −0.068 | 1.6 |
| lego on table-cloth | 0.160 | abs | 2 | C | 0.140 ± 0.042 | −0.020 | 0.5 |
| paper-box on gray-towel | 0.293 | cardboard against fabric | 3 | A | 0.515 ± 0.145 | +0.222 | 1.5 |
| paper-box on kitchen-paper | 0.147 | cardboard against paper | 3 | A | 0.515 ± 0.145 | +0.368 | 2.5 |
| paper-box on plastic-paperboard | 0.176 | cardboard against cardboard | 3 | A | 0.515 ± 0.145 | +0.339 | 2.3 |
| paper-box on red-towel | 0.187 | cardboard against fabric | 3 | A | 0.515 ± 0.145 | +0.328 | 2.3 |
| paper-box on table | 0.240 | cardboard against wood | 3 | A | 0.515 ± 0.145 | +0.275 | 1.9 |
| paper-box on table-cloth | 0.147 | cardboard | 3 | A | 0.515 ± 0.145 | +0.368 | 2.5 |
| pencil-box on gray-towel | 0.242 | fabric | 2 | C | 0.487 ± 0.146 | +0.245 | 1.7 |
| pencil-box on kitchen-paper | 0.121 | paper | 3 | C | 0.200 ± 0.060 | +0.079 | 1.3 |
| pencil-box on plastic-paperboard | 0.105 | cardboard | 3 | A | 0.515 ± 0.145 | +0.410 | 2.8 |
| pencil-box on red-towel | 0.182 | fabric | 2 | C | 0.487 ± 0.146 | +0.305 | 2.1 |
| pencil-box on table | 0.182 | wood | 2 | A | 0.380 ± 0.076 | +0.198 | 2.6 |
| pencil-box on table-cloth | 0.121 | (unmapped) | - | - | - | - | - |
| wooden-box on kitchen-paper | 0.308 | wood against paper | 2 | A | 0.380 ± 0.076 | +0.072 | 0.9 |
| wooden-box on plastic-paperboard | 0.289 | wood against cardboard | 2 | A | 0.380 ± 0.076 | +0.091 | 1.2 |
| wooden-box on table | 0.385 | wood against wood | 2 | A | 0.380 ± 0.076 | −0.005 | 0.1 |
| wooden-box on table-cloth | 0.231 | wood | 2 | A | 0.380 ± 0.076 | +0.149 | 2.0 |

NeRF2Physics & SMDRA:

| dataset | object on surface | measured | table asked for | tier | grade | table says | error | stds off |
|---|---|---|---|---|---|---|---|---|
| NeRF2Physics | felt pad on gray_mat | 0.920 | fabric | 2 | C | 0.487 ± 0.146 | −0.433 | 3.0 |
| NeRF2Physics | felt pad on cardboard | 0.357 | corrugated_cardboard | 2 | C | 0.555 ± 0.166 | +0.198 | 1.2 |
| NeRF2Physics | felt pad on drawer, brick, carpet, table | 0.262, 0.540, 0.643, 0.249 | (unmapped) | - | - | - | - | - |
| SMDRA | probe on cardboard | 0.263 | cardboard | 3 | A | 0.515 ± 0.145 | +0.252 | 1.7 |
| SMDRA | probe on rubber | 0.467 | rubber | 3 | A | 0.725 ± 0.222 | +0.258 | 1.2 |
| SMDRA | probe on stainless steel | 0.178 | stainless_steel | 3 | A | 0.380 ± 0.133 | +0.202 | 1.5 |
| SMDRA | probe on wood | 0.233 | wood | 3 | A | 0.410 ± 0.107 | +0.177 | 1.7 |
| SMDRA | probe on carpet, concrete, grass, sand | 0.166, 0.116, 0.148, 0.057 | (unmapped) | - | - | - | - | - |

SMDRA's ranking is reproduced: measured & table both order the four mapped materials stainless steel, wood, cardboard, rubber (Spearman +1.00, on four points). Asking SMDRA for kinetic instead of combined gives 0.186 mean absolute error (default 0.138) & 1 of 4 inside 1 std.

#### Worst misses & the rows behind them

- **Cardboard, 8 IDPP cases & 1 SMDRA case, +0.22 to +0.41.** Every one is answered 0.515 ± 0.145 from the same three rows, all **static**: rubber on cardboard 0.5 to 0.8 (Engineering ToolBox); linerboard on a rubber contact pad 0.29 to 0.78 (Kim et al. 2019); paperboard on paperboard 0.23 to 0.29 (Kim et al. 2019). Two of the three are against rubber. The table has no kinetic cardboard row, so a kinetic question gets the combined range (tier 3). The one row that resembles the test (paperboard on paperboard, 0.23 to 0.29) is close to the measured 0.176 for the paper box on the card surface. The worst single case is the pencil box on that surface: measured 0.105, table 0.515, 2.8 std.
- **LEGO on the gray towel, −0.404, 9.6 std.** Measured 0.544; the table says 0.140 ± 0.042 from its single ABS row, stainless steel on ABS, kinetic, 0.13 to 0.15 (Yu et al. 2016). That row is right for ABS on hard, smooth surfaces (LEGO on kitchen paper 0.128, on the card 0.107) & wrong on a textured towel that the brick's studs & edges dig into. The surface was known (`against fabric`), but with no ABS-fabric row the table fell back to "ABS against anything" & kept a std of 0.042. One row, one counter-surface, narrow std: the 20% floor on std is far too small to cover an unseen counter-surface.
- **Felt pad on the gray drying mat (NeRF2Physics), −0.433, 3.0 std.** Measured 0.920; the table says 0.487 ± 0.146 from four kinetic rows of Zhang et al. 2016 (cotton 0.445 to 0.456, linen 0.435 to 0.51, velvet 0.532 to 0.601, waterproof fabric 0.374 to 0.414), whose counter-surface is not stated. Felt on a microfibre pile is textile gripping textile; no row covers it.
- **Towels under hard objects (IDPP), +0.15 to +0.31.** The same four fabric rows answer 0.487 for a plastic case or metal tin on a towel, where 0.18 to 0.33 was measured.
- **Pencil box on the wooden table, +0.198, 2.6 std.** Measured 0.182; wood's kinetic range is 0.24 to 0.52 from 8 rows (oak on oak 0.32 & 0.48, cast iron on oak 0.49, leather on oak 0.52, stainless steel on plywood 0.24 to 0.28, PVC on wood 0.296, the Wood Handbook's 0.3 to 0.5, a wood panel 0.287 to 0.374). The lowest rows are the relevant ones (a smooth hard object on wood); the midpoint is pulled up by wood-on-wood & leather.

#### Are the uncertainties honest?

No. They are too narrow by roughly a factor of two on this data: half of the IDPP cases are more than 1.7 std from the measured value, & it takes about 2.1 std to cover 68% of them & 2.8 std to cover all but the LEGO-on-towel case. Three things in how the std is built cause it:

1. **The std describes the spread of the published rows, not the distance from those rows to the question.** A material with one row gets the 20% floor (ABS: ± 0.042) however different the asked-about counter-surface is.
2. **A tier 3 answer is not widened.** Using static rows for a kinetic question is a known mismatch (the note says so) but the std is the same as if the rows matched.
3. **The grade multiplier follows source count, which did not follow accuracy here.**

The default's std (0.224 kinetic) is honest on this data: 73% & 100%.

#### Limits

- **One real test set.** IDPP is 5 objects on 6 surfaces from one lab; half its surfaces are towels & paper, which a robot's table rarely is. The 28 pairs share objects & surfaces, so they are far from 28 independent tests: cardboard alone is 8 of the 26.
- **The mapping is judgement.** Three rows carry most of the weight & can be argued with: kitchen paper as "paper", the white card surface as "cardboard" (the label file calls it "plastic-paperboard"), towels as generic "fabric". Each is recorded with its reason. Dropping a mapping changes the counts, not the direction: without any cardboard-asked case the table beats the default (0.127 vs 0.161) but is still inside 1 std for only 6 of 18.
- **Light objects.** The table's sources mostly load surfaces far more heavily than a staple box does; friction coefficients at very light loads on soft surfaces need not match.
- **SMDRA's absolute values rest on an unknown probe**, & NeRF2Physics has two scored points.
- **IDPP gives one coefficient per pair** with no repeat count or error bar, so the answer key's own noise is unknown.
- Nothing was tuned on these numbers. If the table is changed in response, these datasets stop being a clean test of it.

#### What this suggests next

1. Add kinetic rows for cardboard & paperboard against hard surfaces, or until then answer tier 3 kinetic questions for it with a wider std. This one entry is the difference between losing to the default & beating it.
2. Widen the std when the answer does not match the question: no row for the asked counter-surface (the tier 2 fallback from a known `against`), & tier 3. A factor near 2 is what this data supports; it should be set on data other than IDPP if any can be found.
3. Stop tying the std multiplier to grade alone, or show on more data that it helps.
4. Look at whether the default's centre is too high for light household objects. Handbook values come from heavy, clean, hard-on-hard tests; IDPP & SMDRA both sit below them (default bias +0.17 & +0.21). NeRF2Physics, felt on mostly rough surfaces, sits above (−0.12), so this is not settled.
5. Add entries for carpet, brick, concrete, felt & painted metal. 10 of the 42 measured values could not be scored; 7 of those only because the table has no entry for the material (carpet twice, brick, concrete, grass, sand, painted metal). The other 3 are things whose material the source does not state.

### B16: fixing the friction table without fitting it to the answers (2026-12-19)

**The uncertainties are now honest. The best guesses are better on IDPP & not better anywhere else.** After the changes the measured value falls inside the table's ±1 std in 25 of 37 scored cases (68%) & inside ±2 std in 36 of 37 (97%); before it was 6 of 32 (19%) & 22 of 32 (69%). On IDPP the table now beats the wide default on error (0.143 against 0.173). On the two datasets that played no part in choosing the rules it does not: on the 6 cases scored both before & after, its error is unchanged at 0.253 against the default's 0.196, & on all 11 it now answers there it is 0.263 against 0.211.

So the table is now a fair statement of what handbooks know, including how little that is. It is not yet a better guesser than "0.38 ± 0.22" except where it knows something about the counter-surface.

Code: `physest/materials/` (rules in `table.py`, the self-test in `selfcheck.py`), `eval/answer_keys/friction_b16.py` (this comparison). Reproduce with `uv run python -m physest.materials.selfcheck` & `uv run python -m eval.answer_keys.friction_b16`. No API calls. `eval/answer_keys/friction.py` & the scoring code are unchanged.

#### The trap, & how this was run

42 measured values is tiny. A table adjusted until it fits them would prove nothing & would spoil the only test there is. So:

1. **No answer-key value went into the table.** Every constant in the new rules is measured from the table's own published rows.
2. **The rules were written down before any of them was scored**, & are copied below as written. The comparison script was then run once. No rule, row or mapping was changed after seeing its output.
3. **The choice of rules is still contaminated**, because they answer the B9 report above, which is mostly about IDPP. NeRF2Physics & SMDRA are the cleaner test, so they are shown on their own. They are 6 & 8 values.

The rules as registered (2026-12-19, before scoring):

- **R1 State conversion.** A kinetic question answered from static rows multiplies them by K, the median kinetic/static ratio over the table's pairs that publish both. The reverse divides by K. A row that does not give its state could be either, so for a kinetic question it spans low × K to high. The ratio's own scatter is added in quadrature to the relative std. The note says the answer was converted.
- **R2 Floor on std from row disagreement.** Let d be the 68th percentile of |ln(row 1 / row 2)| over two dry rows of the same material & state against different counter-surfaces. Answering from n different counter-surfaces gets a relative std of at least (d/√2) × √(1 + 1/n). The same measurement on rows of the same pair gives the floor for an exact-pair answer.
- **R3 Kind of counter-surface.** Each material is hard, fibrous, rubbery, foam or rough mineral. When the counter-surface is known but has no exact row: use the material's rows against the same kind if any; otherwise all its rows, with the floor measured on rows against different kinds (never less than the any-surface floor). When it is unknown: all rows.
- **R4 Grades.** Drop the A/B/C std multipliers for friction if a leave-one-source-out test inside the table shows single-source answers are not under-covered once R2 is in place. Family-derived answers replace their ×2 with the measured disagreement between family members.
- **R5 New surfaces** only from sources opened & re-checked; outdoor rows already in the file are promoted to entries (concrete, brick).
- **R6 Load.** No numeric correction unless a source gives one.
- Not changed: the midpoint as best guess, the wide default, density.

Two things in the code go beyond that text, both written before scoring: an exact pair that exists only in the other state is converted & offered alongside the material's own rows, & **when two kinds of evidence are on offer the one with the smaller floor is used**.

What the table measured about itself (current rows):

| quantity | value | measured on |
|---|---|---|
| K, kinetic / static | 0.78 | 33 pairs that publish both |
| scatter of that ratio | 21% | the same |
| d, two rows for the same pair | 0.35 kinetic, 0.29 static | 23 & 28 row pairs |
| d, same material, counter-surfaces of one kind | 0.57, 0.54 | 143 & 231 |
| d, same material, counter-surfaces of different kinds | 0.87, 0.50 | 33 & 174 |
| d, same material, any counter-surfaces | 0.58, 0.52 | 176 & 405 |

A d of 0.58 says two published kinetic values for one material on two surfaces typically differ by a factor of e^0.58 = 1.8. The old floor of 20% assumed 1.2.

R4's test, inside the table: hide one source, answer from the rest, count how often the hidden rows fall inside the std (98 hidden rows).

| std rule | all | answers resting on 1 source (C) | on 2 or more (A, B) |
|---|---|---|---|
| old: 20% floor, grade multiplier | 52% / 80% | 58% / 86% | 41% / 66% |
| new floor, old grade multiplier | 85% / 95% | 91% / 97% | 72% / 91% |
| new floor, no multiplier (shipped) | 78% / 92% | 80% / 92% | 72% / 91% |

(inside 1 std / inside 2 std; a calibrated std gives 68% / 95%.) Single-source answers are not under-covered without the multiplier, so it was dropped. This test is not independent of how the floor was built (same rows), so it shows the rule is consistent with itself, not that it is right.

R5: entries added for carpet, terry cloth, concrete, brick & painted metal (17 new pair rows, 16 of them from 6 new sources, & 4 old rows promoted; `physest/materials/README.md` lists them). **Sand, grass & felt were left out**: no source measured the thing itself. `friction_mapping.csv` changed in 5 rows, each because the entry it needed now exists: NeRF2Physics drawer → painted metal, brick → brick, carpet → carpet; SMDRA carpet → carpet, concrete → concrete. The towels stay mapped to generic fabric: nothing says they are terry cloth.

R6: nothing applied. The two sources that varied a light load report no trend (brick on mortar, 6 to 38 N: "no clear dependence between the kinetic coefficient of friction and the normal force").

#### Before & after

"Before" is rebuilt by the script (old rules, B16's rows & mapping taken back out) & reproduces the B9 scoreboard exactly.

| dataset | | scored | mean abs error | mean rel error | inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|
| IDPP | table before | 26 of 28 | 0.191 | 103% | 6/26 (23%) | 17/26 (65%) |
| | **table after** | 26 of 28 | **0.143** | 71% | 19/26 (73%) | 25/26 (96%) |
| | default, same 26 | | 0.173 | 104% | 19/26 (73%) | 26/26 (100%) |
| NeRF2Physics | table before | 2 of 6 | 0.315 | 51% | 0/2 | 1/2 |
| | **table after** | 5 of 6 | **0.163** | 30% | 4/5 | 5/5 |
| | default, same 5 | | 0.221 | 36% | 3/5 | 4/5 |
| SMDRA | table before | 4 of 8 | 0.222 | 85% | 0/4 | 4/4 |
| | **table after** | 6 of 8 | **0.347** | 201% | 2/6 | 6/6 |
| | default, same 6 | | 0.202 | 119% | 5/6 | 6/6 |
| all three | table before | 32 of 42 | 0.203 | 97% | 6/32 (19%) | 22/32 (69%) |
| | **table after** | 37 of 42 | **0.179** | 86% | 25/37 (68%) | 36/37 (97%) |
| | default, same 37 | | 0.184 | 97% | 27/37 (73%) | 36/37 (97%) |

Bias after (table − measured): IDPP +0.085 (default +0.160), NeRF2Physics −0.049 (−0.164), SMDRA +0.347 (+0.188). The table reads high in 27 of 37 cases.

With counts this small the shares are loose: 25 of 37 is compatible with a true rate from 51% to 80%, & 36 of 37 with 86% to 100% (95% Wilson intervals). Both now contain the calibrated values; before, neither did.

#### Leave one dataset out

The rules were written in answer to IDPP. This is how they do where they were not aimed.

| judged on | rows | scored | table: mean abs error | default, same cases | table inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|
| NeRF2Physics + SMDRA | before | 6 of 14 | 0.253 | 0.196 | 0/6 | 5/6 |
| | new rules, old rows & mapping (R1 to R4) | 6 of 14 | 0.253 | 0.196 | 4/6 | 6/6 |
| | after (adds R5's entries) | 11 of 14 | 0.263 | 0.211 | 6/11 | 11/11 |
| IDPP | before | 26 of 28 | 0.191 | 0.173 | 6/26 | 17/26 |
| | new rules, old rows & mapping | 26 of 28 | 0.143 | 0.173 | 20/26 | 25/26 |
| | after | 26 of 28 | 0.143 | 0.173 | 19/26 | 25/26 |

Read plainly:

- **The std fix carries over.** On the held-out cases coverage goes from 0 of 6 to 4 of 6 inside 1 std with no change to any mean. The floor's size comes from the table's own rows, so this is the one result here that is not at risk of being fitted.
- **The gain in the best guess does not carry over.** Not one of the 6 held-out means moved. R1 & R3 only act when a kinetic question meets static-only rows or a known counter-surface; the held-out sets have a felt pad & an unknown probe as the object, so every held-out case is "counter-surface unknown". The held-out sets cannot confirm or refute R1 & R3: they do not exercise them.
- **The new entries are a mixed bag.** NeRF2Physics' three new cases land close (brick 0.515 against 0.540 measured, carpet 0.570 against 0.643, painted metal 0.350 against 0.262). SMDRA's two are the worst misses in the whole comparison (carpet 0.790 against 0.166, concrete 0.685 against 0.116), though both stay inside 2 std. SMDRA's probe & friction state are unknown, so its absolute values were already called weak evidence in B9; but the honest reading is that shoe-on-carpet & steel-on-mortar numbers do not describe whatever SMDRA's probe did.

#### Each rule's effect

All three datasets pooled. "Old + rule" adds one rule to the old table; "shipped − rule" takes one away from the new one.

| variant | scored | mean abs error | inside 1 std | inside 2 std |
|---|---|---|---|---|
| before | 32 | 0.203 | 6/32 (19%) | 22/32 (69%) |
| old + R1 (state conversion) | 32 | 0.172 | 8/32 (25%) | 24/32 (75%) |
| old + R2 (measured floor) | 32 | 0.203 | 21/32 (66%) | 31/32 (97%) |
| old + R2 & R3 (floor & surface kinds) | 32 | 0.182 | 25/32 (78%) | 32/32 (100%) |
| old + R4 (no grade multiplier) | 32 | 0.203 | 5/32 (16%) | 19/32 (59%) |
| old rules, R5's new entries | 37 | 0.215 | 8/37 (22%) | 25/37 (68%) |
| shipped − R1 | 37 | 0.197 | 26/37 (70%) | 36/37 (97%) |
| shipped − R2 | 37 | 0.179 | 6/37 (16%) | 23/37 (62%) |
| shipped − R3 | 37 | 0.186 | 24/37 (65%) | 36/37 (97%) |
| shipped + old grade multiplier (R4 undone) | 37 | 0.179 | 26/37 (70%) | 36/37 (97%) |
| **shipped** | 37 | 0.179 | 25/37 (68%) | 36/37 (97%) |

- **R2 does nearly all the work on honesty** (19% → 66% inside 1 std alone) & changes no mean.
- **R1 does most of the work on error**, all of it on IDPP's cardboard & paper cases (0.191 → 0.153 there alone).
- **R3 helps a little on both**, again only on IDPP.
- **R4 makes no measurable difference** once R2 is in (one case out of 37). It was dropped because it was an unsupported knob, not because dropping it scores better.
- **R5 alone would have made things look worse** (0.215): the new entries add cases the table is poor at.

#### By tier, grade & kind of match (shipped table, 37 cases)

| group | n | table: mean abs error | default: mean abs error | table inside 1 std | inside 2 std |
|---|---|---|---|---|---|
| tier 1, exact pair | 4 | 0.112 | 0.110 | 3/4 | 4/4 |
| tier 2, rows in the asked state | 18 | 0.165 | 0.185 | 14/18 | 17/18 |
| tier 3, rows of another state | 15 | 0.213 | 0.203 | 8/15 | 15/15 |
| grade A | 13 | 0.268 | 0.204 | 4/13 | 13/13 |
| grade C | 24 | 0.130 | 0.174 | 21/24 | 23/24 |
| match: exact pair | 4 | 0.112 | 0.110 | 3/4 | 4/4 |
| match: same kind of counter-surface | 5 | 0.088 | 0.151 | 5/5 | 5/5 |
| match: different kind (std widened) | 4 | 0.125 | 0.219 | 3/4 | 3/4 |
| match: counter-surface unknown | 24 | 0.217 | 0.198 | 14/24 | 24/24 |
| converted from another state | 13 | 0.120 | 0.175 | 9/13 | 13/13 |
| rows already in the asked state | 24 | 0.210 | 0.189 | 16/24 | 23/24 |

Tier 1 was reached for the first time (4 cases, all converted static pairs); it ties the default. **Grade A is still worse than grade C**, & now also under-covered at 1 std (4 of 13): the entries with several sources are also the ones whose rows span the most test set-ups, many of them heavy or rubber-soled. Nothing in this pass addresses that. All 13 "exact pair, same kind or different kind" cases are IDPP.

The one case still outside 2 std is LEGO on the gray towel (0.140 ± 0.122 against 0.544, 3.3 std; it was 9.6). The table's only ABS row is on stainless steel; the widened std says "this row is about another kind of surface" but not by enough for a plastic brick on towel pile.

Every case before & after is printed by the script.

#### Verdict

- **Does it beat the default now?** On IDPP, yes (0.143 against 0.173), & that is where the rules were aimed, so it is the weakest evidence available. On the held-out datasets, no (0.263 against 0.211). Pooled it is a tie (0.179 against 0.184). The claim that survives is narrower: **when the table knows the counter-surface, or at least its kind, it beat the default (13 cases: 0.107 against 0.159); when it does not, it lost (24 cases: 0.217 against 0.198)**. The first group is all IDPP.
- **Are the uncertainties honest?** Yes, to the resolution 37 cases allow: 68% & 97%, against 19% & 69%, & the improvement holds on the held-out cases. Honest here means wide: a typical answer is now ± 45 to 60% of its mean, about the default's own width.
- **So what should the table do?** Where the counter-surface is unknown, its answer is no better than the default & should be treated as the default by whatever reads it: same width, no evidence of a better centre. This pass does not make the lookup return the default in that case, because choosing that cut after seeing these scores would be exactly the fitting this pass set out to avoid. It is the recommended next step, to be registered & then judged on data not used here. Until then Part A should lean on the std, which can now be trusted, & not on the mean.
- **What "I don't know" looks like now:** sand, grass & felt return the labelled default; a material with one row against the wrong kind of surface returns that row ± 87%.

#### Limits

- The same 42 values have now been looked at twice. They are no longer a clean test of anything decided from this section on.
- IDPP is one lab, 5 objects on 6 surfaces; 8 of its 26 scored cases are one cardboard box. R1's whole gain rests on cardboard & paper.
- The surface kinds (R3) are a judgement. Their effect was measured on 9 IDPP cases.
- K = 0.78 is a median over handbook pairs that are mostly metals & woods. Whether it holds for cardboard or towels was not tested independently.
- The new carpet & concrete rows come from shoes at body weight & steel plates under hundreds of kN. They are real measurements of the wrong regime, & SMDRA suggests as much.
- Three of the new sources' numbers were read from page images of tables (carpet, terry cloth), & one carpet row is second-hand. The carpet paper's body text is Japanese & was not read: its table labels one slider "PVC" & that slider is recorded as unknown.
- SMDRA's default changed slightly (0.221 → 0.232 over all 8) because the default for an unknown state is built from every row in the table & the table grew.

#### What this suggests next

1. Register, then test on new data: "counter-surface unknown → return the default". If more measured pairs can be found (a second lab's object-on-surface table), that is worth more than any further rule.
2. The centre is the open problem, not the width. Handbook values are high for light household objects on both IDPP & SMDRA. A correction for that would have to come from a source or from held-out measurements, not from these.
3. Kinetic rows for cardboard, paper & plastics against wood & fabric would replace conversions with data.
