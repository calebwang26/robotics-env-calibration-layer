# B31 rules: our weight guessing next to published numbers on ABO-500

Written & committed BEFORE any paid call & before any prediction was looked at.
Code: `physest/estimator/b31.py` (reuses `b29.py` & `b30.py` unchanged). Results: the "B31" section at the end of
Part B in `RESULTS.md`.

## Objects

ABO-500 (NeRF2Physics, Zhai et al. CVPR 2024, arXiv 2404.04242): 500 Amazon products, split by the authors into
300 train / 100 validation / 100 test. The ids are in `physest/datasets/abo500_splits.json` (`load_abo500`).

- **Headline set: the 100 test objects.** Table 1 of NeRF2Physics reports exactly this split.
- **Second set: all 500.** PUGS, VoMP & Gen2Physics report numbers that (per PUGS) cover the full 500, so a second row is
  scored on all 500 for a like-for-like set size. Neither set is used to tune anything.
- All objects are scored, including the 16 whose listing fails our normal sanity limits (`NO_LIMITS`, as `load_sets` does
  for the benchmark); a "listing passes the limits" subset is also reported.

**Training exclusion (checked in code, & re-checked by the run).** `physest/estimator/data.py::load_sets` gives every
ABO-500 id (all 500, not only test) `abo500_split != ""`, & `training_rows` / `split_train_val` refuse them. The default
bundle (`checkpoints/physest_estimator_abo_image2mass`) was trained on ABO rows outside ABO-500 plus image2mass
(`run_image2mass.py`). The run prints: ABO-500 ids in the ABO train & validation pools (must be 0; if not, those objects
are dropped from scoring & reported). image2mass ids are not Amazon ids, so an id check is impossible there.

**Near-copies (reported, not removed).** B15 found that ABO lists variants of one product under different ids with the
same photo & weight, & the default bundle was trained with "standard" ABO protocol, i.e. variants of ABO-500 products
are in its training data. The checkpoint cannot be retrained here (long run), so instead the run reports, for each
object, the cosine similarity of its photo embedding to the nearest ABO train/validation photo & the nearest image2mass
photo, & scores the estimator, direct & C1 again on the objects with no photo at similarity >= 0.9 to either
(`LOOKALIKE = 0.9`, the repo's existing threshold). The headline number stays the all-objects one.

## Inputs to our methods

- **Photo: one per object, the listing's main product photo** (`main_image_id`, ABO's 256 px copy). It is a catalogue
  photo, the same image the estimator's embeddings use. No other view.
- **Size: the listing's own dimensions** (length, width, height in m; the weight we score against comes from the same
  listing). This is the "true dimensions" case: more help than a reconstruction gives.
- No title, category, material text or weight is shown to the vision model (B29's prompt, unchanged).

## Methods (B29 / B30 code, unchanged; no new prompts)

1. **Estimator alone:** `b29.estimator_answer` (default bundle, familiarity widening kept); range `exp(mu -/+ sigma)`.
2. **Vision model direct guess:** `b29.ask("direct", ...)` with `DIRECT_PROMPT` (`claude-haiku-5-5`, cached & ledgered).
3. **C1:** `b30.combine` (geometric mean of 1 & 2, the estimator's range).
Run through `b30.run` (with its output folder pointed at `data/b31/`), once, on all 500 objects. Cost check on 3 first;
the API budget for this item is at most $1 (expected under $0.30). Prompts & code are not changed after results are
seen; only crash fixes, which will be stated.

## Metrics (as the papers define them)

p = predicted mass, t = true mass in kg; natural log. NeRF2Physics Sec. 4.2 defines (it writes "ln"):
ADE = |t - p| (kg), ALDE = |ln t - ln p|, APE = |t - p| / t, MnRE = min(t/p, p/t). Each is averaged over objects (the
table's per-method number). PUGS (arXiv 2502.12231, Table I) names the same four metrics without formulas; we assume it
uses NeRF2Physics' evaluation code. `physest/estimator/metrics.py` already implements these; I use it unchanged.
Added by us (not in the papers): median |ln(p/t)| & the share of truths inside the method's stated ~68% range.
An object a method has no answer for is left out of that method's row (n shown).

## Published numbers (copied from the papers' tables; fetched 2026-12-20)

| Method | split in that table | ADE | ALDE | APE | MnRE | source table |
|---|---|---|---|---|---|---|
| Image2mass | test, 100 | 12.496 | 1.792 | 0.976 | 0.341 | NeRF2Physics (2404.04242) Table 1 |
| NeRF2Physics | test, 100 | 8.730 | 0.771 | 1.061 | 0.552 | NeRF2Physics Table 1 |
| NeRF2Physics (re-run) | 500, as PUGS reports | 12.725 | 0.736 | 1.040 | 0.564 | PUGS (2502.12231) Table I; same row in Gen2Physics Table 1 |
| PUGS | 500, as PUGS reports | 9.461 | 0.661 | 0.767 | 0.576 | PUGS Table I |
| VoMP | not stated | 8.433 | 0.631 | 0.887 | 0.576 | Gen2Physics (2608.23869) Table 1, "baselines reported from [PUGS, VoMP]" |
| Gen2Physics | not stated | 8.447 | 0.651 | 1.170 | 0.600 | Gen2Physics Table 1 |

(Phys4DGen is also in Gen2Physics' table: 9.961 / 0.664 / 0.825 / 0.566.)

**Their inputs, as far as the papers say:**
- NeRF2Physics: 30 posed multi-view images per object; a NeRF (Nerfacto) reconstruction. Metric scale/dimensions are
  not listed as an input (poses are normalised per scene); how absolute scale is recovered is not stated in the text read.
- PUGS: calibrated multi-view images; 3D Gaussian Splatting reconstruction; one random view goes to a VLM, whose predicted
  volume corrects the Gaussian volume. Whether scale/dimensions are given is not stated (the VLM may supply the scale).
- VoMP (arXiv 2510.22975): predicts volumetric property fields on 3D objects; input details & its own table were
  NOT read (numbers are taken from Gen2Physics' table only).
- Gen2Physics: works on generated 3D meshes with multi-view material decomposition; the text read gives no input
  details for the baselines, & the split & object count behind its table are not stated.
These are what the papers' text said to a summariser; unverified beyond that. Comparability is therefore stated loosely.
