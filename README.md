# robotics-env-calibration-layer

Build simulated training environments whose physics match the real objects they copy.

A simulator needs numbers for every object: its mass, its friction with the table, where its center of mass is. Writing those numbers into MuJoCo is easy; they are plain values you can overwrite at any time. The hard part is knowing **what to set them to**. If they are wrong, the simulated object moves differently from the real one, & a robot trained in that simulator learns the wrong thing.

This project finds the numbers in two ways, then combines them:

- **Part A, calibration by pushing:** poke the object, watch how it moves, & correct the simulator until it moves the same way.
- **Part B, looking up & predicting physics:** identify the object, look up its specs, & predict whatever can't be found.

Part B gives the starting guess. Part A corrects it. **Part C** joins the two & measures whether robots trained in the result do better.

Status of every item, & who owns it, is in `TRACKER.md`.

## Part A: calibration by pushing

### The idea

You find hidden physics the way you would with your hands:

- **Hard to get moving** → it's heavy.
- **Stops quickly after you let go** → high friction.
- **Spins when pushed off-center** → how it spins shows where the weight sits inside.

The procedure:

1. Push the real object a few times & record how it moves.
2. Do the exact same pushes on the simulated object.
3. Compare the two recordings. If they differ, the simulator's numbers are wrong.
4. Work out which numbers to change, & by how much, so they match.

Step 4 is the hard one. It is done by the **editor**: a neural network that looks at the two recordings & outputs a correction, for example "raise mass by 0.3 kg, lower friction by 0.1", along with how sure it is.

### How the editor learns

It needs thousands of examples where the right answer is known. Real objects can't supply those, so we make them inside the simulator:

1. Make a simulated box with numbers we pick. This is the "pretend real" box.
2. Make a second box with different numbers. This is the "simulator's guess".
3. Push both the same way & record both.
4. The right correction is known, because we chose both sets of numbers.

Each such example is a **paired trajectory**. The editor trains on tens of thousands of them.

### Components

Code: `envs/`, `datagen/`, `editor/`, `baselines/`, `eval/`, & later `refine/`. A GPU matters for the large runs (A5, A7, A10); the rest can be built on a laptop. Size: S is about a day, M several days, L a week or more.

| # | Component | What it is | Needs | Size |
|---|---|---|---|---|
| A1 | Push scene | Box, table & pusher in MuJoCo with hidden friction, mass & center of mass | | S |
| A2 | Data generator | Runs the same pushes in a nominal & a "pretend real" sim, saves both | A1 | S |
| A3 | Editor model | Transformer that predicts the parameter edit, plus its training loop | A2 | M |
| A4 | Baselines & scoreboard | Simpler methods (CMA-ES search, mean prior, random guess) & the comparison table, so we know the editor is actually good | A1 | S |
| A5 | First real training run | Train on the full dataset, write the results into `RESULTS.md` | A3, A4 | S |
| A6 | More shapes | Cylinder & L-shape, then test on shapes the editor never practiced on | A1 | M |
| A7 | GPU data generation | Move generation to MuJoCo Warp to reach 100k+ pairs | A2 | M |
| A8 | Active probing | Choose pushes that reveal the most, compare with random pushes | A5 | M |
| A9 | Differentiable scene | Port the scene to MJX (the JAX version of MuJoCo) | A1 | M |
| A10 | Gradient refinement | Start from the editor's quick guess & fine-tune it with a slower, more precise method | A9, A5 | L |
| A11 | Refinement comparison | Editor alone vs refinement alone vs both, on accuracy & time | A10 | S |

## Part B: looking up & predicting physics

### The pipeline, for one object

0. **Cut the object out of the scan.** Out: photos from several angles, plus its measured size (width, depth, height, volume).
1. **Describe it.** A vision-language model looks at the photos & writes the category, brand, any printed text or model number, & material.
2. **Search for it.** Reverse image search with the photos, & text search with the description. Out: candidate product pages.
3. **Check the match.** Compare the listing's photos & listed dimensions to ours. Dimensions are the strongest check. Out: exact match, near match, or no match.
4. **Pull the specs.** Read the product page or manual & extract weight, materials, capacity & joint details, each with its source link. Item weight must be told apart from shipping weight. Every query & result is saved to disk.
5. **Turn the verdict into a starting estimate.** Exact match: a tight estimate. Near match: the similar products become reference points for step 6. No match: step 6 works alone.
6. **Predict what search couldn't find.** A small trained model takes the photos, size, material & reference points & predicts mass; friction comes from a material table.
7. **Hand off.** Every parameter leaves as "best guess ± uncertainty" & goes to Part A for correction.
8. **Learn from confident matches.** Each exact match is a free training example for step 6, so it improves as more scenes are processed.

### Two different kinds of thing

- **Search (steps 1 to 5) is not a trained model.** It is a pipeline built from an existing vision-language model plus search tools.
- **Prediction (step 6) is a small model we train.** It sits on a pretrained image encoder that we leave frozen. Because mass = volume × density & the scan already gives volume, it only has to predict effective density: how heavy the object is for its size.

### Components

Code: `physest/` (not created yet). Mostly runs on a laptop; needs an API key (in a git-ignored `.env` file) & a kitchen scale.

| # | Component | What it is | Needs | Size |
|---|---|---|---|---|
| B1 | Object dataset | About 50 household objects: weigh each, photograph from several angles, measure dimensions | | M |
| B2 | Object describer | Model looks at photos, writes category, brand, printed text, material | B1 | S |
| B3 | Search with cache | Web & reverse-image search; every query & result saved to disk | B2 | M |
| B4 | Match checker | Compares listing photos & dimensions to ours; says exact, near or no match | B3 | M |
| B5 | Spec extractor | Reads the product page, pulls weight, materials & capacity with a source link | B4 | M |
| B6 | Estimate builder | Turns a match into "best guess ± uncertainty"; includes material tables for friction & density | B5 | S |
| B7 | Learned estimator | Frozen image encoder plus a small trained head that predicts density | Training data | L |
| B8 | Anchoring | Feeds near-match products into the estimator as reference points | B4, B7 | M |
| B9 | Evaluation | Four setups (model guess only, estimator only, search only, both); mass error by category | B1, B6, B8 | M |
| B10 | Self-learning loop | Confident matches become training examples; plot error vs scenes processed | B9 | M |
| B11 | Joints from manuals | Extract hinge & slide types & limits for furniture from product pages & assembly manuals | B3, B5 | L |

### Reverse image search (optional, off by default)

**What it is.** The text search needs words, & an object with no brand or logo has none that single it out: on the held-out test it never found the right page for any of the 6 unbranded objects. This step starts from the photo. It sends it to Google Cloud Vision's "web detection", gets back web pages that show the same picture, & adds them to the candidate pages. Every later step (read, extract, match, photo check) treats them like any other page. Code: `physest/search/reverse_image.py`; the docs it was built from are linked at the top of that file.

**The key.** In a Google Cloud project with billing on, enable the Cloud Vision API, create an API key restricted to that API, & put it in the git-ignored `.env` as `GOOGLE_CLOUD_VISION_API_KEY=...`. Then:

```
uv run --env-file .env python -m physest.search.pipeline --image mug.jpg --dims 0.08 0.08 0.10 --reverse-image
```

Without the key the run stops with a message before spending anything. [Google's price](https://cloud.google.com/vision/pricing) is $3.50 per 1,000 photos, with the first 1,000 units each month free. Answers are cached by photo, & the spend goes to `google_usage.jsonl` in the cache folder, apart from the Anthropic ledger.

**Privacy.** Turning it on sends the photo to Google, including anything in the background. Location, time, camera name & other notes stored in the file are removed first. [Google says](https://docs.cloud.google.com/vision/docs/data-usage) such images are processed in memory, not saved to disk & not used for training, while some metadata about the request is logged for a while. Don't use it on photos showing people or private places.

**Tested live once, 2026-12-20: no clear gain,** so it stays off. On 10 unbranded objects it found the right page for 1 more than text search alone (6 against 5), that one from a catalogue photo, & added no mass (`RESULTS.md`, B28). Two limits to expect. A product's own catalogue photo is already on the web, so finding it is much easier than finding a phone photo of the same object, & a good score on catalogue photos says little about real use. For a phone photo, Google may return only similar-looking pictures, which come without a page to read & are ignored.

**Scoring protocol** (written 2026-12-20, before any live call; `heldout4` is now used up, so a new test needs a new list). The 6 unbranded held-out objects have been seen, so they may be used to check that the step runs, reported as "seen", but not to score it. The score comes from a fresh list, run once:

1. *Choose the list first.* Write 10 products into `physest/search/smoke_pipeline.py` as set `heldout4`, each with its `must` / `must_not` same-product rule, & merge it before any of them is run or looked up by image.
2. *Which products.* No brand, logo or readable text in the photo. The item's own weight (not a shipping weight) is published, & at least one other site shows the same product, checked by hand with text search only. Ten different kinds of object, at most 2 from one shop, none from East Fork, Yamazaki or Uline. Write the ten kinds down first, then take the first product in each shop's listing that qualifies, so nobody picks the easy ones.
3. *Which photos.* At least 5 of the 10 use an ordinary photo of that product taken by somebody else (a review, a second-hand listing, Wikimedia Commons), with no people in it; the rest use the catalogue photo. If 5 can't be found, say so next to the score.
4. *Block* the site the weight came from & the site the photo came from, as for the earlier 6.
5. *Run twice on the same cache folder:* first without `--reverse-image`, then with it, each with its own `--trace-dir`. Nothing is changed in between or after. A failed request may be repeated; a bad result may not.
6. *Report,* for both runs & separately for ordinary & catalogue photos: how often the right page was among the candidates (the main score), how often it was chosen, & how many masses were given, within 30% & off by more than 2x.
7. *Decide by this rule.* Propose turning it on by default only if it finds the right page for at least 3 more of the 10 than text search alone, at least 1 of them from an ordinary photo, & adds more masses within 30% than masses off by more than 2x. Ten objects is a small test: below that, report it as "no clear gain".

## Part C: joining the two & showing the payoff

| # | Component | What it is | Needs | Size |
|---|---|---|---|---|
| C1 | Shared estimate format | One agreed file format for "parameter, best guess, uncertainty, source" that every part reads & writes. Do this first | | S |
| C2 | Scene builder | Turns a list of object estimates into a MuJoCo scene | C1, A1 | M |
| C3 | Payoff experiment | Same scene with three sets of masses; train a policy on each & compare success | C2, B9 | L |
| C4 | Real-robot check | Optional | C3 | L |
| C5 | Scan intake | Cut objects out of a 3D scan & measure them | | L |

Parts A & B don't depend on each other until Part C, so two people can work on them in parallel without touching the same files.

## Setup

```
uv sync
```

## Running Part A so far

```
uv run python -m datagen.generate --n 20000 --out data/train.npz   # paired trajectories
uv run python -m editor.train --data data/train.npz --epochs 30    # train the editor
uv run python -m eval.run_phase1                                   # editor vs baselines table
```

For objects from 0.05 to 10 kg, generate with `--setup wide` (log-scale mass, pushes scaled to the object's weight); `--setup wide_friction` also widens friction to 0.1 to 1.2; `--setup part_b` trains for the guesses Part B actually makes; `--setup part_b_close` also mixes in close pairs, so self-correction works (see RESULTS.md); `--setup shapes` practices on boxes & cylinders of many sizes, & `--setup shapes_wrong` also gives the simulator a mistaken shape in half the pairs, which makes the editor robust to one (A6). `RESULTS.md` compares the setups; `eval.run_wide_mass`, `eval.run_wide_friction` & `eval.run_shapes` reproduce it. For C6's pushing world, `eval.run_c6_editor` trains an editor with C6's own scene & test pushes (`payoff/editor.py`); a C6 row picks it with `Row(..., editor=path)`.

## Using the editor in the whole pipeline

The editor that C6's pushing task uses is trained in C6's own pushing world (`payoff/editor.py`). It isn't committed; train it once (~45 min on a GPU), then add it to the whole-pipeline experiment next to CMA-ES:

```
uv run python -m eval.run_c6_editor                                          # train & compare with CMA-ES
uv run python -m payoff.real_objects --editor checkpoints/c6_editor_300k.pt  # Part B -> editor -> pushing task
```

The second command needs Part B's estimate files (`payoff.real_objects --replay`, from the search cache). In your own code, `payoff.editor.EditorCalibrator(sim, load_editor(path))` turns an estimate & recorded test pushes into a calibrated estimate, like `payoff.calibrate.CmaCalibrator`.

## Contributing

Open a pull request against `main`. Direct pushes to `main` are blocked; PRs are reviewed & merged by the coordinating agent. In the PR description say what changed, what you tested & on which commit. GitHub Actions runs the tests on every PR, on Linux & Windows (`.github/workflows/tests.yml`).
