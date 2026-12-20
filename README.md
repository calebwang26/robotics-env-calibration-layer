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

For objects from 0.05 to 10 kg, generate with `--setup wide` (log-scale mass, pushes scaled to the object's weight); `--setup wide_friction` also widens friction to 0.1 to 1.2; `--setup part_b` trains for the guesses Part B actually makes. `RESULTS.md` compares the setups; `eval.run_wide_mass` & `eval.run_wide_friction` reproduce it.

## Contributing

Open a pull request against `main`. Direct pushes to `main` are blocked; PRs are reviewed & merged by the coordinating agent. In the PR description say what changed, what you tested & on which commit.
