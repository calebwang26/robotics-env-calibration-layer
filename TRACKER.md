# Tracker

The only list of work for this repo. If it isn't here, it isn't planned. Kept up to date by the coordinating ("master") agent: updated when a PR opens, merges or is sent back.

Status values: `todo`, `in progress`, `in review`, `done`, `blocked`, `not planned` (in the long-term vision, no work scheduled).

## People & areas

| Who | Area |
|---|---|
| calebwang26 (owner) | project direction, approvals; Part B: looking up & predicting physics |
| Titanicspike | Part A: calibration by pushing |
| coding agent (Caleb's Claude Code) | builds Part B items for Caleb; sends every change as a PR |
| master agent (Caleb's Claude Code chat) | review, merging, conflicts, this tracker |

Item numbers match the component tables in `README.md`, which explain what each one is.

## Part A: calibration by pushing

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| A1 | Push scene | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A2 | Data generator | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A3 | Editor model & training loop (code only; not yet fully trained) | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A4 | Baselines & scoreboard | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A5 | First real training run, results in `RESULTS.md`: editor 13.9% mean parameter error vs 25.2% for the mean prior; CMA-ES 7.5% on 30 envs | done | Titanicspike | [#4](https://github.com/calebwang26/robotics-env-calibration-layer/pull/4) |
| A6 | More shapes & held-out shape test | todo | Titanicspike |  |
| A7 | GPU data generation (MuJoCo Warp). Not needed for this scene: 20k pairs take 15 s on CPU | not planned | Titanicspike | |
| A8 | Active probing | todo | Titanicspike |  |
| A9 | Differentiable scene (MJX) | todo | Titanicspike |  |
| A10 | Gradient refinement | todo | Titanicspike |  |
| A11 | Refinement comparison | todo | Titanicspike |  |
| A13 | Wider editor range: mass 0.05 to 10 kg & friction 0.1 to 1.2 via shared setups (default unchanged). Median mass error 4 to 6% across the range with 100k pairs. Weak above friction 1.0 | done | Titanicspike | [#22](https://github.com/calebwang26/robotics-env-calibration-layer/pull/22) |
| A12 | Test the editor on real pushing datasets. Blocked: MIT Push links are dead & Omnipush was lost by its authors in 2021 (see `docs/answer_keys.md`) | blocked, no data | Titanicspike | |

## Part B: looking up & predicting physics

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| B1 | Data: ABO listings loader. 31,493 usable training products (weight & all three dimensions), ABO-500 benchmark objects excluded. No hand-weighed objects (owner's decision) | done | coding agent | [#5](https://github.com/calebwang26/robotics-env-calibration-layer/pull/5) |
| B2 | Object describer (reads brand & product text off photos) | done | coding agent 3 | [#7](https://github.com/calebwang26/robotics-env-calibration-layer/pull/7) |
| B3 | Web search with on-disk cache & a usage ledger; about 3 cents per object. No reverse image search | done | coding agent 3 | [#7](https://github.com/calebwang26/robotics-env-calibration-layer/pull/7) |
| B4 | Match checker (dimension & brand agreement; exact, near or none). Thresholds are uncalibrated first guesses | done | coding agent 4 | [#8](https://github.com/calebwang26/robotics-env-calibration-layer/pull/8) |
| B5 | Spec extractor: a value is kept only if its quote is on the page; item & shipping weight kept apart. Correct on 12 of 12 live pages in a sanity check | done | coding agent 4 | [#8](https://github.com/calebwang26/robotics-env-calibration-layer/pull/8) |
| B6 | Material table, context-aware: answers by material, counter-surface & static or kinetic, with a confidence grade & sources on every answer; family-derived ranges for unsourced materials. 199 pair rows from 40+ sources. Search-side estimate builder done in #8 | done | coding agents 2 & 4 | [#6](https://github.com/calebwang26/robotics-env-calibration-layer/pull/6), [#9](https://github.com/calebwang26/robotics-env-calibration-layer/pull/9) |
| B7 | Learned mass estimator (frozen SigLIP 2 image encoder + small head, trained on 28k ABO listings). ABO-500 test: ALDE 0.297 on the standard split, 0.428 with training look-alikes removed. Also writes friction & center-of-mass fields | done (first version) | coding agent 1 | [#14](https://github.com/calebwang26/robotics-env-calibration-layer/pull/14) |
| B8 | Anchoring | todo | calebwang26 (with coding agent) | |
| B9 | Evaluation against answer keys. Friction table scored on measured values (see B16). Search chain on 18 weighed YCB products: a mass for 11, only 5 within 30% of measured, 5 off by more than 2x, 0 "exact" | done (first round) | coding agent 5 | [#16](https://github.com/calebwang26/robotics-env-calibration-layer/pull/16), [#26](https://github.com/calebwang26/robotics-env-calibration-layer/pull/26) |
| B10 | Self-learning loop | todo | calebwang26 (with coding agent) | |
| B11 | Joints from manuals, first slice: joint type & count from product pages with checked quotes (matched ArtVIP on 5 of 5 products); opening limits only when the maker states them (2 of 12 joints). No measured answer key exists | done (first slice) | coding agent 3 | [#11](https://github.com/calebwang26/robotics-env-calibration-layer/pull/11) |
| B12 | Answer-key datasets verified & loaders built: friction (IDPP 28 pairs, NeRF2Physics 6, SMDRA 8 materials), mass (Physics 101, VisPhysQuant, YCB), center of mass (XDen-1K, derived not measured). See `docs/answer_keys.md` | done | coding agent 5 | [#13](https://github.com/calebwang26/robotics-env-calibration-layer/pull/13) |
| B13 | Search layer joined end to end (photo to estimate, with friction from the material table). On 12 branded products: a mass for 12 of 12, published weight within 1 std for 9 & within 2 std for 12. Not a held-out score | done | coding agent 4 | [#12](https://github.com/calebwang26/robotics-env-calibration-layer/pull/12) |
| B14 | Search chain hardened & scored on 20 new held-out products with rules frozen: branded 13 of 14 gave a mass, 12 inside 1 std, 5 of 5 "exact" verdicts correct; unbranded 0 of 6, the right page never among the candidates | done | coding agent 4 | [#15](https://github.com/calebwang26/robotics-env-calibration-layer/pull/15), [#23](https://github.com/calebwang26/robotics-env-calibration-layer/pull/23) |
| B15 | Estimator, second version: family split, calibrated uncertainty (68% band now holds 73 to 74% on unfamiliar ABO products), saved head & `predict()` for one object. Honest ABO error unchanged (ALDE about 0.44). Outside ABO it fails: worse than a constant guess on Physics 101 & VisPhysQuant. Material-from-photo head: 63.5% top-1, not wired in | done | coding agent 1 | [#17](https://github.com/calebwang26/robotics-env-calibration-layer/pull/17), [#18](https://github.com/calebwang26/robotics-env-calibration-layer/pull/18) |
| B17 | Estimator transfer. Diagnosis: outside ABO the model does not tell density apart & a photo alone carries no size. Fix: `predict` now declines (wide labelled prior) when a photo is unlike its training data, so coverage outside ABO is roughly honest (about 80% / 93%); accuracy there is NOT fixed & needs different training data | done | coding agent 1 | [#21](https://github.com/calebwang26/robotics-env-calibration-layer/pull/21), [#27](https://github.com/calebwang26/robotics-env-calibration-layer/pull/27) |
| B18 | Training-data survey done (report kept locally in `_sourcing/mass_training_datasets.md`). No large open set has scale-weighed bare objects; catalogue data shares ABO's boxed-goods density. Best bare-object set: HILO (253 objects, CC BY 4.0, density like Physics 101); about 390 rigid objects poolable. Large & cleaned for the task: image2mass & EMMa (both now obtained via forms) | done | research agent | |
| B19 | Search chain: fix what the held-out run exposed (size-scaling sanity, second-reading guard, variant weights, data sanity check) & fall back to the learned estimator when search finds no mass | in progress | coding agent 4 | |
| B20 | image2mass (obtained by the owner via its form; non-commercial research terms; 149,914 records): safe loader, what its weights & sizes really are, then train & test whether it fixes the estimator's failure on small everyday objects | in progress | coding agent 1 | |
| B21 | EMMa (access obtained by the owner; 2.88M listings with mass & 182 material types): metadata only (6.8 GB), what it contains, material label coverage, overlap, & which images would be worth fetching | in progress | coding agent 5 | |
| B22 | Stiffness & hardness in the material table (Young's modulus, Shore hardness), scored once against NeRF2Physics' 31 measured hardness values | in progress | coding agent 2 | |
| B23 | Rotational inertia & a shape-based center of mass computed from the scan's real shape plus the predicted mass | in progress | coding agent 6 | |
| B24 | Recognise what the object is sitting on (table or floor material) & pass it to the friction table; own package `physest/surface/`; scored on the surfaces recorded in the friction answer keys | in progress | coding agent 7 | |
| B25 | Bounciness (restitution): sourced pair table, a verified mapping to MuJoCo contact settings, scored on held-out measured values if any exist | in progress | coding agent 8 | |
| B26 | Containers & load limits: empty mass, capacity, contents, fill level & packaging allowance (gross vs net weight), plus rated loads from spec pages; own package `physest/containers/` | in progress | coding agent 9 | |
| B16 | Friction table fix pass. Uncertainty now honest (truth inside 1 std 68%, 2 std 97% over 37 measured values, up from 23% & 65% on IDPP). Best guess beats the default only when the counter-surface is known (0.107 vs 0.159); with it unknown the table is no better than the default | done | coding agent 2 | [#25](https://github.com/calebwang26/robotics-env-calibration-layer/pull/25) |

## Part C: joining the two & showing the payoff

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| C1 | Shared estimate format. Now version 2: optional note per value & a `similar_material` source; version 1 files still load | done | coding agents | [#3](https://github.com/calebwang26/robotics-env-calibration-layer/pull/3), [#10](https://github.com/calebwang26/robotics-env-calibration-layer/pull/10) |
| C2 | Scene builder: object estimates to a MuJoCo scene (boxes on a table), built from means, from draws of each estimate's uncertainty, or from injected values; overlap check, floor, center-of-mass default | done | coding agent 6 | [#19](https://github.com/calebwang26/robotics-env-calibration-layer/pull/19), [#20](https://github.com/calebwang26/robotics-env-calibration-layer/pull/20), [#24](https://github.com/calebwang26/robotics-env-calibration-layer/pull/24) |
| C3 | Payoff experiment, first slice (planning, no policy training; simulated "real"): mean error 1.3 cm with true parameters, 11.7 cm with the best estimate level, 22.2 cm at predictor level, 30.9 cm with defaults. Mass error hurts most; a centred-mass assumption alone costs about 10 cm | done (first slice) | coding agent 6 | [#28](https://github.com/calebwang26/robotics-env-calibration-layer/pull/28) |
| C4 | Real-robot check (optional) | not planned | unassigned | |
| C5 | Scan intake | not planned | unassigned | |

## Setup & tooling

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| S1 | CUDA build of PyTorch on Windows | done | Titanicspike | [#2](https://github.com/calebwang26/robotics-env-calibration-layer/pull/2) |

## Follow-ups noticed in review (Part A, for Titanicspike)

Reported by the coding agent while reading the code; not yet verified by the master agent. None blocks anything.

- Data generator draws the nominal & real parameters independently, so the nominal guess carries no information about the real value. In the real pipeline Part B supplies a prior; worth deciding whether training data should reflect that.
- The pusher start position isn't saved in the dataset; eval rebuilds it from float32 observations, which puts a small floor (reported mean 0.005 cm) under every trajectory-error number.
- `editor/train.py`: printed `train_nll` is the last batch only; checkpoints store bare weights with no model config or parameter ranges; no `--seed` flag.
- `datagen/generate.py` has no `--split` or `--workers` flags.
- Scene simplifications to state in `RESULTS.md`: inertia stays that of a uniform box when the center of mass shifts; observations are noise-free.
- A8 needs a model change first: the editor is fixed at 3 pushes.

## Follow-ups noticed in review (Part B)

- ABO weights are seller-entered & noisy (1.0 lb is the most common value); item weight can't be told apart from packaged weight in the metadata.
- Only 29.3% of ABO listings have all three dimensions, which is what limits the usable set.
- Colour & size variants of the ABO-500 benchmark objects have different ids & remain in training.
- The ABO download function has no automated test.
- `.gitignore`'s `data/` rule also hides any folder named `data` inside packages; the loader lives in `physest/datasets/` for that reason.
- Category skew: 493 product types, 235 with fewer than 10 rows; grocery alone is 10.1%.

- Material table: most friction rows come from one compiled handbook site, not primary measurements; static & kinetic values are merged, so some ranges are very wide (cast iron 0.15 to 1.1).
- Material table: no sourced friction for bamboo, MDF, particleboard, hardboard, cork, polypropylene, polycarbonate, silicone & three foams; several means sit at or below Part A's trained friction floor of 0.2 (ABS 0.14).

- Search smoke test (5 ABO products, Amazon blocked): brand & label text were read correctly on 3; the 2 with no visible brand got only look-alike results; none of the 5 yielded an independent page stating the weight.
- ABO is mostly Amazon's own brands (AmazonBasics, Stone & Beam, Rivet, 365), so it is a poor test set for search: with Amazon blocked there is often no other page. A mirror site (desertcart) leaked the Amazon listing past the block.
- Search: model-written snippets are hints only; fetched page text is capped at about 5,000 tokens, so specs low on a page can be cut; some sites refuse fetches.

- Extractor & matcher: no rule yet for product variants or with/without-battery weights (the same page gave 476 g & 557 g on different runs); "exact" needs both sets of dimensions; all match thresholds & uncertainty values are first guesses that need calibrating against truth.

- Material table after the wider search: 32 of 50 default friction answers still rest on a single evidence group (grade C); cork & the soft foams still fall back to the default; seven materials have no kinetic row. Grade-to-uncertainty multipliers are a judgement, not calibrated.
- Most published friction measurements use loads far above a tabletop object, & real measurements for wood on steel (0.10 to 0.30) sit below the handbook range (0.2 to 0.6). Table values need scoring against the measured answer keys (B9).

- Joints: no public dataset gives measured joint limits, friction or damping for named furniture. Real-IKEA has no public release; ArtVIP's 37 IKEA assets are usable for type, count & axis only (its limits are round defaults, & its licence is unclear, so nothing from it is committed).
- Joints: documentation stated a range for only 2 of 12 joints; axis direction is always inferred from the part name; position of the axis on the object is unknown. Possible next steps: look up the hinge's own page for a door's angle; restrict sources to the maker's domain; fix the hinge 2-pack count.

- Search chain weak points (from the 12-product run): the describer misreads size, revision or model from a photo (3 of 12) & nothing downstream corrects it; an "exact" verdict can be confidently wrong (Raspberry Pi B+ for B, 21% off with a 10% std); resellers disagree with makers & the maker's page gets no preference; many maker pages refuse fetches; no size means "near" at best.
- Search chain: center of mass is a placeholder until the estimator lands; `ProductSpecs` should gain `item_weight_options` & `item_weight_spread` (currently in `other`); friction takes the first material the table knows (e.g. "copper" for a circuit board); the density cross-check only catches gross errors.
- Search chain not yet tested on: real phone photos or scans, objects with no logo, blocked domains on a live run, independently measured weights.

- Answer keys: measured friction totals only 28 + 6 + 8 values across three datasets. Center of mass has no measured key at all; XDen-1K's is derived from X-ray reconstruction & 54 of 882 objects fail a consistency check. IPE-Real is unreleased (recheck later). VisPhysQuant images (13 GB) & XDen-1K meshes (14.5 GB) not downloaded.

- Estimator: the standard ABO-500 split leaks (50 of 100 test objects have a near-duplicate photo in training). Quote 0.428 ALDE, not 0.297, for unfamiliar objects. Its 68% band holds only 52% of truths once look-alikes are removed, so the std is overconfident. Comparison with NeRF2Physics & PUGS is not like-for-like (they are zero-shot; ours trains on ABO & reads seller dimensions). No object outside ABO tried yet.

- Friction table vs measured truth (B9 part 1): mean abs error 0.191 vs 0.173 for the default on IDPP; truth inside 1 std only 23% of the time. Causes: cardboard has only static rows against rubber (8 of 26 cases); grade A answers were worse than grade C; nothing reached an exact-pair lookup; 7 measured surfaces have no table entry (carpet, brick, concrete, grass, sand, painted metal). Needs a fix pass (B16).

- Estimator outside ABO (B15): photo-only predictions are about 12x too heavy on Physics 101 & 5x on VisPhysQuant; with size, 2.6x too heavy. Likely causes, untested: ABO objects weigh kilograms & these weigh grams; the object is a small part of an uncropped scene. The saved heads are trained on the standard set, so never re-score them on ABO-500 as clean. 780 placeholder-photo listings are still in the training data. The search chain does not yet call `physest.estimator.predict.predict` as its fallback.

- Scene builder: boxes only; no overlap check when placing objects; no floor under the table; a missing com_x/com_y raises instead of defaulting; with both center-of-mass offsets the small turn after a push sometimes has the opposite sign (unexplained); tipping thresholds not verified; pushes are a force at the box center, so C3 needs its own pusher or robot.

- Search chain (held-out): near-match scaling trusted a nonsense listed size (Leatherman Skeletool 12 g vs 142 g with a narrow std); the second reading miscorrected two sizes; only 5 of 13 masses came from the maker's site; 8 of 13 are "near" with 30 to 100% std. Unbranded objects need a search that starts from the image (reverse image search): re-ranking would have had nothing right to re-rank.
- `tests/test_abo.py::test_read_listings_and_csv_round_trip` fails on Windows (splits paths on "/"). `ruff` reports one F811 in `tests/test_estimator_external.py`.
- Part A wide range (A13): the stand-in nominal guesses are within a factor of 1.6 & equally reliable everywhere, better than Part B's real estimates; rerun with realistic guess errors. Editor checkpoints from before PR #22 no longer load.

- Friction table after B16: registered but NOT applied rule, to be judged on fresh measured pairs only: "counter-surface unknown -> return the wide default". The 42 measured friction values have now been looked at twice & are no longer a clean test. Friction stds roughly doubled; nothing downstream (search chain, payoff experiment) has been re-run with them. `eval/answer_keys/README.md` & `docs/answer_keys.md` still list carpet, brick & concrete as unmapped. Grade A still worse than grade C.

- Search chain on YCB (measured weights): net weight in a title or size line ("NET WT 12 OZ") is usually not extracted; pack & case listings are read as one item (markers +1120% & +2500%, padlock +795%); grocery pages list no dimensions so nothing is "exact" & the 50% std makes coverage meaningless; the density flag does not stop a bad mass being returned; second reading made 3 objects worse. Pages give net weight while the scale saw the package (12 to 24% low). YCB's own table has at least one wrong size (power drill) & old packaging (Windex, Master Chef can).

- Estimator after B17: a declined estimate is a wide lognormal whose mean is 5x (with size) to 24x (without) its median, but the shared format stores only mean & std; add a median or distribution field. The no-size prior assumes a tabletop range of 1 g to 20 kg (`TABLETOP_MASS_RANGE_KG`). The with-size path is untested on real cluttered scenes. ABO's density is packaged goods over a bounding box (median 142 kg/m3) vs solid objects (651 kg/m3 in Physics 101).
- Training-data candidates from agent 1's side search (a fuller report is due from the research agent): Amazon Reviews 2023 metadata (seller-listed weight & dimensions, no licence stated, images on Amazon's server); Amazon Bin Image Dataset (500k bin photos, CC BY-NC-SA 3.0, bins hold several items); image2mass 150k & EMMa are behind forms. The image2mass 56-object household test set & YCB are extra evaluation sets with real sizes.

- Dataset survey leftovers: ARMBench stow (72k real overhead photos with manifest weight & dims, CC BY 4.0, 40 GB, packaged items) is the fallback if real photos matter; AKB-48 (2,037 weighed objects) has a dead link & needs an email to its authors; four 2026 mass-estimation papers found by title only. About 555 MB of label files sit in `_sourcing/data/` outside the repo.

- Estimate format (from C3): for very uncertain mass the stored lognormal mean is the wrong number to plan with (2.6x the median at a 3x error; using the median cut error by 18 cm), & Gaussian sampling goes negative; the format should carry the median or a distribution type & `mode="sample"` should draw mass on a log scale. C3 caveats: force-driven shove chosen to be sensitive (position-controlled pusher not run), synthetic estimate errors, planner settings chosen once.
- Wider coverage not started: joint limits & stiffness by interaction (needs Part A to take on drawers & doors; open question for the owner & Titanicspike). True-size correction dropped (owner: scans & splats are already at real scale).

## Waiting on the owner

- Reverse image search: on the held-out test, 0 of 6 unbranded objects were found & the right page was never among the candidates, so only a search that starts from the image can help. That means a paid service (Google Cloud Vision web detection, a few dollars per 1,000 images) & a Google Cloud account the owner sets up. Go ahead?
- Should Part A gain a "calibrate a drawer or door" item? (B11 itself is now running in parallel, so no reordering is needed.)
- Center of mass: the only answer key (XDen-1K) is computed from X-ray scans, not measured on a scale. Does that satisfy "numbers need to be based on ground truth", or should center of mass be scored only inside the simulator?
- The only real pushing datasets (MIT Push, Omnipush) can't be downloaded. Emailing the MIT Push authors for a copy would be on the owner's behalf; want to do that?

## Owner decisions

| Date | Decision | Covers |
|---|---|---|
| 2026-12-19 | One agent owns each added property, run in parallel, each checked against real measurements ("Each agent should own whatever element we're adding... parallelize our work as much as possible") | B22 to B26 |
| 2026-12-19 | Widen what Part B covers: rotational inertia, stiffness & hardness, & the support surface make sense; true-size correction is not needed because "our scans and our splats will have exactly the true size" | B22, B23, B24 |
| 2026-12-19 | Request forms are now OK: the owner fills them in himself for any gated dataset we want ("forms are now ok... I can just do that for you"). He has submitted the image2mass form. Agents still never fill in forms or sign up | B18, datasets |
| 2026-12-19 | Find & train on more open datasets covering a wider range of size & weight, high quality & accurate ("go find and source more open source datasets that you can train on") | B17, B18 |
| 2026-12-19 | Repo is public; private planning notes (`HANDOFF.md`, `CLAUDE.md`) stay out of it | first push of `main` & the Phase 1 scaffold PR |
| 2026-12-19 | `main` is protected: changes land through PRs merged by the master agent | all contributors |
| 2026-12-19 | Super simple changes (repo setup, tracker & doc upkeep) don't need review | master agent's own housekeeping commits |
| 2026-12-19 | Tracker lives in `TRACKER.md` | |
| 2026-12-19 | Use several coding agents in parallel where it makes work faster, not for its own sake | how work is routed |
| 2026-12-19 | AWS: up to $200 of rented compute at the master agent's discretion, when it speeds work up; needs a dedicated limited AWS user first | rented compute only; separate from the $300 API budget |
| 2026-12-19 | Every number used as a right answer must come from measured ground truth | Part B evaluation; choice of datasets |
| 2026-12-19 | Part B predicts every quantity Part A covers (mass, friction, center of mass), not mass alone | B6, B7 & later Part B outputs |
| 2026-12-19 | Budget of $300 for the Anthropic API, spent at the master agent's discretion ("don't spend unwisely"). Read as a one-time total, not monthly | Anthropic API calls only (not AWS or other services); coding agents still ask the master agent first |
| 2026-12-19 | Automate as much as possible: the master agent merges reviewed work without waiting for human sign-off; teammates are told after, not asked before | all PRs; not spending, deletions, secrets or public releases |
| 2026-12-19 | No hand-weighed or physically measured objects; use online datasets only | Part B data & evaluation |
| 2026-12-19 | Caleb takes Part B, Titanicspike takes Part A | owners of all A & B items |
| 2026-12-19 | The full Part A, B & C breakdown goes in the public `README.md` | README only |
| 2026-12-19 | Claude API is fine for the search layer; key lives in a git-ignored `.env` | Part B search |

## Spend log

Budgets: $300 total for the Anthropic API; $200 total for AWS compute. Spent so far: about $4.24 on the API, under $0.05 on AWS. Allowed for work in progress: up to $3 each for coding agents 4, 7 & 9 (API).

| Date | What | Estimated cost | Actual cost |
|---|---|---|---|
| 2026-12-19 | B2 & B3 development & a 5-product smoke test (17 requests, 11 web searches) | up to $3 | about $0.18 (ledger estimate) |
| 2026-12-19 | B4 & B5 development & a 12-page extraction check (two runs) | up to $3 | about $0.033 |
| 2026-12-19 | B11 joints: development & an 11-product run (45 requests, 23 web searches, 10 PDF manuals) | up to $4 | about $0.43 |
| 2026-12-19 | B13 search chain: development & a 12-product end-to-end run, twice (108 requests, 24 web searches) | up to $3 | about $0.44 |
| 2026-12-19 | B14 part 1: search hardening development & dev-set runs (223 requests, 36 web searches) | up to $4 (shared with part 2) | about $0.69 |
| 2026-12-19 | B14 part 2: held-out 20-product run (B14 total 443 requests, 80 web searches, about $1.50) | up to $4 (shared with part 1) | about $0.81 |
| 2026-12-19 | B9 part 2: search chain on 18 weighed YCB products, two chain versions (370 requests, 88 web searches) | up to $3 | about $1.66 |
| 2026-12-20 | AWS: one t3.medium for about 10 minutes to test the EMMa download speed from a cloud machine (no faster: Stanford's server is the limit). Machine, firewall rule & key deleted afterwards | under $0.20 | under $0.05 (estimate; billing lags) |
