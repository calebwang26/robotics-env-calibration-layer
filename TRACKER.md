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
| A6 | More shapes (boxes, cylinders, L-shapes) & a held-out shape test. With the right shape in the simulator, unseen L-shapes are handled almost as well as boxes; training on mistaken shapes cuts the worst tenth of errors by a third to a half (L-shapes given their outline box: mass 6.5% / 40.3% -> 4.1% / 20.9%, median / worst tenth) | done | Titanicspike | [#55](https://github.com/calebwang26/robotics-env-calibration-layer/pull/55) |
| A7 | GPU data generation (MuJoCo Warp). Not needed for this scene: 20k pairs take 15 s on CPU | not planned | Titanicspike | |
| A8 | Active probing | todo | Titanicspike |  |
| A9 | Differentiable scene (MJX) | todo | Titanicspike |  |
| A10 | Gradient refinement | todo | Titanicspike |  |
| A11 | Refinement comparison | todo | Titanicspike |  |
| A13 | Wider editor range: mass 0.05 to 10 kg & friction 0.1 to 1.2 via shared setups (default unchanged). Median mass error 4 to 6% across the range with 100k pairs. Weak above friction 1.0 | done | Titanicspike | [#22](https://github.com/calebwang26/robotics-env-calibration-layer/pull/22) |
| A14 | Editor trained on Part B's measured guess errors (`--setup part_b`). With everyday-object guesses: mass median error 6.2% (worst tenth above 22%) vs 7.6% (40%) for the editor trained on kind guesses; friction 10.5% vs 12.8%. An editor only works with the kind of guess it was trained on, so it needs retraining when Part B's errors change | done | Titanicspike | [#39](https://github.com/calebwang26/robotics-env-calibration-layer/pull/39) |
| A15 | Close pairs: train on guesses near the truth so self-correction works. 300k pairs + close pairs, 5 rounds: mass 1.2% median (worst tenth above 7.0%), friction 2.3%, from Part B's everyday-object guesses; CMA-ES 7.2% / 55.6%. Noise-free, sim to sim | done | Titanicspike | [#53](https://github.com/calebwang26/robotics-env-calibration-layer/pull/53) |
| A16 | Camera noise: the close-pair editor collapses from 5 mm of noise (18.7% mass); trained with noise it holds 1.5% at 2 mm & 2.7% at 10 mm. Same simple noise form in training & test; sim to sim | done | Titanicspike | [#54](https://github.com/calebwang26/robotics-env-calibration-layer/pull/54) |
| A18 | Simulator mismatch: train the editor with a "real" world that differs from its simulator (pusher mass, damping & friction, force gain, contact softness, friction cone, turning resistance; `payoff/mismatch.py`) & test it, A17's editor & CMA-ES on held-out mismatches, simulated objects & C6. Rules in `eval/run_sim_gap.py` | in progress | Titanicspike | |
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
| B19 | Search chain fixes from the held-out & YCB runs (bounded size scaling, net weight + packaging allowance, pack detection, density sanity block, exact without page dimensions) & fallback to the learned estimator when search gives no mass. YCB: mass for 15 of 18 (was 11), 12 within 30% (was 5), none off by more than 2x (was 5). Fresh held-out lists: 8 of 9 & 5 of 8 within 30%. Still breaks on case weights with no 'case' wording, glass jars & one wrong 'exact' | done | coding agent 4 | [#33](https://github.com/calebwang26/robotics-env-calibration-layer/pull/33), [#34](https://github.com/calebwang26/robotics-env-calibration-layer/pull/34) |
| B20 | image2mass (owner's form; non-commercial research terms; 149,914 records, 4.5 g to 6.35 kg, median 408 g, density 1.6x ABO's). Part 1 done: safe loader that never unpickles, & what the data is. Part 2 done: training on it fixes the centre of the density guesses, not the spread (with a size, ALDE on Physics 101 1.23 -> 0.92, HILO 0.68 -> 0.59, household set 0.52 -> 0.39; foam & steel still not told apart). No pooled correction shipped. `predict` now loads the ABO + image2mass bundle by default (owner, 2026-12-20) & falls back to ABO-only with a note when it is not on disk | done | coding agent 1 | [#29](https://github.com/calebwang26/robotics-env-calibration-layer/pull/29), [#45](https://github.com/calebwang26/robotics-env-calibration-layer/pull/45), [#49](https://github.com/calebwang26/robotics-env-calibration-layer/pull/49) |
| B21 | EMMa (owner's access; 2.88M listings, mass & 182 material types; non-commercial terms). Part 1 done: restricted `.fdd` reader & loader separating seller-listed from model-filled values. Overlap with ABO is tiny (463 of our 31,493 rows; 6 ABO-500 test objects sit in EMMa's Train split & must be excluded). Label file download stalled by Stanford's server (122 MB of 6.69 GB); Part 2 done on a 0.8% sample (three places in the file, side by side): about 60% of listings have seller mass plus item dimensions; 22 to 32% of masses are model-filled; density 120 to 200 kg/m3, the same boxed-goods picture as ABO. To refresh when the download completes | closed: owner dropped EMMa (2026-12-20) | coding agent 5 | [#37](https://github.com/calebwang26/robotics-env-calibration-layer/pull/37), [#46](https://github.com/calebwang26/robotics-env-calibration-layer/pull/46) |
| B22 | Stiffness & hardness in the material table: Young's modulus (44 of 55 materials), Shore D (15), Shore A (4), Poisson's ratio (25); 361 + 81 sourced rows. Scored once on 29 NeRF2Physics hardness points: 13.8 Shore points mean error vs 25.5 for the whole-scale baseline; helps on Shore D (11.4 vs 28.6), not on Shore A. Stiffness unscored (no measured truth exists). Nothing consumes these yet | done | coding agent 2 | [#42](https://github.com/calebwang26/robotics-env-calibration-layer/pull/42) |
| B23 | Rotational inertia & shape-based center of mass from the scan's mesh plus the predicted mass. Part 1 done: `physest/geometry/` (exact for watertight meshes, voxel fill otherwise; OBJ, PLY, STL, GLB readers). Part 2 done: estimates with fitted uncertainty. Against X-ray-derived truth (not measured): center of mass median error 2.4% of the longest side vs 4.7% for the box center; inertia 9.3% vs 23 to 27% for a uniform box. Part 3 done: the scene builder uses `com_z` & inertia when an estimate has them (plain boxes unchanged). C3 rerun, 300 episodes: shape-based center of mass made no measurable difference to the push (6.9 vs 7.0 cm open-loop) | done | coding agent 6 | [#30](https://github.com/calebwang26/robotics-env-calibration-layer/pull/30), [#43](https://github.com/calebwang26/robotics-env-calibration-layer/pull/43), [#47](https://github.com/calebwang26/robotics-env-calibration-layer/pull/47) |
| B24 | Support-surface recognition (`physest/surface/`): one vision call names what the object rests on & mixes friction lookups by confidence. Scored once on 236 photos: surface class right 89 to 100%, exact material 52 to 67% top-1. Friction on 34 measured pairs: 0.144 recognised vs 0.166 unknown vs 0.151 with the true surface given, so recognition is as good as being told & the limit is the table's values. Not wired into the search chain | done | coding agent 7 | [#31](https://github.com/calebwang26/robotics-env-calibration-layer/pull/31), [#38](https://github.com/calebwang26/robotics-env-calibration-layer/pull/38) |
| B25 | Bounciness (restitution): sourced table (59 pair rows, 8 sources), MuJoCo mapping verified by drop tests, held-out check. NEGATIVE RESULT: on 21 held-out cases the table's error is 0.197 vs 0.102 for its own wide default & it cannot order the cases. Verdict: do not carry a looked-up restitution per object; fit it from observed motion if a task needs bounce. A believable bounce also needs a time step 10 to 25x smaller than the scene builder's 5 ms | done (negative result) | coding agent 8 | [#32](https://github.com/calebwang26/robotics-env-calibration-layer/pull/32), [#35](https://github.com/calebwang26/robotics-env-calibration-layer/pull/35), [#40](https://github.com/calebwang26/robotics-env-calibration-layer/pull/40) |
| B26 | Containers & load limits (`physest/containers/`): container model, 38 contents densities with quoted sources, packaging allowance fitted on Open Food Facts, reader for net contents, packs & rated loads. Scored once: label net weight plus the allowance gives a full package's mass with 2.0 to 3.7% median error vs 5.9% for net alone (4,687 held-out products) & 3.4% vs 10.2% on 125 weighed US products. Not usable: empty mass alone, capacity, fill level of an opened container, center of mass (unchecked). Stds too small on real weighings | done | coding agent 9 | [#36](https://github.com/calebwang26/robotics-env-calibration-layer/pull/36), [#41](https://github.com/calebwang26/robotics-env-calibration-layer/pull/41), [#44](https://github.com/calebwang26/robotics-env-calibration-layer/pull/44) |
| B27 | Search chain wiring: B26's per-package allowance replaces the flat 18%, optional support-surface input for friction, estimator fallback kept out of the YCB search score. Replay on seen data only: YCB 13 of 15 within 30% (was 12). Glass jars & drinks still wrong; no unseen-product score yet | done | coding agent 10 | [#48](https://github.com/calebwang26/robotics-env-calibration-layer/pull/48) |
| B28 | Reverse image search step (Google Cloud Vision web detection). NEGATIVE RESULT on 10 fresh unbranded objects, list fixed before any lookup: right page among the candidates for 6 of 10 with the photo vs 5 with text search alone (the rule needed 3 more), & no mass gained. Stays off by default. Photo metadata (GPS) is now stripped before sending | done (negative result) | coding agent 11 | [#50](https://github.com/calebwang26/robotics-env-calibration-layer/pull/50), [#51](https://github.com/calebwang26/robotics-env-calibration-layer/pull/51) |
| B29 | Which way of guessing weight works on objects nobody looked up (393 weighed objects: HILO, Physics 101, image2mass household; scored once, rules before any paid call). Median error (|ln|): current estimator 0.46, vision model reasoning directly from photo & size 0.48 (a tie), classify-then-weigh with an ABO density table 0.99 (worst: matching categories to marketing titles fails). Only the estimator's ranges are honest (72% contain the truth vs 44% for direct reasoning). $0.21 | done | coding agent 15 | [#60](https://github.com/calebwang26/robotics-env-calibration-layer/pull/60) |
| B30 | Combine the estimator with the vision model's direct reasoning (rules fixed before the rerun; 394 objects). C1, the geometric mean of the two guesses with the estimator's range: median error 0.43 vs 0.46 for each alone; paired vs the estimator -0.094 [-0.144, -0.044], vs direct -0.045 [-0.095, +0.007]; range honest (77% contain the truth). C2 (precision-weighted) is as accurate but overconfident (40%). Same objects as B29, so C1 should be confirmed on fresh objects before it becomes the default. $0.14 | done | coding agent 16 | [#61](https://github.com/calebwang26/robotics-env-calibration-layer/pull/61) |
| B31 | Frontier comparison on ABO-500 (100 test objects, one photo + the listing's size). ALDE: estimator 0.374, vision model 0.445, C1 0.361, vs published 0.63 to 0.77 (NeRF2Physics, PUGS, VoMP, Gen2Physics). NOT a fair win: 82 of 100 test objects have a near-copy of the same product in our training data, & we're given the true size while they reconstruct from multi-view images. On the 18 without a near-copy: estimator 0.525, vision 0.488, C1 0.439. Follow-up: retrain without the near-copies before any frontier claim. $0.21 | done | coding agent 18 | [#62](https://github.com/calebwang26/robotics-env-calibration-layer/pull/62) |
| B32 | (1) Clean ABO-500 comparison: estimator retrained without 3,413 near-copies of ABO-500 products. ALDE on the 100 test objects, size given: C1 0.370, estimator 0.410, vision 0.445; size not given: C1 0.500, vision 0.535, estimator 0.567 (published multi-view methods 0.63 to 0.77, not like-for-like). C1 best in every setting, small margins. (2) C1 is now the pipeline's default when search gives no mass (estimator-only offline, with `vision=False`, or in replays). $0.07 | done | coding agent 19 | [#64](https://github.com/calebwang26/robotics-env-calibration-layer/pull/64), [#63](https://github.com/calebwang26/robotics-env-calibration-layer/pull/63) |
| B16 | Friction table fix pass. Uncertainty now honest (truth inside 1 std 68%, 2 std 97% over 37 measured values, up from 23% & 65% on IDPP). Best guess beats the default only when the counter-surface is known (0.107 vs 0.159); with it unknown the table is no better than the default | done | coding agent 2 | [#25](https://github.com/calebwang26/robotics-env-calibration-layer/pull/25) |

## Part C: joining the two & showing the payoff

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| C1 | Shared estimate format. Now version 2: optional note per value & a `similar_material` source; version 1 files still load | done | coding agents | [#3](https://github.com/calebwang26/robotics-env-calibration-layer/pull/3), [#10](https://github.com/calebwang26/robotics-env-calibration-layer/pull/10) |
| C2 | Scene builder: object estimates to a MuJoCo scene (boxes on a table), built from means, from draws of each estimate's uncertainty, or from injected values; overlap check, floor, center-of-mass default | done | coding agent 6 | [#19](https://github.com/calebwang26/robotics-env-calibration-layer/pull/19), [#20](https://github.com/calebwang26/robotics-env-calibration-layer/pull/20), [#24](https://github.com/calebwang26/robotics-env-calibration-layer/pull/24) |
| C3 | Payoff experiment, first slice (planning, no policy training; simulated "real"): mean error 1.3 cm with true parameters, 11.7 cm with the best estimate level, 22.2 cm at predictor level, 30.9 cm with defaults. Mass error hurts most; a centred-mass assumption alone costs about 10 cm | done (first slice) | coding agent 6 | [#28](https://github.com/calebwang26/robotics-env-calibration-layer/pull/28) |
| C4 | Real-robot check (optional) | not planned | unassigned | |
| C5 | Scan intake | not planned | unassigned | |
| C6 | Whole pipeline linked & tested on 18 weighed YCB objects x 30 draws: Part B's real estimate -> scene -> calibration by pushing (CMA-ES) -> the pushing task. Mean miss, open-loop: truth 1.1 cm, defaults 43.7, Part B alone 18.8, defaults + 5 pushes 6.3, Part B + 5 pushes 5.4 (not pushing: 25.3). Part B helps a lot without calibration; with it the extra gain is small (0.9 cm [0.1, 1.7], touching 0 without the two markers). Only mass & size are measured; no simulator mismatch; Part B's search was tuned on these objects | done (first version) | coding agent 12 | [#52](https://github.com/calebwang26/robotics-env-calibration-layer/pull/52) |
| C7 | Calibration that respects the estimate's confidence (MAP: camera-noise likelihood plus the estimate as prior). NEGATIVE RESULT on fresh draws: with 2 pushes it lands no closer than the plain fit (9.0 vs 9.2 cm) & good Part B masses still get worse (7% -> 20%). Cause found after the run: the 104-world search stops before reaching its own best answer, so the search, not the scoring rule, is the limit. Part B's mass stds are honest (truth inside 2 std for 17 of 18) | done (negative result) | coding agent 13 | [#56](https://github.com/calebwang26/robotics-env-calibration-layer/pull/56) |
| C8 | Calibration search fix (score the start, keep the best point, Levenberg-Marquardt refinement, same simulation budget; off by default). At 2 pushes it helps (Part B 1.7 cm closer; good Part B masses 20% -> 13% error after calibration) but helps defaults equally, so Part B still does not beat defaults once you can push; at 5 pushes the split tuned for 2 pushes hurts (mass 7% -> 14%) | done (partly helps) | coding agent 14 | [#57](https://github.com/calebwang26/robotics-env-calibration-layer/pull/57) |
| A17 | Part A's editor retrained in C6's pushing world (YCB-like sizes, 3 g to 10 kg). From defaults, 18 YCB objects x 30 draws, open-loop: 2 pushes 7.8 cm vs 10.8 for CMA-ES (paired 3.1 cm [1.9, 4.1]) using 6 simulations instead of 104; 5 pushes 6.3 vs 6.7 (no difference shown). The old editor was 62% off on mass in this world. `--editor` runs it in the whole pipeline; the Part B rows wait for the editor checkpoint to reach the Mac that holds Part B's estimate files | done | Titanicspike | [#58](https://github.com/calebwang26/robotics-env-calibration-layer/pull/58), [#59](https://github.com/calebwang26/robotics-env-calibration-layer/pull/59) |
| C9 | Whole pipeline with Part A's editor (master agent ran it; checkpoint from Titanicspike). Open-loop, 18 YCB x 30: Part B + editor 7.1 cm with 2 pushes (CMA-ES 9.0; paired 1.9 [0.9, 2.9]) & 5.6 with 5 (CMA-ES 5.4). Editor mass error 2 to 4% vs 8 to 29% for CMA-ES, with 6 simulations. Part B's start adds 0.2 to 0.8 cm once the editor calibrates (not shown); its clear value is when nothing can be pushed (18.8 vs 43.7 cm) | done | master agent | |
| C10 | Benchmark v1 on 14 never-used YCB objects. Mass: C1 best (median e 0.42; within 2x 79%; range honest 93%), estimator 0.54, Part B 0.63, default 1.42 (Part B beats default by 0.95 [0.45, 1.55]); search found only 3 of 14 & did worse than the photo methods on them. Robot task with a scan-shaped reality & box planner: even the TRUE numbers miss by 26.8 cm (not pushing: 24.8), so the box planner is the bottleneck; editor beats CMA-ES from defaults (2.2 & 4.0 cm), Part B adds nothing after calibration. $0.59 | done (planner fails under shape mismatch) | coding agent 17 | [#65](https://github.com/calebwang26/robotics-env-calibration-layer/pull/65) |
| C11 | Plan with the median of Part B's mass, not the lognormal mean (C10 follow-up 2); rerun C6 with the editor & Benchmark v1, no API calls | in progress | coding agent 20 | |
| C12 | Scan-aware planner, CMA-ES & editor: give them the object's scanned shape instead of a box (C10 follow-up 1); editor retrained on scanned YCB/GSO meshes outside the test objects; Benchmark v1 rerun after C11 merges | in progress | coding agent 21 | |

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

- A14: mass guesses that are far too heavy fling light boxes (402 of 100,000 training pairs moved over 5 m); a push force cap or a gentle first push would fix it. Error profiles are rough (Physics 101's 101 objects; 28 friction pairs) & assume bell-curve errors.

- A15 to A16: trained editors are not in git (retraining takes 23 to 26 minutes on the RTX 5060 Ti). `--setup part_b_close` does not include noise; pass `augment=training_noise`. Data size & training steps are not separated in A15.
- `tests/test_hilo_household.py::test_household_load` fails on Windows (`\` vs `/` paths). A Part B test bug.
- For Part C: the noise-trained editor is the one to link (C6 & C7 already add 2 mm & 1 degree of camera noise), via an adapter or retraining on the payoff scene. Colliding objects with their scanned shape in `scenes/builder.py` is the next gain (A6: exact numbers still mispredict new pushes by 2.5 to 4.3 cm with an outline box).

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

- Search chain after B19: `eval/answer_keys/ycb_mass.py` must pass `estimator=False` (or skip rows where `trace.fallback` is set) so estimator masses are not scored as search results; saved heads may predate the decline rule. Open failures: case weight with no 'case' wording (S.Pellegrino +1,082%), the flat 18% packaging allowance is far too small for glass jars (B26's per-package allowance should replace it), maker pages rejected as 'none' (Barilla), MSR PocketRocket regressed from exact to +161%, AT2035 read as AT2020. `ruff` F401 in `tests/test_payoff.py:22`.
- Estimator fallback on the six objects search cannot find: only the two furniture-like ones are usable; the rest are 2x to 9x off with enormous stds.
- Support surface (B24): rule R4 (object not in table -> look the surface up alone) hurts on towels; the mixture's std is too wide (30 of 34 inside 1 std); the 'unknown' fallback never fired on real photos; ABS has one row so LEGO gets 0.140 on every surface. Not wired into the search chain.
- Restitution (B25): the table stays in the repo as a record but fails its check; nothing should consume `restitution_estimate`. No measured restitution for identified everyday objects was found. The scene builder's 5 ms step cannot show a believable bounce.
- Hardness (B22): leather's ± 4 is far too tight (measured 34 to 82); the rigid bound reads about 10 points high; NeRF2Physics 'brick' is mapped to concrete for hardness but to brick in the already-scored friction mapping (left as is). Measured sets found, not downloaded: GelSight Young's Modulus dataset (285 objects, MIT licence, about 20 GB).
- Containers (B26): reader not wired into the search chain; no measured center of mass or fill level of containers exists to score against.
- `RESULTS.md` is now a conflict hotspot (every agent appends at the end of Part B); the master agent resolves these by keeping both sections.

- Search chain after B27: a page's 'Item Weight' that is really the net contents outranks the net weight, so the allowance never runs for glass jars (Nutella -31%); drinks stated by volume are read as capacity (S.Pellegrino +1,082%); exact-match stds roughly halved & are too narrow (Master Chef can 2.3 std out); the support-surface input has unit tests only; change needs a run on unseen products.

- Estimator default bundle (after #49): its bands are overconfident on unusual materials (58 to 65% / 80 to 86% on Physics 101); refit the decline rule only on a newly obtained weighed set split in advance. `physest/search/fallback.py`'s hint names only the ABO build command. Something imported by the search chain prints two stray lines about HILO's `objects_metadata.csv` at start-up. `eval/` scripts with the estimator on now follow the new default & have not been rerun.


- B28's more useful finding: text search alone had already read the right page for 5 of 10 unbranded objects, but only 2 gave a mass (one of them the weight of a pair, +94%). The matcher refuses right pages when there is no brand & no full size (Adafruit wheel: two pages say 11.7 g). Accepting right pages is the bigger loss, not finding them. `heldout4` is used up.

- Linked pipeline (C6): (1) the CMA-ES fit ignores how confident the starting estimate is, so 2 pushes made good Part B masses worse (7% -> 21% median error); add the estimate's uncertainty to the fit. (2) C3's default is 0.65 kg whatever the size; add a size-based default as a fairer rival. (3) Rerun on objects Part B was not tuned on, with some simulator mismatch. (4) Part A's trained editor was trained on another scene, so it needs an adapter or retraining, not only its checkpoint.

- Calibration search (after C7): CMA-ES never scores its own starting point, so a good Part B start can be lost; try scoring the start & refining locally from the best point, then rerun on fresh draws. MAP weighs angle against position by the camera noise rather than C6's YAW_WEIGHT, which may explain slightly worse 5-push numbers.

- Estimator idea (owner, 2026-12-20): name the object's category & material first (the search pipeline's describe step already does), then weight = typical density for that category & material x the object's volume (the scan's, when there is one). Test against the current model on HILO, Physics 101 & the image2mass household set, never training on them. Candidate weighed sets to verify (availability, licence, per-object measurements): ASOS (supermarket, weighed, watertight meshes), ToolArtec (50 tools, weighed, scanned), ViTacPhys (60 objects, mass, stiffness, friction). AKB-48's listed masses are per-category placeholders (every lock 0.5 kg), not measurements.

- Next benchmarks (after C10): (a) Benchmark v2 in a full MuJoCo environment (robosuite or RoboCasa scenes with weighed YCB/HILO objects; needs robosuite as a new dependency); (b) Part A's calibration on REAL pushes from Omnipush (MIT, 250 objects x 250 pushes, real tracked motion with known added weights; licence to check) or MIT Push. Closest published method to ours: Phys2Real (arXiv 2510.11689, VLM prior + interactive online adaptation).

- Real-robot experiment (owner, 2026-12-20): Titanicspike owns it & builds the arm in his lab. Train Brain 1 in a Gaussian splat + MuJoCo (the splat merges with MuJoCo easily) with default physics & Brain 2 with the calibration layer, same steps; compare real-world task success. Rule (owner, reconfirmed 2026-12-20): no scanning, measuring or weighing; every object's data comes from online datasets, so the robot should use objects that have them: the physical YCB set (scans, photos, masses online; the objects can be obtained through the YCB project) is the natural choice; Omnipush's objects (known masses, real pushes) are a second. Master agent suggested adding a domain-randomization brain, 3 training seeds each, physics-sensitive tasks, arm calibration first, blind interleaved real trials (60 to 100 per brain).

- Online datasets with real objects & mass, to verify (availability, licence, per-object values): YCB (in use), Omnipush (250 objects x 250 real pushes, controlled mass distribution; MIT), MIT Push (steel shapes on 4 surfaces, forces & poses; friction maps), ToolArtec (50 tools), ViTacPhys (60 objects: mass, stiffness, friction), ASOS (supermarket products, weighed, watertight meshes), HILO (253, in use), VisPhysQuant (221, weighed, RGB-D video). KIT & HOPE: mass not confirmed.

- Follow-up (B32): when the estimator declines (wide prior), C1 still averages with its median; consider the vision guess alone there.

- Follow-ups from C10: (1) give the planner, editor & CMA-ES the object's scanned shape instead of a box (B23's geometry code exists); the editor would need retraining on shapes (Titanicspike's A6 did boxes & cylinders); (2) plan with the median of Part B's mass, not the lognormal mean (bowl: 385 g median became 967 g); (3) the tilt rule counts a rolled-but-on-table cylinder as lost; (4) search did worse than the photo methods on its 3 hits (scissors 243 g for 82 g).

## Waiting on the owner


- Should Part A gain a "calibrate a drawer or door" item?
- Center of mass: the only answer keys (XDen-1K) are computed from X-ray scans, not measured on a scale. Does that satisfy "numbers need to be based on ground truth"? (Proceeding with it labelled "derived".)
- The only real pushing datasets (MIT Push, Omnipush) can't be downloaded. Emailing the MIT Push authors for a copy would be on the owner's behalf; want to do that?

## Owner decisions

| Date | Decision | Covers |
|---|---|---|
| 2026-12-20 | Google is OK for reverse image search ("yes we can use google"), paid from the owner's own Google Cloud account & trial credits. Read as covering Cloud Vision web detection for this step only; each live run still estimated & logged | B28 |
| 2026-12-20 | Use the estimator trained on ABO + image2mass as the default, since it is more accurate ("If it's more accurate... then include that"). Consequence recorded: those weights are non-commercial research only & stay out of the repo | `predict`'s default bundle |
| 2026-12-20 | Drop EMMa: not expected to help enough (same boxed-goods density as ABO, stalled server). Download stopped, no email to the authors; the merged reader & loader stay as they are, unused | B21 |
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

Budgets: $300 total for the Anthropic API; $200 total for AWS compute. Spent so far: about $7.49 on the API (B29 $0.21, B30 $0.14, B31 $0.21, B32 $0.07, C10 $0.59), under $0.05 on AWS. Google Cloud Vision (owner's own account): 11 photos, inside the monthly free units.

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
| 2026-12-20 | B19: search fixes, two fresh held-out lists (20 products) & a YCB replay | up to $3 | about $1.41 |
| 2026-12-20 | B24: support-surface recognition, 239 vision requests | up to $3 | about $0.12 |
| 2026-12-20 | B26: container & rated-load page reader, 117 requests | up to $3 | about $0.10 |
| 2026-12-20 | B28: live reverse image test, 10 objects, two runs (110 Anthropic requests; 10 Google photos, plus 1 key check) | up to $2 (API) | about $0.40 (API); Google $0.04 at list price, inside the free units |
