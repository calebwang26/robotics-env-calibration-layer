# A12: Part A's editor on real pushes (MIT Push, rect1 on plywood) (rules)

Written & committed before any training & before anything was scored. Tracker item A12 (Titanicspike). No paid API calls, no physical measuring: the data is MIT Push's own, read exactly as C13 reads it (`physest/datasets/mitpush.py`).

**Why.** C13 (`docs/c13_rules.md`, RESULTS.md "C13") found that on MIT Push's real pushes CMA-ES, fitting both frictions & the center of mass from 5 short pushes, predicts held-out pushes *worse* than MuJoCo's defaults (+0.15 mm) & worse than the dataset's measured friction (+0.26 mm): 5 pushes of 1 cm do not pin those numbers, so the fit wanders (center of mass up to 40 mm off on a uniform plate). The editor answers from what it learned in training, not by searching for the best fit, so it may stay near plausible values where CMA-ES does not. A12 asks: **on real pushes, does the editor predict held-out pushes better than CMA-ES, defaults & measured friction, & are its numbers more plausible?** It is also the first test of Part A on real motion.

## What is new & what is C13's

- **C13's, unchanged:** the data & its subset (`bench_c13.draw_folds`, seed 0: 20 folds, each 5 training & 30 held-out pushes of different push types, side 0, the authors' flagged files removed), the simulator (`envs/planar_replay.py`, rect1 837 g, kinematic 9.5 mm pusher replaying the recorded path), the four numbers & their ranges (`bench_c13.FIT_B`: object-table friction & pusher-object friction 0.05 to 1.5 on a log scale, center of mass x & y within ±40.5 mm), the training loss (`bench_c13.path_loss`), the metric (`bench_c13.final_errors`) & conditions (a) to (d), rerun in the same run.
- **New:** an editor trained for this scene (`payoff/a12_editor.py`) & three rows.

A17's editor (`checkpoints/c6_editor_300k.pt`) cannot be used here: its scene drives the pusher with a force & records 1 s of a box sliding across a table, while MIT Push moves the pusher along a fixed path for 1 cm. So this is a new editor with the same model code & recipe, trained in C13's scene.

## The editor (`payoff/a12_editor.py`)

- **Model:** `editor/model.py`, unchanged code, with this scene's sizes: 5 pushes, 10 frames per push, 3 numbers per frame observed, 2 per frame for the pusher, no context (one object). Its 4 outputs are C13's four numbers, scaled as `FIT_B` (log for the frictions).
- **What it reads, per push & frame** (C13's 10 frames, evenly spaced to the pusher's last sample): the object's x & y in cm & its angle in units of 0.1 rad, in the object's start frame; the pusher's x & y in mm in the same frame. (Only rescaled so inputs are around 1, as the model expects.)
- **A training pair:**
  - true numbers: each drawn evenly over its range in `FIT_B`'s scaling (frictions log-uniform 0.05 to 1.5, center of mass uniform within ±40.5 mm), independently: the same box CMA-ES searches. No knowledge of rect1's real values goes in.
  - first guess: a fifth of pairs MuJoCo's defaults (frictions 1, center of mass 0), the first guess of (b); a third a close guess (the truth moved by 0.01 to 0.15 of each range, as the C6 editor's); the rest drawn like the truth, independently of it.
  - pushes: 5 pusher paths, each the **recorded pusher path** (`tip`) of one random repeat of one random side-0 push type of the fixed subset's pool (341 types minus flagged files). Only the robot's commanded path is used; **no recorded object motion is ever used in training**. Test pushes' paths can therefore occur in training as commands, never with their real outcome.
  - recordings: both worlds replayed in `planar_replay` (C13's settings otherwise), object pose at the 10 frames. The "real" recording gets camera noise in training only: per pair, a size drawn evenly from 0 to 0.5 mm & 0 to 0.5 degrees (Vicon's stated accuracy), then independent Gaussian noise per frame. Real recordings are used as recorded.
  - A simulation that blows up is redrawn (counted & reported).
- **Data & training:** 200,000 pairs, generation seed 0, on this machine's CPU (if generating takes over 1 hour on 22 processes, 100,000 instead, stated). `editor.train.train`: 30 epochs, batch 256, lr 3e-4, seed 0, 1 to 5 pushes kept per example (`random_pushes`), the noise above as `augment`. One seed, one run. RTX 5060 Ti.

## Conditions on each fold (all predict the fold's 30 held-out pushes)

- (a) to (d): C13's, rerun here (CMA-ES (b) with C13's budget of 600 worlds). Their numbers are expected to repeat C13's exactly (the run is deterministic); any difference is reported.
- **(e) editor from defaults:** first guess MuJoCo's defaults (as (b) starts), then 5 rounds of self-correction as `payoff.editor.EditorCalibrator`: predict, simulate the 5 training pushes with the prediction, predict again from that comparison; keep the round whose simulation fits the 5 training pushes best (`bench_c13.path_loss`, no ground truth). 6 simulated worlds.
- **(f) editor from measured friction:** the same, starting from (d)'s numbers (0.24 & 0.25, center of mass 0).
- **(g) reference, middle of the ranges, nothing fitted:** both frictions at the geometric middle of 0.05 to 1.5 (0.274), center of mass 0. An editor that learned nothing from the pushes would answer about this on average, & it happens to sit near the measured friction, so (e) must beat (g) to show it read the pushes.
- Also reported, not compared: (e)'s first round alone (1 world).

## Metric & comparisons

- C13's: for every held-out push, predicted vs real object pose when the pusher stops: position error in mm, as % of the pusher's travel, & angle error in degrees; a blown-up prediction counts as the object not moving. Median & mean over the 600 held-out pushes per condition.
- Paired differences of per-fold means, 95% bootstrap over the 20 folds (seed 0, 4,000 resamples, `payoff.metrics.bootstrap_ci`): **(e) - (b)**, (e) - (a), (e) - (d), (e) - (g), (f) - (d), (f) - (b).
- **Plausibility of the numbers:** per condition that fits, the center of mass's distance from the plate's center (truth 0: uniform steel) & both frictions, median & range over folds; & the number of folds whose center of mass is within 10 mm of the center.

## Verdict, fixed now

- **(i) Editor against CMA-ES:** "better" if (e) - (b) in position (mean over folds) is negative with the interval excluding 0; "worse" if positive with the interval excluding 0; otherwise "not shown different".
- **(ii) Did it read the pushes?** If (e) - (g) is not negative with the interval excluding 0, say the editor's predictions are not shown better than the middle of its ranges, whatever (i) says.
- **(iii) Plausible numbers:** report the counts of folds within 10 mm; "more plausible than CMA-ES" if (e)'s count is higher than (b)'s by at least 5 of 20.
- **(iv) Against the measured friction:** state (e) - (d) & (f) - (d) as found; "the editor improves on a good measured start" only if (f) - (d) is negative with the interval excluding 0.

## Compute

This machine (Windows, 24 cores, RTX 5060 Ti). Generating on 22 processes, training on the GPU, scoring on 20 processes (one per fold). **One run.** Crash fixes only, each stated. Before the run, allowed: timing of pair generation & of C13's calibration on fold 0's training pushes, & a 2,000-pair training smoke test of the pipeline whose editor is thrown away (nothing scored on real pushes).

## Known limits, stated now

- C13's: one object (rect1), one surface (plywood), 1 cm quasi-static position-controlled pushes; the folds share object & surface, so intervals describe the choice of pushes, not objects.
- The editor is trained in a simulator with MuJoCo's contact defaults; the real contact gap C13 measured (about 10.6% of push travel beyond repeat scatter) is not in its training, so it meets that gap as reality.
- This is a new editor for a position-controlled pusher, so its result does not carry over directly to A17's force-driven editor; it tests the method, not that checkpoint.
- One seed for the editor.
