# A21: does calibrating the center of mass pay when it is off-center? (rules)

Written & committed before anything was scored. Tracker item A21 (Titanicspike), A20's suggested next step. No paid API calls, no measuring. **Simulated outcomes on real pusher paths:** MIT Push's recorded pusher paths (rect1's, C13's folds) push a *simulated* block whose center of mass is off-center. No real object motion is used.

**Why.** A20 found that a friction guess plus a center of mass calibrated from chosen pushes ties the guess alone on rect1, but rect1 is uniform, so the guess's "center of mass at the center" was exact & calibration could at best match it. A21 asks: **when the center of mass is off-center, by how much does calibrating it (with a friction guess & chosen pushes) beat the guess?** & does a contact gap between simulator & "reality" eat that gain?

## The "real" block

- rect1's size, thickness & mass (90 x 90 x 13 mm, 837 g), friction at the measured values (table 0.24, pusher 0.25).
- **Center of mass, one per fold:** `numpy.random.default_rng([21, fold])`: distance from the center uniform 10 to 35 mm, direction uniform; within the ±40.5 mm box (`FIT_B`).
- **Two realities:**
  - **same:** the calibrators' own simulator (`envs/planar_replay.py` as `bench_c13.world`), no gap.
  - **gap:** C10's invented contact change applied to reality, in this scene's terms: pusher-object friction doubled (0.25 -> 0.5), table contact `condim` 4 with torsional friction 0.005, elliptic cone (the calibrators keep pusher 0.25 or the guess, `condim` 3, pyramidal). C13 found a real gap of about this size.
- **Recordings:** the fold's 5 calibration pushes are simulated in reality along their recorded pusher paths, & get camera noise per frame (Gaussian, 0.5 mm in x & y, 0.5 degrees; `default_rng([21, fold, 1])`). The fold's 30 held-out pushes are simulated in reality noise-free; the metric is C13's (final pose when the pusher stops).

## Fixed from A20

The two friction guesses (measured 0.24 & 0.25; middle 0.274), the three center-of-mass calibrators (CMA-ES 600 worlds, A12's editor 6 worlds, particle mean on A20's 256 particles & their simulations), the push sets: **(R)** C13's random training pushes & **(O)** A20's offline choice (the same pushes A20 chose; the choice uses commands only, so it does not depend on the block). A20's particle simulations (`data/a20/particle_sims.npz`) are reused.

## Rows & comparisons

Per reality & guess: the no-fit row (friction at the guess, center of mass at the center) & 6 calibrated rows (3 calibrators x R, O), plus the **truth row** (reality's own numbers in the calibrators' simulator: the best any calibrator could do; in "same" it is exact). Paired per-fold differences, 95% bootstrap over the 20 folds (seed 0, 4,000): every calibrated row minus its no-fit row; O minus R per calibrator. Also the center-of-mass error (distance from the true one), median & range, folds within 10 mm.

## Verdict, fixed now

- **(i) Does calibrating pay?** Per reality & guess: "yes" if a calibrated row beats the no-fit row in position with the interval excluding 0. Headline row, fixed now: **measured guess, editor, chosen pushes (O)**.
- **(ii) Does a contact gap eat the gain?** Compare that row's gain over no-fit in "gap" against "same", stated as found; "the gap eats it" if the gain in "gap" is not shown (interval includes 0) while in "same" it is.
- **(iii) Chosen vs random:** O - R per calibrator, reality & guess, excluding 0.

## Compute & limits

This machine, 20 processes, **one run**, crash fixes only, each stated. Limits: the reality is simulated (only the pusher paths are real), so this measures the method, not rect1; one center of mass per fold (20 in all); the "gap" is C10's invented change, not the real one; held-out outcomes are noise-free, so the real repeat scatter (0.64 mm) is not in the errors.

# Addendum: the gap rerun in C10's direction (2026-12-21)

Written & committed before any calibrated row of the rerun was scored. Review of A21 found that its "gap" has the friction cone reversed: C10 plans with the elliptic cone against a pyramidal reality; A21's calibrators were pyramidal & its gap reality elliptic. **Seen before writing this:** all of A21's results, & two rows of the rerun, which the review published & we reproduced: with the measured guess, no fit misses by a mean of 0.89 mm & the true numbers by 0.74.

**Changed, nothing else:** the calibrators' simulator uses the elliptic cone (every replay by CMA-ES, the editor's rounds, the particle mean & the predictions). Two realities:

- **same_c10:** reality is that elliptic simulator (control: what calibrating gains with no gap).
- **gap_c10:** C10's reality: pyramidal cone, pusher friction 0.5, `condim` 4, torsional friction 0.005.

Blocks, folds, pushes (A20's chosen ones, not rechosen), noise draws, guesses, calibrators, budgets, seeds, metric & comparisons are A21's. The editor is A12's checkpoint, trained in the pyramidal simulator & not retrained, so it reads elliptic simulations it never practised on; same_c10 shows what that costs.

**Verdict:** A21's rules (i) to (iii) applied to these two realities, same headline row (measured guess, editor, chosen pushes). For A21's three claims about the gap, say for each whether it holds in C10's direction: (1) the headline row's gain is shown without a gap & not with it; (2) CMA-ES & the particle mean on chosen pushes still gain (interval excluding 0); (3) the editor's center of mass is closer to the truth than CMA-ES's & the particle mean's (median over folds, chosen pushes), & those two still predict better than the editor (paired intervals excluding 0, chosen pushes; new comparison, also reported for A21's original run). One run; crash fixes only, each stated.
