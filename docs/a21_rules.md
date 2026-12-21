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
