# A8: choosing the pushes (active probing) on MIT Push's real pushes (rules)

Written & committed before anything was scored. Tracker item A8 (Titanicspike). No paid API calls, no physical measuring: the data is MIT Push's (rect1 on plywood), read as C13 & A12 read it. Builds on A12 (`docs/a12_rules.md`, PR #71).

**Why.** C13 & A12 found that calibrating from 5 *randomly chosen* 1 cm pushes makes predictions worse than a sensible friction guess, for CMA-ES & the editor alike: those pushes barely show friction or the center of mass. Some pushes should show them much more. A steep push either shoves the block or slides past it depending on the pusher's friction (A12's row (g) slid past 9 of them). A8 asks: **if the 5 calibration pushes are chosen to tell plausible numbers apart, does calibration then beat not calibrating?**

## What is fixed from C13 & A12

The 20 folds & their 30 held-out pushes each (`bench_c13.draw_folds`, seed 0; 600 held-out pushes), the simulator & its four numbers & ranges (`bench_c13.FIT_B`), C13's loss & metric, CMA-ES (C13's (b): 600 worlds from MuJoCo's defaults, seed fold + 1), the editor (A12's checkpoint `checkpoints/a12_editor.pt`, 5 rounds from MuJoCo's defaults, 6 worlds; not retrained). Only **which 5 pushes calibrate** changes.

## The candidates

For each fold: the side-0 push types (341, flagged files removed) **minus the fold's 30 held-out types**: 311 candidates. A held-out type is never used to calibrate. One repeat of each candidate type is drawn per fold (`numpy.random.default_rng([8, fold])`), & that repeat's recording is what calibrates if the type is chosen. Choosing looks only at the pusher's commanded path, never at a recorded outcome, except in "chosen as it goes" below, which reads the outcomes of the pushes already chosen (as a robot would).

## How pushes are chosen

**Particles.** 256 sets of the four numbers drawn evenly over the search box (`FIT_B` scaling, `numpy.random.default_rng(81)`), the same box the editor was trained on & CMA-ES searches. Each particle is simulated on every push type's commanded path; for the offline choice, a type's path is its first repeat in sorted order (repeats of a type share the command).

**How well a set of pushes tells particles apart.** For particles i & j & a push, D is C13's loss between their simulated recordings (mean over the 10 frames of squared x, y & 0.05 m/rad x angle differences). Over a set of pushes, D adds up. If particle i were the truth, the chance particle j is still believed is proportional to exp(-D_ij / (2 sigma^2)), **sigma = 1.5 mm** (about the median real miss C13 found with good numbers, so particles closer than the simulator's own error are not told apart). The **score** of a set is the expected spread of what is still believed: for each i, the variance (in the search box's unit scaling, summed over the four numbers) of the particles weighted as above, averaged over i weighted by the current belief.

- **(O) chosen offline:** greedily, the push that lowers the score most given those already chosen, 5 times, every particle equally believed. Uses commands only, so the 5 types are known before any push is made (& are nearly the same in every fold: only the held-out types differ).
- **(S) chosen as it goes:** the first push as (O); then the belief is updated with the real recording of the pushes made so far (each particle's weight times exp(-loss(particle's simulation, real recording) / (2 sigma^2)), the particles simulated on the chosen repeat's own path), & the next push is the one that lowers the expected spread most under that belief. 5 pushes.
- **(R) random:** C13's own 5 training pushes of the fold (A12's & C13's runs used these).

## Calibrators & rows

For each push set (R, O, S): **CMA-ES** (as C13's (b)), the **editor** (as A12's (e)), & the **particle estimate**: the belief-weighted mean of the 256 particles after the 5 real recordings (in unit scaling, mapped back), no extra simulation. Plus C13's & A12's no-fit rows in the same run: (a) MuJoCo defaults, (d) measured friction, (g) middle of the ranges. Each row predicts the fold's 30 held-out pushes with C13's metric.

## Comparisons (paired per-fold means, 95% bootstrap over 20 folds, seed 0, 4,000 resamples)

- Per calibrator: **O - R** & **S - R** (position mm & angle deg).
- Best of the chosen-push rows against **(d) measured** & **(g) middle**: every chosen-push row (3 calibrators x O, S) minus (d) & minus (g) is reported, none dropped.
- The numbers found per row: frictions & the center of mass's distance from the plate's center (truth: the center), median & range over folds, folds within 10 mm.
- Which push types were chosen (contact point & angle), & how often.

## Verdict, fixed now

- **(i) Does choosing help?** For each calibrator: "helps" if O - R (or S - R) in position is negative with the interval excluding 0; "hurts" if positive with the interval excluding 0; else "not shown".
- **(ii) Does calibration then earn its place?** "Yes, with chosen pushes" only if some chosen-push row beats **both** (d) & (g) in position with both intervals excluding 0. Because six rows are tried, a single row that just passes is reported as such & not called settled. Otherwise: "No, even with chosen pushes, on this data".
- **(iii) Plausible numbers:** report folds whose center of mass is within 10 mm; "chosen pushes pin the center of mass" if a calibrator's count with O or S is at least 5 higher than with R.

## Compute

This machine (Windows, 24 cores). Particle simulations: 256 x 341 commanded paths, & 256 x 5 per fold for (S). Scoring on 20 processes, one per fold. **One run.** Crash fixes only, each stated. Before the run, allowed: timing & a check that selection runs end to end on simulated recordings only (nothing scored on real held-out pushes). CMA-ES's (R) row is rerun here, so its numbers are this machine's (A12 found CMA-ES differs by about 0.1 mm between Windows & the Mac).

## Known limits, stated now

- C13's & A12's: one object, one surface, 1 cm quasi-static position-controlled pushes, folds sharing both. The chosen pushes can only be types MIT Push recorded; a robot could push longer or faster.
- sigma, the 256 particles & the greedy choice are fixed guesses, not tuned; a better design rule might choose better.
- The editor was trained on random push types; chosen types are among them, but chosen sets are less typical.
