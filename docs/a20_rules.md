# A20: a friction guess, & only the center of mass calibrated from chosen pushes (MIT Push) (rules)

Written & committed before anything was scored. Tracker item A20 (Titanicspike), A8's suggested next step. No paid API calls, no physical measuring: MIT Push's data (rect1 on plywood), read as C13, A12 & A8 read it.

**Why.** A8 (`docs/a8_rules.md`) found that chosen pushes pin the center of mass (particle mean within 10 mm of the true center in 18 of 20 folds) but drive the table friction far from the measured value (about 0.5 to 1.1 against 0.24), & that no calibrated row beat a good friction guess. A20 asks: **with friction fixed at a guess, does calibrating only the center of mass beat that guess alone?**

## Fixed from C13, A12 & A8

The 20 folds & their 600 held-out pushes, simulator, loss & metric (C13); A12's editor checkpoint (not retrained); A8's way of choosing pushes (offline greedy, sigma 1.5 mm, candidates exclude the fold's held-out types, repeats drawn with `default_rng([8, fold])`); (R) = C13's own training pushes.

## The friction guesses

- **measured:** the dataset's own (table 0.24, pusher 0.25), C13's (d).
- **middle:** both at the middle of the log search range (0.274), A12's (g): a guess with no knowledge of this block.

For each guess, the friction stays fixed; only the center of mass (x & y, within ±40.5 mm, as `FIT_B`) is calibrated.

## Calibrators (center of mass only)

- **CMA-ES:** C13's settings on the two numbers (unit scaling, start at the center, first step 0.3, seed fold + 1), 600 worlds.
- **editor:** A12's editor, 5 rounds from the center of mass at the center; each round keeps its predicted center of mass & puts the friction back to the guess; keep the round that fits the training pushes best. 6 worlds.
- **particle mean:** 256 centers of mass drawn evenly over the range (`default_rng(82)`), friction at the guess, simulated on every push type's commanded path; belief-weighted mean after the 5 real recordings (sigma 1.5 mm).

## Push sets

**(R)** C13's random training pushes, & **(O)** 5 pushes chosen offline by A8's rule, using this guess's 256 center-of-mass particles (so the choice targets the center of mass). Choosing as it goes is not repeated (A8: no better than offline).

## Rows & comparisons

12 calibrated rows (2 guesses x 3 calibrators x R, O) & the no-fit rows (d) measured, (g) middle, (a) MuJoCo defaults. C13's metric on the 600 held-out pushes; paired per-fold differences, 95% bootstrap over the 20 folds (seed 0, 4,000). Reported: every calibrated row minus **its own guess's no-fit row** ((d) for measured, (g) for middle), & O minus R per calibrator & guess; the center of mass found (distance from the true center, median & range, folds within 10 mm).

## Verdict, fixed now

- **(i) Does calibrating the center of mass on top of a friction guess help?** For each guess: "yes" if some row beats its guess's no-fit row in position with the interval excluding 0. Twelve rows are tried, so a single row just passing is reported as such & not called settled; "settled" needs the measured-guess editor or particle row with chosen pushes (O) to pass, the combination A8 pointed to.
- **(ii) Do chosen pushes beat random ones here?** Per calibrator & guess, O - R excluding 0.
- **(iii)** If no row beats its guess, say so: on these pushes a friction guess alone is as good as it gets.

## Compute & limits

This machine; particle simulations 2 x 341 x 256, scoring on 20 processes. **One run**, crash fixes only, each stated. Limits as C13's & A8's: one object, one surface, 1 cm quasi-static pushes; the measured friction is the dataset's own, so the measured-guess rows show what a very good guess plus calibration can do, not what Part B's guess would.
