# A26: a simulated dress rehearsal for the real rig (rules)

Written & committed before any A26 code & before anything is scored. Tracker item A26 (Titanicspike). No paid API calls, no AWS, no training, no physical measuring. **Everything is simulated.**

**Why.** A22, A23 & A25 tested faults one at a time or in fixed bundles. The real rig (A24) will have many small errors at once, left over after it is measured, & some that no run has had: motor vibration, a carriage whose start time must be found, a marker stuck on slightly crooked, hollow boxes, a table not quite level. A26 asks: **with all of them together, does the editor still get friction & mass within 10%, which one costs most, & how much vibration may there be?** The answer should come before boxes are printed & before the scored test's rules are written.

**Known before writing this:** all results of A22, A23 & A25. Nothing here has been run.

## The pretend rigs

**25 rigs, 20 boxes each** (500 objects). A rig's errors are drawn once & shared by its 20 boxes, because one real rig is one draw: the median over many rigs can look fine while a single rig fails.

Boxes are drawn as A22's, in fresh streams, but redrawn if friction x mass x 9.81 + mass x 3 is over 8 N (the frame's guessed limit is 5 to 10 N). 5 pushes each, drawn as A22's. A22's noise is always on (1 mm & 1 degree a frame, 0.02 N a reading, zero & 1% scale).

Nine groups of errors, at the "expected" size. **These sizes are guesses**, made from the plan's targets, not measurements. U = drawn evenly, sd = Gaussian.

| group | per rig | per box | per push |
|---|---|---|---|
| force timing | delay left over U +-1 ms; each reading smoothed over U 3 to 12 ms | | delay sd 0.5 ms |
| path start | | | the carriage's start time wrong by sd 3 ms, for camera & force alike |
| force scale | U +-2% | | |
| vibration | | | 3 sines, 40 to 400 Hz, 0.1 N together, in the reading only |
| spring & contact | true spring 2,500 to 10,000 N/m (log), pusher friction U 0.15 to 0.5; each *told* to the simulator with an error of U +-20%; torsional friction U 0 to 0.005 m, not told | | |
| table | friction across the push 0.85 to 1 times that along it; tilt U +-0.2 degrees each way | | friction sd 5% (the truth is the middle) |
| start | | | tip from 0.3 mm short to 0.04 mm past touching, U |
| box | | shell 10 to 50% of the mass, contents a slab of 50 to 100% of the floor & 30 to 90% of the height, resting on the bottom; so inertia & height of the center of mass are not a uniform block's | |
| camera | distances wrong by U +-0.5% | marker off center by sd 0.5 mm each way & turned by sd 0.5 degrees | 30 frames a second at a random phase, interpolated to the editor's 40; start pose measured to sd 0.2 mm & 0.2 degrees |

The calibrator sees only what a real one would: the measured start pose, the commanded path, the told spring & pusher friction. It assumes a uniform box, a level table, an exact touching start & no delay. The cone is elliptic on both sides (A25: the pyramidal one is a simulator setting).

## Conditions (26)

Same rigs, boxes, pushes & noise in each, so comparisons are paired.

- **clean**: no group. **expected**: all nine.
- **half** & **double**: every error at half & twice its size. For ranges of true values that are told (spring, pusher friction) only the telling error scales; smoothing, torsional friction, direction & the box's departure from uniform scale too. Vibration also halves & doubles.
- **only X** (9): one group alone.
- **all but X** (9).
- **vibration 0.3, 1 & 3 N**: expected, with that much instead of 0.1 N.
- **not told**: expected, but the simulator keeps 5,000 N/m & 0.3.

All at 1 m/s^2; clean, half, expected & double also at 0.5 & 3 (34 cells per object).

## Rows

- **E320 (headline):** A22's checkpoint, unchanged, for the planned amplifier's 320 readings a second.
- **E80:** A22's, on the same 320 readings averaged in fours, centered. A23 & A25 found it sometimes the sturdier.
- **CMA-ES** (608 worlds, reading 320) on the first 4 boxes of each rig (100), in clean & expected at 1 m/s^2; & the **hand formula** everywhere. They tell whether a failure is the editor's or the data's.

## Metrics & verdict, fixed now

Absolute error of friction & mass, %, median & worst tenth; signed medians; center of mass, mm. Paired error ratios as A23 & A25, but the bootstrap resamples **rigs, then boxes** (seed 0, 4,000), since boxes on one rig share errors.

"Good enough" is A22's bar: **median error at most 10% for both.**

- **(i) Ready?** For E320 at each acceleration, in "expected": the median over all 500 is good enough, & so is the median over its own 20 boxes for at least 20 of 25 rigs. "Yes" if both hold at 1 m/s^2; "partly" if only the first; else "no". "With room" if "double" also passes both.
- **(ii) What costs most?** The group whose removal lowers the error most (ratio of "all but X" to "expected", friction & mass averaged in log), named only if its interval lies below 1. Beside it, the worst alone.
- **(iii) How much vibration?** The largest tested size with every size up to it good enough.
- **(iv) Is measuring spring & tip worth it?** "Not told" against "expected".
- **(v) How many boxes?** From "expected" at 1 m/s^2: drawing 5, 10, 15 or 20 of a rig's boxes, how often that sample's median is good enough, averaged over rigs (2,000 draws). For the scored test's rules; no verdict.
- **(vi) Retrain?** If (i) is "no" or "partly" for E320 & also for E80: compare with CMA-ES on the shared 100. If CMA-ES is good enough where the editors are not, retraining on such errors is the suggested next step; if not, the rig must be better. A26 itself trains nothing.

E80 gets the same verdicts, reported beside; it does not replace the headline.

**Guess, stated now:** (i) "partly" (7 to 10% off, about 17 of 25 rigs); (ii) path start or force timing; (iii) 0.3 N.

## Compute & allowed checks

This machine, CPU only, 22 processes; the GPU is not touched. **One scored run**, crash fixes only, each stated. Allowed before it: tests, & a timing run on rigs outside the scored ones that prints no errors. If timing predicts over 4 hours: 10 boxes a rig instead of 20 (the box counts in (v) then stop at 10), stated.

## Known limits, stated now

- The sizes are guesses. The run says what follows from them; step 3 of `docs/rig_plan.md` measures the real ones.
- Vibration is only added to the reading: it does not shake the box, which in reality may lower friction. No stick-slip, no friction that changes with speed, no belt resonance, no skipped steps.
- The boxes' corner pads are not modelled; the simulated box rests on its corners anyway.
- MuJoCo on both sides. A pass does not show that the real rig will pass; a fail is a warning worth more than a pass.
- One seed per editor. 26 conditions without a correction for many comparisons.
