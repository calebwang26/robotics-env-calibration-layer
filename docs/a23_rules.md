# A23: which rig fault breaks the force-reading editor, & how closely must it be known? (simulated rig) (rules)

Written & committed before any A23 code & before anything is scored. Tracker item A23 (Titanicspike), A22's first suggested next step. No paid API calls, no physical measuring, no training. **Everything is simulated**; no rig exists yet.

**Why.** In A22 (`docs/a22_rules.md`, RESULTS.md "A22") the editors that read force got friction & mass within about 1.5 to 4% when their simulator matched the rig, & missed by 15 to 34% under three rig faults applied together: a softer spring, a 3% force scale error & a 10 ms force delay. A23 asks **which of the three does it, how far off each may be before the editor fails, & whether putting the true values in the simulator repairs it.** The answer says what to measure first on the real rig.

**Known before writing this:** all of A22's results, including its "rig faults" cells. A22 guessed that the spring or the delay, not the scale, is the cause. That guess is what is tested; no single-fault cell has been run.

## Fixed from A22

The rig (`payoff/gantry.py`), the editors & their checkpoints (`checkpoints/a22_*.pt`, not retrained), 5 rounds of self-correction (6 worlds), the noise, the loss, the 500 test objects, their pushes & first guesses, their random streams, & accelerations 0.5, 1 & 3 m/s^2. No contact gap anywhere.

**Rows:** E80 (headline), E320 & E0 (reads no force). E0 sees neither the scale nor the delay, so it is run only where the spring differs; elsewhere its answer is "same"'s. E1000 is left out (A22: no better than E320), as are CMA-ES & the hand formula, so this is about these editors only. No held-out pushes: the question is about the numbers.

## Conditions (22, each at 3 accelerations)

The simulator the editor calibrates in always has spring 5,000 N/m, scale 1 & delay 0, except in "told".

| group | reality |
|---|---|
| same | no fault |
| spring, N/m | **2,500**, 3,500, 4,250, 5,750, 7,500, 10,000 (damper critical for each) |
| force scale | 0.90, 0.97, **1.03**, 1.10 |
| force delay, ms (positive: force clock behind the camera's) | -10, -5, -2, 2, 5, **10** |
| two of three (A22's sizes) | all but spring, all but scale, all but delay |
| all | A22's "rig faults" |
| told | reality as "all", & the calibrator's simulator has the same three true values |

Bold: A22's size. "Same" & "all" must repeat A22's E0, E80 & E320 answers; if any differs by more than rounding, that is reported before anything else.

"Told" uses the exact values, so it is the best case of measuring them. The editors were trained only with spring 5,000 N/m, so it can still fall short of "same".

## Metrics

- Absolute error of friction & of mass, %, median over objects (headline) & worst tenth. Also the product friction x mass, & the median signed error of each (which way a fault pushes it).
- Paired over objects: exp(mean difference of |log error|), 95% bootstrap over objects (seed 0, 4,000 resamples), each condition against "same", each "all but one" against "all", "told" against "all" & against "same", & E80 against E0 in each condition.

## Verdict, fixed now

"Good enough" is A22's bar: **median error at most 10% for both friction & mass**. All for E80; E320 reported beside it.

- **(i) Which fault breaks it?** At A22's sizes, a fault breaks the editor *alone* at an acceleration if that cell is not good enough. The **main cause** at an acceleration is the fault with the largest paired ratio against "same", averaged over friction & mass in log, provided that leaving it out of "all" also lowers the error more than leaving out either other. If the two disagree: "no single main cause".
- **(ii) How closely must each be known?** For each fault, the widest unbroken run of tested values around the simulator's own that are all good enough, per acceleration & at all three. No interpolation: the limit is stated as "holds at x, fails at y". If the nearest tested value already fails: "closer than the nearest tested".
- **(iii) Does knowing them repair it?** "Yes" at an acceleration if "told" is good enough; "partly" if not, but its paired ratio against "all" is below 1 with the interval excluding 1 for both friction & mass; else "no".
- **(iv) What to measure first:** the main cause from (i) if it is the same at all three accelerations; otherwise listed per acceleration.

## Compute & allowed checks

This machine, 22 processes, CPU only. **One run**, crash fixes only, each stated. Before it, allowed: tests with untrained editors & a timing run that prints no errors. If timing predicts over 4 hours, use the first 250 objects, stated.

## Known limits, stated now

- Those of A22: a simulated rig, one box at a time, no contact gap here, forces that have not settled at the timestep, one seed per editor.
- The limits in (ii) hold with everything else right. Several small faults together may fail where each alone passes; only A22's sizes are tested together.
- The real rig's faults may not look like these (a spring that is not linear, a delay that varies).
- 22 conditions x 3 accelerations without a correction for many comparisons; the intervals are per comparison.
