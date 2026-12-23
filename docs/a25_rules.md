# A25: which part of the contact gap breaks the force-reading editor, & can it be repaired? (simulated rig) (rules)

Written & committed before any A25 code & before anything is scored. Tracker item A25 (Titanicspike), A23's third suggested next step. No paid API calls, no AWS, no physical measuring. **Everything is simulated.** Two steps: step 1 finds the part (rules here); step 2 tests a repair (its rules are added at the end of this file & committed after step 1 is read, before any step 2 code).

**Why.** With C10's contact gap alone, A22's 80-readings-a-second editor (E80) gets friction 11.0 & mass 9.4% off at best (1 m/s^2), just missing the 10% bar, & every other cell misses too. A23 showed that the rig's timing, force scale & spring can be measured well enough, but none of that touches the contact gap, so it could sink the real rig (A24). The gap changes three things at once:

| part | the editor's simulator | the gap |
|---|---|---|
| pusher friction (rod against box) | 0.3 | 0.5 |
| torsional friction (table against turning, m) | 0 (`condim` 3) | 0.005 (`condim` 4) |
| friction cone (how MuJoCo limits sideways force) | elliptic | pyramidal |

**What the parts mean on a real rig.** Pusher friction is a real, measurable number, & the tip's material can change it. Torsional friction stands for contact patches that resist turning. The cone is different: real dry friction is close to the elliptic cone (the same limit in every direction), & the pyramidal one is MuJoCo's cheaper approximation, weaker along diagonals. If the cone turns out to be the cause, that is a finding about how the invented gap was built, not a number to measure, & it will be said that way.

**Known before writing this:** all of A22's & A23's results, including A22's "contact gap" cells. No part has been run alone.

**Guess, stated now:** pusher friction, because the rod drags the box's side down or up as well as pushing it, which changes the steady force the editor reads. This is what is tested, not assumed.

## Step 1: fixed from A22

The rig (`payoff/gantry.py`), the editors & their checkpoints (`checkpoints/a22_*.pt`, copied, not retrained), 5 rounds of self-correction (6 worlds), noise, loss, the 500 test objects, their pushes & first guesses, their random streams, & accelerations 0.5, 1 & 3 m/s^2. No rig faults anywhere (spring 5,000 N/m, scale 1, delay 0).

**Rows:** E80 (headline), E320 beside it, & E0 (no force) for whether the force reading still helps. E1000 (A22: no better than E320), CMA-ES, the hand formula & held-out pushes are left out.

## Step 1: conditions (25, each at 3 accelerations)

The simulator the editor calibrates in is "same"'s, except in "told".

| group | reality |
|---|---|
| same | no gap |
| pusher friction | 0.1, 0.2, 0.25, 0.35, 0.4, **0.5**, 0.7 |
| torsional friction, m | 0.001, 0.002, **0.005**, 0.01, 0.02 |
| cone | **pyramidal** (it has no sizes) |
| two of three (the gap's sizes) | all but friction, all but torsional, all but cone |
| all | A22's "contact gap" |
| told X | reality as "all"; the calibrator's simulator has the true value of X only, for each one part & each two parts (6) |
| told | the same, with all three true |

Bold: the gap's size. "Same" & "all" must repeat A22's E0, E80 & E320 answers. If any differs by more than rounding, stop: that is reported before anything else.

With "same", the three alone, the three pairs & "all", every combination of the three parts is run, so it shows whether they add up or act together. "Told X" uses exact values: the best case of measuring X.

## Step 1: metrics

- Absolute error of friction & of mass, %, median over objects (headline) & worst tenth; also friction x mass, the center of mass (mm) & the median signed error of friction & mass.
- Paired over objects: exp(mean difference of |log error|), 95% bootstrap over objects (seed 0, 4,000 resamples): each condition against "same"; each "all but one" & each "told ..." against "all"; "told" against "same"; E80 against E0 & E320 against E80 in each condition.

## Step 1: verdict, fixed now

"Good enough" is A22's bar: **median error at most 10% for both friction & mass**. All for E80; E320 reported beside it.

- **(i) Which part does the damage?** At the gap's sizes, a part breaks the editor *alone* at an acceleration if that cell is not good enough. The **main cause** at an acceleration is the part with the largest paired ratio against "same", averaged over friction & mass in log, provided that leaving it out of "all" also lowers the error more than leaving out either other. If the two disagree: "no single main cause".
- **(ii) How closely must it be known?** For pusher & torsional friction: the widest unbroken run of tested values around the simulator's own that are all good enough, per acceleration & at all three. No interpolation: "holds at x, fails at y". This is with everything else right.
- **(iii) What must the simulator be told?** The smallest told set that is good enough, per acceleration & at all three (ties: the lower larger-of-the-two medians). "Yes" if one exists; "partly" if none does but "told" beats "all" with both intervals below 1; else "no".

## Choosing the repair (step 2)

- If a told set without the cone is good enough at some acceleration, the repair supplies those numbers, in this order of preference: calibrated once from known boxes (as A19), since that needs no new hardware; measured directly on the rig. Step 2 must then also say how large an error in those numbers it survives.
- If only sets with the cone are good enough, the repair must include choosing the simulator's cone, & what that means for a real rig is stated.
- If even "told" is not good enough, knowing the contact does not repair it, & step 2 must change the editor. Training on random contact differences made A18's editor hedge, so any trained repair is scored in "same" too, to show what it costs there.
- The choice is made on these 500 objects, so step 2's headline is scored on **500 fresh objects** (A22's draw, numbers 500 to 999, never used), each repair beside "same", the unrepaired gap & "told" on the same objects.
- Everything in step 1's output may be read before step 2's rules are written.

## Compute & allowed checks

This machine, CPU only, 22 processes. The GPU is in use by other work & is not touched unless the owner agrees. **One scored run per step**, crash fixes only, each stated. Before step 1's run, allowed: tests with untrained editors & a timing run on objects outside the test set that prints no errors. If timing predicts over 4 hours, use the first 250 objects, stated.

## Known limits, stated now

- Those of A22 & A23: a simulated rig, one box at a time, forces that have not settled at the timestep, one seed per editor.
- The gap is C10's invented one. C13 found the real gap about that size on one object & surface, but not its form: a real contact may differ in ways none of these three parts describes.
- The limits in (ii) hold with everything else right; several small differences together may fail where each alone passes.
- One value of each part per reality, the same for all five pushes & all points on the box's side.
- 25 conditions x 3 accelerations without a correction for many comparisons; the intervals are per comparison.
