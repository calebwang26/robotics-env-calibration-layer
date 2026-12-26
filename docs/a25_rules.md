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

# Step 2: the repair (rules, added after step 1 was read, before any step 2 code)

**What step 1 showed.** "Same" & "all" repeat A22 exactly (9,000 answers, largest difference 0). The run took 258 minutes, not the 85 predicted, just over the 4 hour limit that the prediction was checked against; nothing was cut. **The cone does the damage, alone & at every acceleration** (E80 11.7 / 11.9, 11.2 / 9.8 & 12.5 / 8.5% for friction / mass). Pusher friction from 0.1 to 0.7 & torsional friction up to 0.02 m all pass for E80, & so do both together at the gap's sizes (4.4 / 5.1% at worst). My guess, pusher friction, was wrong. Every told set with the cone passes (told the cone alone: 9.2 / 9.5% at worst); none without it does.

**So, by the rules above, the repair must include choosing the simulator's cone.** It is not a number a rig has. What a rig can have is table friction that depends on the direction of sliding: MuJoCo's pyramidal cone allows the full friction along two table directions & about 0.71 of it halfway between them, while the elliptic one is the same in all. That is what to look for on the real rig, & it is tested here in both forms.

## The repair: "calibrated"

Once per rig, from **3 known boxes** (size & mass measured, taken as exact; friction & center of mass not known), as A19:

- Boxes drawn as A22's objects; 5 pushes each, drawn as A22's, at 1 m/s^2; A22's camera & force noise, 80 readings a second.
- Fitted: pusher friction (0.05 to 1) & torsional friction (0.0005 to 0.03 m), both on a log scale, & each box's friction & center of mass. By CMA-ES on A22's loss averaged over the boxes, once with each cone, 1,100 candidates each (100 per fitted number), from pusher friction 0.3, torsional 0.002, box friction 0.35, centered.
- **The cone with the lower loss is kept**, with its fitted pusher & torsional friction. That contact goes into the simulator the editor calibrates in. The editors are not retrained.
- **10 kits** per reality, each with its own boxes, pushes & noise; test object i uses kit i mod 10, so one lucky kit cannot carry the result.

## Conditions (19, each at 0.5, 1 & 3 m/s^2)

On the 500 fresh objects (A22's draw, 500 to 999), rows E80 (headline) & E320.

| reality | the calibrator's simulator |
|---|---|
| same | its own; calibrated |
| all (the gap) | its own (unrepaired); **calibrated**; told; told the cone only |
| all but cone (the gap with a cone nearer to real friction) | its own; calibrated |
| all, how wrong may the numbers be? | cone right & one number wrong: pusher friction 0.3, 0.4, 0.6, 0.7 (true 0.5); torsional 0, 0.01, 0.02 (true 0.005) |
| directional 0.9, 0.8, 0.7 | its own; for 0.7 also calibrated |

**Directional r:** no gap, elliptic, but the table's friction across the push direction is r times that along it, like a brushed surface. Neither cone describes it. The object's true friction is then the one along the push.

**Signature check (no editor, no scores):** a box launched sliding at 0, 15, 30, 45, 60, 75 & 90 degrees; its slowing force over friction x weight, for the elliptic, the pyramidal & the directional 0.7 table. This says what a drag test on the real rig should show.

## Verdict, fixed now (E80; E320 beside it)

- **Repaired?** "Yes" if calibrated is good enough (median at most 10% for both) in "all" at all three accelerations; "partly" if at some, or if it beats unrepaired at all three with both intervals below 1; else "no".
- **Harmless?** Calibrated must also be good enough in "same" & in "all but cone"; its paired ratio against the uncalibrated simulator is reported in each.
- **Cone chosen right?** In how many of 10 kits, per reality, & the two losses. For directional there is no right one.
- **How wrong may the numbers be?** The tested values that are good enough, & those that fail. A wrong cone with the numbers right is step 1's "told friction & torsional", which fails.
- **How much direction dependence is survived?** The lowest directional r that is good enough, unrepaired, at all three accelerations.
- Paired ratios as in step 1. They compare *error factors*: 1.10 means the answers are on average a further 10% off, not that the error is 10% larger.

**Guess, stated now:** the right cone in all 10 kits; repaired "yes", by a small margin (8 to 9% for friction); harmless; directional 0.9 passes & 0.7 does not.

## Compute, checks & limits

CPU only, 22 processes, no training. One scored run (kit fits, signature check & scoring), crash fixes only, each stated. Allowed before it: tests, & a timing run on objects & kits outside the scored ones that prints no errors. If timing predicts over 4 hours, use the first 250 fresh objects, stated.

- **The kit can only choose between two cones, & here one of them is exactly right.** On a real rig neither will be. Directional 0.7 is the only test of that.
- A box's mass & size are taken as known exactly; the kit's boxes share the test objects' contact numbers.
- The kit's reality & the test objects' are the same for a whole rig: no wear, dust or change of tip.

**Before the run (added after the timing check, before any step 2 score).** Timing predicts 139 minutes for the kits & 134 for 500 objects, over 4 hours together, so the rule above applies: **the first 250 fresh objects (500 to 749)**. The signature check was seen while its test was written (the slide was lengthened from 0.05 to 0.2 s so that the box's rattle averages out): elliptic 1.00 in every direction, pyramidal down to 0.70 at 45 degrees. No kit fit or editor score of a scored kit or object has been seen.
