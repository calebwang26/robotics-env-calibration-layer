# C30: does post-training help when friction & weight both matter? (rules, step 1)

Written 2026-12-26 by a coding agent, before any training code. Nothing here has pushed a box of the experiment. The owner approved the pilot &, if every gate passes, the full run (2026-12-26), at most $35 together.

@@TOP@@

**Question.** Starting from the same trained policy, does more practice in a simulator set to an object's *looked-up or guessed* numbers (no test pushes) beat practice in a randomized one? And with test pushes, does practice in a calibrated simulator beat a randomized policy that sees the same pushes? Tested in a different physics engine.

**What it can't show.** Simulation only. A small policy that reads positions, not images. Boxes only. The pusher applies a chosen *force*, on purpose: a stiff arm that follows a path hardly notices weight (C29).

## C24's task, checked in the code

- **The pusher applies a force** (`payoff/env.py`: a motor on two slides, 0.2 s of constant force, then the object coasts), & the policy picks it in newtons, 0.05 to 30 (`payoff/train_push.py`). So weight matters.
- **C24's weights were measured & its Part B estimates real** (YCB scale weights; saved answers).
- **Friction was not measured.** C24 drew it. Its robot's own settings were hidden too, which mixed robot & object calibration.
- MuJoCo on both sides, 6 objects, 4 robots, 2 seeds; arm 4 failed the flat-curve gate (7.2 points gained in the last fifth): all as in `RESULTS.md`.

## Task

As C24: one box at rest, a target 15 to 35 cm away in any direction, **3 pushes** with a noisy look (2 mm, 1 degree) after each. **Success: at rest within 2 cm of the target after the third push.** 1 m off or tipped over counts as a failure. Same observation, action, reward & learner (PPO), plus the box's three sides as inputs.

Changed from C24: plain boxes instead of scans; the pusher's own settings are known & the same everywhere, so only the box is unknown; reality is Drake.

## Reality: Drake

`payoff/shove_drake.py` has the same box, pusher & forces. MuJoCo puts a box's contacts at its four corners; in Drake the box stands on four small balls there. Feasible for these objects because they are boxes; C24's scanned shapes were not tried. The gap between the engines is under "Measured". The same policies are also scored in MuJoCo with the true numbers, reported only.

## The boxes

**130 shop products in boxes**, from the 300 of `stow` (ARMBench, an Amazon robot cell) that B8 used. Order & split: `docs/c30_objects.csv`. The first 8 are the pilot's, the next 64 the full run's, the rest are spare.

**Picked by code** (`bench_c30.boxes`): the first package word in the vision model's saved description is "box", "carton" or "boxed"; at least 1.5 cm high; at least 50 g. A few are really box-shaped devices.

| | where it comes from | caution |
|---|---|---|
| size | Amazon's item record, within 10% of what the cell's cameras saw | every arm is told the size |
| **listed weight**, taken as true | the same record | **how Amazon got it is not stated,** so it is not called measured |
| friction, true | one of **28 measured** object & surface pairs (IDPP, spring scale; 0.105 to 0.544, median 0.18), spread evenly over the boxes | **measured, but on other objects** (a towel under a disk, a table under a carton, ...). None was measured for these boxes, so this is an assumption |
| center of mass, true | bell curve around the middle, std 7% of the side, cut at 25% | an assumption; the 7% is what B23 found in X-rayed objects |

**Part B & these boxes.** Its guess is the saved photo answer combined with the trained estimator (B8's arm A, today's method). **It was not tuned on them**, & no web page was looked up for them. B8 did score these guesses once, among 300 products, & the resulting change was not adopted. So "search only" here means *guessed from the photo*, not *found on the web*.

| what the weight is taken to be | mean abs log error | median factor off | within 1.5x |
|---|---|---|---|
| Part B's saved guess | 0.438 | 1.43 | 54% |
| one default, 0.45 kg | 0.718 | 1.81 | 34% |
| size x one typical density (these boxes' own median, so flattered) | 0.489 | 1.51 | 50% |

**So Part B knows little more than "size x typical density".** An opponent that uses the size may do nearly as well (arm 2b).

**Friction guess.** Each box borrows a measured pair, & with it the pair's *materials*. Arm 3 gets today's material table's answer for them, surface known, with the table's stated spread. The names come from `eval/answer_keys/friction_mapping.csv`; a side the table has no entry for is left out, & two pairs get the plain default.

| friction guess, 28 pairs | mean abs log error | too high by |
|---|---|---|
| table, materials known: its mean | 0.54 | 1.59x |
| the same, its median: what arm 3 uses (C11) | 0.46 | 1.33x |
| wide default: its mean, 0.38 | 0.68 | 1.92x |
| wide default: its median, 0.33: what arms 1, 2, 2b & 4 use | 0.55 | 1.65x |

No bias is removed on any side. **This is search's best case:** it assumes the layer recognises both materials; for these photos it does not today (the photo path returns the wide default). The 28 pairs were also used before, to judge & fix this table (B9, B16, B37).

Part B's stated spread is also too wide: log std 1.10 in the median, & the truth lies inside it for 93% (68% would be right).

## Arms

All continue from the same starting policy of their seed, which practised on random box sizes with the default numbers. All practise in MuJoCo, per box & seed.

| arm | practises in | pushes |
|---|---|---|
| 0 start | nothing more | - |
| 1 uncalibrated | one default for all boxes: 0.45 kg, friction 0.33, centered | 250,000 |
| 2 randomized | weight evenly (log) from 0.03 to 3 kg; friction from Part B's default & its spread; center of mass, std 7% | 1 million |
| 2b randomized, knows the size | as 2, but weight = size x density, median 313 kg/m³, log std 0.92 (B36's 88 products) | 1 million |
| **3 search only** | as 2, but weight from Part B's guess & friction from the table, **each with its stated spread** | 1 million |
| 4 randomized + test pushes | as 2, & the policy reads 5 test pushes on its box | 1 million |
| 5 calibrated | fitted to the same 5 test pushes, then 10% spread. **The fit starts from arm 2's ranges, not from Part B** | 250,000 |
| 6 ceiling | true numbers | 250,000 |

- **Arms 2, 3 & 4 differ only in what they know,** & get the same practice. Arm 5 knows exactly what arm 4 knows.
- **Test pushes:** the same 5 for every box, 1, 2, 4, 8 & 16 N in fixed directions, a little off-center, each from the same start, filmed in Drake with 2 mm & 1 degree of noise. The MuJoCo scores use the same films. Never chosen by a score.
- **The ceiling practises in MuJoCo.** Practice in Drake would take 80 times as long per push. So arm 6 also pays for the engine gap.

## Two comparisons, fixed now

Success in Drake, averaged over boxes & seeds; 95% interval from 4,000 bootstrap draws of boxes & seeds together (`bench_c18.both`).

**A. Search only (3) minus randomized (2).** Neither sees a push.
**B. Calibrated (5) minus randomized + test pushes (4).** Both see the same pushes.

| result | what may be said |
|---|---|
| interval above 0, & at least 5 points | the first is better |
| interval inside -10 to +10, & neither row above or below | no difference that matters |
| interval below 0, & at least 5 points | the second is better |
| anything else | not shown |

**If A is won, 3 minus 2b must be named in the same sentence.** If that is not also above 0, the claim is "a weight guess helps, but a size & a typical density would have done".

Reported, deciding nothing: 3 minus 1, 3 minus 6, the MuJoCo scores, misses in cm, & A split by how good Part B's guess was.

**My guesses, stated now:** @@GUESS@@

## Before anything is scored: gates

**Starting policy:** at least 80% on 500 fresh targets in its own practice world. One retry per seed, then stop.

**Pilot,** 8 boxes that are never used again. Code computes the gates; nobody may wave one through.

1. **Ceiling:** arm 6 reaches at least 60% in Drake.
2. **Weight matters to a trained policy:** arm 6 with weight 1.5 times off (true friction & center; half the boxes up, half down; an extra arm, pilot only) loses at least 10 points.
3. **Room:** arm 6 beats arm 2 by at least 15 points in Drake. Otherwise A cannot be won.
4. **Flat curves in practice:** the mean of a curve's last two checks (90 & 100% of practice) is at most 3 points above that of the two before (70 & 80%), averaged per arm, for every arm; 500 episodes per check. If only arms 2, 2b, 3 or 4 fail & every other gate passes, all four get twice the practice, once, if the total stays within $35. Otherwise the run stops.
5. **Arm 4 uses the pushes:** with another box's recordings it loses at least 10 points.
6. **The fit works:** test pushes filmed in MuJoCo, where the truth is known in the same engine: weight x friction & weight each within 15% for at least 7 of 8 boxes.
7. **Precise enough:** the intervals predicted for the full run, from the pilot's spreads, are at most ±9 points. If not, boxes are added from the spare ones, within the cost gate.
8. **Cost:** pilot & full together at most $35 & within `--max-hours`, with 20% on top of every estimate. Hours on earlier machines count, each at its own price, plus 0.4 h per new machine. Checked before the pilot, before the full run & all the time.

The pilot makes no claim about which arm is better. **If all gates pass, the full run starts by itself** (owner's go in advance). Any failure stops everything.

**Negative control,** in the pilot, MuJoCo only: a made-up box whose true numbers are the default. Arm 3 with a perfect guess (& the usual stated spread) may not beat arm 1, which practises in exactly that world, by more than 5 points. If it does, something is wrong & the run stops.

## Sizes, & is the number of boxes enough?

| | boxes | seeds | targets per policy |
|---|---|---|---|
| pilot | 8 | 3 | 100 |
| full | 64 | 3 | 100 |

In C24's saved scores, differences between arms varied by 18 to 24 points from object to object, & by 7 from seed to seed within an object. With 25 & 7, half of the seed part shared by all boxes (each seed has one starting policy): 1.96 x sqrt(0.25²/64 + 0.05²/3) = **about ±8 points.** So a true difference of about 12 points is found 80% of the time; one of 5 usually is not. With all 122 boxes it would be ±7, for twice the money. C24's 6 objects would have given ±21.

## Measured (M1 Pro, 2026-12-26)

`payoff/bench_c30.py`, on ten of C6's old YCB objects, as boxes. **None of the experiment's boxes was used.** The Mac was very busy, so treat speeds as rough.

@@MEASURED@@

## Time & cost

`bench_c30 cost`. Practice: 1.6 to 2.05 ms per push & core, C24's own training on this machine with 64 processes. Drake: 94 ms per shove on the Mac, 140 assumed.

| | trainings | core-hours | hours on c8g.16xlarge | dollars |
|---|---|---|---|---|
| pilot | 198 | 66 | 2.5 | 6.34 |
| full | 1,344 | 474 | 8.5 | 21.59 |
| **both** | | | | **about 28** |

The runner puts 20% on top of what it measures on the rented machine: about $33 of the $35. **If that machine is 10% slower than assumed, gate 8 stops the run before the pilot.** Doubling the four long arms (gate 4) would add about $20, so at $2.55 an hour a failed gate 4 most likely ends the run. A cheaper machine changes no size, gate or rule, only what fits into the $35.

**Not included:** a report-only arm 3 with the weight guess alone would add about 110 core-hours, **about $4.50**. It is not in the plan unless the master agent says so.

## What each outcome says about buying an arm

No outcome is a reason to buy an arm by itself: C28 still has to show that a real arm's shove depends on weight.

| outcome | what it says |
|---|---|
| **A won, & 3 also beats 2b** | the claim without test pushes holds, in search's best case. Go on towards an arm, with a test that uses no test pushes |
| **A won, but not shown against 2b** | knowing the size is enough. An arm would not show what search is worth |
| **A: no difference that matters, or lost** | search alone adds nothing over randomizing. The claim must rest on test pushes; don't buy an arm for the claim without them |
| **B won** | go on towards an arm with test pushes |
| **B: no difference that matters** | the same, but the claim is only "as good as randomization that sees the test pushes" |
| **B lost,** or arm 5 does not beat arms 0 & 1 by 10 points | don't buy an arm. Improve the method first |
| **not shown** | no decision from that comparison. The report says how large a run would settle it |

## Limits, stated now

- A box pushed by a force for 0.2 s was chosen because weight matters there. The result does not carry over to a stiff arm.
- Friction is borrowed from other objects, & Part B's guesses are too high for it on average.
- Real boxes have loose contents & soft walls. These are rigid.
- Whoever wrote this had seen Part B's errors on these boxes (the table above), but no push.
- Only one engine is "different".

## Changed

**The number of pushes, 2026-12-26.** The first version had 3 pushes. A rough check without training (`bench_c30 room`, old YCB objects) then gave 85% within 2 cm for "randomized", 88% for "search only" & 100% with the true numbers: with looks in between, every arm corrects itself. So the check is repeated for 1, 2 & 3 pushes, & **this rule was fixed & committed before that run:**

> Take the largest number of pushes for which, in Drake, arm 6 reaches at least 60% & beats arm 2 by at least 25 points. If none does, stop. How arms 3, 4 & 5 do does not count.
