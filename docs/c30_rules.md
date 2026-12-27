# C30: does post-training help when friction & weight both matter? (rules)

Written 2026-12-26 by a coding agent, before any scored run. Nothing here has pushed a box of the experiment. The owner approved the pilot &, if every gate passes, the full run (2026-12-26), at most $35 together.

**In short**
- A small policy learns to shove a boxed shop product to a target with **2 pushes** & one look in between. It practises in MuJoCo & is tested in Drake.
- **A. Search only against randomized** (no test pushes) & **B. calibrated against randomized with the same test pushes.**
- Wrong weight & wrong friction cost about the same here (1.5x off: about 10 cm either way with one push). A center of mass taken to be in the middle costs 2 cm.
- Pilot: 8 boxes. Full: 64 boxes, 3 seeds, or more by gate 7. About $20 on a 32-core spot machine, at most $35.
- **A rough check without training suggests that neither A nor B will show a clear winner** ("Measured"). The clear effect there is the test pushes themselves.

**Question.** Starting from the same trained policy, does more practice in a simulator set to an object's *looked-up or guessed* numbers (no test pushes) beat practice in a randomized one? And with test pushes, does practice in a calibrated simulator beat a randomized policy that sees the same pushes? Tested in a different physics engine.

**What it can't show.** Simulation only. A small policy that reads positions, not images. Boxes only. The pusher applies a chosen *force*, on purpose: a stiff arm that follows a path hardly notices weight (C29).

## C24's task, checked in the code

- **The pusher applies a force** (`payoff/env.py`: a motor on two slides, 0.2 s of constant force, then the object coasts), & the policy picks it in newtons, 0.05 to 30 (`payoff/train_push.py`). So weight matters.
- **C24's weights were measured & its Part B estimates real** (YCB scale weights; saved answers).
- **Friction was not measured.** C24 drew it. Its robot's own settings were hidden too, which mixed robot & object calibration.
- MuJoCo on both sides, 6 objects, 4 robots, 2 seeds; arm 4 failed the flat-curve gate (7.2 points gained in the last fifth): all as in `RESULTS.md`.

## Task

As C24, but with 2 pushes instead of 3 (see "Changed"): one box at rest, a target 15 to 35 cm away in any direction, **2 pushes** with a noisy look (2 mm, 1 degree) before each. **Success: at rest within 2 cm of the target after the second push.** A third push by the same policy is scored too, reported only. 1 m off or tipped over counts as a failure. Same observation, action, reward & learner (PPO), plus the box's three sides as inputs.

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
| 1 uncalibrated | one default for all boxes: 0.45 kg, friction 0.33, centered | 1 million |
| 2 randomized | weight evenly (log) from 0.03 to 3 kg; friction from Part B's default & its spread; center of mass, std 7% | 1 million |
| 2b randomized, knows the size | as 2, but weight = size x density, median 313 kg/m³, log std 0.92 (B36's 88 products) | 1 million |
| **3 search only** | as 2, but weight from Part B's guess & friction from the table, **each with its stated spread** | 1 million |
| 4 randomized + test pushes | as 2, & the policy reads 5 test pushes on its box | 1 million |
| 5 calibrated | fitted to the same 5 test pushes (6 searches, the best match kept), then 10% spread. **The fit starts from arm 2's ranges, not from Part B** | 1 million |
| 6 ceiling | true numbers | 1 million |

- **All arms get the same practice, 1 million pushes** (see "Changed"), so arms 1 to 6 differ only in what they know. Arm 5 knows exactly what arm 4 knows.
- **Test pushes:** the same 5 for every box, 1, 2, 4, 8 & 16 N in fixed directions, a little off-center, each from the same start, filmed in Drake with 2 mm & 1 degree of noise. The MuJoCo scores use the same films. Never chosen by a score.
- **The ceiling practises in MuJoCo.** Practice in Drake would take about 40 times as long per push. So arm 6 also pays for the engine gap.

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

Reported, deciding nothing: **4 minus 2 & 5 minus 3 (what test pushes are worth), 5 minus 1;** 3 minus 1, 3 minus 6, the scores after a third push, the MuJoCo scores, misses in cm, & A split by how good Part B's guess was.

**My guesses, stated now:** A: +3 points, so "no difference that matters" or "not shown". 3 minus 2b: about 0. B: about 0, so the same two; but a trained arm 4 has to *learn* to read the pushes, which the rough check did for free, so if B comes out clear, arm 5 is more likely ahead. 4 minus 2: +25 to +40. 5 minus 3: about the same.

**What 64 boxes can still tell apart:** the interval is about ±8 points. A true difference of 12 or more is found 80% of the time. If the true difference is 0, the interval stays inside ±10 only about 4 times in 10; otherwise it ends as "not shown". A true difference of 3 to 8 points will mostly end as "not shown" or "no difference that matters", & can't be told from 0. The value of test pushes (25 points or more) would be plain.

## Before anything is scored: gates

**Starting policy:** at least 80% on 500 fresh targets in its own practice world. One retry per seed, then stop.

**Pilot,** 8 boxes that are never used again. Code computes the gates; nobody may wave one through.

1. **Ceiling:** arm 6 reaches at least 60% in Drake.
2. **Weight matters to a trained policy:** arm 6 with weight 1.5 times off (true friction & center; half the boxes up, half down; an extra arm, pilot only) loses at least 10 points.
3. **Room:** arm 6 beats arm 2 by at least 15 points in Drake. Otherwise A cannot be won.
4. **Flat curves in practice:** the mean of a curve's last two checks (90 & 100% of practice) is at most 3 points above that of the two before (70 & 80%), averaged per arm, for every arm; 500 episodes per check. If only arms 2, 2b, 3 or 4 fail & every other gate passes, all four get twice the practice, once, if the total stays within $35. Otherwise the run stops.
5. **Arm 4 uses the pushes:** with another box's recordings it loses at least 10 points.
6. **The fit works:** test pushes filmed in MuJoCo, where the truth is known in the same engine: weight x friction & weight each within 15% for at least 7 of 8 boxes.
7. **Precise enough:** the intervals of A & B predicted for the full run are at most ±9 points. **The size is chosen like this,** from the pilot's spreads & the machine's price only, never from which arm is ahead:
   - `gates.json` lists the predicted intervals of A & B, hours & dollars for 64, 96 & 122 boxes with 3, 5 & 6 seeds.
   - The full run takes the cheapest of these nine that predicts at most ±7 points for both & fits the $35 & `--max-hours`.
   - If none does: 64 boxes & 3 seeds, with 8 more boxes at a time until ±9 is reached, as far as the money goes.
   - Predicted half-width = 1.96 x sqrt(spread of box means² / boxes + spread of seed means² / seeds). Three seeds give only a rough idea of the second spread.
8. **Cost:** pilot & full together at most $35 & within `--max-hours`, with 20% on top of every estimate. Hours on earlier machines count, each at its own price, plus 0.4 h per new machine. Checked before the pilot, before the full run & all the time.

The pilot makes no claim about which arm is better. **If all gates pass, the full run starts by itself** (owner's go in advance). Any failure stops everything.

**Negative control,** in the pilot, MuJoCo only: a made-up box whose true numbers are the default. Arm 3 with a perfect guess (& the usual stated spread) may not beat arm 1, which practises in exactly that world, by more than 5 points. If it does, something is wrong & the run stops.

## Sizes, & is the number of boxes enough?

| | boxes | seeds | targets per policy |
|---|---|---|---|
| pilot | 8 | 3 | 100 |
| full | 64, or more by gate 7 | 3, or more by gate 7 | 100 |

In C24's saved scores, differences between arms varied by 18 to 24 points from object to object, & by 7 from seed to seed within an object. With 25 & 7, half of the seed part shared by all boxes (each seed has one starting policy): 1.96 x sqrt(0.25²/64 + 0.05²/3) = **about ±8 points.** So a true difference of about 12 points is found 80% of the time; one of 5 usually is not. With all 122 boxes it would be ±7, for twice the money. C24's 6 objects would have given ±21.

## Measured (M1 Pro, 2026-12-26)

`payoff/bench_c30.py`, on ten of C6's old YCB objects, as boxes. **None of the experiment's boxes was used.** The Mac was very busy, so treat speeds as rough.

**What a wrong number costs.** A planner that believes wrong numbers, in MuJoCo with the true ones. No training.

| the planner is wrong about | 1 push (80 episodes): median miss, cm | within 2 cm | 3 pushes (20 episodes): median miss, cm | within 2 cm |
|---|---|---|---|---|
| nothing | 0.4 | 90% | 0.1 | 100% |
| weight, 1.5x up or down | 10.2 | 0% | 5.0 | 20% |
| friction, 1.5x up or down | 9.8 | 0% | 2.8 | 30% |
| center of mass, 1.5x as far out | 1.7 | 57% | | |
| center of mass, assumed in the middle | 2.2 | 48% | | |
| weight, by Part B's real misses | 10.4 | 5% | | |
| friction, Part B's default | 19.1 | 11% | | |
| all three as Part B | 32.7 | 4% | 22.6 | 5% |
| one default for everything | 52.0 | 1% | | |

**The two engines** with the same numbers, 200 moderate shoves: 0.5 cm apart in the median, 90% under 2 cm, 1% over 10 cm. MuJoCo agrees best at Drake's own friction (0.9 or 1.1 times it: 1.1 & 1.5 cm). Drake with 1 ms steps is 0.3 cm from Drake with 0.2 ms in the median (50 shoves).

**How far each arm could get, without training.** 60 episodes per engine, 6 per object, 2026-12-26, on a rented 32-core ARM machine (318 s). Before each push, a planner keeps those of its arm's worlds that explain what it has seen, so this is an *ideal use* of what each arm knows. A trained policy has to learn that. Weight guesses miss by Part B's real factors on other products. 95% intervals, objects drawn anew. % within 2 cm:

**Drake**

| arm | 1 push | 2 pushes | 3 pushes | median miss after 1, 2, 3, cm |
|---|---|---|---|---|
| 2 randomized | 3 [0, 8] | 38 [22, 53] | 72 [55, 83] | 12.9, 2.9, 0.6 |
| 2b randomized, knows the size | 3 [0, 10] | 43 [22, 65] | 85 [73, 95] | 13.6, 2.5, 0.5 |
| 3 search only | 5 [0, 10] | 42 [25, 57] | 82 [72, 92] | 12.9, 2.5, 0.7 |
| 4 randomized + test pushes | 20 [10, 30] | 82 [72, 90] | 93 [85, 100] | 3.3, 0.8, 0.4 |
| 5 calibrated | 27 [17, 37] | 82 [70, 92] | 92 [83, 98] | 3.7, 0.6, 0.5 |
| 6 true numbers | 52 [43, 62] | 92 [85, 98] | 95 [90, 98] | 1.9, 0.3, 0.5 |
| 6 true numbers minus 2 randomized | 48 [38, 58] | 53 [38, 68] | 23 [12, 37] | |
| 3 search only minus 2 randomized | 2 [-5, 8] | 3 [-10, 20] | 10 [0, 18] | |
| 3 search only minus 2b randomized, knows the size | 2 [-8, 10] | -2 [-20, 18] | -3 [-13, 5] | |
| 5 calibrated minus 4 randomized + test pushes | 7 [-5, 18] | -0 [-8, 8] | -2 [-7, 3] | |

**MuJoCo**

| arm | 1 push | 2 pushes | 3 pushes | median miss after 1, 2, 3, cm |
|---|---|---|---|---|
| 2 randomized | 3 [0, 8] | 42 [27, 58] | 92 [80, 100] | 12.7, 2.3, 0.4 |
| 2b randomized, knows the size | 2 [0, 5] | 58 [35, 78] | 93 [82, 100] | 13.8, 1.7, 0.3 |
| 3 search only | 0 [0, 0] | 38 [25, 53] | 90 [75, 100] | 13.2, 2.2, 0.4 |
| 4 randomized + test pushes | 38 [25, 50] | 95 [90, 100] | 100 [100, 100] | 2.8, 0.5, 0.3 |
| 5 calibrated | 43 [32, 58] | 98 [95, 100] | 100 [100, 100] | 2.3, 0.2, 0.2 |
| 6 true numbers | 80 [68, 92] | 100 [100, 100] | 100 [100, 100] | 1.0, 0.1, 0.2 |
| 6 true numbers minus 2 randomized | 77 [67, 87] | 58 [42, 73] | 8 [0, 20] | |
| 3 search only minus 2 randomized | -3 [-8, 0] | -3 [-23, 10] | -2 [-8, 5] | |
| 3 search only minus 2b randomized, knows the size | -2 [-5, 0] | -20 [-42, 0] | -3 [-8, 0] | |
| 5 calibrated minus 4 randomized + test pushes | 5 [-10, 18] | 3 [-3, 10] | 0 [0, 0] | |

**Seen before any scored run, & said plainly:** after 2 pushes in Drake, search only minus randomized is +3 points [-10, +20], search only minus randomized-that-knows-the-size is -2 [-20, +18], & calibrated minus randomized + test pushes is 0 [-8, +8]. So this check gives no sign that search alone helps, or that calibrating beats randomizing with the same test pushes. Test pushes help both by about 40 points.

## Time & cost

Speeds measured by the runner's own check on a 32-core ARM spot machine, $0.50 an hour (2026-12-27), next to 8 other busy processes, so rather slow. Per practice push & core, learning included: 2.23 ms with one world, 2.14 with many, 2.55 with test pushes. Drake: 89 ms per shove.

The runner's estimate from these speeds, its 20% margin included (a fit is taken to last 20 s; `bench_c30 cost` gives a rougher one without the margin):

| | trainings | hours on 32 cores | dollars |
|---|---|---|---|
| pilot | 198 | 6.0 | 2.98 |
| full, 64 boxes x 3 seeds | 1,344 | 32.6 | 16.32 |
| setup | | 0.4 | 0.20 |
| **together** | | **39.0** | **19.50** |

Gate 7's table at this price, pilot & setup included:

| boxes | 3 seeds | 5 seeds | 6 seeds |
|---|---|---|---|
| 64 | $19.50, 39 h | $30.14, 60 h | $35.46, does not fit |
| 96 | $27.48, 55 h | $43.44, does not fit | $51.42, does not fit |
| 122 | $34.27, 69 h | $54.44, does not fit | $64.65, does not fit |

With 122 boxes only $0.73 is left. Doubling the four long arms (gate 4) would bring 64 boxes & 3 seeds to about $31. **On the 64-core machine at $2.55 an hour the run no longer fits:** about $53 at these speeds. A cheaper machine changes no gate or limit, only what fits into the $35 (gate 7's table, gate 4's doubling).

**If the machine is lost,** the same command goes on from a copy of the results folder on another one. Files that are missing or cut short are made again with the same random numbers.

**Before the pilot, unscored:** `run_c30 dev` trains 3 starting policies & then arms 4 & 5 on 4 made-up boxes, with seeds & boxes nobody else uses, to see whether the starting policy reaches its 80% & whether the curves get flat. If it falls short, the learner or the practice changes, under "Changed", not the gate.

**Not included:** a report-only arm 3 with the weight guess alone (about $4.50). Decided against by the master agent.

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
- Two pushes were picked because knowing the box matters most there. With more looks the differences shrink.

## Changed

**The number of pushes, 2026-12-26.** The first version had 3 pushes. A rough check without training (`bench_c30 room`, old YCB objects) then gave 85% within 2 cm for "randomized", 88% for "search only" & 100% with the true numbers: with looks in between, every arm corrects itself. So the check is repeated for 1, 2 & 3 pushes, & **this rule was fixed & committed before that run:**

> Take the largest number of pushes for which, in Drake, arm 6 reaches at least 60% & beats arm 2 by at least 25 points. If none does, stop. How arms 3, 4 & 5 do does not count.

That Drake counts was the author's choice, made in the same commit, before the run. The result (tables under "Measured"):

| Drake | 1 push | 2 pushes | 3 pushes |
|---|---|---|---|
| arm 6, % | 52 | **92** | 95 |
| arm 6 minus arm 2, points | 48 | **53** | 23 |
| passes | no, the ceiling is too low | **yes** | no, too little room |

**So: 2 pushes.** What this means for the claim: it is about tasks with one look & one correction. With several looks a robot corrects itself, & knowing the object beforehand matters less (3 pushes: 23 points of room instead of 53). With a single push even the true numbers are not enough in another engine.

**Drake's contact setting, 2026-12-26,** before any scored run & before any result of the repeated room check was seen. `payoff/shove_drake.py` first used Drake's "lagged" contact. For light boxes at speed it gave table friction far beyond the limit (seen: 167 N sideways with 27 N pressing down, friction 0.236), so a box that should slide 60 cm stopped after 10. It came to light when the fit was tried on old YCB objects & its answers on Drake films were up to 11 times off. Now "similar". Chosen by the friction limit, not by any score:

| 20 test pushes on 4 YCB objects | friction beyond the limit, N s per push: median, worst | ms per push |
|---|---|---|
| lagged, 1 ms steps | 0.057, 2.98 | 45 |
| lagged, 0.2 ms | 0.004, 0.035 | 214 |
| **similar, 1 ms** | **0, 0** | **25** |
| similar, 0.2 ms | 0, 0 | 105 |
| sap, 1 ms | 0, 0 | 26 |

"sap" keeps to the limit too; "similar" was taken because its method is less like MuJoCo's. All Drake numbers in this file were measured again with it: the gap between the engines went from 1.1 to 0.5 cm in the median (200 shoves). A test now checks the friction limit in every step.

**Arm 5's fit, 2026-12-26.** The first version searched once, with 300 tries. On old YCB objects that often got stuck: for a Rubik's cube the true numbers explained the filmed pushes far better (259) than the fit's answer did (3,334; lower is better). So the five test pushes say enough, & they stay as they are, for arms 4 & 5 alike; the search was the problem. Now it starts from 6 points drawn from arm 2's ranges & keeps the best match. Chosen on 10 old YCB objects, 2 draws each, by how close the numbers come to the truth. No policy & no box of the experiment was involved. Gate 6 is unchanged.

| search | weight & weight x friction within 15%, MuJoCo films | Drake films | mean abs log error of weight, Drake | seconds per box |
|---|---|---|---|---|
| first version: 1 start, 300 tries | 7 of 10 (1 draw each) | 6 of 10 | 0.15 | 1.5 |
| 1 start, 300 tries, polished (C8) | 15 of 20 | 13 of 20 | 0.18 | 1.5 |
| 3 starts | 19 of 20 | 18 of 20 | 0.07 | 4.5 |
| **6 starts** | **20 of 20** | 17 of 20 | 0.09 | 9 |
| 3 starts, 600 tries | 19 of 20 | 17 of 20 | 0.09 | 9 |
| 1,000 random worlds, then the best 4 searched on | 19 of 20 | 15 of 20 | 0.10 | 11 |

The differences between the last four are within luck. The rough check under "Measured" used the first version for its arm 5, so it may have been a little too hard on arm 5.

**The size of the full run, 2026-12-26,** before the pilot: gate 7 may now take a larger size if the price allows. Decided from spreads & price only.

**Practice, 2026-12-27.** Every arm now practises 1 million pushes. Before, arms 1, 5 & 6 had 250,000, since they practise in one world or nearly one. Decided from the unscored `dev` run on 4 made-up boxes & 3 seeds, before any scored run:

- The starting policies reach 99, 98 & 99% on 500 fresh targets, so gate 0's 80% is no worry.
- **Arm 5 was still learning at 250,000.** Its curve, % within 2 cm in practice, mean of 12 trainings: 23.6, 56.8, 69.4, 73.6, 79.4, 80.7, 81.7, 83.9, 86.2, 86.6. The last two checks are 3.6 points above the two before; gate 4 allows 3, & would have stopped the pilot.
- With equal practice, "arm 5 got less practice" can't explain a result either.

Gate 4 & its limit are unchanged.
