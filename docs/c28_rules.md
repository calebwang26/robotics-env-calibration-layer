# C28: is "shove & slide" a fair test of the calibration layer? (plan & rules)

Written by Titanicspike, 2026-12-26; agreed by Caleb the same day, then amended the same day after a review (see "Amendment" at the end). Written & amended before any C28 code & before anything is run. Commit it before the code. **Everything here is simulated.** No policy training, no AWS, no paid API calls, no arm bought, nothing measured by hand.

**Why.** The plan is to train the same robot brain in uncalibrated, randomized & calibrated simulation, then compare them on a real SO-101 arm. That only tests this project if the task depends on what the project calibrates: **friction, mass & center of mass**. Can stacking barely does. C24's pushing does, but its pusher applies a chosen *force*, while the SO-101's motors go to a chosen *position*. A position-driven hand may hide mass.

**Question.** With an SO-101 shoving a lopsided box so that it slides to a target, how much success is lost when each number is wrong, & does calibration-sized accuracy win it back?

**Known before writing this:** the results of C3, B23, C10, C16, C22 & C24, & the specs below. Nothing here has been run.

## The task

One box at rest on a table. The hand shoves it once, stops, & the box slides on alone. **Success: at rest within 2 cm & 15 degrees of the target.** A box that tips over 30 degrees or ends 1 m off counts as a failure.

A shove has three settings: direction, sideways offset & strength. Strength is hand speed (P1), spring compression (P2), force (P3) or how far the hand travels (P4, always at 5 cm/s).

**Targets.** For each target, a random shove is simulated with the true numbers & no noise, & the place & angle where the box stops become the target. So every target can be reached. It is kept if the box moved 10 to 22 cm, turned at most 45 degrees, & covered at least half the distance after the hand let go. Targets are drawn per pusher.

**Boxes.** 100 for the score, 4 targets each: 400 episodes per pusher & row.

| | range |
|---|---|
| sides | 8 to 14 cm, height 4 to 6 cm; touched 2 cm above the table |
| mass | 0.05 to 0.4 kg, log scale |
| friction with the table | 0.15 to 0.45 |
| center of mass | up to 25% of the side from the middle each way, at least 10% in one direction |

Boxes needing over 1 N to keep sliding (friction x mass x 9.81) are redrawn, so the spring below can move them.

**Noise, in every row.** The look at the box is off by sd 2 mm & 1 degree (C24's). Each shove differs from what was asked by sd 3% in strength, 1 degree in direction & 1 mm in offset. **The shove noise is a guess**; nobody has measured it on an SO-101.

## Pushers

| | what it is | role |
|---|---|---|
| **P1 arm** | the SO-101's hand sweeps along a line & stops | candidate |
| **P2 spring** | the arm carries a spring-loaded plate & releases it | candidate |
| **P3 force** | C24's pusher: a chosen force for 0.2 s | control: mass & friction must matter |
| **P4 slow path** | a hand that follows its path exactly, at most 5 cm/s. Its targets skip the "slides on alone" condition | control: mass must *not* matter |

**P1** uses the official [SO-101 MuJoCo model](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101) for geometry, masses & rotor inertia, but not its motor limits: it allows 3.35 Nm at any speed. Feetech lists [19.5 kg cm (1.91 Nm) & 52 rpm at 7.4 V](https://www.feetechrc.com/en/2020-05-13_56655.html). C28 lets torque fall in a straight line from 1.91 Nm at rest to zero at 52 rpm (5.4 rad/s). Feetech's page calls the 52 rpm "stall speed"; it is read here as the no-load speed.

What that means, one joint sweeping at 25 cm reach, worked out by hand:

- Top hand speed is about 1.4 m/s. Sliding 15 cm needs 0.66, 0.94 or 1.15 m/s at friction 0.15, 0.3 or 0.45. So the shove looks possible, without much to spare.
- The rotor's inertia alone acts like about 0.45 kg at the hand, close to the heaviest box. So mass **may** show on this arm after all. That is what the run decides.

**P2:** 80 N/m, up to 6 cm of compression, a 30 g plate: at most 4.8 N & 0.14 J. Compressing it takes about 63% of one motor's stall torque at 25 cm reach. This is a design on paper; nothing has been built.

A constant motor delay is left out: it only moves the shove in time, & the box is waiting at rest.

## Rows

A planner (C3's search, 64 candidates x 4 rounds) picks the shove in a world built from the *believed* numbers. The shove is then made in the *true* world. No learning is needed to see what a wrong number costs.

**What the planner aims for,** in every row: the lowest log(1 + the larger of distance / 2 cm & angle / 15 degrees), averaged over its worlds where it has several. That is the success rule made smooth. C3's own cost (distance plus a small penalty for turning) is not used, because it aims at something else than what is scored. The log keeps a few worlds with a lost box from deciding the average.

**Directions of the errors.** Mass & friction can be wrong the same way or opposite ways, & opposite errors partly cancel: a box believed too heavy but too slippery gets nearly the right shove. So nothing is left to luck: each box's 4 targets take the 4 combinations (both up, both down, & the two opposite ones), in every row with a wrong mass or friction.

Same boxes, targets & noise in every row, so comparisons are paired.

| row | the planner believes |
|---|---|
| **truth** | all numbers right: the ceiling |
| **mass wrong** | mass x1.5 or /1.5, two targets each |
| **friction wrong** | friction x1.5 or /1.5, two targets each |
| **center wrong** | center of mass in the middle of the box |
| **all wrong** | the three together: stands for uncalibrated |
| **all close** | mass & friction 10% off, up or down; center of mass 5% of the side off in a random direction: stands for calibrated |
| **randomized** | 16 worlds spread around "all wrong" (mass & friction by a log std of 0.4, center of mass by 14% of the side), & the shove that does best on average. It sees no test shoves |
| **fitted** (P1 & P2 only) | one best set of numbers, fitted to 5 test shoves by `payoff/calibrate.py`'s `MapCalibrator`, starting from "all wrong" |
| **randomized + tests** (P1 & P2 only) | 16 worlds that explain *the same* 5 test shoves, starting from the spread of "randomized" & found by C22's method (`payoff/posterior.py`), & the shove that does best on average over them |

**The test shoves.** 5 per box, the same for both rows: random shoves with that row's pusher, drawn like the ones that make the targets, in the true world with all the noise above. Both rows see the same film of the box's path, as `payoff/calibrate.py` records it, with the same camera error.

**Kept even between the two rows:** both are told the same starting guess & how unsure it is (the spread of "randomized"), so both weigh it in (`payoff/posterior.py` treats every value as equally likely today, so that has to be added). Both may simulate 500 sets of numbers per episode for the test shoves. Planning over 16 worlds costs 16 times the simulation of planning in one, & C22 found that more simulation helps by itself, so "fitted" gets 16 times as many candidate shoves.

**Why these sizes.** x1.5 is C3's mass error & close to what Part B's guesses miss by; for friction it is an error of 0.05 to 0.23, mostly kinder than the mean errors of 0.17 to 0.20 found on measured pairs. A centered guess is what the pipeline uses today. 10% is A22's "good enough" bar. The 5% is a guess.

**Why the last two rows.** "Randomized" makes one blind shove, so it cannot learn anything about the box, while calibration rests on test shoves. Beating it is a low bar. The fair opponent gets the same test shoves; C24's pilot had such a policy (its arm 4) & called it "the opponent to get right". **As a planner, this opponent is itself a form of calibration:** it keeps many plausible sets of numbers where "fitted" keeps the best one. So the comparison asks which way of using test shoves is better, not whether using them helps.

**Both "randomized" rows are stand-ins.** A trained policy may cope with a spread of worlds better than the first, & may use the test shoves worse than the second, which is told how to use them & does not have to learn it.

## Pass/fail rules, fixed now

"Drop" = success with the truth minus success in that row, in percentage points. Intervals are 95%, from 4,000 bootstrap draws over boxes, seed 0.

**Rule 0. The setup works.** P3: mass & friction both "matter" by rule 2. P4: mass "does not matter". If either fails, something is wrong with the setup: no verdict, find out why.

**Rule 1. The task can be done.** Success with the truth is at least 70%.

**Rule 2. Each number matters,** judged separately for mass, friction & center of mass:

| verdict | drop |
|---|---|
| **matters** | at least 15 points, & the interval's lower end above 5 |
| **does not matter** | the interval's upper end below 10 |
| **unclear** | anything else |

**Rule 3. Calibration could fix it.** "All close" beats "all wrong" by at least 20 points, with the interval's lower end above 10.

**Rule 4. It could beat blind randomization.** "All close" beats "randomized" by at least 10 points, with the interval's lower end above 0.

A pusher **passes** if rules 1, 3 & 4 hold & friction & center of mass both matter. If mass matters too, it is a **full pass**.

**The method check** judges our method, not the task, so it does not decide whether a pusher passes. "Fitted" minus "randomized + tests":

| interval | meaning |
|---|---|
| lower end above -10 points | one best guess holds up |
| anything else | not shown to hold up: improve the method before the training experiment, starting with C22's set of plausible numbers |

It asks for "not worse", not for a win, because both rows know the same things. If "fitted" is ahead by at least 10 points with the interval above 0, say so. Otherwise **do not say that calibration beats randomization**: say that it beats *blind* randomization.

**One extension.** If a rule 2 verdict is unclear for P1 or P2, 100 fresh boxes are added once, for all its rows, & everything is judged again on all 200. Still unclear then counts as "not shown to matter".

## What we do with the answer

The first line that fits is the decision.

| result | decision |
|---|---|
| P1 full pass | Use the plain arm. Go on to the training experiment, in simulation |
| P2 full pass | Use the spring. Before that, check that one can be built |
| P1 or P2 passes, but not for mass | Use it (P1 if both pass), & claim friction & center of mass only. **Do not say the experiment tests mass** |
| Neither passes | Don't train on this task & don't buy an arm for it. Report which rule failed, then pick another task under new rules |

Even a full pass does **not** mean buying the arm. That waits until calibrated training beats well-trained randomization in simulation. **The training experiment must include a randomized policy that sees the same test shoves.**

## Also reported, deciding nothing

- **Two shoves with a look between:** truth, all wrong, all close & randomized, for P1 & P2. If a second look wipes out the gap, the training experiment must use one shove.
- **No shove noise, & twice as much.** This says how repeatable the real arm must be.
- **"All wrong" & "all close" split by direction:** mass & friction wrong the same way, & opposite ways.
- **How far off "fitted" is** in friction, mass & center of mass. This says whether the 10% & 5% assumed for "all close" are within reach of each pusher.
- Median distance & angle error, lost boxes, & drops split by light & heavy boxes.
- How often P1 hits its torque or speed limit.

**Guess, stated now:** P1 passes for friction & center of mass, with mass unclear or not mattering. P2 is a full pass. Rule 4 is the one most likely to fail. *(Titanicspike's, made before the amendment, about rule 4.)* The reviewer's guess for the method check: about equal, for both pushers.

## Work & compute

1. Build P1 & P2; reuse P3, the planner's search (with the aim above), `payoff/calibrate.py`, `payoff/posterior.py` & the noise from `payoff/`.
2. Tests: "all wrong" with zero error equals "truth" exactly; a sliding box stops where the friction formula says; the motor never exceeds its torque-speed line; every target is hit when its own shove is replayed without noise; the 4 directions of error are equally common; "fitted" & "randomized + tests" are given identical test shoves.
3. Development on 10 boxes that are not scored, to make the arm move properly & to time the run. The task, error sizes & rules above do not change.
4. **One scored run**; crash fixes only, each stated.
5. Results in `RESULTS.md`, whatever they are.

CPU only, on Titanicspike's machine; the GPU is not touched. Rough expectation: a few hours, **not timed**. The two rows with test shoves cost most: 2,500 simulated shoves an episode for the fit alone, against 256 for a plain planning step. If step 3 predicts over 12 hours, cut in this order until it fits, & say so: (1) the "two shoves" & "no noise / twice as much" reports, to 30 boxes; (2) sets of numbers per episode from 500 to 300, for both rows; (3) boxes from 100 to 60.

## Limits, stated now

- **MuJoCo on both sides.** This shows what is at stake if the numbers are wrong, not that a real arm will behave this way.
- **The robot is known exactly,** which is kind to calibration. Real motor errors come on top.
- **Rules 3 & 4 assume calibration gets within 10%.** Only "fitted" tests it, in simulation: if mass hardly shows in the task, it hardly shows in test pushes with the same hand either.
- **Plain boxes with invented numbers.** The real test needs objects whose data is online, by the project's rule (YCB is the first choice), & some of those must be lopsided. A pass here must be repeated on their scans.
- A win on this task would show that calibration helps **where physics matters**, not that it helps robots in general. Stacking can stay as a second task to show the other side.
- Nine rows, four pushers, no correction for many comparisons.

## Amendment, 2026-12-26, before any code

From the master agent's review & Titanicspike's reply. Nothing in C28 had been built or run. No earlier threshold, error size or noise size changed.

1. **A fair opponent:** the rows "fitted" & "randomized + tests", & the method check. Rules 1 to 4 & what counts as a pass are as first agreed.
2. **Error directions balanced** instead of drawn, & reported apart.
3. **Spelled out:** what the planner aims for, & what "strength" means for P4.
4. **From Titanicspike:** the method check does not decide whether the task is good; both rows are told the same & see the film; what gets cut first if time runs short.

What prompted 1 & 2 was a rough calculation of sliding distance alone (no angle, offset or center of mass; hand & spring treated as simple masses). Share of shoves within 2 cm, plain arm / spring: calibrated within 10% 78 / 71%, blind randomization 18 / 24%, randomization after one test shove 91 / 91%. With the spring, "all wrong" gave 84% where the errors were opposite & 0% where they were not. **These are not results,** only reasons to change the rules.

## Settled in development, 2026-12-26, before the scored run

Step 3 of the work plan, on the 10 boxes that are never scored. No threshold, error size, noise size or row above changed. **Two kinds of entries: choices the rules had left open, made before those boxes were run, & one setting tuned on those boxes.**

**Left open by the rules, now fixed** (`payoff/shove.py`, `payoff/bench_c28.py`):

- **Where the arm shoves.** The box lies 25 cm in front of the arm's turning axis, at any starting angle. Shoves go sideways past the arm, at most 15 degrees towards it & 40 degrees away from it, because the hand needs room to speed up. The same for all four pushers.
- **How the hand moves.** It speeds up at 5 m/s^2 over up to 16 cm, holds its speed from 1 cm before to 3 cm after the expected touch, & brakes at 8 m/s^2. Where the motors cannot follow, the hand lags behind. Asked-for speeds go from 0.3 to 1.25 m/s; about 1.1 m/s is the most it reached.
- **The motor's straight line** is exact when the motor drives. When it brakes, the same formula gives more than the torque at rest (up to 3.3 Nm seen), while the hand slows down.
- **All pushers touch with the same round nose** (1.5 cm radius), also the spring's "plate", so that direction & offset mean the same for each. Only the nose can touch the box: the rest of the arm passes through it.
- **The simulation step** is 2.5 ms. A 4 times smaller one moves the arm's landings by up to 5% of the distance. Both worlds use the same step.

**The errors both rows with test shoves assume** (the gap Titanicspike raised on [#110](https://github.com/calebwang26/robotics-env-calibration-layer/pull/110)). "Fitted" would have assumed camera noise only, "randomized + tests" also a 10% simulator error & a factor of 3. Now both use C22's form: camera noise & 10% of the distance moved, times one factor. The 10% stands in for the shove noise. C22's factor of 3 made both too sure of themselves, so it was set again in C22's way: how often the middle 80% of the cloud holds the truth, over both pushers & all four numbers. Success rates were not used to choose.

| factor | arm: friction, mass, center x, y | spring: the same | all |
|---|---|---|---|
| 3 (C22's) | 45, 30, 52, 42% | 57, 52, 42, 52% | 47% |
| 5 | 62, 45, 55, 57% | 82, 75, 62, 72% | 64% |
| **8 (used)** | 80, 55, 75, 82% | 80, 65, 82, 95% | 77% |
| 12 | 78, 57, 80, 78% | 70, 65, 90, 95% | 77% |

Still too sure about mass on the arm.

**Seen before the scored run,** with the factor still at 3, on 40 episodes a row. Not results: plain arm, truth 65%, drops for mass / friction / center of mass -2.5 / 57.5 / 32.5 points; spring, truth 75%, drops 65 / 62.5 / 40 points; rule 0 held.

**Time:** about 61 minutes of one core per box over all four pushers, so about 8.6 hours for 100 boxes on 12 processes. Under 12 hours, so nothing is cut.
