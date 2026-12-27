# C28: is "shove & slide" a fair test of the calibration layer? (plan & rules)

Written by Titanicspike, 2026-12-26; agreed by Caleb the same day, unchanged. Written before any C28 code & before anything is run. Commit it before the code. **Everything here is simulated.** No policy training, no AWS, no paid API calls, no arm bought, nothing measured by hand.

**Why.** The plan is to train the same robot brain in uncalibrated, randomized & calibrated simulation, then compare them on a real SO-101 arm. That only tests this project if the task depends on what the project calibrates: **friction, mass & center of mass**. Can stacking barely does. C24's pushing does, but its pusher applies a chosen *force*, while the SO-101's motors go to a chosen *position*. A position-driven hand may hide mass.

**Question.** With an SO-101 shoving a lopsided box so that it slides to a target, how much success is lost when each number is wrong, & does calibration-sized accuracy win it back?

**Known before writing this:** the results of C3, B23, C10, C16, C22 & C24, & the specs below. Nothing here has been run.

## The task

One box at rest on a table. The hand shoves it once, stops, & the box slides on alone. **Success: at rest within 2 cm & 15 degrees of the target.** A box that tips over 30 degrees or ends 1 m off counts as a failure.

A shove has three settings: direction, sideways offset & strength. Strength is hand speed, spring compression or force, depending on the pusher.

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

A planner (C3's search, 64 candidates x 4 rounds) picks the shove in a world built from the *believed* numbers. The shove is then made in the *true* world. No learning is needed to see what a wrong number costs. Same boxes, targets & noise in every row, so comparisons are paired.

| row | the planner believes |
|---|---|
| **truth** | all numbers right: the ceiling |
| **mass wrong** | mass x1.5 or /1.5, half each |
| **friction wrong** | friction x1.5 or /1.5, half each |
| **center wrong** | center of mass in the middle of the box |
| **all wrong** | the three together: stands for uncalibrated |
| **all close** | mass & friction 10% off, up or down; center of mass 5% of the side off in a random direction: stands for calibrated |
| **randomized** | 16 worlds spread around "all wrong" (mass & friction by a log std of 0.4, center of mass by 14% of the side), & the shove that does best on average |

**Why these sizes.** x1.5 is C3's mass error & close to what Part B's guesses miss by; for friction it is an error of 0.05 to 0.23, mostly kinder than the mean errors of 0.17 to 0.20 found on measured pairs. A centered guess is what the pipeline uses today. 10% is A22's "good enough" bar. The 5% is a guess.

**"Randomized" is a stand-in.** A trained policy may cope with a spread of worlds better than this planner does.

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

**Rule 4. It could beat randomization.** "All close" beats "randomized" by at least 10 points, with the interval's lower end above 0. This is the comparison that counts: beating bad numbers is easy.

A pusher **passes** if rules 1, 3 & 4 hold & friction & center of mass both matter. If mass matters too, it is a **full pass**.

**One extension.** If a rule 2 verdict is unclear for P1 or P2, 100 fresh boxes are added once, for all its rows, & everything is judged again on all 200. Still unclear then counts as "not shown to matter".

## What we do with the answer

The first line that fits is the decision.

| result | decision |
|---|---|
| P1 full pass | Use the plain arm. Go on to the training experiment, in simulation |
| P2 full pass | Use the spring. Before that, check that one can be built |
| P1 or P2 passes, but not for mass | Use it (P1 if both pass), & claim friction & center of mass only. **Do not say the experiment tests mass** |
| Neither passes | Don't train on this task & don't buy an arm for it. Report which rule failed, then pick another task under new rules |

Even a full pass does **not** mean buying the arm. That waits until calibrated training beats well-trained randomization in simulation.

## Also reported, deciding nothing

- **Two shoves with a look between:** truth, all wrong, all close & randomized, for P1 & P2. If a second look wipes out the gap, the training experiment must use one shove.
- **No shove noise, & twice as much.** This says how repeatable the real arm must be.
- Median distance & angle error, lost boxes, & drops split by light & heavy boxes.
- How often P1 hits its torque or speed limit.

**Guess, stated now:** P1 passes for friction & center of mass, with mass unclear or not mattering. P2 is a full pass. Rule 4 is the one most likely to fail.

## Work & compute

1. Build P1 & P2; reuse P3, the planner & the noise from `payoff/`.
2. Tests: "all wrong" with zero error equals "truth" exactly; a sliding box stops where the friction formula says; the motor never exceeds its torque-speed line; every target is hit when its own shove is replayed without noise.
3. Development on 10 boxes that are not scored, to make the arm move properly & to time the run. The task, error sizes & rules above do not change.
4. **One scored run**; crash fixes only, each stated.
5. Results in `RESULTS.md`, whatever they are.

CPU only, on Titanicspike's machine; the GPU is not touched. Rough expectation: a few hours, **not timed**. If step 3 predicts over 12 hours, use 60 boxes instead of 100 & say so.

## Limits, stated now

- **MuJoCo on both sides.** This shows what is at stake if the numbers are wrong, not that a real arm will behave this way.
- **The robot is known exactly,** which is kind to calibration. Real motor errors come on top.
- **It assumes calibration gets within 10%.** It does not show that an SO-101 can: if mass hardly shows in the task, it hardly shows in test pushes with the same hand either.
- **Plain boxes with invented numbers.** The real test needs objects whose data is online, by the project's rule (YCB is the first choice), & some of those must be lopsided. A pass here must be repeated on their scans.
- A win on this task would show that calibration helps **where physics matters**, not that it helps robots in general. Stacking can stay as a second task to show the other side.
- Seven rows, four pushers, no correction for many comparisons.
