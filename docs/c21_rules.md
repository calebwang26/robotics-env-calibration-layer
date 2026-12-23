# C21: rules for the fresh run

Written & committed before any of its realities was fitted, run or looked at. Code: `payoff/force_cal.py` (the sensor & the fit), `payoff/bench_c21.py` (the run); the decision is computed by its `decide`. One run on one machine; afterwards only crash fixes, each stated.

**Question:** the robot calibrates an object from 5 test pushes. If it also reads the force it applies, do the object's numbers get better, & do planned pushes land closer?

This is not A22's question: there a gantry follows a path & a trained editor calibrates boxes. Here the pusher is commanded by force, on scanned objects, fitted by CMA-ES. Everything is simulated.

## What a force reading can tell

Multiply the pusher's mass & damping, the motor's gain & the object's mass all by one factor: every motion stays the same (tested in MuJoCo, equal up to rounding). Only the contact force changes, by that factor. So:

- **The camera alone gives the object's mass relative to the robot.** A robot calibrated 5% too heavy makes the object come out 5% too heavy. C20's robot fits miss mostly in exactly this way: in the 17 development realities mass, damping & gain are off together, by up to 9%.
- **That error does not hurt the landing,** because plans are made with the same wrong robot. So a sensor can correct the object's real mass without landing any closer.
- **A fit that trusted both the sensor & the robot would be pulled to the wrong mass for planning.** So the predicted force may be off by a common factor 1 + e, with e known to be small: the sensor's scale error & 5% for the robot (`ROBOT_SCALE`, set from C20). The plan uses the relative mass; the real mass reported (`measured_mass`) adds the robot's share of e.
- What is left for the landing is indirect: another view of the same push, which may steer the search away from wrong answers.

## The sensor

The horizontal contact force between pusher & object, averaged over each camera frame's 8 time steps (0.04 s). Errors are Gaussian:

| | per frame & direction | zero offset, per push | scale error, per episode |
|---|---|---|---|
| good | 0.02 N | 0.02 N | 1% |
| bad | 0.1 N | 0.1 N | 5% |

"Good" takes A22's assumed numbers for a 20 N load cell (`docs/a22_rules.md`, branch `a22-gantry-force`); A22's 0.02 N is per sample, here it is per frame, which is more careful. "Bad" is 5 times worse in everything. Both levels share the same luck, so they differ only in size.

## The fits

All start from the same estimate, see the same 5 random pushes & simulate the same number of worlds (304 parameter sets, each through all 5 pushes).

| row | score |
|---|---|
| true numbers | no fit: the object's true mass, friction & center of mass |
| today's fit | C6's: mean squared path error |
| noise units, no force | each push's film in units of the camera's noise, per push `n/2 log(1 + mean squared misfit)`, so one push the simulator cannot match does not outvote the others (as in the robot's fit, C18) |
| good sensor | the same, plus each push's impulse in units of the sensor's noise |
| bad sensor | the same with the bad sensor |

**The impulse, not single frames.** Contact starts with small bounces. Even with the right numbers single frames are off by 0.1 to 1 N, because a bounce falls in one frame or the next; the force summed over a push is off by about the sensor's noise. So per push the force of the first 0.6 s is summed, after taking off the mean of the last 0.4 s (which removes the zero offset).

Reading off the real mass costs one more simulated world after the search. It does not change the plan.

## Seen before this file

The method was developed only on 17 realities already seen (near 0, 1, 2, 4, 5, 6 & random 302 to 304, 306 to 313), with C20's saved robot fits & the `defaults` start (no Part B, whose files are private).

- **First look** (34 episodes, numbers only): the plain sum of squared noise units was no better than today's loss (mean friction error 30% against 21%), the logarithmic one was (10%). Impulse & single frames gave about equal numbers.
- **Second look** (102 episodes, with landing): single frames gave slightly better numbers than the impulse (mean mass error 8.4% against 10.6%) & no better landing (7.7 against 5.9 cm, not shown). The impulse was kept, because a real sensor lags & rings. A version that trusts the robot's scale fully gave a worse mass (13.6%).
- **Final form** (289 other episodes: every object in every one of the 17 realities, mean over all):

| fit | real mass off | mass to plan with off | friction off | open-loop, cm | closed-loop, cm |
|---|---|---|---|---|---|
| true numbers | | | | 4.4 | 1.5 |
| today's | 24.5% | 24.1% | 21.5% | 7.4 | 3.6 |
| noise units, no force | 16.7% | 16.3% | 12.0% | 6.0 | 2.8 |
| good sensor | 12.4% | 15.9% | 12.0% | 5.9 | 2.2 |
| bad sensor | 14.7% | 15.7% | 11.9% | 6.7 | 2.6 |

| first minus second (objects & realities together) | real mass | mass to plan with | open-loop, cm | closed-loop, cm |
|---|---|---|---|---|
| no force - good sensor | 4.3 [-0.3, 10.4] | 0.4 [-4.0, 6.0] | 0.2 [-1.8, 2.9] | 0.6 [-0.6, 2.7] |
| today's - no force | 7.8 [0.6, 15.0] | 7.8 [0.6, 15.0] | 1.3 [-1.6, 4.5] | 0.8 [-2.0, 3.6] |

This is the pattern the first section predicts: the force moves the real mass, not the mass to plan with. In about a third of the fits, with or without force, the true numbers score better than the answer: there the search ran out of worlds, which no sensor repairs.

Of random 500 to 539 & near 30 to 49: nothing was fitted, run or looked at. The tests check only their names, seeds & episode numbers.

## The run

- **Realities, shared with C22:** `random 500` to `539` (Benchmark v2's ranges) & `near 30` to `49` (mass, damping & gain each within 10% of C6's). Scored apart.
- **Robot:** C20's fit with its guard, the surface put back to C6's: what `robot_id.robot_to_plan_with` returns, from the same kit recordings as C20's run.
- **Objects:** the same 17 that slide, each once per reality, with a new friction & target (episode numbers 500 to 559 of `bench_v2.seeds_of`).
- **Start:** Part B's estimate + 5 random pushes. The five rows above.

## Main comparison (one)

**Open-loop landing error in the random realities, "noise units, no force" minus "good sensor"** (lost counts 1 m; positive: the sensor lands closer). Judged by the 95% interval that draws objects & realities anew together (C19's `both`, 10,000 draws): *closer* if it lies above 0, *farther* if below, else *not shown*. The first row is not today's fit, so that a gain of the new loss is not credited to the sensor.

Landing & not the numbers, because landing is what a sensor would have to pay for.

**Secondary, stated beforehand, not corrected for their number:**
1. The error of the object's real mass, |ln(found / true)|, for the same two rows.
2. Today's fit against "noise units, no force", open-loop landing: is the loss worth changing by itself?
3. Bad sensor against no force, & against the good one.

Reported & deciding nothing: friction, friction x mass, the mass to plan with, center of mass, closed-loop landing, medians, lost episodes. "The mass to plan with" is scored against the true mass times the robot's own scale error, since that is the number that lands well.

## What is adopted

About the force:

| main comparison | outcome |
|---|---|
| *closer* in random & not *farther* in near | the force joins the default calibration wherever a sensor is there |
| *farther* in random or in near | the force must not be used for planning |
| *not shown* | no sensor is asked for on account of landing. If the interval stays below 2 cm, the size this run can detect, such a gain is ruled out; if not, the report must say it is open |

In each case, if secondary 1 is *closer*, the report says that a sensor makes the object's real mass more accurate, & `measured_mass` is the number to state when a sensor is there. That does not change the plan.

About the loss: it becomes the default calibration for new work if secondary 2 is *closer* in random & not *farther* in near. Otherwise today's stays. Existing benchmarks keep theirs either way.

## What the run can show, & what is likely

Simulated from the 11 random development realities (& all 17), split into object, reality & leftover parts, judged by the rule above. Rough: 11 realities & another start than the real run's.

| true gain of the sensor, open-loop | 1 cm | 1.5 cm | 2 cm | 3 cm |
|---|---|---|---|---|
| found | 20% | 40 to 55% | 60 to 85% | over 95% |

So the run can detect about **2 cm**. The interval will reach about 1.5 cm to each side. If the sensor truly gains nothing, a gain of 2 cm is ruled out about 3 times in 4, one of 1 cm only about 1 time in 5.

**What I expect:**
- **Main: *not shown*,** with a gain between -0.5 & 1 cm.
- **Real mass: a few % more accurate** with the good sensor. A difference of 4 points is found 55 to 70% of the time, so this too can end as *not shown*. Part B's start is better than `defaults`, which may shrink all differences between fits.
- **The loss: about 1 cm closer than today's,** found only 10 to 20% of the time, so today's loss will probably stay by these rules.
- The bad sensor: no difference shown to either neighbour.

## Limits

- The realities are MuJoCo with the fit's own equations; the objects are not new; the sensor's numbers are assumed, not measured. No drift within a push, no lag between force & camera, no vibration, no sideways bending. A real rig has all of these.
- `ROBOT_SCALE` is 5% for every robot. If a robot fit is much further off (25% once in C20), the force is pulled against the camera.
- In near realities where the guard keeps C6's robot, the robot's errors are not one common factor, & "the mass to plan with" is only roughly defined.
