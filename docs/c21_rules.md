# C21: rules for the fresh run

Written & committed before any of its realities was fitted, run or looked at. Code: `payoff/force_cal.py` (the sensor & the fit), `payoff/bench_c21.py` (the run); the decision is computed by its `decide`. One run on one machine; afterwards only crash fixes, each stated.

**Question:** the robot calibrates an object from 5 test pushes. If it also reads the force it applies, do the object's numbers get better, & do planned pushes land closer?

Not A22's question: there a gantry follows a path & a trained editor calibrates boxes. Here the pusher is commanded by force, on scanned objects, fitted by CMA-ES. Everything is simulated.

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

"Good sensor, 1 more world": reading off the real mass costs one more simulated world after the search. It does not change the plan.

## Seen before this file

@@SEEN@@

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
| *not shown* | no sensor is asked for on account of landing. If the interval stays below 1 cm, a gain worth the hardware is ruled out; if not, the report must say it is open |

In each case, if secondary 1 is *closer*, the report says that a sensor makes the object's real mass more accurate, & `measured_mass` is the number to state when a sensor is there. That does not change the plan.

About the loss: it becomes the default calibration for new work if secondary 2 is *closer* in random & not *farther* in near. Otherwise today's stays. Existing benchmarks keep theirs either way.

## What the run can show, & what is likely

@@POWER@@

## Limits

- The realities are MuJoCo with the fit's own equations; the objects are not new; the sensor's numbers are assumed, not measured. No drift within a push, no lag between force & camera, no vibration, no sideways bending. A real rig has all of these.
- `ROBOT_SCALE` is 5% for every robot. If a robot fit is much further off (25% once in C20), the force is pulled against the camera.
- In near realities where the guard keeps C6's robot, the robot's errors are not one common factor, & "the mass to plan with" is only roughly defined.
