# A22: can the editor work on a gantry rig with a force sensor? (simulated rig) (rules)

Written & committed before any training & before anything is scored. Tracker item A22 (Titanicspike). No paid API calls, no physical measuring. **Everything is simulated**; no rig exists yet. The engraver taken as the model is the Comgrow Z1; see "The engraver" for which numbers come from its documents & which are assumed.

**Why.** The planned real test is a modified laser engraver: its XY gantry pushes an object along a commanded path, & a load sensor on the push axis records the force. That differs from both editors we have. A17's commands a force; A12's follows a path but reads no force, & on real pushes it lost to a good friction guess. A22 asks: **from path-driven pushes, does a force reading let the editor recover mass & friction, & how good must the gantry & sensor be?** The answer should come before the hardware is chosen.

**The physics behind the design.** A steady push needs a force of about friction x mass x g, which gives only the product. Mass appears by itself in the extra force while accelerating. The object leaves the pusher & coasts only if the pusher stops harder than friction x g; a gantry that brakes at 3 m/s^2 never releases an object with friction above 0.31, & at the Z1's speeds the slide is only millimetres. So coasting will tell little, & the gantry's acceleration may decide whether mass & friction can be separated.

## The engraver (Comgrow Z1)

| | value | source |
|---|---|---|
| working area | 400 x 400 mm | COMGO Z1 manual V1.1 |
| machine | 575 x 575 x 205 mm, 5 kg, aluminium frame, belt-driven, 42 x 34 mm steppers | same |
| control | GRBL over USB, 115,200 baud | same |
| top speed | 10,000 mm/min (0.167 m/s); one review says 5,000 | retail manuals & a review, from search summaries; not checked on a machine |
| acceleration | **not found** | assumed 0.5 to 3 m/s^2; read `$120` & `$121` with `$$` |
| which part moves | the laser carriage in x, the whole x beam in y | assumed from the parts list; check on the machine |

Manual: https://drucktipps3d.de/wp-content/uploads/2022/02/COMGO-Z1-manual-V1.1.pdf. Pushes go along x, moving only the carriage. The machine has a tilt & movement detector (`$33`) that a push might trip.

## The rig (`payoff/gantry.py`)

- **Pusher:** a vertical round rod, 5 mm radius, touching the object 10 mm above the table. A carriage follows the commanded path exactly; the rod's tip (20 g) is joined to it by a spring & damper along the push axis (5,000 N/m, critically damped), standing for the load cell, mount & belt.
- **Force reading:** the spring & damper's force along the push axis only. Sideways force is not sensed.
- **Gantry:** every push goes in +x. It starts 5 mm short of the object, speeds up at acceleration `a` to speed `v`, travels 10 cm in all & stops at `a` (if `v` cannot be reached, a triangular profile). The editor reads the commanded tip position.
- **Object:** one box on a table (mass, friction & center of mass set as in the scene builder), sides 4 to 15 cm, height 3 to 8 cm, size known. Its start pose is known. Pusher-object friction 0.3.
- **The four unknowns:** object-table friction 0.1 to 1.2 (log), mass 0.05 to 1 kg (log), center of mass x & y each within 20% of the side.
- **One calibration:** 5 pushes, each with `v` drawn evenly from 0.05 to 0.167 m/s (with a 5,000 mm/min machine, the top is 0.083; not tested here), a sideways offset evenly within 40% of the width & a start yaw within 20 degrees. The object is put back between pushes.
- **Recording:** 1.5 s per push, 40 frames. Object x, y & angle from a camera: Gaussian noise of 1 mm & 1 degree per frame.
- **Force per frame:** the mean of the sensor's samples in that frame. Each sample has Gaussian noise of 0.02 N; each push has a zero offset (Gaussian, 0.02 N); each calibration has a scale error (Gaussian, 1%). Assumed to suit a 20 N load cell.
- A push that tips the box past 30 degrees, or blows up, is redrawn & counted.

## Editors

`editor/model.py`, unchanged code (5 pushes, 40 frames, object size as context). Three editors, identical but for the force channel:

| editor | force it reads |
|---|---|
| E0 | none |
| E80 | 80 samples a second (the common HX711 amplifier) |
| E1000 | 1,000 samples a second |

- **Training pairs:** 200,000 (100,000 if generating takes over 2 hours, stated), seed 0, the same objects & pushes for all three. Truth drawn evenly in the scaled ranges. First guess: a third close to the truth (moved by 0.01 to 0.15 of each range), the rest drawn independently. `a` drawn log-uniform from 0.5 to 3 m/s^2, one per calibration. Sensor & camera noise on the "real" recording only.
- **Training:** `editor.train.train`, 30 epochs, batch 256, lr 3e-4, seed 0, `random_pushes`. One seed, one run each.
- **Calibrating:** as A12: 5 rounds of self-correction from the first guess, keeping the round whose simulation fits the recorded pushes best (the loss below). 6 simulated worlds.
- Training never sees the contact gap or rig faults below (A18 found that training on random differences makes the editor hedge).

## Test

500 objects (seed 1, from the ranges above), the same objects in every cell. First guess: drawn independently of the truth.

**Accelerations:** 0.5, 1 & 3 m/s^2. **Realities:**

- **same:** the calibrator's simulator (elliptic friction cone), with sensor & camera noise.
- **contact gap:** C10's change: pyramidal cone, pusher friction 0.5, table contact `condim` 4 with torsional friction 0.005.
- **rig faults:** spring 2,500 N/m, force scale 3% high, force clock 10 ms behind the camera's.
- **both.**

**Rows:** first guess (nothing fitted); middle of the ranges; E0, E80 & E1000; CMA-ES with 80 samples a second (608 worlds, first 100 objects, same & both only); & **hand formula** (no simulator): friction x mass from the steady force, mass from the extra force while accelerating, using the 80-sample reading. Where the formula has no steady or accelerating samples it answers with the middle of the range, counted.

**Loss** (E's round choice & CMA-ES): mean over frames of the squared residuals, each divided by its noise: x & y by 1 mm, angle by 1 degree, force by 0.02 N (no force term for E0), each squared term capped at 100.

## Metrics & comparisons

- **Headline:** absolute error of mass & of friction, %, median over objects (also the worst tenth).
- Also: center of mass error, mm; the product friction x mass, %; position & angle error on 10 held-out pushes per object (same pushes' distribution, noise-free outcomes).
- Every error split by whether `a` exceeds friction x g (whether the object can coast).
- Paired over objects: exp(mean difference of |log error|), 95% bootstrap over objects (seed 0, 4,000 resamples). Comparisons: E80 - E0, E1000 - E80, E80 - CMA-ES (on the 100), E80 - hand formula.

## Verdict, fixed now

"Good enough" means **median error at most 10% for both mass & friction**.

- **(i) Does the force reading matter?** "Yes" for a parameter if E80 beats E0 with the interval excluding 0, stated per acceleration.
- **(ii) What gantry is needed?** The lowest tested acceleration at which E80 is good enough in "same"; "none tested" if none.
- **(iii) Is an 80 Hz sensor enough?** "Yes" if E80 is good enough at the acceleration from (ii), whatever E1000 gains. If only E1000 is good enough, say a faster amplifier is needed.
- **(iv) Does it survive a real rig's faults?** Good enough or not, per reality, at each acceleration. No claim about the real rig either way.
- **(v) Editor against CMA-ES:** "better" or "worse" per parameter only with the interval excluding 0.

If (ii) is "none tested", the advice is not to build the rig around this editor as specified.

## Compute & allowed checks

This machine (Windows, 24 cores, RTX 5060 Ti): generation on 22 processes, training on the GPU. **One run**, crash fixes only, each stated. Before the run, allowed, with nothing scored: timing; a 2,000-pair smoke test whose editors are thrown away; & a timestep check (start at 0.001 s; if halving it changes any force frame by more than 0.02 N in typical pushes, use 0.0005 s).

## Known limits, stated now

- The Z1's acceleration is unknown. If `$$` shows a value outside 0.5 to 3 m/s^2, the range is changed before the run, not after.
- Simulated throughout: it says what the rig could measure if it behaves like this model, not that it will.
- A box, flat table, one friction everywhere, a known size & start pose.
- The rig is stiffer & simpler than a real one: no belt resonance, stepper vibration or skipped steps. Stepper vibration in particular could raise force noise far above 0.02 N.
- Masses above 1 kg & many of the YCB objects' shapes (cylinders, soft or rolling things) are not covered.
- One seed per editor. A new editor, so it says nothing about A17's checkpoint.
