# A24 rig plan: preliminary real pushes with a modified laser engraver

Tracker item A24 (Titanicspike). Draft, 2026-12-22. Nothing is built or measured yet. This is a plan, not rules: the rules for the scored test are written & committed separately, before any data for it is collected (step 7).

**Goal.** Push boxes along a set path with the engraver's XY gantry while a load cell reads the force & a camera tracks the box, then check whether the editor recovers each box's mass & friction.

**Why build it.** In simulation (A22: `docs/a22_rules.md`, RESULTS.md "A22") the editor got both within about 2 to 4% when its simulator matched the rig. With an unmodelled softer spring, 3% force scale error & 10 ms force delay together it missed by about 20 to 30%, & A23 (`docs/a23_rules.md`, RESULTS.md "A23") found that the delay does it. So the rig itself is measured before any box is, the timing first.

## Parts

| part | choice | status |
|---|---|---|
| frame | AlgoLaser DIY KIT MINI, laser unplugged. 315 x 300 mm working area, 0.2 m/s top speed (seller's figures) | ordered; estimated Dec 29 to Jan 4 |
| force | 5 kg load cell first, 1 kg later for light boxes | both ordered |
| amplifier | NAU7802 at 320 readings a second, read by the Pico 2 W | amplifier ordered; Pico in hand |
| camera | 1080p camera on a printed mount, printed marker on each box | camera in hand; position **open**, see "To settle first" |
| surface | acrylic sheet, levelled with the bubble gauge | sheet in hand |
| pusher | printed vertical rod, 5 mm radius, touching 10 mm above the table, slippery tip | tip material **open** |
| boxes | printed shells with steel weights, see "The boxes" | not designed in CAD yet |
| scale | 0.1 g, for the boxes & the calibration weights | |

## To settle first

1. **Can the camera see the box?** A22 pushes along x. If the carriage rides on a beam running along x (assumed, check on the machine), that beam sits over the box for the whole push & blocks an overhead camera. Options: push along y, so the box is ahead of the beam (but the whole beam then moves, which may change the usable acceleration & stiffness); hold the rod out to one side on an arm (more flex); or angle the camera.
2. **Does the box fit under the beam & carriage?** The simulated boxes are up to 8 cm tall. Clearance is unknown.
3. **How are force & camera times lined up to 2 ms?** A23: 2 ms off still passes, 5 ms fails. The Pico & the camera have separate clocks, & one frame at 30 a second is 33 ms, so a single tap seen by both is far too coarse. Options: many sharp taps, fitted together; or an LED in view switched by the Pico at known times, many times per recording. Check that the delay stays the same from push to push: A23 tested only a constant one. **Simulated answer (`rig/README.md`):** two lights at different heights in the picture, in every recording, plus shaking a weight on the rod once. Lights alone miss the amplifier's own filter delay, which its data sheet does not give.

## Steps

1. **Check the machine.** Jog it in LaserGRBL with the laser unplugged; read `$120` & `$121` with `$$`. A22 covered 0.5 to 3 m/s^2.
   *Stop if:* it will not move without the laser.
2. **Mount & calibrate the load cell** between carriage & rod, using objects weighed on the scale. Calibrate along the push direction, as mounted.
3. **Measure the rig,** in this order. Repeat each to see how much it varies.
   1. Force-to-camera delay, to 2 ms or better.
   2. Force scale as mounted, to 3% or better (an error goes straight into mass).
   3. Force noise with the motors running (A22 assumed 0.02 N per reading).
   4. The push force at which the frame flexes or skips steps.
   5. Spring stiffness, roughly: within a factor of 2 of the simulator's 5,000 N/m was enough.
   6. Whether table friction depends on direction (A25): drag one box of known weight, without letting it turn, at 0, 45 & 90 degrees to the push direction & compare the steady forces. In simulation 20% less across the push still passed & 30% less did not.
   7. Pusher friction, only roughly: in A25, 0.3 to 0.7 all passed for a true 0.5.
   8. The gap left after the creep (A26, the error that mattered most): repeat the creep & a push on one box, & check that force & motion begin when the carriage does. Belt slack may open a gap when the motors start.

   *Stop if:* motor noise hides the steady push force of the lightest box, after trying filtering & slower moves; or the delay cannot be known to 2 ms. *Change the surface if* its friction differs by more than about 20% between directions.
4. **Put those numbers in the simulator** (`payoff/gantry.py`) & recheck the editor there. In A23 this was enough without retraining for the 320-a-second editor at every acceleration tested (3.4 to 6.8% off, given the exact values). Retrain only if it is not enough here.
   *Stop if:* the editor misses 10% in simulation with the rig's own numbers.
5. **Make the boxes** (see "The boxes") & weigh each.
   Force needed is about mass x (friction x g + acceleration): 1 kg at friction 0.3 & 3 m/s^2 needs about 6 N. The frame's guessed limit is 5 to 10 N, so drop any box step 3 says is out of reach.
6. **Measure friction separately** on the same acrylic. A tilt test for when the box first *slips* gives static friction, but a steady push depends on *sliding* friction, which is usually lower. Use the angle at which a nudged box keeps sliding at constant speed, or time a slide down a steeper slope. Repeat to get a spread: a 10% bar needs a reference better than 10%.
7. **Write & commit the rules,** then collect: 5 pushes per box plus held-out pushes, 10 cm each, 0.05 to 0.2 m/s, varied sideways offset & yaw, at the highest acceleration that runs cleanly. Start each push just touching, by creeping forward until the cell reads a small force. **Do not back off afterwards** (A26): in simulation a gap of 0.02 mm was harmless, 0.05 mm cost 3 points & 0.1 mm failed, while starting pressed on by up to 0.04 mm (about 0.2 N) was harmless.
8. **Score** the editor against weighed mass & measured friction, beside CMA-ES & the hand formula. "Good enough" stays A22's bar: median error at most 10% for both.

## The boxes

Hollow PLA or PETG prints with a removable lid & steel weights inside. Kept to what the editor was trained on: 0.05 to 1 kg, sides 4 to 15 cm, height 3 to 8 cm, center of mass within 20% of the side.

| shell | weights |
|---|---|
| 6 x 6 x 4 cm | 50 to 200 g |
| 10 x 10 x 5 cm (print first) | 150 to 1,000 g |
| 14 x 8 x 5 cm | 200 to 800 g, including off-center |

- **Walls** about 2 mm: the 10 x 10 x 5 cm shell is then roughly 100 g in PLA (estimated).
- **Weights** (nuts, washers or shot) held in a printed grid so nothing shifts. Spread evenly over the floor area & balanced around mid-height, because the simulator treats a box as a solid, uniform block.
- **Off-center boxes:** some of the weight moved to one side. Work out the center of mass from where the weights sit, & check it by balancing the box on an edge.
- **Bottom:** four pads about 1 cm wide at the corners. A large print may warp, & then where it touches is unknown; the simulated box also rests on its corners. This is easier than real objects, so one box has a flat bottom for comparison.
- **Friction** is changed by what is on the pads: bare plastic, smooth tape, paper, felt. No soft rubber at first: it tends to stick & slip.
- **Sides** smooth & vertical, no lip or seam at 10 mm, where the rod touches. **Top** flat, for the marker. Height includes the pads.
- Nothing taller than 5 cm until the clearance under the beam is measured.

## Biggest risks

- **A push that does not start touching.** The worst of nine small errors in A26's rehearsal: gaps of up to 0.3 mm put the editor 14 to 17% off; without them it was 5% off, with all the other errors on.
- **Stepper vibration** may swamp the force signal. Not modelled in A22.
- **Real contact differs from MuJoCo's.** A22's contact gap alone missed the bar in every case, narrowly at best for the 80-a-second editor (11.0% friction, 9.4% mass), & A23's measurements do not fix it. A25 traced it to MuJoCo's pyramidal friction cone, which acts like table friction that depends on direction. Real dry friction usually does not, so this may matter less than feared, but only step 3's drag test can tell. Real contact may also differ in ways A25 did not try.
- **The frame may not push hard enough** for heavy, high-friction boxes.
- **Rod friction presses the box down,** raising the steady force. Hence the slippery tip; A22 assumed 0.3 between rod & box.

## Still open

- Mount design & wiring for the load cell; tip material.
- Number of boxes & held-out pushes.
- Total cost.
- Which nuts, washers or shot to use; the boxes' weight grid is drawn to fit them.
