# Benchmark v2: rules (tracker item C15)

Written & committed before any scored run. Code: `payoff/bench_v2.py`. One run; afterwards only crash fixes, each stated. New calibrators from C16 may be added as extra rows before the run, in a commit that says so (done, see "Added before the run"); the rows, comparisons, ranges & classes below stay.

**Seen before this file was committed:** Benchmark v1's & C12's results & an audit of them (which objects tipped or rolled in v1; that the friction cone alone took the scan-aware truth row on the 9 others from 1.4 to 10.2 cm; that the closed loop looked while objects still moved). For v2: the class table, the no-mismatch check on 2 objects (plate, sugar box), timings on 2 objects, & three robot fits in the no-mismatch reality to choose the fit's budget. The timings (plate, pitcher base) ran every row once in random reality 0 with an uncorrected robot & printed seconds only; no score from a reality with a mismatch has been seen.

The question: when reality differs from the planner's simulator only in things that physically differ, do calibration by pushing, Part B's guess, a robot calibration & the object's scan each make a planned push land closer?

## What changed from v1, & why

| v1 | v2 |
|---|---|
| reality used a pyramidal friction cone, the planner an elliptic one | same cone (elliptic), integrator & time step everywhere |
| 5 of 14 objects tipped or rolled & decided the averages | classes fixed from the scan; every table per class |
| the closed loop looked at a fixed time | the robot waits until the object rests |
| planner's box = the table's size | the box is the scan's bounding box, so box against scan compares shape only |

## Objects: 29, none of them unseen

- **v1 set, 14:** v1's objects, standing as on YCB's turntable (v1's rule).
- **C6 set, 15:** C6's 18 objects without the chips can, small marker & timer, for which YCB's site has no closed Google 16k mesh. They lie on their largest face (C6's rule): shortest side of the scan's bounding box up, whichever way round leaves the center of mass lower (within 1 mm: the first).

Each scan is left alone in the planner's world until it rests, & that pose is used everywhere. Mass: YCB's table. Center of mass & inertia: the scan at one uniform density, as in v1 (nobody measured them).

**Nothing here is unseen.** Part B's search was tuned on C6's 18, & v1's 14 have been studied in C10, C12 & the audit. That flatters **Part B's** rows, on the C6 set above all, so question (b) is also reported per set & only the v1 set is close to a fair test of Part B. It does not touch truth or defaults rows. The planner & CMA-ES were not fitted to these objects, but this benchmark's design (classes, waiting, cone) was motivated by v1's failures, so v2's numbers are not evidence that v1's problems are solved on new objects.

## Classes, from the scan alone

`classify`: turn the resting collision hull (at most 128 points) by t = 0 to 90 degrees towards each of 72 directions. The lever is how far ahead of the center of mass the point carrying it lies. The demand is the largest turning moment per unit weight that a push at half the object's height (acceleration 0 to 0.9 g, the hardest test push) or friction while coasting (0.2 to 0.8, the episodes' range) can give; z = center-of-mass height, h = push height: (mu + a) h - a z, a z - (mu + a) h, mu z.

- **slides:** in every direction the lever beats the demand somewhere before 30 degrees (v1's "knocked over" angle).
- **rolls:** it can be turned over, & in one such direction the center of mass's height changes by less than 15% over a quarter turn (rounder than a hexagonal bar).
- **tips:** the rest.

The rule says what *can* happen at the ends of the ranges, not what will. The planner may push up to 3 g, beyond the rule's 0.9. A first version of the rule (support polygon within 1 mm of the table) was replaced before any push was simulated: it called a plate tipping because the plate rocks on its foot, & tall blocks rolling.

| class | v1 set | C6 set |
|---|---|---|
| **slides, 17** | bowl, plate, spatula, scissors, large clamp, extra-large clamp, foam brick | cracker box, sugar box, mustard bottle, tuna can, pudding box, gelatin box, potted meat can, power drill, padlock, Rubik's Cube |
| **tips, 7** | pitcher base, mug, fork, wood block, dice | bleach cleanser, Windex bottle |
| **rolls, 5** | both screwdrivers | coffee can, soup can, large marker (all lying) |

Ratios: `uv run python -m payoff.bench_v2 --classes`. Close calls: mustard bottle (0.99), Rubik's Cube (0.95), foam brick (0.92) slide; dice (1.21), fork (1.25) tip.

## Realities

A `payoff/mismatch.py` `Reality` on the same scan world. "Nothing" in the planning world means C6's settings.

| setting | planner | random, log-uniform | robot only | surface only |
|---|---|---|---|---|
| pusher mass, kg | 0.1 | 0.05 to 0.4 | 0.3 | 0.1 |
| pusher damping, N per m/s | 1 | 0.5 to 4 | 3 | 1 |
| pusher friction | 0.3 | 0.2 to 0.6 | 0.45 | 0.3 |
| motor gain | 1 | 0.75 to 1.25 | 0.8 | 1 |
| contact softness, s | 0.02 | 0.012 to 0.045 | 0.02 | 0.035 |
| turning resistance, m | 0 | 0.001 to 0.01 | 0 | 0.006 |
| table friction | estimated | 0.2 to 0.8, uniform, per episode, in every reality | | |

- **Random (the main score):** 10 realities, `random_reality(0..9)`. Every object meets each once, with a new friction & target. Not a new reality per episode, because each needs its own robot fit.
- **Fixed, to read the cost of each part:** no mismatch, robot only, surface only, both. 2 draws per object, the same draws in all four.
- **Overlap with development:** the ranges overlap A18's training ranges (pusher mass 0.05 to 0.25, damping 0.4 to 2.5, friction 0.15 to 0.6, gain 0.85 to 1.15, softness 0.012 to 0.035, turning 0.001 to 0.01), which trained a rejected editor that is not used here. A18's & A19's test values (0.5 kg, 5 N per m/s, gain 0.7, softness 0.06, turning 0.03) are not reused; v2 is milder than those.
- **Camera on test pushes:** v1's (2 mm & 1 degree per frame, 2 mm per push). The closed-loop look is exact, as before.

## Robot calibration

`payoff/robot_cal.py`'s fit at A19's budget (200 worlds per number, 4 restarts), with the kit simulated as scans, once per reality & cached. It fits pusher mass, damping & motor gain; **not** pusher friction. **Kit:** the 3 heaviest unscored YCB objects with a closed scan that rest & slide: hammer (665 g), skillet lid (652 g), adjustable wrench (252 g). Mass is known; friction & center of mass are hidden. 5 pushes each. They are v1's leftovers (their table size does not describe the scan; the size is not used here).

## Rows

Scan world, calibrated robot, C6's random test pushes unless said. "+ 5" = calibrated with 5 test pushes. CMA-ES: C6's (304 worlds; 104 for 2 pushes). Editor: A17's checkpoint, trained on boxes, simulating the scan. Part B starts from its median (C11).

| row | answers |
|---|---|
| truth, all known (the planner has reality's every setting) | d: the task's floor |
| truth, true robot (the robot's 4 settings, not the surface's 2) | d |
| truth | d |
| truth, robot uncorrected | c |
| truth, box | e |
| defaults | a, b |
| Part B | a, b |
| defaults + 5 CMA-ES | a, b |
| **Part B + 5 CMA-ES** | the pipeline |
| Part B + 5 editor | a |
| Part B + 2 CMA-ES | a |
| Part B + 5 CMA-ES, robot uncorrected | c |
| Part B + 5 CMA-ES, true robot | c, d |
| Part B + 5 CMA-ES, box | e |

Fixed realities run 5 rows: truth all known, truth, truth uncorrected, Part B + 5 CMA-ES, & the same uncorrected.

### Added before the run: C16's chosen pushes

Added on 2026-12-21, after C16 was merged & before any scored run of this benchmark. Nothing above was changed by it.

| row | its twin with random pushes |
|---|---|
| Part B + 2 chosen CMA-ES | Part B + 2 CMA-ES |
| Part B + 5 chosen CMA-ES | Part B + 5 CMA-ES |
| Part B + 5 chosen editor | Part B + 5 editor |

Calibrated robot, scan world. The three twin comparisons are secondary.

- **Why these three:** each has a twin above, so the difference is the choice of pushes alone. C16's own suggestion, "2 chosen, editor", was replaced because "Part B + 2 editor" is not a row here.
- **C16's results are known.** Its one landing comparison that passed (CMA-ES, 2 pushes, -4.0 cm) rests on 3 lost boxes; the others are mostly not shown.
- **The chooser is partly handicapped on scans.** It drops pushes with over 5% believed risk of a 20 degree lean or of leaving the view; if none passes it takes the least risky, often a push that barely moves the object. Measured beforehand without scores (1 draw per object, 5 pushes, no mismatch), no candidate passed in 24%, 37% & 88% of choices on slides, tips & rolls. For **rolls** the lean rule is therefore off (`max_tilt=math.inf`), as it is for the planner; slides & tips keep C16's rule as scored.
- Its camera model does not know this benchmark's 2 mm offset per push. Each chosen push has its own camera-noise stream, so twins differ in noise too.

**Robot fits, computed beforehand** by the master agent at `5b84c6c` & cached; nothing they depend on has changed since. Seen before the run, as true against fitted settings only: loose. Motor gain is mostly within about 20% (worst 32%), damping up to more than 2 times too high, pusher mass once 2.5 times too low. No landing score was seen.

## Task & scores

C6's task: two pushes to a target 15 to 35 cm away. Open-loop (both planned up front, 1 s apart) is the main score; closed-loop next to it: push, wait, look, re-plan, push. **Waiting:** speed under 2 mm/s & 0.05 rad/s for 10 steps (0.05 s), at most 5 s, then look anyway. Scores are read after the same wait.

- **slides (the main score):** distance from the target; lost (over 1 m away, blown up or tilted over 30 degrees) counts as 1 m.
- **tips:** the same distance, & knocked over (tilted over 30 degrees), yes or no.
- **rolls:** distance without the tilt rule, since turning over is how they move; the scan planner's own tilt rule is off too, the box planner cannot roll. Next to it: turned over, & still moving after 5 s.

Never averaged across classes. Mean, median & within 2 cm; paired differences by episode; 95% bootstrap intervals over **objects** (17, 7 & 5: the last two will be wide). The intervals do not cover the choice of the 10 realities; results per reality are printed.

**Main comparisons** (slides, open-loop, random realities):

- a. Part B vs Part B + 5 CMA-ES
- b. defaults + 5 CMA-ES vs Part B + 5 CMA-ES (without pushes: defaults vs Part B)
- c. Part B + 5 CMA-ES, robot uncorrected vs calibrated
- d. Part B + 5 CMA-ES vs truth, both with the calibrated robot
- e. Part B + 5 CMA-ES, box vs scan

All others in `COMPARISONS` are secondary. An interval that includes 0 means "no difference shown".

**Self-check, must pass:** no mismatch, true numbers, all sliding objects x 5 draws: median under 2 cm open- & closed-loop, none lost (`--self-check`; also a test).

## Seeds

Episodes: YCB number x 1000 + 500 + d (random reality k: d = k; fixed: d = 100, 101; self-check: d = 200 to 204; v1 used 0 to 29). Realities: `default_rng([15, k])`. Robot fits: 1500 + the reality's place in `REALITIES`. Within an episode, every row restarts the same planner, test-push & camera streams.

## Known limits, stated now

Reality is still MuJoCo with the same convex hull as the planner's. Uniform density is assumed. Friction is one number per object. 10 realities is few.
