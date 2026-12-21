# C12: give the planner & both calibrators the scanned shape (rules)

Written & committed before any training & before any result. Tracker item C12, approved by the owner. No paid API calls: Part B's estimates are Benchmark v1's saved files.

**Why.** In Benchmark v1 (C10, `docs/bench_v1_rules.md`) reality is each object's scan, but the planner, CMA-ES & the editor simulate a box of the measured size. Planning with the true numbers missed by 26.8 cm (not pushing: 24.8). C12 asks: if the planner's world has the same scanned shape as reality, how much of that gap closes, & does calibration then help?

## The scan-aware world (`payoff/scan_world.py`, `ScanSim`)

- **Shape:** the posed scan exactly as reality has it (`bench_v1.prepare`): convex hull of at most 128 vertices, several contact points per contact, standing as scanned, footprint's long side along x.
- **The four numbers** (mass, friction, com_x, com_y) are what is estimated & calibrated, as in the box world; com_x & com_y are measured from the scan's bounding-box center (as reality's). The center of mass's height & the inertia are the scan's at one density (as reality's), the inertia scaled to the believed mass.
- **Still different from reality:** the contact settings C10 changed (pusher friction 0.3 not 0.5; `condim` 3, no spinning friction; elliptic cone) & the camera noise on the test pushes (C10's). Nothing else.
- **Size** for everything that uses one (pusher placement, CMA-ES's & the editor's center-of-mass range, the planner's sideways offset scale, Part B's & the defaults' center-of-mass std) is the scan's bounding box, not the table's.
- **Start:** the planner plans from the scan standing upright at the origin; reality starts from its 1 s rest pose (C10), as before.
- The box world, C6's & C10's code paths & their tests are unchanged (`bench_v1.run_episode` now calls `play_row`, the same steps).

## The scan editor (`payoff/scan_editor.py`)

- **Model:** Part A's editor (`editor/model.py`), unchanged code. It reads the shape through its existing optional context input (`ctx_dim`), 8 numbers (`scan_world.scan_context`): log of the scan's 3 bounding-box sides (the C6 editor's 3), how much of the bounding rectangle the footprint fills, the scan's own center of mass (one density) as a share of each side (3), & log of its spin inertia per kg over a box's. Old checkpoints (3 context numbers) load & predict as before; a box world still hands them the size (`editor.context_of`).
- **Training shapes:** 130, listed in `docs/c12_training_shapes.md`: 6 YCB scans Benchmark v1 downloaded & dropped (banana, skillet lid, spoon, adjustable wrench, hammer, medium clamp) & 124 Google Scanned Objects (CC-BY 4.0; categories Consumer Goods, Bottles & Cans & Cups, Media Cases, Board Games & uncategorized; sorted by name, every 4th). Kept if closed, at most 35 cm long & resting untouched in the scan world (C10's rule 9). None is a C10 test object or a C6 object.
- **A training pair:** a random training shape, stretched so its longest side is 1.5 to 30 cm (log-uniform), each axis then by up to ±20% on a log scale; density 50 to 4,000 kg/m^3 of the closed mesh's volume (mass clipped to 3 g to 10 kg); friction 0.1 to 1.2 (log-uniform); center of mass at the scan's own plus up to ±20% of each side, within ±45%. First guess (C6's defaults or Part B's kind of error, a third close guesses), 5 test pushes sized to the first guess, recordings & training (noise, 1 to 5 pushes kept, 30 epochs, one seed) exactly as the C6 editor's.
- **Size of the run:** 300k pairs as the C6 editor. Timed on the M1 Pro (7 processes): generating about 60 to 72 min, training about 57 to 86 min on its GPU, 2 to 2.6 h in all. That is over the 2 h limit, so the run waits for the master agent's choice of machine or size; any change from 300k pairs is written here before training.
- **Calibrating:** as the C6 editor: 5 rounds of self-correction, best fit kept, 6 worlds.

## The benchmark (`payoff/bench_c12.py`)

- **Objects, reality, draws, seeds & metrics:** C10's. The 14 test objects, 30 draws each (420 episodes), seeds YCB number x 1000 + draw, C10's random streams for friction, target, test pushes, camera & planner.
- **Rows:** C10's 15 (truth, defaults, Part B; each with no pushes, 2 & 5 test pushes, CMA-ES at 104 & 304 worlds, & the C6 editor), run again in the box world, each next to its **scan-aware** twin: the same start, budget & calibrator in the scan world, with the scan editor in place of the C6 editor. 30 rows. The scan-aware truth row uses the scan's own center of mass in x & y (kept within 0.9 of each half side of the scan's box).
- **C11:** the benchmark runs only after C11 (Part B's mass planned at its median) is merged; it then applies to both box & scan-aware Part B rows. The box truth & defaults rows must repeat C10's numbers exactly (checked episode by episode); the box Part B rows change by C11 alone.
- **Scores:** C10's (`ro.error_table`, `ro.difference_table`, `ro.parameter_table`, `ro.object_table`): mean & median distance, within 2 cm, lost; open-loop main, closed-loop next to it. Paired differences with 95% bootstrap intervals over the **14 objects**.
- **Main comparisons**, open-loop: box minus scan-aware for every row (15); & C10's comparisons A to D among the scan-aware rows. Branded split as C10.
- **Compute:** the owner's Mac, at most 7 processes; timed at about 70 min (2 objects x 5 draws, mug & Phillips screwdriver).
- **One run.** Nothing is tuned on the test objects; crash fixes only, each stated.

## Verdict, fixed now

"Shape helps" if scan-aware truth beats box truth & scan-aware Part B + 5 pushes beats its box twin for at least one calibrator, intervals excluding 0. "Shape is not the bottleneck any more" if scan-aware truth is still within 5 cm of not pushing (24.8 cm). Both can hold.

## Known limits, stated now

- Reality & the scan world are both MuJoCo; the remaining mismatch (contact settings & camera) is ours, not measured.
- A free sanity check, seen before writing this: one push per direction, 8 directions, on 4 test objects (mug, Phillips screwdriver, foam brick, plate) at the true numbers: the scan world's predicted end points are closer to reality's than the box world's for the mug & plate, but still 1 to 15 cm off over 5 to 47 cm of travel. The contact settings matter. No rule was changed after it. The timing run (mug & Phillips screwdriver x 5 draws, with an untrained scan editor) printed every row's mean distance & was seen: on those 10 episodes scan-aware truth was not better than box truth (46 vs 38 cm). Nothing was changed after it.
- 14 objects; intervals over objects are wide. One training seed.
- The training shapes are stretched, so many are not shapes that exist; the test objects' own shapes are never seen in training.

## Diagnostic before training (asked by the master agent, 2026-12-21)

**A simulator check: it uses no learned model, makes no API call & tunes nothing.** Why: in the timing run, scan-aware truth landed worse than box truth (46 vs 38 cm on 2 objects), which should not happen if the planner's world has reality's shape.

`payoff/c12_diagnostic.py`: the **truth row only** (the planner is handed the true four numbers), C10's 14 objects, **5 draws each** (C10's seeds & streams), open-loop & closed-loop mean & median & lost, for the scan-aware planner & for C6's box planner, each against three realities:

- **(a)** the planner's own world: same shape (scan or box) & the planner's contact settings. Zero mismatch: it should land near C6's 1.1 cm. If it does not, that is a bug in the scan world, the planner's settings for scans or the push & blocked logic; it is found, fixed & stated here before anything else runs.
- **(b)** the same shape with C10's changed contact settings (pusher friction 0.5, `condim` 4 with spinning friction, pyramidal cone), no camera noise.
- **(c)** C10's full reality: (b) plus the camera noise. The camera only sees the test pushes, & the truth row makes none (the closed-loop planner sees the pose exactly, as in C10), so (c) must equal (b); it is run anyway as a check.

Box planner: reality is a box of the table's size (for (b) & (c), with C10's contact). Scan-aware planner: the posed scan. Reality starts from its own 1 s rest pose, as in C10. Mac, at most 4 processes. Results go into the PR as a short "C12 diagnostic" note, not RESULTS.md.

### Diagnostic outcome: two bugs in the scan-aware planner, fixed (2026-12-21)

The first run (5 draws, 14 objects) failed case (a): with no mismatch at all, the scan-aware planner landed 27.1 cm off on average (median 2.0, 24% lost) against 5.1 cm for the box planner in its own world. The worst were the two screwdrivers (81 & 80 cm), the fork (61), the pitcher (48), the dice (43), the spatula (22) & the bowl (21). Two causes, both fixed before anything else ran:

1. **The planner scored scans with the box's test.** `payoff.env.box_error` calls an object lost unless its center is back at its resting height within 5 mm. A scan that rocks or settles a little differently failed that test, so many plans looked equally lost. Fix: `ScanSim.error` scores distance as reality does (`bench_v1.real_error`: lost if blown up, 1 m away or tilted past 30 degrees). `planner.cost_of` uses a world's own `error` when it has one; box worlds have none & are unchanged. On the 7 worst objects this alone brought (a) from 50.9 to 41.9 cm.
2. **The planner started from the scan standing as scanned; reality starts from its 1 s rest pose,** which is tilted up to about 5 degrees (fork 4.6). For round or thin objects that is enough to change where a push sends them. Fix: the scan-aware planner is told reality's observed resting pose (position & full orientation, at rest) & plans from it: `ScanSim.start` & `ScanSim.seen`, used for the open-loop start, for the closed-loop re-plans & for the calibrators' test pushes (`calibrate.start_state`). This extends C10's "the planner sees the pose exactly" from x, y & angle to the full pose, for scan-aware rows only; box rows are unchanged (no `start`, `seen_as_box`). With both fixes the 7 worst objects went from 50.9 to 9.4 cm in (a).

The timing run's numbers above (scan-aware truth 46 vs 38 cm) were made before these fixes & no longer describe the code.

## First run: CMA-ES only (master agent's decision, 2026-12-21; written before running)

- **Approved:** the scan-aware planner & calibrators are told reality's full observed pose (position & 3-D orientation), as fix 2 above does. In deployment a camera or a splat sees it.
- **No editor training yet.** The diagnostic suggests the shape alone does not help under C10's contact settings, so the first question is whether calibrating in the scan world takes up the contact mismatch. Calibrating with CMA-ES needs no training.
- **Rows:** 18 = truth, defaults & Part B, each with no pushes, 2 pushes (CMA-ES, 104 worlds) & 5 pushes (CMA-ES, 304 worlds), each in the box world & scan-aware (`bench_c12.CMA_ROWS`; `uv run python -m payoff.bench_c12 --cma-only`). There are no editor rows, neither the C6 editor's nor a scan editor's.
- **Comparisons** (`CMA_COMPARISONS`), open-loop main, 95% bootstrap over the 14 objects: box minus scan-aware for each of the 9 row pairs; among the scan-aware rows, C10's A (defaults vs Part B), B (defaults vs Part B after 2 & after 5 pushes) & D (truth vs truth + 5 pushes).
- **Everything else as above:** C10's objects, reality, 30 draws, seeds & streams; the run happens after C11 is merged & origin/main is merged in; Mac, at most 7 processes; one run.
- **Verdict, fixed now:** "Scan-aware calibration clearly beats box calibration" if box minus scan-aware is above 0 with the interval excluding 0 for Part B + 5 pushes & for defaults + 5 pushes (open-loop). Only then is the scan editor trained. Whatever the outcome, the write-up states how much the contact settings account for, using the diagnostic's (a) against (b).
