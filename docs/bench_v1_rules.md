# Benchmark v1: rules (tracker item C10)

Written & committed before any paid call & before any result. Everything is frozen as on `origin/main` at `03c72a8`: Part B's search, the default estimator bundle (ABO + image2mass, `checkpoints/physest_estimator_abo_image2mass`), B29's & B30's code, C6's planner, CMA-ES calibrator & the editor checkpoint `checkpoints/c6_editor_300k.pt`. Nothing is tuned on these objects. One run; crash fixes only after it, each stated.

The question: on YCB objects the pipeline has never been run on, how good are the weight guesses (part 1), & does the whole chain still help a planned push land when "reality" is not the planner's own simulator (part 2)?

## Objects

Start: every row of YCB's Table 2 (`eval/answer_keys/ycb_table2.csv`) that is **not** one of C6's 18 objects. Exclusion rules, applied in this order, by table id & category (`payoff/bench_v1.py`, `candidates`):

1. **No single mass in the table:** nails, washers, marbles, cups.
2. **No scan on YCB's website** (no photos & no shape): pitcher lid, table cloth, the two ropes, blank credit card, clear box, box lid, T-shirt, magazine.
3. **No closed scan mesh** (YCB's Google 16k mesh is missing; the Berkeley TSDF meshes are not closed, so no center of mass can be computed from them): wine glass, skillet, key, plastic bolt, small clamp.
4. **A set of pieces, not one rigid object:** colored wood blocks, nine-hole peg test, toy airplane, Lego Duplo.
5. **Deformable:** sponge, chain.
6. **Rolls freely** (the box planner cannot model rolling): all six balls & the round fruit (strawberry, apple, lemon, peach, pear, orange, plum).
7. **Lighter than the calibrators' 3 g floor:** plastic nut (1 g).

Two geometric rules on what is left (21 objects), fixed in code before they were run. They read the scan only, no estimate & no push result; they were run before this file was committed so the list below is final:

8. **The table's size must describe the scan:** after the measured sides are put on the scan's axes (the side closest to the scan's height goes up, the longer of the other two along x), every side of the scan's bounding box must be within a factor of 1.5 of the table's. Out: banana (1.91), skillet lid (26.8: the table's 270 x 10 x 22 mm is not the lid), spoon (2.96), adjustable wrench (2.93), hammer (5.26).
9. **It must rest untouched:** standing as scanned on YCB's turntable, left alone for 1 s in the reality world below, it moves less than 5 mm & tilts less than 5 degrees. Out: knife (13.5 degrees), medium clamp (5.1 degrees).

**Included: 14 objects:** pitcher base, bowl, mug, plate, fork, spatula, wood block, scissors, Phillips screwdriver, flat screwdriver, large clamp, extra-large clamp, foam brick, dice. Masses 5.2 g (dice) to 729 g (wood block); the full list with sizes is printed by `uv run python -m payoff.bench_v1 --check`.

The dice's table size is one number (16.2 mm): read as a cube's side. Two numbers are C6's reading (diameter x height).

## Data

- **Photos:** C6's way (`eval/answer_keys/ycb_mass.fetch_photos`): 3 views from the first 25 MB of YCB's Berkeley photo archive, chosen by C6's fixed rule.
- **Shape:** YCB's Google 16k mesh (`nontextured.stl`), only that file read from the archive. All data stays in the ignored `data/` folder.

## Part 1: guessing the mass

Per object, five guesses, each a median & a ~68% range:

| method | what it is | median & range |
|---|---|---|
| C3's default | 0.65 kg mean, C3's spread | lognormal median 0.447 kg, range median x/÷ e^0.865 |
| Part B | `run_pipeline` exactly as C6 called it (all 3 photos, the table's size, YCB's sites blocked, search on, learned-estimator fallback with the default bundle), paid & cached | Part B's mass mean & std read as a lognormal (B29's conversion) |
| estimator alone | B29's `estimator_answer`, unchanged | B29's |
| direct | B29's `ask("direct", ...)` (Haiku, photo & measured size), unchanged | its own low & high |
| C1 | B30's `combine`, unchanged | B30's |

Estimator, direct & C1 see **one photo**, as B29's code takes: the first of the 3 chosen views in file-name order. All see the table's size in the table's order (as C6 gave it to Part B).

Metrics (B29's `metrics`): e = |ln(pred / true)|; pooled median & mean e, share within 1.5x & 2x, share with the truth inside the stated range. Split: **branded** = Part B's mass came from search (source `exact_match` or `near_match`) vs not. Secondary: paired mean e differences with B30's bootstrap (4000, seed 0) for C1 vs estimator, C1 vs direct, Part B vs C1, Part B vs default.

## Part 2: the pushing task with a different reality

C6's task (`payoff/real_objects.py`): two force-driven pushes to a target 15 to 35 cm away; open-loop (both planned up front) is the main score, closed-loop (second push re-planned after seeing the object) next to it.

**The planner, CMA-ES & the editor** work in C6's box world unchanged: a box of the table's size, sides on the axes as in rule 8.

**Reality** (`payoff/bench_v1.py`) is a separate MuJoCo world:

- **Shape:** the object's scan, standing as it stood on YCB's turntable, turned about the vertical so its footprint's smallest enclosing rectangle has its longer side along x. MuJoCo collides it by its convex hull (at most 128 vertices), with several contact points per contact (`multiccd`).
- **Mass:** the table's. **Center of mass & inertia:** from the closed mesh, assuming one uniform density. Nobody measured where the mass really sits; hollow objects (mug, pitcher, bowl) count as their walls.
- **Friction against the table:** drawn per episode, uniform 0.2 to 0.8, as in C6 (nobody measured it).
- **Contact settings changed from the planner's, chosen now:** pusher against object friction 0.5 (planner 0.3); object against table `condim` 4, adding friction against spinning with a coefficient of 0.005 m (planner: `condim` 3, none); a pyramidal friction cone (planner: elliptic). All plausible for a rubbery fingertip & ordinary objects.
- **Camera on the test pushes:** `envs/noise.py`, 2 mm & 1 degree jitter in every frame plus a 2 mm offset per push (the last row of the camera-noise section in RESULTS.md). C6's own 2 mm camera noise is not added on top. The closed-loop planner sees the object's pose exactly, as in C6, & is told the box sits at that x, y & angle.
- **Where the object is:** its bounding-box center. **Lost:** further than 1 m, a blown-up simulation, or tilted more than 30 degrees. A pusher put down on the scan's own footprint skips that push, as C6 does for the box.
- **The start:** the resting pose after rule 9's 1 s, moved back to the origin.

**Rows:** truth (the true mass & friction, the scan's center of mass in x & y, on the box: the mismatch floor), C6's defaults, Part B; each with no pushes, 2 test pushes & 5, calibrated by CMA-ES (C6's plain fit, 104 & 304 worlds) & by the editor (6 worlds). 15 rows.

**Draws:** 30 per object (420 episodes), C6's seeds (YCB number x 1000 + draw) & random streams. If 2 timed objects project the full run above 2 hours on 7 processes, draws per object are cut (stated) before objects are; if still over, stop & report.

**Metrics & comparisons:** C6's tables (`ro.error_table`, `ro.difference_table`, `ro.parameter_table`, `ro.object_table`): mean & median distance, within 2 cm, lost; paired differences with 95% bootstrap intervals over the **14 objects**. Main comparisons, open-loop:

- A. defaults vs Part B (no pushes)
- B. defaults + calibration vs Part B + calibration, each budget & calibrator
- C. CMA-ES vs editor, from Part B & from defaults, each budget
- D. the gap to the floor: Part B + 5 pushes, editor vs truth; & whether calibration helps even from the truth (truth vs truth + 5 pushes, each calibrator)

Split: branded vs not (as in part 1).

## Budget

API: at most $10 for the whole task. The ledger is measured after 3 objects; if the projection for 14 exceeds $10, stop & report. Compute: the owner's Mac, at most 7 processes.

## Known limits, stated now

- YCB's masses come from a 2015 paper's table; how they were weighed is not stated.
- Reality is still MuJoCo, the same simulator family as the planner's world; the mismatch is shape, center of mass, contact & camera, not a real robot.
- Branded products may be in the vision model's training data.
- 14 objects is a small sample; intervals over objects will be wide.
