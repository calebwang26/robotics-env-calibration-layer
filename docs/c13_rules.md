# C13: how large is the real contact gap? (rules)

Written & committed before anything was scored. Tracker item C13, approved by the owner. No paid API calls, no physical measuring: the data is MIT Push's own.

**Why.** Benchmark v1 (C10) & C12 found that once "reality" changes contact settings (pusher friction 0.3 -> 0.5, spinning friction on, pyramidal cone), even the true mass, friction & center of mass plan badly. Those changes were invented. Real pushes say how big the real contact gap is & whether calibrating contact parameters is needed.

## The datasets (checked 2026-12-20)

- **Omnipush** (arXiv 1910.00618, CC BY 4.0): **skipped, no data.** The page says the push data was lost in a 2021 hack & the backup failed; `ftp://omnipush.mit.edu` times out (port 21 closed); the surviving Dropbox pieces (CAD models without weights, parts, video prediction) refuse downloads (403 / disabled), & none of them holds tracked pushes anyway.
- **MIT Push** (arXiv 1604.04038, no licence stated anywhere; nothing forbids research use; we commit none of it): the page's Dropbox links fail on www.dropbox.com, but single-file links still serve from `dl.dropboxusercontent.com/s/...`. The folder links (the four surfaces' full grids, the 2,000 repeated pushes, friction maps) do not. What can be downloaded: `rect1_json.zip` (639 MB; 35,130 JSON pushes), `object_meshes.zip` (78 kB, 11 STL meshes) & `unreliable_files.txt` (19 flagged pushes). Under the 20 GB limit. Loader: `physest/datasets/mitpush.py` (format, caveats & the paper's numbers in its docstring).
- `rect1_json.zip` is the page's "validation dataset for modeling" (Bauza & Rodriguez, ICRA 2017): **one object (rect1: stainless steel, 90 x 90 x 13 mm, 837 g) on one surface (plywood)**, 1 cm straight pushes at 20 mm/s, 31 contact angles (-1.5 to 1.5 rad) x 11 contact points on side 0, 100 repeats each, about 250 Hz (pusher pose from the robot, object pose from Vicon, force). Plus 1,030 pushes on sides 1 to 3.

So the task's "up to 20 objects" cannot be met: there is one object. The unit below is a **fold**, a separate calibration on its own random pushes of that object.

## The fixed subset

- Side-0 pushes (34,100) minus the authors' flagged files, grouped into the 341 push types (contact point x angle).
- Numpy `default_rng(0)`; for each of **20 folds**: a random permutation of the types; the first **5** types are training, the next **30** held-out; one random repeat of each. Training & held-out types never overlap within a fold. Folds are drawn independently (a push may appear in several folds). For the repeat floor, up to 20 other repeats of each held-out type, also drawn by the same generator. Code: `payoff/bench_c13.py`, `draw_folds`.
- 20 folds x 30 = 600 held-out pushes. Sides 1 to 3 are not used for scoring.

## The simulator (`envs/planar_replay.py`)

- MuJoCo, timestep 0.002 s, Euler, pyramidal cone (all MuJoCo defaults). A free box of rect1's footprint & thickness on a plane, 837 g, box inertia (paper: 1.13 g m^2; the box formula gives 1.14), center of mass at the box's center unless fitted.
- The pusher is a mocap (kinematic) cylinder of the dataset's 9.5 mm diameter, 2 mm above the table, following the **recorded** pusher path (linear interpolation of `tip_pose`, in the object's start frame). 0.2 s settle with the pusher at its first point, then the replay. Only object-table & pusher-object contacts exist.
- Contact defaults are MuJoCo's: friction 1 (both contacts), torsional 0.005, rolling 0.0001, solref (0.02, 1), solimp (0.9, 0.95, 0.001, 0.5, 2), condim 3.

## Conditions (each predicts the fold's 30 held-out pushes)

- **(a) defaults:** MuJoCo's defaults for everything, the dataset's mass (837 g).
- **(b) fit:** CMA-ES fit of 4 numbers on the fold's 5 training pushes, mass known: object-table friction & pusher-object friction (each 0.05 to 1.5, log scale) & center of mass x, y (+-0.9 of the half side, +-40.5 mm). Everything else as (a).
- **(c) fit + contact:** (b)'s 4 numbers plus 7, all at once, object-table contact: solref time constant 0.004 to 0.1 s (log), damping ratio 0.1 to 3 (log), solimp dmin 0.5 to 0.99 & dmax 0.5 to 0.999 (linear), width 0.0001 to 0.01 m (log), torsional friction 1e-5 to 0.05 m (log), rolling friction 1e-6 to 0.01 m (log); condim 6 so torsional & rolling act.
- **(d) measured:** the paper's numbers, nothing fitted: plywood friction 0.24 (after break-in; 0.28 new), pusher-object 0.25, center of mass at the center; the rest MuJoCo's defaults.
- **Budget, (b) & (c) equal:** 600 simulated worlds per fold & condition, each world replaying all 5 training pushes (CMA-ES finishes its last generation: 600 for (b), 605 for (c)). Both start at MuJoCo's defaults (clipped 1% inside the ranges), first step 0.3 of each range, CMA-ES seed = fold + 1. The answer is the best world scored.
- **Training loss** (as `payoff/calibrate.py`): object x, y & 0.05 m/rad x angle at 10 evenly spaced times of each push, squared, averaged; a frame off by more than 5 cm, or blown up, counts as 5 cm.
- **Reference rows** (no fitting): the object does not move; the **repeat floor** (mean final pose of up to 20 other repeats of the same push type: about the best any deterministic simulator could do); & **C10's invented gap** on these same pusher paths, sim against sim: C10's planner contact (pusher 0.3, condim 3, elliptic) vs C10's reality contact (pusher 0.5, condim 4 with spinning friction 0.005, pyramidal), both with the measured frictions.

## Metric

- For every held-out push: predicted vs real object pose when the pusher stops (its last recorded time): **position error in mm**, the same **as % of the push's travel** (the pusher's path length, about 10 mm), & **angle error in degrees**. A blown-up simulation counts as the object not moving.
- Reported: median & mean over the 600 held-out pushes per condition. Paired differences of per-fold means (b) - (a), (c) - (b), (d) - (a) & (b) - (d), with 95% bootstrap intervals over the **20 folds** (seed 0, 4,000 resamples; `payoff.metrics.bootstrap_ci`).
- Also the fitted numbers (median & range over folds).

## Compute

The owner's Mac, 7 processes. Timed on fold 0's training pushes only (nothing scored): 0.032 s per world (4 numbers) & 0.036 s (11 numbers), so about 45 s per fold & about 3 min in all. **One run.** Crash fixes only, each stated.

## Seen before the run

- A sanity check of the simulator on 6 pushes from sides 1 to 3 (not in the subset): defaults & measured friction both land within a few mm of the real final pose.
- The timing above (fold 0's training pushes, calibration only).

## Verdict, fixed now

- **(i) Size of the real contact gap:** the real gap is (b)'s median held-out error minus the repeat floor's, in % of push travel; compared with C10's invented gap (same metric, same pushes). "Smaller than C10's" below half of it, "larger" above twice, "similar" between.
- **(ii) Is fitting contact parameters needed?** "Yes" if (c) - (b) is negative (position, mean over folds) with the interval excluding 0 **and** at least 10% of (b)'s mean error. "No, on this data" otherwise; if (c) is worse with the interval excluding 0, say so.

## Known limits, stated now

- One object, one surface, 1 cm quasi-static pushes at 20 mm/s: the dataset's other objects, surfaces, speeds & 5 cm pushes are behind dead links. Conclusions are about this case.
- The 20 folds share the object & surface, so intervals describe the choice of pushes, not objects.
- Plywood's friction changes with wear (0.28 -> 0.24, still drifting after 100 scans in the paper); when these pushes were recorded is not stated.
