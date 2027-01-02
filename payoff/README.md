# Payoff experiment, first slice (tracker item C3)

The question: **does a better physics estimate make behaviour planned in simulation work better on the "real" object?** Results & what they mean are in `RESULTS.md` under "Part C".

There is no policy training here yet. This is the cheapest honest version: a planner that thinks in one simulated world & acts in another.

## The setup in five lines

1. Draw a box's true mass, friction & center of mass from a broad prior, & a target 15 to 35 cm away. A world built with the true numbers plays the part of reality. **It is a simulation standing in for the real world.**
2. Tell the planner something about the box: the truth, nothing (defaults), or an estimate of some quality. That is an `ObjectEstimate`, the same record Part B writes.
3. Build a planning world from that estimate with the scene builder (`scenes/`).
4. The planner searches for two pushes that bring the box to the target in the planning world.
5. Execute those pushes in the "real" world & measure how far the box ends from the target.

Every condition gets the same 200 boxes, targets & planner randomness, so conditions are compared episode by episode.

## Running it

```
uv run python -m payoff.run                  # the full run: 200 episodes, about 16 minutes on an M1 Pro
uv run python -m payoff.run --episodes 20    # a rough picture in under 2 minutes
uv run python -m pytest tests/test_payoff.py
```

It prints Markdown tables & saves the raw per-episode numbers to `data/payoff/results.json` (ignored by git). Seeds are fixed: the same command prints the same tables, whatever `--processes` is.

## The files

| File | What it is |
|---|---|
| `env.py` | The pushing world: the scene builder's box & table plus a pusher, & `Simulator`, which runs many pushes at once with MuJoCo's batch `rollout`. |
| `planner.py` | The planner (cross-entropy method: try many push sequences in simulation, keep the best, repeat) & the open-loop & closed-loop ways of executing a plan. |
| `experiment.py` | The prior over true boxes, the conditions (what the planner is told), & the episode loop. |
| `metrics.py` | Mean, median, success rate & paired differences, each with a bootstrap confidence interval. |
| `calibrate.py` | Calibration by pushing: test pushes, a noisy camera & CMA-ES, by plain fit (C6) or by maximum a posteriori (C7), each with an optional search fix (C8). |
| `real_objects.py` | Part B's real estimates + calibration on 18 real objects' mass & size (C6). |
| `prior_vs_fit.py` | C6's design rerun on new draws: MAP calibration against plain fitting (C7). |
| `search_fix.py` | Both calibrators with & without the search fix, same budget (C8), & the cheap check on C7's episodes. |
| `editor.py` | Part A's editor in this pushing world: training pairs & `EditorCalibrator` (A17). |
| `mismatch.py` | A "real" world that differs from the simulator: pusher, motor, contact softness, friction cone, turning resistance (A18). Off unless asked for. |
| `run.py` | The command-line entry point; prints the tables. |

## Choices that shape the result

- **The pusher is force-driven.** The planner commands a force for 0.2 s, then the box coasts. The box's speed depends on its mass & the coasting distance on its friction, so the task is sensitive to both by construction. A hand that moves along a fixed path would drag the box with it & care far less about mass. Part A's `envs/push_box.py` makes the same choice.
- **Pusher-box friction is fixed at 0.3** through an explicit contact pair, in the real & the planning world alike. The planner is never wrong about it. (A18's `mismatch.py` can make the real world's differ.) The box-table friction is the estimate's `friction`.
- **Open-loop** means both pushes are planned up front & executed blind, in table coordinates. **Closed-loop** means the second push is re-planned after looking at where the box really went. The planning world's physics numbers are not corrected by looking; only the box's position is.
- **Two pushes per episode**, so closed-loop has exactly one chance to correct.
- **The pusher is put down just touching the box** where the planner expects the box to be. If the real box is elsewhere the push may miss, or be skipped because the spot is taken.
- **Lost boxes.** A box that ends more than 1 m from the target, tips over, or whose simulation blows up counts as lost & its error is recorded as 1 m. This caps how much one wild episode can move a mean.
- **Planning under uncertainty** scores each candidate plan by its average cost over 4 worlds drawn from the estimate's mean ± std with the scene builder's `mode="sample"`.
- **Estimate errors.** "Mass x1.5" means the estimate's log error is a bell curve whose mean absolute value is ln 1.5, the same definition as the "within a factor of F" numbers in RESULTS.md Part B. The mass is then written the way Part B writes it: the mean & std of that lognormal, so for wide spreads the stored mean is well above the median. "Friction ±0.2" is a bell curve error with that standard deviation. The center of mass is always the default (centered), as in Part B, except in the rows that test one parameter at a time.

## Rerun with real center-of-mass offsets (tracker item B23)

`payoff/shape_com.py` reruns the center-of-mass rows with offsets taken from real objects (XDen-1K, X-ray-derived) instead of the made-up range above, & compares three beliefs about the center of mass: the truth, the box center (the default) & the scan-mesh centroid (B23). It needs the two files `python -m physest.geometry.xden_check` writes under `data/b23/`.

```
uv run python -m payoff.shape_com        # 300 episodes, about 5 minutes on 7 cores
```

Result (RESULTS.md, section B23): the shape-based center of mass made no measurable difference to where pushes land.

## The whole pipeline on real objects (tracker item C6)

`payoff/real_objects.py` links the parts for the first time: photos of a real product -> Part B's estimate -> a few test pushes & calibration -> a push plan -> how close the object lands. It uses the 18 YCB objects somebody weighed. The rules of the experiment, & what in it is real & what is simulated, are in the file's docstring; results are in `RESULTS.md`, section C6.

```
uv run python -m payoff.real_objects --replay --checkpoints <estimator heads>   # once, from Part B's cache
uv run python -m payoff.real_objects                                            # the experiment
uv run python -m payoff.real_objects --only 004_sugar_box --draws 5             # a quick look
```

`--replay` needs Part B's cached answers & the YCB photos in `data/ycb/` (ignored by git). It makes no paid calls: a cache miss stops the run.

`payoff/calibrate.py` holds the calibration. A calibrator is any function `(estimate, pushes) -> estimate`; today that is CMA-ES, by plain fit or by MAP (each `Row` picks one with `method`, see below). To plug in Part A's trained editor, return it from `make_calibrator` in `real_objects.py`. Note that Part A's editor was trained on its own scene (one box size, a heavier pusher, 3 pushes of 30 frames that include the pusher's position), so it needs an adapter or retraining on this one.

The pushing world now takes the box's size (`Simulator(size=...)`); the default is C3's box, & C3's numbers do not change.

## Calibration with the estimate as a prior (tracker item C7)

C6's calibrator scores only how well the simulated motion matches the recorded pushes, so with 2 pushes it happily drifts away from a confident, correct Part B mass. `MapCalibrator` in `calibrate.py` minimizes the negative log posterior instead, with the same CMA-ES search, start & budget:

- **Data:** the camera's own Gaussian noise (2 mm in x & y, 1 degree in angle), summed over every seen frame, so the data weigh more with every frame & push. An angle error weighs against a position error by the noise stds (0.115 m per rad); C6's `YAW_WEIGHT` (0.05) is not used. Frames the camera did not see add nothing, & a frame off by more than 0.5 m or blown up counts as 0.5 m off, both as in C6's loss.
- **Prior:** the starting estimate: log-normal for mass & friction (the same conversion the search start uses), normal in meters for the center of mass. There is no weighting constant: the noise stds & the estimate's stds decide. Every std is floored at 0.1% of the search range, so a std of 0 ("known exactly") pins the parameter without dividing by 0; a missing parameter gets no prior & starts mid-range.
- **The answer's std** is still the search's final spread, as the note on it says: not a posterior std & not tested.

Pick it per row with `Row(..., method="map")`; `"fit"` (the default) is C6's. `payoff/prior_vs_fit.py` reruns C6's design with both calibrators on new draws; its rules are in its docstring & the result in `RESULTS.md`, section C7.

```
uv run python -m payoff.prior_vs_fit      # 540 episodes x 8 rows, 22 minutes on 7 cores
```

## A better search on the same budget (tracker item C8)

C7 found that with 2 test pushes CMA-ES stops far from its own best answer (the true numbers scored better on its objective in 32 of 32 episodes checked), & it never scores its own starting point. `Row(..., polish=True)` switches on a fix for either calibrator (`CmaCalibrator.polished` in `calibrate.py`); off is the default & gives exactly the old search:

1. **Score the start** (the estimate's means) first, & return the best point scored anywhere, start included. The answer can never score worse than the start.
2. **CMA-ES as before**, with 40% of the rest of the budget, in whole generations of 8.
3. **Levenberg-Marquardt** with what is left. Both objectives are sums of squares, so a straight-line model of each frame's mismatch gives a step. Each round is one batch of 8 simulated worlds: 4 candidate steps with damping from bold to careful, & 4 small probes (0.3 of CMA-ES's final spread) along each number from the best point, which give the next round's slope. The first slope is fitted to CMA-ES's last generation.

**Same budget:** the fix spends exactly the worlds the plain search does (`budget()`): 104 = 1 start + 40 CMA-ES + 63 refinement with 2 pushes, 304 = 1 + 120 + 183 with 5. The split & the method were chosen on C7's 32 diagnostic episodes only; the rules & that check are in `search_fix.py`'s docstring, the result in `RESULTS.md`, section C8.

```
uv run python -m payoff.search_fix --check   # C7's 32 episodes, under a minute
uv run python -m payoff.search_fix           # 270 episodes x 19 rows, about 25 minutes on 7 cores
```

## Not in this slice

No trained policy, no robot arm, one box shape & size, one task, no real-world data, no camera noise (the closed-loop planner sees the box's exact pose), & no position-controlled pusher for comparison.

## Benchmark v1: new objects & a reality that is not the planner's box (tracker item C10)

`payoff/bench_v1.py` runs C6's task on 14 YCB objects C6 never used, with "reality" built from each object's scan (shape, center of mass from the mesh) & contact settings that differ from the planner's; the planner & calibrators still use a box. C6's code path is unchanged (`Simulator.blocked` is the only new hook). Rules: `docs/bench_v1_rules.md`; results: `RESULTS.md`, "Benchmark v1".

```
uv run python -m payoff.bench_v1 --check   # object list & geometric checks
uv run python -m payoff.bench_v1           # ~26 minutes on 7 processes (needs eval/bench_v1_mass's Part B files)
```

## Benchmark v2: one friction cone, scored per class (tracker item C15)

`payoff/bench_v2.py` replaces Benchmark v1 for new comparisons. Every world is the object's scan with the same numerics; reality differs in the pusher, the motor & the surface (`payoff/mismatch.py`). Objects are called slides, tips or rolls by a rule on the scan & never averaged together. New calibrators & push choosers plug in by name (`CALIBRATORS`, `PUSH_PLANS`, `STEP_PLANS`). Rules: `docs/bench_v2_rules.md`; results: `RESULTS.md`, "Benchmark v2".

```
uv run python -m payoff.bench_v2 --self-check
uv run python -m payoff.bench_v2           # ~35 minutes on 6 processes, + ~10 for the robot fits the first time
```

## Shove & slide: is it a fair test? (tracker item C28)

`payoff/shove.py` has four pushers that shove a box once & let it slide: an SO-101 arm, a spring, & two controls. `payoff/bench_c28.py` gives a planner wrong numbers, one at a time, & counts the targets it misses. Rules: `docs/c28_rules.md`. Result: the spring is a full pass; on the plain arm mass is not shown to matter (`RESULTS.md`, C28).

```
uv run python -m payoff.bench_c28 --dev --processes 12     # 10 unscored boxes, ~55 minutes
uv run python -m payoff.bench_c28 --coverage 5 8 12        # how sure the test-shove rows may be
uv run python -m payoff.bench_c28 --processes 12           # the scored run, once, 4.7 hours
```
