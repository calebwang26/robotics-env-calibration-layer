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
| `calibrate.py` | Calibration by pushing: test pushes, a noisy camera & CMA-ES (C6). |
| `real_objects.py` | Part B's real estimates + calibration on 18 real objects' mass & size (C6). |
| `run.py` | The command-line entry point; prints the tables. |

## Choices that shape the result

- **The pusher is force-driven.** The planner commands a force for 0.2 s, then the box coasts. The box's speed depends on its mass & the coasting distance on its friction, so the task is sensitive to both by construction. A hand that moves along a fixed path would drag the box with it & care far less about mass. Part A's `envs/push_box.py` makes the same choice.
- **Pusher-box friction is fixed at 0.3** through an explicit contact pair, in the real & the planning world alike. The planner is never wrong about it. The box-table friction is the estimate's `friction`.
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

`payoff/calibrate.py` holds the calibration. A calibrator is any function `(estimate, pushes) -> estimate`; today that is CMA-ES. To plug in Part A's trained editor, return it from `make_calibrator` in `real_objects.py`. Note that Part A's editor was trained on its own scene (one box size, a heavier pusher, 3 pushes of 30 frames that include the pusher's position), so it needs an adapter or retraining on this one.

The pushing world now takes the box's size (`Simulator(size=...)`); the default is C3's box, & C3's numbers do not change.

## Not in this slice

No trained policy, no robot arm, one box shape & size, one task, no real-world data, no camera noise (the closed-loop planner sees the box's exact pose), & no position-controlled pusher for comparison.
