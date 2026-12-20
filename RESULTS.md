# Results

## A5: first full training run (2026-12-19)

**The editor learns the task, but a per-environment CMA-ES search is still about twice as accurate.** The editor cuts mean parameter error from 25.2% (always guessing the middle of the range) to 13.9%, & box-path error from 8.37 cm to 3.21 cm. It takes 2 ms per environment; CMA-ES takes about 1 s.

### Setup

| | |
|---|---|
| Code | commit `64adc75` |
| Data | 20,000 training pairs (19,000 train, 1,000 validation), seed 0, 3 random pushes each |
| Training | 30 epochs, default settings, one run with one seed |
| Test | 1,000 new environments from a separate random stream, same box & parameter ranges |
| Hardware | RTX 5060 Ti, Core i7-13700KF, Windows 11 |
| Versions | Python 3.12.11, torch 2.16.0+cu132, mujoco 4.2.0, numpy 2.5.5, cma 4.6.0 |
| Time | 15 s to generate data, 79 s to train |

```
uv run python -m datagen.generate --n 20000 --out data/train.npz
uv run python -m editor.train --data data/train.npz --epochs 30
uv run python -m eval.run_phase1
```

### Scoreboard

Parameter columns are mean absolute error as % of that parameter's range. Trajectory error is the distance between the re-simulated & the true box position, averaged over time. Time is for one environment at a time on CPU.

**Table A: cheap methods.** Parameter error on 1,000 environments, trajectory error on the first 200.

| method | friction | mass | com_x | com_y | mean | traj err (cm) | time / env |
|---|---|---|---|---|---|---|---|
| no edit (keep nominal) | 33.2 | 33.1 | 32.4 | 33.4 | 33.0 | 11.04 | 0 |
| mean prior (range center) | 25.8 | 25.3 | 24.8 | 24.7 | 25.2 | 8.37 | 0 |
| random guess | 34.7 | 33.1 | 33.0 | 33.0 | 33.5 | 10.82 | 0 |
| **editor (1 forward pass)** | 16.2 | 9.3 | 12.6 | 17.4 | 13.9 | 3.21 | 2 ms |

**Table B: every method on the same 30 environments.** A small sample, so small differences here mean little.

| method | friction | mass | com_x | com_y | mean | traj err (cm) | time / env |
|---|---|---|---|---|---|---|---|
| no edit (keep nominal) | 32.1 | 34.5 | 31.9 | 39.8 | 34.6 | 10.17 | 0 |
| mean prior (range center) | 28.3 | 22.2 | 24.9 | 27.0 | 25.6 | 6.92 | 0 |
| random guess | 29.8 | 30.3 | 35.5 | 31.7 | 31.8 | 8.50 | 0 |
| **editor (1 forward pass)** | 16.1 | 11.6 | 14.7 | 14.0 | 14.1 | 2.88 | 2 ms |
| CMA-ES per env (~304 sims) | 12.7 | 6.8 | 3.7 | 7.0 | 7.5 | 0.40 | 1.0 s |

### Is the editor's uncertainty honest?

Slightly overconfident. The truth should fall within 1 std about 68% of the time:

| friction | mass | com_x | com_y |
|---|---|---|---|
| 59% | 55% | 64% | 62% |

### Extra checks

These came from one-off scripts that are not in the repo.

- **Mild overfitting.** With the final weights, mean parameter error is 11.8% on 5,000 training pairs & 13.9% on the validation pairs (loss -1.51 vs -1.28). More data may help.
- **Friction stays hard even with more search.** Giving CMA-ES four times the budget (~1,208 sims, same 30 environments) only moves its mean friction error from 12.7% to 10.9%. The median drops from 8.5% to 4.6%, so a few hard environments dominate the mean.
- **Some pushes reveal little.** Over 1,800 random pushes, 6% moved the box less than 1 cm. Where sliding friction was above 8 N (heavy box, high friction), it was 18%.
- **The box sometimes tips.** In about 1.5% of 600 environments the box tilted more than 45 degrees. The observations record yaw but not tilt, so the editor can't see this happen.
- **Trajectory-error floor.** Re-simulating with the true parameters gives 0.007 cm on average (worst 0.39 cm) over 200 environments, because the saved inputs are rounded to float32. This is far below every error in the tables.

### Limits of this result

- **Sim-to-sim only.** The "real" system is the same simulator with different numbers, so a perfect match always exists. That favors CMA-ES, & says nothing yet about real objects.
- **Observations are noise-free.**
- **One shape.** Held-out shapes are A6.
- **Inertia is simplified.** It stays that of a uniform box when the center of mass shifts.
- **The nominal guess is uninformative.** Nominal & real parameters are drawn independently; in the full pipeline Part B would supply a better starting guess.

### What this suggests next

1. Start a search from the editor's guess, to see if it reaches CMA-ES accuracy with far fewer simulations. This is a cheap first test of the idea behind A10.
2. Add observation noise before drawing conclusions about editor vs search.
3. Choose more informative pushes (A8), mainly for friction.
4. Train on more pairs. At this speed, 100k pairs should take roughly 75 s to generate on CPU, so A7 (GPU generation) isn't needed for this scene.
