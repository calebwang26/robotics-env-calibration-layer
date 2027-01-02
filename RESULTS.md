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

## Wider mass range: 0.05 to 10 kg (2026-12-19)

**With every change applied, one editor gets mass to within about 4 to 6% of the object's own weight across 0.05 to 10 kg,** & beats a 300-simulation CMA-ES search on mass & friction. The changes that matter, in order: log-scale mass, pushes scaled to the object's weight, & 100k training pairs. Self-correction also helps, but much less than data.

The mass range was picked from Caleb's ABO data (B1): product weights have a 5th percentile of 0.03 kg, a median of 0.9 kg & a 75th percentile of 5.9 kg. About 5% are above 44 kg, which this still doesn't cover.

### Setup

| | |
|---|---|
| Code | branch `wide-mass-range`; the narrow setup's data & results are unchanged (checked bit for bit, & a retrain gives 13.9% again) |
| Objects | masses spread evenly on a log scale from 0.05 to 10 kg; friction & center of mass as before |
| Nominal mass | a rough guess, usually within a factor of 1.6 of the truth (std 0.5 in log mass), standing in for Part B's estimate |
| Test | 3,000 new objects, identical for every method |
| Metrics | mass: median error as % of the object's own mass. Friction & com: mean error as % of range. New push: box-path error (cm) when the predicted parameters are re-simulated under pushes the editor never saw, the same for every method |
| Seeds | 3 training seeds per variant; ± is half the spread between them |
| Hardware & versions | as for A5 |

```
uv run python -m eval.run_wide_mass      # one change at a time, ~45 min
uv run python -m eval.run_data_vs_steps  # more data vs longer training, ~17 min
uv run python -m eval.run_self_correct --ckpt checkpoints/narrow.pt
```

`checkpoints/narrow.pt` comes from the A5 commands; train it with `--out checkpoints/narrow.pt`. The default `eval.run_phase1` command expects `checkpoints/editor.pt`.

### One change at a time

Each row adds one change to the row above, & trains on 20k pairs for 30 epochs unless stated.

| variant | mass 0.05-0.2 kg | mass 0.2-2 kg | mass 2-10 kg | friction (3 bands) | com (3 bands) | new push cm (3 bands) |
|---|---|---|---|---|---|---|
| current editor (0.2 to 2 kg, fixed pushes) | 70 ±5 | 15 ±1 | 58 ±0 | 17 / 16 / 37 | 15 / 15 / 24 | 3.7 / 3.7 / 16.8 |
| + rough mass guess | 40 ±3 | 13 ±1 | 57 ±1 | 19 / 15 / 33 | 14 / 15 / 23 | 3.4 / 3.4 / 15.7 |
| + range 0.05 to 10 kg | 40 ±2 | 22 ±1 | 24 ±0 | 18 / 18 / 24 | 18 / 19 / 24 | 3.8 / 4.6 / 6.7 |
| + log-scale mass | 16 ±0 | 17 ±1 | 22 ±0 | 16 / 17 / 23 | 15 / 17 / 23 | 3.1 / 4.1 / 6.4 |
| + pushes scaled to the guessed weight | 19 ±1 | 16 ±1 | 14 ±1 | 15 / 17 / 21 | 15 / 15 / 17 | 2.8 / 3.5 / 4.1 |
| + 100k pairs (30 epochs) | **6 ±0** | **4 ±0** | **6 ±0** | 8 / 8 / 12 | 7 / 7 / 9 | 1.5 / 1.7 / 2.3 |
| the rough guess alone | 30 | 33 | 29 | 33 / 34 / 34 | 33 / 34 / 33 | 6.3 / 9.5 / 9.9 |

- **Widening the range alone trades accuracy:** heavy objects improve, but the original 0.2 to 2 kg band gets worse (13% to 22%).
- **Log-scale mass** fixes light objects (40% to 16%).
- **Scaled pushes** fix heavy ones. With the old 5 to 20 N pushes, 68% of pushes on a 2 to 10 kg box moved it less than 1 cm; scaled, 10% did.
- **Uncertainty is honest from log-scale mass on.** The truth fell within 1 std 60 to 65% of the time in every band (ideal 68%); the current editor managed 31% on heavy objects, so it was wrong without knowing it.

### More data, or just longer training?

The 100k run also took 5 times as many training steps. Same steps, single seed:

| | mass (3 bands) | friction | com | new push cm |
|---|---|---|---|---|
| 20k pairs, 150 epochs | 14 / 9 / 12 | 14 / 14 / 18 | 11 / 12 / 15 | 2.3 / 2.6 / 3.3 |
| 100k pairs, 30 epochs | 6 / 4 / 6 | 8 / 8 / 12 | 7 / 7 / 9 | 1.5 / 1.8 / 2.3 |

Longer training helps (compare 19 / 16 / 14 for mass at 30 epochs), but **most of the gain is from data**, more than A5's small gap between training & validation error suggested.

### Against CMA-ES, on the same 60 objects per band

| | mass (3 bands) | friction | com | new push cm |
|---|---|---|---|---|
| editor, 100k pairs | 6 / 3 / 7 | 8 / 7 / 11 | 7 / 6 / 10 | 1.6 / 1.7 / 2.3 |
| CMA-ES, ~300 simulations | 11 / 6 / 12 | 10 / 12 / 21 | 6 / 5 / 11 | 1.4 / 1.3 / 2.5 |

The editor is now more accurate on mass & friction; CMA-ES is still slightly better on center of mass & on re-simulated paths for light & medium objects. CMA-ES searches the whole wide range from scratch with the same ~300-simulation budget as in A5.

### Self-correction (on the narrow A5 editor)

Predict, re-simulate with the prediction, give the editor the new comparison, repeat. "Keep best" keeps the round whose simulation best matches the recording, which needs no ground truth. 200 test objects, one trained editor:

| method | simulations | mean parameter error % | new push cm |
|---|---|---|---|
| editor, one shot | 1 | 14.1 | 3.92 |
| editor, 3 rounds, keep best | 4 | 11.5 | 3.14 |
| editor, 10 rounds, keep best | 11 | 11.1 | 3.08 |
| CMA-ES from the middle of the range | 104 | 10.9 | 2.63 |
| CMA-ES from the editor's answer | 104 | 8.0 | 1.89 |
| CMA-ES from the middle of the range | 304 | 6.3 | 1.45 |
| CMA-ES from the editor's answer | 304 | 5.9 | 1.25 |

It levels off after about 3 rounds, probably because the editor rarely saw close pairs in training. Starting a search from the editor's answer helps most when simulations are limited.

### Limits

- Still sim to sim, noise-free, one box shape & size, inertia of a uniform box.
- The rough guess has the same quality for every object; Part B's real error will vary by object.
- 2 of 100,000 training pairs went unstable in simulation & were kept. CMA-ES occasionally tries combinations that blow up (a 0.05 kg box under pushes sized for a heavy guess); they score badly & aren't chosen.
- Friction is still 0.2 to 1.0; Part B's material table has values below that (ABS plastic 0.14).

### What this suggests next

1. Make the wide setup the default once this is reviewed, & train on more than 100k pairs: the curve hasn't flattened.
2. Widen friction to cover the material table (about 0.05 to 1.2).
3. Retrain with close pairs mixed in, so self-correction can keep improving past round 3.
4. Add observation noise. Testing on real pushes (A12) is blocked: both public datasets are gone, so it would need our own recordings.

## Wider friction range: 0.1 to 1.2 (2026-12-19)

**Widening friction works: with log-scale friction & a rough friction guess, friction error is 7 to 9% for slippery & ordinary objects, & mass stays at 4 to 5%.** Objects with friction above 1.0 remain the weak spot, at about 15%.

The range comes from Part B's material table (B6): its dry sliding (kinetic) values run from 0.12 to 1.0, & most starting (static) values stay below 1.1. MuJoCo uses one friction value, so 0.1 to 1.2 covers almost all of it. It leaves out metal on metal & rubber (up to 1.6 & beyond).

### Setup

As for the wide mass range, plus: test friction spread evenly on a log scale from 0.1 to 1.2. Every editor trains on 100k pairs for 30 epochs, **one seed each** (three 100k seeds differed by under 1 point before). The rough friction guess has the same quality as the mass guess (usually within a factor of 1.6), standing in for Part B's material-table estimate. Scores are by friction band: 823 slippery (0.1 to 0.2), 1,959 middle (0.2 to 1.0) & 218 grippy (1.0 to 1.2) objects. Friction & mass errors are medians as % of the object's own value.

```
uv run python -m eval.run_wide_friction   # ~35 min
```

### Results

| variant | friction (slippery / middle / grippy) | mass | com % of range | new push cm |
|---|---|---|---|---|
| wide mass only (friction 0.2 to 1.0) | 23 / 11 / 19 | 6 / 5 / 13 | 8 / 7 / 8 | 5.0 / 2.2 / 1.4 |
| + friction 0.1 to 1.2 | 9 / 10 / 14 | 5 / 6 / 11 | 7 / 8 / 9 | 3.7 / 2.1 / 1.3 |
| + log-scale friction | 8 / 9 / 16 | 4 / 6 / 10 | 7 / 8 / 9 | 3.6 / 1.9 / 1.4 |
| **+ rough friction guess** (`--setup wide_friction`) | **7 / 9 / 15** | 4 / 5 / 11 | 6 / 7 / 9 | 3.0 / 1.9 / 1.4 |
| the rough guesses alone | 26 / 32 / 11 | 32 / 31 / 34 | 33 / 34 / 35 | 15.0 / 9.4 / 5.2 |
| CMA-ES, ~300 simulations, 30 objects per band | 4 / 6 / 19 | 3 / 7 / 20 | 5 / 6 / 10 | 2.1 / 1.6 / 1.7 |

- **The old editor failed outside its range without knowing it.** For grippy objects the true friction fell within 1 std 20% of the time (ideal 68%). Every widened editor gets 55 to 68% for friction in every band, though mass is still overconfident for grippy objects (50 to 53%).
- **Slippery objects are not the hard case.** Their friction error is the lowest. Their box paths are less accurate (3 to 4 cm) because they slide further, & 35% of their pushes are still sliding when the recording ends.
- **Grippy objects are the hard case**, for friction & mass alike. The box slides less, & tips more often: 7% of grippy objects tilted more than 20 degrees, against 4% in the middle band; the observations don't include tilt.
- **Log scale is a trade-off:** better for slippery & middle objects, about 2 points worse for grippy ones. With one seed, 1-point differences may be noise.
- **The rough guess alone beats every editor on grippy friction (11%).** Partly an artifact: guesses above the 1.2 ceiling are capped there, close to these objects' true values. But the editor also moves away from a good guess for these objects, which needs a closer look.

### Limits

All the limits of the wide mass range apply. Also: one seed per variant; CMA-ES on only 30 objects per band; static & kinetic friction are not distinguished.

### What this suggests next

1. Look at grippy objects: record tilt, or weaken pushes when friction is high, so the box slides rather than tips.
2. Lengthen the recording for slippery objects, so the box comes to rest.
3. Mixing in close pairs, more data & observation noise, as suggested for the wide mass range, still apply.

## Calibrating from Part B's real guesses (2026-12-19)

**Training on Part B's measured errors makes the editor safe to use with its real guesses.** Retrained on Part B's newest errors (end of this section), it gets mass to a median of 5 to 6% & keeps the worst tenth under 22%. With guesses as poor as Part B's for everyday objects, the editor trained on a mix of catalog & everyday errors keeps the worst tenth of mass errors under 20%, against 49% for the editor trained on kind guesses, & its uncertainty becomes honest again. It loses nothing on catalog guesses. Friction stays the weak parameter, at about 12%, because Part B's friction guesses carry almost no information.

### Where the guess errors come from

So far the nominal guess has been "usually within a factor of 1.6" for mass & friction, & random for the center of mass. Part B has since measured how wrong it really is (`PART_B` in `envs/setup.py`):

| | kind guesses (before) | catalog products (B15 part 1) | everyday objects (B15 part 2) |
|---|---|---|---|
| mass: ln(guess / true) | 0 ± 0.50 | 0 ± 0.63 (ALDE 0.44 to 0.55 on unfamiliar ABO products) | **+0.95** ± 1.18 (ALDE 1.23 on Physics 101; 2.6x too heavy on average) |
| friction | within a factor of 1.6 | ln(guess) = −0.75 + 0.22 ln(true) ± 0.53 | same |
| center of mass | random | always the geometric center | same |

The friction line is fitted to the 28 scored kinetic pairs of B9 part 1 (IDPP & NeRF2Physics). Its slope of 0.22 means the table gives roughly the same answer whatever the true friction is. The mass stds are worked out from ALDE assuming a bell curve; the real errors have heavier tails. Guesses are clipped to the editor's range (0.05 to 10 kg, friction 0.1 to 1.2).

A guess matters twice: the editor starts from it, & push force is sized to it. An everyday object guessed 2.6 times too heavy is also pushed about 2.6 times too hard.

### Setup

Three editors, 100k pairs & 30 epochs each, one seed: trained on the kind guesses (the `wide_friction` editor, reused), on catalog errors, & on a 50/50 mix of catalog & everyday errors (`--setup part_b`). Each is tested on the same 3,000 objects under all three kinds of guess. Mass error is the median, plus the 90th percentile (the worst tenth of objects are above it), as % of the object's own mass. CMA-ES starts from the middle of the range, so it ignores the guess, but its pushes are still sized to it.

```
uv run python -m eval.run_part_b_guesses   # ~20 min on the RTX 5060 Ti; resumes from saved editors
```

### Results

| tested with | method | mass median | mass, worst tenth above | friction median | com % of range | new push cm | within 1 std, mass / friction |
|---|---|---|---|---|---|---|---|
| catalog guesses | the guess itself | 38 | 114 | 52 | 25 | 11.7 | |
| | editor, kind guesses | 5.0 | 17 | 9.8 | 6.7 | 2.2 | 58% / 59% |
| | editor, catalog | 4.7 | 16 | 8.5 | 6.2 | 2.1 | 61% / 63% |
| | **editor, mixed** | 5.1 | 17 | 9.9 | 6.0 | 2.2 | 62% / 62% |
| | CMA-ES, 60 objects | 4.1 | 30 | 5.3 | 6.0 | 2.0 | |
| everyday guesses | the guess itself | 110 | 736 | 52 | 25 | 13.7 | |
| | editor, kind guesses | 8.2 | 49 | 14.3 | 8.6 | 3.6 | 44% / 54% |
| | editor, catalog | 7.0 | 33 | 12.0 | 7.9 | 3.0 | 55% / 63% |
| | **editor, mixed** | 5.9 | **20** | 12.4 | 6.6 | 2.6 | 61% / 63% |
| | CMA-ES, 60 objects | 5.7 | 31 | 5.7 | 7.0 | 1.8 | |
| kind guesses | editor, kind guesses | 4.7 | 15 | 8.7 | 7.1 | 2.1 | 61% / 65% |
| | editor, catalog | 14.2 | 46 | 29.2 | 14.7 | 5.0 | 29% / 26% |
| | editor, mixed | 13.4 | 43 | 34.4 | 15.6 | 5.9 | 33% / 26% |
| | CMA-ES, 60 objects | 5.0 | 29 | 5.9 | 4.6 | 1.7 | |

- **The mixed editor is the one to use with today's Part B.** On everyday guesses it halves the worst-tenth mass error of the catalog editor & is honest about its uncertainty. On catalog guesses all three editors are within about a point of each other.
- **An editor only works with the kind of guess it was trained on.** Given the kind guesses, the catalog & mixed editors do badly (13 to 14% mass, 29 to 34% friction, overconfident). They have learned that a friction guess means almost nothing & that the center of mass always starts at 0. So **if Part B's estimates improve, the editor must be retrained on the new error profile.** `PART_B` is where those numbers live.
- **Friction is limited by the guess.** With guesses that follow the truth, the editor gets 9%; with Part B's, 12%. CMA-ES, which doesn't use the guess, gets about 6%, so the information is in the pushes & the editor isn't extracting it all.
- **CMA-ES has a worse worst tenth than the mixed editor on mass** (30 to 31% against 17 to 20%), though the CMA-ES rows cover only 60 objects.

### Part B changed while this ran

Two Part B results landed during the run (B16, B17 part 2), so the error profiles above are already a little out of date:

- **Friction (B16):** putting the same 28 B9 questions to the revised table gives ln(guess) = −0.71 + 0.36 ln(true) ± 0.49. It follows the truth a little more (correlation 0.34, was 0.20).
- **Mass for everyday objects (B17 part 2):** the estimator now falls back to a wide prior for unfamiliar photos. On Physics 101 with a size that gives ALDE 1.37 & 1.6 times too light on average: ln(guess / true) = −0.49 ± 1.64 by the same bell-curve working.

The saved editors, scored with these profiles (no retraining; `--no-train --tests catalog_b16 everyday_b17`):

| tested with | method | mass median | mass, worst tenth above | friction median | com % of range | new push cm | within 1 std, mass / friction |
|---|---|---|---|---|---|---|---|
| catalog, after B16 | the guess itself | 38 | 114 | 44 | 25 | 11.5 | |
| | editor, kind guesses | 4.6 | 17 | 9.1 | 6.6 | 2.1 | 59% / 61% |
| | editor, catalog | 4.6 | 16 | 8.3 | 6.0 | 2.1 | 61% / 63% |
| | editor, mixed | 5.0 | 17 | 9.8 | 5.9 | 2.1 | 62% / 62% |
| | CMA-ES, 60 objects | 4.1 | 30 | 5.3 | 6.0 | 2.0 | |
| everyday, after B17 | the guess itself | 70 | 298 | 44 | 25 | 22.1 | |
| | editor, kind guesses | 7.6 | 40 | 12.8 | 9.2 | 3.3 | 49% / 55% |
| | editor, catalog | 7.0 | 32 | 11.2 | 8.3 | 2.9 | 55% / 57% |
| | **editor, mixed** | 6.8 | **27** | 12.0 | 7.9 | 2.9 | 57% / 60% |
| | CMA-ES, 60 objects | 7.2 | 56 | 8.2 | 8.4 | 2.1 | |

The mixed editor is still the best of the three on everyday objects, but by less, & no editor is honest about its uncertainty there. None was trained on guesses that are too light, which also make pushes too weak (CMA-ES suffers from that too: its worst tenth is above 56%).

### Retrained on the newest errors

A fourth editor, trained the same way on a 50/50 mix of the two newest profiles (`mixed_b17`, now what `--setup part_b` means). One seed, 649 s to generate & train.

| tested with | editor | mass median | mass, worst tenth above | friction median | com % of range | new push cm | within 1 std, mass / friction |
|---|---|---|---|---|---|---|---|
| catalog, after B16 | mixed | 5.0 | 17 | 9.8 | 5.9 | 2.1 | 62% / 62% |
| | **mixed, newest errors** | 4.7 | 15 | 8.2 | 6.0 | 2.0 | 61% / 65% |
| everyday, after B17 | mixed | 6.8 | 27 | 12.0 | 7.9 | 2.9 | 57% / 60% |
| | **mixed, newest errors** | **6.2** | **22** | **10.5** | 7.4 | 2.4 | 61% / 62% |
| catalog (B15) | mixed | 5.1 | 17 | 9.9 | 6.0 | 2.2 | 62% / 62% |
| | mixed, newest errors | 4.8 | 15 | 8.4 | 6.1 | 2.0 | 60% / 65% |
| everyday (B15) | mixed | 5.9 | 20 | 12.4 | 6.6 | 2.6 | 61% / 63% |
| | mixed, newest errors | 6.6 | 21 | 11.8 | 7.3 | 2.8 | 60% / 64% |

- **Best of the four on Part B's current guesses**, in every column but one (com, 0.1 behind on catalog guesses), & honest about its uncertainty (61% to 65%).
- **It gives up little on the older profiles**: on B15's everyday guesses it is 0.7 points behind the editor trained for them.
- **Friction improved most** (12.0% to 10.5% on everyday objects), probably because the revised table's guesses carry a little more information & the editor now knows how much.
- CMA-ES still has the better friction (5 to 8%) & a much worse worst tenth on mass (30 to 56%).

### Limits

- One seed per editor. The everyday mass error comes from 101 small objects (Physics 101) & the friction line from 28 measurements, so the error profiles are rough.
- Bell-curve errors; Part B's real ones have heavier tails.
- Pushes sized to a mass guess that is far too heavy can fling a light box very far: in the mixed training set, 402 of 100,000 pairs moved the box more than 5 m, & one 422 m. On a real table those objects would fall off. A push force cap, or a first gentle push to check the guess, would handle this.
- Everything from earlier sections still applies: sim to sim, noise-free, one box shape & size.

### What this suggests next

1. Use `--setup part_b` (the editor trained on the newest errors) for anything fed by Part B.
2. Cap push force, or start each object with a gentle probing push & size later pushes to what it shows (A8).
3. Rerun this whenever Part B's measured errors change.

## Close pairs & self-correction (2026-12-20)

**Training on close pairs makes self-correction work, & with 300k pairs the editor now beats CMA-ES on every measure, using 5 simulations instead of 300.** With Part B's current everyday-object guesses, mass goes from 6.3% (today's `--setup part_b` editor) to 1.2% after 5 rounds, the worst tenth from above 22% to above 7%, & friction from 10.6% to 2.3%. Without close pairs, extra rounds make mass & friction slightly worse.

### Why

Self-correction: predict, re-simulate the pushes with the prediction, give the editor that new comparison, repeat; "keep best" keeps the round whose simulation best matches the recording, which needs no ground truth (as in the A5 section above). From round 2 on, the editor starts from a guess that is already close, but it had rarely seen one in training. A close pair (`close_share` in `envs/setup.py`) is an ordinary Part B pair whose guess is replaced by one near the truth, off by a spread drawn evenly on a log scale from 0.01 to 0.15 of each range (mass about 5% to 80% off). The pushes stay sized to Part B's first guess, as they are in later rounds. `--setup part_b_close` makes a third of the pairs close.

### Setup

Four editors on Part B's current guesses, 30 epochs, one seed each: 100k & 300k pairs, each with & without close pairs. The 100k editor without close pairs is the `--setup part_b` one from the section above. Each is tested on 1,000 objects with catalog guesses & 1,000 with everyday guesses. Round r costs r simulations. "Recording fit" is how far the simulated box is from the recorded one, on average.

```
uv run python -m eval.run_close_pairs   # ~60 min on the RTX 5060 Ti (100k: 10 min, 300k: 22 to 26 min each)
```

### Results

Everyday-object guesses (B17):

| editor | rounds | mass median | mass, worst tenth above | friction median | com % of range | new push cm | recording fit cm |
|---|---|---|---|---|---|---|---|
| 100k (today's) | 1 | 6.3 | 22.5 | 10.6 | 7.5 | 2.5 | 2.92 |
| | 5, keep best | 7.0 | 28.2 | 11.1 | 7.7 | 2.5 | 2.14 |
| 100k, close pairs | 1 | 6.9 | 24.6 | 12.3 | 8.1 | 2.9 | 3.28 |
| | 5, keep best | 2.8 | 15.1 | 4.4 | 4.7 | 1.5 | 1.03 |
| 300k | 1 | 3.0 | 13.4 | 5.9 | 4.6 | 1.7 | 2.01 |
| | 5, keep best | 3.6 | 16.3 | 6.7 | 4.4 | 1.7 | 1.50 |
| **300k, close pairs** | 1 | 3.2 | 13.7 | 6.9 | 4.7 | 1.9 | 2.18 |
| | 5, keep best | **1.2** | **7.0** | **2.3** | **2.4** | **0.9** | 0.69 |
| | 10, keep best | 1.1 | 6.6 | 2.0 | 2.1 | 0.9 | 0.61 |
| CMA-ES, 300 simulations, 60 objects (section above) | | 7.2 | 55.6 | 8.2 | 8.4 | 2.1 | |

Catalog guesses (B16):

| editor | rounds | mass median | mass, worst tenth above | friction median | com % of range | new push cm | recording fit cm |
|---|---|---|---|---|---|---|---|
| 100k (today's) | 1 | 4.7 | 15.6 | 8.1 | 5.9 | 2.0 | 1.95 |
| | 5, keep best | 5.4 | 19.0 | 9.0 | 5.6 | 1.9 | 1.66 |
| 100k, close pairs | 5, keep best | 2.4 | 9.6 | 3.7 | 3.4 | 1.2 | 0.78 |
| 300k | 1 | 2.4 | 8.5 | 4.7 | 3.5 | 1.4 | 1.35 |
| **300k, close pairs** | 5, keep best | **1.0** | **4.9** | **2.0** | **1.6** | **0.8** | 0.54 |
| | 10, keep best | 0.9 | 4.4 | 1.9 | 1.5 | 0.8 | 0.47 |
| CMA-ES, 300 simulations, 60 objects | | 4.1 | 30.4 | 5.3 | 6.0 | 2.0 | |

All rounds for every editor are in `data/close_pairs.txt` (not committed; rerun to get it).

- **Close pairs are what make extra rounds help.** Without them, every round after the first fits the recording better but moves mass & friction further from the truth (center of mass barely changes). Probably the editor matches the trajectory by trading one parameter against another; this was not checked. With them, rounds 2 to 5 cut the errors by half to two thirds.
- **Close pairs cost a little in round 1** (6.3% to 6.9% mass at 100k), since a third of the data is spent on them. By round 2 they are well ahead.
- **More data helps on its own, & a lot.** 300k pairs halve the round-1 errors of 100k (mass 6.3% to 3.0%). This also has 3 times the training steps; earlier (wider mass range) data mattered even at equal steps. The curve may still not be flat.
- **The two add up.** 300k with close pairs is the best editor on every measure.
- **It levels off at about 10 rounds** (20 rounds: mass 1.0%, worst tenth above 6.4%, friction 2.0% on everyday guesses).
- **Friction, the editor's weak spot so far, is now better than CMA-ES** (2.3% against 8.2% on everyday guesses).

### Limits

- One seed per editor. The CMA-ES rows are from the section above: the first 60 of the same test objects, against 1,000 for the editors, so those numbers are rough.
- Everything is sim to sim & noise-free. With a real recording, the fit cannot get to 0.5 cm, & later rounds may chase noise. Observation noise is the next thing to test.
- Same scene, box & push style as before.

### What this suggests next

1. Make the 300k close-pair editor (`--setup part_b_close`, 300k pairs) the default, with 5 to 10 rounds of self-correction.
2. Add observation noise to the recordings, to see how much of this survives a real camera.
3. Try more data again (1M pairs is about 75 minutes on the GPU) & a higher share of close pairs.

## Camera noise (2026-12-20)

**Training with noise makes the editor robust to it: with 10 mm & 5 degrees of camera noise in every frame, it still gets mass to 2.7% & friction to 5.1% (everyday guesses, 10 rounds), better than CMA-ES's 6.3% & 9.4%.** The editor trained on perfect recordings falls apart from 5 mm on (18.7% & 30.5%), & self-correction does not rescue it. The price of training with noise is small: on perfect recordings, mass 1.1% becomes 1.4%, & the worst tenth goes from above 6.4% to above 10.4%.

### Setup

Noise (`envs/noise.py`) is added to the box's recorded position & angle, never to the pusher, which a robot knows from its own joints. Jitter is new in every frame; an offset, as from a badly calibrated camera, is constant within a push & cannot be averaged away. 2 mm & 1 degree is what Part C uses.

- **clean:** the 300k close-pair editor from the section above, never shown noise.
- **noisy:** the same setup, retrained (300k pairs, a third close, 30 epochs, one seed) with new noise on every batch. Each object gets its own jitter (0 to 10 mm) & offset (0 to 5 mm), small sizes more often than large ones.
- **CMA-ES:** 300 simulations from the middle of the range, on the first 200 of the same objects.

1,000 test objects per kind of guess, the same objects & the same noise (scaled) at every level. Self-correction's "keep best" compares with the noisy recording, which is all a robot has. "Path fit" compares with the true path.

```
uv run python -m eval.run_noise   # ~60 min: training 23 min on the RTX 5060 Ti, then scoring on the CPU
```

### Results

Everyday-object guesses (B17), 10 rounds of self-correction for both editors. Each cell is mass median / mass, worst tenth above / friction median, in %:

| camera noise | clean editor | **noisy editor** | CMA-ES, 200 objects |
|---|---|---|---|
| none | **1.1** / **6.4** / **2.0** | 1.4 / 10.4 / 2.7 | 7.1 / 54.4 / 7.9 |
| 1 mm & 0.5 deg | 2.0 / 11.3 / 3.3 | **1.4** / **10.6** / **2.6** | 7.1 / 52.2 / 8.1 |
| 2 mm & 1 deg | 4.2 / 24.3 / 6.6 | **1.5** / **10.8** / **3.1** | 7.6 / 49.2 / 7.6 |
| 5 mm & 2.5 deg | 18.7 / 62.9 / 30.5 | **1.8** / **12.6** / **3.4** | 9.2 / 47.0 / 9.0 |
| 10 mm & 5 deg | 42.3 / 83.5 / 82.2 | **2.7** / **14.7** / **5.1** | 6.3 / 35.3 / 9.4 |
| 2 mm & 1 deg + 2 mm offset per push | 5.2 / 29.0 / 8.4 | **1.5** / **11.3** / **2.9** | 7.6 / 42.1 / 9.2 |

Catalog guesses (B16), same layout:

| camera noise | clean editor | **noisy editor** | CMA-ES, 200 objects |
|---|---|---|---|
| none | **0.9** / **4.3** / **1.9** | 1.2 / 6.3 / 2.1 | 4.7 / 36.5 / 6.0 |
| 2 mm & 1 deg | 3.2 / 12.7 / 5.5 | **1.2** / **6.3** / **2.3** | 5.2 / 31.3 / 6.8 |
| 5 mm & 2.5 deg | 15.0 / 37.2 / 25.3 | **1.5** / **7.0** / **2.9** | 6.1 / 28.2 / 6.1 |
| 10 mm & 5 deg | 37.5 / 64.0 / 75.9 | **2.3** / **10.5** / **4.5** | 6.2 / 34.1 / 6.0 |
| 2 mm & 1 deg + 2 mm offset per push | 4.6 / 15.9 / 7.3 | **1.3** / **6.1** / **2.5** | 5.7 / 27.2 / 5.5 |

Every level, round & column (com, new push error, path fit) is in `data/noise.txt` (not committed; rerun to get it).

- **The clean editor is fragile.** Already at 2 mm, Part C's level, its mass error is about 4 times larger. At 10 mm its friction (82%) is worse than the guess it started from (44%). Extra rounds fit the noisy recording better without getting the parameters closer.
- **The noisy editor barely notices noise up to 5 mm,** & loses only a little at 10 mm. Self-correction still helps it at every level (everyday, 10 mm: round 1 mass 5.2%, round 10 2.7%).
- **A constant offset per push is no worse than jitter alone** for the noisy editor.
- **CMA-ES hardly changes with noise,** because it averages over 90 frames. It is still well behind the noisy editor everywhere, & its worst tenth is 2 to 6 times worse.
- **Training with noise costs a little on perfect recordings,** mostly in the worst tenth (6.4% to 10.4% on everyday guesses) & the center of mass (2.1% to 3.6% of range).

### Limits

- **The test noise has the same form as the training noise** (bell curves, independent frames, constant offsets), & stays inside the training range. A real tracker also drops frames, lags, & makes errors that grow with speed or that follow the box's angle. Noise above 10 mm was not tested.
- One seed. Still sim to sim: the simulator playing reality is the same one the editor learns from, so nothing is wrong but the four numbers & the camera.

### What this suggests next

1. Train with noise from now on: the default setup should include it.
2. Measure the real camera's noise when there is a setup to record pushes with, & test with that noise model.
3. Make the simulator that plays reality differ from the one the editor learns from (e.g. a different contact model or time step), the next-biggest gap to a real robot.

## More shapes (A6, 2026-12-20)

**The editor works on shapes it never practiced on, as long as the simulator has the right shape: on unseen L-shapes its mass error is 2.0% to 2.5% (everyday guesses), against 1.6% on the box it was trained on. The real risk is a wrong shape in the simulator. Training with mistaken shapes in half the pairs makes the editor much more robust to that, also on the unseen L: with the L's outline box in the simulator, mass 6.5% becomes 4.1% & the worst tenth above 40% becomes above 21%.** It costs a little when the shape is right (box, mass 1.6% to 1.9%).

### Setup

Shapes (`envs/shapes.py`) are 6 cm tall: boxes 9 to 14 by 6 to 11 cm, cylinders 8 to 13 cm across standing on end, L-shapes 9 to 12 by 8 to 10 cm with 3 to 4.5 cm arms. Positions & the center of mass are measured from the center of the outline area. A wrong shape in the simulator keeps that point, so both recordings follow the same spot on the object.

Three editors, each 300k pairs, a third close, 30 epochs, training noise, one seed:

- **box only:** the noise-trained editor from the camera-noise section. Only ever saw the 12 x 8 cm box.
- **varied:** boxes & cylinders of random sizes, always the right shape in the simulator (`--setup shapes`).
- **varied+wrong:** the same objects & pushes, but in half the pairs the simulator's shape is mistaken (`--setup shapes_wrong`): each side off by about 10%, & half of those also the wrong kind (a box taken for a cylinder, a cylinder for its outline box).

No editor saw an L-shape. Each is tested with the simulator given the **right shape**, a **size off** by about 10% per side, or the object's **outline box**, which is what `scenes/builder.py` uses for every object. 1,000 test objects per kind & guess, 2 mm & 1 degree of camera noise (Part C's level), 5 rounds of self-correction, CMA-ES (300 simulations) on the first 200.

```
uv run python -m eval.run_shapes   # ~1 h 10 min: training 57 min on the RTX 5060 Ti, then scoring
```

### Results

Everyday-object guesses (B17). Each cell is mass median / mass, worst tenth above / friction median, in %:

| real object | simulator has | box only | varied | **varied+wrong** | CMA-ES, 200 objects |
|---|---|---|---|---|---|
| 12 x 8 cm box | right shape | **1.6** / 12.3 / 3.3 | 1.7 / **12.1** / **3.1** | 1.8 / 13.6 / 3.3 | 6.4 / 45.4 / 7.4 |
| | size off | 3.7 / 25.4 / 5.7 | 4.3 / 29.3 / 6.4 | **2.6** / **16.3** / **4.5** | 12.6 / 68.0 / 13.8 |
| boxes | right shape | **1.6** / **12.1** / **3.1** | **1.6** / 12.6 / 3.4 | 1.9 / 14.6 / 3.5 | 7.1 / 45.4 / 7.3 |
| | size off | 4.1 / 26.8 / 6.4 | 4.8 / 28.6 / 7.1 | **2.7** / **15.5** / **4.7** | 12.7 / 72.9 / 15.5 |
| cylinders | right shape | 1.8 / 14.8 / 4.2 | **1.6** / **11.6** / **3.5** | 1.9 / 15.1 / 3.7 | 6.7 / 36.7 / 7.8 |
| | size off | 4.6 / 33.6 / 8.2 | 5.3 / 34.4 / 8.4 | **2.5** / **16.6** / **4.8** | 11.9 / 53.0 / 11.4 |
| | outline box | 7.3 / 35.7 / 13.1 | 6.8 / 33.9 / 12.3 | **4.2** / **19.9** / **7.7** | 28.2 / 69.2 / 36.0 |
| **L-shapes (unseen)** | right shape | 2.3 / 16.0 / 4.2 | **2.0** / **14.0** / **4.0** | 2.5 / 15.2 / 4.5 | 6.7 / 40.1 / 7.8 |
| | size off | 4.8 / 26.2 / 7.4 | 4.7 / 26.7 / 7.8 | **3.2** / **17.3** / **6.3** | 17.6 / 74.2 / 21.3 |
| | outline box | 6.5 / 40.3 / 10.5 | 7.4 / 43.3 / 11.9 | **4.1** / **20.9** / **7.6** | 16.8 / 59.5 / 21.4 |

Catalog guesses (B16) tell the same story at lower errors. L-shapes with the outline box: box only 5.6 / 24.2 / 8.3, varied 6.4 / 29.3 / 9.5, **varied+wrong 3.4 / 13.9 / 6.4**. Every kind, condition & column (round 1, center of mass, new-push error, path fit, worst tenth without tipped objects) is in `data/shapes.txt` (not committed; rerun to get it).

How well the simulator then predicts new pushes (median cm, everyday guesses). "True numbers" puts the exact mass, friction & center of mass into the simulator's shape:

| real object | simulator has | true numbers | box only | varied | varied+wrong |
|---|---|---|---|---|---|
| L-shapes | right shape | 0 | 1.01 | 1.01 | 1.11 |
| | size off | 1.45 | 2.30 | 2.25 | 2.17 |
| | outline box | 2.49 | 3.87 | 3.74 | 3.39 |
| cylinders | outline box | 4.34 | 5.56 | 5.35 | 4.93 |

- **Held-out shapes are not the problem.** With the right shape, all three editors' median mass error on L-shapes they never saw is within 0.7 points of their score on boxes. Practicing on varied shapes helped only the kind it practiced on (cylinders, worst tenth 14.8% to 11.6%).
- **Practicing on the right shapes does not prepare the editor for wrong ones.** "Varied" is no better than "box only" when the shape is off.
- **Practicing on mistaken shapes does.** It cuts the worst tenth by a third to a half for every kind & mistake, including the unseen L & the outline box, a mistake it practiced only on cylinders.
- **A wrong shape limits prediction whatever the numbers.** With the outline box, even the exact mass, friction & center of mass mispredict a new push of an L by 2.5 cm & of a cylinder by 4.3 cm. The best editor adds about 1 cm to that. Getting the shape right is worth more here than better numbers.
- **CMA-ES fits the recording better with a wrong shape** (path fit 3.3 cm against 5.8 cm on L-shapes with the outline box) **while getting the numbers 4 times worse.** It bends mass & friction to make up for the shape. A good fit is no proof of good numbers.
- **Tipping is not what makes the worst tenth.** With everyday guesses 11% to 18% of objects tip by 15 degrees or more in some push (cylinders & L-shapes most), but leaving them out leaves the worst tenth about the same (`data/shapes.txt`, "same, never tipped").

### Limits

- One seed per editor. Only three kinds of shape, all 6 cm tall & lying flat, & only one L orientation. The test's size & kind mistakes are of the same form as the training's.
- The editor isn't told the shape; it sees it only through the nominal recording.
- An L's small x-y inertia cross term is left out (`envs/shapes.py`).
- Still sim to sim.

### What this suggests next

1. Train with mistaken shapes from now on, as with noise: the cost on the right shape is small next to the gain on a wrong one.
2. Collide each object with its scanned shape in `scenes/builder.py` instead of its outline box. No editor can recover what the outline box loses in prediction.
3. Try telling the editor the nominal shape, & test taller objects & other L orientations.

## Part A's editor in C6's pushing world (2026-12-20)

**Retrained in C6's own pushing world, the editor beats CMA-ES with 2 test pushes & matches it with 5, while simulating 6 worlds instead of 104 or 304.** Starting from C6's defaults, open-loop: 2 pushes 7.8 cm against 10.8 cm (paired difference 3.1 cm [1.9, 4.1]); 5 pushes 6.3 cm against 6.7 cm (0.4 cm [-0.6, 1.2], no difference shown). More pushes still matter: CMA-ES with 5 pushes beats the editor with 2 by 1.1 cm [0.2, 2.0].

### Why retrain

The editor trained in `envs/push_box.py` fails in C6's world (`payoff/env.py`): on the same objects & pushes its first mass estimate is 62% off, against 4% in its own scene. Most of the difference is the pusher: C6's weighs 0.1 kg with damping 1, the editor's 0.5 kg with damping 5, so the editor's pushes (which start 11 cm away) hit much harder. The rest is the friction cone (elliptic in C6). C6's objects are also outside its training: up to 27 cm long, 0.8 to 10 cm high, 8 g to 1.1 kg.

### Setup

`payoff/editor.py`, using C6's simulator, test pushes (`plan_pushes`, sized to the first guess) & camera (2 mm & 1 degree, & the box is unseen once it leaves 1 m):

- **Training objects:** 5 to 28 cm long, sides as thin as 8 mm, density 50 to 4,000 kg/m^3 (3 g to 10 kg), friction 0.1 to 1.2, center of mass within 30% of each side. The size is an input; the center of mass is learned as a share of each side.
- **First guess:** C6's defaults for a fifth of the objects, otherwise Part B's measured kind of error; a third of the pairs instead get a close guess, for self-correction.
- **Editor:** 300k pairs of 5 pushes, 30 epochs, training noise; each example keeps its first 1 to 5 pushes, so one editor serves both C6 budgets. One seed.
- **Calibrating:** 5 rounds of self-correction, keeping the round whose simulation best fits the recording (C6's own `path_loss`). That is 6 simulated worlds.

```
uv run python -m eval.run_c6_editor   # ~45 min: generating 7 min & training 27 min on the RTX 5060 Ti, then scoring
```

### Simulated objects

1,000 held-out objects from the training distribution, CMA-ES (C6's `CmaCalibrator`) on the first 200. Mass median / mass, worst tenth above / friction median, in %:

| method | 2 test pushes | 5 test pushes |
|---|---|---|
| first guess | 40.3 / 902 / 27.7 | same |
| CMA-ES, 100 worlds | 28.4 / 138 / 16.9 | 31.7 / 140 / 17.8 |
| CMA-ES, 300 worlds | 17.9 / 79 / 9.5 | 14.3 / 73 / 8.5 |
| **editor, 6 worlds** (same 200 objects) | **7.2 / 36 / 6.4** | **5.9 / 30 / 3.7** |

### C6

C6's 18 weighed YCB objects, 30 draws each, its seeds, planner & scores, starting from its defaults. Part B's rows are left out: its estimate files are not in the repo.

| planned with | open-loop mean, cm | median | within 2 cm | closed-loop mean, cm | within 2 cm | mass error, median | worst tenth above | worlds |
|---|---|---|---|---|---|---|---|---|
| truth | 1.1 [0.9, 1.2] | 0.9 | 89% | 0.5 [0.4, 0.6] | 97% | 0% | 0% | 0 |
| defaults | 43.8 [32.0, 57.0] | 29.1 | 1% | 44.4 [29.8, 61.0] | 7% | 100% | 4014% | 0 |
| defaults + 2 pushes, CMA-ES | 10.8 [9.7, 12.2] | 9.3 | 11% | 4.2 [3.3, 5.4] | 47% | 31% | 150% | 104 |
| defaults + 2 pushes, **editor** | **7.8 [6.4, 9.8]** | **4.5** | **28%** | **2.5 [1.5, 4.0]** | **73%** | **4%** | **26%** | 6 |
| defaults + 5 pushes, CMA-ES | 6.7 [5.3, 8.4] | 3.1 | 34% | 2.1 [1.3, 3.2] | 79% | 9% | 64% | 304 |
| defaults + 5 pushes, **editor** | **6.3 [4.7, 8.6]** | **2.7** | **37%** | 2.1 [1.0, 3.7] | **84%** | **2%** | **22%** | 6 |

Paired differences, 95% intervals over the 18 objects: 2 pushes, CMA-ES minus editor 3.1 cm [1.9, 4.1] open-loop & 1.7 [0.7, 2.7] closed-loop; 5 pushes 0.4 [-0.6, 1.2] & 0.1 [-0.7, 0.6]. Per object & every row: `data/c6_editor.txt` (not committed; rerun to get it).

- **The editor is far more accurate on the numbers,** & needs 17 to 50 times fewer simulations.
- **With 5 pushes that accuracy no longer shows in the task.** Mass 2% against 9% off, yet the same landing error. What is left (5.2 cm open-loop above the truth) is not the mass: the open-loop planner is sensitive to friction & the center of mass, & to its own randomness.
- **Not every object gains.** The bleach cleanser (1.1 kg, 25 cm) lands worse with the editor: 22.3 cm against 16.8 with 5 pushes.
- **The CMA-ES rows repeat C6 within noise:** 2 pushes 10.8 cm (published 10.8), 5 pushes 6.7 cm (published 6.3 [5.2, 7.6]), defaults 43.8 (43.7). C6 ran on an M1 Pro, this on Windows.

### Limits

- Still sim to sim, & easy: the simulator that plays reality is the one calibrated, so nothing is wrong but the four numbers & the camera. Only mass & size are real measurements.
- One seed. The editor's training objects cover C6's objects, but were not drawn from them.
- No Part B rows: they need C6's Part B estimate files.

### What this suggests next

1. Rerun with Part B's rows once its estimate files are available (`payoff/real_objects.py --replay` with the search cache).
2. Make reality differ from the simulator (pusher, contact model), where a learned editor & a fit can behave differently.
3. Use the editor's speed: with 6 worlds per calibration it can re-calibrate after every push.

## Reality that differs from the simulator (A18, 2026-12-21)

**Training the editor on random differences between reality & its simulator does not pay: it hedges everywhere instead of seeing through them.** It gets mass less wrong under a weak motor (253% to 41%) or Part A's heavier pusher (643% to 231%), but triples its error when reality is the simulator (5.3% to 17.1%), & in C6's pushing task it is never shown to land closer than A17's editor (paired differences up to 3.2 cm worse, none shown better). The differences that matter are those in how hard the box is really pushed, which a recording cannot tell apart from the box's mass.

### Setup

`payoff/mismatch.py` gives the "real" world settings the simulator otherwise takes as known: pusher mass, damping & friction against the box, the force delivered per newton commanded, box-table contact softness, friction cone, & resistance to turning. The planning & calibrating worlds keep C6's settings throughout.

- **Clean editor:** A17's (`checkpoints/c6_editor_300k.pt`), never shown a difference.
- **Gap editor:** the same recipe (300k pairs, a third close, 30 epochs, training noise, one seed), but each pair's "real" recording comes from a reality drawn from `mismatch.TRAIN_RANGES` (about a factor of 2 to 3 around C6's values; a fifth exactly the simulator; half pyramidal cone; half with turning resistance). 537 s to generate & about 25 min to train on the RTX 5060 Ti.
- **Target:** still the object's true four numbers, not those that best fit the recording in C6's simulator, so that the numbers describe the object.
- **Tests, fixed before the run:** the simulator itself; random training-range realities; & five outside the training ranges: Part A's pusher (0.5 kg, damping 5), a weak motor (70% of the force), soft contact (time constant 0.06 s), sticky turning (torsional friction 0.03 m) & all four together (plus the pyramidal cone).
- **Calibrating:** both editors 5 rounds, keep best (6 worlds); CMA-ES with C6's budgets (104 worlds for 2 pushes, 304 for 5) on the first 100 of 1,000 test objects. C6: 18 YCB objects x 30 draws from defaults, C6's seeds.

```
uv run python -m eval.run_sim_gap   # ~1 h on the RTX 5060 Ti: generating & training 34 min, scoring 28 min
```

### Simulated objects

1,000 held-out objects per reality; the same objects & pushes in every reality. Mass median / mass, worst tenth above / friction median, in %. CMA-ES on the first 100 (the editors on those 100 differ from their 1,000-object rows by a few points; all rows are in `data/sim_gap.txt`, not committed).

| reality | pushes | clean editor | gap editor | CMA-ES (100) |
|---|---|---|---|---|
| same as the simulator | 2 | **7.4 / 38 / 5.7** | 18.9 / 69 / 9.8 | 38.2 / 157 / 17.9 |
| | 5 | **5.3 / 31 / 4.0** | 17.1 / 66 / 7.8 | 15.1 / 72 / 8.2 |
| random, training ranges | 2 | 38.6 / 743 / 16.4 | **24.7 / 86 / 12.4** | 58.0 / 417 / 23.8 |
| | 5 | 40.0 / 861 / 15.8 | **24.2 / 83 / 10.9** | 45.2 / 317 / 19.9 |
| Part A's pusher | 2 | 529 / 2790 / 38.7 | **200 / 1422 / 27.2** | 784 / 4018 / 42.9 |
| | 5 | 643 / 3230 / 36.1 | **231 / 1480 / 25.9** | 796 / 6926 / 65.4 |
| weak motor | 2 | 236 / 1422 / 13.9 | **39.2 / 136 / 13.8** | 146 / 750 / 27.6 |
| | 5 | 253 / 1584 / 10.8 | **41.0 / 130 / 11.0** | 212 / 847 / 19.6 |
| soft contact | 2 | **8.2 / 41 / 7.1** | 18.3 / 67 / 9.7 | 31.6 / 92 / 24.3 |
| | 5 | **6.8 / 33 / 5.3** | 16.8 / 66 / 7.9 | 22.7 / 79 / 9.5 |
| sticky turning | 2 | **15.1 / 69** / 13.8 | 23.1 / 71 / **13.0** | 35.9 / 161 / 29.8 |
| | 5 | **15.1** / 102 / **11.8** | 23.5 / **72** / 13.5 | 36.6 / 114 / 32.6 |
| all four | 2 | 568 / 2770 / 47.6 | **302 / 1746 / 37.5** | 900 / 4843 / 54.7 |
| | 5 | 635 / 3002 / 45.5 | **355 / 1796 / 40.2** | 925 / 6773 / 56.8 |

The first guess is 40.3 / 902 / 27.7 throughout. Center of mass (% of the side) moves little: 2.7 to 12.4 for every editor & reality.

### C6

Open-loop mean landing error, cm, with 95% intervals; closed-loop in brackets after it. All rows: `data/sim_gap.txt`.

| reality | truth | defaults | 2 pushes: CMA-ES / clean / gap | 5 pushes: CMA-ES / clean / gap |
|---|---|---|---|---|
| same | 1.1 (0.5) | 43.8 (44.4) | 10.8 / **7.8** / 10.4 (4.2 / **2.5** / 4.3) | 6.7 / **6.3** / 9.5 (2.1 / **2.1** / 2.9) |
| Part A's pusher | 19.5 (14.0) | 15.0 (11.4) | 14.7 / **12.0** / 13.3 (10.1 / **7.9** / 8.2) | 14.3 / **11.9** / 12.7 (9.5 / 7.5 / **7.3**) |
| all four | 21.7 (18.1) | 16.7 (12.4) | 16.2 / **14.9** / 15.0 (11.6 / 10.9 / **10.4**) | 18.4 / **14.2** / **14.2** (14.0 / 10.2 / **9.5**) |

Gap editor minus the other, paired over the 18 objects, open-loop & closed-loop, cm (positive: the gap editor is worse):

| reality | pushes | minus clean editor | minus CMA-ES |
|---|---|---|---|
| same | 2 | +2.6 [1.7, 3.6] & +1.8 [0.8, 3.2] | -0.4 [-1.9, 1.3] & +0.1 [-1.7, 2.3] |
| | 5 | +3.2 [1.7, 4.8] & +0.9 [0.3, 1.4] | +2.9 [1.5, 4.5] & +0.8 [0.4, 1.3] |
| Part A's pusher | 2 | +1.4 [0.2, 2.7] & +0.3 [-0.9, 1.8] | -1.4 [-2.8, 0.1] & -1.9 [-3.2, -0.6] |
| | 5 | +0.7 [-0.5, 1.9] & -0.2 [-1.3, 1.4] | -1.7 [-3.3, 0.1] & -2.2 [-3.7, -0.5] |
| all four | 2 | 0.0 [-1.0, 1.2] & -0.5 [-2.0, 1.0] | -1.3 [-2.4, 0.0] & -1.3 [-2.5, 0.1] |
| | 5 | 0.0 [-1.3, 1.2] & -0.7 [-2.3, 1.0] | -4.3 [-6.7, -2.2] & -4.5 [-6.5, -2.3] |

The "same" CMA-ES & clean-editor rows repeat A17 exactly.

### What this shows

- **The gap editor pays everywhere for what it gains in some places.** Where reality is the simulator, its mass error triples & it falls behind CMA-ES with 5 pushes (+2.9 cm open-loop).
- **Some differences hardly matter, some ruin everything.** Soft contact & sticky turning barely move the clean editor (mass 5.3% to 6.8% & 15.1%). The pusher & the motor change how hard the box is really hit, which looks just like a different mass, so they take every method's mass hundreds of percent off. The gap editor cannot tell a weak motor from a heavy box either: it is less wrong on average because it has learned to doubt, not because it sees the difference.
- **Under a large difference, the four numbers are not what limits the task.** With Part A's pusher, planning with the exact true numbers lands 19.5 cm off, worse than defaults (15.0 cm), & every calibrated row sits at 12 to 15 cm. Calibration then helps only by finding numbers that make the wrong simulator behave like reality, & no method gets close.
- **Under a difference the editors still match or beat CMA-ES** with 6 worlds instead of 104 or 304: the gap editor lands closer closed-loop with Part A's pusher (1.9 & 2.2 cm) & with all four at 5 pushes (4.5 cm), & the clean editor's means are below CMA-ES's in every such row (not paired here).

### Limits

- Still simulated: the "reality" is MuJoCo with other settings, & the held-out differences are large (a pusher 5 times heavier & damped 5 times more, 70% of the force) to make any effect visible. How large real differences are is C13's question.
- One seed per editor. One way of randomizing (log-uniform, factor 2 to 3, a fifth unchanged); a narrower range or a smaller share might give up less where reality is the simulator.
- The time step & integrator were not varied.

### What this suggests next

1. **Calibrate the robot once, then each object.** The differences that ruin calibration belong to the robot (pusher, motor) & are the same for every object. Fit them once from a few objects of known weight, then use the clean editor in the corrected simulator. Testable in simulation: give reality hidden pusher & motor settings & see whether a robot calibration on known objects brings the clean editor back to its A17 accuracy.
2. **Leave contact softness & turning resistance to closed-loop execution** unless C13 finds real contact differences much larger than these.
3. Keep A17's clean editor as the default; do not use the gap editor.

## Calibrate the robot once, then each object (A19, 2026-12-21)

**Fitting the robot's pusher & motor once, from a few objects of known weight, takes away most of the damage A18 found, but gets A17's editor back to its accuracy only for Part A's pusher.** With 3 known objects, the clean editor's mass error under Part A's pusher drops from 529% to 26% (2 pushes), & in C6 it lands as close as A17 did (6.1 cm against A17's 7.8, paired -1.7 cm [-2.9, -0.6]). Under the weak motor its mass error drops from 236% to 18%, yet it does not land closer than without the robot calibration: the uncorrected editor's wrong mass had been making up for the weak motor. When reality is the simulator, the robot calibration costs a little (mass 7.4% to 15.8%, landing +1.8 cm), because the fit never quite finds the true settings.

### Setup

- **Simulator with the robot's settings:** `Simulator(reality=...)` gives every world it builds those settings, so planning & calibrating both happen in the corrected simulator. Left out, nothing changes (a test checks the output is byte-identical).
- **Robot calibration (`payoff/robot_cal.py`):** a kit of K = 1, 3 or 5 known boxes (sides 4 to 25 cm, 0.2 to 2 kg, mass & size known, friction 0.2 to 0.8 & center of mass as in C6, both hidden), each pushed 5 times in the hidden reality & recorded with C6's camera. CMA-ES with 4 restarts (IPOP) fits pusher mass, pusher damping & force gain, & each object's friction & center of mass alongside, to the recordings (`path_loss` over the kit). About 6,000, 12,000 & 18,000 simulated worlds; 1.3, 12 & 35 minutes per fit on one core. 10 kits per reality; the K-object kit is the first K objects of the 5.
- **Realities:** the simulator itself, Part A's pusher (0.5 kg, damping 5), the weak motor (70% of the force) & all four (those plus soft contact, sticky turning & the pyramidal cone, which the robot calibration does not fit).
- **Simulators compared:** uncorrected (A18's), robot-calibrated (K = 1, 3, 5; test object or draw n uses kit n mod 10), & an oracle with the true pusher mass, damping & force gain.
- **Scoring:** as A18. Simulated objects: 1,000 test objects, the clean editor (A17's `checkpoints/c6_editor_300k.pt`, 6 worlds) in every simulator & CMA-ES (104 / 304 worlds) on the first 100 in uncorrected, K = 3 & oracle. C6: 18 YCB objects x 30 draws, from defaults. Rules were written into `eval/run_robot_cal.py` before the full run; the main comparison is K = 3.

```
uv run python -m eval.run_robot_cal   # ~3 h on 23 processes: robot fits 84 min, simulated objects 12 min, C6 83 min
```

### How well the robot is recovered

Median over 10 kits of each fitted setting's error, % of the true value:

| reality | known objects | pusher mass | pusher damping | force gain |
|---|---|---|---|---|
| same as the simulator | 1 | 16 | 28 | 6 |
| | 3 | 11 | 25 | 4 |
| | 5 | 4 | 4 | 4 |
| Part A's pusher | 1 | 11 | 10 | 8 |
| | 3 | 6 | 13 | 6 |
| | 5 | 8 | 5 | 3 |
| weak motor | 1 | 33 | 35 | 5 |
| | 3 | 8 | 16 | 3 |
| | 5 | 6 | 24 | 5 |
| all four | 1 | 56 | 60 | 41 |
| | 3 | 35 | 42 | 23 |
| | 5 | 19 | 23 | 17 |

The force gain is found within 5 to 8% from one object (except under all four); the pusher's mass & damping need more objects & stay 5 to 25% off. No fit in the first three realities scores as well as the true settings do: the score is very rough near its minimum (a 0.2% change of the gain can move it several times over), & neither more budget nor a Levenberg-Marquardt polish, both tried on kit 0 before the run, got closer. Under "all four" every fit scores better than the true robot, because the fitted settings also soak up the contact & turning differences they cannot name (the gain comes out about 0.5 instead of 0.7). 10th & 90th percentiles are in `data/robot_cal.txt` (not committed).

### Simulated objects

Clean editor, mass median / mass, worst tenth above / friction median, % of the true value, 1,000 objects; CMA-ES on the first 100 in brackets (mass median only).

| reality | pushes | uncorrected | robot, K=1 | robot, K=3 | robot, K=5 | oracle |
|---|---|---|---|---|---|---|
| same | 2 | **7.4 / 38 / 5.7** (38.2) | 14.7 / 71 / 11.2 | 15.8 / 97 / 11.4 (47.7) | 12.2 / 70 / 7.3 | **7.4 / 38 / 5.7** (38.2) |
| | 5 | **5.3 / 31 / 4.0** (15.1) | 13.7 / 71 / 10.4 | 14.2 / 114 / 9.6 (28.6) | 10.4 / 76 / 5.4 | **5.3 / 31 / 4.0** (15.1) |
| Part A's pusher | 2 | 529 / 2790 / 38.7 (784) | 28.4 / 201 / 16.3 | 26.4 / 166 / 16.0 (61.1) | 24.9 / 167 / 15.2 | **23.6 / 175 / 14.1** (40.0) |
| | 5 | 643 / 3230 / 36.1 (796) | 29.8 / 215 / 15.3 | 26.5 / 219 / 16.0 (39.6) | 25.1 / 193 / 14.8 | **22.3 / 189 / 12.5** (20.4) |
| weak motor | 2 | 236 / 1422 / 13.9 (146) | 20.6 / 96 / 16.4 | 17.9 / 149 / 11.7 (53.1) | 16.0 / 92 / 11.7 | **9.2 / 47 / 7.3** (33.2) |
| | 5 | 253 / 1584 / 10.8 (212) | 19.5 / 110 / 14.0 | 16.5 / 155 / 9.4 (41.6) | 16.2 / 98 / 9.3 | **6.9 / 41 / 4.9** (19.5) |
| all four | 2 | 568 / 2770 / 47.6 (900) | 61.4 / 634 / 33.2 | 38.1 / 142 / 26.1 (64.9) | 34.1 / 148 / 24.6 | **33.4** / 228 / **22.8** (44.3) |
| | 5 | 635 / 3002 / 45.5 (925) | 65.0 / 676 / 34.5 | 39.0 / 198 / 27.9 (52.1) | 37.0 / 181 / 26.2 | 37.8 / 282 / **24.0** (42.2) |

The uncorrected rows repeat A18 exactly. Center of mass (% of the side) moves little: 2.7 to 12.4 throughout.

The clean editor's mean absolute mass error against A17's own (uncorrected, reality = simulator, same pushes), paired over the 1,000 objects, as exp(mean |log error|) - 1, % (positive: worse than A17):

| reality | pushes | uncorrected | robot, K=1 | robot, K=3 | robot, K=5 | oracle |
|---|---|---|---|---|---|---|
| same | 2 | 0 | +16.2 [13.8, 18.8] | +19.3 [16.3, 22.2] | +9.0 [7.4, 10.8] | 0 |
| | 5 | 0 | +20.0 [17.5, 22.9] | +24.1 [20.8, 27.5] | +12.3 [10.4, 14.3] | 0 |
| Part A's pusher | 2 | +452 [416, 492] | +40.2 [35.5, 45.2] | +44.7 [39.1, 50.2] | +37.7 [33.1, 42.8] | +34.4 [30.0, 39.2] |
| | 5 | +524 [483, 572] | +47.0 [41.9, 52.1] | +51.6 [45.4, 57.8] | +43.5 [38.6, 48.8] | +40.0 [35.3, 45.2] |
| weak motor | 2 | +235 [217, 255] | +24.2 [20.7, 27.7] | +22.2 [18.9, 25.5] | +18.9 [16.2, 21.7] | +2.7 [1.7, 3.8] |
| | 5 | +271 [251, 294] | +28.5 [24.9, 32.3] | +25.6 [22.3, 29.3] | +22.5 [19.7, 25.7] | +3.0 [2.1, 3.8] |
| all four | 2 | +470 [433, 511] | +109 [99, 120] | +62.5 [56.0, 69.3] | +47.6 [42.9, 52.9] | +50.3 [44.9, 56.1] |
| | 5 | +534 [494, 580] | +128 [117, 141] | +75.4 [68.0, 83.3] | +56.9 [51.5, 62.8] | +59.8 [53.7, 66.3] |

### C6

Open-loop mean landing error, cm, 18 YCB objects x 30 draws from defaults; closed-loop in brackets. "truth" plans with the true four numbers in that simulator. All rows (also K = 1 & 5, medians, success rates): `data/robot_cal.txt`.

| reality | simulator | truth | 2 pushes: CMA-ES / editor | 5 pushes: CMA-ES / editor |
|---|---|---|---|---|
| same | uncorrected = oracle | 1.1 (0.5) | 10.8 / **7.8** (4.2 / **2.5**) | 6.7 / **6.3** (2.1 / **2.1**) |
| | robot, K=3 | 6.9 (1.9) | 11.4 / 9.6 (4.6 / 3.1) | 7.1 / 7.5 (2.0 / 2.5) |
| Part A's pusher | uncorrected | 19.5 (14.0) | 14.7 / 12.0 (10.1 / 7.9) | 14.3 / 11.9 (9.5 / 7.5) |
| | robot, K=3 | 6.7 (4.3) | 8.3 / 6.1 (4.5 / 3.3) | 7.1 / 5.1 (4.2 / 2.8) |
| | oracle | 3.5 (3.5) | 7.9 / **5.3** (4.0 / **2.6**) | 5.8 / **4.9** (3.5 / **2.4**) |
| weak motor | uncorrected | 17.9 (10.0) | 12.1 / 10.0 (6.0 / 3.8) | 9.8 / 9.2 (3.9 / 3.7) |
| | robot, K=3 | 7.4 (2.0) | 10.3 / 9.8 (4.2 / 3.5) | 6.6 / 8.3 (2.0 / 3.0) |
| | oracle | 1.1 (0.5) | 10.2 / **8.5** (3.9 / **3.0**) | **5.6** / 7.2 (**1.8** / 2.4) |
| all four | uncorrected | 21.7 (18.1) | 16.2 / 14.9 (11.6 / 10.9) | 18.4 / 14.2 (14.0 / 10.2) |
| | robot, K=3 | 11.8 (8.3) | 14.5 / 12.8 (10.9 / 8.9) | 14.1 / 12.6 (10.5 / 9.1) |
| | oracle | 9.7 (7.2) | 12.5 / **10.1** (7.9 / **5.4**) | 11.8 / **9.4** (7.7 / **5.0**) |

Robot-calibrated (K = 3) minus uncorrected, same method & pushes, paired over the 18 objects, open-loop & closed-loop, cm (negative: the robot calibration helps):

| reality | pushes | CMA-ES | editor |
|---|---|---|---|
| same | 2 | +0.6 [-0.3, 1.5] & +0.4 [-0.3, 1.1] | +1.8 [1.1, 2.7] & +0.6 [0.3, 1.0] |
| | 5 | +0.5 [-0.4, 1.3] & -0.1 [-0.6, 0.3] | +1.2 [0.4, 2.1] & +0.5 [0.3, 0.7] |
| Part A's pusher | 2 | -6.4 [-8.0, -5.0] & -5.6 [-7.3, -3.8] | -5.9 [-6.8, -4.9] & -4.6 [-5.8, -3.2] |
| | 5 | -7.3 [-9.2, -5.4] & -5.3 [-7.1, -3.4] | -6.8 [-8.2, -5.6] & -4.6 [-6.2, -2.8] |
| weak motor | 2 | -1.8 [-3.0, -0.4] & -1.8 [-3.9, -0.3] | -0.2 [-1.0, 0.7] & -0.3 [-0.8, 0.2] |
| | 5 | -3.2 [-4.0, -2.4] & -1.9 [-2.6, -1.3] | -0.8 [-1.9, 0.3] & -0.7 [-1.5, -0.0] |
| all four | 2 | -1.7 [-3.0, -0.5] & -0.8 [-2.7, 1.4] | -2.1 [-3.9, -0.2] & -2.0 [-4.6, 0.8] |
| | 5 | -4.3 [-7.3, -1.6] & -3.5 [-6.6, -0.3] | -1.6 [-3.1, -0.1] & -1.2 [-3.7, 1.4] |

Robot-calibrated (K = 3) minus oracle, same comparison: +0.2 to +1.3 cm open-loop under the pusher & the motor (half the intervals include 0), +2.0 to +3.2 under all four.

The clean editor against A17's accuracy (uncorrected, reality = simulator, same pushes), paired, open-loop & closed-loop, cm (positive: worse than A17):

| reality | pushes | uncorrected | robot, K=1 | robot, K=3 | robot, K=5 | oracle |
|---|---|---|---|---|---|---|
| same | 2 | 0 | +0.5 [-0.2, 1.3] & +0.6 [0.3, 0.9] | +1.8 [1.1, 2.7] & +0.6 [0.3, 1.0] | +0.7 [0.1, 1.4] & +0.3 [-0.0, 0.7] | 0 |
| | 5 | 0 | +1.0 [0.2, 1.8] & +0.3 [-0.2, 0.6] | +1.2 [0.4, 2.1] & +0.5 [0.3, 0.7] | +1.0 [0.3, 1.6] & +0.2 [0.1, 0.4] | 0 |
| Part A's pusher | 2 | +4.2 [3.0, 5.3] & +5.4 [4.4, 6.2] | -1.8 [-3.1, -0.6] & +0.4 [-1.1, 1.9] | -1.7 [-2.9, -0.6] & +0.8 [-0.6, 2.3] | -2.5 [-4.2, -1.1] & +0.4 [-1.0, 1.9] | -2.5 [-4.0, -1.2] & +0.2 [-1.3, 1.7] |
| | 5 | +5.6 [3.9, 7.0] & +5.4 [4.1, 6.5] | -1.4 [-3.2, -0.1] & +0.5 [-1.4, 2.1] | -1.2 [-3.3, 0.4] & +0.8 [-1.3, 2.6] | -1.6 [-3.5, -0.1] & +0.4 [-1.5, 2.2] | -1.4 [-3.4, -0.1] & +0.3 [-1.5, 2.0] |
| weak motor | 2 | +2.3 [1.1, 3.7] & +1.3 [0.8, 2.0] | +1.8 [0.6, 3.3] & +1.1 [0.5, 1.9] | +2.1 [1.0, 3.4] & +1.0 [0.4, 1.7] | +0.7 [-0.4, 1.9] & +0.8 [0.1, 1.6] | +0.7 [-0.6, 2.3] & +0.5 [-0.0, 1.2] |
| | 5 | +2.9 [1.8, 4.2] & +1.6 [1.2, 2.1] | +2.1 [1.1, 3.2] & +1.0 [0.5, 1.6] | +2.1 [0.8, 3.2] & +0.9 [0.4, 1.5] | +1.3 [0.2, 2.6] & +1.0 [0.4, 1.7] | +0.9 [-0.4, 2.6] & +0.3 [-0.0, 0.8] |
| all four | 2 | +7.1 [5.3, 8.8] & +8.4 [7.0, 9.8] | +5.4 [3.3, 6.8] & +5.5 [3.5, 7.2] | +5.1 [2.7, 6.9] & +6.5 [3.8, 9.1] | +4.3 [2.4, 5.9] & +5.6 [3.1, 8.0] | +2.3 [0.4, 3.7] & +2.9 [1.0, 4.7] |
| | 5 | +7.9 [5.7, 9.6] & +8.2 [6.2, 9.9] | +6.4 [3.9, 8.2] & +5.8 [3.6, 7.6] | +6.3 [3.8, 8.3] & +7.0 [4.1, 9.7] | +5.2 [2.6, 7.1] & +5.8 [3.1, 8.4] | +3.1 [0.9, 4.4] & +3.0 [0.8, 4.9] |

### Verdict by the rules (K = 3, C6 open-loop)

- **Part A's pusher: back.** The editor lands as close as A17 did or closer (-1.7 [-2.9, -0.6] cm with 2 pushes, -1.2 [-3.3, 0.4] with 5), 5.9 & 6.8 cm closer than without the robot calibration. Landing closer than A17 is not the calibration being better: this reality is a different task, & the oracle lands closer too (-2.5 & -1.4 cm).
- **Weak motor: no.** Still worse than A17 (+2.1 [1.0, 3.4] & +2.1 [0.8, 3.2] cm) & not shown closer than without the robot calibration (-0.2 [-1.0, 0.7] & -0.8 [-1.9, 0.3]). CMA-ES, by contrast, gains 1.8 & 3.2 cm.
- **All four: partly.** Closer than uncorrected (-2.1 [-3.9, -0.2] & -1.6 [-3.1, -0.1]), still 5 to 6 cm worse than A17. Even the oracle stays 2.3 & 3.1 cm worse: what the robot calibration does not fit (contact, turning, cone) matters once the pusher & motor are right.
- **Mass (simulated objects): no, in every reality.** With K = 3 the editor's mass stays 19 to 75% worse than A17's, also where reality is the simulator.

### What this shows

- **The robot calibration removes the disaster.** The editor's mass errors of 236 to 643% become 16 to 39% with 3 or 5 objects of known weight (CMA-ES's: 40 to 65% with 3). The force gain comes out within 5 to 8% from a single object, except under all four.
- **Right numbers are not always better landings.** Under the weak motor the uncorrected editor believes the box is heavier (mass 65% off in C6), so the planner pushes harder & makes up for the weak motor: planning with the true numbers in that simulator lands 17.9 cm off, but the editor's wrong ones only 10.0. The robot calibration fixes the numbers (mass 8% off) but the landing barely moves, probably because what it leaves wrong about the robot (the pusher's damping 16% off & its mass 8%, kit medians) costs about as much as the compensation saved. The oracle gets there (8.5 cm, no difference from A17 shown).
- **The fit's leftover error costs about 1 to 2 cm.** Where reality is the simulator, the robot calibration finds settings a few % off, & "truth" planned in that simulator lands 6.9 cm off instead of 1.1; the editor loses 1.8 & 1.2 cm. The robot-calibrated rows trail the oracle by 0.2 to 1.3 cm under the pusher & the motor. More known objects help in the simulated-object test (K = 5 beats K = 3 & 1 almost everywhere) but little in C6.
- **A17's editor is not fully at home in a simulator with another pusher.** Even with the exact pusher (oracle), its mass error under Part A's pusher is 34 to 40% worse than A17's; under the weak motor, with the exact gain, only 3% worse. The editor learnt C6's 0.1 kg pusher; a heavier, damped one changes how a recording maps to mass. In C6 that does not cost landing (it lands within A17's accuracy there), but for mass it does.
- **CMA-ES benefits more steadily from the robot calibration than the editor does,** & under the weak motor with 5 pushes it lands closer than the editor in the corrected simulator (6.6 against 8.3 cm, not paired here).

### Limits

- Still simulated, with large held-out differences, as in A18. The kit's objects are boxes whose mass & size are known exactly; a real kit has scale & ruler errors.
- One seed per kit search & one editor. 10 kits per reality; the robot fit's spread across kits is large (10th to 90th percentile in `data/robot_cal.txt`), & each test object uses one kit, so these numbers average over kits rather than show a typical one.
- The robot search does not reach the true settings' score in any kit; a better search (a smoother score, or more pushes per object) may matter more than more objects.
- Only pusher mass, damping & force gain are fitted. Pusher friction, contact softness, turning resistance & the cone stay at C6's values.
- The test pushes for every object are still sized as if the pusher weighed 0.1 kg (`plan_pushes`); a robot that knew its own pusher would size them differently.

### What this suggests next

1. **Calibrate the robot first, always.** It is cheap (5 pushes per known object, done once) & turns 200 to 600% mass errors into 20 to 40%. Pair it with CMA-ES or the editor alike.
2. **Retrain the editor in the robot-calibrated simulator** (or on a range of pushers around the fitted one) so that its mass error under a different pusher drops toward A17's: the oracle rows show that is what is left once the robot is right.
3. **A smoother robot score** (more, gentler pushes per known object, or a loss on the push phase only) to get the fitted settings closer than 5 to 25%.

## Part B

### B7: learned mass estimator on ABO (2026-12-19)

**A photo plus the measured size predicts mass to within a factor of about 1.5 on objects unlike anything in training, & within about 1.35 when a near-copy of the object is in the training data.** The second number is the one the standard benchmark split gives, & it flatters the model: half of the benchmark objects have a colour or size variant of themselves in the training set. With those variants removed the model is still clearly better than the no-image baselines, but its stated uncertainty becomes too narrow.

("Within a factor of F" is ALDE, the mean absolute log error, turned back into a ratio: F = e^ALDE. ALDE 0.30 is a factor of 1.35, 0.43 is 1.53, 0.55 is 1.73.)

#### Setup

| | |
|---|---|
| Code | commit `26db8eb` |
| Data | ABO listings (CC BY 4.0, credit Amazon.com). 31,993 usable products from the B1 loader |
| Target | effective density = weight / bounding-box volume, predicted as a bell curve over ln(density); mass = density x measured volume |
| Train / validation | 28,320 / 3,160 non-benchmark products, split by a hash of the item id (seed 0, 10% validation). 13 products with no retrievable photo left out |
| Test | the ABO-500 benchmark (500 objects, never trained on). Headline: its 100 "test" ids, the split NeRF2Physics reports |
| Image encoder | SigLIP 2 base, patch 16, 224 px (`google/siglip2-base-patch16-224`, Apache 2.0), frozen; one 768-number embedding per product from its main catalog photo (256 px copy) |
| Head | MLP, 2 hidden layers of 256, Gaussian negative log-likelihood, early stopping on validation. One fixed setting, no sweep. Each row is the average of 3 training runs (seeds 0, 1, 2) |
| Hardware | MacBook Pro M1 Pro. Embedding on the Apple GPU (MPS), head training on one CPU thread |
| Time | photos: 26 min to fetch 27,750 files (243 MB), 8.7 min to embed 31,980 products (65 images/s). Results run: 7.6 min for all 6 networks x 3 seeds |
| Versions | Python 3.12, torch 2.16.0, transformers 5.27.1, pillow 13.0.0, numpy 2.5.5 |

```
uv run python -m physest.datasets.abo_download        # listings metadata, 87.5 MB
uv run python -m physest.estimator.embed              # photos & embeddings, cached under data/abo/
uv run python -m physest.estimator.run                # Table 1
uv run python -m physest.estimator.run --drop-lookalikes 0.9   # Table 2
uv run python -m physest.estimator.run --drop-lookalikes 0.8   # Table 2
```

Metrics are the four NeRF2Physics & PUGS report, taken from the definitions in NeRF2Physics' `evaluation.py`. p is predicted mass, t is true mass. **ADE** = mean |p - t| in kg (dominated by the heaviest objects). **ALDE** = mean |ln p - ln t|. **APE** = mean |p - t| / t (dominated by overestimates of light objects). **MnRE** = mean of min(p/t, t/p), where 1.0 is perfect & higher is better. Lower is better for the other three. ALDE & MnRE treat "twice too heavy" & "twice too light" alike, so they are the ones to read first. Our best guess for mass is the median of the predicted distribution.

#### Table 1: standard split (ABO-500 test, 100 objects)

| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |
|---|---|---|---|---|---|---|
| global median density | 227.83 | 1.397 | 13.79 | 0.382 | 58% | 90% |
| per-type median density | 193.75 | 1.087 | 12.65 | 0.521 | 67% | 90% |
| MLP: dims | 8.97 | 0.724 | 1.12 | 0.569 | 66% | 88% |
| MLP: dims + type | 9.66 | 0.543 | 0.81 | 0.648 | 66% | 91% |
| MLP: image only, no sizes (predicts mass directly) | 3.84 | 0.422 | 0.52 | 0.707 | 65% | 89% |
| MLP: image -> density (size used only for volume) | 24.93 | 0.597 | 1.70 | 0.661 | 64% | 89% |
| MLP: image + dims | 3.06 | 0.312 | 0.37 | 0.761 | 67% | 88% |
| **MLP: image + dims + type** | 3.21 | 0.297 | 0.34 | 0.767 | 68% | 90% |
| *NeRF2Physics (published)* | 8.73 | 0.771 | 1.06 | 0.552 | n/a | n/a |
| *Image2mass (published, same table)* | 12.50 | 1.792 | 0.98 | 0.341 | n/a | n/a |

The same methods on all 500 ABO-500 objects, the set PUGS reports on:

| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |
|---|---|---|---|---|---|---|
| per-type median density | 106.28 | 1.154 | 8.75 | 0.514 | 64% | 91% |
| MLP: dims + type | 9.19 | 0.672 | 0.79 | 0.626 | 64% | 91% |
| MLP: image only, no sizes | 4.10 | 0.369 | 0.39 | 0.732 | 69% | 92% |
| **MLP: image + dims + type** | 3.30 | 0.369 | 0.36 | 0.775 | 70% | 92% |
| *PUGS (published)* | 9.46 | 0.661 | 0.77 | 0.576 | n/a | n/a |
| *NeRF2Physics as re-run by PUGS (published)* | 12.72 | 0.736 | 1.04 | 0.564 | n/a | n/a |

Published rows: NeRF2Physics, arXiv 2404.04242, Table 1; PUGS, arXiv 2502.12231, Table I.

**What the comparison to prior work does & does not show.** It is context, not a like-for-like win, for three reasons:

1. *They are zero-shot; we train on ABO.* NeRF2Physics & PUGS never see an ABO weight. Our models learn from 28k other ABO listings written by the same sellers in the same style, including near-copies of the test objects (next section).
2. *They measure size themselves; we are handed it.* Their object size comes from a 3D reconstruction of about 30 rendered views. Ours (every row except "image only, no sizes") reads the seller-entered dimensions from the same listing the true weight comes from.
3. *Different images.* They use multi-view renders of the 3D model; we use one catalog photo.

What it does show: for products of the kind ABO contains, a small trained model on a catalog photo & listed size is a far stronger prior than the per-type median, & in the same range as or better than published zero-shot methods on their own metrics. That is the setting Part B is in when search finds no match.

#### Table 2: with look-alikes of the benchmark removed from training

ABO lists the same product in other colours, sizes & marketplaces under different item ids, often with the same photo & weight. Excluding the 500 benchmark ids does not exclude those. Measured on photo embeddings: 60 of the 500 benchmark objects share their exact main photo with a training product, & 243 (50 of the 100 test objects) have a training product with cosine similarity of 0.95 or more, typically with an identical or near-identical weight. A model can score well on those by remembering.

For a stricter test, every training & validation product whose photo is at least X similar to any benchmark object's photo was removed before training. ABO-500 test, 100 objects:

| method | training data | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band |
|---|---|---|---|---|---|---|---|
| per-type median density | all (28,320) | 193.75 | 1.087 | 12.65 | 0.521 | 67% | 90% |
| | similarity >= 0.9 removed (25,340) | 214.55 | 1.186 | 13.86 | 0.472 | 65% | 87% |
| | similarity >= 0.8 removed (19,998) | 299.99 | 1.394 | 17.73 | 0.407 | 58% | 80% |
| MLP: dims + type | all | 9.66 | 0.543 | 0.81 | 0.648 | 66% | 91% |
| | >= 0.9 removed | 7.53 | 0.622 | 0.72 | 0.616 | 61% | 92% |
| | >= 0.8 removed | 10.55 | 0.740 | 0.81 | 0.554 | 59% | 90% |
| MLP: image only, no sizes | all | 3.84 | 0.422 | 0.52 | 0.707 | 65% | 89% |
| | >= 0.9 removed | 6.68 | 0.597 | 0.64 | 0.614 | 48% | 77% |
| | >= 0.8 removed | 7.60 | 0.801 | 0.68 | 0.543 | 50% | 69% |
| **MLP: image + dims + type** | all | 3.21 | 0.297 | 0.34 | 0.767 | 68% | 90% |
| | >= 0.9 removed | 4.91 | 0.428 | 0.47 | 0.684 | 52% | 79% |
| | >= 0.8 removed | 6.82 | 0.548 | 0.56 | 0.621 | 41% | 67% |

On all 500 benchmark objects the full model's ALDE goes 0.369 -> 0.474 -> 0.610.

Reading it:

- **The honest number for a new, unfamiliar object is the 0.9 row, not the top row.** ALDE rises from 0.30 to 0.43 (a factor of 1.35 to 1.53). A household object Part B meets will not have a twin in ABO.
- **The 0.8 row is a stress test & is pessimistic.** It removes 29% of the training data, including whole product families the benchmark is drawn from, so the benchmark becomes unlike the training set.
- **The image is still worth having.** In every row the full model beats dims + type (0.43 vs 0.62 at 0.9; 0.55 vs 0.74 at 0.8).
- **The image-only model depends most on look-alikes.** It falls from 0.42 to 0.80, to about the level of the published zero-shot methods. Its strong showing in Table 1 is largely recognition of products it has seen.
- **Product type adds almost nothing once the image is there** (0.428 vs 0.436 at 0.9; the difference is within seed noise).

#### Is the uncertainty honest?

A well-calibrated model has the true mass inside its 68% band 68% of the time, & inside its 95% band 95% of the time.

- On the standard split it is close: 68% & 90% for the full model on the test split, 73% & 93% on validation.
- With look-alikes removed, the image models become **overconfident**: 52% & 79% at 0.9, 41% & 67% at 0.8. The model has learned how sure to be from data full of near-duplicates, & keeps that confidence on objects it has not seen the like of.
- The models without the image stay roughly calibrated (61% & 92% for dims + type at 0.9).

Until this is fixed, Part A should treat the mass std from the image model as too small for unfamiliar objects, by very roughly a factor of 1.5 (an estimate from the coverage numbers, not a fitted value).

#### What Part A receives

`physest.estimator.estimate.object_estimate` returns an `ObjectEstimate` covering all four parameters Part A corrects. For the test object with the median error (a chest of drawers, true weight 40.0 kg):

| parameter | value | source | how |
|---|---|---|---|
| mass | 32.7 ± 6.1 kg | `learned_estimator` | mean & std of the predicted lognormal (median 32.1 kg) |
| friction | 0.38 ± 0.076 | `material_table` | `physest.materials.friction_estimate("Wood")`, from the listing's material field |
| com_x | 0 ± 0.064 m | `default` | 14.4% of the 0.44 m length |
| com_y | 0 ± 0.120 m | `default` | 14.4% of the 0.83 m width |

Choices behind the defaults:

- **Center of mass:** no model & no data, so mean 0 (the geometric center) with std = 0.144 x the matching dimension. That is the std of a flat spread over ± a quarter of the object's size, which is exactly the range Part A's editor calibrates over. Length is taken as x & width as y.
- **Friction:** when the listing names exactly one material, the material table is asked for it; it returns a sourced value if it knows the material & its own labelled wide default (0.38 ± 0.22) if not. No material, or several, gives the wide default, because we can't tell which material touches the table. Only 36% of training rows have any material text, & many of those values ("Plastic", "Engineered Wood") are not in the table yet.
- **Mass** is reported as the lognormal's true mean & std, because the shared format stores a plain mean & std. For wide predictions the mean is noticeably above the median; the median is recorded in the note.

#### Caveats

- **Variant leakage** is the main one; see Table 2. It also affects our own validation split (variants of one product can fall on both sides), so validation numbers are optimistic & early stopping is tuned on partly-seen products.
- **Label noise.** Weights & dimensions are seller-entered. Round values are common (1.0 lb is the most frequent weight), item weight can't be told from packaged weight, & listed dimensions are sometimes the box or the unfolded product. Five of the 100 test objects fail basic sanity limits on their listed size; they are kept in the headline tables (a benchmark is scored on all of its objects) & they are why ADE & APE are so large for the median baselines & for "image -> density". On the 95 clean objects the full model scores ADE 2.84, ALDE 0.291.
- **Small test set.** 100 objects. Differences of a few hundredths in ALDE between neighbouring rows mean little; seed-to-seed spread of ALDE on the test split is 0.005 to 0.03.
- **Category skew.** ABO is Amazon's own brands: furniture, grocery, home goods. 235 of 493 product types have fewer than 10 examples. Nothing here says how the model does on tools, toys, electronics or anything else thin in ABO.
- **Catalog photos only.** Clean white-background product shots. Photos from a scan of a real room will look different, & the encoder was not tested on them.
- **Dimensions are trusted.** The model is given measured size, & mass scales with volume, so an error in the size passes straight into the mass.
- **Friction & center of mass are not learned.** ABO has no labels for either.
- **One encoder, one head setting, no sweep.** DINOv2 or a larger SigLIP may do better or worse; not tried.

#### What this suggests next

- Deduplicate product families before splitting (group by photo similarity or shared name), so validation & early stopping see genuinely new products. This should also repair most of the overconfidence.
- Re-check calibration on that split, & widen sigma after the fact if it is still too narrow.
- Test on objects outside ABO before trusting the numbers for real scenes.

### B15: estimator second version, part 1: family split, calibration, saved head (2026-12-19)

B7 found that copies of benchmark objects sit in the training data & that the model's uncertainty was too narrow for objects it had not seen the like of. This part fixes the split, checks the uncertainty again, & makes the model usable on one object at a time. The B7 tables above are kept as they were; nothing in them was re-run.

#### What changed

1. **Product families.** Before splitting, products are grouped into families (`physest/estimator/families.py`). Two products are in the same family if any of these holds, & links are followed transitively (A~B & B~C puts all three together):
   - they use the same main photo (same ABO image id);
   - their photo embeddings have cosine similarity of 0.95 or more;
   - their titles start with the same 6 words after lower-casing & dropping punctuation (ABO titles lead with brand & product line & end with colour or size).

   ABO has no field naming a product's variants or parent listing (checked), so the grouping has to be inferred. Placeholder photos are excluded from the two photo rules: 780 listings show a brand logo or an "Image Coming Soon" card instead of the product (one logo is the main photo of 569 products of 65 product types), & linking on those would weld unrelated products together. A photo counts as a placeholder when 10 or more products of 4 or more product types share it, or when it is 0.95-similar to one that does (20 distinct images in all).

   Result: **31,980 products fall into 12,260 families**; 7,817 are single products, the largest has 1,751 members, & 5,994 products sit in families of 50 or more. The largest families are loose mixtures (the 1,751 are sofas & chairs chained together by similar photos). That errs in the safe direction: merging too much can only make held-out data less like training data.
2. **Train / validation split by family** (10% of families to validation, by a hash of the family id): 28,872 training & 2,608 validation products, with no family on both sides. Early stopping & calibration now see products the model has no copy of.
3. **Three training sets, side by side**, each scored on the same ABO-500 objects:
   - *standard*: all 28,872 (comparable to B7 & to published numbers, but copies of benchmark objects are in training);
   - *families removed*: minus every family that contains any of the 500 benchmark objects (25,226 left);
   - *look-alikes 0.9*: minus every product whose photo is 0.9-similar to a benchmark object's, the stricter B7 test (25,746 left).

   The same removal is applied to validation.
4. **Calibration** (`physest/estimator/calibration.py`): one number that multiplies every sigma, fitted on the family-held-out validation set so that errors divided by sigma have spread 1. The best guess is not changed.

Reproduce (about 6 minutes on the M1 Pro, CPU, after B7's `embed` step):

```
uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator
```

#### Table 3: ABO-500 test split (100 objects), family-split training

Mean of 3 seeds. "As trained" & "calibrated" are the share of true masses inside the model's 68% / 95% bands before & after the sigma scale.

| method | training data | ADE (kg) | ALDE | APE | MnRE | as trained | sigma scale | calibrated |
|---|---|---|---|---|---|---|---|---|
| per-type median density | standard | 193.00 | 1.065 | 12.57 | 0.528 | 66% / 91% | 1.32 | 80% / 93% |
|  | families removed | 220.13 | 1.178 | 14.18 | 0.480 | 66% / 85% | 1.33 | 77% / 91% |
|  | look-alikes 0.9 | 213.84 | 1.166 | 13.78 | 0.482 | 64% / 86% | 1.31 | 77% / 93% |
| MLP: dims + type | standard | 9.53 | 0.557 | 0.80 | 0.636 | 68% / 95% | 1.19 | 78% / 96% |
|  | families removed | 8.23 | 0.644 | 0.68 | 0.601 | 67% / 93% | 1.12 | 74% / 95% |
|  | look-alikes 0.9 | 10.05 | 0.655 | 0.81 | 0.601 | 64% / 92% | 1.16 | 70% / 96% |
| MLP: image only, no sizes | standard | 4.86 | 0.482 | 0.53 | 0.672 | 73% / 91% | 1.08 | 76% / 93% |
|  | families removed | 5.32 | 0.548 | 0.58 | 0.634 | 61% / 90% | 1.10 | 66% / 92% |
|  | look-alikes 0.9 | 5.90 | 0.639 | 0.63 | 0.602 | 59% / 83% | 1.12 | 62% / 86% |
| MLP: image + dims | standard | 4.27 | 0.374 | 0.41 | 0.716 | 74% / 99% | 1.16 | 81% / 99% |
|  | families removed | 5.03 | 0.462 | 0.46 | 0.664 | 56% / 89% | 1.19 | 65% / 96% |
|  | look-alikes 0.9 | 5.81 | 0.485 | 0.50 | 0.655 | 60% / 90% | 1.14 | 65% / 93% |
| **MLP: image + dims + type** | standard | 4.73 | 0.357 | 0.41 | 0.729 | 78% / 98% | 1.17 | 83% / 99% |
|  | families removed | 4.66 | 0.437 | 0.46 | 0.678 | 67% / 93% | 1.16 | 74% / 96% |
|  | look-alikes 0.9 | 5.41 | 0.443 | 0.45 | 0.676 | 65% / 91% | 1.14 | 73% / 95% |

For reference, from B7's tables: NeRF2Physics reports ALDE 0.771 & MnRE 0.552 on this split; the B7 full model scored ALDE 0.297 (standard) & 0.428 (look-alikes 0.9, coverage 52% / 79%).

#### Table 4: all 500 ABO-500 objects

| method | training data | ADE (kg) | ALDE | APE | MnRE | as trained | sigma scale | calibrated |
|---|---|---|---|---|---|---|---|---|
| per-type median density | standard | 105.61 | 1.133 | 8.66 | 0.521 | 65% / 91% | 1.32 | 79% / 94% |
|  | families removed | 119.09 | 1.221 | 9.73 | 0.486 | 63% / 87% | 1.33 | 75% / 93% |
|  | look-alikes 0.9 | 116.20 | 1.218 | 9.47 | 0.486 | 62% / 87% | 1.31 | 73% / 94% |
| MLP: dims + type | standard | 9.07 | 0.683 | 0.86 | 0.622 | 68% / 94% | 1.19 | 76% / 96% |
|  | families removed | 9.29 | 0.777 | 0.76 | 0.582 | 64% / 90% | 1.12 | 70% / 93% |
|  | look-alikes 0.9 | 10.05 | 0.778 | 0.86 | 0.580 | 62% / 90% | 1.16 | 69% / 93% |
| MLP: image only, no sizes | standard | 4.98 | 0.427 | 0.43 | 0.696 | 78% / 96% | 1.08 | 80% / 97% |
|  | families removed | 5.92 | 0.492 | 0.52 | 0.662 | 67% / 92% | 1.10 | 70% / 95% |
|  | look-alikes 0.9 | 6.73 | 0.574 | 0.54 | 0.628 | 63% / 89% | 1.12 | 69% / 92% |
| MLP: image + dims | standard | 4.29 | 0.434 | 0.46 | 0.734 | 77% / 96% | 1.16 | 82% / 97% |
|  | families removed | 5.15 | 0.507 | 0.51 | 0.688 | 65% / 90% | 1.19 | 72% / 93% |
|  | look-alikes 0.9 | 5.83 | 0.533 | 0.54 | 0.677 | 67% / 91% | 1.14 | 72% / 93% |
| **MLP: image + dims + type** | standard | 4.52 | 0.431 | 0.45 | 0.738 | 79% / 96% | 1.17 | 84% / 98% |
|  | families removed | 5.16 | 0.498 | 0.50 | 0.694 | 69% / 92% | 1.16 | 74% / 94% |
|  | look-alikes 0.9 | 5.43 | 0.509 | 0.51 | 0.689 | 68% / 92% | 1.14 | 74% / 94% |

For reference: PUGS reports ALDE 0.661 & MnRE 0.576 on all 500 (see B7 for the caveat that their numbers come from a different pipeline with different inputs).

#### Family-held-out validation (our own data, products with no relative in training)

| method (standard training data) | objects | ALDE | MnRE | as trained | sigma scale | calibrated |
|---|---|---|---|---|---|---|
| per-type median density | 2,608 | 0.861 | 0.548 | 72% / 93% | 1.32 | 82% / 96% |
| MLP: dims + type | 2,608 | 0.646 | 0.613 | 67% / 91% | 1.19 | 75% / 95% |
| MLP: image only, no sizes | 2,608 | 0.600 | 0.626 | 69% / 93% | 1.08 | 73% / 95% |
| MLP: image + dims | 2,608 | 0.537 | 0.656 | 69% / 92% | 1.16 | 75% / 95% |
| MLP: image + dims + type | 2,608 | 0.553 | 0.649 | 69% / 92% | 1.17 | 76% / 94% |

#### What the numbers say

- **The honest accuracy on a product the model has no copy of is ALDE of about 0.44 to 0.55**, not B7's 0.30. The two removal protocols agree with each other (0.437 & 0.443 on the test split; 0.498 & 0.509 on all 500), & our own family-held-out validation says 0.55. B7's validation score of about 0.31 was inflated by variants on both sides of the split.
- **The model still beats the published baselines with every copy removed** (ALDE 0.44 against 0.771 on the test split, 0.50 against 0.661 on all 500), with the same caveat as B7: we are given measured dimensions, they are not.
- **The "standard" number got worse, 0.297 to 0.357, & that is expected.** The training data is nearly the same; what changed is that early stopping now watches unfamiliar products, so training stops before the model has finished memorising variants. Part of B7's 0.297 was memory.
- **Under the look-alike test the model is no better than B7** (0.443 against 0.428; seed-to-seed spread is about 0.03). The family split makes the evaluation honest; it does not make the model more accurate on new objects.
- **Sizes still matter most, type still adds little.** Image + dims beats image only at every protocol; adding type changes ALDE by 0.02 to 0.04, about the seed noise.

#### Is the uncertainty honest now?

Mostly, & much more than in B7.

- **As trained, on family-held-out validation**, the 68% band holds (66% to 69% for the image models) & the 95% band is slightly narrow (91% to 93%).
- **On the benchmark with look-alikes removed**, the full model as trained covers 65% / 91% on the test split & 68% / 92% on all 500. B7 had 52% / 79% on the same test. So the family split alone repaired most of the overconfidence, as B7 guessed it would.
- **After the single sigma scale** (about 1.15, so sigmas grow by 15%): 73% / 95% on the look-alike-removed test split, 74% / 94% on all 500, 76% / 94% on validation. The 95% band is now right; the 68% band is now a little too wide.
- **Why one number can't fix both bands:** the errors have heavier tails than a bell curve. Most errors are smaller than sigma suggests & a few are much larger. The scale that gives unit spread is pulled up by the few large ones (1.14 to 1.19); the scale that puts exactly 68% in the band would be 0.93 to 1.09. We use the first, because for Part A a band that is slightly too wide is the safer mistake.
- **Still not honest: image + dims & image only without type**, on the 100-object test split with look-alikes removed (60% / 90% & 59% / 83% as trained; 65% / 93% & 62% / 86% calibrated). On all 500 the same models are fine (72% / 93% & 69% / 92% calibrated), so some of this is the small test split, but the photo-only model's bands should be read as somewhat too narrow for unfamiliar objects.
- **Widening sigma with distance from the training data: checked, not added.** Splitting validation into quarters by distance to the nearest training photo, the error does rise in the farthest quarter (mean absolute log error 0.49, 0.48, 0.50, 0.62) but the model's own sigma already rises with it (0.68, 0.61, 0.63, 0.73), so the spread of error / sigma is nearly flat (1.08, 1.09, 1.07, 1.13). There is nothing substantial left for a distance term to correct.

This replaces B7's advice ("treat the mass std as too small by a factor of about 1.5"): the saved heads below already include their fitted scale.

#### Saved heads & predicting one object

`run_v2 --save` writes two heads into `checkpoints/physest_estimator/` (git-ignored, about 1 MB each: a torch state dict plus a JSON file with settings, normalisation numbers & the sigma scale). Both are trained on the standard set, seed 0:

| file | inputs | used when | validation ALDE | sigma scale (this seed) |
|---|---|---|---|---|
| `image_dims` | photo + measured size | size is known | 0.54 | 1.09 |
| `image_only` | photo | size is not known | 0.60 | 1.00 |

The shipped head leaves product type out: it adds about the seed noise, & a caller outside ABO has no ABO product type to give.

```python
from physest.estimator.predict import predict
est = predict(image_path, dimensions_m, product_type=None)   # -> ObjectEstimate
```

- `dimensions_m` is (length, width, height) in meters, or `None`. With sizes the estimate has mass, friction, com_x & com_y; without, mass & friction only (the center-of-mass default is a fraction of the size, & there is no size).
- `product_type` is accepted & currently ignored.
- Keyword extras: `item_id`, `label`, `material` (used for the friction lookup), `embedding` (skip the encoder), `checkpoint_dir`.
- First call loads the image encoder (about 5 s here); later calls reuse it.

From the command line:

```
uv run python -m physest.estimator.predict --image chair.jpg --dims 0.5 0.5 0.9 --material Wood
```

Example, the same chest of drawers as in B7 (true weight 40.0 kg, a test object; note the standard training set contains its look-alikes): with sizes, mass 39.1 ± 11.1 kg (median 37.6); photo only, 38.5 ± 16.3 kg (median 35.4).

#### Caveats added by this part

- **The family rule is a heuristic.** It over-merges (safe) & can still miss a variant whose title & photo both differ. The look-alike test is kept alongside it for that reason.
- **The saved heads are trained on the standard set**, so they have seen copies of benchmark objects. That is right for use (more data) but means they must not be re-scored on ABO-500 as if they were clean; use the tables above.
- **One seed is saved**, & its sigma scale differs from the 3-seed mean in the tables (1.09 & 1.00 against 1.16 & 1.08).
- **780 training listings have a logo or "coming soon" card instead of a photo.** They are still in the training data; the image model can learn nothing from them. Dropping them is a possible small improvement, not tried.
- Everything here is still ABO catalog photos with seller-entered weights. The first test on other data is the next part.

### B15, part 2: first test outside ABO, & material from the photo (2026-12-19)

#### First test outside ABO

**The saved heads do not carry over to measured objects photographed outside a catalog. Photo only is worse than guessing one fixed mass for everything; photo + size is about level with that guess.** Read every ABO number above with this in mind.

Two datasets with masses measured by their authors (see `docs/answer_keys.md`); neither states a licence, so they are used for scoring only & nothing from them is committed:

- **Physics 101**: 101 small objects (blocks, rings, toys of foam, wood, metal & so on), measured mass & volume, one small photo each on a plain table. Median mass 22 g.
- **VisPhysQuant**: 221 household objects weighed on a scale, filmed with a phone on desks & shelves. One frame per object was used. No size labels. Median mass 80 g.

Neither gives a bounding box. So both are scored with the photo-only head, & Physics 101 also with the photo + size head, feeding it a cube of the object's measured volume as its "box". That stand-in is kind to the model: a real bounding box is larger than the object.

The "constant guess" row answers the dataset's own median mass for every object. It needs the answers, so it is a yardstick, not a method: a model that can't beat it has learned nothing useful about that dataset. "Mean log error" is the average of ln(predicted / true): +0.69 means twice too heavy on average. "Correlation" is between predicted & true ln(mass): 1 means objects are put in the right order.

**Physics 101 (101 objects)**

| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band | mean log error | correlation |
|---|---|---|---|---|---|---|---|---|
| constant guess (needs the answers) | 0.029 | 1.128 | 5.74 | 0.444 | 69% | 96% | +0.25 | 0.00 |
| photo only | 0.236 | 2.519 | 96.51 | 0.175 | 14% | 42% | +2.45 | -0.04 |
| photo + size (cube of the measured volume) | 0.074 | 1.232 | 11.24 | 0.428 | 55% | 85% | +0.95 | 0.48 |

**VisPhysQuant (221 objects)**

| method | ADE (kg) | ALDE | APE | MnRE | in 68% band | in 95% band | mean log error | correlation |
|---|---|---|---|---|---|---|---|---|
| constant guess (needs the answers) | 0.162 | 1.205 | 3.49 | 0.409 | 67% | 94% | +0.18 | 0.00 |
| photo only | 0.571 | 1.835 | 41.68 | 0.335 | 52% | 77% | +1.67 | 0.14 |

How much worse than ABO, plainly:

- **Photo + size:** ALDE 1.23 on Physics 101 against 0.46 to 0.49 on unfamiliar ABO products (Table 3, families or look-alikes removed). A typical error of a factor of 3.4 instead of 1.6. It guesses 2.6 times too heavy on average. It does keep some sense of order (correlation 0.48), which comes mostly from being told the volume.
- **Photo only:** ALDE 2.52 & 1.84 against 0.55 to 0.64 on unfamiliar ABO products. It guesses 12 times too heavy on Physics 101 & 5 times too heavy on VisPhysQuant, & its ordering of objects is close to random (correlation -0.04 & 0.14).
- **The uncertainty is not honest here either:** 14% / 42% & 52% / 77% inside the 68% / 95% bands for photo only, 55% / 85% for photo + size. The calibration from part 1 holds for unfamiliar ABO products, not for a different kind of photo & object.

Likely reasons, none of them tested:

- **Mass range.** These objects mostly weigh a few grams to a few hundred grams. ABO is furniture, home goods & groceries; the photo-only head has learned "things in photos weigh kilograms".
- **The photos.** ABO photos are tight product shots on white. Here the object is a small part of a wider scene (a pen on a cabinet with a printer behind it), & nothing was cropped.
- **Materials & shapes.** Solid blocks of wood, metal & foam are not what ABO sells. Packaged products have a lot of air in their bounding boxes.

What this means for use: on a real scene, the learned estimator's mass should not be trusted without a measured size, & even with one it should be treated as a factor-of-3 guess until it is trained or tuned on something closer to real scenes. Cropping to the object, & checking whether a single shift fitted on a few measured objects removes most of the bias, are the cheap next things to try.

How the images were obtained (the brief's 2 GB allowance): both archives accept HTTP range requests. Physics 101's 101 photos are ordinary members of its 4.8 GB zip (7.7 MB transferred). VisPhysQuant's 14 GB zip holds one phone recording per object, each itself a zip of about 800 frames; fetching the first 3 MB of each recording & unpacking from that beginning gives a frame for all 221 objects (663 MB transferred). Total about 0.67 GB.

Reproduce (after `run_v2 --save`):

```
uv run python -m physest.estimator.external
```

#### Material from the photo

Friction comes from the material table, which needs a material name; only about a third of ABO listings give one & a scanned object gives none. `physest/estimator/material.py` tests whether a small head on the photo embedding can name the material.

- **Labels:** ABO's material text mapped with the material table's own `lookup`. Of 31,480 non-benchmark products, 4,150 (13%) have text that resolves to exactly one table material; 3,990 of those fall in the 24 materials with 30 or more examples. The most common texts that don't map are "metal", "polyester" & "plastic".
- **Test:** 5-fold cross-validation with whole families kept in one fold, so every product is predicted by a model that saw neither it nor its variants.

| | top-1 | top-3 |
|---|---|---|
| photo head | 63.5% | 86.8% |
| always the most common material(s) | 25.1% | 49.3% |

Averaged over materials with each counted equally, top-1 is 56.9%. Recall is uneven: cast iron 91%, stainless steel 83%, paper 81%, glass 78%, wood 73%; but polypropylene 7%, linen 9%, artificial leather 25%, brass 38%. The misses are what one would expect from a photo: one plastic for another, leather for artificial leather, pine for wood.

Effect on friction: the mean gap between the table's friction for the guessed material & for the true material is 0.043; always guessing wood gives 0.076, & so does using the table's wide default for everything.

**Good enough to feed `friction_estimate`? Not clearly, so it is not wired in.**

- A first guess that is wrong 36% of the time would hand Part A a narrow, sourced-looking friction value for the wrong material more than a third of the time.
- The labels cover 13% of listings, the ones with tidy single-material text. How it does on the other 87% is unknown.
- B9 part 1 (below) found that the material table itself does not beat the wide default on measured friction. Until that changes, choosing the table row better cannot help much.
- All of it is catalog photos; see the outside-ABO result above for how that travelled.

If it is used later, the top-3 result suggests the right form: not one material, but a friction estimate that mixes the top few materials by their predicted probability, which would also widen the std when the head is unsure.

Reproduce (about 1 minute):

```
uv run python -m physest.estimator.material
```

### B17, part 1: why the estimator fails on small everyday objects (diagnosis, 2026-12-19)

B15 found that the heads trained on ABO do badly on measured objects outside ABO. Before fixing anything, each suspected cause was tested on its own (`physest/estimator/diagnose.py`). Nothing in the estimator was changed in this part. The saved heads are the B15 ones.

Reproduce (about 1 minute, after `run_v2 --save` & `external`):

```
uv run python -m physest.estimator.diagnose
```

In all tables: ALDE is the mean absolute error in ln(mass) (0.69 = a factor of 2). "Mean log error" is the average of ln(predicted / true): +2.3 means ten times too heavy. "Correlation" is between predicted & true ln(mass): 0 means the model can't even put the objects in order. The yardstick to beat is "always answer the dataset's own median": ALDE 1.13 on Physics 101 & 1.21 on VisPhysQuant.

#### The short version

| suspected cause | verdict | evidence |
|---|---|---|
| a. Too few light products in ABO | **No** for Physics 101, **partly** for VisPhysQuant | ABO has 3,634 training products under 100 g & the head is only mildly off on them. A head trained on light products alone still fails on Physics 101 (ALDE 2.26) but improves VisPhysQuant from 1.84 to 1.17 |
| b. Uncropped scenes | **Partly** for VisPhysQuant, **no** for Physics 101 | A centre crop takes VisPhysQuant from 1.84 to 1.41 & the correlation from 0.14 to 0.38. Cropping makes Physics 101 slightly worse |
| c. The cube stand-in for size | **No**; the size input is not the problem, the density is | Photo -> density x measured volume scores the same as the current path (1.14 to 1.22 against 1.23). Neither beats "one fixed density for everything" (1.12). The head predicts roughly the same density for foam as for steel |
| d. No in-domain data | A little data helps **only for look-alikes** | Inside Physics 101, random folds give ALDE 0.44, but leaving a whole category out gives 1.25, no better than the yardstick. Across datasets almost nothing carries over |
| e. A simpler prior would do better | **No** | The 10 nearest ABO products do worse than the head everywhere |

The underlying reasons, as far as these tests show:

1. **A photo alone does not say how big the object is.** In ABO the kind of product gives the size away (a sofa, a phone case). A 2 cm wooden block & an 8 cm one look the same. On Physics 101 the photo-only head's guesses have no relation to the truth at all (correlation -0.04), with or without cropping.
2. **Given the size, what is left is density, & ABO teaches the wrong kind.** ABO's "density" is weight over bounding-box volume of packaged products (median 142 kg/m^3). The measured objects are solid pieces of material (median 651 kg/m^3, from 6 for foam to 7,800 for steel). The head has never had to tell materials apart by density.
3. **These photos are far from anything in the training data, & the model does not know it.** 90% to 99% of the uncropped outside photos are less similar to their nearest ABO training photo than the least similar 5% of ABO validation photos. Yet the stated uncertainty stays narrow (14% / 42% coverage on Physics 101 photo only).

#### a. Scale mismatch

ABO is not short of light products: of 28,872 training products, 3,634 (12.6%) are under 100 g & 10,875 (37.7%) under 500 g; the median is 0.91 kg. The measured sets are much lighter: 90% of Physics 101 & 54% of VisPhysQuant are under 100 g.

Photo-only head, by true mass:

| true mass | ABO validation: objects | ALDE | mean log error | Physics 101: objects | ALDE | mean log error | VisPhysQuant: objects | ALDE | mean log error |
|---|---|---|---|---|---|---|---|---|---|
| under 100 g | 398 | 0.98 | +0.87 | 91 | 2.67 | +2.65 | 120 | 2.65 | +2.61 |
| 100 g to 1 kg | 1,020 | 0.54 | +0.09 | 10 | 1.17 | +0.61 | 96 | 0.85 | +0.64 |
| 1 to 10 kg | 781 | 0.60 | -0.26 | 0 | | | 5 | 1.10 | -1.06 |
| over 10 kg | 409 | 0.46 | -0.34 | 0 | | | 0 | | |

(The photo + size head on ABO validation: +0.63, +0.04, -0.10, -0.21 across the same bins, ALDE 0.76 under 100 g.)

- **On ABO the head does pull light objects up & heavy ones down** (slope of predicted against true ln mass 0.82; 1 would be no pull). Some of that is unavoidable: grouping by the true answer makes any imperfect model look squeezed toward the middle. Grouped by what the model predicted instead, the errors are +0.27 for predictions under 100 g & within 0.04 elsewhere, so the real pull is small & only at the light end.
- **That pull is far too small to explain the outside failure.** A light ABO product is guessed 2.4 times too heavy (+0.87); a light Physics 101 or VisPhysQuant object 14 times too heavy (+2.6).
- **Direct test: a photo-only head trained only on the 15,143 ABO products under 1 kg.**

| | saved head (all products) ALDE | mean log error | correlation | light-products-only head ALDE | mean log error | correlation |
|---|---|---|---|---|---|---|
| Physics 101 | 2.52 | +2.45 | -0.04 | 2.26 | +2.21 | -0.02 |
| VisPhysQuant | 1.84 | +1.67 | 0.14 | 1.17 | +0.70 | 0.37 |

  Physics 101 barely moves: the heavy products are not what is wrong there. VisPhysQuant improves a lot, to about the yardstick (1.21). Note what that head is being given: the knowledge that everything is under 1 kg. In the real pipeline the measured size plays that role.

#### b. Framing

Neither dataset gives a bounding box, so the crops are simple: the middle 60% or 40% of the frame (the object is near the centre in both sets), & for Physics 101's plain tabletop an "object" crop (box around the pixels that differ from the background colour, padded to a square). See `physest/estimator/crops.py`.

| dataset, head | full frame | centre 60% | centre 40% | object crop |
|---|---|---|---|---|
| VisPhysQuant, photo only: ALDE (correlation) | 1.84 (0.14) | **1.41 (0.38)** | 1.51 (0.40) | n/a |
| Physics 101, photo only | 2.52 (-0.04) | 2.73 (0.00) | 3.04 (0.06) | 2.67 (-0.10) |
| Physics 101, photo + size (cube) | 1.23 (0.48) | 1.43 (0.50) | 1.50 (0.52) | 1.41 (0.44) |
| median similarity to the nearest ABO training photo: VisPhysQuant | 0.69 | 0.72 | 0.74 | |
| the same, Physics 101 | 0.66 | 0.70 | 0.71 | 0.70 |

- **VisPhysQuant (cluttered desks & shelves): cropping helps**, 1.84 to 1.41, still worse than the yardstick. With the clutter gone the head recognises more of the objects.
- **Physics 101 (plain tabletop): cropping makes it slightly worse.** There was no clutter to remove, & a tight crop makes every object fill the frame, which looks like a larger thing.
- For scale: ABO validation photos have a median similarity of 0.90 to their nearest training photo, & only 5% are below 0.78. Cropping moves the outside photos a little closer (0.66 to 0.70) but 76% to 96% are still beyond that 5% mark.

#### c. Size input (Physics 101, which has a measured volume)

The objects are tiny by ABO's standards: the cube with the same volume has a median side of 3.1 cm (0.8 to 13.6 cm); only 1.5% of ABO training products are that small. So the photo + size head is being asked about sizes it has almost never seen.

| method | ALDE | mean log error | correlation | in 68% / 95% band |
|---|---|---|---|---|
| photo + size head, cube as the box (full frame) | 1.23 | +0.95 | 0.48 | 55% / 85% |
| photo -> density head, x measured volume (full frame) | 1.22 | -0.33 | 0.58 | 55% / 80% |
| photo -> density head, x measured volume (object crop) | 1.14 | -0.31 | 0.60 | 67% / 82% |
| no photo: ABO's median density x measured volume | 1.74 | -1.18 | 0.49 | 40% / 83% |
| no photo: Physics 101's own median density x volume (needs the answers) | 1.12 | +0.34 | 0.49 | 74% / 93% |

- **The two ways of using the size score the same.** Predicting density from the photo & multiplying by the volume removes most of the bias (+0.95 to -0.33) but not the error. On ABO itself the photo + size head is the better one (validation ALDE 0.52 against 0.65), so there is no case for switching on these numbers alone.
- **With the volume known, all the remaining error is density, & the photo adds nothing to it yet.** One fixed density for every object (1.12) is as good as either head. The correlation of about 0.5 in every row comes from the volume, not the photo.
- **Why:** median density by category, in kg/m^3.

| category | true | photo + size head | photo -> density head |
|---|---|---|---|
| foam | 6 | 851 | 147 |
| cardboard | 70 | 745 | 284 |
| plastic ring | 154 | 500 | 134 |
| wooden block | 684 | 2,011 | 600 |
| plastic block | 863 | 1,882 | 307 |
| porcelain | 1,060 | 1,967 | 244 |
| metal coin | 5,833 | 12,946 | 403 |
| metal pole | 7,763 | 1,474 | 740 |

  The photo -> density head answers 130 to 740 for everything, the range of packaged goods, whether it is looking at foam or steel. The photo + size head is higher across the board (it has learned that small things are dense) but orders the materials no better.

#### d. What a little in-domain data buys

**These are cross-validated numbers from models that have seen the dataset they are tested on. They must never be quoted as "outside ABO" results.** Each object is predicted by a model fitted without it. Ways compared: one fitted shift on the ABO head; a fitted straight line on the ABO head; the ABO head fine-tuned (all weights, 60 small steps, settings fixed in advance); a new linear head (ridge regression) on the frozen embeddings. Full-frame photos; ALDE, with correlation in brackets.

| method | Physics 101 photo only, random folds | Physics 101 photo only, leave a category out | Physics 101 with volume, random folds | Physics 101 with volume, leave a category out | VisPhysQuant photo only, random folds |
|---|---|---|---|---|---|
| constant: median of the training folds | 1.16 | 1.20 | 1.13 | 1.19 | 1.21 |
| per-category median | 0.67 | n/a | 0.27 | n/a | n/a |
| ABO head as it is | 2.52 (-0.04) | 2.52 | 1.23 (0.48) | 1.23 | 1.84 (0.14) |
| ABO head + one fitted shift | 1.31 | 1.36 | 0.95 | 0.99 | 1.41 |
| ABO head + a fitted straight line | 1.21 | 1.32 | 0.90 | 0.96 | 1.21 |
| ABO head, fine-tuned | 0.54 (0.92) | 1.31 (0.03) | 0.45 (0.80) | 1.13 (0.37) | 0.83 (0.65) |
| new linear head (ridge) | 0.44 (0.92) | 1.25 (0.15) | 0.39 (0.94) | 1.31 (0.37) | 0.91 (0.60) |

- **Random folds look excellent & mean little for Physics 101.** Its 101 objects come in 15 series of near-identical items (ten wooden blocks, seven foam pieces). With random folds a model has seen an object's siblings; simply answering the series' median density gets ALDE 0.27 with volume. **Leave a whole series out & fine-tuning & the new head fall back to the yardstick** (1.1 to 1.3). The model has learned these objects, not how to weigh a new kind of object.
- **VisPhysQuant's objects are all different**, so its random-fold numbers are more believable: fine-tuning or a new linear head reaches 0.83 to 0.91 from about 100 to 180 training objects, clearly better than the yardstick (1.21). They share rooms & tabletops, so some scene memory may be in there. With the centre-60% crop the same table gives 0.77 & 0.89.
- **Fixing the average alone (the shift) recovers little**: photo only, the head has no ordering to keep, so a shifted head is just a constant. With the volume, a shift gets to 0.95 to 0.99, a modest gain over the yardstick that survives leaving a category out.
- **Fine-tuned heads are badly overconfident** (17% to 63% of truths inside the 68% band); ridge with a held-out error bar is honest on random folds (68% to 78%) & not when a category is left out (21% to 35%).

Trained on one dataset, tested on the other (photo only, full frame):

| method | fitted on Physics 101, tested on VisPhysQuant | fitted on VisPhysQuant, tested on Physics 101 |
|---|---|---|
| yardstick: the test set's own median | 1.21 | 1.13 |
| constant: the other dataset's median | 1.56 | 1.67 |
| ABO head as it is | 1.84 | 2.52 |
| ABO head + one fitted shift | 1.65 | 1.31 |
| ABO head, fine-tuned | **1.14** (0.43) | 1.62 (0.50) |
| new linear head (ridge) | 1.98 | 1.62 |

Almost nothing carries over. The one result that beats the yardstick, & only just, is the ABO head fine-tuned on Physics 101 & tested on VisPhysQuant (1.14 against 1.21). A hundred or two hundred objects of one kind are not enough to teach weighing in general.

#### e. Simpler priors

"Look up the 10 most similar ABO training photos & answer their median" (mass, or density x volume) is worse than the head in every case: Physics 101 photo only 3.02 against 2.52, with volume 1.71 against 1.23; VisPhysQuant 2.36 against 1.84 (2.01 against 1.41 cropped). The head is not the weak link; the training data is. A per-category median works very well inside Physics 101 (0.27 with volume) but that needs the category & measured examples of it, which is the material-table route, not a learned one.

#### What this supports for the fixes

- **Decline when far from the training data.** Similarity to the nearest ABO training photo separates these objects cleanly (90% to 99% beyond ABO's 5% mark). Below a threshold the estimator should hand back a wide, clearly labelled prior instead of a confident number. This is the fix with the strongest evidence.
- **Never use the photo-only head for small tabletop objects.** Without a size it has no ordering at all. The pipeline has dimensions from the scan; require them.
- **Make the fallback a density prior x measured volume**, with a spread as wide as real materials (the Physics 101 yardstick, a single density with honest spread, already covers 74% / 93%).
- **Crop to the object when the scene is cluttered** (helps VisPhysQuant; needs a mask or box from the scan, since a centre guess is crude).
- **Not supported:** re-balancing training across mass (ABO already has thousands of light products; the direct test did nothing for Physics 101), switching to a nearest-neighbour lookup, or switching to photo -> density on its own.
- **What would actually fix accuracy** is training data of solid everyday objects with measured mass & size, or routing through material (recognise the material, look up its density, multiply by volume). Neither exists in the repo yet; finding candidate datasets is part of the next step.

#### Caveats

- Small sets: 101 & 221 objects, & Physics 101 is 15 series. Differences under about 0.15 ALDE between rows should not be read into.
- One frame per VisPhysQuant object (the first of each recording), crude crops, one seed for every head trained here.
- Physics 101's "size" is a cube of its measured volume; a real bounding box is larger than the object, which ABO's densities assume. Part of the density gap is that difference in definition, not only the materials.
- The fine-tuning & ridge settings were fixed in advance, not tuned; better settings might do somewhat better on random folds. That would not change the leave-a-category-out result.

### B17, part 2: fixes the diagnosis supports (2026-12-19)

The diagnosis says the ABO-trained heads cannot be made accurate on small everyday objects without different training data. What can be fixed now is the confident wrong answer. So this part makes the estimator notice when it is out of its depth & say so; it does not make it more accurate outside ABO, & the tables below show that plainly.

#### What changed

1. **A familiarity check** (`physest/estimator/familiarity.py`), applied inside `predict`. The photo's embedding is compared with all 28,872 training photos & the highest cosine similarity is kept.
   - At or above 0.782 (95% of family-held-out ABO validation photos): the head's answer is returned unchanged.
   - At or below 0.706 (the lowest 1% of ABO validation photos): the head **declines**. The mass is a wide prior, with source `default` & a note that says why.
   - In between: a blend of the two, with weight rising in a straight line. The blend is "the head with probability w, the prior otherwise", so its spread also grows when the two disagree.
2. **The wide prior.**
   - With a size: a density anywhere from 7 kg/m^3 (the 2.5th percentile of ABO's weight / bounding-box volume, i.e. very light packaged goods) to 8,940 kg/m^3 (the densest entry in the material table, copper), times the measured volume. Median 253 kg/m^3; one standard deviation is a factor of 6.2. Neither end comes from the datasets we test on.
   - Without a size: an **assumed** range for something that sits on a table, 1 g to 20 kg (median 141 g; one standard deviation is a factor of 12.5). This is a statement about what the estimator is used for, not a measurement; it is one constant (`TABLETOP_MASS_RANGE_KG`) & should change if the use does. ABO's own masses were tried first as this prior & made things worse (Physics 101 photo-only ALDE 3.67): ABO is mostly kilograms, & the photos that get declined are exactly the ones that are not like ABO.
3. **`predict` takes an optional `box`** (left, top, right, bottom in pixels) to crop to the object before encoding, since cropping helped in cluttered scenes. Nothing crops automatically: a centre guess is too crude to apply blindly, & the scan can supply a real box.
4. **`run_v2 --drop-placeholders`** leaves the 774 training & validation listings with a logo or "coming soon" photo out. Tested, no measurable effect (below), so it is off by default & the saved heads are the same as in B15.

Not done, because the diagnosis does not support them: re-balancing training across mass, switching to photo -> density, a nearest-neighbour lookup, clamping the size input to ABO's range (tried: Physics 101 ALDE 1.23 to 1.21, nothing), crop augmentation in training (no evidence either way; needs boxes to test properly).

Reproduce:

```
uv run python -m physest.estimator.run_v2 --save checkpoints/physest_estimator   # heads + familiarity file; ABO table
uv run python -m physest.estimator.external                                      # outside-ABO tables
```

#### Outside ABO, before & after

"Before" is the heads' raw output (B15's numbers). "After" is what `predict` now returns. The yardstick (always the dataset's own median mass, which needs the answers) is ALDE 1.13 on Physics 101 & 1.21 on VisPhysQuant.

| dataset & input | | ALDE | mean log error | in 68% / 95% band | declined / widened |
|---|---|---|---|---|---|
| Physics 101, photo + size (cube of measured volume), full photo | before | 1.23 | +0.95 | 55% / 85% | |
| | after | 1.37 | -0.49 | 80% / 93% | 78% / 21% |
| Physics 101, photo + size, cropped to the object | before | 1.41 | +1.17 | 47% / 82% | |
| | after | 1.20 | -0.12 | 81% / 93% | 54% / 42% |
| Physics 101, photo only, full photo | before | 2.52 | +2.45 | 14% / 42% | |
| | after | 2.17 | +2.14 | 64% / 93% | 78% / 21% |
| VisPhysQuant, photo only, full photo | before | 1.84 | +1.67 | 52% / 77% | |
| | after | 1.36 | +0.90 | 79% / 97% | 57% / 33% |
| VisPhysQuant, photo only, centre 60% | before | 1.41 | +1.20 | 57% / 82% | |
| | after | 1.30 | +0.84 | 80% / 95% | 42% / 43% |

- **The uncertainty is now roughly honest outside ABO**: 64% to 81% of true masses inside the 68% band & 93% to 97% inside the 95% band, against 14% to 57% & 42% to 85% before. With a size the bands are a little too wide, which is the safe side.
- **Accuracy is not fixed.** With a size, ALDE stays at 1.2 to 1.4, about the yardstick. That is what "I don't know, here is the range of everyday densities" scores, & it is the honest ceiling until there is better training data.
- **Photo only improves on paper (2.52 to 2.17, 1.84 to 1.36) only because the assumed 1 g to 20 kg range sits closer to these objects than ABO's kilograms did.** That gain is the assumption's, not the model's. On Physics 101 it is still 8 times too heavy on average; the difference is that the estimate now says so with a spread of a factor of 12.
- **96% to 99% of Physics 101 & 85% to 90% of VisPhysQuant photos are caught** (declined or widened). The rest look enough like ABO products to pass.
- VisPhysQuant has no sizes, so the with-size path could not be tested on cluttered real scenes.

#### ABO, before & after (nothing should regress)

The same saved heads (trained on the standard set, seed 0), without & with the check:

| head | objects | widened or declined | ALDE without | in 68% / 95% band | ALDE with | in 68% / 95% band |
|---|---|---|---|---|---|---|
| photo + size, family-held-out validation | 2,608 | 5.0% (1.1% declined) | 0.524 | 75% / 95% | 0.528 | 75% / 95% |
| photo + size, ABO-500 test | 100 | 7.0% (1.0%) | 0.394 | 81% / 99% | 0.453 | 81% / 100% |
| photo + size, all ABO-500 | 500 | 4.0% (1.2%) | 0.439 | 81% / 97% | 0.464 | 82% / 97% |
| photo only, family-held-out validation | 2,608 | 5.0% (1.1%) | 0.612 | 71% / 95% | 0.620 | 71% / 95% |
| photo only, ABO-500 test | 100 | 7.0% (1.0%) | 0.524 | 72% / 90% | 0.565 | 73% / 95% |
| photo only, all ABO-500 | 500 | 4.0% (1.2%) | 0.452 | 76% / 95% | 0.498 | 77% / 97% |

- **On validation the check costs almost nothing** (0.524 to 0.528): by construction it touches the 5% of photos least like the training set. Those are also where the head was worst: the 23 validation photos below 0.70 similarity had ALDE 1.02 & only 39% inside the 68% band before the check.
- **On the 100-object ABO-500 test split it costs 0.06 ALDE** (0.394 to 0.453), from 7 objects, & most of that from the one that is declined outright. With 100 objects a single declined product moves the average this much. This is a real, small regression on the benchmark number, accepted in exchange for not being confidently wrong elsewhere. The B15 tables (heads without the check) remain the numbers to compare with published work.
- **The photo-only head pays more on ABO** (all 500: 0.452 to 0.498), because the no-size prior assumes a tabletop object & the few ABO products it declines are mostly furniture. That is the price of the tabletop assumption; with a size there is no such assumption.
- (These "without" numbers are one seed of the saved heads, so they differ slightly from B15's 3-seed means.)

**Dropping the 774 placeholder-photo listings** (3 seeds, ABO-500 test split, ALDE without / with them dropped): image + dims 0.374 / 0.401 standard, 0.462 / 0.440 families removed; image + dims + type 0.357 / 0.379 & 0.437 / 0.443. All 500: 0.434 / 0.458, 0.507 / 0.498, 0.431 / 0.443, 0.498 / 0.488. Up in some rows, down in others, all within the seed-to-seed spread of about 0.03. No measurable effect; left off.

#### What `predict` returns now

Same signature as before, one new keyword:

```python
predict(image_path, dimensions_m, product_type=None, *, checkpoint_dir=..., item_id=None,
        label="", material=None, embedding=None, box=None) -> ObjectEstimate
```

`est.params["mass"].source` is `learned_estimator` when the head was used (the note says "widened" if it was blended) & `default` when it declined. The checkpoint folder now also needs `familiarity.npz` & `.json` (45 MB, git-ignored), written by `run_v2 --save`; `predict` refuses to run without them rather than skip the check.

One thing for Part A to know: the shared format stores a plain mean & std. For a declined estimate the spread is so wide that the mean of the lognormal sits far above its median (5 times above with a size, 24 times without). The median is in the note. A consumer that treats mean +- std as a bell curve will read these badly; reading the note's median & treating the spread as a factor would be better. This is a limit of the format, not new, but it now matters more.

#### Candidate training data for small everyday objects (not downloaded, not used)

Checked from primary sources (dataset pages, papers, licence files) on 2026-12-19. No form-free dataset of household objects with scale-weighed masses beyond a few dozen objects was found. What exists at scale is seller-listed weights.

| dataset | objects with mass | how mass was obtained | size | images | licence | access & size |
|---|---|---|---|---|---|---|
| Amazon Reviews 2023 item metadata (McAuley Lab) | 48 million items; weight & dimensions as free text in `details` (35 of the first 40 Appliances records had a weight) | seller-listed; sometimes package weight | product or package dimensions, text | links to Amazon's image server only, mostly catalog shots | none stated ("Copyright 2024, McAuley Lab") | direct HTTP, range requests; per category 66 MB (Appliances) to 3 GB (Home & Kitchen); Office Products 0.5 GB, Toys 0.7 GB, Tools 1.2 GB |
| Amazon Bin Image Dataset | over 500,000 bin photos with per-item weight & dimensions | Amazon's fulfilment records; item or packaged not confirmed | length, width, height | real photos of warehouse bins, often several items per photo | CC BY-NC-SA 3.0 US (non-commercial, share-alike) | public S3 bucket, one file per image & per record, no account |
| YCB Object & Model Set | about 75 objects, masses in the paper's table | not stated; presumably weighed by the authors | dimensions, metric meshes | 600 turntable photos per object | CC BY 4.0 | per-object archives over HTTP |
| Australian Supermarket Object Set | 50 packaged groceries, 13 g to 1.5 kg | not described | dimensions, meshes | photos not confirmed released; would need rendering | CC BY 4.0 | 8 zips, 7.8 GB |
| image2mass household test set | 56 objects, 423 photos | weighed on a scale by the authors | measured dimensions | on a white sheet | none stated | sheet & repository, no form |
| Open Food Facts / Open Products Facts | hundreds of thousands (52,169 in Products Facts) | net quantity printed on the label, crowd-entered; excludes packaging | none | users' phone photos of packages | ODbL (database), CC BY-SA (images) | direct HTTP; 7 MB to 1.6 GB |

Rejected, with reasons: the 150,000-product image2mass training set & Stanford's EMMa (both behind a form); Google Scanned Objects (mass mostly estimated at a default density); PhysObjects (only "which is heavier" judgements); PhysX-3D (properties generated by a language model); BigBIRD, HOPE, MetaGraspNet, OmniObject3D, ObjectFolder Real (no mass).

Reading of this, as a recommendation only:

- **Most useful for training: Amazon Reviews 2023, restricted to small-object categories (Office Products, Toys & Games, Tools, Kitchen).** It is the same kind of label as ABO (seller-listed, with dimensions) but covers the light everyday things ABO is thin on. Risks: no licence is stated, so it should be treated as research-only until someone checks; the photos must be fetched one by one from Amazon's image server; & they are catalog shots again, so it addresses the density & mass-range gap but not the real-scene gap.
- **Most useful for real-scene photos: the Amazon Bin Image Dataset**, filtered to bins holding one item. Its licence forbids commercial use.
- **Best as extra evaluation, not training: YCB (about 75 objects) & the image2mass household set (56)**: weighed or tabulated masses with sizes, the object kinds the owner cares about, but far too few to train on. They would give a third & fourth test set with real sizes, which VisPhysQuant lacks.
- Each of the first two would need more than the 2 GB allowance for images at useful scale; nothing was downloaded.

#### Caveats

- The thresholds (lowest 1% & 5% of ABO validation similarity) are a choice, not a fit. They were set from ABO alone; the outside sets were only used to see what they catch.
- The density prior's ends & the tabletop mass range are judgement calls, stated above. Different sensible choices would move the "after" ALDE by a few tenths & leave the coverage roughly honest.
- Physics 101's size is its measured volume, not a bounding box, so the with-size result is somewhat kind to the model; VisPhysQuant has no size at all. There is still no test of the with-size path on real, cluttered scenes with real bounding boxes.
- Similarity to the training photos catches "this photo is unlike ABO". It cannot catch an object that looks like an ABO product but is not one (a foam prop shaped like a brick).

### B20, part 1: what the image2mass dataset is (2026-12-19)

**Question.** B17 found that the estimator fails outside the ABO catalogue because it cannot tell a dense object from a light one, & that ABO's products are mostly light for their box (median 142 kg/m3). The owner obtained the image2mass Amazon dataset (Standley et al., CoRL 2017) through its request form. Before training on it: what is in it, & is it a different kind of data from ABO?

**Terms.** The dataset is for "non-commercial research and educational purposes" only. No image2mass data, photo, embedding or trained weight is committed or uploaded; **any head trained on it carries the same non-commercial restriction.** Details & the safe way the files are read: `docs/image2mass.md`.

**Method.** `uv run python -m physest.datasets.image2mass --zip <archive> --compare <photo folders>` reads every record straight from the zip through a restricted reader (the records are pickles from outside, so plain unpickling is never used), converts pounds & inches to SI, applies the same sanity limits as the ABO loader, & prints the statistics below. Effective density = weight / bounding-box volume, as for ABO.

**Counts.** 149,914 records read, 149,914 kept (0 dropped by our limits, 0 refused by the safe reader): 141,950 train, 6,529 validation, 1,435 test. The paper's hand-cleaned test set is 924 items, so the test folder holds 511 more than they scored on.

**Mass per band, next to ABO** (ABO = the 31,493 clean products of B1):

| Band | image2mass | share | median density | ABO | share | median density |
|---|---|---|---|---|---|---|
| under 10 g | 2,111 | 1.4% | 101 | 656 | 2.1% | 32 |
| 10 to 100 g | 22,494 | 15.0% | 280 | 3,376 | 10.7% | 181 |
| 100 g to 1 kg | 84,429 | 56.3% | 239 | 12,536 | 39.8% | 228 |
| 1 to 10 kg | 40,880 | 27.3% | 189 | 8,970 | 28.5% | 140 |
| over 10 kg | 0 | 0% | n/a | 5,955 | 18.9% | 46 |

image2mass is a tabletop-object dataset: 4.5 g to 6.35 kg, median 408 g, nothing over 6.35 kg (a hard cut-off at 14 lb; sizes are cut at 30 inches). It has 24,605 products under 100 g against ABO's 4,032.

**Effective density (kg/m3 of bounding box).**

| Set | What it is | 2.5% | 25% | median | 75% | 97.5% |
|---|---|---|---|---|---|---|
| ABO | catalogue listings, includes furniture | 7 | 47 | 143 | 354 | 2,208 |
| image2mass | filtered listings | 26 | 107 | 225 | 472 | 1,640 |
| image2mass household set (56) | weighed by the authors, bare | n/a | 106 | 347 | 575 | n/a |
| HILO (253; from the dataset survey, not re-derived here) | bare household objects | | | 216 | | |

Physics 101's 651 kg/m3 is mass over the object's true volume, not its box, so it is not comparable with this column; HILO shows the gap (656 over mesh volume, 216 over its box).

- image2mass's median is 1.6 times ABO's, & its spread is narrower (standard deviation of ln density 1.06 against 1.45). Its densities are cut at exactly 10 & 2,500 kg/m3, so the lightest & densest listings were removed by the authors; solid steel or lead objects (over 2,500 per box volume) are absent by construction.
- 16.1% of image2mass is above 651 kg/m3 & 7.7% above 1,000, against 12.3% above 651 for ABO. So dense objects are a little more common, not a lot.
- **Item weight or shipping weight, bare or boxed?** The paper says only "listed weights and dimensions" & the field is named `weight`; neither says which Amazon field it was. What can be said: listings whose photo shows the box were filtered out; the median density (225) sits next to bare household objects measured over their boxes (HILO 216, the authors' own weighed set 347) rather than next to ABO (143); & 60% of weights are round multiples of 0.05 lb, so they are seller-entered listing values, not scale readings. That is consistent with mostly bare-item weights, & does not prove it.

**Categories.** There is no category field. The file name carries the search phrase that found the product (78% of records: a noun plus an adjective, 16,637 distinct nouns, at most 93 products each: suitcase, coffee mug, soap dispenser, pillbox, figurine, wall clock, wiper motor ...) or an Amazon category path (22%: Tools & Home Improvement 8,149; Electronics 8,066; Sports & Outdoors 4,385; Toys & Games 3,319; Health & Personal Care 3,217; Beauty 2,452; Baby 2,099; Office Products 1,529). The mix is far wider than ABO's furniture, phone cases & home goods: car parts, tools, kitchenware, toys, cosmetics. The phrase is a search query, not a label: it is often wrong about what the product is.

**Photos.** WebP, 512 x 512, RGB, white background in all 2,000 sampled; one photo per product; no two records share a photo.

**Thickness mask.** A 32 x 32 map of how thick the object is at each pixel, **predicted by the authors' own network** (trained on ShapeNet renders), not measured. Not useful to us: it is another model's guess, would not exist for a new photo, & its mean has no relation to listed density (correlation -0.06 in log space).

**Overlap, by exact photo bytes.** 0 of ABO's 27,750 downloaded photos, 0 of Physics 101's 101, 0 of VisPhysQuant's 221. This only rules out identical files (image2mass re-encoded everything to WebP, so identical files were unlikely anyway); look-alike products are checked with embeddings in part 2. The records carry no ASIN or title, so overlap with ABO cannot be checked by product id.

**The 56-object household test set** is not in the archive. It is public in the authors' GitHub repository (photos) & a Google Sheet (weights & sizes): 12 g to 1.2 kg, median 167 g.

**What this means for part 2.** image2mass is the right *kind* of data (small, bare-looking, varied tabletop objects, five times ABO's size) & its density distribution is shifted toward real objects. But its density range was clipped to 10 to 2,500, the weights are still listing values, & the labels are still "weight over a box of unknown orientation". Whether a head trained on it learns to tell foam from steel is an experiment, not something these statistics settle.

**Not checked.** Which 924 of the 1,435 test records the paper used. Whether weights include packaging (not determinable from the data). Near-duplicate overlap (part 2). Label noise rate: the paper itself shows a "nine-inch alarm clock" listed at 0.07 lb.

### B20, part 2: does training on image2mass fix the estimator outside ABO? (2026-12-20)

**Question.** B17: outside the ABO catalogue the estimator could not tell dense objects from light ones, & was no better than guessing one mass for everything. Does adding image2mass's 150,000 small-object listings to the training data fix that? What is the honest error for an unfamiliar tabletop object now?

**Short answer: partly.** With a measured size, the new heads are clearly better on every outside test & now beat the fixed-density yardstick everywhere (typical error about 1.5–1.8x on ordinary household objects, about 2.4x on Physics 101). Without a size they are better but still at about the level of a constant guess on phone photos. The density problem itself is **not** fixed: the new heads are better centred, but still give foam & steel nearly the same density.

**Licence.** The two new bundles are trained on image2mass, which is for non-commercial research only. They are in git-ignored checkpoint folders, are not committed or uploaded, & **carry the non-commercial restriction** (it is also written into each saved head's info). The default bundle that `predict.py` loads is unchanged (ABO only).

**Setup.** `uv run python -m physest.estimator.embed_image2mass --zip <archive>` (149,914 photos through the frozen SigLIP 2 encoder, 41 minutes on the laptop GPU, read from the zip in memory), then `uv run python -m physest.estimator.run_image2mass`. Three bundles (a bundle = a head given the size + a head not given it + the familiarity check built from that bundle's own training photos):

| Bundle | Training data | Validation ALDE, with size / photo only | Familiarity thresholds (decline / full trust) |
|---|---|---|---|
| ABO (B15/B17) | 28,872 ABO products | 0.524 / (see B15) | 0.706 / 0.782 |
| image2mass | 128,958 image2mass products | 0.409 / 0.557 | 0.683 / 0.749 |
| ABO + image2mass | both | 0.430 / 0.549 | 0.685 / 0.754 |

Same head, same settings as B15's "image + dims" & "image only", one seed (differences of about 0.02 ALDE are noise). image2mass was split into families by photo similarity (>= 0.95; 120,612 families for 143,149 products) so validation products have no near-copy in training. Before training, every image2mass photo with similarity >= 0.9 to any test photo was removed: 5,330 photos (5,129 of them look-alikes of image2mass's own test folder, 200 of the household set, 9 of VisPhysQuant & Physics 101, none of HILO).

**Look-alikes found with embeddings** (PR 1 could only check exact copies): 87 of 31,480 ABO products have an image2mass photo at >= 0.95 & 2,189 at >= 0.9; of the ABO-500 test split's 100 objects, 1 & 12. So the two Amazon sets overlap by a few percent at most. For ABO-500 nothing was removed (B15's "standard" protocol, kept so the numbers compare).

**Test sets.** All held out; none was used to fit or choose anything.

| Set | Objects | Size given to the head | What it is |
|---|---|---|---|
| Physics 101 | 101 | a cube of the measured volume | bare objects incl. foam & metal; tiny catalogue photos |
| VisPhysQuant | 221 | none available | weighed objects, one phone frame each |
| HILO (new) | 237 with a photo, of 253 | real bounding box | bare household objects, **all coated matte white for scanning**; each photo is a crop from a scene of ten objects |
| image2mass household set (new) | 56 objects, 423 photos | hand-measured L, W, H | weighed by the paper's authors; photos on white, like shop photos |
| image2mass test folder | 1,435 | listed | held-out listings (not the paper's 924) |
| ABO-500 test split | 100 | listed | the B7/B15 benchmark |

**The table that matters: ALDE (share of truths inside the 68% / 95% band), heads as trained.** ALDE is the mean absolute error in ln(mass): 0.4 is a typical factor of 1.5, 0.7 a factor of 2, 1.1 a factor of 3. The yardsticks need the answers: one mass for every object (the set's median), & one density for every object times its box.

Photo + size:

| Test set | Constant mass | Constant density | ABO (B15/B17) | image2mass | ABO + image2mass |
|---|---|---|---|---|---|
| Physics 101, full photo | 1.128 | 1.123 | 1.232 (55% / 85%) | 0.925 (56% / 81%) | **0.918** (56% / 83%) |
| Physics 101, object crop | 1.128 | 1.123 | 1.410 (47% / 82%) | 0.928 (55% / 79%) | **0.872** (59% / 83%) |
| HILO, 237 | 0.791 | 0.681 | 0.683 (69% / 89%) | 0.611 (67% / 91%) | **0.592** (68% / 91%) |
| HILO, no multi-pack rows, 213 | 0.776 | 0.668 | 0.667 (69% / 90%) | 0.595 (67% / 92%) | **0.578** (68% / 91%) |
| Household set, 423 photos | 0.729 | 0.965 | 0.517 (76% / 100%) | 0.409 (82% / 98%) | **0.388** (86% / 99%) |
| image2mass test folder | 1.094 | 0.829 | 0.550 (72% / 96%) | **0.391** (73% / 95%) | 0.393 (74% / 95%) |
| ABO-500 test split | 1.473 | 1.291 | 0.394 (81% / 99%) | 0.715 (39% / 59%) | **0.373** (71% / 96%) |

Photo only:

| Test set | Constant mass | ABO (B15/B17) | image2mass | ABO + image2mass |
|---|---|---|---|---|
| Physics 101, full photo | 1.128 | 2.519 (14% / 42%) | **1.547** (54% / 85%) | 1.609 (48% / 81%) |
| Physics 101, object crop | 1.128 | 2.666 (19% / 53%) | 1.701 (47% / 78%) | **1.624** (51% / 85%) |
| VisPhysQuant, full frame | 1.205 | 1.835 (52% / 77%) | **1.233** (58% / 80%) | 1.396 (51% / 79%) |
| VisPhysQuant, centre 60% | 1.205 | 1.406 (57% / 82%) | **1.052** (62% / 86%) | 1.260 (53% / 83%) |
| HILO, 237 | 0.791 | 0.864 (76% / 93%) | **0.719** (78% / 96%) | 0.826 (71% / 94%) |
| Household set, 423 photos | 0.729 | 0.751 (75% / 95%) | **0.525** (83% / 99%) | 0.613 (79% / 96%) |
| image2mass test folder | 1.094 | 0.770 (67% / 93%) | **0.537** (73% / 95%) | 0.539 (73% / 96%) |
| ABO-500 test split | 1.473 | 0.524 (72% / 90%) | 1.426 (33% / 48%) | **0.399** (79% / 95%) |

**The same, after the familiarity check** (what `predict()` would return with each bundle; last pair = share declined / widened):

| Test set, photo + size | ABO (B15/B17) | image2mass | ABO + image2mass |
|---|---|---|---|
| Physics 101, full photo | 1.367 (80% / 93%; 78% / 21%) | 1.002 (63% / 85%; 17% / 24%) | 0.988 (64% / 86%; 17% / 25%) |
| Physics 101, object crop | 1.200 (81% / 93%; 54% / 42%) | 0.954 (58% / 80%; 4% / 18%) | 0.904 (65% / 83%; 4% / 19%) |
| HILO, 237 | 0.680 (89% / 99%; 44% / 51%) | 0.662 (73% / 95%; 3% / 37%) | 0.645 (73% / 95%; 4% / 37%) |
| Household set | 0.621 (88% / 100%; 26% / 38%) | 0.440 (82% / 98%; 2% / 3%) | 0.420 (85% / 99%; 2% / 3%) |
| image2mass test folder | 0.694 (87% / 99%; 42% / 32%) | 0.403 (74% / 95%; 1% / 4%) | 0.404 (75% / 96%; 1% / 5%) |
| ABO-500 test split | 0.453 (81% / 100%; 1% / 6%) | 0.710 (51% / 71%; 5% / 15%) | 0.374 (72% / 96%; 0% / 1%) |

| Test set, photo only | ABO (B15/B17) | image2mass | ABO + image2mass |
|---|---|---|---|
| Physics 101, full photo | 2.173 (64% / 93%) | 1.727 (58% / 88%) | 1.770 (55% / 87%) |
| Physics 101, object crop | 2.280 (63% / 88%) | 1.767 (50% / 80%) | 1.696 (54% / 89%) |
| VisPhysQuant, full frame | 1.355 (79% / 97%) | 1.240 (65% / 86%) | 1.364 (62% / 86%) |
| VisPhysQuant, centre 60% | 1.300 (80% / 95%) | 1.093 (66% / 88%) | 1.277 (58% / 86%) |
| HILO, 237 | 0.820 (95% / 100%) | 0.710 (86% / 97%) | 0.783 (80% / 97%) |
| Household set | 0.683 (89% / 99%) | 0.513 (84% / 99%) | 0.598 (81% / 96%) |
| image2mass test folder | 1.037 (83% / 98%) | 0.549 (74% / 95%) | 0.546 (75% / 96%) |
| ABO-500 test split | 0.565 (73% / 95%) | 1.646 (34% / 55%) | 0.423 (79% / 95%) |

**What the tables say.**

1. **With a size, image2mass helps everywhere outside ABO**, & the combined bundle is best or tied on every set. Physics 101: 1.23 to 0.92 (object crop 1.41 to 0.87), now under the fixed-density yardstick (1.12) for the first time. HILO: 0.68 to 0.59 (yardstick 0.68). Household set: 0.52 to 0.39 (yardsticks 0.73 & 0.97).
2. **Nothing was lost on ABO.** The combined bundle is slightly better on ABO-500 with size (0.394 to 0.373) & much better photo-only (0.524 to 0.399). The image2mass-only bundle is poor on ABO-500 (0.715; photo-only 1.43, guessing 3.5x too light): it has never seen anything over 6.35 kg, & ABO-500 is mostly furniture.
3. **Without a size it is better but still not good outside shop-style photos.** Physics 101 photo-only fell from 2.5 to 1.5–1.7, still worse than the constant guess (1.13). VisPhysQuant fell from 1.84 to 1.23 (full frame) & from 1.41 to 1.05 (centre crop): only the image2mass-only head on the centre crop beats the constant guess (1.21), & not by much. Photo-only, image2mass alone beats the combined bundle on every outside set (ABO's furniture pulls small-object guesses up).
4. **The household set is the friendliest test, & the result there is in the range of the paper's.** The paper reports 0.465 for its best single-photo model on these photos, 0.459 for the median person & 0.323 for the median of four people's guesses (we recompute 0.328 from their sheet; single people 0.45 to 0.50). Ours: 0.39 to 0.41. Caveats: one seed; 134 of the 423 photos had an image2mass look-alike (removed from training, but it shows these objects are the kind of thing the training data is full of); photos are on white like shop photos.
5. **HILO is a shape-only test.** Its objects are painted white, so no head can see material. The gain there (0.68 to 0.59) is from shape & size alone, & the fixed-density yardstick (0.68) is close behind.
6. **The familiarity check does less with the new bundles, & honesty outside suffers a little.** Far fewer outside photos count as unfamiliar now (Physics 101 object crops: 54% declined with the ABO bundle, 4% with the new ones), because image2mass photos look more like them. But the head is still overconfident on Physics 101: 56–59% / 81–83% of truths inside the bands as trained, 58–65% / 80–86% after the check, against 80–81% / 93% for the ABO bundle with the check. On HILO & the household set the bands are honest (67–86% / 91–99%). So: more accurate, but the 95% band on odd-density objects is too narrow again. Not fixed here (it would mean changing the decline rule, which was accepted as-is in B17).

**Does it tell foam from steel? No.** Predicted against true ln(density), with-size head: correlation / slope (slope 1 = follows the truth, 0 = one density for everything).

| Test set | ABO (B15/B17) | image2mass | ABO + image2mass |
|---|---|---|---|
| Physics 101, full photo | 0.55 / 0.24 | 0.59 / 0.21 | 0.64 / 0.23 |
| Physics 101, object crop | 0.51 / 0.25 | 0.59 / 0.21 | 0.66 / 0.27 |
| HILO, 237 | 0.57 / 0.43 | 0.60 / 0.39 | 0.61 / 0.34 |
| Household set | 0.85 / 0.77 | 0.92 / 0.74 | 0.94 / 0.75 |
| image2mass test folder | 0.74 / 0.66 | 0.86 / 0.72 | 0.85 / 0.71 |
| ABO-500 test split | 0.96 / 0.85 | 0.87 / 0.70 | 0.97 / 0.88 |

Physics 101 by material, median density in kg/m3 (object crops):

| Material | Objects | True | ABO (B15/B17) | image2mass | ABO + image2mass |
|---|---|---|---|---|---|
| foam | 7 | 6 | 851 | 542 | 511 |
| cardboard | 9 | 70 | 745 | 259 | 239 |
| plastic ring | 5 | 154 | 500 | 419 | 355 |
| plastic doll | 6 | 243 | 927 | 463 | 587 |
| hollow rubber | 10 | 365 | 535 | 464 | 472 |
| hollow wood | 7 | 529 | 3,780 | 1,301 | 1,284 |
| plastic toy | 4 | 618 | 1,517 | 1,099 | 1,039 |
| wooden block | 10 | 684 | 2,011 | 425 | 638 |
| wooden pole | 7 | 731 | 1,807 | 662 | 808 |
| plastic block | 12 | 863 | 1,882 | 705 | 621 |
| porcelain | 4 | 1,060 | 1,967 | 1,003 | 987 |
| rubber | 5 | 1,231 | 2,030 | 1,039 | 1,149 |
| dough | 4 | 1,380 | 1,604 | 997 | 1,190 |
| metal coin | 4 | 5,833 | 12,946 | 1,885 | 3,711 |
| metal pole | 7 | 7,763 | 1,474 | 1,299 | 1,240 |

The ABO head's guesses were about 2x too dense across the board; the new heads are centred correctly for the middle of the range (wood, plastic, porcelain, rubber within about 1.5x). That is where the accuracy gain comes from. But the range of answers is still squeezed: true densities run from 6 to 7,763 (1,300x), the new heads' from about 240 to 3,700 (15x). Foam still comes out at about 500 (true 6) & a steel pole at about 1,250 (true 7,763), i.e. nearly the same. The slope on Physics 101 did not move (0.25 to 0.21–0.27). This fits what PR 1 found in the data: image2mass has nothing under 10 or over 2,500 kg/m3, & its weights are listing values, so it cannot teach the extremes.

**Separate experiment: a small correction fitted on bare objects (not part of the held-out numbers above).** The dataset survey suggested fitting a density correction on a pool of bare objects. Pool: HILO 181 (without the 40 YCB look-alikes by name & the 25 multi-pack rows), household 56 (one photo each), Physics 101 101. Base: the combined bundle's with-size head. Each correction was tested with one whole dataset left out, & with 5 folds by object.

| Method (ALDE; 68% / 95% band) | Test: HILO (fit on other two) | Test: household | Test: Physics 101 | 5 folds by object, pooled |
|---|---|---|---|---|
| constant density of the fitting objects | 1.077 | 1.012 | 1.465 | 0.969 |
| head as it is | 0.614 (65% / 91%) | **0.387** (84% / 98%) | 0.872 (59% / 83%) | 0.653 (66% / 90%) |
| head + one fitted shift | **0.549** (87% / 99%) | 0.447 (89% / 100%) | **0.849** (65% / 83%) | 0.621 (81% / 95%) |
| head + a fitted straight line | 0.556 (87% / 100%) | 0.451 (88% / 100%) | 0.883 (56% / 81%) | 0.610 (79% / 96%) |
| head, fine-tuned | 0.593 (36% / 62%) | 0.394 (59% / 82%) | 0.895 (18% / 41%) | **0.437** (49% / 78%) |
| new linear head on the embeddings | 1.152 | 0.948 | 1.227 | 0.660 (69% / 95%) |

- **Nothing fitted on the pool transfers reliably to a dataset it has not seen.** One fitted shift helps HILO (0.61 to 0.55) & Physics 101 (0.87 to 0.85) but hurts the household set (0.39 to 0.45). The three sets disagree about the shift because "size" means three different things in them (scan bounding box, hand-measured L x W x H, a cube of the true volume).
- **Fine-tuning looks good only when it has seen the same dataset** (0.65 to 0.44 by object, pooled) & does nothing with a dataset left out (0.59 / 0.39 / 0.90), while wrecking the bands (18–59% inside the 68% band). This is B17's finding again: in-domain data helps look-alikes, not new kinds of object.
- What a fitted shift does reliably is widen the bands to honest (81–89% / 95–100% in three of four columns). A few hundred bare objects are enough to calibrate, not to teach density. **Recommendation: do not ship a pooled correction;** keep these sets as tests.

**HILO notes.** Loader `physest/datasets/hilo.py` (CC BY 4.0; views cut by range requests, about 0.17 GB transferred of the 3 GB budget). (1) Every object is coated white, as above. (2) There is no single-object photo: each view is the object's box, projected from its 3D model & pose into the cleanest scene photo (median crop about 230 x 245 px; 234 of 237 crops are fully in frame with under 30% of their box overlapped by a neighbour's). 16 objects are in no scene. (3) The "(Npk)" rows look like per-item masses (a 10.75 oz soup can at 351 g, a ceramic mug at 358 g), but the table does not say; excluding them changes ALDE by 0.01 to 0.04. (4) How mass was measured is not stated.

**Blunt verdict.**

- Does image2mass fix the density problem? **Partly: it fixes the centre, not the spread.** Guesses are no longer 2x too dense, so everyday objects of ordinary density come out much better. Light-for-size & heavy-for-size objects (foam, hollow things, solid metal) are still pulled to the middle.
- Honest error for an unfamiliar tabletop object now, best bundle:
  - **photo + measured size:** typically 1.5–1.8x off for ordinary household objects (ALDE 0.39 on the household set, 0.59 on white-painted HILO), about 2.4x off when unusual materials are in the mix (0.87–0.92 on Physics 101, where foam is 80x & steel 6x off). The 68% band is honest on household objects & too narrow for unusual materials.
  - **photo only:** about 1.7–2x off on clean, shop-like photos of single objects (0.53–0.72), about 3–4x off on phone photos of real scenes (1.05–1.4, about what guessing one mass gives), 5x off on Physics 101.
- For a robot that must not be surprised by a steel block or a foam block, the estimator still needs either a measured mass, a material label from somewhere else, or an interaction (a push); a photo & a size are not enough.

**Decision needed (not taken here).** Whether to make "ABO + image2mass" the bundle `predict.py` loads by default. It is better on every test with a size, but it is non-commercial-only & its 95% band is less honest on unusual materials. The default is unchanged in this PR.

**Not tested.** More than one seed. A head trained with a density-range prior or a material input. The paper's exact 924-item test set & its 8-rotation test-time averaging. HILO's other viewpoints (only one view per object was fetched). The 16 HILO objects without a scene photo.

### B20, part 3: the ABO + image2mass bundle becomes the default (2026-12-20)

**What changed.** By the owner's decision, `predict()` now loads the ABO + image2mass bundle when it is on disk & falls back to the ABO-only bundle when it is not (a fresh clone never has it: it is git-ignored & non-commercial). Every estimate's mass note now names the bundle, its restriction if any, &, on fallback, that the default was missing & how to build it. No head was retrained & no number in part 2 changes. Details: `docs/image2mass.md`.

**Still true.** The default bundle is **non-commercial research only**, & its bands are overconfident on unusual materials (58 to 65% / 80 to 86% inside the 68% / 95% bands on Physics 101). The decline rule was not retuned.

**The search chain picks it up.** `physest/search/fallback.py` names no folder, so it gets whatever `predict()` chooses; it was not edited. Before/after on the six old held-out objects search gives no mass for, rerun from the search cache in offline mode (no API call possible). **These six are seen data** (the list has been looked at many times, & they are shop photos, the kind both training sets are made of): an illustration of the switch, not a score.

| Object | Published | Before: ABO-only bundle | After: default bundle |
|---|---|---|---|
| Klean Kanteen 18 oz bottle | 217 g | 2,047 ± 10,519 g (declined, source `default`), +842% | 259 ± 86 g, +19% |
| stoneware bowl | 590 g | 3,067 ± 13,797 g, +420% | 760 ± 341 g, +29% |
| steel & wood side table | 11,200 g | 9,741 ± 5,723 g, -13% | 9,679 ± 4,160 g, -14% |
| wooden trivet | 330 g | 1,093 ± 5,318 g, +231% | 427 ± 243 g, +30% |
| steel boot tray | 2,160 g | 1,627 ± 1,744 g, -25% | 1,639 ± 1,336 g, -24% |
| rubber mallet (no size given) | 544 g | 1,982 ± 2,261 g, +264% | 894 ± 672 g, +64% |

The "before" column reproduces PR #34's table. After the switch the four small objects move from 3 to 9 times too heavy to within about 30% (the mallet, with no size, 64%), the two furniture-like objects do not move, & all six published masses are still inside one std although the stds are 3 to 120 times smaller. None is declined now. This agrees with part 2 (the household set, also shop-like photos: ALDE 0.52 to 0.39); it says nothing new about foam or steel.

**If the decline rule is to be refitted** (proposal, not done): fit it only on bare-object data that has not been scored yet, i.e. a newly obtained weighed set (EMMa's held-out objects or ARMBench, if the owner gets them), split in advance into a part for fitting the thresholds & a part for checking; fix the rule before looking at the check part; & report Physics 101, HILO & the household set only as before/after, since all three have been seen.

### B9, part 1: the material table's friction against measured friction (2026-12-19)

**The material table does not beat "always answer the wide default", & its uncertainties are too narrow.** On the 26 IDPP pairs it could be asked about, its mean absolute error is 0.191 against the default's 0.173, & the measured value falls inside its ±1 std for 6 of 26 (23%; a calibrated estimate gives about 68%) & inside ±2 std for 17 of 26 (65%; about 95%). The default's own ±1 & ±2 std cover 73% & 100%. Both run high on IDPP: its measured coefficients (median 0.18) sit well below handbook values.

There is real signal underneath that average. Where the table has a kinetic row for the material (tier 2), it beats the default (0.137 vs 0.153, relative error 55% vs 83%). The loss comes from one entry: cardboard has only static rows, mostly against rubber, & answers 0.515 for kinetic questions whose measured answers are 0.11 to 0.29.

Code: `eval/answer_keys/` (`friction.py`, `friction_mapping.csv`). Reproduce with `uv run python -m eval.answer_keys.friction`. No API calls. Run on main commit `8f6897d` plus this branch.

#### Setup

- **Answer keys** (details & sources in `docs/answer_keys.md`):
  - IDPP real friction split: 28 object-surface pairs, kinetic, spring dynamometer. The main test.
  - NeRF2Physics: 6 surfaces, kinetic, against a felt pad.
  - SMDRA: 8 materials (mean of 68 layouts each). Whether static or kinetic, & what the probe is made of, could not be verified, so absolute numbers are weak evidence; only the ranking is safe.
- **Mapping.** `friction_mapping.csv` says which table entry each dataset name stands for, with a reason per row. It was written from the papers' words & photos before scoring. A name is left unmapped when the source does not say what it is made of ("plastic disk", "metal pencil box", the thin white "tablecloth") or the table has no such entry (brick, carpet, concrete, sand, grass, felt, painted metal). 14 of 27 names are mapped.
- **The question asked.** `friction_lookup(object material, against=surface material, state=...)` in the state the dataset measured: kinetic for IDPP & NeRF2Physics, "combined" (state unknown) for SMDRA. If the object is unmapped, the surface's material is asked about instead. If neither is mapped, the case is counted & not scored.
- **Baseline.** The table's own default for that state (kinetic 0.38 ± 0.224), which ignores the material. Shown on the same cases the table answered, & on all cases.
- "Inside 1 std" means |estimate − measured| ≤ the estimate's std.

#### Scoreboard

| dataset | mapped | estimator | mean abs error | mean rel error | bias | inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|---|
| IDPP (kinetic) | 26 of 28 | material table | 0.191 | 103% | +0.149 | 6/26 (23%) | 17/26 (65%) |
| | | default, same 26 | 0.173 | 104% | +0.160 | 19/26 (73%) | 26/26 (100%) |
| | | default, all 28 | 0.178 | 109% | +0.166 | 20/28 (71%) | 28/28 (100%) |
| NeRF2Physics (kinetic) | 2 of 6 | material table | 0.315 | 51% | −0.117 | 0/2 | 1/2 |
| | | default, same 2 | 0.282 | 33% | −0.259 | 1/2 | 1/2 |
| | | default, all 6 | 0.206 | 39% | −0.115 | 4/6 | 5/6 |
| SMDRA (state unknown) | 4 of 8 | material table | 0.222 | 85% | +0.222 | 0/4 | 4/4 |
| | | default, same 4 | 0.153 | 69% | +0.125 | 4/4 | 4/4 |
| | | default, all 8 | 0.221 | 184% | +0.206 | 6/8 | 8/8 |
| IDPP & NeRF2Physics pooled | 28 of 34 | material table | 0.200 | 99% | +0.130 | 6/28 (21%) | 18/28 (64%) |
| | | default, same 28 | 0.181 | 99% | +0.130 | 20/28 (71%) | 27/28 (96%) |

With 26 cases the shares are rough: 6 of 26 is compatible with a true rate anywhere from 11% to 42%, & 17 of 26 with 46% to 81% (95% Wilson intervals). Both ranges are clearly below 68% & 95%. NeRF2Physics (2 scored) & SMDRA (4 scored) are too small to conclude anything alone; they agree in direction.

For scale: IDPP's 28 measured values run from 0.105 to 0.544 with mean 0.214. An estimator that always said 0.214 would have a mean absolute error of 0.071. Neither the table nor its default is near that, because both are centred on handbook values around 0.4.

#### IDPP by lookup tier, grade & material asked about

Each row compares the table with the default on the same cases.

| group | n | table: mean abs error | default: mean abs error | table: mean rel error | default: mean rel error | table inside 1 / 2 std |
|---|---|---|---|---|---|---|
| tier 2 (kinetic rows for this material) | 16 | 0.137 | 0.153 | 55% | 83% | 5 / 13 |
| tier 3 (no kinetic row; static & kinetic combined) | 10 | 0.278 | 0.206 | 179% | 138% | 1 / 4 |
| grade A (2 or more independent sources) | 14 | 0.239 | 0.162 | 143% | 96% | 2 / 7 |
| grade C (one source) | 12 | 0.136 | 0.187 | 56% | 113% | 4 / 10 |
| asked about ABS | 6 | 0.098 | 0.212 | 31% | 133% | 3 / 5 |
| asked about paper | 2 | 0.049 | 0.229 | 38% | 162% | 1 / 2 |
| asked about wood | 6 | 0.110 | 0.110 | 48% | 48% | 2 / 5 |
| asked about fabric | 4 | 0.236 | 0.128 | 103% | 58% | 0 / 3 |
| asked about cardboard | 8 | 0.335 | 0.200 | 214% | 131% | 0 / 2 |
| everything except cardboard | 18 | 0.127 | 0.161 | 54% | 91% | 6 / 15 |

No lookup reached tier 1 (an exact pair row), tier 4 or tier 5: the table has no row for any of these pairs, so every answer is "this material against anything".

- **Tier matters, in the expected direction.** Kinetic rows for the material beat the default; a combined range standing in for a missing kinetic row loses to it.
- **Grade does not track accuracy here; it runs backwards.** Grade A answers are worse than grade C ones. Grade counts independent sources, & the grade A answers are cardboard (three static rows from two sources) & wood (many rows, wide range). The grade C answers are single rows that happen to be relevant (stainless steel on ABS). The std multiplier that widens grade C & leaves grade A alone therefore widens the wrong ones on this data.
- **Which side is asked about barely changes the total.** Asking about the surface first (`--subject surface`) gives 0.195 mean absolute error, 5 of 26 inside 1 std & 16 of 26 inside 2 std.

#### Every case

IDPP, as asked (object first):

| object on surface | measured | table asked for | tier | grade | table says | error | stds off |
|---|---|---|---|---|---|---|---|
| disk on gray-towel | 0.333 | fabric | 2 | C | 0.487 ± 0.146 | +0.154 | 1.1 |
| disk on kitchen-paper | 0.181 | paper | 3 | C | 0.200 ± 0.060 | +0.019 | 0.3 |
| disk on plastic-paperboard | 0.143 | cardboard | 3 | A | 0.515 ± 0.145 | +0.372 | 2.6 |
| disk on red-towel | 0.250 | fabric | 2 | C | 0.487 ± 0.146 | +0.237 | 1.6 |
| disk on table | 0.236 | wood | 2 | A | 0.380 ± 0.076 | +0.144 | 1.9 |
| disk on table-cloth | 0.167 | (unmapped) | - | - | - | - | - |
| lego on gray-towel | 0.544 | abs against fabric | 2 | C | 0.140 ± 0.042 | −0.404 | 9.6 |
| lego on kitchen-paper | 0.128 | abs against paper | 2 | C | 0.140 ± 0.042 | +0.012 | 0.3 |
| lego on plastic-paperboard | 0.107 | abs against cardboard | 2 | C | 0.140 ± 0.042 | +0.033 | 0.8 |
| lego on red-towel | 0.192 | abs against fabric | 2 | C | 0.140 ± 0.042 | −0.052 | 1.2 |
| lego on table | 0.208 | abs against wood | 2 | C | 0.140 ± 0.042 | −0.068 | 1.6 |
| lego on table-cloth | 0.160 | abs | 2 | C | 0.140 ± 0.042 | −0.020 | 0.5 |
| paper-box on gray-towel | 0.293 | cardboard against fabric | 3 | A | 0.515 ± 0.145 | +0.222 | 1.5 |
| paper-box on kitchen-paper | 0.147 | cardboard against paper | 3 | A | 0.515 ± 0.145 | +0.368 | 2.5 |
| paper-box on plastic-paperboard | 0.176 | cardboard against cardboard | 3 | A | 0.515 ± 0.145 | +0.339 | 2.3 |
| paper-box on red-towel | 0.187 | cardboard against fabric | 3 | A | 0.515 ± 0.145 | +0.328 | 2.3 |
| paper-box on table | 0.240 | cardboard against wood | 3 | A | 0.515 ± 0.145 | +0.275 | 1.9 |
| paper-box on table-cloth | 0.147 | cardboard | 3 | A | 0.515 ± 0.145 | +0.368 | 2.5 |
| pencil-box on gray-towel | 0.242 | fabric | 2 | C | 0.487 ± 0.146 | +0.245 | 1.7 |
| pencil-box on kitchen-paper | 0.121 | paper | 3 | C | 0.200 ± 0.060 | +0.079 | 1.3 |
| pencil-box on plastic-paperboard | 0.105 | cardboard | 3 | A | 0.515 ± 0.145 | +0.410 | 2.8 |
| pencil-box on red-towel | 0.182 | fabric | 2 | C | 0.487 ± 0.146 | +0.305 | 2.1 |
| pencil-box on table | 0.182 | wood | 2 | A | 0.380 ± 0.076 | +0.198 | 2.6 |
| pencil-box on table-cloth | 0.121 | (unmapped) | - | - | - | - | - |
| wooden-box on kitchen-paper | 0.308 | wood against paper | 2 | A | 0.380 ± 0.076 | +0.072 | 0.9 |
| wooden-box on plastic-paperboard | 0.289 | wood against cardboard | 2 | A | 0.380 ± 0.076 | +0.091 | 1.2 |
| wooden-box on table | 0.385 | wood against wood | 2 | A | 0.380 ± 0.076 | −0.005 | 0.1 |
| wooden-box on table-cloth | 0.231 | wood | 2 | A | 0.380 ± 0.076 | +0.149 | 2.0 |

NeRF2Physics & SMDRA:

| dataset | object on surface | measured | table asked for | tier | grade | table says | error | stds off |
|---|---|---|---|---|---|---|---|---|
| NeRF2Physics | felt pad on gray_mat | 0.920 | fabric | 2 | C | 0.487 ± 0.146 | −0.433 | 3.0 |
| NeRF2Physics | felt pad on cardboard | 0.357 | corrugated_cardboard | 2 | C | 0.555 ± 0.166 | +0.198 | 1.2 |
| NeRF2Physics | felt pad on drawer, brick, carpet, table | 0.262, 0.540, 0.643, 0.249 | (unmapped) | - | - | - | - | - |
| SMDRA | probe on cardboard | 0.263 | cardboard | 3 | A | 0.515 ± 0.145 | +0.252 | 1.7 |
| SMDRA | probe on rubber | 0.467 | rubber | 3 | A | 0.725 ± 0.222 | +0.258 | 1.2 |
| SMDRA | probe on stainless steel | 0.178 | stainless_steel | 3 | A | 0.380 ± 0.133 | +0.202 | 1.5 |
| SMDRA | probe on wood | 0.233 | wood | 3 | A | 0.410 ± 0.107 | +0.177 | 1.7 |
| SMDRA | probe on carpet, concrete, grass, sand | 0.166, 0.116, 0.148, 0.057 | (unmapped) | - | - | - | - | - |

SMDRA's ranking is reproduced: measured & table both order the four mapped materials stainless steel, wood, cardboard, rubber (Spearman +1.00, on four points). Asking SMDRA for kinetic instead of combined gives 0.186 mean absolute error (default 0.138) & 1 of 4 inside 1 std.

#### Worst misses & the rows behind them

- **Cardboard, 8 IDPP cases & 1 SMDRA case, +0.22 to +0.41.** Every one is answered 0.515 ± 0.145 from the same three rows, all **static**: rubber on cardboard 0.5 to 0.8 (Engineering ToolBox); linerboard on a rubber contact pad 0.29 to 0.78 (Kim et al. 2019); paperboard on paperboard 0.23 to 0.29 (Kim et al. 2019). Two of the three are against rubber. The table has no kinetic cardboard row, so a kinetic question gets the combined range (tier 3). The one row that resembles the test (paperboard on paperboard, 0.23 to 0.29) is close to the measured 0.176 for the paper box on the card surface. The worst single case is the pencil box on that surface: measured 0.105, table 0.515, 2.8 std.
- **LEGO on the gray towel, −0.404, 9.6 std.** Measured 0.544; the table says 0.140 ± 0.042 from its single ABS row, stainless steel on ABS, kinetic, 0.13 to 0.15 (Yu et al. 2016). That row is right for ABS on hard, smooth surfaces (LEGO on kitchen paper 0.128, on the card 0.107) & wrong on a textured towel that the brick's studs & edges dig into. The surface was known (`against fabric`), but with no ABS-fabric row the table fell back to "ABS against anything" & kept a std of 0.042. One row, one counter-surface, narrow std: the 20% floor on std is far too small to cover an unseen counter-surface.
- **Felt pad on the gray drying mat (NeRF2Physics), −0.433, 3.0 std.** Measured 0.920; the table says 0.487 ± 0.146 from four kinetic rows of Zhang et al. 2016 (cotton 0.445 to 0.456, linen 0.435 to 0.51, velvet 0.532 to 0.601, waterproof fabric 0.374 to 0.414), whose counter-surface is not stated. Felt on a microfibre pile is textile gripping textile; no row covers it.
- **Towels under hard objects (IDPP), +0.15 to +0.31.** The same four fabric rows answer 0.487 for a plastic case or metal tin on a towel, where 0.18 to 0.33 was measured.
- **Pencil box on the wooden table, +0.198, 2.6 std.** Measured 0.182; wood's kinetic range is 0.24 to 0.52 from 8 rows (oak on oak 0.32 & 0.48, cast iron on oak 0.49, leather on oak 0.52, stainless steel on plywood 0.24 to 0.28, PVC on wood 0.296, the Wood Handbook's 0.3 to 0.5, a wood panel 0.287 to 0.374). The lowest rows are the relevant ones (a smooth hard object on wood); the midpoint is pulled up by wood-on-wood & leather.

#### Are the uncertainties honest?

No. They are too narrow by roughly a factor of two on this data: half of the IDPP cases are more than 1.7 std from the measured value, & it takes about 2.1 std to cover 68% of them & 2.8 std to cover all but the LEGO-on-towel case. Three things in how the std is built cause it:

1. **The std describes the spread of the published rows, not the distance from those rows to the question.** A material with one row gets the 20% floor (ABS: ± 0.042) however different the asked-about counter-surface is.
2. **A tier 3 answer is not widened.** Using static rows for a kinetic question is a known mismatch (the note says so) but the std is the same as if the rows matched.
3. **The grade multiplier follows source count, which did not follow accuracy here.**

The default's std (0.224 kinetic) is honest on this data: 73% & 100%.

#### Limits

- **One real test set.** IDPP is 5 objects on 6 surfaces from one lab; half its surfaces are towels & paper, which a robot's table rarely is. The 28 pairs share objects & surfaces, so they are far from 28 independent tests: cardboard alone is 8 of the 26.
- **The mapping is judgement.** Three rows carry most of the weight & can be argued with: kitchen paper as "paper", the white card surface as "cardboard" (the label file calls it "plastic-paperboard"), towels as generic "fabric". Each is recorded with its reason. Dropping a mapping changes the counts, not the direction: without any cardboard-asked case the table beats the default (0.127 vs 0.161) but is still inside 1 std for only 6 of 18.
- **Light objects.** The table's sources mostly load surfaces far more heavily than a staple box does; friction coefficients at very light loads on soft surfaces need not match.
- **SMDRA's absolute values rest on an unknown probe**, & NeRF2Physics has two scored points.
- **IDPP gives one coefficient per pair** with no repeat count or error bar, so the answer key's own noise is unknown.
- Nothing was tuned on these numbers. If the table is changed in response, these datasets stop being a clean test of it.

#### What this suggests next

1. Add kinetic rows for cardboard & paperboard against hard surfaces, or until then answer tier 3 kinetic questions for it with a wider std. This one entry is the difference between losing to the default & beating it.
2. Widen the std when the answer does not match the question: no row for the asked counter-surface (the tier 2 fallback from a known `against`), & tier 3. A factor near 2 is what this data supports; it should be set on data other than IDPP if any can be found.
3. Stop tying the std multiplier to grade alone, or show on more data that it helps.
4. Look at whether the default's centre is too high for light household objects. Handbook values come from heavy, clean, hard-on-hard tests; IDPP & SMDRA both sit below them (default bias +0.17 & +0.21). NeRF2Physics, felt on mostly rough surfaces, sits above (−0.12), so this is not settled.
5. Add entries for carpet, brick, concrete, felt & painted metal. 10 of the 42 measured values could not be scored; 7 of those only because the table has no entry for the material (carpet twice, brick, concrete, grass, sand, painted metal). The other 3 are things whose material the source does not state.

### B16: fixing the friction table without fitting it to the answers (2026-12-19)

**The uncertainties are now honest. The best guesses are better on IDPP & not better anywhere else.** After the changes the measured value falls inside the table's ±1 std in 25 of 37 scored cases (68%) & inside ±2 std in 36 of 37 (97%); before it was 6 of 32 (19%) & 22 of 32 (69%). On IDPP the table now beats the wide default on error (0.143 against 0.173). On the two datasets that played no part in choosing the rules it does not: on the 6 cases scored both before & after, its error is unchanged at 0.253 against the default's 0.196, & on all 11 it now answers there it is 0.263 against 0.211.

So the table is now a fair statement of what handbooks know, including how little that is. It is not yet a better guesser than "0.38 ± 0.22" except where it knows something about the counter-surface.

Code: `physest/materials/` (rules in `table.py`, the self-test in `selfcheck.py`), `eval/answer_keys/friction_b16.py` (this comparison). Reproduce with `uv run python -m physest.materials.selfcheck` & `uv run python -m eval.answer_keys.friction_b16`. No API calls. `eval/answer_keys/friction.py` & the scoring code are unchanged.

#### The trap, & how this was run

42 measured values is tiny. A table adjusted until it fits them would prove nothing & would spoil the only test there is. So:

1. **No answer-key value went into the table.** Every constant in the new rules is measured from the table's own published rows.
2. **The rules were written down before any of them was scored**, & are copied below as written. The comparison script was then run once. No rule, row or mapping was changed after seeing its output.
3. **The choice of rules is still contaminated**, because they answer the B9 report above, which is mostly about IDPP. NeRF2Physics & SMDRA are the cleaner test, so they are shown on their own. They are 6 & 8 values.

The rules as registered (2026-12-19, before scoring):

- **R1 State conversion.** A kinetic question answered from static rows multiplies them by K, the median kinetic/static ratio over the table's pairs that publish both. The reverse divides by K. A row that does not give its state could be either, so for a kinetic question it spans low × K to high. The ratio's own scatter is added in quadrature to the relative std. The note says the answer was converted.
- **R2 Floor on std from row disagreement.** Let d be the 68th percentile of |ln(row 1 / row 2)| over two dry rows of the same material & state against different counter-surfaces. Answering from n different counter-surfaces gets a relative std of at least (d/√2) × √(1 + 1/n). The same measurement on rows of the same pair gives the floor for an exact-pair answer.
- **R3 Kind of counter-surface.** Each material is hard, fibrous, rubbery, foam or rough mineral. When the counter-surface is known but has no exact row: use the material's rows against the same kind if any; otherwise all its rows, with the floor measured on rows against different kinds (never less than the any-surface floor). When it is unknown: all rows.
- **R4 Grades.** Drop the A/B/C std multipliers for friction if a leave-one-source-out test inside the table shows single-source answers are not under-covered once R2 is in place. Family-derived answers replace their ×2 with the measured disagreement between family members.
- **R5 New surfaces** only from sources opened & re-checked; outdoor rows already in the file are promoted to entries (concrete, brick).
- **R6 Load.** No numeric correction unless a source gives one.
- Not changed: the midpoint as best guess, the wide default, density.

Two things in the code go beyond that text, both written before scoring: an exact pair that exists only in the other state is converted & offered alongside the material's own rows, & **when two kinds of evidence are on offer the one with the smaller floor is used**.

What the table measured about itself (current rows):

| quantity | value | measured on |
|---|---|---|
| K, kinetic / static | 0.78 | 33 pairs that publish both |
| scatter of that ratio | 21% | the same |
| d, two rows for the same pair | 0.35 kinetic, 0.29 static | 23 & 28 row pairs |
| d, same material, counter-surfaces of one kind | 0.57, 0.54 | 143 & 231 |
| d, same material, counter-surfaces of different kinds | 0.87, 0.50 | 33 & 174 |
| d, same material, any counter-surfaces | 0.58, 0.52 | 176 & 405 |

A d of 0.58 says two published kinetic values for one material on two surfaces typically differ by a factor of e^0.58 = 1.8. The old floor of 20% assumed 1.2.

R4's test, inside the table: hide one source, answer from the rest, count how often the hidden rows fall inside the std (98 hidden rows).

| std rule | all | answers resting on 1 source (C) | on 2 or more (A, B) |
|---|---|---|---|
| old: 20% floor, grade multiplier | 52% / 80% | 58% / 86% | 41% / 66% |
| new floor, old grade multiplier | 85% / 95% | 91% / 97% | 72% / 91% |
| new floor, no multiplier (shipped) | 78% / 92% | 80% / 92% | 72% / 91% |

(inside 1 std / inside 2 std; a calibrated std gives 68% / 95%.) Single-source answers are not under-covered without the multiplier, so it was dropped. This test is not independent of how the floor was built (same rows), so it shows the rule is consistent with itself, not that it is right.

R5: entries added for carpet, terry cloth, concrete, brick & painted metal (17 new pair rows, 16 of them from 6 new sources, & 4 old rows promoted; `physest/materials/README.md` lists them). **Sand, grass & felt were left out**: no source measured the thing itself. `friction_mapping.csv` changed in 5 rows, each because the entry it needed now exists: NeRF2Physics drawer → painted metal, brick → brick, carpet → carpet; SMDRA carpet → carpet, concrete → concrete. The towels stay mapped to generic fabric: nothing says they are terry cloth.

R6: nothing applied. The two sources that varied a light load report no trend (brick on mortar, 6 to 38 N: "no clear dependence between the kinetic coefficient of friction and the normal force").

#### Before & after

"Before" is rebuilt by the script (old rules, B16's rows & mapping taken back out) & reproduces the B9 scoreboard exactly.

| dataset | | scored | mean abs error | mean rel error | inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|
| IDPP | table before | 26 of 28 | 0.191 | 103% | 6/26 (23%) | 17/26 (65%) |
| | **table after** | 26 of 28 | **0.143** | 71% | 19/26 (73%) | 25/26 (96%) |
| | default, same 26 | | 0.173 | 104% | 19/26 (73%) | 26/26 (100%) |
| NeRF2Physics | table before | 2 of 6 | 0.315 | 51% | 0/2 | 1/2 |
| | **table after** | 5 of 6 | **0.163** | 30% | 4/5 | 5/5 |
| | default, same 5 | | 0.221 | 36% | 3/5 | 4/5 |
| SMDRA | table before | 4 of 8 | 0.222 | 85% | 0/4 | 4/4 |
| | **table after** | 6 of 8 | **0.347** | 201% | 2/6 | 6/6 |
| | default, same 6 | | 0.202 | 119% | 5/6 | 6/6 |
| all three | table before | 32 of 42 | 0.203 | 97% | 6/32 (19%) | 22/32 (69%) |
| | **table after** | 37 of 42 | **0.179** | 86% | 25/37 (68%) | 36/37 (97%) |
| | default, same 37 | | 0.184 | 97% | 27/37 (73%) | 36/37 (97%) |

Bias after (table − measured): IDPP +0.085 (default +0.160), NeRF2Physics −0.049 (−0.164), SMDRA +0.347 (+0.188). The table reads high in 27 of 37 cases.

With counts this small the shares are loose: 25 of 37 is compatible with a true rate from 51% to 80%, & 36 of 37 with 86% to 100% (95% Wilson intervals). Both now contain the calibrated values; before, neither did.

#### Leave one dataset out

The rules were written in answer to IDPP. This is how they do where they were not aimed.

| judged on | rows | scored | table: mean abs error | default, same cases | table inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|
| NeRF2Physics + SMDRA | before | 6 of 14 | 0.253 | 0.196 | 0/6 | 5/6 |
| | new rules, old rows & mapping (R1 to R4) | 6 of 14 | 0.253 | 0.196 | 4/6 | 6/6 |
| | after (adds R5's entries) | 11 of 14 | 0.263 | 0.211 | 6/11 | 11/11 |
| IDPP | before | 26 of 28 | 0.191 | 0.173 | 6/26 | 17/26 |
| | new rules, old rows & mapping | 26 of 28 | 0.143 | 0.173 | 20/26 | 25/26 |
| | after | 26 of 28 | 0.143 | 0.173 | 19/26 | 25/26 |

Read plainly:

- **The std fix carries over.** On the held-out cases coverage goes from 0 of 6 to 4 of 6 inside 1 std with no change to any mean. The floor's size comes from the table's own rows, so this is the one result here that is not at risk of being fitted.
- **The gain in the best guess does not carry over.** Not one of the 6 held-out means moved. R1 & R3 only act when a kinetic question meets static-only rows or a known counter-surface; the held-out sets have a felt pad & an unknown probe as the object, so every held-out case is "counter-surface unknown". The held-out sets cannot confirm or refute R1 & R3: they do not exercise them.
- **The new entries are a mixed bag.** NeRF2Physics' three new cases land close (brick 0.515 against 0.540 measured, carpet 0.570 against 0.643, painted metal 0.350 against 0.262). SMDRA's two are the worst misses in the whole comparison (carpet 0.790 against 0.166, concrete 0.685 against 0.116), though both stay inside 2 std. SMDRA's probe & friction state are unknown, so its absolute values were already called weak evidence in B9; but the honest reading is that shoe-on-carpet & steel-on-mortar numbers do not describe whatever SMDRA's probe did.

#### Each rule's effect

All three datasets pooled. "Old + rule" adds one rule to the old table; "shipped − rule" takes one away from the new one.

| variant | scored | mean abs error | inside 1 std | inside 2 std |
|---|---|---|---|---|
| before | 32 | 0.203 | 6/32 (19%) | 22/32 (69%) |
| old + R1 (state conversion) | 32 | 0.172 | 8/32 (25%) | 24/32 (75%) |
| old + R2 (measured floor) | 32 | 0.203 | 21/32 (66%) | 31/32 (97%) |
| old + R2 & R3 (floor & surface kinds) | 32 | 0.182 | 25/32 (78%) | 32/32 (100%) |
| old + R4 (no grade multiplier) | 32 | 0.203 | 5/32 (16%) | 19/32 (59%) |
| old rules, R5's new entries | 37 | 0.215 | 8/37 (22%) | 25/37 (68%) |
| shipped − R1 | 37 | 0.197 | 26/37 (70%) | 36/37 (97%) |
| shipped − R2 | 37 | 0.179 | 6/37 (16%) | 23/37 (62%) |
| shipped − R3 | 37 | 0.186 | 24/37 (65%) | 36/37 (97%) |
| shipped + old grade multiplier (R4 undone) | 37 | 0.179 | 26/37 (70%) | 36/37 (97%) |
| **shipped** | 37 | 0.179 | 25/37 (68%) | 36/37 (97%) |

- **R2 does nearly all the work on honesty** (19% → 66% inside 1 std alone) & changes no mean.
- **R1 does most of the work on error**, all of it on IDPP's cardboard & paper cases (0.191 → 0.153 there alone).
- **R3 helps a little on both**, again only on IDPP.
- **R4 makes no measurable difference** once R2 is in (one case out of 37). It was dropped because it was an unsupported knob, not because dropping it scores better.
- **R5 alone would have made things look worse** (0.215): the new entries add cases the table is poor at.

#### By tier, grade & kind of match (shipped table, 37 cases)

| group | n | table: mean abs error | default: mean abs error | table inside 1 std | inside 2 std |
|---|---|---|---|---|---|
| tier 1, exact pair | 4 | 0.112 | 0.110 | 3/4 | 4/4 |
| tier 2, rows in the asked state | 18 | 0.165 | 0.185 | 14/18 | 17/18 |
| tier 3, rows of another state | 15 | 0.213 | 0.203 | 8/15 | 15/15 |
| grade A | 13 | 0.268 | 0.204 | 4/13 | 13/13 |
| grade C | 24 | 0.130 | 0.174 | 21/24 | 23/24 |
| match: exact pair | 4 | 0.112 | 0.110 | 3/4 | 4/4 |
| match: same kind of counter-surface | 5 | 0.088 | 0.151 | 5/5 | 5/5 |
| match: different kind (std widened) | 4 | 0.125 | 0.219 | 3/4 | 3/4 |
| match: counter-surface unknown | 24 | 0.217 | 0.198 | 14/24 | 24/24 |
| converted from another state | 13 | 0.120 | 0.175 | 9/13 | 13/13 |
| rows already in the asked state | 24 | 0.210 | 0.189 | 16/24 | 23/24 |

Tier 1 was reached for the first time (4 cases, all converted static pairs); it ties the default. **Grade A is still worse than grade C**, & now also under-covered at 1 std (4 of 13): the entries with several sources are also the ones whose rows span the most test set-ups, many of them heavy or rubber-soled. Nothing in this pass addresses that. All 13 "exact pair, same kind or different kind" cases are IDPP.

The one case still outside 2 std is LEGO on the gray towel (0.140 ± 0.122 against 0.544, 3.3 std; it was 9.6). The table's only ABS row is on stainless steel; the widened std says "this row is about another kind of surface" but not by enough for a plastic brick on towel pile.

Every case before & after is printed by the script.

#### Verdict

- **Does it beat the default now?** On IDPP, yes (0.143 against 0.173), & that is where the rules were aimed, so it is the weakest evidence available. On the held-out datasets, no (0.263 against 0.211). Pooled it is a tie (0.179 against 0.184). The claim that survives is narrower: **when the table knows the counter-surface, or at least its kind, it beat the default (13 cases: 0.107 against 0.159); when it does not, it lost (24 cases: 0.217 against 0.198)**. The first group is all IDPP.
- **Are the uncertainties honest?** Yes, to the resolution 37 cases allow: 68% & 97%, against 19% & 69%, & the improvement holds on the held-out cases. Honest here means wide: a typical answer is now ± 45 to 60% of its mean, about the default's own width.
- **So what should the table do?** Where the counter-surface is unknown, its answer is no better than the default & should be treated as the default by whatever reads it: same width, no evidence of a better centre. This pass does not make the lookup return the default in that case, because choosing that cut after seeing these scores would be exactly the fitting this pass set out to avoid. It is the recommended next step, to be registered & then judged on data not used here. Until then Part A should lean on the std, which can now be trusted, & not on the mean.
- **What "I don't know" looks like now:** sand, grass & felt return the labelled default; a material with one row against the wrong kind of surface returns that row ± 87%.

#### Limits

- The same 42 values have now been looked at twice. They are no longer a clean test of anything decided from this section on.
- IDPP is one lab, 5 objects on 6 surfaces; 8 of its 26 scored cases are one cardboard box. R1's whole gain rests on cardboard & paper.
- The surface kinds (R3) are a judgement. Their effect was measured on 9 IDPP cases.
- K = 0.78 is a median over handbook pairs that are mostly metals & woods. Whether it holds for cardboard or towels was not tested independently.
- The new carpet & concrete rows come from shoes at body weight & steel plates under hundreds of kN. They are real measurements of the wrong regime, & SMDRA suggests as much.
- Three of the new sources' numbers were read from page images of tables (carpet, terry cloth), & one carpet row is second-hand. The carpet paper's body text is Japanese & was not read: its table labels one slider "PVC" & that slider is recorded as unknown.
- SMDRA's default changed slightly (0.221 → 0.232 over all 8) because the default for an unknown state is built from every row in the table & the table grew.

#### What this suggests next

1. Register, then test on new data: "counter-surface unknown → return the default". If more measured pairs can be found (a second lab's object-on-surface table), that is worth more than any further rule.
2. The centre is the open problem, not the width. Handbook values are high for light household objects on both IDPP & SMDRA. A correction for that would have to come from a source or from held-out measurements, not from these.
3. Kinetic rows for cardboard, paper & plastics against wood & fabric would replace conversions with data.

### B9, part 2: the search chain against weighed YCB products (2026-12-19)

**On 18 branded products that someone put on a scale, the search chain is not yet usable as a source of mass.** The current chain (main `1292fe6`, after the B14 hardening) returned a mass for 11 of 18. Five of those are within 30% of the measured mass; the other six are off by 41% to 2,500%, the worst being pack weights taken for one item. The chain before hardening (main `8f6897d`) returned a mass for only 4 of 18. Neither chain ever reached an "exact" match. This is the first score of the chain against measured truth, & it is far below the 12-of-12 of the B13 smoke test, which used clean product shots of durable goods & the makers' own spec pages.

Identification is not the weak step: the brand was read correctly off YCB's turntable photos for 16 of 18 objects. Turning a correctly identified grocery product into a weight is.

Code: `eval/answer_keys/ycb_mass.py`, `ycb_products.csv`, `ycb_table2.csv`. Reproduce with `uv run python -m eval.answer_keys.ycb_mass --fetch-photos`, then `uv run --env-file .env python -m eval.answer_keys.ycb_mass --run` (paid on first run, free from cache after).

#### Setup

- **Answer key.** Mass in grams from Table 2 of the YCB paper (Calli et al. 2015), committed as `eval/answer_keys/ycb_table2.csv` (CC BY 4.0, attribution in `eval/answer_keys/README.md`). The paper does not name the scale or say whether food packages were weighed full; the numbers below show they were (soup: 305 g net on the label, 349 g measured).
- **Objects, fixed before any run.** 18 of the 77: the ten packaged foods (ids 1 to 10), two cleaners (bleach cleanser, Windex bottle), & six durable or stationery products that normally carry a maker's name (power drill, padlock, large & small marker, timer, Rubik's cube). `ycb_products.csv` gives a reason for every one of the 77. Left out: imitation fruit (8), generic housewares (13), hand tools & small hardware (12), raw-material & generic items (9), sets of pieces with no single mass (7), sports balls (6, made to a rule-book weight), soft or flat items with no scan (3), & the peg test.
- **Input photos.** YCB's own turntable photos. Each object's photo archive is about 1.5 GB, so only the first 25 MB of each was downloaded (a `.tgz` can be read from the front): about 450 MB of transfer in all, 134 MB kept. From the roughly nine photos that arrive, a fixed rule picks three from the side-on camera, spread around the turntable (`N1_51`, `N1_156` & `N1_249` or `N1_264`). Nobody chose the view where the logo shows. The object fills a small part of each 4272 x 2848 frame; photos were sent as they are, uncropped.
- **Size given to the chain.** The size printed in the YCB table. Two-number rows (cans, markers) were read as diameter x height.
- **Blocked sites.** The YCB project's own sites, which publish these masses. No chosen page in any trace comes from a YCB source.
- **The chain was called as it is**, `run_pipeline(query, blocked_domains=..., cache=...)`, with default settings. Nothing in `physest/search/` was edited. Two runs: on main `8f6897d` (the chain as merged in B13) & on main `1292fe6` (with B14's photo check & second reading).
- "Inside 1 std" means |estimate − measured| ≤ the estimate's own std.

#### Scoreboard

| | chain at `8f6897d` | chain at `1292fe6` (current) |
|---|---|---|
| brand identified | 16 of 18 | 16 of 18 (17 after the second reading: Master Lock) |
| best match "exact" | 0 | 0 |
| a mass returned | 4 of 18 | 11 of 18 |
| within 30% of measured | 2 | 5 |
| off by more than a factor of 2 | 2 | 5 |
| measured inside 1 std | 2 of 4 | 5 of 11 |
| measured inside 2 std | 2 of 4 | 10 of 11 |
| median absolute error, of those with a mass | 36% | 41% |
| mean absolute error, of those with a mass | 36% | 429% |
| cost | $0.67 (151 requests, 36 web searches) | $0.99 (219 requests, 52 web searches) |

"Inside 2 std: 10 of 11" is not good news. A near match carries a std of 50% of its own estimate, so an estimate twelve times too high (large marker: 193 ± 102 g against 16 g measured) still counts as inside 2 std. Against the truth those intervals are useless; the relative error is the number to read.

#### Every object, current chain (main `1292fe6`)

| object | identified as (brand / model) | match level | estimate | measured | error | in 1 std | in 2 std | cost | page used | failure reason / what happened |
|---|---|---|---|---|---|---|---|---|---|---|
| Chips can | Pringles / the Original | near | 156 ± 78 g | 205 g | −24% | yes | yes | $0.064 | candimensions.com | net weight 5.5 oz (156 g) from a page about can sizes; the scale also saw the can |
| Master chef can | Master Chef / Ground Coffee, NET WT 10.5 OZ (297 g) | near | 865 ± 432 g | 414 g | +109% | no | yes | $0.035 | ubereats.com | a 30.5 oz can; the photo check said "sibling" & the label's 10.5 oz was read correctly, but the larger can's weight was used unscaled |
| Cracker box | Cheez-It / Baked Snack Crackers | near | (none) | 411 g | | - | - | $0.054 | walmart.com | no weight extracted from any of 9 pages read |
| Sugar box | Domino / Premium Pure Cane Granulated, NET WT 1 LB (453 g) | near | (none) | 514 g | | - | - | $0.053 | walmart.com | no weight extracted from any of 9 pages read; the second reading "corrected" the right 1 lb box to a 3.5 oz sample carton |
| Tomato soup can | Campbell's / Tomato Soup | near | 305 ± 152 g | 349 g | −13% | yes | yes | $0.053 | campbells.com | net weight; the scale also saw the can |
| Mustard bottle | French's / Classic Yellow Mustard 40% More | near | (none) | 603 g | | - | - | $0.053 | wholeandnatural.com | the two pages with a weight were multi-bottle cases (7 lb & 10.7 lb), rightly rejected on size |
| Tuna fish can | StarKist / Chunk Light Tuna In Water | near | (none) | 171 g | | - | - | $0.057 | starkist.com | no weight extracted from any of 9 pages read; second reading changed 5 oz to a 3 oz can |
| Pudding box | Jell-O / Instant Pudding & Pie Filling Chocolate | near | 110 ± 55 g | 187 g | −41% | no | yes | $0.056 | amazon.com | the 3.9 oz box; 187 g on the scale fits the larger 5.9 oz box plus carton (not verified) |
| Gelatin box | Jell-O / Strawberry | near | 85 ± 43 g | 97 g | −12% | yes | yes | $0.044 | meijer.com | net weight 3 oz; the scale also saw the carton |
| Potted meat can | SPAM / Classic | none | (none) | 370 g | | - | - | $0.053 | kroger.com | no weight extracted from any of 9 pages read, though seven page titles say "NET WT 12 OZ (340g)"; second reading changed it to a 2 oz mini can |
| Bleach cleanser | Soft Scrub / Bleach | near | 306 ± 92 g | 1131 g | −73% | no | no | $0.064 | ontimesupplies.com | a carton of six 36 oz bottles (item weight 6.24 lb, which is itself too light for six); scaled by the volume ratio 0.11 |
| Windex bottle | Windex / Original | near | 757 ± 379 g | 1022 g | −26% | yes | yes | $0.057 | talotsing.com | today's 23 fl oz bottle; YCB's is an older, larger "23% free" bottle |
| Power drill | Black & Decker / LITHIUM | near | 989 ± 494 g | 895 g | +10% | yes | yes | $0.062 | ebay.com | a 12 V sibling model, tool only. FLAG: density check failed, but the fault is the YCB table's size (below) |
| Padlock | none, then Master Lock / SECURITY | near | 2722 ± 1361 g | 304 g | +795% | no | yes | $0.056 | globalindustrial.com | a set of 12 padlocks, 6 lb. FLAG: density check failed (37,119 kg/m³), yet the mass was still returned |
| Large marker | Expo / dry erase Low Odor Chisel | near | 193 ± 102 g | 16 g | +1120% | no | yes | $0.057 | webstaurantstore.com | shipping weight of a 12-pack. No flag raised |
| Small marker | Expo | near | 213 ± 107 g | 8 g | +2500% | no | yes | $0.057 | uline.com | "Unit Weight 0.47 lbs" of a pack. No flag raised |
| Timer | Marathon | near | (none) | 102 g | | - | - | $0.052 | marathonwatch.com | the maker's pages list no weight |
| Rubik's Cube | none | near | (none) | 94 g | | - | - | $0.058 | ebay.com | no logo visible in the three views; pages read were other makers' cubes |

The chain at `8f6897d` gave a mass for four objects: tomato soup 305 ± 152 g (−13%), gelatin box 95 ± 48 g (−2%), cracker box 113 ± 57 g (−72%, a 4 oz snack box taken for the full box) & bleach cleanser 472 ± 236 g (−58%, from a page that prints "1.04 lb" for a 36 oz bottle). Its full table is in the PR description. For the power drill it found four pages with weights (1.27 to 1.68 kg) & rejected them all on size, because the YCB table's size for the drill is wrong.

#### Why it fails

1. **Net weight in a title or a size line is usually not read as the product's weight.** Pages titled "Domino Sugar, 1 lb Box", "SPAM Classic, NET WT 12 OZ (340g)" or "French's Mustard, 20 oz" came back as "no weight found". When the same fact sat in a labelled line ("Net Weight 10.75 oz (305g)", "Weight: 3 Ounces") it was read. On pages for four of the objects a size such as "20 oz" was dropped as a capacity "in an unknown volume unit". This accounts for most of the seven objects with no mass. It is also the cheapest thing to fix, & for three objects the describe step had already read the net weight off the label in the photo (coffee 297 g, sugar 453 g, &, in the earlier run, soup 305 g).
2. **Pack & case pages.** Grocery & office-supply listings are often for 4, 12 or 24 units. The size check caught the mustard cases; with no size on the page, nothing caught the 12 markers or the 12 padlocks. The density check flagged the padlock (37,000 kg/m³) but only as a note beside a mass that was still returned.
3. **No page had usable dimensions, so nothing could be "exact".** Grocery pages do not list package size. Every mass therefore came out as a near match with a 50% std, however right or wrong.
4. **The second reading made things worse for three objects.** Given the measured size, it replaced a correctly read size with a smaller one it reasoned its way to: the 1 lb sugar box became a 3.5 oz sample, the 12 oz SPAM a 2 oz mini can, the 5 oz tuna a 3 oz can. It did recover the padlock's maker.
5. **Different sizes of one product look the same.** Master Chef 10.5 oz against 30.5 oz, Jell-O 3.9 oz against 5.9 oz, Soft Scrub by the bottle against by the carton. The photo check called these "sibling", correctly, but a sibling's weight is then used as it is unless both sizes are known.

#### Old products & the answer key itself

YCB's objects were bought around 2014. Where that seems to explain a result:

- **Windex bottle (−26%).** The label reads "23% FREE", a promotional bottle larger than today's 23 fl oz one. 1,022 g on the scale fits about 32 fl oz of liquid plus the bottle. The chain found the right product at today's size. This miss is the product having changed, not the chain.
- **Master chef can (+109%).** The can in the photo is 10.5 oz. Every listing the search found is the 30.5 oz can; the small can does not appear to be sold online now.
- **Mustard bottle (no mass).** "40% MORE" is another promotional size.
- **Chips can.** Pages give 147 g, 149 g, 156 g & 158 g for "the Original": the can's contents have changed over the years.
- **Power drill.** An older model than any found; the chain used a current 12 V sibling.

Two things about the answer key matter as much as age:

- **The scale saw contents plus packaging; a product page gives net weight.** On the three clean food hits the chain reads 12% to 24% low for exactly that reason (soup −13%, gelatin −12%, chips −24%). Perfect lookup of net weight would still under-read: 453 g net for 514 g of sugar box (−12%), 297 g for 414 g of coffee can (−28%). An estimate of package weight would need adding.
- **The YCB table's size for the power drill is wrong** (35 x 46 x 184 mm; the photo shows an ordinary drill about 20 cm tall). That one row made the old chain reject every drill page & made the current chain raise a false density alarm. The table's nine-hole peg test size is also wrong, as noted in `docs/answer_keys.md`. YCB sizes should not be trusted as measured sizes without a look.

#### Limits

- **18 objects, 12 of them groceries.** The result says most about packaged food, which the chain was not built on. The six durable goods did no better (one usable mass, the drill).
- **Harder photos than a product shot, by design:** the object is small in the frame & the three views are whatever the rule picked, so a label can face away. Cropping to the object would probably help identification; it was not tried, to keep the input untouched.
- **One run per chain.** Model calls are cached, so a rerun repeats the result; a fresh run would differ in which pages search returns.
- **Not a clean before-&-after of B14.** The two runs share cached describe calls but searched at different times.
- Nothing was tuned on these objects. If the chain is changed in response, YCB stops being a clean test of it.

#### What this suggests next

1. Read net weight from titles & size lines ("1 lb Box", "NET WT 12 OZ (340g)", "20 oz"), & accept the net weight the describe step reads off the label as a candidate. Mark it as net, & add a packaging allowance with its own uncertainty.
2. Detect pack & case listings ("12/Pack", "Pack of 24", "6/Carton", "Set") & divide or reject. When the density check fails, do not return the mass.
3. Stop the second reading from overriding a size that is printed on the object.
4. Make the std of a near match depend on why it is near. "Same product, no size on the page" & "a different size of the product" should not both be 50%.
5. Score the learned estimator on these same 18 objects (it needs only a photo & the size), to see whether it should be preferred whenever the match is not exact.


### B23: center of mass & rotational inertia from the object's real shape (2026-12-20)

**Question.** The scene builder treats every object as a uniform box with its mass in the middle. The real pipeline starts from a 3D scan at true scale. If we compute the center of mass & the inertia from the scanned shape instead, assuming the object has the same density everywhere, how close do we get on real objects, & how wide should the uncertainty be?

**Short answer.**

- On real scan meshes, the shape-based center of mass is typically twice as close as the box center: median error 2.4% of the object's longest side against 4.7%. It helps the typical object, not the worst ones: the 90th-percentile error is 14.8% against 15.3%, & on about a third of objects the box center was closer.
- Inertia from the shape, given the right mass, has a median error of 9% against 23% to 27% for a uniform box. A uniform box overstates inertia on almost every real household object (HILO: by 43% at the median).
- The uniform-density assumption is the error, not the arithmetic. Our mesh code matches the volumes listed for 253 HILO scans to within 1% on 99% of them.
- **Every center of mass & inertia "truth" below is X-ray-derived, not measured.** Nobody balanced or swung these objects. We found no dataset of measured inertia for real objects, so inertia is validated only as geometry given mass, & against an X-ray reconstruction.
- The honest std turned out wider than the first fit said. The shipped numbers: center of mass std = 8% of the side along the longest side & 5% along the others; inertia std = 28% of its value, before the mass uncertainty is added.

Code: `physest/geometry/` (see its README). Checks: `python -m physest.geometry.xden_check` & `python -m physest.geometry.hilo_check`.

#### What was compared

XDen-1K gives each object as a grid of 1.6 mm cells with a density reconstructed from two X-rays. Its density-weighted center is the X-ray-derived center of mass. 828 objects are usable (the loader drops 54 whose files disagree on size). Predictors, all from shape alone:

| name | what it is |
|---|---|
| box center | the center of the bounding box. Today's default. |
| shape (grid) | centroid of the grid's filled cells, with sealed hollow spaces filled in, all at one density. |
| material (grid) | centroid of the filled cells only. Shown for reference. |
| mesh | the dataset's own scan mesh, run through `physest.geometry.mass_properties`. This is what the real pipeline would have. |

Rules, fixed in code before any report-half object was scored (commit `b83e9e4`): objects are split into a fit half & a report half by a hash of their id (414 each). Anything fitted uses the fit half; every score below is from the report half. Error is divided by object size: per-axis error by the side along that axis, 3D distance by the longest side. Meshes are 16 MB each, so they were fetched for a fixed random sample of 150 report-half objects (2.4 GB), chosen before scoring.

#### Center of mass (truth: X-ray-derived, not measured)

Report half, real scan meshes, 150 objects. This is the row to believe.

| predictor | 3D error / longest side: median | mean | 90th pct | median, mm | per-axis error / side: median | mean |
|---|---|---|---|---|---|---|
| box center (of the mesh) | 4.7% | 6.7% | 15.3% | 5.7 | 1.9% | 4.2% |
| **mesh** | **2.4%** | 5.2% | 14.8% | 3.0 | 1.3% | 3.2% |
| shape (grid), same objects | 1.6% | 3.3% | 9.2% | 2.0 | 0.4% | 1.5% |

Report half, grid-based, all 414 objects.

| predictor | 3D error / longest side: median | mean | 90th pct | median, mm | per-axis error / side: median | mean |
|---|---|---|---|---|---|---|
| box center | 4.7% | 6.6% | 14.9% | 5.7 | 1.6% | 3.8% |
| shape (grid) | 1.5% | 3.2% | 9.3% | 2.0 | 0.3% | 1.5% |
| material (grid) | 1.5% | 3.4% | 10.1% | 2.0 | 0.3% | 1.6% |

Why the mesh row is worse than the grid row, & why it is still the honest one. The grid's filled cells already show where the material is. A half-full bottle's grid holds the liquid & little else, so its "shape" centroid lands on the liquid. A scan of the same bottle shows a closed bottle, & its centroid is mid-height. In the fit half one such bottle was off by 37% of its length from the mesh & 3% from the grid. The grid row is therefore a best case that a surface scan cannot reach. The mesh row also carries any misalignment between the scan & the X-ray grid, which is the dataset's, not ours; we cannot separate the two.

Counted after scoring, as description only: the mesh centroid was closer to the truth than the box center on 100 of the 150 objects.

By category (grid-based shape, 3D error / longest side; categories with at least 8 report-half objects; truth: X-ray-derived, not measured). There are too few meshes per category for a mesh version of this table.

| category | objects | box center: median | mean | shape (grid): median | mean |
|---|---|---|---|---|---|
| Bottle | 23 | 6.4% | 6.6% | 1.6% | 2.1% |
| Box | 9 | 1.6% | 1.7% | 0.3% | 0.8% |
| Clip | 11 | 3.0% | 6.7% | 0.4% | 1.9% |
| Cup | 23 | 7.9% | 7.5% | 1.7% | 1.9% |
| Doll | 16 | 7.2% | 7.9% | 2.3% | 3.5% |
| Hammer | 11 | 15.8% | 16.8% | 6.2% | 8.2% |
| Jar | 8 | 3.2% | 4.3% | 2.7% | 3.3% |
| Plate | 8 | 1.1% | 2.6% | 0.5% | 0.9% |
| Pliers | 15 | 3.4% | 4.4% | 5.9% | 5.1% |
| Scissors | 13 | 4.2% | 4.8% | 15.3% | 12.6% |
| Screwdriver | 22 | 14.0% | 14.1% | 8.5% | 8.1% |
| Spoon | 10 | 9.1% | 9.2% | 1.2% | 5.5% |
| Toy | 18 | 5.8% | 7.3% | 1.0% | 1.6% |
| other (104 categories) | 227 | 3.9% | 5.7% | 1.2% | 2.3% |

Shape is **worse** than the box center for scissors & pliers: light plastic handles take up much of the shape while the metal carries the mass, so the uniform-density centroid is pulled toward the handles. Hammers & screwdrivers improve but stay 6% to 8% off. These are the objects where the material would have to be known per part.

43 of the 414 report-half objects have a single density in the dataset's reconstruction, which makes the grid-based shape exactly right for them by construction. Without them the grid-based shape row reads 1.9% median & 3.6% mean (371 objects) instead of 1.5% & 3.2%.

#### Inertia (truth: X-ray-derived, not measured)

Ixx, Iyy & Izz about the center of mass, along the dataset's axes, given the X-ray-derived mass. So this isolates how the mass is spread, not how much there is.

| predictor | objects | median predicted / truth | abs error: median | mean | 90th pct |
|---|---|---|---|---|---|
| uniform box, grid bounding box | 414 | 1.26 | 27.0% | 38.9% | 92.2% |
| shape (grid) | 414 | 1.00 | 3.4% | 8.8% | 27.6% |
| uniform box, mesh bounding box (computed after scoring) | 150 | 1.22 | 23.3% | 34.8% | - |
| **mesh** | 150 | 0.94 | 9.3% | 15.9% | 40.2% |
| shape (grid), same objects | 150 | 1.00 | 3.7% | 9.4% | 28.3% |

The mesh reads 6% low at the median. The same best-case caveat applies to the grid rows.

In use, the mass error dominates: inertia is mass times a shape factor, so a mass known to a factor of 1.5 gives an inertia no better than that, whatever the shape code does.

**Search for measured inertia data.** A brief search found no dataset of measured inertia tensors of real everyday objects. The nearest: Nadeau et al. (arXiv 2302.06685), 20 workshop tools with "ground truth inertial parameters" built from community CAD files, with no statement that anything was measured; a Mendeley trifilar-pendulum set (zww548rfbn) that measures a few test bodies of known shape to validate a rig; & Blaha et al. (arXiv 2503.13137), a method for measuring inertia from a throw, not a dataset. So inertia here is validated as geometry given mass (exact on shapes with textbook answers) & against X-ray-derived values, never against a measurement.

#### How wide the std has to be

The std attached to each estimate is the root-mean-square error measured on the fit half, as a fraction of the side (center of mass) or of the value (inertia).

| fitted on (fit half only) | objects | center of mass, longest side | other sides | inertia |
|---|---|---|---|---|
| grid-based shape (first pass) | 414 | 0.049 | 0.018 | 0.17 |
| real scan meshes (second pass, shipped as 0.08, 0.05 & 0.28) | 140 | 0.079 | 0.051 | 0.28 |

The longest side gets its own number because density differences mostly run along an object's length (head & handle).

What happened, in order, because the rules said "score once":

1. **First pass.** The spread was fitted on the grid-based shape & the report half was scored once (commit `b83e9e4`). On the grid-based rows it behaved as fitted. On the 150 real meshes it was too narrow.
2. **Second pass.** Meshes for a fixed random sample of 140 fit-half objects were fetched (2.2 GB more), the spread was refitted on those, & coverage on the report half was computed again. The refit used fit-half objects only, but the decision to refit came from seeing report-half coverage, so the second-pass coverage is not a clean first look. The error tables above are identical in both passes; only the std, & so the coverage, changed.

Share of report-half errors within 1 & 2 std (a bell curve would give 68% & 95%; truth: X-ray-derived, not measured):

| prediction | std used | within 1 std | within 2 std |
|---|---|---|---|
| center of mass, mesh (150) | first pass | 65.6% | 80.7% |
| center of mass, mesh (150) | shipped | 84.9% | 94.0% |
| center of mass, shape (grid) (414) | first pass | 84.1% | 93.7% |
| center of mass, shape (grid) (414) | shipped | 94.5% | 99.0% |
| inertia, mesh (150 x 3 axes) | first pass | 68.9% | 81.8% |
| inertia, mesh (150 x 3 axes) | shipped | 78.9% | 88.9% |
| center of mass, box center with today's default std (0.144 x side) | - | 94.8% | 99.7% |

Reading it: the errors are far from bell-shaped. Most objects are nearly uniform & a few are badly off, so a std that is right at 2 std (94%) is too wide at 1 std (85%). No single Gaussian fixes both; we chose to be right in the tails. Inertia still falls short at 2 std (89%). Today's default (mean at the box center, std 14.4% of the side) is much wider than it needs to be: 95% of errors already fall inside 1 std.

#### HILO: volume, & box inertia against real-shape inertia

HILO has 253 scanned household objects (toys, kitchen tools, containers) with a weighed mass. All 253 "simplified" scans (10,000 vertices each, 87 MB in total) were fetched by range request. Rule set beforehand: every object is included. 239 meshes were watertight & integrated exactly; 14 had defects & went through the voxel fill.

| quantity | 5th / 25th / median / 75th / 95th percentile |
|---|---|
| mesh volume / listed volume | 0.998 / 0.999 / 1.000 / 1.000 / 1.000 |
| mesh bounding box / listed size, per side | 0.993 / 1.000 / 1.000 / 1.001 / 1.002 |
| share of the bounding box the object fills | 0.05 / 0.19 / 0.40 / 0.51 / 0.72 |
| uniform-box inertia / real-shape inertia, per axis | 0.94 / 1.20 / 1.43 / 1.71 / 2.28 |
| same, each object's worst axis | 1.05 / 1.46 / 1.73 / 1.99 / 2.76 |
| shape centroid to box center, as a share of the longest side | 0.004 / 0.018 / 0.055 / 0.094 / 0.177 |

- Volume is within 1% of the listed value for 99% of objects & within 5% for all. The worst are the colander (2.2% high, voxel fill) & a cookie pan (1.8%). The listed volume was itself computed from a scan (probably the full-resolution one), so this checks our reader & arithmetic on real scans; it is not a measured volume. The 14 voxel-filled meshes were within 0.7% except the colander.
- A uniform box overstates inertia on 93% of axes, by more than 25% on 69% of them, & by more than double on 11%. The typical household object fills only 40% of its bounding box, & the missing material is at the corners, where it would have counted most. Worst cases: hand rake (4.9 times), pizza cutter (4.5), dish brush (3.9).
- The shape centroid is more than 5% of the longest side from the box center for 53% of objects. Both sides of these two comparisons assume uniform density; they show what the shape changes, not whether uniform density is right. HILO has no center of mass or inertia labels.

#### Does it help pushing? The C3 rows, rerun with real offsets

The scene builder now uses `com_z` & the three inertia values when an estimate has them (`scenes.shape.object_from_mesh` fills them from a mesh; collision stays the bounding box). To see what the shape-based center of mass buys in the C3 pushing task, the "center of mass assumed centered" rows were rerun with real offsets (`uv run python -m payoff.shape_com`).

The first C3 slice drew the true center of mass uniformly within a quarter of the box's size. That was a guess, & real objects are much closer to centered. Here each episode takes one of the 150 report-half XDen-1K objects with a scored mesh & gives the 12 x 8 x 6 cm pushing box that object's center of mass as a fraction of its size (longest side to the 12 cm side, middle side to the 8 cm side). Truth is the X-ray-derived center of mass (not measured); "shape" is the scan-mesh centroid; "center" is the box center. Everything else is the first slice's setup. Rules fixed before the run (commit `ef9acbe`): 300 episodes, every object twice, six conditions, one planning world from the means. It took 4.7 minutes.

| center-of-mass offset, as a share of the side | median | mean | root mean square |
|---|---|---|---|
| real objects, from the box center (X-ray-derived) | 1.8% | 4.2% | 6.8% |
| real objects, left over after the shape prediction | 1.1% | 3.3% | 6.1% |
| first C3 slice (uniform within a quarter of the side) | 12.5% | 12.5% | 14.4% |

Final distance from the target, 300 episodes, brackets are 95% bootstrap intervals:

| planning world built from | open-loop: mean error, cm | within 2 cm | closed-loop: mean error, cm | within 2 cm |
|---|---|---|---|---|
| true parameters (upper bound) | 1.2 [1.1, 1.3] | 85% | 0.6 [0.5, 0.7] | 96% |
| center of mass: box center (default); mass & friction true | 7.0 [6.2, 7.9] | 33% | 1.8 [1.5, 2.2] | 75% |
| center of mass: from shape (B23); mass & friction true | 6.9 [6.1, 7.7] | 28% | 1.7 [1.5, 2.0] | 73% |
| center of mass: true; mass x1.5, friction +-0.2 | 24.6 [22.2, 27.3] | 2% | 20.5 [17.6, 23.6] | 11% |
| center of mass: box center (default); mass x1.5, friction +-0.2 | 22.9 [20.6, 25.3] | 1% | 18.3 [15.7, 21.1] | 11% |
| center of mass: from shape (B23); mass x1.5, friction +-0.2 | 24.1 [21.7, 26.7] | 2% | 19.4 [16.7, 22.4] | 9% |
| (not pushing at all) | 25.2 | 0% | 25.2 | 0% |

Paired difference, box center minus shape (positive = shape is better): mass & friction true, 0.1 cm [-0.9, 1.2] open-loop & 0.1 cm [-0.3, 0.5] closed-loop. With mass x1.5 & friction +-0.2: -1.2 cm [-3.2, 0.8] & -1.1 cm [-3.2, 0.9].

**Reading it: in this task the shape-based center of mass buys nothing measurable.** Three reasons, the last two worked out after the run as description:

1. With real offsets, a centered guess costs 5.8 cm open-loop (7.0 against 1.2), not the 10 cm of the first slice, & 1.2 cm closed-loop.
2. The shape prediction halves the typical belief error on this box (median 5.7 mm from the box center, 2.7 mm from the shape), but it helps some objects & hurts others. Where the shape was closer than the box center (158 episodes) the push error fell by 2.5 cm; where it was further (82 episodes) it rose by 3.6 cm. Net: nothing.
3. The task is extremely sensitive: even episodes whose believed center of mass was within 1 mm of the truth ended 3.1 to 3.4 cm off, against 1.2 cm with the exact value. An open-loop two-push plan amplifies tiny errors, so this benchmark cannot resolve a center of mass that is "better but not exact".

Once mass & friction are wrong at the learned estimator's level, the center of mass does not matter at all: even the true one gives 24.6 cm, no better than the default's 22.9.

Not tested here: inertia (the "real" box in this experiment is still a uniform box, so shape-based inertia had nothing to win), `com_z` (a flat pushing task does not feel it; tipping would), & objects whose collision shape is not a box.

#### Limits

- **No measured truth.** Center of mass & inertia are checked against an X-ray reconstruction only. If that reconstruction smooths real density differences, every error & spread here is too small. The dataset's own notes say its metal densities are unreliable.
- **The best row is not reachable.** The grid-based rows know where the material is; a scan does not. Use the mesh rows.
- **Small mesh samples.** 150 report-half & 140 fit-half meshes; no per-category mesh scores.
- **Thin sides.** The X-ray cells are 1.6 mm. Along a side a few cells thick, the measured error (about 0.4 mm at the median) is at the truth's own resolution, so the 5% figure for the shorter sides is partly noise in the truth.
- **Heavy tails.** The std is honest on average & at 2 std, not at 1 std. A planner that samples from it as a bell curve will spread typical objects too wide & still miss the scissors.
- **XDen meshes are not plain scans.** They are split into material parts & some include inner walls, so they are a stand-in for the pipeline's scan, not the same thing.
- **Which objects.** XDen-1K is hand-sized tools, bottles, cups & toys; nothing here covers furniture or soft objects.
- **Second pass.** As said above, the shipped spread's coverage is not a clean first look.
- **Download.** 4.8 GB of the approved 5 GB were used for XDen-1K meshes; 87 MB for HILO.

#### What this suggests next

1. For pushing, shape-based center of mass is not where the gain is: mass & friction errors dominate, then re-planning (closed loop) removes most of what a centered guess costs. Shape-based inertia & `com_z` need a task that feels them (spinning an object in place, tipping, lifting) before any claim about their value.
2. The remaining error is material, not shape. A per-part material guess (metal blade, plastic handle) is the lever for hammers, scissors & screwdrivers; the describe step already names materials.
3. Containers need their fill level: the worst misses were bottles & cups with something inside. B26 (containers) owns that.
4. A non-Gaussian std (two components: "nearly uniform" & "not") would fit the errors better than any single number, if the estimate format ever allows it.


### B25: bounciness (coefficient of restitution): a sourced table, a simulator mapping & a held-out check (2026-12-20)

**Plain summary.** Restitution is how much of its speed an object keeps when it bounces (0 = lands dead, 1 = bounces back to where it fell from). Three things were built & checked. (1) A table of published values, like the friction table. (2) A way to make MuJoCo, which has no restitution setting, produce a chosen bounce. (3) A test of the table against measured bounces it never saw. **The simulator mapping works. The table does not: on the held-out bounces it is about twice as wrong as ignoring the material & always answering "0.74, give or take 0.26".** The recommendation is not to carry a looked-up restitution per object.

#### Why a lookup was unlikely to work

Restitution belongs to two bodies, not one material, & also changes with impact speed, size, shape, wall thickness & temperature. The table shows this by itself. Two rows from **one** lab about the same pair differ by 0.05; two rows from **different** sources about the same pair differ by 0.31, on a scale that runs from 0 to 1:

| Two published rows that share | typical gap in e | row pairs |
|---|---|---|
| the exact pair, within one source | 0.046 | 28 |
| the exact pair, two different sources | 0.311 | 15 |
| a material, different surfaces of one kind | 0.188 | 175 |
| a material, anything | 0.195 | 232 |
| nothing at all (any two rows) | 0.295 | 1,596 |

Steel on steel is published as 1.00 (3 mm bearing balls), 0.95 (a 16 mm ball on a hardened plate), 0.64 to 0.72 (the same ball on mild steel), 0.60 to 0.70 (a vendor page) & "below 0.55" (a 30 mm sphere on a structural steel wall at speed). All are right for their own test. Knowing the pair narrows the answer about as much as knowing nothing does.

#### 1. The table (`physest/materials/restitution*.csv`, `restitution.py`, `RESTITUTION.md`)

59 published values for pairs of bodies (57 used) from 8 sources that were opened & read, each with the source's wording, the geometry & whatever conditions the source states. 52 of the 59 are small spheres; 41 state neither a speed nor a drop height. `restitution_estimate(material, against=None)` answers in the shared estimate format from five tiers (exact pair, same surface kind, material only, family-derived, wide default), with a std never below the table's own measured disagreement at that level.

Of the 55 materials: 20 answer from their own rows, 11 from a family, **24 get the default** (paper, cardboard, fabric, leather, cork, ceramic, wood panels, carpet & others; no source was found that reports a rebound for them). A typical answer is ± 0.15 to 0.19; the default is 0.74 ± 0.255.

#### 2. Making MuJoCo bounce (`scenes/restitution.py`, documented in `scenes/README.md`)

A MuJoCo contact is a spring & a damper acting while two shapes overlap. With a constant impedance & the direct `solref = (-stiffness, -damping)` format, the bounce depends only on the damping ratio, by the formula for a spring-damper that can push but not pull. `bounce_contact(e, timestep)` returns the settings; `drop_test` measures the result.

Dropping a 4 cm ball 30 cm with a well-resolved contact (2 ms long, 0.02 ms step):

| Target e | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| achieved | 0.085 | 0.190 | 0.291 | 0.494 | 0.696 | 0.899 |

At time steps a scene would use (10 steps per contact, corrected for the impact speed; mean / worst error over 11 nearby drop heights; dent = how far the ball sinks into the floor during the impact):

| Step | Drop | target 0.2 | target 0.5 | target 0.8 | dent |
|---|---|---|---|---|---|
| 0.5 ms | 2 cm | −0.03 / −0.06 | −0.02 / −0.04 | −0.01 / −0.02 | 1 mm |
| 0.5 ms | 30 cm | −0.01 / −0.05 | −0.00 / −0.04 | +0.00 / +0.02 | 3 mm |
| 2 ms | 30 cm | −0.02 / −0.05 | −0.01 / −0.04 | +0.00 / +0.02 | 10 to 15 mm |
| 5 ms (the scene builder's) | 2 cm | −0.05 / −0.12 | −0.02 / −0.05 | −0.01 / +0.06 | 7 to 9 mm |
| 5 ms (the scene builder's) | 30 cm | −0.03 / −0.06 | −0.02 / −0.04 | −0.01 / −0.02 | 27 to 36 mm |

What was found:

- The mapping hits the target to within about 0.02 when the contact is well resolved, & within about 0.06 at 10 steps per contact. It does not depend on mass (1 g, 100 g & 10 kg agree to three digits).
- The usual textbook formula is wrong for this kind of contact: settings built with it for a target of 0.10 bounce at 0.25.
- **It breaks on the time step.** A contact needs about 10 steps (0.44 for a 0.5 target at 5 steps, 0.29 at 2). At the scene builder's 5 ms step that is a 50 ms contact, during which a ball arriving at 2.4 m/s sinks about 3 cm into the table. The bounce height comes out right & the motion in between does not. A dent near 1 mm needs a step near 0.2 to 0.5 ms, i.e. 10 to 25 times more simulation steps.
- It breaks on slow impacts with long contacts: uncorrected, a 0.2 target at 5 ms does not bounce at all from 30 cm, because the dent is deeper than the rebound. The correction is exact at one impact speed only.
- It describes a square-on hit only. A box landing flat matches the ball (0.48 for a 0.5 target); the same box tilted 20° rebounds to 0.26, because the edge hit turns falling speed into spin.
- MuJoCo's default contact gives no visible bounce on a drop. The scene builder is unchanged & still uses that default.

Not checked: resting contact & stacks under these settings, friction during the impact, spinning objects, object-on-object impacts.

#### 3. The held-out check (`eval/answer_keys/restitution*.{py,csv,md}`)

**How honest this test is.** The rules, the cases, the mapping & the script were committed (`565faaa`) before the script was run on the real table, & it was run once; the tables below are that run, unedited, & nothing was changed afterwards. But the held-out numbers had been read while searching for data, before the rules were written, so this is weaker than a sealed test. No dataset of measured restitution for identified everyday objects was found: IDPP's "elasticity" clips are unidentified balls in online videos, & its `gt_restitution` key holds friction. What was found is 21 drop tests of balls from 3 sources (a school lab report, a conference paper, an unreviewed preprint) & one value fitted to a tossed cube. 17 of the 21 are hollow, inflated or layered balls. This is the wrong kind of object for a tabletop robot & it is all there is.

**Headline: every directly measured case**

| Estimator | n | mean abs error | bias | inside 1 std (95% range) | inside 2 std (95% range) |
|---|---|---|---|---|---|
| table | 21 | 0.197 | -0.018 | 12/21 (37% to 76%) | 20/21 (77% to 99%) |
| table's wide default (0.74 ± 0.255) | 21 | 0.102 | +0.051 | 19/21 (71% to 97%) | 21/21 (85% to 100%) |
| flat guess (0.5 ± 0.289) | 21 | 0.214 | -0.189 | 16/21 (55% to 89%) | 21/21 (85% to 100%) |
| table without the vendor page | 21 | 0.237 | -0.110 | 10/21 (28% to 68%) | 19/21 (71% to 97%) |
| table, primary measurements only | 21 | 0.237 | -0.110 | 9/21 (24% to 63%) | 19/21 (71% to 97%) |

**Object kind: solid**

| Estimator | n | mean abs error | bias | inside 1 std (95% range) | inside 2 std (95% range) |
|---|---|---|---|---|---|
| table | 4 | 0.167 | -0.073 | 3/4 (30% to 95%) | 4/4 (51% to 100%) |
| table's wide default (0.74 ± 0.255) | 4 | 0.107 | +0.074 | 4/4 (51% to 100%) | 4/4 (51% to 100%) |
| flat guess (0.5 ± 0.289) | 4 | 0.166 | -0.166 | 3/4 (30% to 95%) | 4/4 (51% to 100%) |

**Object kind: structured**

| Estimator | n | mean abs error | bias | inside 1 std (95% range) | inside 2 std (95% range) |
|---|---|---|---|---|---|
| table | 17 | 0.204 | -0.005 | 9/17 (31% to 74%) | 16/17 (73% to 99%) |
| table's wide default (0.74 ± 0.255) | 17 | 0.101 | +0.046 | 15/17 (66% to 97%) | 17/17 (82% to 100%) |
| flat guess (0.5 ± 0.289) | 17 | 0.225 | -0.194 | 13/17 (53% to 90%) | 17/17 (82% to 100%) |

**By lookup tier (table only, direct cases)**

| Tier | n | mean abs error | mean rel error | bias | inside 1 std | inside 2 std |
|---|---|---|---|---|---|---|
| 1 | 8 | 0.132 | 19% | +0.089 | 7/8 (88%) | 8/8 (100%) |
| 2 | 4 | 0.339 | 44% | -0.339 | 0/4 (0%) | 3/4 (75%) |
| 3 | 7 | 0.171 | 28% | -0.035 | 4/7 (57%) | 7/7 (100%) |
| 5 | 2 | 0.260 | 66% | +0.260 | 1/2 (50%) | 2/2 (100%) |

Rank correlation between the table's guess & the truth: **+0.06** (1 would mean the table puts the cases in the right order; 0 means it does not order them at all).

By the rule fixed beforehand, the table is **worse** than its own default (error 0.197 against 0.102). Its uncertainty is not shown to be overconfident (20 of 21 truths inside 2 std), which only says the error bars are wide enough to cover a wrong answer.

What went wrong, case by case:

- **The same material pair gives opposite answers depending on which body is the ball.** "Rubber against a hard surface" in the table is a glass ball landing on a rubber block (0.37 to 0.46, one lab). A golf ball or tennis ball landing on steel, tile or wood measured 0.68 to 0.89. Those four cases (all of tier 2) are far too low, by 0.26 to 0.48, & none is inside 1 std. A material name does not say which body is small & which is the slab.
- **Lab spheres bounce more than real objects.** A glass marble on concrete measured 0.66; the table says 0.85 from millimetre-sized spheres.
- **The exact-pair tier was the table's best (error 0.132, 8 cases) & still lost to the default on those same 8 cases (0.081; this comparison was computed after the run, to explain it).** All 8 exact-pair answers (rubber, steel & wood on concrete, rubber on rubber) rest on the one uncited vendor page & no other source. Taking that page out makes the table worse (0.237), not better, because the cases then fall to wider tiers.
- **The one box on a table is the largest miss.** For a 10 cm acrylic cube tossed on a wooden table the fitted restitution is 0.125; the table's exact-pair answer (angular wood particles on an acrylic plate) is 0.62 ± 0.19, which is 2.6 std away. That paper also reports that simulators reproduce such near-inelastic impacts well & that MuJoCo "exhibited more elastic behavior, though this was accompanied by softer impacts and larger penetration depths", which matches the dent problem measured in part 2.

**Every case**

| Case | kind | asked as | tier | truth | table | error | stds off |
|---|---|---|---|---|---|---|---|
| range golf ball on concrete (bennett2005) | structured | rubber / concrete | 1 | 0.858 | 0.900 ± 0.188 | +0.042 | 0.2 |
| tennis ball on concrete (bennett2005) | structured | rubber / concrete | 1 | 0.712 | 0.900 ± 0.188 | +0.188 | 1.0 |
| billiard ball on concrete (bennett2005) | solid | - / concrete | 3 | 0.804 | 0.500 ± 0.169 | -0.304 | 1.8 |
| hand ball on concrete (bennett2005) | structured | rubber / concrete | 1 | 0.752 | 0.900 ± 0.188 | +0.148 | 0.8 |
| wooden ball on concrete (bennett2005) | solid | wood / concrete | 1 | 0.603 | 0.475 ± 0.188 | -0.128 | 0.7 |
| steel ball bearing on concrete (bennett2005) | solid | steel / concrete | 1 | 0.597 | 0.550 ± 0.188 | -0.047 | 0.2 |
| glass marble on concrete (bennett2005) | solid | glass / concrete | 3 | 0.658 | 0.846 ± 0.225 | +0.188 | 0.8 |
| ball of rubber bands on concrete (bennett2005) | structured | rubber / concrete | 1 | 0.828 | 0.900 ± 0.188 | +0.072 | 0.4 |
| hollow, hard plastic ball on concrete (bennett2005) | structured | - / concrete | 3 | 0.688 | 0.500 ± 0.169 | -0.188 | 1.1 |
| golf ball on steel plate (haron2012) | structured | rubber / steel | 2 | 0.894 | 0.415 ± 0.188 | -0.479 | 2.5 |
| table tennis ball on steel plate (haron2012) | structured | - / steel | 3 | 0.792 | 0.700 ± 0.153 | -0.092 | 0.6 |
| hockey ball on steel plate (haron2012) | structured | - / steel | 3 | 0.647 | 0.700 ± 0.153 | +0.053 | 0.3 |
| cricket ball on steel plate (haron2012) | structured | cork / steel | 5 | 0.609 | 0.740 ± 0.255 | +0.131 | 0.5 |
| table tennis ball on wood plate (haron2012) | structured | - / wood | 3 | 0.758 | 0.620 ± 0.159 | -0.138 | 0.9 |
| golf ball on wood plate (haron2012) | structured | rubber / wood | 2 | 0.675 | 0.415 ± 0.188 | -0.260 | 1.4 |
| hockey ball on wood plate (haron2012) | structured | - / wood | 3 | 0.386 | 0.620 ± 0.159 | +0.234 | 1.5 |
| cricket ball on wood plate (haron2012) | structured | cork / wood | 5 | 0.350 | 0.740 ± 0.255 | +0.390 | 1.5 |
| tennis ball on concrete (chanda2026) | structured | rubber / concrete | 1 | 0.763 | 0.900 ± 0.188 | +0.137 | 0.7 |
| tennis ball on ceramic tile (chanda2026) | structured | rubber / ceramic | 2 | 0.744 | 0.415 ± 0.188 | -0.329 | 1.7 |
| tennis ball on wooden board (chanda2026) | structured | rubber / wood | 2 | 0.705 | 0.415 ± 0.188 | -0.290 | 1.5 |
| tennis ball on rubber mat (chanda2026) | structured | rubber / rubber | 1 | 0.642 | 0.940 ± 0.188 | +0.298 | 1.6 |
| 10 cm acrylic cube on wooden table (acosta2021) (fitted) | solid | acrylic / wood | 1 | 0.125 | 0.620 ± 0.188 | +0.495 | 2.6 |

#### Verdict

1. **Do not carry a looked-up restitution per object.** The table is worse than a constant on the only measured bounces that could be found, it cannot order them, & it has no entry at all for 24 of the 55 materials, which include most of what sits on a table. The friction table earned its place by beating its default on held-out data; this one did not.
2. **For slow pushing, restitution does not matter.** The pusher & the object stay in contact; nothing separates & nothing rebounds. Parts A & C of this project are in that regime, so leaving MuJoCo's default no-bounce contact in place costs nothing there.
3. **It matters when something arrives fast & can leave again:** an object dropped or released from a height, a toss, a strike, something knocked off the table onto the floor, & how long a placed object takes to settle. Even there the outcome for a box-like object depends at least as much on which corner lands first as on the coefficient (0.5 became 0.26 for a tilted box in simulation).
4. **If a task needs bounce, measure it from the motion, don't look it up.** One number per object & surface, started from a wide prior & fitted from an observed drop or toss, is the kind of thing Part A's calibration is for. The lookup can supply the prior's width (about ± 0.26) & nothing more.
5. **Simulating it has a price.** A believable bounce in MuJoCo needs a time step about 10 to 25 times smaller than the scene builder's 5 ms.

What is uncertain, plainly:

- What prior to start from. Balls measured 0.35 to 0.89 (the default 0.74 ± 0.26 covers them). The single box-shaped tabletop object measured 0.125, & that is a fitted simulator parameter, not a rebound height. One point suggests household objects on tables bounce far less than balls; it does not establish it.
- Whether a table restricted to "object on a table" rows would do better. No such rows were found to build it from.
- The held-out set is 21 cases from 3 sources with repeated objects (a tennis ball 5 times); every share above moves in steps of 5%, & the 95% ranges in the tables are wide.

#### Limits

- The held-out answers were seen before the rules were written (stated above).
- The mapping of sports balls to a material ("a golf ball is rubber") is a judgement; each row has its reason in `restitution_mapping.csv`. 6 cases with an unknown plastic or resin were asked by surface alone, the rule used for friction in B9.
- The table's sources are almost all small-sphere experiments; nothing was hand-measured, per the project rule.
- The simulator check is a ball & a box on a plane in MuJoCo 4.2.0 on one machine.

#### Reproduce

```
uv run --locked python -m physest.materials.restitution     # the table's own numbers
uv run --locked python -m scenes.restitution                # every simulator table
uv run --locked python -m eval.answer_keys.restitution      # the held-out report
```
### B26: what is inside a container, & rated load limits (2026-12-20)

**Question.** A soup can's label says 305 g; the can on the table weighs 349 g. The search chain answers with the label (B9 part 2: 10 of its 14 misses were "net weight, not the whole thing"). How much of the gap can plain code close from documentation alone, with an honest uncertainty? & can a product page tell us how much a shelf or a step stool is rated to carry?

**What was built** (`physest/containers/`, see its README). (1) A container model: any subset of empty mass, capacity, net contents, contents density, fill & gross mass gives the rest, each with a std, plus the height of the center of mass as an upright container fills. (2) A table of 38 contents densities, every value quoted from a page that was opened. (3) A packaging allowance: the mass of the empty package as a power law of the net contents, one line per kind of package, fitted on half of the 17,352 products in Open Food Facts whose packaging parts a volunteer weighed. (4) A reader that takes a page's text & returns net contents, pack count, capacity, empty weight & rated loads, each kept only if its quote is on the page & the number parses from the quote.

**Rules.** The protocol (five sets, what is predicted, the baseline, what is reported) is in the package README & was committed before any score existed: Sets 1 to 3 with the model (PR #36), Sets 4 & 5 with the reader (PR #41). My own readings of pages were committed before the reader ran on those pages (rated loads in PR #41; the 20 product pages in commit `1bdeb72`). Each set was run once. Nothing was tuned afterwards. Baseline everywhere: the net contents alone.

#### Set 1: Open Food Facts, the half not used for fitting

Truth here is the printed net plus the weighed empty packaging, so this tests the allowance, not the label. 8,653 held-out products; 4,997 pass the fixed usable rule; 310 of those are labelled in millilitres with no mapped contents & are left out of the gross-mass scores.

| | n | median error | mean error | within 5% | within 10% | inside 1 std | inside 2 std | net alone: median | net alone: mean | net alone: within 5% | shell mass: median error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kind of package known | 4,687 | 2.0% | 4.7% | 75% | 89% | 74% | 89% | 5.9% | 11.4% | 45% | 35% |
| kind of package withheld | 4,687 | 3.7% | 8.9% | 62% | 78% | 77% | 85% | 5.9% | 11.4% | 45% | 69% |

With the kind of package known the median error falls from 5.9% to 2.0% & the share within 5% rises from 45% to 75%. The stated std is honest on this set: 74% of true values inside 1 std & 89% inside 2 (the fit half had 73% & 90%). The typical std is 3.8% of the gross mass (8.8% with the kind withheld). The median signed error is +0.08%: no lean.

By kind of package:

| | n | median error | mean error | within 5% | within 10% | inside 1 std | inside 2 std | net alone: median | net alone: mean | net alone: within 5% | shell mass: median error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flexible_plastic | 1,738 | 0.9% | 2.7% | 89% | 95% | 73% | 88% | 2.6% | 4.4% | 78% | 42% |
| tray_pack | 681 | 2.8% | 4.5% | 75% | 91% | 76% | 90% | 8.3% | 10.0% | 20% | 36% |
| plastic_pot | 435 | 2.4% | 3.9% | 82% | 94% | 74% | 91% | 6.2% | 8.1% | 34% | 41% |
| glass_jar | 342 | 4.1% | 7.2% | 55% | 78% | 66% | 90% | 40.5% | 41.4% | 0% | 10% |
| carton_box | 316 | 4.6% | 7.9% | 53% | 77% | 74% | 91% | 12.2% | 15.5% | 10% | 41% |
| other | 277 | 4.6% | 9.9% | 54% | 77% | 78% | 86% | 6.3% | 12.7% | 42% | 62% |
| food_can | 210 | 3.5% | 6.3% | 60% | 79% | 70% | 89% | 14.3% | 17.0% | 3% | 23% |
| paper_bag | 207 | 3.3% | 5.8% | 62% | 82% | 81% | 92% | 8.5% | 9.2% | 41% | 59% |
| plastic_bottle | 176 | 0.7% | 3.0% | 88% | 95% | 77% | 92% | 3.4% | 6.0% | 72% | 21% |
| glass_bottle | 145 | 7.6% | 9.6% | 36% | 72% | 78% | 92% | 37.7% | 38.0% | 1% | 19% |
| beverage_carton | 83 | 0.5% | 2.0% | 94% | 94% | 88% | 93% | 3.6% | 5.5% | 82% | 15% |
| drink_can | 77 | 0.8% | 2.0% | 88% | 97% | 65% | 83% | 4.2% | 5.2% | 69% | 18% |

The gain is largest where the package is heavy (glass: net alone is 40% short, the model 4 to 8% off) & small where it is light (film, cartons, drink cans: net alone is already within 3 to 4%). The **shell mass by itself** is a poor estimate: 35% median error (10% for glass jars, 59% for paper bags). It works as a correction to the gross mass only because the shell is a small part of the total.

| | n | median error | mean error | within 5% | within 10% | inside 1 std | inside 2 std | net alone: median | net alone: mean | net alone: within 5% | shell mass: median error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| labelled in grams | 4,243 | 2.2% | 4.8% | 75% | 89% | 73% | 89% | 6.0% | 11.1% | 44% | 37% |
| labelled in millilitres (density from the contents table) | 444 | 1.0% | 3.6% | 78% | 92% | 82% | 93% | 4.3% | 14.3% | 57% | 18% |

#### Set 2: YCB, weighed on a scale (10 objects)

Net contents come only from what the B9 describe step wrote down from the photos (tier A: it read the label; tier B: it guessed the size). The kind of package is my reading of the photo.

| YCB object | tier | kind of package | net read | predicted gross | measured gross | error | off by (stds) | net alone: error |
|---|---|---|---|---|---|---|---|---|
| Master chef can | A | food_can | 298 g | 350 ± 22 g | 414 g | -15.5% | 3.0 | -28.1% |
| Sugar box | A | carton_box | 454 g | 499 ± 29 g | 514 g | -3.0% | 0.5 | -11.8% |
| Tomato soup can | A | food_can | 305 g | 358 ± 22 g | 349 g | +2.5% | 0.4 | -12.7% |
| Cracker box | B | carton_box | 595 g | 645 ± 32 g | 411 g | +57.0% | 7.3 | +44.9% |
| Mustard bottle | B | plastic_bottle | 567 g | 596 ± 12 g | 603 g | -1.2% | 0.6 | -6.0% |
| Tuna fish can | B | food_can | 142 g | 175 ± 14 g | 171 g | +2.1% | 0.3 | -17.1% |
| Pudding box | B | carton_box | 111 g | 136 ± 17 g | 187 g | -27.2% | 3.1 | -40.9% |
| Gelatin box | B | carton_box | 85 g | 108 ± 15 g | 97 g | +11.5% | 0.7 | -12.3% |
| Potted meat can | B | food_can | 340 g | 397 ± 23 g | 370 g | +7.2% | 1.1 | -8.1% |
| Bleach cleanser | B | plastic_bottle | 1021 g | 1056 ± 15 g | 1131 g | -6.6% | 5.1 | -9.8% |

| | n | median error | mean error | within 5% | within 10% | inside 1 std | inside 2 std | net alone: median | net alone: mean | net alone: within 5% | shell mass: median error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tier A | 3 | 3.0% | 7.0% | 67% | 67% | 67% | 67% | 12.7% | 17.5% | 0% |  |
| Tier B | 7 | 7.2% | 16.1% | 29% | 57% | 43% | 57% | 12.3% | 19.8% | 0% |  |
| Both tiers | 10 | 6.9% | 13.4% | 40% | 60% | 50% | 60% | 12.5% | 19.1% | 0% |  |

Ten objects cannot measure a rate. What they show:

- **When the size is right, it works.** Sugar box, soup can, mustard, tuna, SPAM: 1 to 7% off, against 6 to 17% for net alone.
- **A wrong size cannot be rescued.** The cracker box was guessed as 21 oz & weighs 411 g; the pudding box as 3.9 oz & weighs 187 g. Both look like the wrong size of the right product (B9 part 2 said the same of the cracker box). The allowance adds a shell to a wrong number & reports a tight std around it. The std covers the packaging, not the chance that the size is wrong.
- **Two real misses of the allowance.** The coffee can (15% light, 3 std): 297 g of ground coffee sits in a large can with a plastic lid, far more can than the same weight of soup needs. The cleanser bottle (7% light, 5 std): the plastic-bottle line was fitted on food & drink bottles, & a thick cleaner bottle is heavier.

#### Set 3: a 1999 thesis that weighed product & packaging (United States)

The only set where the truth is a weighing of the contents too. The scanned tables are damaged; the fixed self-check kept 143 products (125 sold by weight) of 257 candidate rows, so this is the readable part of the thesis, not all of it.

| | n | median error | mean error | within 5% | within 10% | inside 1 std | inside 2 std | net alone: median | net alone: mean | net alone: within 5% | shell mass: median error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sold by weight, kind of package from the description | 125 | 3.4% | 5.7% | 64% | 86% | 51% | 77% | 10.2% | 11.6% | 24% | 40% |

By kind of package:

| | n | median error | mean error | within 5% | within 10% | inside 1 std | inside 2 std | net alone: median | net alone: mean | net alone: within 5% | shell mass: median error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flexible_plastic | 37 | 3.1% | 4.3% | 68% | 89% | 32% | 59% | 5.5% | 6.5% | 49% | 59% |
| carton_box | 33 | 3.8% | 6.8% | 58% | 85% | 64% | 88% | 13.2% | 16.2% | 0% | 35% |
| other | 23 | 6.3% | 8.9% | 48% | 78% | 52% | 91% | 11.0% | 13.8% | 26% | 53% |
| food_can | 11 | 1.3% | 2.4% | 91% | 91% | 91% | 100% | 14.3% | 14.7% | 0% | 12% |
| tray_pack | 9 | 4.5% | 4.9% | 56% | 89% | 33% | 78% | 10.1% | 8.3% | 33% | 38% |
| plastic_pot | 4 | 1.6% | 1.7% | 100% | 100% | 100% | 100% | 6.6% | 6.4% | 25% | 5% |
| plastic_bottle | 4 | 4.4% | 4.5% | 75% | 100% | 0% | 0% | 8.6% | 8.7% | 0% | 39% |
| paper_bag | 2 | 1.4% | 1.4% | 100% | 100% | 50% | 50% | 2.1% | 2.1% | 100% | 66% |
| beverage_carton | 1 | 18.3% | 18.3% | 0% | 0% | 0% | 0% | 25.6% | 25.6% | 0% | 66% |
| glass_jar | 1 | 3.7% | 3.7% | 100% | 100% | 100% | 100% | 32.7% | 32.7% | 0% | 7% |

Median error 3.4% against 10.2% for net alone, so the gain holds 27 years & an ocean away from the fit. **The std is too small here: 51% inside 1 std & 77% inside 2**, against about 73% & 90% promised. Two causes are visible. The measured contents are not the label: median 2.3% away (90th percentile 7.6%), nearly always above, & the model treats the label as exact, so it leans light (median signed error -2.4%). & film packs were lighter than the 2020s European ones the line was fitted on (32% inside 1 std). The plastic-bottle line fails again: 0 of 4 inside 2 std. I did not change the model after seeing this.

#### Set 4: what product pages state (91 pages)

Every page the B9 run fetched for the ten foods & two cleaners, one per URL, at least 500 characters. One call to the cheapest model per page.

| field | model: pages stating it | regex only: pages stating it |
|---|---|---|
| net_contents | 83 (91%) | 57 (63%) |
| pack_count | 16 (18%) | 20 (22%) |
| package | 74 (81%) | 0 (0%) |
| capacity | 0 (0%) | 7 (8%) |
| empty_weight | 0 (0%) | 0 (0%) |
| max_load | 1 (1%) | 8 (9%) |
| one net amount settled on | 78 (86%) | 57 (63%) |
| objects (of 12) with a net amount on at least one page | 12 of 12 | 12 of 12 |

- **Net contents are nearly always there** (91% of pages; every one of the 12 objects on at least one page). On 5 pages several sizes are listed & the reader declines to pick.
- **Empty weight & capacity are never there** for packaged goods (0 of 91). The regex reader's 7 "capacity" & 8 "rated load" hits on these grocery pages are false alarms: do not use it for those fields.
- Against my own reading of 20 pages picked by a hash of the URL: the model reader has **net contents right on 20 of 20** & pack count on 19 of 20 (it read "pack of 3" off a list of other listings on a barcode-lookup page). The regex reader: 15 of 20 & 19 of 20. My reading is one person's, not a second measurement, & two of my answers accepted more than one value.
- Limit: these pages were found by a search for these products. This says nothing about how often such a page is found.

#### Set 5: rated load (16 products, picked before reading their pages)

Shelves, hooks, step stools, carts & storage bins from six makers whose sites answer a plain request, each the first match in the maker's catalogue.

| product | kind | my reading (lb) | read (lb) | chosen (lb) | agree |
|---|---|---|---|---|---|
| shelf_ikea_kallax | shelf | 29 | 29 | 29.0 | yes |
| shelf_seville_4tier | shelf | 300, 330, 1200 | 300, 330, 1200 | 1200.0 | yes |
| shelf_hcd_hanging | shelf | none | none | none | yes |
| shelf_hcd_accent | shelf | 15, 30 | 15, 30 | 30.0 | yes |
| hook_ikea_hovolm | hook | none | none | none | yes |
| hook_ikea_klyket | hook | none | none | none | yes |
| hook_ikea_jordmanen | hook | none | none | none | yes |
| stool_cosco_1step | step stool | 225 | 225 | 225.0 | yes |
| stool_cosco_3step | step stool | 225 | 225 | 225.0 | yes |
| stool_ikea_bekvam | step stool | 220 | 220 | 220.0 | yes |
| cart_seville_10drawer | cart | 3.3, 16.5 | 3.3, 16.5 | 3.3 | yes |
| cart_hcd_15drawer | cart | none | none | none | yes |
| cart_hcd_4tier | cart | none | none | none | yes |
| bin_iris_1qt | storage bin | none | none | none | yes |
| bin_hcd_large | storage bin | none | none | none | yes |
| bin_ikea_drona | storage bin | none | none | none | yes |

- **Stated on 7 of 16 pages**: 3 of 4 shelves, 3 of 3 step stools, 1 of 3 carts, 0 of 3 hooks, 0 of 3 storage bins. (The README first said 8; that was my miscount of the same file.)
- The model reader agrees with my reading on all 16: nothing invented on the 9 pages without a rating, every rating found on the 7 with one, & the same single rating chosen. The regex reader misses the second rating on 2 pages.
- **This is weaker evidence than it looks.** The prompt & the per-part rule were adjusted on three other pages from three of the same makers (same page templates). 16 pages from 6 makers is small. & the comparison is with my reading, not with a measurement.
- A rating is the maker's figure with an unknown safety margin, often conditional ("on levelling feet", "evenly distributed", per shelf). It is not the load at which the product fails. No dataset of measured failure loads for such products was found.

#### Verdict

**Usable from documentation:**

- **Gross mass of a full, unopened package** = net contents from the label or page + the allowance for its kind. Median error 2 to 3.5% (Sets 1 & 3), about a third of the error of net alone, & better than net alone for every kind of package with more than 10 products in either set. Without the kind of package: 3.7%, still better than net alone.
- **Its std**, with a caveat: honest against Open Food Facts, too small against real weighings, where the true spread is about 1.5 times the stated std. Until an overfill term is added, treat the stated std as a lower bound.
- **Net contents from a page's text**: stated on 9 pages in 10 & read correctly when stated.
- **A maker's load rating**, where a page gives one (shelves & step stools mostly do): read correctly, to be stored as a rating & never as a strength.

**Not usable, or not from documentation:**

- **The right size.** If the label was not read & the size was guessed, everything after is confidently wrong (2 of 7 guessed YCB sizes). This is the largest error left & it is not a container problem: it needs the label read from the photo.
- **Empty mass on its own** (35 to 40% median error) & **capacity** of packaged goods (never stated).
- **Packages unlike groceries**: thick cleaner bottles, oversized cans. The plastic-bottle line is the one to distrust (misses in both weighed sets).
- **Fill level of an opened container.** No dataset with measured fill & photos of household containers was found (CORSMAL has three nominal classes on 9 cups & boxes; its site is offline). A page describes the product as sold. Once opened, fill has to be measured by interaction (lifting or tilting), which is Part A's side; the model here then converts a fill to mass & center of mass, & reports "unknown fill" as a uniform spread from empty to full.
- **Center of mass**: computed for an upright prism filling from the bottom, checked only against hand calculations. No measurement of it was found.
- **Rated load for hooks & bins**: not on the page (0 of 6).

**Not done.** The reader is not wired into the search chain. No overfill term. The allowance was fitted on food only. Liquids' gross mass was not checked against a scale (Set 3 measured them by volume). Pages in other languages & PDFs were not tried.

**Spend.** 117 API requests, 887,150 input & 29,143 output tokens, all `claude-haiku-5-5`: about **$0.10** by the ledger (`data/containers/llm_cache/`), of US$3 allowed. Estimated beforehand at $0.07; pages were longer than assumed.

**Reproduce.** `uv run --locked python -m physest.containers.evals.run_off` (after `fetch_off`), `.run_ycb`, `.run_thesis` (needs the thesis text, which is in copyright & not in the repository), `.run_pages --run-dir <B9 YCB run folder>`, `.run_rated_load`.

### B24: recognising what the object sits on, & handing it to the friction table (2026-12-20)

**The surface step names the right kind of surface nearly every time, & its friction answers land as close to the measured values as when the true surface is given. But on the measured pairs we have, knowing the true surface is itself worth little, so the gain over "surface unknown" is small & within noise.** On the 34 measured pairs with a photo: mean absolute error 0.166 with the surface unknown (today's default path), 0.144 with the surface recognised from the photo, 0.151 with the true surface given. Pair by pair the recognised answer is closer than the unknown one 14 times, farther 11 times & the same 9 times.

So recognition is not the weak link. The friction table's own values are.

Code: `physest/surface/` (the step; its README has the rules), `eval/surface/` (photos, scoring, runner). Reproduce with `uv run --locked python -m eval.surface.fetch`, then `uv run --locked --env-file .env python -m eval.surface.run` (paid on the first run, about $0.12; `--offline` reprints from the cache).

#### What was built

- `identify_surface(photos)`: one call to `claude-haiku-5-5` through `physest.search.llm` (cached, logged in the cost ledger). The reply is structured output whose material field can only be one of the material table's 55 entry names, plus the table's five surface classes (hard, fibrous, rubbery, foam, rough mineral), a confidence for each, the visible evidence, & an explicit share for "cannot tell". The reply is checked again in code: unknown names dropped, confidences clamped & rescaled.
- `friction_with_surface(object_material, surface_estimate)`: a confidence-weighted mix of friction-table lookups, one per candidate surface. Mean & std follow the law of total variance, so the std covers each lookup's own std & the disagreement between candidates. Below 0.5 total confidence it returns the surface-unknown answer unchanged. If the object's material is not in the table, the candidate surfaces are looked up on their own.

#### How this was run

1. The mixture rule & the scoring protocol were committed (`fd960f3`, `physest/surface/README.md`) before any test photo was sent to the model. The scoring code was committed (`d3cf1d0`) before the run. The run was made once: 236 requests, no retries, no prompt changes.
2. The only photos the model saw before that were 3 MINC patches outside the test selection, to check the API accepted the schema.
3. One choice the registered text left open was fixed before the run: categories are ranked by the summed confidence of their candidates.
4. Two friction subsets (object in the table or not) & the pair-by-pair count were added after the run. They are marked below & change no other number.
5. **The 34 friction values are not a fresh test of the friction table.** They were used to judge it in B9 part 1 & again in B16. What is new here is the step in front of the table, so the comparison to read is "recognised" against "given".

#### Photos with a known surface

| Set | Photos | How the surface is pointed at | Truth | Licence, as stated at the source |
|---|---|---|---|---|
| IDPP real friction clips | 35: the last frame of one clip per object, surface & camera (23 of the 28 pairs have a clip) | nothing: "what is the object resting on?" | the surface's entry in `eval/answer_keys/friction_mapping.csv`; table-cloth has none | dataset card: Apache-2.0; paper: CC BY 4.0 |
| NeRF2Physics friction points | 6 | a red circle at the labelled pixel | the same mapping file; its "table" has a class (hard) but no entry | none stated for the data (code is MIT) |
| MINC-2500 (Bell et al., CVPR 2015) | 195: the first 15 test patches of 13 classes | a red circle at the patch centre, where the label applies | the dataset's crowd-sourced label, mapped in `eval/surface/minc_mapping.csv` | "The annotations are licensed under a Creative Commons Attribution 4.0 International License. The photos have their own licenses." (opensurfaces.cs.cornell.edu/publications/minc/) |

MINC was added to widen the test: IDPP has only 6 distinct surfaces in one room. It was read row by row from the Hugging Face copy `mcimpoi/minc-2500_split_1` (card: cc-by-4.0), 3.5 MB in all. Its patches are materials in real indoor photos, not always something an object rests on (a fabric patch may be a curtain). Ten of its 23 classes were left out as not being support surfaces (foliage, food, hair, mirror, other, painted, skin, sky, wallpaper, water). New downloads for this item: 147 MB (136 MB of IDPP clips).

Nothing downloaded is committed.

#### Recognition

"Material" is the exact table entry; "category" is that entry's category in `materials.csv` (wood, metal, fabric, ...); "class" is the kind of surface. The baseline always answers the most common truth of that set (the three most common for top-3), read off the test set itself.

| Set | Level | Scored | Top-1 | Top-3 | Baseline top-1 | Baseline top-3 |
|---|---|---|---|---|---|---|
| IDPP | material | 29 | 15 (52%) | 25 (86%) | 10 (34%) | 23 (79%) |
| | category | 29 | 29 (100%) | 29 (100%) | 13 (45%) | 29 (100%) |
| | class | 29 | 29 (100%) | 29 (100%) | 23 (79%) | 29 (100%) |
| NeRF2Physics | material | 5 | 2 | 5 | 1 | 3 |
| | category | 5 | 5 | 5 | 2 | 4 |
| | class | 6 | 6 | 6 | 3 | 6 |
| MINC-2500 | material | 165 | 111 (67%) | 140 (85%) | 30 (18%) | 75 (45%) |
| | category | 195 | 140 (72%) | 161 (83%) | 30 (15%) | 90 (46%) |
| | class | 195 | 174 (89%) | 191 (98%) | 120 (62%) | 195 (100%) |

Rough 95% ranges (Wilson): MINC class 89% is 84 to 93%; MINC material 67% is 60 to 74%; IDPP material 52% is 34 to 69%. IDPP's 29 photos show 5 surfaces, so they are far from 29 independent tests.

IDPP by surface:

| Surface | Truth | Photos | Material top-1 | Class top-1 | Most common answer |
|---|---|---|---|---|---|
| gray towel | fabric | 6 | 0 | 6 | carpet (6) |
| red towel | fabric | 4 | 0 | 4 | cotton (4) |
| kitchen paper | paper | 6 | 6 | 6 | paper (6) |
| "plastic paperboard" | cardboard | 7 | 3 | 7 | paper (4) |
| table | wood | 6 | 6 | 6 | wood (6) |
| table-cloth | none | 6 | not scored | not scored | fabric (6) |

- **The two towels are every IDPP material miss.** The gray towel was called carpet in all 6 photos: a deep-pile towel pinned flat does look like carpet, & this is a real error. The red tea towel was called cotton, which is more specific than the truth's "fabric" & may well be right; the exact-entry score counts it wrong.
- **The table-cloth**, which the dataset's own mapping could not place (cloth, paper or plastic), was called fabric with 0.42 to 0.76 confidence. The model's notes say "non-woven cloth or disposable mat". It did not say "unknown".

NeRF2Physics: brick was called concrete (brick second), the corrugated sheet was called cardboard (corrugated third), the microfibre mat terry cloth (fabric second). All six classes right.

MINC-2500 by class (15 patches each):

| MINC label | Truth in the table | Material top-1 | Category top-1 | Class top-1 | Most common answer |
|---|---|---|---|---|---|
| brick | brick | 12 | 14 | 14 | brick (12) |
| carpet | carpet | 13 | 14 | 14 | carpet (13) |
| ceramic | ceramic | 6 | 6 | 13 | ceramic (6) |
| fabric | fabric | 14 | 15 | 15 | fabric (14) |
| glass | glass | 11 | 11 | 14 | glass (11) |
| leather | leather | 10 | 13 | 14 | leather (10) |
| metal | (category only) | not scored | 8 | 13 | stainless steel (5) |
| paper | paper | 9 | 10 | 11 | paper (9) |
| plastic | (category only) | not scored | 8 | 12 | polypropylene (4) |
| polished stone | stone | 6 | 13 | 15 | granite (6) |
| stone | stone | 8 | 8 | 9 | stone (8) |
| tile | ceramic | 8 | 7 | 15 | ceramic (8) |
| wood | wood | 14 | 13 | 15 | wood (14) |

Confusion by category (rows: truth; columns: top answer):

| truth ↓ / answered → | ceramic | composite | fabric | glass | leather | metal | mineral | paper | plastic | stone | wood | wood panel | none | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ceramic (ceramic & tile) | **13** | 1 | 1 | | 1 | 1 | | | 1 | 7 | 5 | | | 30 |
| fabric (fabric & carpet) | | | **29** | | | | | | | | 1 | | | 30 |
| glass | | | | **11** | | 1 | | | 1 | 1 | | | 1 | 15 |
| leather | | | 1 | | **13** | | | | | | | | 1 | 15 |
| metal | | | 1 | 2 | 1 | **8** | | | | 1 | 2 | | | 15 |
| mineral (brick) | | | | | | | **14** | | | 1 | | | | 15 |
| paper | | | 1 | | | | | **10** | | | 4 | | | 15 |
| plastic | 1 | 1 | 1 | | | | | | **8** | | 2 | | 2 | 15 |
| stone (stone & polished stone) | 1 | | 1 | | | | 4 | | | **21** | 2 | | 1 | 30 |
| wood | | 1 | | | | | | | | | **13** | 1 | | 15 |

Confusion by surface class:

| truth ↓ / answered → | fibrous | hard | rough mineral | none | n |
|---|---|---|---|---|---|
| fibrous | **54** | 5 | | 1 | 60 |
| hard | 5 | **106** | 6 | 3 | 120 |
| rough mineral | | 1 | **14** | | 15 |

- **Ceramic, tile & stone are confused with each other**, which a photo often cannot settle & which the friction table mostly does not care about (all hard). Glazed tile called stone or wood (wood-look tile) is the largest block of misses.
- **Metal & plastic have no generic entry in the table**, so the model has to pick a specific alloy or polymer. It got the category right in 8 of 15 for each.
- **Rough stone was called concrete or brick 4 times**, which moves it from hard to rough mineral. The table files all stone as hard; for a rough outdoor stone the model's answer may be the better one.
- 5 of 195 patches were answered "cannot tell" (2 plastic, 1 glass, 1 leather, 1 stone that showed snow). On IDPP & NeRF2Physics the model never answered "unknown", including for the table-cloth where that was arguably the right answer.
- **Stated confidence is too low rather than too high** on MINC: when the top material's confidence was 0.7 or more it was right 37 of 38 times; 0.5 to 0.7, 36 of 52; below 0.5, 38 of 72. (Counted after the run.)

#### Does it help friction?

Three answers for each of the 28 IDPP pairs & 6 NeRF2Physics points, all through the same function, all kinetic. "Unknown": the table's surface-unknown answer for the object's material, or its wide default when the object's material is not in the table. "Recognised": from the photo. "Given": the true surface at confidence 1. The 5 IDPP pairs with no released clip use the photo of the same surface under another object. SMDRA is left out: it has no colour photos.

"Unknown" here is stricter than B16's "counter-surface unknown" group: there an unmapped object was answered by looking up the true surface, which uses the surface's identity.

| Pairs | Way | n | Mean abs error | Bias | Inside 1 std | Inside 2 std |
|---|---|---|---|---|---|---|
| all | unknown | 34 | 0.166 | +0.077 | 24 (71%) | 32 (94%) |
| | **recognised** | 34 | **0.144** | +0.069 | 30 (88%) | 32 (94%) |
| | given | 34 | 0.151 | +0.075 | 25 (74%) | 33 (97%) |
| IDPP | unknown | 28 | 0.158 | +0.119 | 20 | 27 |
| | recognised | 28 | 0.144 | +0.096 | 25 | 27 |
| | given | 28 | 0.149 | +0.096 | 20 | 27 |
| IDPP, own clip only | unknown | 23 | 0.151 | +0.104 | 17 | 22 |
| | recognised | 23 | 0.129 | +0.072 | 21 | 22 |
| | given | 23 | 0.145 | +0.079 | 17 | 22 |
| NeRF2Physics | unknown | 6 | 0.206 | −0.115 | 4 | 5 |
| | recognised | 6 | 0.148 | −0.058 | 5 | 5 |
| | given | 6 | 0.158 | −0.019 | 5 | 6 |
| object & true surface both in the table | unknown | 13 | 0.131 | +0.049 | 10 | 12 |
| | recognised | 13 | 0.109 | +0.010 | 12 | 12 |
| | given | 13 | 0.107 | −0.002 | 11 | 12 |
| object in the table (added after the run) | unknown | 16 | 0.132 | +0.064 | 12 | 15 |
| | recognised | 16 | 0.112 | +0.028 | 15 | 15 |
| | given | 16 | 0.113 | +0.022 | 13 | 15 |
| object not in the table (added after the run) | unknown | 18 | 0.196 | +0.089 | 12 | 17 |
| | recognised | 18 | 0.173 | +0.105 | 15 | 17 |
| | given | 18 | 0.184 | +0.123 | 12 | 18 |

Pair by pair, whose best guess is closer to the measured value (all 34; added after the run):

| Comparison | Closer | Farther | Same (within 0.005) |
|---|---|---|---|
| recognised vs unknown | 14 | 11 | 9 |
| given vs unknown | 11 | 10 | 13 |
| recognised vs given | 11 | 13 | 10 |

Read plainly:

- **Recognised tracks given.** 0.144 against 0.151 overall, 0.109 against 0.107 where both materials are in the table. Recognising the surface from a photo loses nothing against being told it. That is the result this item can claim.
- **Recognised scoring a little better than given is not skill.** A mix of several candidates sits nearer the middle than a single lookup, & on these pairs the table's single lookups are often too high, so hedging happens to help. With the true surface at confidence 1 the answer should be at least as good; here it is not, which is a statement about the table.
- **The ceiling is low.** Given the true surface, error drops from 0.166 to 0.151 & the answer is closer for 11 pairs, farther for 10. B16's "0.107 against 0.159 when the counter-surface is known" compared the table with the blanket default on 13 pairs; against the table's own surface-unknown answer on those 13 pairs the gain is 0.131 to 0.107.
- **Where the gain is.** The cardboard box: surface unknown gives 0.401 for every surface; with the surface, 0.20 to 0.28 on towels & paper, against 0.15 to 0.29 measured. Kitchen paper & carpet under an unmapped object also move the right way.
- **Where it hurts.** Under an object whose material is not in the table, the surface is looked up on its own (rule R4), & the table's fabric, carpet & cardboard entries read high for light objects: disk & pencil box on the towels go from 0.38 to 0.42 to 0.54 against 0.18 to 0.33 measured. This happens with the true surface too, so it is the table's values, not the recognition.
- **Where it cannot matter.** LEGO (ABS) has one row in the table, so its best guess is 0.140 on every surface; only the std changes. Six pairs, including LEGO on the gray towel (0.544 measured), the one case outside 2 std in all three columns.
- **The mix's std is on the wide side.** 30 of 34 inside 1 std (a calibrated std gives about 23 of 34; the Wilson range for 30 of 34 is 73 to 95%). Inside 2 std is 32 of 34, the same as surface-unknown. The mix adds the spread between candidates to stds the table had already widened in B16.
- **The fallback never fired.** Confidence that the surface was known was never below 0.5 on the 41 IDPP & NeRF2Physics photos, so rule R1 is untested on real photos (it is covered by unit tests).

#### Verdict

- **Does it recognise the surface?** The kind of surface: yes. 100% on the 35 answer-key photos that have a truth, 89% on 195 MINC patches (62% for always saying "hard"). The exact table entry: two times in three on MINC & half the time on IDPP, with the right entry in the top three about 85% of the time on both. Its misses are mostly between look-alikes the friction table treats the same.
- **Does that make friction estimates better?** On these 34 pairs, slightly & not reliably: 0.166 to 0.144, 14 closer & 11 farther. The step delivers what a perfect recogniser would. What a perfect recogniser can deliver is limited by the table.
- **What would raise the ceiling:** kinetic rows for light objects on cloth, paper & carpet; a second row for ABS & other plastics; & a generic "metal" & "plastic" entry so the model is not forced to pick an alloy.

#### Limits

- 34 friction values, 12 distinct surfaces, two labs. Differences of 0.02 in mean absolute error are not established by this.
- The friction values have now been looked at three times (B9, B16, here).
- IDPP's photos come from one table top with strips of material laid on it; the model sees the strip & the wooden table around it. Whether it copes with clutter, shadows or a scan's rendered view is untested.
- MINC labels a point in a patch, not a support surface, & its photos are mostly professional interiors. The "tile → ceramic" & "stone → hard" mappings are mine; both are noted in `minc_mapping.csv`.
- One model (`claude-haiku-5-5`), one prompt, one run. No larger model was tried & run-to-run variation was not measured.
- `object_hint` & multi-photo requests were not scored. The step is not yet called from the search chain.
- The equal sharing of leftover class confidence between class members, & the 0.5 fallback threshold, are judgement calls made in advance; neither was exercised much (the fallback not at all).

#### Spend

239 requests to `claude-haiku-5-5` (3 smoke, 236 scored): 639,932 input & 108,507 output tokens, about **$0.118** by the ledger in `data/surface_cache/`. Allowance was $3.

#### What this suggests next

1. Wire the step into the search chain's estimate builder (one extra call per object, about $0.0005), passing the describer's `contact_material` as the object material.
2. Add generic "metal" & "plastic" entries & a class-level `against` to the friction table, so a class-only answer does not have to be spread over 30 entries.
3. Find more measured object-on-surface friction; nothing here can be confirmed without it.

### B22: stiffness & hardness in the material table, scored once against measured Shore hardness (2026-12-20)

**What was added.** Young's modulus, Poisson's ratio & Shore A / Shore D hardness for the material table, sourced the same way as friction (`physest/materials/STIFFNESS_HARDNESS.md`): 361 stiffness rows & 81 hardness rows from 98 sources, each with the source's wording. 44 of 55 materials have a published Young's modulus of their own; 15 have a published Shore D value & 4 a Shore A value.

**What was scored.** Only hardness has measured truth: NeRF2Physics' 31 durometer readings on 11 household objects (mean of 3 hand-held readings each; Shore D where Shore A read above 90). Nothing measures stiffness, so the stiffness numbers are unscored.

**Order of work, so the score cannot have shaped the table.**

1. Each of the 31 points was mapped to a table material from the object's photo, with a reason, before any hardness value (published or measured) had been looked at: `eval/answer_keys/hardness_mapping.csv`. 29 mapped (9 only to a category, "a plastic, kind unknown"), 2 left out (a screwdriver's cap & a tong tip: rubber or plastic, the photo does not show which).
2. The lookup rules were written down before any published value was entered.
3. One rule was changed after the data was entered & before scoring: the hardness default. As first written it was "the spread of the materials that have a value", which on Shore A rests on four soft materials & came out as 69 ± 7 for an unknown material. It became "the whole scale", 50 ± 25.5. This also changed the baseline, so both baselines are reported below.
4. Table & scoring script were committed (`6ff8860`, `c2b054a`), then `uv run python -m eval.answer_keys.hardness` was run once. Nothing was changed afterwards.

**Result** (error in Shore points on a 0 to 100 scale; a well-calibrated answer is inside 1 std about 68% of the time & inside 2 std about 95%):

| 29 mapped points | mean abs error | bias | inside 1 std | inside 2 std |
|---|---|---|---|---|
| hardness table | 13.8 | +3.3 | 16/29 (55%) | 26/29 (90%) |
| baseline: whole scale, 50 ± 25.5 | 25.5 | −22.9 | 13/29 (45%) | 29/29 (100%) |
| baseline as first written: 69 ± 7 (A), 71 ± 12 (D) | 15.3 | −2.8 | 9/29 (31%) | 22/29 (76%) |

| by scale | n | table | whole-scale baseline | first-written baseline |
|---|---|---|---|---|
| Shore D | 20 | 11.4 | 28.6 | 15.9 |
| Shore A | 9 | 19.3 | 18.8 | 14.2 |

| by where the answer came from | n | table error | inside 1 std | inside 2 std |
|---|---|---|---|---|
| published value for this material & scale | 5 | 18.7 | 2/5 | 3/5 |
| bound (rigid things: steel, ceramic, concrete) | 10 | 10.0 | 6/10 | 9/10 |
| family (bamboo from solid wood) | 2 | 10.8 | 1/2 | 2/2 |
| category ("some plastic", "some rubber") | 9 | 11.7 | 6/9 | 9/9 |
| nothing known (corrugated cardboard) | 3 | 26.9 | 1/3 | 3/3 |

**Verdict, bluntly.**

- **On Shore D the table helps.** Error 11.4 against 28.6 for knowing nothing, & 19 of 20 inside 2 std.
- **On Shore A it does not.** 19.3 against 18.8: no better than "somewhere on the scale", & worse than a constant 69.
- **Against a constant near 70 the gain is small**: 13.8 against 15.3. The measured values run from 34 to 97 with most between 60 & 95, so "about 70" is hard to beat on error; the table's advantage there is honest error bars (55% / 90% against 31% / 76%), not a much better best guess.
- **The table is somewhat overconfident overall**: 55% inside 1 std where 68% is expected.

**The misses.**

- **Leather is the worst failure.** The shoe's three leather points measured 34, 67 & 82 on Shore A; the table says 82 ± 4, so one is 11 std off. The "published" values are three suppliers' charts saying "leather belt: 80" or "85", which agree with each other & so look certain. A shoe upper is not a belt. The ± 4 comes from the rule noted above (Shore A has 9 disagreement gaps, one short of the 10 needed, so a fallback of 5 points was used in place of the 14 they give). This was written down as a known weakness before scoring & left alone.
- **The bound reads too high.** For steel, ceramic & concrete the table says 99.5; hand-held readings were 84 to 97 on steel & glazed ceramic & 76 to 91 on the concrete block. Bias about +10. The std (12) mostly covers it, but the centre should be lower: a real hand-held durometer does not read 100 on a rigid surface.
- **A wooden handle read harder than wood.** 76 against 55 ± 12 for generic wood (likely a dense, finished hardwood).
- **"Some plastic" is wide for a reason.** The washbasin's plastic measured 46 to 67 & the pot's handles 84 to 90; one category answer (70 ± 15) covers all nine category points within 2 std.
- **Corrugated cardboard has no published Shore value**; it measured 75 to 79 on Shore A.

**What this does & does not show.** 31 points, 11 objects, one lab, one pair of hand-held gauges; 20 of the 29 mapped points are on rigid things near the top of a durometer's range. It is a sanity check, not a benchmark. It does not test Young's modulus at all.

**Registered for later, not done here** (each would be a change made after seeing these scores, so each needs fresh data to test): lower the bound's centre using measured readings on rigid surfaces; use the 9 Shore A gaps (or pool both scales) instead of the fallback; treat "an example object in a supplier's chart" as weaker evidence than a datasheet.

**A labelling point for the coordinator.** NeRF2Physics' "brick" is, in its photo, a moulded concrete edging block. It is mapped to `concrete` here. The friction mapping from B16 sends the same object to `brick`; that file was not changed.

**Other measured stiffness or hardness sets with real objects** (none downloaded):

- GelSight Young's Modulus dataset (Burgess et al., arXiv 2406.15304; `huggingface.co/datasets/mburgjr/GelSight-YoungsModulus`): 285 objects with tactile videos & a Young's modulus label, MIT licence, an archive of about 20 GB (over the 500 MB limit, not downloaded). Its labels for soft objects are Shore readings converted to a modulus with a formula, & as far as the paper says its rigid objects take their modulus from material tables, so it would partly test this table against other tables.
- Guo et al., arXiv 2506.19303: 35 household objects with Shore hardness from a digital durometer (PosiTector SHD) & elastic modulus from a tensile tester; no data release found.
- Yuan et al. 2017, arXiv 1704.03955: silicone samples of known Shore hardness, not everyday objects.

Reproduce: `uv run python -m physest.datasets.nerf2physics --fetch` then `uv run python -m eval.answer_keys.hardness` (prints every point).

### B21: what EMMa is worth to us, from its metadata (partial download, 2026-12-20)

EMMa (Standley et al., ICLR 2023) is 2.88 million Amazon listings with photos, mass, price, category & a 182-node material taxonomy. Terms, file format & record layout are in `docs/emma.md`. This section is the counts & a recommendation. Code: `eval/emma/stats.py`; mapping of the taxonomy onto our material table: `eval/emma/material_map.csv`.

**Read this first: these are not counts of the whole dataset.** The 6.7 GB metadata file comes from a Stanford server that delivered 100 to 500 KB/s for half an hour & then 1 to 5 KB/s. 122 MB arrived. Because every record's position is in the index at the end of the file (which did arrive), the pieces that arrived can be read exactly, but they are three small, different places in the file:

| sample | records | what it is |
|---|---|---|
| **front** | 14,941 (0.5%) | the first 32 MB. **Not representative** (see below); shown only to make that point |
| **end** | 7,348 (0.3%) | the 16 MB just before the index |
| **random** | 1,110 (0.04%) | ten 256 KB pieces at random places in the file. The only fair sample, & far too small: 10 clusters |

The file is ordered by something (not by ASIN; probably by data source): the first 200,000 records are all from the Train split, & the front differs from the rest on almost every count. The random pieces & the end agree with each other & with the paper's own figures (paper: 77% with weight; random: 78%), so "end" & "random" are the best available estimate & "front" is a special block. Every percentage below should be read as roughly ±5 points; counts for individual materials are much less certain than that. To be rerun on the full file (`uv run python -m eval.emma.stats ...`, about 10 minutes).

Exact results (from the complete index & splits file, no sampling) are marked **exact**.

#### 1. Counts

All 2,883,694 listings (**exact**) have a `mass` number, 182 material numbers & at least one image hash. That is misleading: many of those values were filled in by the authors' model, & the file marks which. Counting only values that came from a listing:

| share of listings with | front | end | random | rough total (of 2.88 M) |
|---|---|---|---|---|
| a seller-listed mass | 99.8% | 67.9% | 77.6% | about 2.0 to 2.2 M |
| mass filled in by the authors' model | 0.2% | 32.1% | 22.4% | about 0.65 to 0.9 M |
| item dimensions | 29.2% | 69.0% | 64.2% | about 1.9 M |
| package dimensions | 12.5% | 84.8% | 73.2% | |
| listed mass + item dimensions | 29.1% | 62.0% | 59.4% | **about 1.7 M** |
| a material label from the seller's text | 8.5% | 37.1% | 36.9% | about 1.1 M (paper: 30%) |
| listed mass + item dimensions + seller material | 6.5% | 24.2% | 24.1% | about 0.7 M |
| at least one image | 100% | 100% | 100% | 2.88 M; 2.3 to 2.8 images per listing (paper: 2.56; 7,389,213 images) |

**EMMa does have dimensions**: `dimensions` (the item, three numbers in inches) & `package_dimensions` (the box). About 60% of listings have a listed mass & an item size, which is what our estimator needs: roughly 1.7 million, against 31,493 cleaned ABO rows.

#### 2. Mass

- **Units & origin.** Pounds. The paper: "Weight (Mass): 77% of our final dataset contains the product's weight"; its example listing reads "Weight 2.16 lbs". It is the listing's item-weight field, the same field ABO uses: on the 3 listings shared with ABO that had arrived, EMMa's mass equals ABO's `item_weight` to the gram. The paper also describes a package weight ("85% of our final dataset contains the package weight ... Sometimes the Package Weight listed is less than the listed Weight, which indicates an issue with one or both labels"), but **the released file has no package-weight field**.
- **Cleaning.** The paper describes filtering listings (duplicates, missing fields) but no cleaning of the weight values themselves beyond that, & then filling the missing ones with a model. Nothing was weighed.
- **Listed mass per band:**

| band | front | end | random |
|---|---|---|---|
| under 10 g | 4.6% | 4.1% | 4.8% |
| 10 to 100 g | 16.7% | 21.7% | 20.2% |
| 100 g to 1 kg | 52.8% | 51.3% | 45.9% |
| 1 to 10 kg | 17.1% | 18.1% | 22.5% |
| over 10 kg | 8.8% | 4.7% | 6.6% |

  Median listed mass 0.31 to 0.45 kg. About a quarter of listed masses are under 100 g: of the order of 500,000 light objects, the range where our estimator is weakest (B17). Over 90% of those at the end of the file also have an item size.
- **Obvious junk.**
  - **"1.0 lb" is a placeholder for many listings.** It is the most common listed mass everywhere: 13.7% of listed masses at the front, 5.4% at the end, 4.4% in the random pieces, two to five times its neighbours (2.0 lb: 2 to 3%). "0.02 lb" (9 g) is second, about 3%. There is no way to tell a true 1 lb item from a placeholder.
  - Model-filled masses (22 to 32% outside the front) must not be used as truth; one of them reads 22,018,166,784 lb.
  - Sizes: 2.4 to 2.7% of item sizes have three equal numbers (many are 1 x 1 x 1); 0.5 to 0.8% contain a zero.
  - 3 to 5% of mass/size pairs give an effective density under 5 or over 11,500 kg/m3 (lighter than packing foam or denser than lead): wrong units, a pack, or a size for something else.
  - 4.5 to 5.5% of listings are multi-packs (`quantity` over 1) outside the front; whether the mass is per item or per pack is not stated.

#### 3. Materials

- **How the labels were made** (paper, section 3.2): "The raw data for materials is simply a list of seller-entered strings. Sellers can put anything into the materials entry, and so it had to be heavily cleaned and processed. We developed a taxonomy of 182 material types ... We used heuristics to match seller-entered materials strings to nodes in the hierarchy when possible in order to create the final materials labels." Then "11% percent of the entries in the calibration set were manually labeled, focusing on the most difficult instances" (about 2,600 listings), & "we applied the smart-labeling process (Section 5) to 19 of the material nodes ... to refine the the labels for every object in the dataset". So: **seller text matched by string heuristics, not hand-curated & not read off the photo**; plus a classifier's output for 19 nodes (among them Metal, Plastic, Wood, Fabric, Leather); plus model-filled values for everything else. Only the first kind is counted as a label below. Nobody measured how often the seller's word matches what the photo shows; we can't either without the images.
- **The taxonomy.** 182 nodes in a tree (Metal > Alloy > Steel > Stainless Steel > 18/8 Steel; Plastic > Thermoplastic > ABS; ...), listed in `physest/datasets/emma.py`. A listing is labelled with a node & all its ancestors; the paper counts 4.9 labels per object on average. 16 nodes had no seller label in either end sample (mostly "Other ..." leaves).
- **Multi-material share.** Taking the most specific labels only (dropping ancestors), of the listings with seller materials: 28% name one material, 31% two, 24% three, 17% four or more (end sample; front & random within 4 points). **72% of labelled listings are multi-material**, & the label does not say which material is most of the object or which is visible.
- **Label counts per node** (end sample, listings with seller materials, out of 7,348 listings): Metal 1,450; Plastic 1,267; Fabric 918; Synthetic Fabric 694; Thermoplastic 645; Alloy 596; Nylon 592; Steel 405; Leather 376; Electronics 287; Stainless Steel 266; Polyester 257; Wood 222; Rubber 194; Glass 192; Genuine Leather 191; Cotton 165; Aluminum 157; Faux Leather 112; Silicone 98; Polyurethane 98; Ceramic 93; PVC 92. Multiply by about 390 for a dataset-wide guess. The full per-node table is in the JSON the script writes (kept out of the repo).
- **Mapping onto our material table** (`eval/emma/material_map.csv`, one hand-written row & reason per node): 67 nodes are one of our materials ("exact"), 41 are more specific than anything we have & are counted under our generic entry (Teak under wood, Polyester under fabric: "family"), 74 have no honest mapping (generic Metal & Plastic, gems, Electronics, Food ...).
  - **41 of our 55 materials have at least one EMMa node.** The 14 with none: bamboo, particleboard, hardboard, borosilicate glass, granite, polystyrene, foam rubber, expanded polystyrene, corrugated cardboard, carpet, terry cloth, concrete, brick, painted metal.
  - **How many get at least 1,000 labelled examples?** Estimated from the end sample (1 listing there stands for about 390), counting a listing when the material is among its most specific labels:
    - **30 materials clearly yes** (10 or more in the sample, so several thousand in the dataset): fabric, stainless steel, rubber, leather, wood, cotton, aluminum, steel, glass, artificial leather, polyurethane, silicone, PVC, ceramic, brass, paper, polycarbonate, stone, ABS, acrylic, copper, nylon, polyurethane foam, polypropylene, silk, velvet, cardboard, linen, cast iron, oak;
    - **10 uncertain** (2 to 9 in the sample, i.e. somewhere between a few hundred & a few thousand): MDF, polyethylene, walnut, pine, maple, marble, cork, laminate, plywood, beech;
    - **PET: probably not** (1 in the sample, 0 elsewhere).
  - Stricter, counting only listings whose **single** material is ours (the clean examples for a one-label head): about 6% of all listings, of the order of 170,000; **15 materials clearly reach 1,000** (stainless steel, cotton, wood, steel, ceramic, fabric, aluminum, silicone, glass, PVC, brass, paper, acrylic, polycarbonate, rubber) & 7 more are borderline (copper, nylon, ABS, cast iron, silk, leather, polyethylene).
  - For comparison, ABO gave 4,150 single-material listings in total & 24 materials with 30 or more examples. EMMa is roughly 40 times that on the strict count.
  - Cautions written into the mapping: "Acrylic" also means acrylic yarn, "Polyurethane" also PU leather & foam, "Rubber" any rubber, "Leather" (the parent node) includes faux leather & is left unmapped, "Foam" is counted as polyurethane foam because that is what our alias does.

#### 4. Overlap (exact, by ASIN, from the full index)

| with | shared |
|---|---|
| ABO, all 145,615 listings | 699 |
| our cleaned ABO table (31,493 rows) | 463: 412 in EMMa's Train split, 22 Test, 21 Val, 8 Calibration |
| ABO-500 (500 benchmark objects) | **13**: 5 of its train, 2 of its val, **6 of its test objects; all 6 are in EMMa's Train split** |
| image2mass | not checkable: its records carry no ASIN or title (B20). The paper says EMMa was built partly from "the raw image2mass dataset, which has about 3 million listings" & that "listings from the image2mass Amazon test set were excluded from the training set", so heavy overlap should be assumed until an image look-alike check says otherwise (B20 part 2) |

EMMa & ABO are almost disjoint by ASIN (0.5% of ABO), so EMMa is new data, not ABO again. The same product under another ASIN is not detected by this. `emma.iter_training_records` skips all 500 ABO-500 ids & everything outside EMMa's Train split; use it, not `iter_records`, for any training set.

#### 5. Effective density: the same boxed-goods picture as ABO

Listed mass divided by the item's bounding box, single items only:

| | n | 25th | median | 75th | share under 100 kg/m3 |
|---|---|---|---|---|---|
| EMMa front | 4,296 | 53 | 119 | 300 | 43% |
| EMMa end | 4,236 | 75 | 183 | 511 | 32% |
| EMMa random | 630 | 76 | 199 | 470 | 33% |
| EMMa, package box instead (end) | 4,461 | 63 | 131 | 283 | |
| ABO (reported earlier in this file) | | | 142 | | |
| Physics 101, weighed objects (reported earlier in this file) | | | 651 | | |

**Yes, it shares the problem.** A median of 120 to 200 kg/m3 is ABO's regime (142), not that of bare weighed objects (651). The cause is the same: a seller's weight divided by a bounding box that is mostly air (or by a box). EMMa is somewhat denser than ABO because it is not mostly furniture, but a third of its items still come out lighter than cork. Training on EMMa will reinforce what ABO taught, not correct it; it can add small objects & material variety, not the missing "bare object" behaviour.

#### 6. Recommendation

**The binding limit is the server, not the laptop's disk.** All images are one 185 GB file on the same server. At its good rate (about 200 KB/s) that is 11 days; at tonight's rate it is not possible; a cloud machine got no more (about 70 KB/s). So "fetch all 185 GB to rented compute" is not a realistic plan. What is feasible is fetching chosen images one by one with byte-range requests, the way the metadata index was fetched: first the image file's index (the last few hundred MB of the file; size unknown until tried), then about 25 KB per image (185 GB / 7,389,213 images).

(a) **Material-recognition head: worth doing, small.** Take listings from EMMa's Train split whose single most specific seller label maps to one of our materials, cap each material at 2,000 listings, main image only. With about 22 materials reaching the cap or close: **at most about 45,000 images, about 1.1 GB**. At 200 KB/s that is about 1.5 hours of download plus 45,000 small requests (to be spread out politely); embedding takes about 12 minutes on the laptop at the 65 images/s measured in B7. That is 10 times ABO's 3,990 labelled examples, with 15 to 22 materials at 1,000 or more instead of 24 materials at 30 or more. Expect noisy labels (seller text) & a head that is still a "listing photo" head.

(b) **Mass: a targeted subset only, & with modest expectations.** Take listed-mass listings with an item size, quantity 1, mass not exactly 1.0 lb, density between 5 & 11,500 kg/m3, sampled evenly across the five mass bands: 10,000 per band = **50,000 images, about 1.25 GB**, same download time as (a), 13 minutes to embed. The point would be the light bands (under 100 g), where ABO is thin. It will not fix the bare-object failure (section 5), so it should be scored on Physics 101 & the other weighed sets before any more is fetched. The two subsets overlap & can share one fetch.

**Can the provided features replace the images? No, not for a head we can use.**
- `MTL_img_features` (4.9 GB) & `object_embedding_2048` (12.3 GB) are outputs of the authors' own network. Its weights are not released (the downloads page says "Model weights to come soon"), so the same features cannot be computed for a new photo of ours. A head trained on them could never be run on our objects.
- They were trained multi-task on mass, materials & the rest, so a head on top of them partly reads back the labels: any accuracy measured that way is flattering.
- They are still 4.9 to 12.3 GB from the same server (7 to 17 hours at its good rate).
- The one honest use: a ceiling check ("how well can material be predicted from the best listing-photo features?") before spending effort on images. Not recommended ahead of subset (a), which costs less to download.

What already arrived is useful without any images: titles, descriptions, listed mass, size & materials for every listing in the file are a text-to-mass & text-to-material resource (once the file completes).

#### Limits

- **Small, unevenly placed samples**, as stated at the top. The per-material counts in particular are from 7,348 listings scaled by 390; "clearly yes" means 10 or more in the sample.
- The meaning of the "filled in" marks was inferred from the data, not documented: mass & price flags from the values' appearance, the material mask from its match with the paper's list of 19 smart-labelled nodes. The order of the 182 material numbers (alphabetical) was inferred the same way. If either inference is wrong, the material counts are wrong.
- Label precision (does the seller's word match the object?) is not measured.
- "Seller-listed mass" is still a seller's number; the 1.0 lb spike shows how much of it is habit.
- Terms: non-commercial research & education only. Nothing from EMMa is in this repository.

### B27: the search chain uses B26's packaging allowance, & can take B24's support surface (2026-12-20)

**Plain summary.** Three merged pieces were wired into the search chain (`physest/search/`). (1) When a page gives only a net weight, the packaging added on top is now B26's fitted allowance for that kind of package (glass jar, food can, plastic bottle, ...) instead of a flat +18%. (2) `eval/answer_keys/ycb_mass.py` now turns the learned-estimator fallback off, so its table scores search alone. (3) `run_pipeline` & `to_estimate` accept an optional recognised support surface (B24) for friction; nothing changes when none is given, & the chain never makes that vision call itself.

**How the kind of package is chosen** (`to_estimate.package_kind`): B26's frozen word lists (`physest/containers/package_types.py`) read, in order, the photo description's category with its main material, then its features, then the page's title. First one that names a kind wins. The page's body text is not read. If nothing names a kind, B26's "unknown" line is used (shell about 6% of the contents, scatter a factor of 3.3). The std is B26's own scatter for that line (typical shell x sinh(sigma)), combined with the chain's other errors as before.

**Before & after, on data the chain has already been tuned on. This is a replay, not a fresh score.** Both runs are replays from the B19 caches (0 API requests, $0). "Before" is `origin/main` at `15e46a8` with the estimator fallback off; "after" is this change. Nothing was adjusted after looking at these numbers, with one exception that is a bug fix: the first replay showed the object's material text being read for shape words ("... wrapper" in a material named a Mars bar's package); the material is now passed to B26's classifier as a material only.

YCB, 18 weighed objects (mass for 15 of 18 both times). Only the 10 rows whose page gave a net weight alone can change:

| object | measured | before (flat +18%) | error | after (B26 allowance) | error | kind read |
|---|---|---|---|---|---|---|
| Master chef can | 414 g | 351 ± 56 g | -15% | 350 ± 28 g | -16% | food can |
| Cracker box | 411 g | 703 ± 367 g | +71% | 645 ± 324 g | +57% | carton box |
| Sugar box | 514 g | 535 ± 85 g | +4% | 499 ± 38 g | -3% | carton box |
| Tomato soup can | 349 g | 360 ± 188 g | +3% | 358 ± 180 g | +2% | food can |
| Mustard bottle | 603 g | 669 ± 349 g | +11% | 596 ± 298 g | -1% | plastic bottle |
| Tuna fish can | 171 g | 167 ± 87 g | -2% | 175 ± 88 g | +2% | food can |
| Pudding box | 187 g | 130 ± 68 g | -30% | 136 ± 70 g | -27% | carton box |
| Gelatin box | 97 g | 100 ± 52 g | +3% | 108 ± 56 g | +12% | carton box |
| Potted meat can | 370 g | 401 ± 210 g | +8% | 397 ± 200 g | +7% | food can |
| Bleach cleanser | 1131 g | 1204 ± 629 g | +6% | 1056 ± 528 g | -7% | plastic bottle |

| YCB, all 15 objects with a mass | before | after |
|---|---|---|
| mean absolute error | 0.068 kg | 0.060 kg |
| mean relative error | 21% | 19% |
| bias | +0.011 kg | -0.009 kg |
| within 30% of the scale | 12 of 15 | 13 of 15 |
| inside 1 std / 2 std | 14 / 15 of 15 | 14 / 14 of 15 |

"Held-out 3", 10 packaged goods (mass for 8 of 10, 7 inside 1 std & 8 inside 2 std, both times). 4 rows changed:

| product | reference | before | error | after | error | kind read |
|---|---|---|---|---|---|---|
| Lindt Excellence 100 g | 111.6 g | 118.0 ± 61.6 g | +6% | 104.6 ± 52.4 g | -6% | flexible plastic ("black & gold wrapper") |
| Mars bar 51 g | 51.5 g | 60.2 ± 31.4 g | +17% | 54.5 ± 27.3 g | +6% | flexible plastic |
| Quaker Cruesli 450 g | 508.9 g | 531.0 ± 84.0 g | +4% | 494.8 ± 38.0 g | -3% | carton box |
| LU Prince 300 g | 306.9 g | 354.0 ± 184.8 g | +15% | 317.8 ± 161.2 g | +4% | not recognised ("unknown" line) |

**What it means.**

- The change is small on these sets: of the 14 changed rows, 5 moved closer by more than 2 points, 1 moved away by more than 2 (the gelatin box), the rest moved by 2 points or less, & no count of "inside 1 std" changed. A flat 18% happened to suit YCB's cans & boxes, which is where it was set.
- **The two glass jars did not move** (Nutella 1 kg -31%, Barilla pesto +44%). Their chosen pages state an "Item Weight", which the chain prefers to a net weight, so the allowance never ran. For Nutella that "item weight" (2.2 lb) is really the net contents. The per-kind allowance cannot help until that is caught; it is a separate failure.
- **The std on an exact match is now about half as wide** (sugar box 85 to 38 g, Cruesli 84 to 38 g), because B26's scatter is narrower than the old 15%. One object pays for it: the Master Chef coffee can (414 g on the scale, 350 ± 28 g, 2.3 std out; it was 1.1 std out). Its shell is about 116 g against the food-can line's 52 g. B26 already reported that its stds are too small on real weighings; this is one more case. The std was not widened here, because doing so against YCB would be tuning on it.
- Drinks are not covered: their pages give a volume, which the chain reads as capacity, not net weight (S.Pellegrino, still +1,082% from a case weight).
- The support-surface input was only unit-tested with hand-built surfaces. It was not run on photos or scored.

Reproduce (needs the B19 caches in `data/`; free from cache):

```
uv run --locked python -m eval.answer_keys.ycb_mass --run
uv run --locked python -m physest.search.smoke_pipeline --set heldout3
```

### B28: the live test of reverse image search (2026-12-20)

**No clear gain, so it stays off by default.** Sending the photo to Google found the right page for 1 more object of 10 than text search alone (6 against 5), not the 3 more the rule asks for. None of the gain came from an ordinary photo, & it added no mass: both runs gave the same two.

**The question.** For an object with no brand or logo in sight, does sending the photo to Google Cloud Vision's web detection put the right product page among the candidates, & does that give a right mass? The ten objects (`heldout4` in `physest/search/smoke_pipeline.py`), what counts as the right page & the success rule were pushed in commit `639f092` before any lookup. (The README's protocol says merged; a pushed commit was used instead.) Each run was done once, text only first, then with the photo, on the same cache, estimator fallback off. No code or list was changed in between or after.

| object | photo | right page among candidates: text only | with photo | right page read: text only | with photo | mass, the same in both runs | published | error |
|---|---|---|---|---|---|---|---|---|
| Drinking glass (Iittala Kartio 21 cl) | ordinary | [yes](https://www.amazon.co.jp/-/en/iittala-Kartio-Tumbler-Water-Pieces/dp/B008YA7X6W) | yes, same page | yes | yes | 376 ± 189 g | 194.5 g | +94% |
| Chair (Emeco 1006) | ordinary | [yes](https://www.paletteandparlor.com/products/1006-navy-chair-by-emeco) | yes, same page | yes | yes | none | 3,175 g | |
| Stool (Tolix H45) | ordinary | [yes](https://www.remodelista.com/products/tolix-stool-h45/) | yes, same page | yes | yes | 3,400 ± 1,700 g | 3,400 g | 0% |
| Lemon squeezer (Alessi Juicy Salif) | ordinary | [yes](https://www.stardust.com/alessi-juicy-salif.html) | yes, same page | yes | yes | none | 595 g | |
| Teapot (Rosenthal TAC) | ordinary | no | no | no | no | none | 725 g | |
| Robot wheel (Adafruit 3757) | catalogue | no | **[yes](https://thepihut.com/products/skinny-wheel-for-tt-dc-gearbox-motors)** | no | **yes** | none | 11.7 g | |
| Cutting board (Woodstone) | catalogue | no | no (*) | no | no | none | 1,300 g | |
| Garden scoop (Burgon & Ball) | catalogue | no | no (*) | no | no | none | 190 g | |
| Wire basket (Muji) | catalogue | [yes](https://www.muji.us/products/stainless-steel-wire-basket) | yes, same page | yes | yes | none | 550 g | |
| Bookend (Muuto Compile) | catalogue | no | no | no | no | none | 800 g | |

(*) **A mistake in the block list.** Manufactum's Dutch & Belgian sites (`manufactum.nl`, `manufactum.be`) were not blocked, & the photo run found [the board](https://www.manufactum.nl/snijplank-woodstone-a211184/) & [the scoop](https://www.manufactum.nl/handschop-roestvrij-staal-a76617/) there. That is the same shop the photo & the published weight came from, which the protocol says to block, so they are counted as not found. Counting them, as the list's literal wording would, makes it 8 against 5. The verdict is the same: no gain from an ordinary photo & no added mass. Neither page was read.

| | ordinary: text only | ordinary: with photo | catalogue: text only | catalogue: with photo | all: text only | all: with photo |
|---|---|---|---|---|---|---|
| right page among candidates | 4 of 5 | 4 of 5 | 1 of 5 | 2 of 5 (4 with the Manufactum pages) | 5 of 10 | 6 of 10 (8) |
| right page read | 4 | 4 | 1 | 2 | 5 | 6 |
| right page chosen & gave a mass | 2 | 2 | 0 | 0 | 2 | 2 |
| masses given | 2 | 2 | 0 | 0 | 2 | 2 |
| within 30% | 1 | 1 | 0 | 0 | 1 | 1 |
| off by more than 2x | 0 | 0 | 0 | 0 | 0 | 0 |

| success rule (all three needed) | result |
|---|---|
| right page for at least 3 more of the 10 | no: +1 (+3 with the Manufactum pages) |
| at least 1 of those from an ordinary photo | no: 0 |
| adds more masses within 30% than masses off by more than 2x | no: adds 0 of each |

"Right page" was judged by hand from the full candidate lists (200 pages for text only, 329 with the photo).

**What happened.**

- **Most pages Google returned do not show the object.** After blocking, it gave 130 pages. For 92 of them Google's own answer lists no matching picture; they follow its guess at a label instead. The drinking glass was labelled "wood" & came back with 20 pages about timber. The bookend was labelled "chair". None of the 92 is a right page.
- **Ordinary photos: other copies of the picture, not shops.** The matches were pages reusing the same Wikimedia photo. One, a review of the squeezer, is a right page, but text search already had several of those. The teapot gave no pages at all.
- **Catalogue photos: Google found the photo's own shop for all 5,** mostly sites blocked on purpose. Outside that shop, the wheel is the only object it found a right page for that text search had missed.
- **The wheel's right weight was read, then refused.** Two right pages (The Pi Hut & Core Electronics) both say 11.7 g, exactly the published weight. The matcher gave both "none": the photo shows no brand, & this product has no full published size to compare. Better search alone would not fix this; the matcher accepts a page only on size or name.
- **Text search did better on the ordinary photos than expected.** The model named Iittala, Emeco, Tolix & Alessi from shape alone. These are famous designs, so this says little about everyday objects.
- The glass's +94% is a pair: the page gives 390 g for "2 Pieces" & the chain did not divide it.

**Spend.** Anthropic $0.40 for both runs ($0.394 text only, $0.007 with the photo, which reused the cache; `claude-haiku-5-5`), of $2 allowed. Google 10 photos, $0.035 at list price before the free monthly units, of 30 allowed. No run crashed & no Google request failed.

**Limits.**

- Ten objects is small, & a one-object difference is within luck.
- A catalogue photo is already on the web, so it is easier to find than a phone photo. The "ordinary" photos here are also already online, on Wikimedia Commons, so even they are easier than a new one. No fresh phone photo was tested.
- Blocking the source shop is strict: with a real catalogue photo, that shop's page would have been available.
- The scoop's published weights differ between shops (190 to 224 g). It gave no mass, so this did not matter.

**Ideas, not tried** (they were seen after the result, so they need a new list to test): drop pages for which Google lists no matching picture; use the product names Google also returns, which the chain ignores (it named "Emeco 1006", "Skinny Wheel for TT DC Gearbox Motors" & "Alessi Juicy Salif Citrus Squeezer"); let a full picture match count as evidence in the matcher.

**Also in this change:** the photo is now rebuilt without its metadata (location, time, camera name, comments) before it goes to Google.

Reproduce (needs both keys; about $0.40 & 10 Google photos):

```
uv run --env-file .env python -m physest.search.smoke_pipeline --set heldout4 --cache-dir data/b28/cache --trace-dir data/b28/traces_text
uv run --env-file .env python -m physest.search.smoke_pipeline --set heldout4 --cache-dir data/b28/cache --trace-dir data/b28/traces_photo --reverse-image
```

### B29: classify then weigh vs the estimator vs direct reasoning (2026-12-20)

Question: on objects nobody looked up, which way of guessing weight is best? Rules (written & committed before any paid call): `docs/b29_rules.md`. Code: `physest/estimator/b29.py`.

- **Estimator:** `predict` with the default bundle (ABO + image2mass), photo & measured size.
- **Classify then weigh:** Haiku (`claude-haiku-5-5`) sees only the photo & names a fine-grained category & materials. The text is matched, with SigLIP 2's text tower, to the 30 nearest ABO training-listing titles (31k listings, ABO-500 & validation rows removed). Weight = their median bbox density x the measured box; range = their 16th to 84th percentiles.
- **Direct reasoning:** a separate Haiku call sees the photo & the measured size, reasons about parts & materials, & gives a weight & a 68% range.
- Sets: HILO 237 objects (all with a view photo), Physics 101 100 (catalogue photo; box = cube of the measured volume), image2mass household 56 (photo `_1`). No subsets. 393 of 394 objects scored (Physics 101 `foam_05`: the vision answer failed to parse even after the retry).
- e = |ln(pred / true)|: 0.69 is a factor of 2, 0.41 a factor of 1.5. "Range" = share of objects whose true weight fell inside the method's stated ~68% range.

| set | method | n | median e | mean e | within 1.5x | within 2x | truth in range |
|---|---|---|---|---|---|---|---|
| HILO | estimator | 237 | 0.46 | 0.64 | 43% | 66% | 73% |
| HILO | classify then weigh | 237 | 0.76 | 0.89 | 29% | 48% | 66% |
| HILO | direct reasoning | 237 | 0.48 | 0.70 | 45% | 66% | 47% |
| Physics 101 | estimator | 100 | 0.57 | 0.96 | 41% | 57% | 65% |
| Physics 101 | classify then weigh | 100 | 2.29 | 2.20 | 6% | 13% | 31% |
| Physics 101 | direct reasoning | 100 | 0.66 | 0.75 | 31% | 53% | 36% |
| household | estimator | 56 | 0.34 | 0.42 | 57% | 86% | 84% |
| household | classify then weigh | 56 | 0.88 | 1.02 | 30% | 43% | 66% |
| household | direct reasoning | 56 | 0.35 | 0.38 | 59% | 88% | 48% |
| pooled | estimator | 393 | 0.46 | 0.69 | 45% | 67% | 72% |
| pooled | classify then weigh | 393 | 0.99 | 1.24 | 23% | 38% | 57% |
| pooled | direct reasoning | 393 | 0.48 | 0.67 | 43% | 66% | 44% |

Examples of what the vision model called things (method 2's input, with the nearest training title it matched): "white plastic hand scoop with a short scoop bowl & a long cylindrical handle" -> "AmazonBasics Light-Weight Plastic Cutlery Set"; "desktop stapler (light grey full-size staple press), molded plastic body" -> "AmazonBasics Plastic Desk Organizer Bundle"; "expanded polystyrene foam block" -> a protein shaker bottle (wrong); "capacitive stylus pen" -> "AmazonBasics Stylus Pen for Touchscreen Tablet Devices". The categories are good; the table lookup is where it goes wrong.

#### What it says

- **Classify then weigh is clearly the worst:** about twice the error of the other two (pooled median 0.99 vs 0.46 & 0.48), & on Physics 101 it is off by a factor of 10 in the middle (median predicted / true 0.11). It under-predicts everywhere (median predicted / true 0.65 on HILO, 0.67 on household).
- **The estimator & direct reasoning are a tie on accuracy.** The estimator is ahead on Physics 101 (0.57 vs 0.66) & pooled by a hair (0.46 vs 0.48); direct is ahead by a hair on household & is the only one with a lower mean error pooled (0.67 vs 0.69). None of these gaps is bigger than the noise at these sizes.
- **They differ on the stated range.** The estimator's ~68% range holds the truth 72% of the time pooled (65% to 84% per set); direct reasoning's holds it only 44% (36% to 48%), so its ranges are too narrow by about half. For a planner that needs a trustworthy spread, the estimator is better; for a bare number, Haiku looking at the photo & the size is about as good as a trained head.
- **Why classify then weigh fails (a diagnosis, not tested further):** ABO is furniture & household goods, & its titles are marketing text (brands, pack sizes, languages), so the 30 nearest titles to "ceramic ramekin" or "foam block" are often unrelated products (a protein shaker, a luggage set). The median density of an unrelated product is not the density of the object. Listing boxes also carry packaging air, so densities from them under-predict objects that fill their box (Physics 101's cube stand-in fills it completely).

#### Limits

- Small sets, one run each, no confidence intervals; differences under about 0.05 in median e are not a ranking.
- HILO's objects are coated matte white, so the vision model had no material cue (it said so, & guessed from shape).
- Haiku may have seen these products or datasets in training (household items, Physics 101 photos), which would flatter methods 2 & 3 & not the estimator's training; it is also not the strongest model, so a larger model could do better on method 3.
- Method 2's table only has ABO (image2mass has no titles), so it is weakest for small everyday items. A better match (product-type labels, or a reranker) was not tried: the rules were fixed before the run.
- Physics 101's box is the cube of the measured volume, not a real bounding box; this hurts method 2 most.
- Crash fix, stated: 106 vision answers (mostly the direct call) were cut off at `max_tokens=600` in the first run; failed parses are now retried once with `max_tokens=3000`. Prompts & the rules were not changed, & answers that parsed the first time were kept as they were. A text-tower API change (`get_text_features` returns an output object) was also fixed before any prediction was looked at.
- Spend (ledger): 894 requests in total (106 of them the retries), $0.21 for everything including the 3-object cost check.

Reproduce: `uv run --env-file .env python -m physest.estimator.b29` (needs the ABO + image2mass bundle & the test-set photos under `data/`), then `... b29 --score`.

### B30: does combining two weight guesses beat each alone? (2026-12-20)

Rules: `docs/b30_rules.md` (committed before any paid call). Code: `physest/estimator/b30.py`. Same two guesses as B29, rerun
as merged (estimator; Haiku reasoning from photo & size), then combined in log space. C1 = mean of the two log masses with
the estimator's log-std (primary). C2 = precision-weighted (secondary). 394 objects (B29's 393 plus one that only failed
B29's classify step); all four methods scored on the same objects. Spend $0.14.

| set | method | n | median e | mean e | within 1.5x | within 2x | truth in range |
|---|---|---|---|---|---|---|---|
| hilo | estimator | 237 | 0.46 | 0.64 | 43% | 66% | 73% |
| hilo | direct | 237 | 0.50 | 0.71 | 43% | 65% | 45% |
| hilo | C1 | 237 | 0.43 | 0.60 | 48% | 65% | 74% |
| hilo | C2 | 237 | 0.43 | 0.63 | 47% | 67% | 42% |
| phys101 | estimator | 101 | 0.58 | 0.99 | 41% | 56% | 64% |
| phys101 | direct | 101 | 0.62 | 0.70 | 39% | 58% | 40% |
| phys101 | C1 | 101 | 0.58 | 0.79 | 36% | 57% | 75% |
| phys101 | C2 | 101 | 0.58 | 0.75 | 33% | 63% | 31% |
| household | estimator | 56 | 0.34 | 0.42 | 57% | 86% | 84% |
| household | direct | 56 | 0.26 | 0.32 | 71% | 93% | 57% |
| household | C1 | 56 | 0.26 | 0.30 | 70% | 93% | 95% |
| household | C2 | 56 | 0.25 | 0.30 | 79% | 91% | 48% |
| **pooled** | estimator | 394 | 0.46 | 0.70 | 45% | 66% | 72% |
| **pooled** | direct | 394 | 0.46 | 0.65 | 46% | 67% | 45% |
| **pooled** | **C1** | 394 | **0.43** | 0.61 | 48% | 67% | **77%** |
| **pooled** | C2 | 394 | 0.42 | 0.62 | 48% | 69% | 40% |

Paired, mean e(C1) - e(other) with a 95% bootstrap interval over objects (seed 0, 4000; negative = C1 better):

| comparison | pooled | HILO | Physics 101 | household |
|---|---|---|---|---|
| C1 vs estimator | -0.094 [-0.144, -0.044] | -0.045 [-0.107, +0.017] | -0.194 [-0.312, -0.079] | -0.120 [-0.201, -0.056] |
| C1 vs direct | -0.045 [-0.095, +0.007] | -0.111 [-0.174, -0.050] | +0.095 [-0.024, +0.223] | -0.015 [-0.079, +0.046] |

#### What it says

- **C1 beats the estimator alone, clearly:** 0.094 lower mean error pooled, interval excludes 0 (better on all three sets, interval excludes 0 on two).
- **C1 vs direct is a lean, not a win:** 0.045 lower pooled, interval just touches 0 [-0.095, +0.007]. Better on HILO, worse (not significantly) on Physics 101, a wash on household. The median error moves 0.46 -> 0.43, a small step.
- **C1's range is the best of the four:** truth inside 77% (nominal about 68%), as the estimator's own log-std is kept & the centre is better.
- **C2 (precision weighting) is not better than C1** on accuracy (median 0.42 vs 0.43, mean 0.62 vs 0.61) & its range is too tight (truth inside only 40%), because direct's stated ranges are narrow & overconfident (45% coverage) so C2 trusts them too much. C1 is the one to use.
- **Verdict:** averaging helps, mostly by pulling the estimator toward the direct answer; against direct alone the gain is small & not clear-cut. Worth keeping C1 only if confirmed on fresh objects.

#### Limits

- These are the SAME objects B29 reported on; the combination was chosen after seeing B29's tie. A gain here needs confirming on fresh objects before it is believed.
- Haiku answers vary a little between runs: the direct answers here are a fresh run (not B29's, whose cache was deleted), so numbers differ slightly from B29's (e.g. 0.46 vs 0.48 median for direct).
- Physics 101 uses a cube from the measured volume as its size (not the true box); HILO objects are matte white. Objects in the three sets differ a lot in count (237, 101, 56), so pooled numbers lean on HILO.
- Crash fixes: the first run lost 5 estimator answers (then 2) to threads racing on a lazy `transformers` import; the imports now happen once before the thread pool & the run was repeated (vision answers came from the cache, no extra spend). No prompt or rule was changed.
- Only 394 objects & one weight-guessing model; the bootstrap treats objects as independent.

Reproduce: `uv run python -m physest.estimator.b30 --score` (after the paid run, `uv run --env-file <.env> python -m physest.estimator.b30`).

### B31: our weight guessing on ABO-500, next to published numbers (2026-12-20)

Rules fixed before any paid call: `docs/b31_rules.md`. Code: `physest/estimator/b31.py` (B29/B30 code unchanged). Spend $0.21 (677 requests, `claude-haiku-5-5`); one run, no crash fixes, no failed answers (500 of 500 objects, all three methods).

Setup: ABO-500's 100 test objects (headline) & all 500. One input photo per object: the listing's main catalogue photo. Size: the listing's own length/width/height. Metrics as NeRF2Physics defines them (natural log, mean over objects). The published rows are copied from their papers' tables, so they use THEIR inputs, & differ among themselves in object set (see the rules file).

| Method | objects | ALDE | ADE (kg) | APE | MnRE | source |
|---|---|---|---|---|---|---|
| NeRF2Physics | test, 100 | 0.771 | 8.730 | 1.061 | 0.552 | published, their inputs: 30 posed views + NeRF (their Table 1) |
| NeRF2Physics (re-run) | 500 per PUGS | 0.736 | 12.725 | 1.040 | 0.564 | published, their inputs (PUGS Table I) |
| PUGS | 500 per PUGS | 0.661 | 9.461 | 0.767 | 0.576 | published, their inputs: calibrated multi-view + 3D Gaussians |
| VoMP | not stated | 0.631 | 8.433 | 0.887 | 0.576 | published, their inputs (via Gen2Physics Table 1) |
| Gen2Physics | not stated | 0.651 | 8.447 | 1.170 | 0.600 | published, their inputs: generated meshes (its own Table 1) |
| **Ours: estimator** | test, 100 | 0.374 | 5.212 | 0.461 | 0.714 | 1 photo + listed size |
| **Ours: vision model direct** | test, 100 | 0.445 | 4.743 | 0.486 | 0.673 | 1 photo + listed size |
| **Ours: C1** | test, 100 | 0.361 | 3.938 | 0.404 | 0.720 | 1 photo + listed size |
| Ours: estimator / direct / C1 | all 500 | 0.462 / 0.553 / 0.470 | 4.917 / 4.962 / 4.189 | 0.498 / 0.585 / 0.474 | 0.724 / 0.697 / 0.729 | 1 photo + listed size |

Truth inside our stated ~68% range (test, 100): estimator 72%, direct 46%, C1 67%. Median |ln(p/t)| on test: 0.36 / 0.37 / 0.33.

**Training check:** 0 of the 500 ABO-500 ids are in the ABO train or validation pools the estimator used (printed by the run). image2mass has no Amazon ids, so that side was checked only by photo similarity.

**Near-copy problem (important).** ABO lists variants of one product under different ids, often with the same photo & weight. 82 of the 100 test objects (409 of 500) have a training photo at embedding similarity >= 0.9; the default bundle was trained with these in (B15's "standard" protocol), & the checkpoint was not retrained. Where the near-copy is the same product with the same weight, that is partly memorising the answer. On the 18 test objects with no near-copy: estimator ALDE 0.525 (APE 0.834, MnRE 0.649), direct 0.488, C1 0.439 (MnRE 0.679), range hit 78% / 50% / 72%. On the 87 of 500 without: 0.418 / 0.423 / 0.377. The no-near-copy numbers are the more honest ones for the estimator, but n = 18 is small (no interval computed).

**Verdict on comparability.** Not like-for-like, so no claim of "beating" the published methods. (1) They get no weight labels from ABO & use multi-view reconstructions (some may recover scale from dimensions or a VLM); we give a single photo plus the true box, which carries most of the information about mass. (2) Our estimator is trained on ~28k other ABO listings (& image2mass) with near-copies of the test products; they are zero-shot (NeRF2Physics' own regressor aside). (3) The direct vision-model guess, which has no ABO training, reaches ALDE 0.445 on test, also below the published numbers, which says that single photo + exact size is simply an easier input than what they use. What the table does show: with a size given, a photo-based guess lands near 0.4 to 0.5 ALDE on this benchmark; on objects with no near-copy the estimator is no better than the vision model alone (0.525 vs 0.488), so C1's gain over the estimator comes mostly from the no-copy cases.

Limits: published numbers read via a page summariser (their text & tables, not re-derived; VoMP's own paper was not read; the test/all-500 split behind VoMP & Gen2Physics numbers is unstated); one run, no bootstrap intervals; 100 test objects; Haiku answers vary a little between runs; photos are 256 px catalogue images (ABO's own).

Reproduce: `uv run python -m physest.estimator.b31 --score` (paid run: `uv run --env-file <.env> python -m physest.estimator.b31`).

### B32: a clean ABO-500 comparison, with & without the size (2026-12-21)

Rules fixed before any paid call or score (commit 1335fa2): `docs/b32_rules.md`. Code: `physest/estimator/b32.py`, the `--drop-abo500-copies` flag of `run_image2mass.py`. Spend $0.07 (one run of 472 requests plus a 3-object check, `claude-haiku-5-5`; version "size given" re-used B31's cached answers); one run, no crash fixes, no failed answers (500 of 500, all methods, both versions).

**The clean bundle.** Same recipe & seeds as the default (ABO + image2mass, family split, seed 0), then every product that is a near-copy of ANY of the 500 ABO-500 objects removed (photo similarity >= 0.9, B31's rule, or the same listing title): ABO train 28,872 -> 25,741 (3,131 removed: 3,114 by photo, 5 by title, 12 both), ABO validation 2,608 -> 2,396 (212), image2mass train 128,958 -> 128,893 (65), image2mass validation 14,191 -> 14,186 (5). **3,413 products removed in all** (11% of ABO's, 0.05% of image2mass's). Validation ALDE 0.418 with size / 0.552 photo only (default: 0.430 / 0.549; different validation sets, so about equal). Training took 231 s on the M1 Pro (heads 70 s & 60 s; the rest is loading embeddings & building families). Saved to `checkpoints/b32_clean` (git-ignored; image2mass-trained, non-commercial only).

**Two versions.** *Size given* = B31's setup (one catalogue photo + the listing's own box; vision model B29's direct prompt, unchanged). *Size not given* = the estimator's photo-only head; the vision model sees the photo alone with a new prompt (written in the rules before any call); C1 combines those two. Metrics as the papers define them (natural log, means over objects).

| Method | objects | ALDE | ADE (kg) | APE | MnRE | source |
|---|---|---|---|---|---|---|
| NeRF2Physics | test, 100 | 0.771 | 8.730 | 1.061 | 0.552 | published, their inputs: 30 posed views + NeRF (their Table 1) |
| NeRF2Physics (re-run) | 500 per PUGS | 0.736 | 12.725 | 1.040 | 0.564 | published (PUGS Table I) |
| PUGS | 500 per PUGS | 0.661 | 9.461 | 0.767 | 0.576 | published: calibrated multi-view + 3D Gaussians |
| VoMP | not stated | 0.631 | 8.433 | 0.887 | 0.576 | published (via Gen2Physics Table 1) |
| Gen2Physics | not stated | 0.651 | 8.447 | 1.170 | 0.600 | published: generated meshes |
| **Ours, size given: estimator** | test, 100 | 0.410 | 4.020 | 0.409 | 0.699 | 1 photo + listed size, clean bundle |
| **Ours, size given: vision model** | test, 100 | 0.445 | 4.743 | 0.486 | 0.673 | same |
| **Ours, size given: C1** | test, 100 | 0.370 | 3.569 | 0.376 | 0.715 | same |
| Ours, size given: estimator / vision / C1 | all 500 | 0.519 / 0.553 / 0.490 | 5.033 / 4.962 / 4.401 | 0.475 / 0.585 / 0.451 | 0.692 / 0.697 / 0.716 | same |
| **Ours, size not given: estimator** | test, 100 | 0.567 | 5.452 | 0.547 | 0.641 | 1 photo only, clean bundle |
| **Ours, size not given: vision model** | test, 100 | 0.535 | 5.352 | 0.650 | 0.648 | same |
| **Ours, size not given: C1** | test, 100 | 0.500 | 4.488 | 0.497 | 0.660 | same |
| Ours, size not given: estimator / vision / C1 | all 500 | 0.556 / 0.516 / 0.486 | 6.403 / 6.055 / 5.533 | 0.525 / 0.645 / 0.504 | 0.637 / 0.670 / 0.673 | same |

Truth inside our stated ~68% range, test (100): size given 73% / 46% / 73% (estimator / vision / C1); size not given 63% / 46% / 63%. All 500: 72% / 53% / 72% & 64% / 49% / 71%. Median |ln(p/t)|, test: 0.31 / 0.37 / 0.30 & 0.39 / 0.37 / 0.38.

**Paired bootstrap, mean e(C1) - e(other) in ln units, 95% interval (over objects, seed 0, 4000 draws; negative = C1 better):**

| | C1 vs estimator | C1 vs vision model |
|---|---|---|
| size given, test (100) | -0.040 [-0.090, +0.008] | -0.075 [-0.125, -0.027] |
| size given, all 500 | -0.029 [-0.054, -0.002] | -0.063 [-0.090, -0.036] |
| size not given, test (100) | -0.066 [-0.132, +0.002] | -0.035 [-0.096, +0.023] |
| size not given, all 500 | -0.071 [-0.101, -0.042] | -0.030 [-0.057, -0.001] |

**What it says.**
- **Removing the near-copies costs the estimator about 0.04 ALDE on the test split** (size given: 0.374 with them, B31, to 0.410 without; C1 0.361 to 0.370; all 500: 0.462 to 0.519). The estimator still scores far better than the published methods, so most of its edge is not memorisation. (B31's 0.525 for the 18 test objects that had no near-copy is on a different, harder set of objects & is not comparable with 0.410 on all 100.)
- **C1 is the best of the three in all four settings, but the margins are small.** Against the vision model it is clearly better with the size given (test & 500) & marginally on 500 without; against the estimator the 100-object intervals include 0 (just) & the 500-object ones exclude it. On 100 objects the data cannot separate C1 from its better half.
- **Without the size the estimator is the weakest member** (0.567 test) & the vision model, which must also guess the scale, is about level with it; C1 gains most from the pairing here (-0.07 on 500 against the estimator). The range is better calibrated too (71% of truths inside on 500).

**Verdict on comparability.** Closer than B31 but still not like-for-like, so no claim of "beating" the published methods. (1) Leakage is reduced, not shown to be gone: by B31's rule no product with a similar photo or the same title remains in training, but ABO-500 & our training data are the same kind of Amazon catalogue listings (same sellers, photo style, & weight conventions), the 0.9 rule can miss a differently photographed variant, & the vision model (Haiku) may have seen these products. The published methods are zero-shot on ABO-500 with no such catalogue training. (2) Inputs differ: they use 30 posed views reconstructed in 3D; we use ONE 256 px catalogue photo. "Size not given" is the closer setting (they are not listed as receiving a box), though a multi-view model can recover scale in ways we cannot; "size given" adds the exact box, which carries most of the information about mass. (3) Their object sets for the 500-object rows are as stated in PUGS & Gen2Physics, whose splits are not fully stated; their numbers are read from the papers' tables, not re-run. The fair reading: a catalogue-trained one-photo estimator with a vision-model second opinion is about 0.5 ALDE with no size & about 0.4 to 0.5 with it, below the published 0.63 to 0.77, but the comparison mixes training regimes & inputs.

Limits: 100 test objects; one run (Haiku answers vary a little between runs); the vision model's photo-only prompt was written once (no variants tried); published numbers copied from papers; one training seed for the clean bundle (differences of about 0.02 ALDE are noise, per B20).

Reproduce: `uv run python -m physest.estimator.run_image2mass --drop-abo500-copies --out-both checkpoints/b32_clean` (4 min), then `uv run --env-file <.env> python -m physest.estimator.b32` (paid, $0.07) & `uv run python -m physest.estimator.b32 --score`.


### B35: fixes to the photo guess (2026-12-21)

**This is a regression check, not fresh evidence.** An audit found six problems by studying these same objects, & suggested the fixes from them. So the tables can show that nothing broke; they cannot confirm the gains, which are flattered by having been chosen here. Confirming them needs objects nobody has looked at. No API call, no training: saved predictions & cached vision answers only. Code: `physest/estimator/b35.py`.

#### What changed

1. **Unfamiliar photos keep the model's own center; only the range widens.** Before, the center was also pulled toward one fixed density (about 419 kg/m^3). A very unfamiliar photo still carries source `default` & its note now says "low-trust guess".
2. **The combined guess's range depends on disagreement.** Its log-std is sqrt(s^2 / 2 + gap^2 / 4): s is the estimator's log-std, gap the difference of the two log masses. Before, it was a copy of s, whether the two guesses agreed or not.
3. **No size: the two guesses are combined there too**, with B32's photo-only prompt. Before, the estimator answered alone.
4. **Impossible sizes are ignored.** A side under 1 mm or over 5 m (the limits the training listings had to pass) gives the photo-only answer & a note "SIZE IGNORED".
5. **Photos:** the rotation tag is applied & transparent backgrounds become white, for the estimator. WebP is re-encoded as JPEG for the vision model; JPEG & PNG files are still sent byte for byte.
6. **No trained model on disk** now gives a warning & a note with the build commands.

#### Old live path against new

ALDE = mean |ln(pred / true)|; median is of the same error. "Range" = share of true weights inside +-1 (68%) or +-1.96 (95%) log-stds. "Typical log-std" is the median width. Last column: change in ALDE with a paired bootstrap 95% interval (objects, seed 0, 4000 draws; negative = new is better). HILO, Physics 101, household & YCB-14 use the default bundle; ABO-484 (the ABO-500 objects whose listing passes the limits) uses B32's clean one.

Combined guess, size given:

| set | n | ALDE old | ALDE new | median old | median new | 68% range old | new | 95% range old | new | typical log-std old | new | new - old, paired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HILO | 237 | 0.600 | 0.581 | 0.431 | 0.411 | 74% | 69% | 94% | 96% | 0.80 | 0.73 | -0.018 [-0.034, -0.004] |
| Physics 101 | 101 | 0.794 | 0.754 | 0.576 | 0.548 | 75% | 68% | 92% | 94% | 0.82 | 0.83 | -0.040 [-0.082, -0.002] |
| household | 56 | 0.301 | 0.296 | 0.257 | 0.257 | 95% | 86% | 100% | 98% | 0.66 | 0.52 | -0.005 [-0.014, +0.001] |
| these three pooled | 394 | 0.607 | 0.585 | 0.430 | 0.421 | 77% | 71% | 94% | 96% | 0.78 | 0.70 | -0.022 [-0.037, -0.009] |
| ... of them, unfamiliar photo | 142 | 0.728 | 0.667 | 0.608 | 0.541 | 82% | 77% | 98% | 97% | 1.35 | 1.05 | -0.061 [-0.101, -0.023] |
| ABO-484 clean | 484 | 0.367 | 0.370 | 0.286 | 0.285 | 73% | 65% | 94% | 91% | 0.45 | 0.38 | +0.003 [-0.001, +0.008] |
| YCB-14 | 14 | 0.571 | 0.547 | 0.417 | 0.406 | 93% | 86% | 100% | 100% | 1.34 | 1.00 | -0.024 [-0.097, +0.059] |

Estimator alone (`vision=False`), size given:

| set | n | ALDE old | ALDE new | median old | median new | 68% range old | new | 95% range old | new | typical log-std old | new | new - old, paired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HILO | 237 | 0.645 | 0.592 | 0.464 | 0.454 | 73% | 76% | 95% | 96% | 0.80 | 0.80 | -0.053 [-0.084, -0.024] |
| Physics 101 | 101 | 0.988 | 0.918 | 0.584 | 0.541 | 64% | 70% | 86% | 86% | 0.82 | 0.82 | -0.070 [-0.153, +0.004] |
| household | 56 | 0.421 | 0.387 | 0.340 | 0.340 | 84% | 86% | 98% | 98% | 0.66 | 0.66 | -0.034 [-0.105, +0.003] |
| these three pooled | 394 | 0.701 | 0.646 | 0.463 | 0.459 | 72% | 76% | 93% | 94% | 0.78 | 0.78 | -0.055 [-0.084, -0.028] |
| ... of them, unfamiliar photo | 142 | 0.875 | 0.723 | 0.620 | 0.567 | 74% | 85% | 96% | 97% | 1.35 | 1.35 | -0.152 [-0.234, -0.078] |
| ABO-484 clean | 484 | 0.416 | 0.417 | 0.308 | 0.306 | 72% | 72% | 89% | 89% | 0.45 | 0.45 | +0.001 [-0.003, +0.008] |
| YCB-14 | 14 | 0.643 | 0.464 | 0.539 | 0.331 | 86% | 86% | 100% | 100% | 1.34 | 1.34 | -0.178 [-0.312, -0.061] |

No size given (old = the estimator alone, new = combined):

| set | n | ALDE old | ALDE new | median old | median new | 68% range old | new | 95% range old | new | typical log-std old | new | new - old, paired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ABO-484 clean | 484 | 0.532 | 0.464 | 0.392 | 0.327 | 65% | 65% | 92% | 91% | 0.55 | 0.46 | -0.068 [-0.101, -0.035] |

The 5 ABO-500 objects whose size is now refused (old = that size used, new = photo only):

| set | n | ALDE old | ALDE new | median old | median new | 68% range old | new | 95% range old | new | typical log-std old | new | new - old, paired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| refused sizes | 5 | 12.694 | 0.798 | 15.102 | 0.965 | 0% | 60% | 0% | 100% | 0.95 | 1.13 | -11.896 [-14.137, -7.415] |

#### What it says

- **Nothing got clearly less accurate.** The center change lowers pooled ALDE by 0.022 on the three sets, all of it from the 142 unfamiliar photos (0.061 there). ABO-484 is flat, as expected: almost none of its photos are unfamiliar. On YCB-14 the combined guess cannot be told apart from before (14 objects).
- **The ranges are narrower on most sets, & that has a cost on ABO.** Pooled over the three sets, 68% coverage goes from 77% to 71% & 95% coverage from 94% to 96%, both close to nominal. On ABO-484 they drop from 73% to 65% & from 94% to 91%, slightly too narrow. The formula treats the two guesses' errors as partly separate; where they share a bias, agreement is overrated.
- **Without a size, combining helps by 0.068** on ABO-484, which is B32's finding again on the same objects, not a second confirmation.
- **Without a size, keeping the center is mixed** (estimator alone, checked in passing): ALDE goes 0.783 -> 0.826 on HILO, 1.770 -> 1.609 on Physics 101, 0.601 -> 0.613 on household. Slightly better pooled, but not a clear win; there is no cached photo-only vision answer for these sets, so the combined guess was not scored.

#### Checks

- Published rows still come out of the old functions: `b30 --score`, `b31 --score`, `b32 --score` & `bench_v1_mass --score` on the saved files give the B30, B31, B32 & Benchmark v1 numbers. Recomputing the old rule from stored embeddings matches the saved estimator answers to 0.0011 in ln units (the embeddings are stored rounded).
- All 894 benchmark photos (HILO, Physics 101, household, ABO-500) are read pixel for pixel as before, & all 1,394 saved vision answers for them are still found in the cache with today's requests.
- The benchmark functions (`b29.estimator_answer`, `b32.estimator_answer`) ask for the old rule explicitly (`as_published=True`). `external`, `run_v2` & `run_image2mass` score the live rule, so a rerun of their "familiarity check" rows will differ from the B17 & B20 tables.

Limits: photo rotation, transparency & WebP are covered by tests with made-up pictures, not scored here; the sets are small & very different, so pooled numbers lean on HILO; objects are treated as independent.

Reproduce: `uv run python -m physest.estimator.b35 --cache` (about a minute; needs the data, result files & bundles its docstring lists).

### B36: the old weight guess against the new one, on objects never used here (2026-12-21)

**Verdicts, by the rules fixed beforehand (`docs/b36_rules.md`):**

| question | new minus old, mean abs log error | accuracy verdict | new minus old, log loss | ranges verdict |
|---|---|---|---|---|
| **size given (primary)** | -0.035 [-0.053, -0.018] | **better** | -0.126 [-0.162, -0.084] | **better** |
| size not given | -0.225 [-0.284, -0.166] | **better** | -0.331 [-0.384, -0.283] | **better** |

Neither group alone is clearly worse on accuracy, & coverage is not "too narrow" by the rules' limits (60% & 90%).

**This covers #80 & the photo guess only.** #77 (label reading) & #79 (search result fused with the photo guess) act on web pages, which this run never opened. They still have no fresh check.

The rules & the list of 380 objects were committed before any guess was computed, & nothing in them changed afterwards. Objects: 88 products (38 of the Amazon Robotics Challenge 2017, `arc`; 50 of the Australian Supermarket Object Set, `asos`) & 292 tableware & household things of the Metropolitan Museum (`museum`). Both paths use the same photo, trained model & vision answer (`claude-haiku-5-5`). Code: `physest/estimator/b36.py`, `physest/datasets/weighed_fresh.py`.

ALDE = mean |ln(guess / true)|. "Range" = share of true weights inside +-1 (68%) or +-1.96 (95%) log-stds. Log loss judges center & range together; lower is better. Brackets: paired bootstrap 95% interval (10,000 draws, seed 0). Wherever a row mixes products & museum objects, each group counts half; the medians are over all its objects. Rows below the first are description only, with no verdict.

Size given (old = `b30.combine` with the estimator as published; new = `b30.combine_live`):

| objects | n | ALDE old | new | median old | new | 68% range old | new | 95% range old | new | log loss old | new | ALDE new - old | log loss new - old |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **all, both groups weighing the same** | 380 | 0.444 | 0.409 | 0.366 | 0.350 | 89% | 83% | 99% | 96% | 1.09 | 0.97 | -0.035 [-0.053, -0.018] | -0.126 [-0.162, -0.084] |
| products | 88 | 0.443 | 0.408 | 0.350 | 0.333 | 92% | 88% | 99% | 98% | 1.19 | 1.01 | -0.035 [-0.068, -0.005] | -0.180 [-0.235, -0.110] |
| museum | 292 | 0.445 | 0.410 | 0.387 | 0.360 | 86% | 79% | 98% | 95% | 0.99 | 0.92 | -0.035 [-0.051, -0.018] | -0.072 [-0.116, -0.023] |
| ... of them, `arc` | 38 | 0.496 | 0.456 | 0.375 | 0.346 | 89% | 87% | 97% | 95% | 1.26 | 1.14 | -0.040 [-0.098, +0.013] | -0.118 [-0.232, +0.030] |
| ... of them, `asos` | 50 | 0.402 | 0.371 | 0.339 | 0.304 | 94% | 88% | 100% | 100% | 1.13 | 0.91 | -0.031 [-0.066, +0.002] | -0.227 [-0.265, -0.182] |
| familiar photo | 175 | 0.456 | 0.456 | 0.348 | 0.348 | 80% | 70% | 97% | 92% | 0.93 | 0.95 | +0.000 [+0.000, +0.000] | +0.017 [-0.061, +0.108] |
| unfamiliar photo | 205 | 0.441 | 0.379 | 0.391 | 0.351 | 96% | 93% | 100% | 100% | 1.22 | 0.98 | -0.062 [-0.091, -0.034] | -0.238 [-0.256, -0.217] |

Size not given (old = the photo-only estimator alone; new = combined with the photo-only vision answer):

| objects | n | ALDE old | new | median old | new | 68% range old | new | 95% range old | new | log loss old | new | ALDE new - old | log loss new - old |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **all, both groups weighing the same** | 380 | 0.841 | 0.617 | 0.728 | 0.535 | 79% | 83% | 95% | 96% | 1.68 | 1.35 | -0.225 [-0.284, -0.166] | -0.331 [-0.384, -0.283] |
| products | 88 | 0.704 | 0.557 | 0.492 | 0.478 | 84% | 86% | 97% | 97% | 1.64 | 1.33 | -0.146 [-0.235, -0.057] | -0.315 [-0.369, -0.262] |
| museum | 292 | 0.979 | 0.676 | 0.778 | 0.558 | 73% | 79% | 92% | 96% | 1.72 | 1.38 | -0.303 [-0.382, -0.227] | -0.347 [-0.436, -0.268] |
| ... of them, `arc` | 38 | 0.694 | 0.558 | 0.530 | 0.460 | 84% | 89% | 97% | 97% | 1.68 | 1.34 | -0.136 [-0.256, -0.012] | -0.344 [-0.415, -0.283] |
| ... of them, `asos` | 50 | 0.711 | 0.557 | 0.491 | 0.497 | 84% | 84% | 96% | 96% | 1.61 | 1.32 | -0.154 [-0.281, -0.033] | -0.293 [-0.373, -0.220] |
| familiar photo | 175 | 0.864 | 0.649 | 0.667 | 0.554 | 65% | 69% | 89% | 94% | 1.56 | 1.22 | -0.215 [-0.280, -0.152] | -0.342 [-0.443, -0.246] |
| unfamiliar photo | 205 | 0.849 | 0.594 | 0.800 | 0.532 | 89% | 93% | 99% | 98% | 1.77 | 1.45 | -0.255 [-0.345, -0.165] | -0.328 [-0.365, -0.292] |

Description, not verdicts:

- With a size, the accuracy change comes from the unfamiliar photos. On familiar ones the center is the same by construction; there the new range is narrower (68% range holds 70%, was 80%) & the log loss cannot be told apart.
- Both paths' ranges mostly hold more than their nominal share here, so they are still rather wide.

Spend, from the ledger: **$0.2080** (847 requests: $0.0030 for the cost check on 6 objects, $0.2050 for the full run). 87 of the requests are second tries with a longer answer limit, as the rules allow; no vision call failed in the end & all 380 objects were scored.

Limits:

- 292 of the 380 are museum pieces: much silver, glazed clay & glass, many bowls & vases. They are not typical robot objects.
- `asos` does not say how its weights were obtained, & its pictures are renders of 3D models.
- Printed net weights may be legible in some product photos, & the vision model may know some objects. Both paths share the vision answer, so with a size this favors neither. Without a size only the new path uses it, so there it can add to the gain.
- Near-copies were judged by photo similarity, which can miss a product photographed differently.
- Photo rotation, transparency & impossible sizes were not tested.

Reproduce: `uv run python -m physest.estimator.b36 --score` on the saved answers (its docstring lists the steps before that).

### B37: friction the same both ways round, static friction carried, wet not read as dry (2026-12-21)

**Answers change only when the surface is known, or when something is described as wet.** The search chain's default (surface unknown, dry) gives the same `friction` as before for all 55 materials. No API calls.

What was wrong, & what changed:

- **Swapped pairs disagreed.** Without a row for the exact pair, only the first material's rows were read: ABS on rubber gave 0.14, rubber on ABS 0.76. 1,368 of the 1,485 pairs of different materials gave two answers. Now both sides are read & mixed (weight 1 / floor², the table's own measure of how far rows are from the question; no new constant). The rule was fixed before it was scored on any measured value. The 156 pairs with cork or a soft foam still differ on purpose: those have no friction data, & judging a pair by its surface alone is off since C17.
- **Static friction was never asked for by the search chain.** The table could answer it, but the chain only looked up kinetic. An estimate now also holds `friction_static` when the table publishes static rows for the material (39 of 55). `friction` is still kinetic & still what everything reads.
- **Wet was read as dry.** "Wet oak" was looked up as plain oak or as an unknown surface, & a wet lookup with no wet row returned the dry default at its dry width. Wet names & descriptions now ask for wet rows; with none, the kinetic default goes from 0.38 ± 0.22 to 0.38 ± 0.40 & is labelled.

Kinetic, dry answers that changed, counting both orders (3,025 = 55 × 55):

| | count |
|---|---|
| changed (mean or std) | 2,422 |
| mean moved by more than 0.05 | 1,358 |
| mean moved by more than 0.2 | 117 |
| median move of the mean, among those changed | 0.060 |
| std a larger share of the mean than before | 1,705 |
| exact-pair answers changed | 0 |

Largest: paper on rubber 0.16 → 0.59, silk on rubber 0.19 → 0.60, polyethylene or ABS on polyurethane 0.14 → 0.49. All are slippery materials on grippy ones, where only the slippery side used to count.

**Scenes built with a stated or recognised surface change too** (`scenes/from_query.py`, `--against` or `--detect-surface`), because that surface reaches the table. ABS on oak goes from 0.14 ± 0.08 to 0.29 ± 0.21, so in `median` mode the simulated friction goes from 0.12 to 0.24. A stated wet surface ("wet oak table") is now passed on as wet. Scenes with no surface given keep their friction.

Regression check only: these measured values have been used several times & say nothing new about accuracy.

| | before | after |
|---|---|---|
| 34 pairs, surface recognised: mean abs error, inside 1 / 2 std | 0.144, 30 / 32 | 0.139, 31 / 33 |
| 34 pairs, true surface given | 0.151, 25 / 33 | 0.148, 26 / 34 |
| the same, bias (recognised / given) | +0.069 / +0.075 | +0.087 / +0.095 |

The error is about the same & the answers read a little higher.

Limits: the surface step does not ask about wetness, so it is caught only when the model volunteers it. The wet width is borrowed from dry rows: the table has too few wet-&-dry pairs to measure it. Lubricated lookups share the same widening.

### B8: showing the photo model similar objects with known weights ("anchors") (2026-12-21)

**It passes the rules fixed beforehand, but the gain is the museum group's. For products, the group that matters for this project, the final guess does not move. Not switched on in the live path.**

e = mean |ln(guess / true)|, lower is better. Brackets: paired bootstrap 95% interval (10,000 draws, seed 0). "All" = the plain average of the two groups. A = today's prompt; B = A + 5 similar objects (name, size, weight); C = A + 5 unrelated objects of about the same volume, in the same words.

| B - A | vision guess | combined guess (what live uses) |
|---|---|---|
| **all (600), what the rules judge** | **-0.100 [-0.147, -0.056]** | **-0.036 [-0.059, -0.013]** |
| products (300) | -0.035 [-0.078, +0.008] | -0.002 [-0.027, +0.022] |
| museum (300) | -0.164 [-0.249, -0.090] | -0.069 [-0.110, -0.033] |

**Verdicts by the rules (`docs/b8_rules.md`, committed before any guess):**

- **Similar anchors help the vision guess** (0.608 -> 0.508), **& it is their similarity that helps** (B - C: -0.081 [-0.112, -0.049]).
- **"Worth building" is passed:** the combined guess goes from 0.500 to 0.464; the bar was a whole interval below 0 & at least 0.03 gained.

**Why that is not enough:**

- **The bar was badly set.** It looked only at the average of the two groups, so a gain in one group could carry it, & that is what happened. The rules warn if a group gets clearly worse, not if it gains nothing. They even said a museum-only gain would mean little for a robot, but did not build that into the bar.
- **Products gain nothing we can show.** The vision guess is not shown to improve, & the combined guess stays put: its interval allows at most 0.027 gained.
- **Three rings carry much of the museum gain** (*post hoc*). With today's prompt the model answered about 5 to 14 *milligrams* for three museum rings of 5 to 6 grams, almost surely a unit slip; with either anchor list it did not. Without those three, the vision result holds (-0.071 [-0.102, -0.038]) but the combined gain is -0.022 [-0.040, -0.005], under the 0.03 bar. The verdict above stays as the rules give it, on all 600.

#### All numbers

| e | all: A | B | C | products: A | B | C | museum: A | B | C |
|---|---|---|---|---|---|---|---|---|---|
| vision guess | 0.608 | 0.508 | 0.589 | 0.560 | 0.525 | 0.585 | 0.656 | 0.492 | 0.593 |
| combined guess | 0.500 | 0.464 | 0.494 | 0.492 | 0.490 | 0.514 | 0.508 | 0.439 | 0.473 |
| anchors' median weight, no model | | 0.596 | 0.742 | | 0.654 | 0.725 | | 0.538 | 0.759 |
| anchors' median density x volume, no model | | 0.575 | 0.719 | | 0.626 | 0.718 | | 0.524 | 0.720 |
| trained estimator alone | 0.552 | | | 0.570 | | | 0.534 | | |

| objects | n | vision B - A | vision B - C | vision C - A | combined B - A | combined B - C |
|---|---|---|---|---|---|---|
| **all** | 600 | -0.100 [-0.147, -0.056] | -0.081 [-0.112, -0.049] | -0.019 [-0.067, +0.024] | -0.036 [-0.059, -0.013] | -0.029 [-0.046, -0.012] |
| products | 300 | -0.035 [-0.078, +0.008] | -0.060 [-0.104, -0.016] | +0.025 [-0.020, +0.069] | -0.002 [-0.027, +0.022] | -0.024 [-0.049, +0.001] |
| museum | 300 | -0.164 [-0.249, -0.090] | -0.101 [-0.145, -0.057] | -0.063 [-0.149, +0.010] | -0.069 [-0.110, -0.033] | -0.035 [-0.058, -0.011] |
| closer anchors (better half of each group) | 304 | -0.134 [-0.204, -0.071] | -0.084 [-0.125, -0.041] | -0.049 [-0.123, +0.012] | -0.046 [-0.082, -0.013] | -0.023 [-0.046, -0.000] |
| poorer anchors (other half) | 296 | -0.066 [-0.134, -0.008] | -0.078 [-0.124, -0.031] | +0.012 [-0.056, +0.068] | -0.026 [-0.058, +0.003] | -0.036 [-0.061, -0.010] |
| familiar photo | 213 | -0.098 [-0.151, -0.044] | -0.092 [-0.146, -0.040] | -0.006 [-0.054, +0.043] | -0.037 [-0.066, -0.009] | -0.039 [-0.069, -0.010] |
| unfamiliar photo | 387 | -0.102 [-0.176, -0.041] | -0.070 [-0.109, -0.030] | -0.033 [-0.108, +0.030] | -0.036 [-0.071, -0.005] | -0.023 [-0.044, -0.001] |

Rows below "all" are description only, with no verdict.

- **On products, similar anchors clearly beat unrelated ones, yet are not shown to beat no anchors.** Unrelated ones may hurt a little there (C - A +0.025 [-0.020, +0.069], not shown), which would explain it. So B - C on products is no evidence that anchors are worth adding.
- **The groups do differ** (*post hoc*): the museum's gain is larger than the products' by 0.129 [0.042, 0.225] in the vision guess & 0.067 [0.023, 0.116] in the combined one.
- **Anchors were rougher for products:** their density came within a factor 1.5 for 38% of products & 50% of museum pieces. Whether that is why products gain less was not tested.

#### Decision

Not switched on; `physest/estimator/b8.py` stays as an experiment & nothing in the live path calls it. To change that, anchors must help **products**: on fresh products, the combined guess with anchors better than without, whole interval below 0 & at least 0.03 gained, judged on products alone. Better product anchors (the paid web near matches, about $24 for 600 objects, or a cleaner weighed table) are the obvious thing to try first; these 300 products are now used & cannot serve again.

#### Limits

- Product weights are Amazon's item record; how Amazon got them is not stated. The photos show packed items from above, many just a box or bag.
- About 167 of the 300 museum pieces are arms, armor & riding gear.
- One model (`claude-haiku-5-5`), one wording, 5 anchors from tables on disk, one answer per arm. Web anchors were not tested.
- The estimator learned from ABO, the source of most product anchors, so for products the anchors add little that the combined guess did not have.
- The method of matching anchors was chosen after reading the anchors' names (no weights, no guesses) for some of the test products.
- The spread of the paired difference was larger than planned in the museum group (std 0.71 for the vision guess, planned about 0.30, pessimistic 0.47), mostly from the three rings; for products it was 0.39.

#### Cost

**$0.585** of the $2.00 cap, against $0.64 estimated: $0.0045 for the check on 6 objects & $0.5805 for the full run. 2,034 requests in about 21 minutes; 0 failed answers, no crash fixes, one run. Fewer second tries than assumed (1.13 requests an answer, not 1.22) made it cheaper, although an anchor list took about 305 tokens, not the 220 or so assumed.

Reproduce: `uv run python -m physest.estimator.b8 --score` on the saved answers (its docstring lists the steps before that).

### B39, step 1: can the friction guess (no touching the object) get clearly better? (2026-12-27)

**Not by much. A guess from names can't get below about 0.34 mean abs ln error (typically 1.4x off), & no offline fix beat today's table when tested on sources it had not seen.**

- **The floor.** Knowing the kind of object & the exact surface, in one lab, with 64 other objects to learn from: 0.34 [0.29, 0.38]. One constant for everything: 0.41 [0.35, 0.48]. So names are worth about 0.08 [0.02, 0.15]. The rest is real spread: a remote control & a phone receiver, both "plastic" on granite, measure 0.50 & 0.14.
- **Today's table is worse than that constant on household objects:** 0.58 on the 215 new pairs, with almost no relation to the truth (slope 0.03).
- **Best offline gain, whole sources left out: -0.01 [-0.07, +0.05]** (table & a small regression, averaged). That is no gain.
- **A lead, not a result:** one constant of about 0.20 beats the table on both sets that measured whole household objects, each answered from the other: -0.14 [-0.27, +0.02] & -0.16 [-0.27, -0.06]. I saw this after the planned comparison.
- **A better constant can't make search win.** It helps a robot that knows nothing just as much.

Code: `eval/answer_keys/friction_b39.py` (`uv run python -m eval.answer_keys.friction_b39`), names linked to materials in `friction_b39_names.csv`. No API calls. "ln error" is |ln(guess / measured)|: 0.1 is 10% off, 0.41 is 1.5x, 0.69 is 2x. Brackets are 95% intervals, objects drawn anew. Static values are turned into kinetic with the table's own ratio, 0.78.

#### New data

**Yale's "objects of daily living"** (Matheus & Dollar, IROS 2010): 65 household objects pushed on wood veneer, granite & linoleum, 7 of them also on glass, bare wood & stainless steel. 215 static values, each the mean of repeated pushes. It is nearly eight times IDPP & much closer to a robot's table. All sources found are in `docs/answer_keys.md`, "Friction sources found for B39".

| | pairs | kind | role |
|---|---|---|---|
| Yale | 215 | static, whole objects | development |
| Physics Factbook, students' tilt tests | 23 | static, one trial each | development |
| IDPP | 28 | kinetic, whole objects | development (used many times before) |
| NeRF2Physics | 6 | kinetic, felt pad | development |
| PhyPush (arXiv 2605.26284) | at most 12 different, 47 conditions | kinetic, 4 objects | **held out, values not looked at** |

**Yale was meant to be the held-out source.** I made a small picture of its pages to find the tables, & the numbers were readable. So it became a development source & PhyPush took its place.

#### Comparison, leaving out one whole source at a time

Mean abs ln error. The four sources count the same in the mean, so 6 felt points weigh as much as Yale's 215.

| guess | Yale | Factbook | IDPP | NeRF2Physics | mean | minus today's table | minus one constant |
|---|---|---|---|---|---|---|---|
| today's table, both names given | 0.58 | 0.42 | 0.46 | 0.33 | 0.447 | | -0.09 [-0.18, +0.00] |
| table, bias removed | 0.56 | 0.52 | 0.42 | 0.36 | 0.463 | +0.02 [-0.03, +0.06] | -0.08 [-0.14, -0.01] |
| one constant | 0.52 | 0.49 | 0.50 | 0.63 | 0.537 | +0.09 [-0.00, +0.18] | |
| table shrunk to a constant | 0.54 | 0.50 | 0.40 | 0.53 | 0.494 | +0.05 [-0.02, +0.11] | -0.04 [-0.09, +0.00] |
| regression on 11 groups, with source effects | 0.40 | 0.46 | 0.57 | 0.46 | 0.472 | +0.02 [-0.07, +0.11] | -0.07 [-0.14, +0.01] |
| regression & table, averaged | 0.46 | 0.47 | 0.44 | 0.39 | **0.438** | -0.01 [-0.07, +0.05] | -0.10 [-0.16, -0.03] |

Bias (mean ln guess/truth), then slope of ln(guess) on ln(truth); 1 follows the truth, 0 ignores it:

| guess | Yale | Factbook | IDPP | NeRF2Physics |
|---|---|---|---|---|
| today's table | +0.45, 0.03 | -0.09, 0.30 | +0.29, 0.25 | -0.08, 0.27 |
| table, bias removed | +0.41, 0.03 | -0.30, 0.30 | +0.19, 0.25 | -0.30, 0.27 |
| one constant | +0.39, 0 | -0.20, 0 | +0.44, 0 | -0.63, 0 |
| table shrunk to a constant | +0.41, 0.02 | -0.28, 0.25 | +0.28, 0.16 | -0.53, 0.08 |
| regression on groups | +0.26, 0.27 | -0.36, 0.70 | +0.52, 0.09 | -0.37, 0.18 |
| regression & table, averaged | +0.34, 0.15 | -0.33, 0.50 | +0.35, 0.17 | -0.34, 0.22 |

- **Removing the bias doesn't carry over,** because the bias differs by source: the two household sets sit near 0.20, the other two at 0.32 & 0.44. So a constant learned from the wrong kind of source is wrong too (0.52 on Yale), & 0.20 is right only for whole household objects.
- **The intervals are too narrow in one way:** they draw objects anew, not sources. With four sources, another lab can move any of these numbers.

#### Where the error comes from

Today's table on Yale, as kinetic:

| object | rows | measured, median | table, median | table's ln error |
|---|---|---|---|---|
| glass | 36 | 0.13 | 0.38 | 1.09 |
| fabric | 3 | 0.20 | 0.42 | 0.69 |
| metal | 42 | 0.19 | 0.33 | 0.58 |
| leather | 6 | 0.42 | 0.42 | 0.54 |
| plastic | 72 | 0.22 | 0.33 | 0.48 |
| paper & card | 20 | 0.30 | 0.28 | 0.43 |
| wood | 12 | 0.26 | 0.27 | 0.39 |
| ceramic | 12 | 0.18 | 0.21 | 0.35 |
| rubber | 12 | 0.54 | 0.38 | 0.29 |

1. **Handbook values for clean glass & metal: the largest fixable part.** Real glass bottles & steel pans slide far more easily than the handbook's glass & steel. Glass alone is 3x too high.
2. **Bias:** +0.45 on Yale. Removing it *with Yale's own mean* still leaves 0.44, no better than a constant.
3. **Missing names:** in 125 of the 215 pairs the table lacks one side or both (plain "plastic", linoleum, unnamed metal). But pairs with both sides known are no better: 0.59 against 0.57.
4. **Static against kinetic: not the cause.** Asked for static directly, the table is as far off (0.55).
5. **Load: no sign of it.** Full & empty bottles measure the same (0.31 & 0.33; 0.22 & 0.22 on veneer). Only two objects, so weak evidence.
6. **True spread inside a pair of names: the largest part, & no table can remove it.**

#### The floor

Yale's 194 pairs on three surfaces; each object is guessed from the other objects:

| the guess knows | mean abs ln error | within 1.5x |
|---|---|---|
| nothing (one constant) | 0.41 [0.35, 0.48] | 59% |
| the surface | 0.41 [0.35, 0.48] | |
| the kind of object (glass, metal, ...) | 0.33 [0.29, 0.38] | |
| both | **0.34 [0.29, 0.38]** | 70% |
| *this object's* friction on the other two surfaces | 0.24 | |
| for comparison: today's table | 0.61 | 40% |

- **The surface adds nothing** among hard, smooth tops. The object does.
- **0.24 is about the most a photo could reach** if it showed everything about the object. It needs a measurement of the object itself, so a photo will end somewhere above it.
- **By kind:** guessable for glass (0.18) & rubber (0.17); not for metal (0.41), plastic (0.33) or paper (0.35).
- **Other labs agree with this size.** The same two kinds of material in two sources differ by 0.39 on average (24 comparisons), & the table's own rows for one exact pair by 0.35 (68th percentile). That is about what the spread between objects predicts, so labs may add little; four sources can't settle it.

#### What the task needs

**About 1.1x to 1.2x (ln error 0.10 to 0.18). The best guess from names is within 1.2x for 34% of pairs.** C30 measured one point (1.5x off costs about 10 cm). `payoff/friction_need.py` fills in the smaller errors: the same planner & ten old YCB boxes in MuJoCo, 40 episodes a row, everything but friction known exactly, & nothing learned from the first push. It gives C30's number back (9.8 cm).

| friction off by | ln error | 1 push: median miss, cm | within 2 cm | 2 pushes: median miss, cm | within 2 cm |
|---|---|---|---|---|---|
| 1x | 0 | 0.3 | 95% | 0.1 | 100% |
| 1.1x | 0.10 | 2.1 | 40% | 0.8 | 95% |
| 1.2x | 0.18 | 4.1 | 8% | 2.1 | 48% |
| 1.35x | 0.30 | 7.0 | 0% | 3.5 | 20% |
| 1.5x | 0.41 | 9.8 | 0% | 4.6 | 8% |

With weight guessed too (0.44 off on C30's boxes) there is even less room. A robot that learns from its first push is less sensitive than this, but then the push does the work, not the search.

#### Proposal for step 2

Rules & cost are in `docs/b39_rules.md`: (1) one constant, 0.20, as the bar; (2) the model's direct guess for "this object on this surface"; (3) its average with the names regression. **About $0.10, cap $1.** (Run since: see step 2 below.) I expect at most a small gain. The held-out test has at most 12 pairs, so it will probably end as "not shown".

**My recommendation:** don't count on search for friction. Give it a sensible default (about 0.20 for household objects on hard tops, more for rubber) with an honest range, & let one test push measure it. Step 2 is cheap enough to settle the question, but it won't change that.

#### Limits

- **Yale carries most of this,** & it is one lab, static, light pushes, one example of each object. Its numbers were read off page images. The median of the 194 matches the paper's (0.255); the mean is 0.296 against the paper's 0.300. One value (soap box on linoleum) is cut off in the PDF & left out.
- **The links from names to materials were written after the values had been seen,** as both are on the same page. The spreads in the regression were fixed before the first scoring & not changed.
- The table gets the right names here. From a photo it would do worse.
- The copied values are not in the repo (`data/b39/dev.csv` on Caleb's Mac), so the script runs only there.
- **Not opened, because the connection was too slow:** PEER 2005/05 & 2005/07, the New Zealand furniture tests, the friction-from-vision set.

### B39, step 2: the model's direct friction guess against "0.20 for everything" (2026-12-27)

**It fails the gate: the direct guess is clearly worse than one constant on household objects.** On Yale's 215 pairs its mean abs ln error is 0.57 against 0.41 for the constant (+0.17 [+0.06, +0.26]); averaged with the names regression, 0.46 (+0.05 [-0.04, +0.13]). The rules asked for at least 0.05 *better*. So the work stopped there: **the held-out PhyPush values were not read, & nothing changes in the live path.** This closes the search for a better friction guess.

Rules: `docs/b39_rules.md`, with the prompt committed before the first call (`929dd5d`). Code: `physest/estimator/b39.py`. Model: `claude-haiku-5-5`. 320 requests, $0.051. No answer failed.

Mean abs ln error (0.41 is 1.5x off). "Minus the constant" is paired, with 95% intervals; negative is better.

| guess | Yale (215) | Factbook (23) | IDPP (28) | NeRF2Physics (6) | minus the constant, Yale (**the gate**) | minus the constant, IDPP |
|---|---|---|---|---|---|---|
| one constant, 0.20 | 0.41 | 0.59 | 0.32 | 0.79 | | |
| direct guess | 0.57 | 0.40 | 0.62 | 0.30 | **+0.17 [+0.06, +0.26]** | +0.30 [+0.09, +0.46] |
| direct guess & names regression, averaged | 0.46 | 0.36 | 0.59 | 0.37 | **+0.05 [-0.04, +0.13]** | +0.28 [+0.10, +0.42] |
| names regression alone (step 1) | 0.40 | 0.46 | 0.57 | 0.46 | -0.01 [-0.09, +0.06] | +0.25 [+0.06, +0.42] |

- **It makes the handbook's mistake.** The guess is about 1.7x too high on Yale & 1.8x on IDPP, & hardly follows the truth (slope 0.15 & -0.02; 1 would follow it). On Yale it is as far off as today's table (0.58).
- **Its ranges are too narrow:** the stated 68% range holds the truth for 39% of the 272 pairs.
- **It does better than the constant on the two small sets** (students' tilt tests & felt pads), where friction is higher. That is why the plain mean over the four sources looks better: 0.47 for the direct guess against 0.53, -0.05 [-0.15, +0.04], & 0.45 for the average, -0.08 [-0.16, -0.01]. The gate was fixed on whole household objects because those are what the robot pushes.
- **A photo helps a little, but not enough** (reported only): on 23 IDPP pairs 0.53 with the photo, 0.61 without, -0.08 [-0.12, -0.03]. The constant has 0.31 there.
- **Memory check: clear.** 2 of 20 answers came within 2% of the paper (5 would have fired), & the model said it remembered none.

My guess before the run (0.32 to 0.40 on Yale) was too kind to the model.

**Limits.** The constant was chosen on Yale & IDPP themselves, so its lead is flattered; the rules said so & kept the gate hard on purpose. Yale is one lab & static values, turned into kinetic with 0.78. One model & one wording. The 0.20 itself has not been confirmed on untouched data.

## Part C

### C3, first slice: does a better physics estimate make planned pushes land closer? (2026-12-19)

**Yes, strongly, on this task: every step up in estimate quality cuts the final error, & nothing short of near-exact numbers gets the box within 2 cm.** Planning with the true parameters ends 1.3 cm from the target. Planning with defaults ends 31 cm away, which is worse than not pushing at all (25 cm). An estimate of the quality a search hit gives (mass within x1.1, friction within 0.05) ends 12 cm away open-loop & 5 cm with one look & re-plan.

Three warnings before the numbers:

- **"Real" here is a simulation.** The "real" world is the same MuJoCo scene built with the true parameters. Nothing was measured on a physical object. The only gap between planning & reality is the four physics numbers; a real robot has many more.
- **The task was built to be sensitive.** The pusher applies a force for 0.2 s & the box then coasts, so speed depends on mass & stopping distance on friction. A hand that moves along a fixed path would drag the box along & care far less. These numbers say what is at stake when the physics matters; they do not say it always matters this much.
- **No policy was trained.** A planner searches in simulation & its plan is executed. A trained policy could be more or less forgiving than this planner.

Reproduce with `uv run python -m payoff.run` (17.9 minutes on an M1 Pro, 7 processes; seeds fixed). Code & design notes: `payoff/README.md`.

#### Setup

- **Box:** 12 x 8 x 6 cm. True mass log-uniform in 0.1 to 2 kg, friction uniform in 0.2 to 0.8, center of mass uniform within +-3 cm (x) & +-2 cm (y) of the middle.
- **Task:** slide the box to a target 15 to 35 cm away in a random direction, without turning it. Two pushes. Success = within 2 cm.
- **Planner:** cross-entropy search, 4 rounds of 64 candidate two-push plans, each simulated in the planning world. Cost = distance to target + 0.05 m per radian of turn.
- **Open-loop:** both pushes planned up front & executed blind. **Closed-loop:** the second push is re-planned from the box's true position after the first. The planning world's physics is never corrected.
- **Estimates:** "mass x1.5" means a mean absolute log error of ln 1.5, the definition behind Part B's "within a factor of F". Levels: x1.1 = search hit on the exact product, x1.5 = the learned estimator on unfamiliar objects, x3 = a constant guess. Mass is stored the way Part B stores it (the lognormal's mean & std). Friction +-0.05 or +-0.2 is the error's standard deviation. The center of mass is the default (centered) in every estimate row, as Part B has nothing to estimate it from.
- **Defaults only:** mass 0.45 kg median (the middle of the prior, so a generous default; stored mean 0.65 kg), Part B's default friction 0.38, centered mass.
- **Uncertainty-aware:** each candidate plan is scored by its average cost over 4 worlds drawn from the estimate's mean +- std with the scene builder's `mode="sample"`.
- **Lost:** a box that ends over 1 m away, tips over, or whose simulation blows up is recorded as a 1 m error.
- 200 episodes per row; every row sees the same boxes, targets & planner randomness. Brackets are 95% bootstrap confidence intervals.

#### Open-loop

| planning world built from | mean error, cm | median error, cm | within 2 cm | lost | median turn error, deg |
|---|---|---|---|---|---|
| true parameters (upper bound) | 1.3 [1.2, 1.5] | 1.1 [1.0, 1.3] | 81% [76, 86] | 0% | 5.7 |
| defaults only | 30.9 [27.6, 34.7] | 21.6 [19.7, 23.4] | 0% [0, 2] | 8% | 51.5 |
| estimate: mass x1.1, friction +-0.05 | 11.7 [10.8, 12.6] | 10.6 [9.7, 11.9] | 2% [0, 4] | 0% | 66.7 |
| estimate: mass x1.5, friction +-0.2 | 22.2 [19.5, 24.9] | 16.2 [14.9, 18.0] | 0% [0, 2] | 3% | 68.8 |
| estimate: mass x3, friction +-0.2 | 41.0 [36.3, 45.9] | 23.9 [21.1, 26.5] | 0% [0, 0] | 19% | 101.5 |
| only mass wrong, x1.1 | 9.5 [8.3, 10.8] | 7.5 [6.1, 8.9] | 12% [8, 18] | 0% | 22.8 |
| only mass wrong, x1.5 | 20.9 [18.4, 23.5] | 15.9 [13.8, 18.8] | 2% [0, 5] | 2% | 31.1 |
| only mass wrong, x3 | 48.2 [43.2, 53.3] | 31.0 [24.9, 45.4] | 0% [0, 0] | 27% | 120.3 |
| only friction wrong, +-0.05 | 8.5 [7.2, 9.9] | 6.2 [5.2, 7.3] | 22% [16, 28] | 0% | 21.4 |
| only friction wrong, +-0.2 | 14.0 [12.7, 15.4] | 12.7 [11.4, 14.4] | 6% [4, 10] | 0% | 26.8 |
| only center of mass wrong (assumed centered) | 10.1 [9.1, 11.3] | 8.3 [6.9, 9.4] | 11% [7, 15] | 0% | 57.6 |
| only mass wrong, x3, planned with the median | 30.0 [26.5, 33.9] | 21.4 [19.7, 23.3] | 2% [0, 4] | 7% | 25.0 |
| uncertainty-aware: defaults only | 21.6 [19.3, 24.0] | 18.4 [16.0, 20.0] | 1% [0, 2] | 2% | 27.5 |
| uncertainty-aware: mass x1.1, friction +-0.05 | 9.9 [9.1, 10.7] | 8.4 [7.6, 9.2] | 4% [1, 6] | 0% | 49.6 |
| uncertainty-aware: mass x1.5, friction +-0.2 | 18.9 [16.8, 21.3] | 16.4 [14.3, 17.9] | 2% [0, 3] | 2% | 27.8 |
| uncertainty-aware: mass x3, friction +-0.2 | 32.0 [28.4, 36.1] | 20.4 [18.0, 23.2] | 2% [0, 4] | 10% | 58.9 |
| uncertainty-aware, log-scale mass: mass x3, friction +-0.2 | 26.5 [23.2, 30.0] | 18.0 [16.6, 20.8] | 0% [0, 0] | 8% | 37.3 |
| (not pushing at all) | 25.4 | 26.0 | 0% | 0% | 0.0 |

#### Closed-loop

| planning world built from | mean error, cm | median error, cm | within 2 cm | lost | median turn error, deg |
|---|---|---|---|---|---|
| true parameters (upper bound) | 0.8 [0.6, 0.9] | 0.4 [0.3, 0.5] | 93% [90, 96] | 0% | 1.9 |
| defaults only | 29.0 [25.0, 33.5] | 17.8 [15.6, 20.5] | 2% [0, 5] | 12% | 27.0 |
| estimate: mass x1.1, friction +-0.05 | 5.3 [4.4, 6.6] | 3.8 [3.4, 4.3] | 28% [22, 34] | 0% | 28.2 |
| estimate: mass x1.5, friction +-0.2 | 17.4 [14.5, 20.7] | 10.3 [9.0, 12.4] | 8% [4, 12] | 4% | 30.4 |
| estimate: mass x3, friction +-0.2 | 40.8 [35.4, 46.0] | 22.9 [17.8, 28.3] | 4% [2, 7] | 25% | 51.2 |
| only mass wrong, x1.1 | 3.1 [2.4, 4.3] | 1.8 [1.5, 2.1] | 54% [48, 61] | 0% | 7.2 |
| only mass wrong, x1.5 | 16.1 [13.2, 19.0] | 7.6 [6.4, 9.6] | 14% [10, 19] | 2% | 14.3 |
| only mass wrong, x3 | 44.3 [38.8, 50.1] | 24.2 [19.1, 30.1] | 4% [2, 7] | 28% | 57.8 |
| only friction wrong, +-0.05 | 2.5 [1.8, 3.7] | 1.4 [1.1, 1.7] | 63% [56, 70] | 0% | 4.9 |
| only friction wrong, +-0.2 | 7.5 [6.2, 8.9] | 4.8 [3.5, 5.8] | 26% [20, 32] | 0% | 7.6 |
| only center of mass wrong (assumed centered) | 3.7 [3.0, 4.6] | 2.3 [1.8, 2.8] | 48% [40, 55] | 0% | 24.6 |
| only mass wrong, x3, planned with the median | 27.8 [23.8, 32.0] | 17.6 [14.3, 20.3] | 8% [4, 12] | 10% | 15.9 |
| uncertainty-aware: defaults only | 22.4 [19.9, 25.0] | 19.3 [17.9, 21.2] | 3% [1, 6] | 4% | 7.0 |
| uncertainty-aware: mass x1.1, friction +-0.05 | 5.4 [4.8, 6.0] | 4.1 [3.5, 5.2] | 20% [14, 26] | 0% | 23.1 |
| uncertainty-aware: mass x1.5, friction +-0.2 | 17.4 [15.4, 19.8] | 14.3 [12.2, 16.2] | 3% [1, 6] | 2% | 15.7 |
| uncertainty-aware: mass x3, friction +-0.2 | 29.2 [25.3, 33.2] | 18.4 [16.8, 21.9] | 0% [0, 2] | 10% | 25.4 |
| uncertainty-aware, log-scale mass: mass x3, friction +-0.2 | 21.7 [19.0, 24.7] | 16.7 [14.4, 18.2] | 0% [0, 2] | 5% | 14.9 |
| (not pushing at all) | 25.4 | 26.0 | 0% | 0% | 0.0 |

#### Differences, episode by episode

Mean error of the first row minus the second, over the same 200 episodes. An interval that excludes 0 is a real difference.

| first | second | open-loop: first minus second, cm | closed-loop: first minus second, cm |
|---|---|---|---|
| defaults only | true parameters (upper bound) | 29.6 [26.4, 33.3] | 28.2 [24.2, 32.7] |
| defaults only | estimate: mass x3, friction +-0.2 | -10.1 [-15.8, -4.4] | -11.8 [-18.3, -4.9] |
| defaults only | estimate: mass x1.5, friction +-0.2 | 8.7 [4.2, 13.5] | 11.6 [6.2, 17.0] |
| defaults only | estimate: mass x1.1, friction +-0.05 | 19.2 [15.7, 23.4] | 23.7 [19.4, 28.4] |
| estimate: mass x3, friction +-0.2 | estimate: mass x1.5, friction +-0.2 | 18.8 [14.2, 23.3] | 23.3 [18.1, 28.6] |
| estimate: mass x1.5, friction +-0.2 | estimate: mass x1.1, friction +-0.05 | 10.5 [7.7, 13.3] | 12.1 [9.2, 15.2] |
| estimate: mass x1.1, friction +-0.05 | true parameters (upper bound) | 10.3 [9.4, 11.3] | 4.5 [3.6, 5.8] |
| defaults only | uncertainty-aware: defaults only | 9.3 [5.7, 13.2] | 6.6 [1.8, 11.5] |
| estimate: mass x1.1, friction +-0.05 | uncertainty-aware: mass x1.1, friction +-0.05 | 1.8 [0.7, 3.0] | -0.1 [-1.1, 1.3] |
| estimate: mass x1.5, friction +-0.2 | uncertainty-aware: mass x1.5, friction +-0.2 | 3.3 [0.3, 6.3] | 0.0 [-3.3, 3.3] |
| estimate: mass x3, friction +-0.2 | uncertainty-aware: mass x3, friction +-0.2 | 9.0 [4.2, 14.1] | 11.6 [6.2, 17.3] |
| uncertainty-aware: mass x3, friction +-0.2 | uncertainty-aware, log-scale mass: mass x3, friction +-0.2 | 5.5 [1.1, 10.0] | 7.4 [3.3, 11.5] |
| only mass wrong, x3 | only mass wrong, x3, planned with the median | 18.3 [13.0, 23.6] | 16.5 [10.3, 22.6] |
| only mass wrong, x1.1 | true parameters (upper bound) | 8.1 [7.0, 9.5] | 2.4 [1.6, 3.5] |
| only mass wrong, x1.5 | true parameters (upper bound) | 19.6 [17.1, 22.2] | 15.3 [12.5, 18.2] |
| only mass wrong, x3 | true parameters (upper bound) | 46.9 [41.8, 52.0] | 43.5 [37.9, 49.3] |
| only friction wrong, +-0.05 | true parameters (upper bound) | 7.2 [5.9, 8.6] | 1.7 [1.0, 2.9] |
| only friction wrong, +-0.2 | true parameters (upper bound) | 12.7 [11.4, 14.0] | 6.7 [5.4, 8.2] |
| only center of mass wrong (assumed centered) | true parameters (upper bound) | 8.8 [7.8, 9.9] | 2.9 [2.3, 3.8] |

#### What each comparison says

- **True parameters vs defaults:** 1.3 cm against 31 cm open-loop. Defaults are 5.5 cm worse than doing nothing, because a push sized for the wrong mass overshoots; 8% of boxes are knocked out of the workspace.
- **Search-quality estimate (x1.1, +-0.05) vs defaults:** 19 cm better open-loop, 24 cm better closed-loop. This is the clearest payoff in the table.
- **Estimator-quality (x1.5, +-0.2) vs defaults:** 9 cm better open-loop, 12 cm closed-loop. Better, but at 22 cm open-loop it is barely ahead of not pushing.
- **Constant-guess quality (x3, +-0.2) vs defaults:** 10 cm WORSE than defaults. See "the stored mean" below.
- **Each quality step:** x3 to x1.5 gains 19 cm, x1.5 to x1.1 gains 10.5 cm, x1.1 to true gains another 10 cm open-loop. Quality pays at every level; there is no plateau.
- **Success at 2 cm:** 81% with true parameters, 2% or less with any estimate, open-loop. With one re-plan: 93% against 28% for the best estimate & 8% for the middle one. On this task Part B alone does not get to "works"; it gets to "much closer".
- **Closed-loop vs open-loop:** one look helps most where the model is nearly right (12 cm to 5 cm for the best estimate) & not at all where it is badly wrong (41 cm both ways at x3). Feedback hides small model errors, not large ones. With only two pushes there is a single correction; more pushes would hide more.
- **Planning under uncertainty, open-loop:** helps at every level: 1.8, 3.3 & 9.0 cm for the three estimate levels, 9.3 cm for defaults. The wider the uncertainty, the more it helps.
- **Planning under uncertainty, closed-loop:** no measurable gain for the two better estimates (-0.1 & 0.0 cm, intervals straddle 0); it still helps for x3 (11.6 cm) & defaults (6.6 cm). It lowers the mean by avoiding disasters; it does not measurably raise the 2 cm success rate in any row.

#### Which parameter's error hurts most

One parameter wrong, the other three true (open-loop / closed-loop mean error, against 1.3 / 0.8 cm with all four true):

| what is wrong | open-loop, cm | closed-loop, cm |
|---|---|---|
| mass, x3 | 48.2 | 44.3 |
| mass, x1.5 | 20.9 | 16.1 |
| friction, +-0.2 | 14.0 | 7.5 |
| center of mass assumed centered | 10.1 | 3.7 |
| mass, x1.1 | 9.5 | 3.1 |
| friction, +-0.05 | 8.5 | 2.5 |

- **Mass dominates.** At the accuracy Part B has today for unfamiliar objects (x1.5), mass alone costs more than a wrong-material friction guess (+-0.2) & twice as much as knowing nothing about the center of mass.
- **Nothing is harmless.** Even the smallest errors tested (mass x1.1 or friction +-0.05, alone) take open-loop success from 81% to 12% & 22%.
- **The center of mass matters about as much as a 10% mass error.** Part B never estimates it, so this cost (10 cm open-loop, 3.7 cm closed-loop) is the floor for any Part B-only estimate. Only calibration by pushing (Part A) can remove it.
- The center-of-mass & friction errors are the ones a single look corrects well; a large mass error is not.

#### Two findings about the estimate format

- **The stored mean is the wrong number to plan with when mass is very uncertain.** The format stores a lognormal's mean, which sits above its median: 2.6 times above at x3. Planning with that mean pushes far too hard. Planning with the median instead cuts the mass-only x3 error from 48 to 30 cm (18.3 cm [13.0, 23.6]). This is also why the x3 estimate loses to defaults: both have a poor mass, but the x3 one is inflated more. At x1.5 the inflation is 1.14 times, at x1.1 1.007.
- **A bell curve is the wrong shape to sample a very uncertain mass from.** `mode="sample"` draws mass from mean +- std. At x3 the std is larger than the mean, so many draws are negative & get clipped to the 1 g floor (1.6 of 16 draws per episode). Drawing mass on a log scale instead is 5.5 cm better open-loop & 7.4 cm closed-loop. Clipped draws per episode:

- uncertainty-aware: defaults only: 0.92 clipped draws per episode (of 16 drawn)
- uncertainty-aware: mass x1.1, friction +-0.05: 0.01 clipped draws per episode (of 16 drawn)
- uncertainty-aware: mass x1.5, friction +-0.2: 0.34 clipped draws per episode (of 16 drawn)
- uncertainty-aware: mass x3, friction +-0.2: 1.57 clipped draws per episode (of 16 drawn)
- uncertainty-aware, log-scale mass: mass x3, friction +-0.2: 0.14 clipped draws per episode (of 16 drawn)

Neither is a bug in the scene builder, which does what the format says. Both say the format should carry the median, or say that mass is lognormal, once mass uncertainty is wide. Not changed here; it is a decision for whoever owns `estimates/`.

#### What this does not show

- Nothing about real objects or a real robot.
- Nothing about tasks where the hand moves along a fixed path, grasping, or lifting. A position-controlled pusher was not run for comparison, so "how much of this sensitivity is the force-driven pusher" is unanswered.
- One box size, one target range, two pushes, one planner setting. The planner's own floor is 1.3 cm; a stronger search would lower every row a little.
- Estimate errors were drawn from bell curves at set levels, not taken from Part B's actual outputs on actual objects. Part B reports that its real mass errors have heavier tails than a bell curve.
- The closed-loop planner sees the box's exact pose. A camera would add noise.
- "Lost" boxes are capped at 1 m, which decides the means of the worst rows. Medians & success rates do not depend on the cap.
- Turn errors are large in every row but the first (median 20 to 120 degrees open-loop): the cost weights turning lightly, & a wrong model spins the box. They were reported, not optimised hard.

#### Next

1. A position-controlled pusher on the same episodes, to see how much of the payoff survives when the task is less sensitive.
2. Feed Part B's actual estimates (with their real error tails) instead of synthetic errors.
3. Add Part A's calibrated estimates as a condition: they are the only source of a center of mass.
4. Train a policy with randomisation centred on each estimate, the experiment the tracker's C3 describes in full.

### C6: the whole pipeline linked, on 18 real objects' mass & size (2026-12-20)

**Yes. Part B's estimate plus a few test pushes makes planned pushes land far closer than defaults do: 9.0 cm from the target with 2 test pushes & 5.4 cm with 5, against 43.7 cm with defaults (open-loop means).** Most of what Part B brings, it brings when you cannot push first: alone it cuts 43.7 cm to 18.8 cm. Once you can push, calibration does most of the work from either starting point, & Part B's extra help is small: 1.8 cm with 2 test pushes (interval includes 0) & 0.9 cm with 5 (interval just excludes 0).

This is the first run of the full chain: photos of a product -> Part B -> test pushes & calibration -> a push plan -> where the object lands.

**Read this before the numbers.**

- **Only mass & size are real measurements** (YCB, weighed on a scale). The "real" world is a simulated box with that mass & size. Friction & center of mass were never measured for these objects, so their true values are drawn from stated distributions.
- **Part B looks better here than it would on new objects.** Its search was tuned on these same YCB objects.
- **Calibration has it easy.** It fits the same simulator that plays reality, so nothing is wrong except the four numbers & the camera noise. On a real robot expect worse.

#### Setup

Rules were fixed in the docstring of `payoff/real_objects.py` before the run (commit `0b3a5f5`), after a smoke run of 4 draws on 3 objects that changed no setting. One run, 15.4 minutes on an M1 Pro, nothing tuned afterwards.

- **Objects:** the 18 weighed YCB products, 8 g to 1.1 kg, each lying on its largest face. 30 draws each, 540 episodes: friction uniform in 0.2 to 0.8, center of mass from a bell curve with a std of 7% of the side (B23's spread for real X-rayed objects), target 15 to 35 cm away. Every condition gets the same draws, targets & planner randomness.
- **Part B:** replayed from its cache, 0 API requests, $0. Search gave a mass for 15 objects. For the **padlock, timer & Rubik's cube** it gave none, so the learned estimator (ABO + image2mass heads) answered.
- **Defaults:** C3's, 0.65 kg & friction 0.38, centered, whatever the object's size.
- **Calibration:** CMA-ES on the box's recorded path (2 mm & 1 degree of camera noise), starting from the estimate, with test pushes sized from it. Small budget: 2 pushes, 104 simulated worlds. Large: 5 pushes, 304 worlds. Each world plays all the pushes.
- **Task, planner & scores:** C3's. Lost boxes count as 1 m. Brackets are 95% bootstrap intervals that resample the 18 objects, not the episodes.

#### Final distance from the target

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | median | within 2 cm | lost |
|---|---|---|---|---|---|---|---|---|
| truth | 1.1 [0.9, 1.2] | 0.9 [0.8, 1.1] | 89% | 0% | 0.5 [0.4, 0.6] | 0.3 [0.3, 0.4] | 97% | 0% |
| defaults | 43.7 [31.8, 56.8] | 28.7 [21.6, 51.8] | 1% | 20% | 44.5 [29.8, 61.3] | 23.7 [13.0, 81.7] | 7% | 29% |
| Part B | 18.8 [14.7, 24.1] | 15.1 [13.3, 18.5] | 4% | 1% | 13.1 [8.3, 19.2] | 7.5 [5.1, 11.1] | 17% | 2% |
| defaults + small calibration | 10.8 [9.8, 11.9] | 8.8 [7.6, 9.8] | 12% | 0% | 4.7 [3.7, 5.9] | 2.5 [1.9, 3.1] | 44% | 0% |
| Part B + small calibration | 9.0 [7.2, 11.6] | 6.0 [4.6, 7.4] | 20% | 0% | 3.1 [2.0, 4.9] | 1.5 [1.3, 1.9] | 61% | 0% |
| defaults + large calibration | 6.3 [5.2, 7.6] | 3.0 [2.5, 3.9] | 37% | 0% | 1.9 [1.2, 2.7] | 0.8 [0.7, 1.0] | 79% | 0% |
| Part B + large calibration | 5.4 [4.6, 6.4] | 2.5 [2.0, 3.1] | 42% | 0% | 1.3 [1.0, 1.7] | 0.8 [0.6, 0.9] | 86% | 0% |
| (not pushing at all) | 25.3 | 25.4 | 0% | 0% | 25.3 | 25.4 | 0% | 0% |

Paired by episode:

| first | second | open-loop: first minus second, cm | closed-loop |
|---|---|---|---|
| defaults | Part B | 24.9 [12.4, 38.9] | 31.4 [15.4, 49.5] |
| defaults + small calibration | Part B + small calibration | 1.8 [-0.4, 3.5] | 1.6 [-0.0, 3.0] |
| defaults + large calibration | Part B + large calibration | 0.9 [0.1, 1.7] | 0.6 [0.2, 1.1] |
| defaults | Part B + small calibration | 34.7 [22.2, 48.5] | 41.4 [26.1, 58.4] |
| Part B | Part B + small calibration | 9.8 [5.9, 14.8] | 9.9 [5.6, 16.0] |
| Part B + small calibration | Part B + large calibration | 3.5 [2.1, 5.5] | 1.8 [0.8, 3.3] |
| Part B + large calibration | truth | 4.4 [3.6, 5.2] | 0.8 [0.5, 1.2] |

#### Parameter error, before & after calibration

Medians over the 540 episodes:

| numbers | mass error | mass, worst tenth above | friction error | center of mass, mm | worlds simulated |
|---|---|---|---|---|---|
| defaults | 100% | 4014% | 34% | 8.6 | 0 |
| Part B | 14% | 107% | 34% | 8.6 | 0 |
| defaults + small calibration | 29% | 146% | 31% | 9.3 | 104 |
| Part B + small calibration | 22% | 75% | 26% | 6.0 | 104 |
| defaults + large calibration | 8% | 64% | 9% | 1.7 | 304 |
| Part B + large calibration | 8% | 37% | 9% | 1.6 | 304 |

#### Split by how good Part B's mass was

"Good" = within a factor of 1.3 of the scale. Open-loop mean error, cm:

| planned with | mass good (11 objects) | mass bad (7 objects) | without the 2 markers (16 objects) |
|---|---|---|---|
| truth | 1.1 [0.9, 1.2] | 1.1 [0.8, 1.4] | 1.0 [0.9, 1.2] |
| defaults | 37.9 [24.4, 53.0] | 52.8 [33.2, 72.2] | 38.5 [27.8, 50.0] |
| Part B | 15.6 [12.6, 19.4] | 23.8 [16.1, 35.3] | 19.8 [15.5, 25.6] |
| defaults + small calibration | 10.6 [9.4, 12.1] | 11.1 [9.4, 12.7] | 10.7 [9.6, 11.9] |
| Part B + small calibration | 8.7 [6.5, 12.3] | 9.4 [7.5, 11.3] | 9.0 [7.1, 11.7] |
| defaults + large calibration | 6.1 [4.8, 7.7] | 6.6 [4.8, 8.7] | 6.2 [5.0, 7.4] |
| Part B + large calibration | 5.5 [4.4, 6.8] | 5.4 [4.3, 6.3] | 5.4 [4.5, 6.4] |
| **A. defaults minus Part B** | 22.3 [6.6, 39.6] | 29.0 [10.8, 48.3] | 18.7 [8.3, 30.5] |
| **B. small budget: defaults minus Part B** | 1.9 [-1.4, 4.3] | 1.8 [0.3, 3.2] | 1.7 [-0.7, 3.6] |
| **B. large budget: defaults minus Part B** | 0.6 [-0.1, 1.3] | 1.3 [-0.1, 3.1] | 0.8 [-0.0, 1.6] |

Median mass error in the same split:

| numbers | mass error, Part B good | mass error, Part B bad |
|---|---|---|
| defaults | 76% | 248% |
| Part B | 7% | 66% |
| defaults + small calibration | 26% | 38% |
| Part B + small calibration | 21% | 23% |
| defaults + large calibration | 8% | 8% |
| Part B + large calibration | 7% | 10% |

#### Every object

Open-loop mean error in cm, 30 draws each:

| object | measured, g | Part B, g | truth | defaults | Part B | defaults + small calibration | Part B + small calibration | defaults + large calibration | Part B + large calibration |
|---|---|---|---|---|---|---|---|---|---|
| Chips can | 205 | 165 | 1.2 | 49.0 | 13.4 | 9.2 | 6.0 | 4.0 | 4.4 |
| Master chef can | 414 | 350 | 1.0 | 19.9 | 16.8 | 10.9 | 7.7 | 6.2 | 5.2 |
| Cracker box | 411 | 645 | 0.7 | 25.1 | 26.3 | 6.9 | 6.7 | 3.6 | 2.8 |
| Sugar box | 514 | 499 | 1.0 | 16.4 | 15.7 | 8.9 | 5.9 | 5.1 | 2.8 |
| Tomato soup can | 349 | 358 | 1.1 | 25.9 | 12.6 | 8.9 | 8.6 | 6.4 | 4.7 |
| Mustard bottle | 603 | 596 | 1.0 | 14.3 | 14.7 | 9.6 | 6.5 | 4.8 | 5.4 |
| Tuna fish can | 171 | 175 | 0.8 | 57.3 | 12.6 | 11.6 | 5.0 | 3.2 | 5.1 |
| Pudding box | 187 | 136 | 0.8 | 55.7 | 18.1 | 9.3 | 5.6 | 5.2 | 4.6 |
| Gelatin box | 97 | 108 | 0.6 | 78.2 | 9.8 | 10.1 | 6.5 | 4.4 | 3.5 |
| Potted meat can | 370 | 397 | 1.2 | 21.4 | 13.4 | 8.3 | 9.0 | 6.5 | 4.7 |
| Bleach cleanser | 1131 | 1056 | 1.4 | 24.2 | 24.1 | 12.6 | 25.2 | 10.5 | 9.4 |
| Windex bottle | 1022 | 757 | 1.4 | 20.7 | 16.1 | 14.0 | 9.2 | 10.6 | 5.1 |
| Power drill | 895 | 989 | 1.5 | 20.5 | 29.2 | 16.5 | 9.7 | 11.4 | 10.0 |
| Padlock | 304 | 103 | 1.3 | 27.4 | 21.7 | 12.3 | 13.9 | 6.3 | 7.0 |
| Large marker | 16 | 16 | 1.0 | 89.5 | 9.0 | 10.1 | 6.2 | 4.9 | 5.1 |
| Small marker | 8 | 16 | 1.9 | 81.4 | 12.4 | 13.2 | 11.6 | 10.0 | 6.2 |
| Timer | 102 | 267 | 0.7 | 84.3 | 55.6 | 11.2 | 10.7 | 3.4 | 4.6 |
| Rubik’s Cube | 94 | 195 | 0.9 | 75.0 | 16.2 | 11.2 | 8.1 | 7.4 | 7.1 |

#### What it says

- **You cannot push first: use Part B.** 24.9 cm better than defaults [12.4, 38.9], still 18.7 cm [8.3, 30.5] without the two markers, & better for 15 of 18 objects. But 18.8 cm is not a working push: only 4% land within 2 cm, & not pushing at all leaves the object 25.3 cm away.
- **You can push first: calibrate, whatever you start from.** Two test pushes take Part B from 18.8 to 9.0 cm & defaults from 43.7 to 10.8 cm. Five take them to 5.4 & 6.3 cm.
- **Part B's extra help after calibration is small & not firmly shown.** Open-loop it is 1.8 cm [-0.4, 3.5] at the small budget & 0.9 cm [0.1, 1.7] at the large one, & the second interval touches 0 without the markers. Closed-loop points the same way (1.6 & 0.6 cm). All the point estimates favour Part B. Its clearest gain is in the worst cases: the worst-tenth mass error after calibration is 75% against 146% (small) & 37% against 64% (large).
- **Two pushes are too few to pin down the numbers.** Where Part B's mass was already good, the small calibration made it worse (median error 7% to 21%), because the search ignores how sure Part B was & noise can be explained by several combinations of mass, friction & center of mass. The pushes still landed closer, 15.6 to 8.7 cm: the fitted numbers reproduce the motion together even when each is off. Weighing the fit by the estimate's std is the obvious thing to try; it was not tried here.
- **Part B's mass being bad does not break the chain.** For those 7 objects, large calibration ends at the same 5.4 cm.
- **A bad friction guess can waste the test pushes.** For the bleach cleanser Part B says friction 0.14, far below every value drawn here. Checked after the run: 30 of its 60 small-budget pushes moved the box less than 1 cm, & the small calibration did not help (24.1 to 25.2 cm). Choosing each push after seeing the last would avoid this.
- **There is a gap left.** The best row is still 4.4 cm from the truth open-loop (0.8 cm closed-loop), with a perfect simulator. More pushes or a longer search would shrink it; how much was not tested.

#### Limits

- Nothing was pushed for real. Cans, bottles & markers are boxes here: they do not roll, & their contents do not slosh.
- The defaults do not use the object's size, which every condition knows. A default of "size x a typical density" would be harder to beat, above all for the markers, where 0.65 kg is absurd. Comparison A is against C3's default only.
- The comparison is only as good as the drawn friction & center of mass. Part B's friction cannot be scored here, since the true value is made up.
- 18 objects, so the intervals on 11 & 7 objects are rough.
- The calibrator is CMA-ES. Part A's trained editor was not run: its checkpoint is on another machine & it was trained on another scene, so it needs an adapter or retraining. The calibrator is one swappable function for that purpose.
- Planning uses the estimates' means, as the pipeline does today. C3 found that means overshoot when the mass is very uncertain (the timer, 267 ± 400 g, is the worst Part B row).
- Every condition used one planner setting & one kind of task, & the force-driven pusher makes it sensitive to physics on purpose (see C3).

Reproduce (needs B27's caches & photos in `data/ycb/`, & the estimator's heads): the commands are in `payoff/README.md`.

### C6 with Part A's editor: Part B -> editor -> pushing task (2026-12-20)

**Run.** `uv run python -m payoff.real_objects --editor checkpoints/c6_editor_300k.pt --processes 7`, C6's exact design (18 weighed YCB objects x 30 draws, same seeds), with Titanicspike's editor trained in C6's world (A17, #58; checkpoint sent by Titanicspike, not in git, loaded as plain weights). One run, 28 minutes on the M1 Pro, no API calls. The CMA-ES rows reproduce C6's published numbers exactly.

**Open-loop mean distance from the target, cm** (closed-loop in brackets), all 18 objects:

| start | no calibration | CMA-ES, 2 pushes (104 worlds) | editor, 2 pushes (6 worlds) | CMA-ES, 5 pushes (304) | editor, 5 pushes (6) |
|---|---|---|---|---|---|
| defaults | 43.7 (44.5) | 10.8 (4.7) | 7.7 (2.4) | 6.3 (1.9) | 6.4 (2.1) |
| Part B | 18.8 (13.1) | 9.0 (3.1) | 7.1 (2.0) | 5.4 (1.3) | 5.6 (1.4) |

Truth: 1.1 (0.5). Not pushing: 25.3.

**Paired differences, open-loop, intervals over objects** (positive: the second lands closer):

| first | second | all 18 | without the 2 markers |
|---|---|---|---|
| Part B + CMA-ES, 2 pushes | Part B + editor, 2 pushes | 1.9 [0.9, 2.9] | |
| defaults + editor, 2 pushes | Part B + editor, 2 pushes | 0.6 [-0.4, 1.6] (closed-loop 0.4 [0.1, 0.8]) | 0.2 [-0.7, 1.2] |
| defaults + editor, 5 pushes | Part B + editor, 5 pushes | 0.8 [-0.3, 2.2] | 0.5 [-0.6, 1.9] |

(The defaults-vs-Part B editor rows were computed by the master agent from the raw results after the run, with the same bootstrap over objects; the rest are the script's own tables.)

**Mass error after calibration (median):** editor 4% (2 pushes) & 2 to 3% (5 pushes) from either start, against 22 to 29% & 8% for CMA-ES.

**Verdict.** The whole pipeline works with the editor, & the editor is the better calibrator at 2 pushes: closer landings & far better numbers with 6 simulations instead of 104; at 5 pushes it ties CMA-ES. Once the editor calibrates, Part B's starting guess adds little: 0.2 to 0.8 cm open-loop, not shown with confidence; a small closed-loop gain at 2 pushes. Part B's clear value remains the case where nothing can be pushed first (18.8 vs 43.7 cm).

**Limits.** Same as C6: the simulator plays reality (no model mismatch, the easy case for a learned editor), only mass & size are measured, Part B's search was tuned on these objects, & C3's default ignores size. The editor was trained on a broad range around defaults, so starting from defaults is in-distribution for it.

### C7: calibration with Part B's estimate as a prior (MAP) against plain fitting (2026-12-20)

**No. With 2 test pushes, calibrating by maximum a posteriori does not beat C6's plain fit, from Part B or from defaults, & it does not keep good Part B masses from getting worse (median error 7% before, 19% after plain fit, 20% after MAP).** Part B + MAP against Part B + plain fit: 0.2 cm [-0.9, 1.3] open-loop. Part B + MAP against defaults + MAP: 0.8 cm [-1.1, 2.5]. Neither interval excludes 0. The one clear gain is small & goes to defaults: 1.1 cm [0.3, 1.9] with 2 pushes. A check after the run shows why: in 32 of 32 episodes looked at, the 2-push answer scores worse on its own objective than the true numbers do, so the bottleneck is the search (104 simulated worlds), not what it scores.

**Read this before the numbers.** As in C6: only mass & size are measured; friction & center of mass are drawn; reality is the same simulator calibration uses (an easy case); Part B's search was tuned on these YCB objects. New here: a prior is only as good as Part B's stds, & Part B's stds are wide (about half the mean for 13 of 18 objects, larger than the mean for 3 more).

#### Setup

Rules in the docstring of `payoff/prior_vs_fit.py`, committed before the run (`9b6e9a7`). Seen before fixing them: the unit tests, Part B's mass coverage (no episodes) & a 1-draw-per-object timing run on seeds never used again, whose median mass-error lines I saw by mistake while filtering for its timing line. Nothing was changed after it. One run, 21.7 minutes on an M1 Pro, 7 processes, nothing tuned afterwards.

- **Design:** C6's, on **new seeds** (1000 x YCB number + 500 + draw; C6 used + 0 to 29): 18 objects x 30 draws = 540 episodes. Same Part B estimates (replayed, $0), defaults, draw distributions, planner, task & scores.
- **Rows:** {defaults, Part B} x {2 pushes & 104 worlds, 5 pushes & 304 worlds} x {plain fit (C6's `CmaCalibrator`), MAP (`MapCalibrator`)}. Fit & MAP from the same start see exactly the same recording; only what the search scores differs.
- **MAP objective:** the camera's own Gaussian noise (2 mm, 1 degree) summed over every seen frame, plus the starting estimate as a prior (log-normal for mass & friction, normal in meters for the center of mass). No weighting constant. Unseen frames add nothing & a frame more than 0.5 m off or blown up counts as 0.5 m off, as in C6's loss. The angle weighs by the noise stds (0.115 m per rad), not C6's 0.05. Stds are floored at 0.1% of the search range (none in this run is that small). Details: `payoff/README.md`.

#### Part B's mass coverage

The scale's mass is inside 1 std of Part B's for 17 of 18 objects as Part B states it (16 of 18 on the prior's log scale) & inside 2 std for 17 of 18 either way. The one miss is the master chef can (350 ± 28 g against 414 g: 2.1 log-std). Part B's stds are honest, but mostly wide, so for most objects the prior says little.

#### Final distance from the target

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | median | within 2 cm | lost |
|---|---|---|---|---|---|---|---|---|
| defaults + small fit | 10.9 [9.8, 11.9] | 9.3 [7.9, 10.2] | 9% | 0% | 4.4 [3.4, 5.5] | 2.4 [2.0, 2.8] | 44% | 1% |
| defaults + small MAP | 9.8 [8.9, 10.7] | 7.9 [6.7, 8.9] | 12% | 0% | 3.8 [3.2, 4.4] | 2.2 [1.9, 2.6] | 46% | 0% |
| Part B + small fit | 9.2 [7.9, 10.8] | 6.3 [5.1, 8.2] | 19% | 0% | 3.2 [2.1, 4.4] | 1.5 [1.1, 1.7] | 65% | 0% |
| Part B + small MAP | 9.0 [7.5, 10.9] | 6.0 [5.1, 7.2] | 22% | 0% | 2.8 [2.1, 3.6] | 1.5 [1.2, 1.8] | 61% | 0% |
| defaults + large fit | 6.1 [5.3, 6.8] | 3.4 [2.7, 3.8] | 35% | 0% | 1.7 [1.2, 2.4] | 0.9 [0.7, 1.1] | 80% | 0% |
| defaults + large MAP | 6.6 [5.8, 7.4] | 3.7 [2.9, 4.5] | 32% | 0% | 1.6 [1.3, 2.0] | 0.9 [0.7, 1.1] | 77% | 0% |
| Part B + large fit | 5.2 [4.5, 6.2] | 2.6 [2.0, 3.0] | 44% | 0% | 1.3 [0.9, 1.8] | 0.7 [0.6, 0.8] | 84% | 0% |
| Part B + large MAP | 5.2 [4.5, 6.0] | 2.6 [2.1, 3.1] | 41% | 0% | 1.2 [0.9, 1.5] | 0.8 [0.6, 0.9] | 87% | 0% |
| (not pushing at all) | 25.2 | 25.5 | 0% | 0% | 25.2 | 25.5 | 0% | 0% |

The plain-fit rows land within 0.3 cm of C6's on the new draws (C6: 10.8, 9.0, 6.3, 5.4 cm open-loop).

Paired by episode, intervals over the 18 objects (positive = the second is better):

| first | second | open-loop: first minus second, cm | closed-loop |
|---|---|---|---|
| Part B + small fit | Part B + small MAP | 0.2 [-0.9, 1.3] | 0.4 [-0.3, 1.3] |
| defaults + small MAP | Part B + small MAP | 0.8 [-1.1, 2.5] | 1.1 [0.2, 1.9] |
| defaults + small fit | defaults + small MAP | 1.1 [0.3, 1.9] | 0.6 [-0.1, 1.4] |
| Part B + large fit | Part B + large MAP | 0.1 [-0.5, 0.6] | 0.1 [-0.1, 0.3] |
| defaults + large MAP | Part B + large MAP | 1.4 [0.8, 2.0] | 0.4 [0.1, 0.8] |
| defaults + large fit | defaults + large MAP | -0.5 [-1.1, 0.1] | 0.1 [-0.3, 0.6] |

#### Mass error, before & after

Median over episodes (before = the starting estimate):

| numbers | all 18 | Part B's mass good (11) | Part B's mass bad (7) |
|---|---|---|---|
| defaults, before | 100% | 76% | 248% |
| Part B, before | 14% | 7% | 66% |
| defaults + small fit | 33% | 29% | 38% |
| defaults + small MAP | 29% | 29% | 30% |
| Part B + small fit | 21% | 19% | 28% |
| Part B + small MAP | 22% | 20% | 26% |
| defaults + large fit | 9% | 8% | 11% |
| defaults + large MAP | 11% | 9% | 16% |
| Part B + large fit | 8% | 7% | 9% |
| Part B + large MAP | 11% | 10% | 12% |

Worst tenth of mass error after Part B + small calibration: 71% fit, 85% MAP. Friction error after Part B + large: 8% fit, 12% MAP.

#### Does the prior hurt when Part B's mass was bad?

No harm shown. For the 7 objects whose Part B mass is beyond a factor of 1.3 (C6's split), Part B + fit minus Part B + MAP is -0.1 cm [-2.4, 1.5] with 2 pushes & -0.4 cm [-1.0, 0.2] with 5, & MAP's mass error is no worse with 2 pushes (26% against 28%). The planned split by coverage (scale mass outside 2 log-std of Part B's) holds only the master chef can, so it says nothing: there the 2-push MAP mass error was 13% against 21% for plain fit, on one object.

#### Why it did not help: the search, not the objective (checked after the run)

For 32 episodes (8 each of the sugar box, master chef can, tuna fish can & bleach cleanser, Part B + small MAP) I rebuilt the pushes & recording & scored the MAP objective at the answer & at the true numbers. In all 32 the answer scored worse than the truth: median 251 nats worse, quartiles 88 to 735. The true numbers are a lower bound on what the optimum scores, so the search stopped far from the posterior's best point. With 2 mm & 1 degree noise over every frame, the likelihood is so sharp that the prior's pull (a few nats) is small next to what 104 worlds of CMA-ES leave on the table. Changing what is scored cannot fix a search that does not reach the best score. This check was not in the rules & changed nothing in the run.

#### What it says

- **With 2 pushes, MAP is not worth it from Part B.** 0.2 cm [-0.9, 1.3] against plain fit, & the good masses still drift (7% to 20%).
- **Part B + MAP does not beat defaults + MAP with 2 pushes** open-loop (0.8 cm [-1.1, 2.5]); closed-loop it does (1.1 cm [0.2, 1.9]). With 5 pushes Part B helps both ways (1.4 cm [0.8, 2.0] open-loop).
- **MAP helps defaults a little with 2 pushes** (1.1 cm [0.3, 1.9] open-loop; mass 33% to 29%), & not at all with 5 (-0.5 cm [-1.1, 0.1]).
- **With 5 pushes MAP's numbers are slightly worse** (mass 8% to 11%, friction 8% to 12% from Part B) without landing any differently (0.1 cm [-0.5, 0.6]). One possible reason, not tested: MAP weighs an angle error at 0.115 m per rad against C6's 0.05, which changes which combination of numbers fits best.
- **What to try next, if anything:** a longer search, or a local refinement (e.g. Gauss-Newton on the same objective) after CMA-ES, before any further change to the objective. This run cannot say whether MAP helps once the search converges.

#### Limits

- Reality is the same simulator calibration uses, so there is no model mismatch. On a real robot the noise model would be wrong too, & the prior might matter more.
- Part B was tuned on these YCB objects. The prior is only as good as Part B's stds; here they are honest but wide, so this run tests a weak prior.
- 18 objects: the 11-to-7 split is rough, & the coverage split has 1 object.
- The answer's std is still the search's final spread, not a posterior std; nothing scored it.
- Only the means go to the planner, as in C6.

Reproduce: `uv run python -m payoff.prior_vs_fit` (needs C6's Part B estimates in `data/payoff/part_b_ycb/`; see `payoff/README.md`).

### C8: a better search on the same budget, for both calibrators (2026-12-20)

**Partly. With 2 test pushes the fix makes Part B + plain fit land closer (1.7 cm [0.7, 2.6] open-loop) & roughly halves how much good Part B masses get worse (7% before; 20% after plain fit without the fix, 13% with it). It does not make Part B beat defaults: both get the fix's gain (1.3 cm [-0.2, 2.7] plain fit, 0.3 cm [-1.6, 2.1] MAP). For MAP, the gain from Part B is not shown (0.6 cm [-0.4, 1.7]). With 5 pushes the fix, with the split chosen at 2 pushes, makes numbers worse (mass error 7% -> 14%) & lands no closer.** Equal budget throughout: 104 worlds with 2 pushes, 304 with 5, with & without the fix.

**Read this before the numbers.** As in C6 & C7: only mass & size are measured; friction & center of mass are drawn; reality is the same simulator calibration uses (no model mismatch, an easy case); Part B's search was tuned on these YCB objects. New here: the fix's method & split were chosen on C7's 32 diagnostic episodes (4 objects, 2 pushes only), so the 5-push rows test a split nobody tuned for them. Half of C7's draws (15 per object) to fit 30 minutes.

#### The fix

Switched on per row (`Row(..., polish=True)`), for either calibrator; off is the default & reproduces the old search number for number (tested). With it, `CmaCalibrator.polished` (`payoff/calibrate.py`):

1. scores the starting point (the estimate's means) first, & returns the best point scored anywhere, start included, so the answer never scores worse than the start;
2. runs CMA-ES as before on 40% of the rest of the budget, in whole generations of 8;
3. spends the rest on Levenberg-Marquardt: both objectives are sums of squares, so a straight-line model of each frame's mismatch gives a step. Each round is one batch of 8 worlds: 4 candidate steps (damping from bold to careful) & 4 small probes along each number, which give the next round's slope.

| pushes | total worlds | start | CMA-ES | refinement |
|---|---|---|---|---|
| 2 | 104 | 1 | 40 (5 generations) | 63 |
| 5 | 304 | 1 | 120 (15 generations) | 183 |

#### The cheap check first (C7's 32 diagnostic episodes)

Part B + 2 pushes, sugar box, master chef can, tuna fish can & bleach cleanser, 8 draws each (C7's seeds). Objective at the answer minus at the true numbers (positive = the search stopped short of the best score):

| calibrator | fix | answer at least as good as the truth | median gap [quartiles] | median mass error |
|---|---|---|---|---|
| plain fit | off | 0 of 32 | 2.0e-5 [5.1e-6, 5.1e-5] | 26% |
| plain fit | on | 0 of 32 | 2.6e-6 [1.1e-6, 7.3e-6] | 16% |
| MAP | off | 0 of 32 | 251 nats [88, 735] | 22% |
| MAP | on | 1 of 32 | 32 nats [5, 106] | 13% |

The MAP-off row repeats C7's check exactly. The fix closes about 8/9 of the gap but seldom all of it. **The method & split were chosen on this check:** a pattern search along CMA-ES's final axes first (0 of 32 at refinement shares from 0.2 to 0.9, gap shrank at most 2x), then Levenberg-Marquardt at shares 0.35, 0.6 & 0.8 & probe steps of 0.02 to 1.0 of CMA-ES's final spread; kept: share 0.6, probe 0.3.

#### Setup

Rules in the docstring of `payoff/search_fix.py`, committed before the run (`04d9187`). Seen before: the unit tests, the check above & a 1-draw timing run on seeds never used again (only its timing line). One run, 25.2 minutes on an M1 Pro, 7 processes, nothing tuned afterwards.

- **Design:** C7's, on **new seeds** (1000 x YCB number + 2000 + draw): 18 objects x 15 draws = 270 episodes, 19 rows.
- **Rows:** truth, defaults & Part B uncalibrated, & {defaults, Part B} x {2, 5 pushes} x {plain fit, MAP} x {fix off, on}. Rows with the same start & push count see exactly the same recording.

#### Final distance from the target (calibrated rows)

| planned with | open-loop mean, cm | median | within 2 cm | closed-loop mean, cm | median | within 2 cm |
|---|---|---|---|---|---|---|
| defaults + 2 pushes fit | 10.3 [9.1, 11.5] | 8.3 | 10% | 4.5 [3.3, 5.9] | 2.3 | 45% |
| defaults + 2 pushes fit + fix | 8.4 [7.2, 9.7] | 6.0 | 23% | 3.0 [2.3, 3.8] | 1.6 | 60% |
| defaults + 2 pushes MAP | 9.9 [8.8, 11.1] | 8.2 | 10% | 3.6 [2.6, 4.8] | 2.0 | 51% |
| defaults + 2 pushes MAP + fix | 8.0 [6.6, 9.2] | 6.2 | 21% | 3.2 [2.2, 4.5] | 1.4 | 59% |
| Part B + 2 pushes fit | 8.8 [7.2, 10.7] | 6.2 | 19% | 3.0 [2.1, 4.2] | 1.4 | 64% |
| Part B + 2 pushes fit + fix | 7.2 [5.9, 8.6] | 3.9 | 29% | 2.9 [1.5, 5.2] | 1.0 | 69% |
| Part B + 2 pushes MAP | 8.3 [7.0, 9.8] | 6.0 | 16% | 2.7 [2.0, 3.4] | 1.4 | 60% |
| Part B + 2 pushes MAP + fix | 7.7 [6.3, 9.2] | 4.3 | 29% | 2.1 [1.3, 3.2] | 1.0 | 74% |
| defaults + 5 pushes fit | 6.4 [5.2, 7.5] | 3.0 | 35% | 2.2 [1.3, 3.3] | 0.8 | 81% |
| defaults + 5 pushes fit + fix | 6.9 [5.5, 8.2] | 3.8 | 30% | 2.0 [1.4, 2.9] | 0.9 | 75% |
| defaults + 5 pushes MAP | 6.9 [5.8, 8.0] | 3.9 | 31% | 1.9 [1.4, 2.6] | 1.0 | 76% |
| defaults + 5 pushes MAP + fix | 6.4 [5.4, 7.5] | 3.7 | 31% | 1.7 [1.4, 2.0] | 1.0 | 75% |
| Part B + 5 pushes fit | 5.1 [4.0, 6.3] | 2.4 | 43% | 1.4 [1.0, 1.8] | 0.8 | 83% |
| Part B + 5 pushes fit + fix | 5.6 [4.9, 6.3] | 3.3 | 33% | 1.3 [1.0, 1.5] | 0.8 | 82% |
| Part B + 5 pushes MAP | 4.8 [3.7, 5.9] | 2.3 | 44% | 1.3 [0.9, 1.8] | 0.8 | 85% |
| Part B + 5 pushes MAP + fix | 5.6 [4.7, 6.5] | 2.6 | 40% | 1.2 [1.0, 1.4] | 0.9 | 84% |

Uncalibrated, open-loop: truth 1.0 cm, Part B 19.8, defaults 43.1 (20% lost), not pushing 25.0. No calibrated row lost a box open-loop; Part B + 2 pushes fit + fix lost 1% closed-loop. (In the run's own table the rows are named "small" for 2 pushes & "large" for 5.)

#### Paired differences

Paired by episode, 95% bootstrap intervals over the 18 objects (positive = the second is better). The first four rows are the main question.

| first | second | open-loop, cm | closed-loop, cm |
|---|---|---|---|
| Part B + 2 pushes fit | Part B + 2 pushes fit + fix | **1.7 [0.7, 2.6]** | 0.1 [-1.3, 1.1] |
| defaults + 2 pushes fit + fix | Part B + 2 pushes fit + fix | 1.3 [-0.2, 2.7] | 0.1 [-2.2, 1.6] |
| Part B + 2 pushes MAP | Part B + 2 pushes MAP + fix | 0.6 [-0.4, 1.7] | 0.5 [0.1, 0.9] |
| defaults + 2 pushes MAP + fix | Part B + 2 pushes MAP + fix | 0.3 [-1.6, 2.1] | 1.1 [-0.4, 2.6] |
| defaults + 2 pushes fit | defaults + 2 pushes fit + fix | 1.8 [0.7, 2.9] | 1.5 [0.5, 2.8] |
| defaults + 2 pushes MAP | defaults + 2 pushes MAP + fix | 1.9 [0.8, 3.2] | 0.3 [-0.9, 1.4] |
| Part B + 5 pushes fit | Part B + 5 pushes fit + fix | -0.5 [-1.7, 0.8] | 0.1 [-0.2, 0.4] |
| defaults + 5 pushes fit + fix | Part B + 5 pushes fit + fix | 1.3 [-0.1, 2.7] | 0.7 [0.3, 1.5] |
| Part B + 5 pushes MAP | Part B + 5 pushes MAP + fix | -0.8 [-1.7, 0.0] | 0.1 [-0.2, 0.4] |
| defaults + 5 pushes MAP + fix | Part B + 5 pushes MAP + fix | 0.8 [0.1, 1.6] | 0.5 [0.3, 0.7] |
| defaults + 5 pushes fit | defaults + 5 pushes fit + fix | -0.5 [-1.5, 0.5] | 0.2 [-0.2, 0.8] |
| defaults + 5 pushes MAP | defaults + 5 pushes MAP + fix | 0.5 [-0.5, 1.6] | 0.2 [-0.2, 0.8] |
| Part B + 2 pushes fit + fix | Part B + 2 pushes MAP + fix | -0.5 [-1.7, 0.6] | 0.8 [-0.6, 2.7] |
| Part B + 5 pushes fit + fix | Part B + 5 pushes MAP + fix | -0.0 [-0.9, 1.0] | 0.1 [-0.1, 0.2] |

For the 11 objects whose Part B mass is good (within a factor of 1.3): the fix helps Part B + plain fit by 1.8 cm [0.7, 2.8] open-loop & Part B + MAP by 0.8 cm [-0.5, 2.0]; Part B + fix against defaults + fix: 1.5 cm [-0.9, 3.5] (fit), 0.0 cm [-2.4, 2.5] (MAP).

#### Numbers handed to the planner

Median over episodes (before = the starting estimate):

| numbers | mass, all 18 | mass, Part B good (11) | mass, Part B bad (7) | friction | center of mass, mm |
|---|---|---|---|---|---|
| defaults, before | 100% | 76% | 248% | 33% | 7.8 |
| Part B, before | 14% | 7% | 66% | 34% | 7.8 |
| defaults + 2 pushes fit / + fix | 29% / 18% | 28% / 17% | 31% / 20% | 32% / 18% | 7.2 / 5.1 |
| defaults + 2 pushes MAP / + fix | 33% / 21% | 31% / 19% | 33% / 28% | 31% / 19% | 7.4 / 4.6 |
| Part B + 2 pushes fit / + fix | 23% / 15% | 20% / **13%** | 24% / 20% | 26% / 17% | 6.6 / 3.7 |
| Part B + 2 pushes MAP / + fix | 25% / 17% | 20% / **13%** | 35% / 24% | 25% / 19% | 6.1 / 3.4 |
| defaults + 5 pushes fit / + fix | 7% / 16% | 6% / 16% | 11% / 14% | 8% / 16% | 1.8 / 2.2 |
| defaults + 5 pushes MAP / + fix | 10% / 17% | 8% / 17% | 11% / 19% | 10% / 17% | 1.6 / 2.2 |
| Part B + 5 pushes fit / + fix | 7% / 14% | 8% / 14% | 6% / 16% | 8% / 16% | 1.7 / 1.9 |
| Part B + 5 pushes MAP / + fix | 10% / 14% | 10% / 11% | 11% / 17% | 12% / 14% | 1.5 / 1.8 |

#### What it says

- **With 2 pushes the search was the bottleneck, & a better one helps every start.** Every number improves (mass 23% -> 15%, friction 26% -> 17%, center of mass 6.6 -> 3.7 mm from Part B by plain fit), & every 2-push row lands closer open-loop. But defaults gain as much as Part B (1.8 & 1.9 cm), so the fix does not make Part B's head start count for more.
- **Good Part B masses still get worse, less so:** 7% before, 13% after 2 pushes with the fix (20% without). The search still stops short of its own best score in 31 of 32 checked episodes, so a good start is still partly lost.
- **With 5 pushes the fix hurts the numbers.** Giving up 184 of CMA-ES's 304 worlds costs more than the refinement wins back: CMA-ES alone already converged well there (mass 7%). Landing is no better (-0.5 cm [-1.7, 0.8] plain fit, -0.8 cm [-1.7, 0.0] MAP). The split was chosen at 2 pushes; this run says it should not be used at 5. A budget-dependent split, or refining only when CMA-ES has not converged, are the obvious next tries, untested.
- **Default calibrator: no clear choice.** With the fix, plain fit against MAP from Part B is -0.5 cm [-1.7, 0.6] with 2 pushes & -0.0 cm [-0.9, 1.0] with 5, so by the rule fixed beforehand neither should become the default. If a 2-push setting is used, turning the fix on is supported for plain fit (open-loop) & not contradicted for MAP; nothing was changed in the code's defaults.

#### Limits

- Reality is the same simulator calibration uses, so there is no model mismatch: real pushes would add one, & the refinement's sharp local steps may suffer more from it than CMA-ES does.
- Part B was tuned on these YCB objects; friction & center of mass are drawn, not measured.
- The fix was chosen on 32 episodes of 4 objects at 2 pushes (C7's check), so it is tuned for that budget; it is not a fair test at 5 pushes.
- 15 draws per object (half of C7), 18 objects: intervals are wide; the 11-to-7 split is rough.
- The returned std is still CMA-ES's final spread, not a tested uncertainty; only the means go to the planner.

Reproduce: `uv run python -m payoff.search_fix --check` & `uv run python -m payoff.search_fix` (needs C6's Part B estimates in `data/payoff/part_b_ycb/`; see `payoff/README.md`).

## Benchmark v1: the whole pipeline on 14 YCB objects it never saw (C10, 2026-12-20)

> **Corrected by Benchmark v2 (C15, end of this file):** "even planning with the true numbers is worse than not pushing" & "no row beats leaving the object where it is" hold for the average only. The 7 of these 14 objects that slide land 10.4 cm off with the true numbers in this very run (24.6 for not pushing); the 7 that can tip or roll land 43.3 cm off & supply 67 of the 68 lost episodes. Part of the mismatch was the friction cone, a numerical choice.

**Mass guessing holds up on new objects: B30's combination C1 is best (median error 0.42, i.e. a factor of 1.5; truth inside its range for 13 of 14), & Part B's full pipeline is far better than the default (paired 0.95 lower mean error). The pushing task does not: once "reality" is the scanned shape with other contact settings, even planning with the true numbers lands 26.8 cm from the target on average, worse than not pushing at all (24.8 cm). Calibration recovers most of what a bad mass costs, the editor beats CMA-ES from defaults, & Part B adds nothing once you can push.**

Rules: `docs/bench_v1_rules.md`, committed (`e977146`) before any paid call or result. Code: `payoff/bench_v1.py` (objects, reality world, pushing task), `eval/bench_v1_mass.py` (mass guesses). Everything else frozen as on `origin/main` `03c72a8`. One run, no crash fixes needed.

### Objects

YCB Table 2 rows not among C6's 18, after rules by category (no single mass, no scan, no closed Google 16k mesh, sets of pieces, deformables, free rollers, under 3 g) & two geometric rules (table size within 1.5x of the scan on every side; rests untouched for 1 s). **14 objects:** pitcher base, bowl, mug, plate, fork, spatula, wood block, scissors, Phillips & flat screwdriver, large & extra-large clamp, foam brick, dice (5 g to 729 g). Excluded by the geometric rules: banana, skillet lid, spoon, adjustable wrench, hammer (table size does not fit the scan), knife & medium clamp (tilt at rest). Search found a mass ("branded") for only 3: pitcher base, scissors, flat screwdriver; these are mostly generic objects, unlike C6's branded groceries.

### Part 1: guessing the mass

e = |ln(pred / true)|; ranges are each method's ~68% range. All 14 objects have all five answers.

| objects | method | n | median e | mean e | within 1.5x | within 2x | truth in range |
|---|---|---|---|---|---|---|---|
| pooled | C3 default | 14 | 1.42 | 1.65 | 0% | 14% | 21% |
| pooled | Part B (full pipeline) | 14 | 0.63 | 0.70 | 29% | 57% | 71% |
| pooled | estimator alone | 14 | 0.54 | 0.64 | 36% | 64% | 86% |
| pooled | direct (Haiku) | 14 | 0.50 | 0.70 | 43% | 71% | 29% |
| pooled | **C1** | 14 | **0.42** | **0.57** | **50%** | **79%** | **93%** |
| branded | Part B | 3 | 0.82 | 0.69 | 33% | 33% | 33% |
| branded | C1 | 3 | 0.16 | 0.30 | 67% | 100% | 100% |
| not branded | Part B | 11 | 0.60 | 0.70 | 27% | 64% | 82% |
| not branded | C1 | 11 | 0.50 | 0.65 | 45% | 73% | 91% |

Paired mean e differences, 95% bootstrap over objects (negative = first better): C1 vs estimator -0.07 [-0.26, +0.13]; C1 vs direct -0.13 [-0.38, +0.10]; Part B vs C1 +0.13 [-0.10, +0.36]; **Part B vs default -0.95 [-1.55, -0.45]**.

- **C1 repeats B30's ranking on fresh objects:** best on every summary, with an honest range (93% inside a ~68% range: if anything too wide). With 14 objects none of its leads over the estimator or direct is shown by the intervals.
- **Search barely helps these objects.** On the 11 without a search hit Part B *is* the estimator (same answers). On the 3 hits search was worse than the photo methods: the scissors page gave 243 g for 82 g, the pitcher base 406 g for 178 g. Direct reasoning got all three within 1.5x.
- **Direct's ranges are again too narrow** (29% inside), as in B29 & B30.
- Worst cases: spatula (52 g; estimator 365 g), foam brick (28 g; direct 450 g), the two clamps (direct 40 g for 125 g & 202 g).

### Part 2: the pushing task, reality differing from the planner

Reality is a separate MuJoCo world: the object's scan (convex hull, standing as scanned), its measured mass, center of mass & inertia from the mesh, contact changed from the planner's (pusher friction 0.5 not 0.3, spinning friction on the table, pyramidal cone), & `envs/noise.py` camera noise on the test pushes (2 mm & 1 degree per frame plus 2 mm per push). The planner, CMA-ES & the editor still use a box of the table's size. 30 draws per object (friction 0.2 to 0.8 & target), 420 episodes, 15 rows, 25.9 minutes on 7 processes.

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | lost |
|---|---|---|---|---|---|---|
| truth (the mismatch floor) | 26.8 [16.5, 38.9] | 12.8 | 4% | 16% | 28.5 [15.1, 44.3] | 22% |
| truth + 5 pushes, CMA-ES | 28.2 [19.0, 39.2] | 15.2 | 3% | 16% | 31.1 [18.1, 46.6] | 25% |
| truth + 5 pushes, editor | 27.7 [19.1, 38.5] | 15.4 | 2% | 15% | 27.7 [16.1, 42.6] | 20% |
| defaults | 70.5 [57.9, 82.5] | 100.0 | 0% | 51% | 74.3 [62.1, 86.1] | 65% |
| defaults + 2 pushes, CMA-ES | 34.2 [25.9, 44.8] | 19.0 | 0% | 19% | 34.4 [23.0, 48.6] | 24% |
| defaults + 2 pushes, editor | 32.0 [23.1, 43.2] | 17.2 | 2% | 18% | 31.8 [20.7, 45.4] | 23% |
| defaults + 5 pushes, CMA-ES | 34.0 [25.2, 45.0] | 18.1 | 1% | 20% | 34.7 [23.1, 47.6] | 26% |
| defaults + 5 pushes, editor | 30.0 [21.4, 40.6] | 16.6 | 1% | 16% | 30.2 [19.5, 43.3] | 22% |
| Part B | 59.2 [44.3, 73.2] | 57.2 | 1% | 42% | 62.5 [48.0, 76.4] | 51% |
| Part B + 2 pushes, CMA-ES | 34.2 [25.3, 45.0] | 18.2 | 1% | 20% | 33.7 [22.6, 47.1] | 25% |
| Part B + 2 pushes, editor | 31.8 [24.0, 41.0] | 16.8 | 1% | 18% | 32.9 [22.1, 46.1] | 24% |
| Part B + 5 pushes, CMA-ES | 33.9 [25.8, 42.8] | 18.6 | 1% | 19% | 33.4 [23.7, 45.1] | 24% |
| Part B + 5 pushes, editor | 31.1 [22.9, 40.7] | 17.2 | 1% | 17% | 32.6 [21.5, 45.6] | 24% |
| (not pushing at all) | 24.8 | 24.9 | 0% | 0% | 24.8 | 0% |

The truth + 2 pushes rows (27.4 & 29.7 cm) are in the run's output (`data/bench_v1/robot_run.txt`, not committed).

Paired differences, open-loop (first minus second, cm), 95% bootstrap over the 14 objects:

| comparison | open-loop | closed-loop |
|---|---|---|
| A. defaults vs Part B | 11.3 [-4.3, 28.4] | 11.8 [-2.7, 27.1] |
| B. defaults vs Part B, + 2 pushes, CMA-ES | 0.0 [-3.3, 3.4] | 0.7 [-2.2, 3.7] |
| B. defaults vs Part B, + 5 pushes, CMA-ES | 0.1 [-4.2, 4.8] | 1.2 [-2.9, 6.1] |
| B. defaults vs Part B, + 2 pushes, editor | 0.2 [-3.6, 4.6] | -1.2 [-4.9, 2.6] |
| B. defaults vs Part B, + 5 pushes, editor | -1.1 [-4.0, 1.6] | -2.4 [-5.6, 0.6] |
| C. CMA-ES vs editor, Part B + 2 pushes | 2.4 [-0.7, 5.4] | 0.7 [-2.2, 4.0] |
| C. CMA-ES vs editor, Part B + 5 pushes | 2.8 [-1.3, 6.8] | 0.8 [-3.2, 4.7] |
| C. CMA-ES vs editor, defaults + 2 pushes | **2.2 [0.3, 4.2]** | 2.6 [-1.1, 6.1] |
| C. CMA-ES vs editor, defaults + 5 pushes | **4.0 [1.3, 7.1]** | 4.4 [-0.2, 9.2] |
| Part B vs Part B + 2 pushes, editor | **27.3 [9.7, 44.8]** | **29.6 [11.5, 47.7]** |
| D. truth vs truth + 5 pushes, CMA-ES | -1.3 [-6.3, 3.4] | -2.6 [-6.7, 1.5] |
| D. truth vs truth + 5 pushes, editor | -0.8 [-4.0, 2.9] | 0.9 [-3.5, 6.0] |
| D. Part B + 5 pushes, editor vs truth | 4.3 [-0.4, 9.0] | 4.1 [-2.0, 10.3] |

Per object, open-loop truth / Part B + 5 pushes, editor (cm): foam brick 6.7 / 8.2, large clamp 9.1 / 13.3, extra-large clamp 9.4 / 13.2, bowl 9.8 / 23.2, scissors 10.5 / 16.7, spatula 12.7 / 17.1, plate 14.5 / 20.6, mug 18.2 / 42.6, fork 24.6 / 28.9, pitcher base 32.7 / 36.2, wood block 39.6 / 49.7, dice 42.4 / 39.9, flat screwdriver 61.5 / 59.6, Phillips screwdriver 83.8 / 66.3.

#### What it says

- **The mismatch is the story.** In C6 (box reality) planning with the truth landed 1.1 cm away; here 26.8 cm, with 16% of episodes lost. Calibrating from the truth does not help (D: -1.3 & -0.8 cm, no difference shown): fitting four box numbers to a scanned shape does not buy back the shape. No row beats leaving the object where it is (24.8 cm). With this planner & this reality, the chain does not yet do the task.
- **The damage is uneven.** Flat, low objects (foam brick, clamps, bowl, scissors, spatula, plate) land 7 to 15 cm off from the truth & 8 to 23 cm after Part B + 5 pushes. Objects that roll or tip are where it fails: the two screwdrivers (round handles; a roll past 30 degrees counts as lost by the rules), the tall wood block & pitcher, & the 16 mm dice. The mug's handle sticks out of the table's 8 cm footprint, so some of the planner's pushes land on it & are skipped.
- **A. Part B without pushing:** 11.3 cm better than defaults, interval includes 0 (C6: shown). Part B's mean masses are far too high here (median 206% off as handed to the planner, because a wide lognormal's mean sits well above its median: the bowl's 385 g median becomes 967 g), so it loses less than defaults but still loses 42% of objects.
- **B. Once you push, Part B adds nothing:** every defaults vs Part B difference after calibration is within 2.4 cm of 0, intervals include 0.
- **C. The editor beats CMA-ES from defaults** (2.2 & 4.0 cm, intervals exclude 0) with 6 simulated worlds instead of 104 or 304, & leans the same way from Part B. Its parameters are also closer to the truth (mass median 33 to 41% off vs 46 to 68% for CMA-ES), even though neither can fit this reality well.
- **Calibration still does most of the work:** Part B to Part B + 2 pushes with the editor is 27.3 cm better [9.7, 44.8].
- **Branded split:** 3 objects only; the same pattern, no difference shown anywhere it was not shown pooled, except closed-loop defaults vs Part B (13.7 [0.1, 22.5]) & defaults + 5 vs Part B + 5 with the editor (-5.2 [-9.8, -2.7], Part B worse). Too few objects to read.

### Limits

- **Small:** 14 objects, 30 draws each; intervals over objects are wide. Branded vs not is 3 vs 11.
- **YCB masses** come from a 2015 paper's table; how they were weighed is not stated, & lab copies differ. The table's sizes are wrong for several objects, which is why the size rule dropped five.
- **Same simulator family:** reality is MuJoCo too. The mismatch is shape, center of mass (from the mesh at one density; hollow objects counted as their walls), contact settings & camera, chosen by us, not measured. A real robot could be closer to the box world or further from it.
- **The tilt rule is harsh on cylinders:** a screwdriver that rolls more than 30 degrees about its long axis counts as lost though it is still on the table. Seen in the 2-object timing run, kept as written. The rest check (rule 9) did not foresee objects that rest still but roll when pushed.
- **Branded products may be in the vision model's training data;** here that is at most the 3 search hits & every photo method.
- **Fixed before the run, then seen:** the timing run (2 objects x 5 draws) & a 4-push check that the scan's mass & center of mass are set as computed; nothing was changed after either.
- **Spend:** 163 API requests, 30 web searches, 60 page fetches, about $0.59 (ledger, all runs in the cache), within the $10 budget; the 3-object check cost $0.12.

Reproduce (data under `data/`, not committed):

```
uv run python -m payoff.bench_v1 --check                       # object list & geometric checks (downloads the meshes)
uv run --env-file <repo .env> python -m eval.bench_v1_mass     # paid, cached: Part B & the photo guesses
uv run python -m eval.bench_v1_mass --score
uv run python -m payoff.bench_v1                               # 420 episodes x 15 rows, ~26 min on 7 processes
```

## C11: plan from the median of Part B's mass, not its mean (2026-12-21)

> **Corrected by Benchmark v2 (C15, end of this file):** "no row beats leaving the object alone" is an average over sliding, tipping & rolling objects; it does not hold for the ones that slide.

**What changed.** Part B writes a mass as the mean & std of a lognormal; for a wide spread the mean sits far above the median (bowl: 385 g median, 967 g mean). C6 & Benchmark v1 planned with, sized test pushes from, & started CMA-ES & the editor at that mean. `payoff/median.py` now hands them the median exp(mu), mu = ln(mean) - s2/2, s2 = ln(1 + (std/mean)^2), for mass & friction (the two the calibrators' search treats on a log scale), for the Part B rows only. Search ranges & first-step sizes are unchanged. Rules, written before the runs: `docs/c11_rules.md`. No API calls; same seeds & draws.

**Truth & defaults reproduced exactly.** Every episode of every truth & defaults row (with & without calibration, CMA-ES & editor) has the same open-loop error, closed-loop error & believed numbers as the earlier runs: C6 editor run 540 of 540 episodes per row, Benchmark v1 420 of 420. Every Part B row differs in all its episodes. Run times: C6 30:51, Benchmark v1 22:56 (7 processes).

**C6 (18 objects x 30 draws, editor run), Part B rows, old -> new.**

| row | open-loop mean, cm | closed-loop mean, cm |
|---|---|---|
| Part B | 18.8 -> 16.5 | 13.1 -> 10.7 |
| Part B + small calibration, CMA-ES | 9.0 -> 9.2 | 3.1 -> 3.7 |
| Part B + large calibration, CMA-ES | 5.4 -> 5.8 | 1.3 -> 1.9 |
| Part B + small editor | 7.1 -> 6.7 | 2.0 -> 2.1 |
| Part B + large editor | 5.6 -> 5.5 | 1.4 -> 1.6 |

Mass error as handed to the planner (median, & worst tenth above): Part B 14% & 107% -> 14% & 72%. Part B + small CMA-ES 22% -> 23%; large CMA-ES 8% -> 8%; editor 5% -> 6% (small), 3% -> 3% (large).

Paired differences, open-loop (first minus second, cm; intervals as the script gives them, 95% bootstrap over objects), old -> new: defaults vs Part B 24.9 [12.4, 38.9] -> 27.2 [14.2, 41.2]; defaults vs Part B + small calibration 1.8 [-0.4, 3.5] -> 1.6 [-0.2, 3.1]; defaults vs Part B + large calibration 0.9 [0.1, 1.7] -> 0.5 [-0.6, 1.6]; Part B vs Part B + small calibration 9.8 [5.9, 14.8] -> 7.3 [6.0, 8.6]; Part B + large calibration vs truth 4.4 [3.6, 5.2] -> 4.8 [3.7, 6.0]; Part B + large calibration vs editor -0.2 [-0.8, 0.5] -> 0.3 [-0.3, 1.0]. Closed-loop: defaults vs Part B 31.4 [15.4, 49.5] -> 33.7 [17.6, 51.9].

**Benchmark v1 (14 objects x 30 draws), Part B rows, old -> new.**

| row | open-loop mean, cm | closed-loop mean, cm |
|---|---|---|
| Part B | 59.2 -> 38.1 | 62.5 -> 40.7 |
| Part B + 2 pushes, CMA-ES | 34.2 -> 31.6 | 33.7 -> 32.2 |
| Part B + 2 pushes, editor | 31.8 -> 30.1 | 32.9 -> 29.1 |
| Part B + 5 pushes, CMA-ES | 33.9 -> 28.4 | 33.4 -> 30.5 |
| Part B + 5 pushes, editor | 31.1 -> 29.0 | 32.6 -> 29.5 |

Lost boxes, Part B: 42% -> 18% (open-loop). Mass error (median, worst tenth above): Part B 206% & 648% -> 88% & 206%; + 2 pushes CMA-ES 54% -> 51%; editor 41% -> 43%; + 5 pushes CMA-ES 46% -> 40%; editor 37% -> 39%.

Paired differences, open-loop (cm), old -> new: A. defaults vs Part B 11.3 [-4.3, 28.4] -> **32.3 [20.0, 45.8]** (closed-loop 11.8 [-2.7, 27.1] -> 33.6 [20.6, 47.7]); B. defaults vs Part B + 2 pushes, CMA-ES 0.0 [-3.3, 3.4] -> 2.6 [-1.1, 5.8]; + 5 pushes, CMA-ES 0.1 [-4.2, 4.8] -> **5.6 [2.3, 8.9]**; + 2 pushes, editor 0.2 [-3.6, 4.6] -> 1.9 [-1.6, 5.6]; + 5 pushes, editor -1.1 [-4.0, 1.6] -> 1.0 [-2.4, 4.2]; Part B vs Part B + 2 pushes, editor 27.3 [9.7, 44.8] -> 8.0 [-2.6, 19.6]; Part B + 5 pushes, editor vs truth 4.3 [-0.4, 9.0] -> 2.2 [-0.7, 4.9].

**Verdict.**
- **Without pushing, the median helps a lot where the mean was badly off.** Benchmark v1's Part B row improves 21 cm (59.2 -> 38.1) & halves its lost boxes; the C6 row improves 2 to 2.4 cm. Comparison A in Benchmark v1 flips from "no difference shown" to Part B clearly ahead of defaults (32.3 [20.0, 45.8] cm). The earlier "mean masses far too high" explanation in the Benchmark v1 write-up was a large part of that row's gap.
- **With pushes, the effect is small.** In C6 the calibrated Part B rows moved by 0.1 to 0.6 cm, in both directions (CMA-ES rows slightly worse, editor rows slightly better); this is within the noise of the intervals, & the old & new intervals overlap almost entirely. In Benchmark v1 every calibrated Part B row got a little better (1.7 to 5.5 cm), but those are not paired-tested against the old run; the paired-with-defaults comparison B now shows Part B ahead only for 5 pushes with CMA-ES (5.6 [2.3, 8.9]) & not for the other three, so I would not read it as Part B reliably helping after pushing. The main Benchmark v1 conclusion (no row beats leaving the object alone, 24.8 cm) is unchanged.
- **Mass error:** the typical error is unchanged in C6 (14%) & drops from 206% to 88% in Benchmark v1; the worst tenth drops in both.

**Limits.** (1) The median is applied to friction too, so the change is not mass alone (friction medians differ from means by about 3% for the material table's spreads). (2) The C3 defaults are deliberately left at their mean (0.65 kg; its median would be 0.447 kg), so defaults vs Part B now compares a defaults row planned from the mean with a Part B row planned from the median; the defaults rows were not made fair in the other direction. (3) Old & new runs are the same seeds & draws, but no old-vs-new paired interval was computed; differences in the calibrated rows are read from the two runs' own tables. (4) C7's & C8's scripts, if rerun, now start Part B from the median; their published numbers are unchanged.

## C12: the planner & CMA-ES given the object's scanned shape (2026-12-21)

> **Corrected by Benchmark v2 (C15, end of this file):** "contact settings dominate" was mostly the friction cone. With one cone everywhere, unknown surface settings cost 1.5 to 3.4 cm on sliding objects; an uncorrected robot costs up to 17. "Every row lands about as far off as not pushing" holds for the average only: on the 7 sliding objects the scan-aware rows here land 8.9 cm (truth) & 9.6 cm (Part B + 5 pushes) off, against 24.6.

**Planning & calibrating in a world with the object's scanned shape does not clearly beat C10's box world.** The rules' test (box minus scan-aware, open-loop, interval excluding 0, for both Part B + 5 pushes & defaults + 5 pushes, CMA-ES) is not met: Part B + 5 pushes -0.3 cm [-6.4, 4.6]; defaults + 5 pushes 4.9 cm [-0.2, 9.6]. The shape does make CMA-ES's numbers much closer to the truth (mass 28% vs 40% off, center of mass 7.2 vs 28.5 mm, Part B + 5 pushes). It also helps the flat objects & the closed loop after calibration. It hurts the tall pitcher. Every row still lands about as far off as not pushing at all (24.8 cm). The contact settings that reality changed, not the shape, are what is left. The scan editor was not trained (master agent's decision: only if this test passed).

Rules: `docs/c12_rules.md` (the first commit dc7a2e5, the diagnostic 8245a11, the CMA-ES-only scope 4838f6f, all before their runs).

### Setup

- **Scan-aware world** (`payoff/scan_world.py`): the planner's world gets reality's posed scan (C10: convex hull, at most 128 vertices, several contact points per contact). The four estimated numbers are as before; the scan gives the height of the center of mass & the inertia. It keeps the **planner's** contact settings, so what still differs from reality is C10's changed contact (pusher friction 0.5 not 0.3, spinning friction, pyramidal cone) & the camera noise on test pushes. The scan-aware planner & CMA-ES are told reality's observed resting pose, in 3-D (approved by the master agent: in use a camera or splat sees it). C10's box rows use unchanged code.
- **Benchmark** (`payoff/bench_c12.py --cma-only`): C10's 14 objects, reality, 30 draws, seeds & streams; 18 rows = truth, defaults & Part B, each with no pushes, 2 pushes (CMA-ES, 104 worlds) & 5 (304 worlds), in the box world & scan-aware. No editor rows. Part B's starting mass & friction are C11's median: both kinds of row go through `real_objects.starting_estimate`, which calls `median.centred_on_median`; checked on the bowl, where both start at 385 g. After merging C11, 33 minutes on 7 processes on the M1 Pro.
- **Reproduced:** every episode of the 6 box truth & defaults rows is identical to C10's saved results (420 of 420 each). The box Part B rows equal C11's new numbers (38.1, 31.6, 28.4 cm).

### Diagnostic before the run: a simulator check, no learned model, nothing tuned

Truth row only, 14 objects x 5 draws. The realities: (a) the planner's own world (no mismatch); (b) the same shape with C10's contact; (c) C10's full reality, the same as (b) here because the camera only sees test pushes. On the first run the scan-aware planner failed (a), at 27.1 cm. Two bugs, fixed & stated in the rules. (1) It scored scans with the box's "back at resting height within 5 mm" test, so many plans looked lost. It now scores them as reality does. (2) It planned from the scan standing as scanned, but reality rests tilted by up to 5 degrees. It now plans from the observed pose. After the fixes (open-loop mean / median, cm):

| planner | (a) own world | (b) C10's contact | (c) C10's full reality |
|---|---|---|---|
| box (reality: a box of the table's size) | 5.1 / 1.2 | 12.3 / 7.2 | 12.3 / 7.2 |
| scan-aware (reality: the scan) | 5.5 / 1.4 | 24.0 / 9.4 | 24.0 / 9.4 |

The two (b) rows are different realities & cannot be compared with each other. What the check shows: in the scan reality, changing only the contact settings takes the truth planner from 5.5 to 24.0 cm (median 1.4 to 9.4). With no mismatch, the pitcher base (47 cm, tall, tips; the box planner also fails it in its own world) & a closed loop that counts a rolling screwdriver as lost at its first look are the only failures.

### Results, in the same scan reality (C10's)

| planned with | box world: open-loop mean, cm | scan-aware | box minus scan-aware, open-loop | closed-loop |
|---|---|---|---|---|
| truth | 26.8 | 28.9 | -2.1 [-9.0, 3.1] | 1.7 [-3.7, 6.3] |
| truth + 2 pushes, CMA-ES | 27.4 | 27.1 | 0.3 [-6.7, 5.9] | 1.9 [-4.0, 7.6] |
| truth + 5 pushes, CMA-ES | 28.2 | 25.3 | 2.8 [-1.1, 7.1] | **5.9 [1.9, 10.6]** |
| defaults | 70.5 | 75.5 | -5.0 [-15.0, 2.8] | **-12.0 [-21.3, -4.9]** |
| defaults + 2 pushes, CMA-ES | 34.2 | 31.9 | 2.4 [-3.3, 6.6] | 3.1 [-4.2, 8.4] |
| defaults + 5 pushes, CMA-ES | 34.0 | 29.1 | 4.9 [-0.2, 9.6] | **7.2 [2.9, 11.4]** |
| Part B | 38.1 | 40.4 | -2.3 [-10.2, 3.1] | **-5.3 [-11.1, -1.0]** |
| Part B + 2 pushes, CMA-ES | 31.6 | 29.7 | 2.0 [-2.2, 6.1] | 2.0 [-2.5, 6.9] |
| Part B + 5 pushes, CMA-ES | 28.4 | 28.7 | -0.3 [-6.4, 4.6] | 4.0 [-2.5, 9.5] |
| (not pushing at all) | 24.8 | 24.8 | | |

Positive = scan-aware lands closer. 95% bootstrap intervals over the 14 objects; bold excludes 0. Closed-loop means, box -> scan-aware: truth 28.5 -> 26.9, Part B + 5 pushes 30.5 -> 26.5, defaults + 5 pushes 34.7 -> 27.4. Medians are lower scan-aware in every calibrated row (open-loop Part B + 5 pushes 16.3 -> 12.6; defaults + 5 pushes 18.1 -> 13.1; truth 12.8 -> 10.3). Lost: within 5 points of each other in every calibrated row.

**Parameters** (median error, as handed to the planner): CMA-ES with the shape gets closer to the truth in every row. Part B + 5 pushes: mass 40% -> 28% (worst tenth 253% -> 93%), friction 34% -> 29%, center of mass 28.5 -> 7.2 mm. Truth + 5 pushes: mass 33% -> 17%, center of mass 30.2 -> 5.8 mm. Fitting a box to a scan's motion drifts the numbers away from the truth; fitting the scan mostly does not.

Among scan-aware rows (C10's comparisons): A. defaults vs Part B 35.1 [23.3, 47.1] (C10 box after C11: 32.3); B. after 2 pushes 2.2 [-2.3, 5.5], after 5 pushes 0.4 [-4.0, 4.7], so once you push, Part B adds nothing here either; D. truth vs truth + 5 pushes 3.6 [-0.2, 8.1] (calibration from the truth leans towards helping in the scan world; in C10's box world it was -1.3).

**Per object** (open-loop, cm, Part B + 5 pushes, CMA-ES, box -> scan-aware): mug 24.5 -> 11.2, spatula 19.3 -> 8.2, scissors 17.1 -> 9.8, plate 13.9 -> 10.0, bowl 13.3 -> 9.2, extra-large clamp 14.5 -> 9.8, foam brick 8.9 -> 8.2, large clamp 12.2 -> 12.2, wood block 47.8 -> 46.5, fork 26.3 -> 26.7, dice 27.8 -> 31.5, flat screwdriver 55.8 -> 67.2, Phillips screwdriver 75.4 -> 80.8, **pitcher base 41.1 -> 70.4**. Not branded (11 objects, no pitcher): defaults + 2 pushes 4.5 cm [1.7, 7.8] better scan-aware, the other calibrated rows 2.7 to 7.7 cm better on the mean (the run printed intervals only for the truth rows here: 3.0 [-3.0, 8.6] & 3.3 [-1.1, 8.4]). Branded (3 objects incl. the pitcher) goes the other way; too few to read.

### Verdict

- **Not a clear win.** By the rule fixed before the run, scan-aware + CMA-ES does not clearly beat box + CMA-ES. So the scan editor is not trained yet.
- **The shape helps where the object slides.** Flat & low objects (mug, spatula, scissors, plate, bowl, clamps) land 2 to 13 cm closer after calibration, & the calibrated numbers are much nearer the truth. After 5 pushes the closed loop gains 6 to 7 cm (intervals exclude 0).
- **It hurts where the object tips or rolls.** The pitcher base (tall) is planned as if it slides upright & lands 30 cm worse. The screwdrivers & dice gain nothing. With no pushes (truth, defaults, Part B) the scan-aware closed loop is worse, mostly from more lost objects (tilted past C10's 30 degrees).
- **Contact settings dominate.** In the scan reality the truth planner goes from 5.5 cm (no mismatch) to 24 to 29 cm with only C10's contact changes, & no row beats leaving the object where it is (24.8 cm). The shape removes little of that; calibrating four numbers cannot absorb a different contact model.

### Limits

- 14 objects; intervals over objects are wide, & 3 to 4 objects (pitcher, screwdrivers, dice, wood block) carry most of the mean.
- Both realities & worlds are MuJoCo; the contact mismatch is chosen by us (C10), not measured.
- The scan-aware planner is told the full 3-D resting pose; the box planner only x, y & angle (C10). That is part of what "scan-aware" means here.
- Seen before the run: the diagnostic (stated in the rules), a timing run on 2 objects before the fixes, & a one-push sanity check on 4 objects.

Reproduce (data under `data/`, not committed; needs Benchmark v1's meshes & Part B files in `data/bench_v1/`):

```
uv run python -m payoff.c12_diagnostic --processes 4     # the simulator check, ~3 min
uv run python -m payoff.bench_c12 --cma-only             # 420 episodes x 18 rows, ~33 min on 7 processes
```

## C13: how large is the real contact gap? MuJoCo against real pushes from MIT Push (2026-12-21)

**On the only real pushes we could get, MuJoCo with its defaults already predicts where the object ends about as well as anything we fit, & fitting contact settings buys nothing.** Every simulated condition misses the real final position by about 1.5 to 1.9 mm (15 to 19% of the 1 cm push); repeats of the very same push scatter by 0.64 mm (6.4%). The gap left after fitting friction & center of mass, beyond that scatter, is about 10.6% of push travel. C10's invented contact change, measured the same way on the same pushes, is 7.4%: similar in size by the rule fixed before the run (ratio 1.4). Fitting 7 contact numbers on top changes nothing on held-out pushes (+0.01 mm [-0.10, 0.11]). The dataset's own measured friction is the best condition. One object on one surface, 1 cm pushes: read it as one data point.

Rules: `docs/c13_rules.md` (commit 32597cd, before anything was scored).

### The datasets

| | Omnipush (arXiv 1910.00618) | MIT Push (arXiv 1604.04038) |
|---|---|---|
| Download | **None.** Push data lost in a 2021 hack (the page says so); `ftp://omnipush.mit.edu` times out; surviving Dropbox pieces refuse | Page's Dropbox links fail, but single-file links still serve from `dl.dropboxusercontent.com/s/...`; folder links (4 surfaces' full grids, repeated pushes, friction maps) do not |
| Size | n/a (was 250 objects x 250 pushes) | `rect1_json.zip` 639 MB (3.8 GB unzipped, 35,130 JSON files) + meshes 78 kB + list of 19 flagged files |
| Licence | CC BY 4.0 | None stated (page, paper, code repos); nothing forbids research use; not redistributed |
| Format | bag / hdf5 / json (paper) | one JSON per push: `tip_pose`, `object_pose` [t, x, y, angle] & `ft_wrench` [t, fx, fy, tz], about 250 Hz, unsynchronised |
| What we have | nothing | **rect1** (steel, 90 x 90 x 13 mm, 837 g) on **plywood**: 1 cm pushes at 20 mm/s, 341 push types (11 contact points x 31 angles on one side), 100 repeats each |
| Measured friction | ABS "around 0.15" | plywood 0.28 new, 0.24 after wear; pusher-object 0.25 |

Loader: `physest/datasets/mitpush.py`. This partly unblocks A12 (`docs/answer_keys.md` lists every MIT Push link as dead): the validation set & meshes download, the main grids do not.

### Setup

`envs/planar_replay.py`: MuJoCo (defaults: 2 ms, Euler, pyramidal cone), a free 90 x 90 x 13 mm box of 837 g on a plane, & a kinematic 9.5 mm pusher replaying the robot's recorded path. `payoff/bench_c13.py`: 20 folds, each with 5 training & 30 held-out pushes of different push types, drawn by seed 0 (600 held-out pushes). (b) & (c) are CMA-ES from MuJoCo's defaults, 600 worlds per fold each (each world replays the 5 training pushes; 608 & 605 used: CMA-ES finishes its last generation, so (b) got 8 more than the rules' "600"). Ranges are in the rules. One run, 2.8 min on 7 processes; no crash fixes. No held-out prediction blew up; some calibration worlds did, & were scored at the 5 cm cap as the rules say.

### Results (600 held-out pushes, final pose when the pusher stops)

| condition | position, mm: median | mean | % of push travel: median | mean | angle, deg: median | mean |
|---|---|---|---|---|---|---|
| (a) MuJoCo defaults, true mass | 1.70 | 1.75 | 16.9 | 17.4 | 1.36 | 1.62 |
| (b) CMA-ES: both frictions & center of mass | 1.71 | 1.91 | 17.0 | 19.0 | 1.09 | 1.73 |
| (c) as (b) + softness, torsional & rolling friction | 1.68 | 1.91 | 16.6 | 19.1 | 1.32 | 1.86 |
| (d) dataset's measured friction, nothing fitted | **1.49** | **1.65** | **14.8** | **16.4** | **0.83** | **1.33** |
| reference: the object does not move | 5.04 | 4.74 | 50.0 | 47.1 | 3.14 | 3.05 |
| reference: repeat floor (mean of 20 other repeats) | 0.64 | 0.76 | 6.4 | 7.6 | 0.49 | 0.71 |
| reference: C10's invented contact change (sim vs sim) | 0.74 | 0.74 | 7.4 | 7.4 | 0.73 | 1.01 |

The real object moved a median 5.0 mm & 3.1 degrees per 10 mm push.

Paired differences of per-fold means, 95% bootstrap over the 20 folds (seed 0, 4,000):

| first minus second | position, mm | angle, deg |
|---|---|---|
| (b) fit minus (a) defaults | **+0.15 [0.01, 0.33]** (fit worse) | +0.11 [-0.05, 0.29] |
| (c) fit + contact minus (b) fit | +0.01 [-0.10, 0.11] | **+0.13 [0.01, 0.25]** (worse) |
| (d) measured minus (a) defaults | **-0.10 [-0.16, -0.05]** (measured better) | **-0.28 [-0.36, -0.20]** |
| (b) fit minus (d) measured | **+0.26 [0.13, 0.44]** (fit worse) | **+0.40 [0.23, 0.57]** |

Fitted numbers, median over folds [range]: (b) table friction 0.36 [0.06, 1.5], pusher friction 0.14 [0.05, 1.5], center of mass (-7.4, -13.5) mm [each spans most of +-40 mm]; (c) table friction 0.52, pusher 0.21, solref (0.028 s, 0.82), solimp dmin 0.79 dmax 0.86 width 1.4 mm, torsional 0.0002 m, rolling 0.0001 m, each spread over most of its range. The truth for the center of mass is (0, 0) (uniform steel).

### Verdict

- **(i) The real contact gap is similar in size to C10's invented one, & small in absolute terms.** After fitting friction & center of mass, MuJoCo misses by 10.6% of push travel beyond the repeat scatter (17.0% - 6.4%); C10's invented change shifts the same pushes by 7.4%. Ratio 1.4: "similar" by the rule. In mm both are under 1.1 mm on a 10 mm push. So C10's contact change was not an exaggeration of the real gap here; it was about its size. Why it hurt C10 so much (24 to 29 cm) is the long, force-driven, open-loop pushes there, where small per-push differences grow; these 1 cm position-controlled pushes cannot show that.
- **(ii) Fitting contact parameters is not needed on this data.** (c) does not beat (b) (+0.01 mm, interval [-0.10, 0.11]) & is slightly worse in angle. Its training fit is a little better (rms mismatch 1.13 vs 1.20 mm, position & weighted angle), so the extra 7 numbers fit noise, not a missing effect.
- **Fitting itself hurts here.** With 5 short pushes, CMA-ES's friction & center-of-mass numbers wander across their ranges (the center of mass by up to 40 mm on a uniform plate) & predict held-out pushes worse than the defaults (+0.15 mm) & the dataset's measured friction (+0.26 mm). In slow position-controlled pushes, contact geometry decides most of the motion & friction barely shows, so 5 pushes of 1 cm do not pin it. The measured friction (0.24 & 0.25) is the best condition, by 0.10 mm & 0.28 degrees over defaults.
- **For the project:** calibrating contact settings is not justified by this evidence; a measured or well-guessed friction beats calibrating from a few tiny pushes. Whether that holds for longer, faster pushes & other objects & surfaces needs the rest of MIT Push (behind dead folder links) or another dataset.

### Limits

- **One object (rect1) on one surface (plywood), 1 cm quasi-static pushes.** The folds share both, so the intervals describe which pushes were drawn, not which objects. The task's "up to 20 objects" could not be met.
- Pushes this short move the object only 5 mm; position-controlled & slow, they are far from C10's force-driven pushes, so the comparison with C10 is in one shared metric on these pushes, not on C10's task.
- Plywood wears (0.28 -> 0.24); when these pushes were recorded is not stated.
- The simulator's box ignores the dataset's tracking markers & the washer on top (the paper's reset mechanism); whether the paper's 837 g includes them is not stated.
- Seen before the run: a sanity check on 6 side 1 to 3 pushes (not in the subset) & a timing run calibrating fold 0's training pushes.

Reproduce (downloads in `data/c13/mitpush_raw/`, not committed; URLs in `physest/datasets/mitpush.py`):

```
uv run python -m payoff.bench_c13 --processes 7     # ~3 min on the M1 Pro
```

## A12: Part A's editor on real pushes (MIT Push, rect1 on plywood) (2026-12-21)

**On real pushes the editor does no better than CMA-ES & worse than not fitting at all.** Trained in C13's replay scene & calibrating from MuJoCo's defaults with 6 simulated worlds, it predicts held-out pushes about as well as CMA-ES with 600 (-0.10 mm [-0.24, +0.01], not shown different) & its numbers wander less (center of mass a median 17 mm from the plate's center against 26 mm; frictions never above 0.8). But both lose to the dataset's measured friction (+0.26 mm) & to simply taking the middle of the search ranges (+0.25 mm, editor minus middle). Started from the measured friction, the editor makes it worse (+0.26 mm). Five 1 cm pushes do not hold enough about friction & center of mass to beat a sensible default, & whatever is fitted soaks up the contact gap instead. One object on one surface: one real data point.

Rules: `docs/a12_rules.md` (commit 26cf31e, before any training or scoring). Code: `payoff/a12_editor.py` (the editor in C13's scene), `payoff/bench_a12.py` (steps & scoring).

### Setup

- **C13's, unchanged:** data, the 20 folds (5 training & 30 held-out pushes each, 600 held-out), simulator, four numbers & ranges, loss & metric; conditions (a) to (d) rerun in the same run.
- **The editor:** `editor/model.py`, unchanged code, for this scene: 5 pushes x 10 frames, object x, y & angle in, pusher x, y as the action, outputs C13's four numbers (both frictions on a log scale, center of mass). A17's force-driven editor cannot be used in this position-controlled scene, so this is a new one with the same recipe: 200,000 simulated pairs (truth drawn evenly over CMA-ES's search box; first guess defaults a fifth, close a third, otherwise random), each with 5 **recorded pusher paths** of random side-0 push types (commands only; no real outcome is ever used in training), camera noise up to 0.5 mm & 0.5 degrees, 30 epochs, one seed. Generation 50.5 min on 22 processes (shared with another job), training 13.4 min on the RTX 5060 Ti. Simulated validation error after training, % of each range: table friction 9.1, pusher friction 11.4, center of mass 3.3 & 5.7.
- **New rows:** (e) the editor from MuJoCo's defaults (as CMA-ES starts), 5 rounds of self-correction keeping the round that fits the training pushes best, 6 worlds; (e1) its first round only; (f) the editor from the measured friction; (g) both frictions at the middle of the log range (0.274) & the center of mass at the center, nothing fitted: about what an editor that learned nothing from the pushes would answer, & it happens to lie near the measured friction.

```
uv run python -m payoff.bench_a12 generate   # ~15 to 50 min on 22 processes
uv run python -m payoff.bench_a12 train      # ~13 min on the RTX 5060 Ti
uv run python -m payoff.bench_a12 score      # ~5 min on 20 processes
```

### Results (600 held-out pushes, final pose when the pusher stops)

| condition | position, mm: median | mean | % of push travel: median | mean | angle, deg: median | mean |
|---|---|---|---|---|---|---|
| (a) MuJoCo defaults, true mass | 1.70 | 1.75 | 16.9 | 17.4 | 1.36 | 1.62 |
| (b) CMA-ES: frictions & center of mass (608 worlds) | 1.78 | 2.02 | 17.7 | 20.1 | 1.19 | 1.80 |
| (c) as (b) + contact settings (605 worlds) | 1.74 | 1.91 | 17.3 | 19.0 | 1.30 | 1.88 |
| (d) dataset's measured friction, nothing fitted | **1.49** | **1.65** | **14.8** | **16.4** | 0.83 | **1.33** |
| (e) editor from defaults (6 worlds) | 1.73 | 1.91 | 17.2 | 19.0 | 1.00 | 1.75 |
| (e1) its first round only (1 world) | 1.71 | 1.91 | 17.1 | 19.0 | 0.97 | 1.72 |
| (f) editor from measured friction (6 worlds) | 1.68 | 1.91 | 16.7 | 19.0 | 0.98 | 1.73 |
| (g) middle of the search ranges, nothing fitted | 1.51 | 1.66 | 15.0 | 16.5 | **0.82** | **1.33** |
| reference: the object does not move | 5.04 | 4.74 | 50.0 | 47.1 | 3.14 | 3.05 |
| reference: repeat floor | 0.64 | 0.76 | 6.4 | 7.6 | 0.49 | 0.71 |
| reference: C10's invented contact change (sim vs sim) | 0.74 | 0.74 | 7.4 | 7.4 | 0.73 | 1.01 |

Paired differences of per-fold means, 95% bootstrap over the 20 folds (seed 0, 4,000):

| first minus second | position, mm | angle, deg |
|---|---|---|
| (e) editor minus (b) CMA-ES | -0.10 [-0.24, +0.01] | -0.05 [-0.25, +0.23] |
| (e) editor minus (a) defaults | +0.16 [-0.01, +0.36] | +0.13 [-0.08, +0.41] |
| (e) editor minus (d) measured | **+0.26 [+0.09, +0.47]** (editor worse) | **+0.42 [+0.19, +0.71]** |
| (e) editor minus (g) middle | **+0.25 [+0.08, +0.46]** (editor worse) | **+0.42 [+0.20, +0.72]** |
| (f) editor from measured minus (d) measured | **+0.26 [+0.08, +0.46]** (worse) | **+0.40 [+0.17, +0.70]** |
| (f) editor from measured minus (b) CMA-ES | -0.11 [-0.26, +0.01] | -0.07 [-0.28, +0.20] |

The numbers found (truth for the center of mass: the center, uniform steel; measured friction 0.24 table & 0.25 pusher):

| median over folds [min, max] | table friction | pusher friction | center of mass from center, mm | folds within 10 mm |
|---|---|---|---|---|
| (b) CMA-ES | 0.359 [0.058, 1.5] | 0.21 [0.053, 1.5] | 25.8 [7.7, 55] | 2 of 20 |
| (e) editor from defaults | 0.269 [0.054, 0.794] | 0.147 [0.05, 0.429] | 17.1 [0.6, 42.2] | 4 of 20 |
| (e1) its first round | 0.291 [0.054, 0.794] | 0.127 [0.05, 0.379] | 17.9 [1.4, 44.5] | 4 of 20 |
| (f) editor from measured | 0.277 [0.05, 0.799] | 0.138 [0.05, 0.408] | 19.1 [1.3, 42.4] | 5 of 20 |

### Verdict (rules fixed before the run)

- **(i) Editor against CMA-ES: not shown different** (-0.10 mm, interval [-0.24, +0.01] just includes 0), with 6 worlds instead of 608.
- **(ii) Did it read the pushes? Not usefully:** the editor is *worse* than the middle of its ranges (+0.25 mm [0.08, 0.46]). The pushes moved its answer away from a good default, not toward the truth.
- **(iii) Plausible numbers: not "more plausible" by the rule** (4 folds within 10 mm against 2; the rule needed 5 more). Its numbers do wander less: center of mass a median 17 mm off against 26 mm, & no friction above 0.8 where CMA-ES hit the 1.5 bound. Still, 17 mm off-center on a uniform plate is far from right.
- **(iv) Against the measured friction:** the editor does not improve a good measured start; it makes it worse (+0.26 mm [0.08, 0.46]).

### What this shows

- **Here, fitting anything from 5 short pushes hurts, whichever calibrator does it.** The two "nothing fitted" rows with sensible frictions, (d) & (g), are the best & equal (1.49 & 1.51 mm). Every fitted row, CMA-ES or editor, lands between 1.68 & 1.78 mm. C13's reading holds for the editor too: in slow position-controlled pushes of 1 cm, friction & center of mass barely show, so the fit chases the contact gap & the noise.
- **The editor is a cheaper, calmer CMA-ES, not a better one, on real data.** It matches CMA-ES with 1% of the simulations & keeps its numbers in a narrower band, the learned-prior effect A12 hoped for, but that is not enough to beat a good default.
- **Self-correction adds nothing here:** the first round alone (e1, 1 world) is as good as 5 rounds (e).
- **The editor fits the training pushes less closely than CMA-ES** (median loss 1.9e-6 against 1.3e-6 m^2) yet predicts held-out pushes no worse: CMA-ES's closer fit is partly overfitting, as C13 found.

### Reproducing C13 & crash fixes

- (a), (d) & all three reference rows repeat C13 exactly, so the folds are C13's. **CMA-ES's rows do not**: (b) 1.78 / 2.02 mm here against C13's 1.71 / 1.91, (c) 1.74 / 1.91 against 1.68 / 1.91. Same seeds & code; this machine is Windows, C13's a Mac, & MuJoCo's last bits differ, which CMA-ES's search amplifies. So C13's "(b) is worse than defaults by 0.15 mm" is itself about the size of the platform difference. The editor's comparison uses this run's (b); against C13's (b) mean (1.91 mm) the editor ties (1.91).
- The authors' flagged-push list has 11 entries, not the 19 C13's write-up says; since C13's folds are reproduced exactly, C13 used the same 11.
- **Crash fix (`8e94faf`):** the first pair generation stopped on MuJoCo's "Could not allocate memory" inside one worker, while another job was using the machine. A MuJoCo engine error in a replay now counts as blown up (pairs redrawn, scored as no motion). The rerun redrew 0 pairs & no scored prediction blew up, so the fix changed nothing in the data.
- (g) predicts no motion for 9 of 600 held-out pushes (steep pushes at 1.1 to 1.5 rad that the simulated pusher slides past at friction 0.274). These are real predictions, not blow-ups.

### Limits

- One object (rect1) on one surface (plywood), 1 cm quasi-static position-controlled pushes; the folds share both, so intervals describe the choice of pushes. The rest of MIT Push (other objects & surfaces, longer pushes) is behind dead folder links.
- A new editor for a position-controlled pusher, so this tests the method, not A17's checkpoint. One seed.
- The training ranges are CMA-ES's search box, so (g) is what an editor that ignored the pushes would say on average; it beats the editor partly because the box's middle happens to sit near the measured friction. With a box centered elsewhere (g) would do worse, but the editor's answers would also move.

### What this suggests next

1. **For pushes like these, use a good friction guess & don't calibrate**: Part B's friction (or a measured one) beats fitting from a few short pushes. Calibration needs pushes that make friction & center of mass show: longer, faster or off-center pushes (A8, active probing).
2. **Test where calibration should pay:** force-driven or longer pushes on real data. MIT Push's 5 cm pushes & other surfaces would do, if its authors restore the folder links (`docs/answer_keys.md` question 1).

## A8: choosing the calibration pushes (active probing) on MIT Push's real pushes (2026-12-21)

> **Correction from review (2026-12-21).** The particle mean gets credit for its prior: with NO pushes it already sits 1.5 mm from the center (rect1's true center of mass), so it would pass "within 10 mm" in 20 of 20 folds, & it scores 1.49 / 1.63 mm (median / mean) against 1.55 / 1.68 after five random pushes. So "18 against 10 folds" & "steadiest calibrator" below do not show that it learned from the pushes. The held-out gains of CMA-ES & the editor are not affected; A20's CMA-ES rows are the better evidence that chosen pushes find the center of mass.

**Choosing the 5 pushes helps both calibrators a lot, enough to close most of the gap to not calibrating, but not to beat it.** With pushes chosen to tell plausible numbers apart, CMA-ES's held-out error drops by 0.28 mm & the editor's by 0.24 mm against C13's random pushes (both intervals exclude 0). The editor on chosen pushes now ties the measured friction & the middle of the ranges (+0.02 mm [-0.03, +0.08] & +0.01 [-0.03, +0.07]), where on random pushes it lost by 0.26 & 0.25 mm. Center-of-mass estimates get much more plausible (particle estimate within 10 mm of the true center in 18 of 20 folds, against 10 with random pushes). But no calibrated row beats a good friction guess, & the friction the chosen pushes lead to is far from the measured one (CMA-ES: table friction about 1.0 against a measured 0.24).

Rules: `docs/a8_rules.md` (commit 84e2392, before anything was scored). Code: `payoff/bench_a8.py`. Builds on A12 (`payoff/a12_editor.py`, its checkpoint unchanged).

### Setup

- **Fixed from C13 & A12:** the 20 folds & their 600 held-out pushes, the simulator & four numbers, CMA-ES (600 worlds from MuJoCo's defaults), A12's editor (6 worlds). Only which 5 pushes calibrate changes. A push type held out in a fold is never a candidate (311 candidates per fold).
- **Particles:** 256 sets of the four numbers drawn evenly over the search box, each simulated on all 341 push types' commanded paths (2.5 min, none blew up).
- **Choosing:** a set of pushes scores by how spread out the belief over the particles stays (particle j stays believed in proportion to exp(-D / (2 sigma^2)), D = C13's loss between simulations, sigma = 1.5 mm). **(O) offline:** greedily the 5 pushes lowering that spread most, from commands only. **(S) as it goes:** the same, but the belief is updated with each real recording before choosing the next push. **(R) random:** C13's own training pushes.
- **Calibrators** on each set: CMA-ES, the editor, & the **particle mean** (the belief-weighted mean of the 256 particles after the 5 real recordings; no search).
- A check before the run on a simulated block (no real outcome read): the spread left after 5 pushes was 0.34 with none, 0.21 with 5 random & 0.13 with 5 chosen offline.

```
uv run python -m payoff.bench_a8 particles   # 2.5 min on 20 processes
uv run python -m payoff.bench_a8 score       # 5.5 min on 20 processes
```

### Results (600 held-out pushes, final pose when the pusher stops)

| row | position, mm: median | mean | angle, deg: median | mean |
|---|---|---|---|---|
| CMA-ES (608 worlds), random (C13's) | 1.78 | 2.02 | 1.19 | 1.80 |
| CMA-ES, chosen offline | 1.61 | 1.73 | 1.22 | 1.54 |
| CMA-ES, chosen as it goes | 1.69 | 1.75 | 1.32 | 1.65 |
| editor (6 worlds), random (C13's) | 1.73 | 1.91 | 1.00 | 1.75 |
| editor, chosen offline | 1.60 | 1.67 | 1.07 | 1.49 |
| editor, chosen as it goes | 1.66 | 1.74 | 1.24 | 1.56 |
| particle mean, random (C13's) | 1.55 | 1.68 | 0.91 | 1.57 |
| particle mean, chosen offline | 1.56 | 1.67 | 0.90 | 1.38 |
| particle mean, chosen as it goes | 1.64 | 1.72 | 1.04 | 1.46 |
| (a) MuJoCo defaults, nothing fitted | 1.70 | 1.75 | 1.36 | 1.62 |
| (d) measured friction, nothing fitted | **1.49** | **1.65** | 0.83 | **1.33** |
| (g) middle of the ranges, nothing fitted | 1.51 | 1.66 | **0.82** | **1.33** |

The random-push CMA-ES & editor rows repeat A12's exactly (same machine).

Paired differences of per-fold means, 95% bootstrap over the 20 folds (seed 0, 4,000):

| first minus second | position, mm | angle, deg |
|---|---|---|
| CMA-ES: offline minus random | **-0.28 [-0.53, -0.09]** | **-0.26 [-0.44, -0.08]** |
| CMA-ES: as it goes minus random | **-0.27 [-0.50, -0.07]** | -0.16 [-0.35, +0.03] |
| editor: offline minus random | **-0.24 [-0.43, -0.07]** | **-0.26 [-0.53, -0.04]** |
| editor: as it goes minus random | **-0.17 [-0.37, -0.01]** | -0.19 [-0.49, +0.05] |
| particle mean: offline minus random | -0.01 [-0.06, +0.05] | **-0.19 [-0.35, -0.05]** |
| particle mean: as it goes minus random | +0.04 [-0.01, +0.10] | -0.11 [-0.30, +0.05] |
| CMA-ES offline minus (d) measured | +0.08 [+0.02, +0.15] | +0.21 [+0.13, +0.29] |
| CMA-ES as it goes minus (d) | +0.10 [+0.03, +0.18] | +0.31 [+0.22, +0.40] |
| editor offline minus (d) | +0.02 [-0.03, +0.08] | +0.16 [+0.09, +0.22] |
| editor as it goes minus (d) | +0.09 [+0.02, +0.16] | +0.22 [+0.13, +0.32] |
| particle offline minus (d) | +0.02 [-0.01, +0.06] | +0.05 [+0.00, +0.09] |
| particle as it goes minus (d) | +0.08 [+0.02, +0.13] | +0.13 [+0.06, +0.20] |
| CMA-ES offline minus (g) middle | +0.07 [+0.01, +0.14] | +0.22 [+0.14, +0.29] |
| CMA-ES as it goes minus (g) | +0.09 [+0.02, +0.16] | +0.32 [+0.23, +0.40] |
| editor offline minus (g) | +0.01 [-0.03, +0.07] | +0.16 [+0.10, +0.23] |
| editor as it goes minus (g) | +0.08 [+0.01, +0.15] | +0.23 [+0.14, +0.32] |
| particle offline minus (g) | +0.01 [-0.02, +0.05] | +0.05 [+0.01, +0.10] |
| particle as it goes minus (g) | +0.06 [+0.01, +0.12] | +0.14 [+0.06, +0.21] |

The numbers found (truth for the center of mass: the center; measured friction 0.24 table & 0.25 pusher):

| median over folds [min, max] | table friction | pusher friction | center of mass from center, mm | folds within 10 mm |
|---|---|---|---|---|
| CMA-ES, random | 0.359 [0.058, 1.5] | 0.21 [0.053, 1.5] | 25.8 [7.7, 55] | 2 of 20 |
| CMA-ES, offline | 0.992 [0.832, 1.5] | 0.535 [0.050, 1.5] | 17.0 [1.2, 41] | 2 of 20 |
| CMA-ES, as it goes | 1.09 [0.829, 1.5] | 0.231 [0.050, 1.5] | 15.7 [7.6, 42.7] | 8 of 20 |
| editor, random | 0.269 [0.054, 0.794] | 0.147 [0.05, 0.429] | 17.1 [0.6, 42.2] | 4 of 20 |
| editor, offline | 0.609 [0.136, 1.29] | 0.186 [0.087, 0.745] | 10.8 [4.3, 31.8] | 8 of 20 |
| editor, as it goes | 1.07 [0.466, 1.18] | 0.205 [0.067, 1.08] | 11.8 [4.1, 33.6] | 7 of 20 |
| particle mean, random | 0.318 [0.215, 0.639] | 0.255 [0.174, 0.362] | 9.5 [2.6, 28.2] | 10 of 20 |
| particle mean, offline | 0.481 [0.381, 0.605] | 0.281 [0.261, 0.364] | 4.7 [2.7, 13.4] | 18 of 20 |
| particle mean, as it goes | 0.819 [0.506, 0.989] | 0.216 [0.147, 0.329] | 9.4 [1.1, 15.5] | 10 of 20 |

**Which pushes were chosen** (contact point s along the side, 0 to 1; angle t, rad; counts over 20 folds x 5). Offline: s=0.3 t=+0.4 (19), s=1.0 t=+0.1 (18), s=0.4 t=0 (17), s=0.6 t=0 (16), s=0.7 t=0 (15). As it goes: s=0.4 t=0 (17), s=0.6 t=0 (16), s=0.0 t=+0.1 (16), s=0.6 t=+0.3 (15), s=0.6 t=+0.2 (13). Mostly near-straight pushes spread along the side & at the corners, not the steep pushes we expected.

### Verdict (rules fixed before the run)

- **(i) Does choosing help? Yes for CMA-ES & the editor, both ways of choosing** (all four intervals exclude 0; -0.17 to -0.28 mm). For the particle mean, not shown in position (it was already the best calibrator on random pushes), though offline choice helps its angle (-0.19 degrees).
- **(ii) Does calibration then earn its place? No, even with chosen pushes, on this data.** No calibrated row beats both (d) & (g) in position; the best (editor offline, particle offline) tie them (+0.01 to +0.02 mm, intervals including 0), & all are worse in angle.
- **(iii) Plausible numbers: chosen pushes pin the center of mass for the particle mean (18 against 10 folds within 10 mm) & CMA-ES as it goes (8 against 2).** The editor gains 4 folds offline (8 against 4), one short of the rule.

### What this shows

- **Which pushes you make matters as much as how you calibrate.** Choosing the pushes cut CMA-ES's & the editor's held-out error by 0.2 to 0.3 mm, more than any difference between calibrators found in C13 or A12, & turned the editor's 0.26 mm loss to the measured friction into a tie.
- **Chosen pushes pin the center of mass, not the table friction.** The center of mass comes out much closer to the truth, but the table friction rises to about 0.5 to 1.1 against a measured 0.24. Straight-on pushes along the side tell where the block turns, which the center of mass decides, while in these slow pushes the table friction mostly trades off with the simulator's contact gap. A good friction guess plus a center of mass from chosen pushes is the natural next combination.
- **The particle mean is the steadiest calibrator here**, with no search (256 precomputed simulations per push type): best on random pushes & tied with the best on chosen ones, with the most plausible numbers. The editor on chosen pushes matches it in position with 6 worlds.
- **Choosing as it goes is not better than choosing offline** here; reading the real recordings before the next choice led to a higher, less plausible table friction. A real-to-simulation gap makes the belief update overconfident (sigma = 1.5 mm is a guess).

### Limits

- One object (rect1), one surface (plywood), 1 cm quasi-static pushes; the folds share both. Only push types MIT Push recorded could be chosen; a robot could also choose longer or faster pushes.
- The selection's settings (sigma, 256 particles, greedy choice) were fixed guesses, not tuned; offline choices are nearly the same in every fold, so the 20 folds are not 20 independent designs.
- Six chosen-push rows were compared with (d) & (g); none passed, so multiple comparisons do not change the verdict.

### What this suggests next

1. **Combine a friction guess with chosen pushes:** fix the friction at Part B's (or a measured) value & calibrate only the center of mass from chosen pushes. That is where the chosen pushes carried information.
2. **Choose pushes in A19 & the robot plan:** whatever calibrates on the real arm, choose its pushes with this rule rather than at random.
3. Real pushes that are longer or force-driven remain untested (MIT Push's other data is behind dead links).

## A20: a friction guess, & only the center of mass calibrated from chosen pushes (MIT Push) (2026-12-21)

**With friction fixed at a guess, calibrating the center of mass from chosen pushes now ties the guess alone & finds a plausible center of mass, but still does not beat it.** The best row (measured friction, editor, chosen pushes) misses held-out pushes by a median 1.46 mm against 1.49 for the measured friction alone (paired -0.02 mm [-0.07, +0.02], not shown different), & every calibrated row is a little worse in angle. Chosen pushes put CMA-ES's center of mass within 10 mm of the truth in 15 to 17 of 20 folds (median about 5 mm), against 3 to 4 with random pushes. **The comparison favors not calibrating here, though: rect1 is uniform steel, so "center of mass at the center", which the no-fit rows assume, is exactly the truth.** Calibration could at best match it on this block.

Rules: `docs/a20_rules.md` (commit 44d336f, before anything was scored). Code: `payoff/bench_a20.py` (reuses A8's choosing & A12's editor, unchanged).

### Setup

- **Fixed from C13, A12 & A8:** the 20 folds & their 600 held-out pushes, simulator & metric, A12's editor, A8's offline choice (sigma 1.5 mm, held-out types never candidates), (R) = C13's random training pushes.
- **Friction guesses:** measured (table 0.24, pusher 0.25, the dataset's own) & middle (both 0.274, no knowledge of the block). Friction stays at the guess; only the center of mass is calibrated.
- **Calibrators:** CMA-ES on the two numbers (600 worlds); A12's editor (keeps its predicted center of mass, friction put back to the guess each round; 6 worlds); particle mean (256 centers of mass with friction at the guess, simulated on all 341 push types, 2.0 min).
- **(O)** 5 pushes chosen offline by A8's rule with these center-of-mass particles.

```
uv run python -m payoff.bench_a20 particles   # 2.0 min on 20 processes
uv run python -m payoff.bench_a20 score       # 5.4 min on 20 processes
```

### Results (600 held-out pushes)

| row | position, mm: median | mean | angle, deg: median | mean |
|---|---|---|---|---|
| measured friction, CMA-ES, random | 1.65 | 1.85 | 1.01 | 1.77 |
| measured friction, CMA-ES, chosen | 1.55 | 1.70 | 0.80 | 1.37 |
| measured friction, editor, random | 1.62 | 1.78 | 0.96 | 1.78 |
| measured friction, editor, chosen | **1.46** | **1.63** | 0.90 | 1.50 |
| measured friction, particle, random | 1.54 | 1.66 | 0.95 | 1.59 |
| measured friction, particle, chosen | 1.52 | 1.64 | 0.87 | 1.47 |
| middle friction, CMA-ES, random | 1.62 | 1.84 | 0.99 | 1.73 |
| middle friction, CMA-ES, chosen | 1.53 | 1.66 | 0.85 | 1.38 |
| middle friction, editor, random | 1.63 | 1.79 | 1.02 | 1.78 |
| middle friction, editor, chosen | 1.50 | 1.65 | 0.88 | 1.43 |
| middle friction, particle, random | 1.54 | 1.66 | 0.94 | 1.59 |
| middle friction, particle, chosen | 1.53 | 1.66 | 0.89 | 1.49 |
| (d) measured friction, nothing fitted | 1.49 | 1.65 | 0.83 | **1.33** |
| (g) middle of the ranges, nothing fitted | 1.51 | 1.66 | **0.82** | **1.33** |
| (a) MuJoCo defaults | 1.70 | 1.75 | 1.36 | 1.62 |

Paired differences of per-fold means, 95% bootstrap over the 20 folds (seed 0, 4,000):

| first minus second | position, mm | angle, deg |
|---|---|---|
| measured, CMA-ES random minus (d) | +0.20 [+0.08, +0.34] | +0.44 [+0.23, +0.67] |
| measured, CMA-ES chosen minus (d) | +0.05 [+0.01, +0.10] | +0.04 [-0.02, +0.11] |
| measured, editor random minus (d) | +0.14 [+0.01, +0.32] | +0.45 [+0.22, +0.75] |
| measured, editor chosen minus (d) | -0.02 [-0.07, +0.02] | +0.17 [+0.09, +0.25] |
| measured, particle random minus (d) | +0.01 [-0.03, +0.05] | +0.25 [+0.12, +0.42] |
| measured, particle chosen minus (d) | -0.01 [-0.05, +0.04] | +0.13 [+0.05, +0.22] |
| middle, CMA-ES random minus (g) | +0.18 [+0.05, +0.32] | +0.40 [+0.19, +0.64] |
| middle, CMA-ES chosen minus (g) | +0.00 [-0.02, +0.02] | +0.05 [+0.01, +0.11] |
| middle, editor random minus (g) | +0.13 [+0.00, +0.30] | +0.46 [+0.22, +0.76] |
| middle, editor chosen minus (g) | -0.01 [-0.04, +0.02] | +0.10 [+0.04, +0.18] |
| middle, particle random minus (g) | -0.00 [-0.04, +0.03] | +0.26 [+0.12, +0.44] |
| middle, particle chosen minus (g) | -0.00 [-0.03, +0.03] | +0.16 [+0.08, +0.24] |
| measured, CMA-ES: chosen minus random | -0.15 [-0.31, +0.00] | **-0.40 [-0.64, -0.20]** |
| measured, editor: chosen minus random | **-0.16 [-0.33, -0.03]** | **-0.28 [-0.57, -0.06]** |
| measured, particle: chosen minus random | -0.02 [-0.08, +0.04] | -0.12 [-0.29, +0.03] |
| middle, CMA-ES: chosen minus random | **-0.18 [-0.33, -0.04]** | **-0.35 [-0.56, -0.15]** |
| middle, editor: chosen minus random | **-0.14 [-0.31, -0.01]** | **-0.36 [-0.66, -0.12]** |
| middle, particle: chosen minus random | -0.00 [-0.04, +0.04] | -0.10 [-0.28, +0.06] |

Center of mass found, mm from the true center (median [min, max]; folds within 10 mm):

| | CMA-ES random | CMA-ES chosen | editor random | editor chosen | particle random | particle chosen |
|---|---|---|---|---|---|---|
| measured friction | 16.8 [5.8, 42.1]; 3 | **4.8 [0.4, 25.2]; 15** | 17.2 [2.7, 44.7]; 5 | 8.2 [0.3, 22.4]; 14 | 8.9 [1.5, 27.7]; 13 | 7.0 [1.9, 17.2]; 16 |
| middle friction | 17.9 [5.0, 45.7]; 4 | **4.7 [0.3, 13.1]; 17** | 16.8 [2.5, 44.9]; 6 | 5.1 [0.6, 14.1]; 16 | 9.1 [1.4, 28.3]; 12 | 7.7 [1.3, 14.0]; 14 |

### Verdict (rules fixed before the run)

- **(i) Calibrating the center of mass on top of a friction guess: not shown to help.** No row beats its guess's no-fit row in position with the interval excluding 0. The combination the rules singled out (measured friction, editor or particle, chosen pushes) ties: -0.02 [-0.07, +0.02] & -0.01 [-0.05, +0.04].
- **(ii) Chosen pushes beat random ones** for the editor with both guesses & CMA-ES with the middle guess (-0.14 to -0.18 mm, intervals excluding 0); CMA-ES with the measured guess just misses (-0.15 [-0.31, +0.00]); not for the particle mean, which random pushes already served well.
- **(iii) On these pushes a friction guess alone is as good as it gets**, with the important caveat below.

### What this shows

- **Fixing friction removes part of the harm calibration did, chosen pushes the rest.** (Corrected in review: on the same random pushes, fixing friction alone takes the harm from +0.37 to +0.20 mm for CMA-ES & +0.26 to +0.14 for the editor.) Every chosen-push row is now within 0.05 mm of its guess (A8, friction free: CMA-ES +0.08 & the editor +0.02 against (d)), & the center of mass found is mostly within 5 to 8 mm of the truth.
- **On this block, matching "no calibration" is the best calibration can do.** rect1 is uniform, so the no-fit rows' center of mass is exact; calibration can only lose by estimating it with error. What these runs show is that with chosen pushes it estimates it well enough to lose almost nothing (about 5 mm off). The payoff would come on an object whose center of mass is *not* at its center, which MIT Push's downloadable data does not have.
- **A middle-of-the-range friction does as well as the measured one** throughout (rows within 0.04 mm of each other): in these slow pushes, friction matters little once it is in a sensible range.
- **Angle stays slightly worse after calibrating** (+0.04 to +0.17 degrees with chosen pushes), the one place the guess still clearly wins.

### Limits

- **The block's true center of mass is its center, the no-fit rows' own assumption**; calibration cannot beat it here, only match it. Recognised after the run; the rules did not state it.
- One object, one surface, 1 cm quasi-static pushes; offline choices are nearly the same in every fold. Twelve calibrated rows compared with their guesses; none passed.
- The measured friction is the dataset's own; Part B's friction guess for steel on plywood was not tried.

### What this suggests next

1. **Test on an object whose center of mass is off-center.** That is where calibrating it should pay. Real data would need MIT Push's other shapes (dead links) or a new dataset; a sim-to-sim test with an off-center weight & C13's real pusher paths would show the size of the gain meanwhile.
2. **Recipe for the robot:** a sensible friction guess, 5 pushes chosen by A8's rule, & the center of mass calibrated by CMA-ES or the editor. On this data it costs almost nothing when the center of mass is already known & should help when it is not.

## A21: does calibrating the center of mass pay when it is off-center? (simulated block, real pusher paths) (2026-12-21)

> **Correction from review (2026-12-21).** The "gap" here is not C10's: C10 plans with the elliptic friction cone against a pyramidal reality, & this experiment does the reverse. In C10's direction the no-fit row misses by a mean of 0.89 mm instead of 1.10 & the true center of mass by 0.74 instead of 1.01. Read "gap" as "a contact gap of similar kind", not as C10's. **The calibrated rows have since been rerun in C10's direction: see "Rerun with C10's gap" at the end of this section.** It overturns "the gap eats the editor's gain": there the headline row gains 0.16 mm [0.08, 0.24]. The text & tables from here to that part are the original run's.

**Yes when the simulator matches reality, & by a lot; with a contact gap the gain shrinks & the most accurate center of mass no longer predicts best.** A simulated rect1 with its center of mass 13 to 35 mm off-center (median 24) was pushed along MIT Push's real pusher paths. With no gap, every calibrator beats the friction guess with a centered center of mass by 0.4 to 0.7 mm on held-out pushes (out of a 0.88 mm mean miss), & the headline row (measured friction, editor, chosen pushes) gains 0.61 mm [0.48, 0.74]. With C10's contact change in "reality", that row's gain is gone (+0.06 mm [-0.14, +0.23]), while CMA-ES & the particle mean on chosen pushes still gain 0.22 & 0.31 mm. Under the gap even the *true* center of mass barely helps (-0.08 mm [-0.28, +0.09]): the calibrators that predict best do it with a center of mass about 15 mm off that partly makes up for the gap, & the editor, whose center of mass is closest to the truth (7 to 8 mm), predicts worst.

Rules: `docs/a21_rules.md` (commit 6d3db66, before anything was scored). Code: `payoff/bench_a21.py` (A20's guesses, calibrators, chosen pushes & particle simulations reused).

### Setup

- **"Real" block:** rect1's size & mass, friction at the measured values, center of mass off-center (one per fold: 10 to 35 mm in a random direction; drawn 13.2 to 34.7 mm, median 24.1). Pushed along the **recorded pusher paths** of C13's folds (5 calibration pushes, 30 held-out); only the paths are real.
- **Realities:** **same** = the calibrators' simulator; **gap** = a contact change like C10's, with the friction cone reversed (pusher friction doubled, torsional friction with `condim` 4, elliptic cone).
- Calibration recordings get camera noise (0.5 mm, 0.5 degrees per frame); held-out outcomes are noise-free.
- **Rows:** no-fit (friction guess, center of mass at the center), truth (reality's own numbers in the calibrators' simulator), & A20's six calibrated rows per friction guess (CMA-ES, editor, particle mean x random (R) or A20's chosen (O) pushes).

```
uv run python -m payoff.bench_a21 score   # 7.1 min on 20 processes (needs A20's results & particle simulations)
```

### Results (600 held-out pushes; measured-friction guess; the middle-friction guess is within 0.05 mm on every row & in `data/a21/results.json`)

| row | same: position, mm (median / mean) | same: CoM error, mm (median; folds within 10 mm) | gap: position, mm (median / mean) | gap: CoM error, mm (median; within 10 mm) |
|---|---|---|---|---|
| no fit (center of mass at the center) | 0.52 / 0.88 | 24.1; 0 | 0.94 / 1.10 | 24.1; 0 |
| truth | 0.00 / 0.00 | 0; 20 | 0.90 / 1.01 | 0; 20 |
| CMA-ES, random | 0.12 / 0.34 | 3.7; 15 | 0.81 / 0.98 | 16.9; 4 |
| CMA-ES, chosen | **0.08 / 0.17** | **1.5; 19** | 0.67 / 0.87 | 14.9; 6 |
| editor, random | 0.12 / 0.34 | 3.2; 16 | 0.92 / 1.00 | **6.7; 15** |
| editor, chosen | 0.11 / 0.27 | 3.7; 18 | 0.95 / 1.16 | 8.1; 13 |
| particle mean, random | 0.24 / 0.50 | 10.0; 10 | 0.82 / 0.97 | 14.2; 5 |
| particle mean, chosen | 0.17 / 0.42 | 7.2; 15 | **0.66 / 0.78** | 14.9; 8 |

Paired differences (per-fold means, mm), 95% bootstrap over the 20 folds; measured-friction guess:

| first minus second | same | gap |
|---|---|---|
| CMA-ES random minus no fit | **-0.54 [-0.75, -0.32]** | -0.11 [-0.27, +0.02] |
| CMA-ES chosen minus no fit | **-0.71 [-0.86, -0.57]** | **-0.22 [-0.36, -0.10]** |
| editor random minus no fit | **-0.54 [-0.75, -0.34]** | -0.09 [-0.26, +0.04] |
| editor chosen minus no fit (headline) | **-0.61 [-0.74, -0.48]** | +0.06 [-0.14, +0.23] |
| particle random minus no fit | **-0.38 [-0.52, -0.26]** | **-0.13 [-0.27, -0.02]** |
| particle chosen minus no fit | **-0.46 [-0.61, -0.32]** | **-0.31 [-0.44, -0.21]** |
| truth minus no fit | **-0.88 [-1.04, -0.73]** | -0.08 [-0.28, +0.09] |
| CMA-ES: chosen minus random | **-0.17 [-0.33, -0.05]** | **-0.11 [-0.22, -0.02]** |
| editor: chosen minus random | -0.07 [-0.21, +0.07] | **+0.16 [+0.07, +0.25]** (chosen worse) |
| particle: chosen minus random | -0.08 [-0.19, +0.04] | **-0.18 [-0.25, -0.13]** |

With the middle-friction guess the same pattern holds (same: all six rows -0.39 to -0.65 mm; gap: CMA-ES chosen -0.27, particle chosen -0.29 & random -0.14 excluding 0, editor rows not shown).

### Verdict (rules fixed before the run)

- **(i) Does calibrating pay? Same reality: yes, for every calibrator, guess & push set** (gains 0.38 to 0.71 mm, all intervals excluding 0; the headline row -0.61 [-0.74, -0.48]). **Gap: yes for CMA-ES on chosen pushes & the particle mean** (-0.13 to -0.31 mm), **not for the headline editor row** (+0.06 [-0.14, +0.23]).
- **(ii) Does a contact gap eat the gain? For the headline row, yes by the rule**: shown in "same", not in "gap". For CMA-ES & the particle mean on chosen pushes, the gap shrinks the gain by about a third (particle mean) to two thirds (CMA-ES) but does not erase it.
- **(iii) Chosen vs random:** chosen pushes help CMA-ES in both realities & the particle mean in "gap"; the editor's chosen pushes are not better in "same" & worse in "gap" (+0.16 mm).

### What this shows

- **When the center of mass is off-center & the simulator is right, calibrating it is clearly worth it:** two thirds of the miss goes away (0.88 to 0.17 to 0.34 mm), & with CMA-ES on chosen pushes the center of mass comes out 1.5 mm from the truth. A20's tie on rect1 was the uniform block's doing, as suspected.
- **With a contact gap, "right numbers" & "best predictions" part ways.** Even the true center of mass gains almost nothing (-0.08 mm), because the gap, not the center of mass, now limits prediction. CMA-ES & the particle mean predict best by fitting a center of mass about 15 mm off that partly makes up for the gap; the editor stays closest to the true center of mass (6.7 to 8.1 mm) & so predicts no better than no fit. This is A6's & C12's lesson again: a calibrator that fits recordings will bend the numbers to cover a simulator error.
- **Which calibrator to use depends on the goal.** For predicting pushes in the same simulator: CMA-ES or the particle mean on chosen pushes. For numbers that describe the object (to use in another simulator or task): the editor, which resists being bent by the gap.

### Limits

- Simulated block; only the pusher paths are real. One center of mass per fold (20 in all). The "gap" is C10's invented change; C13 found the real one about this size, but its form is unknown. Held-out outcomes are noise-free (the real repeat scatter, 0.64 mm, would add a floor to every row).
- The editor was trained in the no-gap simulator; it was not trained to expect a gap (A18 found training on random gaps makes it hedge).

### What this suggests next

1. (Weakened by the rerun: in C10's gap the calibrators differ by only 0.06 to 0.07 mm.) **Keep both goals in view when choosing a calibrator**: CMA-ES or the particle mean on chosen pushes for predicting the next push in this simulator, the editor for the numbers closest to the truth (whether they transfer to another task was not tested).
2. **The robot recipe stands:** sensible friction guess, 5 chosen pushes, center of mass calibrated. It gains a lot when the object's weight is off-center & the simulator matches reality, less with a contact gap, & costs almost nothing when it is not (A20).
3. A real off-center test still needs real data (an object with a known off-center weight; Omnipush had exactly this but is lost).

### Rerun with C10's gap (2026-12-21)

**With C10's own gap every calibrator on chosen pushes still beats the centered guess, the editor included, but only by 0.16 to 0.23 mm, against 0.76 to 0.90 with no gap.** Rules: addendum to `docs/a21_rules.md` (commit 13df7b3, before any calibrated row was scored; the no-fit & truth rows with the measured guess had been seen, from the review). Only the contact settings changed: the calibrators' simulator has the elliptic cone, & reality is either that simulator (**same_c10**) or C10's reality (**gap_c10**: pyramidal cone, pusher friction 0.5, `condim` 4, torsional friction 0.005). Same blocks, pushes, noise draws, seeds & editor checkpoint. One run, no crash fixes.

```
uv run python -m payoff.bench_a21 rerun   # 7.2 min on 20 processes
```

600 held-out pushes, measured-friction guess (the middle guess is within 0.02 mm on every position mean but the truth row in same_c10, 0.05):

| row | same_c10: position, mm (median / mean) | same_c10: CoM error, mm (median; folds within 10 mm) | gap_c10: position, mm (median / mean) | gap_c10: CoM error, mm (median; within 10 mm) |
|---|---|---|---|---|
| no fit | 0.78 / 0.96 | 24.1; 0 | 0.63 / 0.89 | 24.1; 0 |
| truth | 0.00 / 0.00 | 0; 20 | 0.52 / 0.74 | 0; 20 |
| CMA-ES, random | 0.07 / 0.12 | 2.3; 20 | 0.65 / 0.92 | 13.7; 6 |
| CMA-ES, chosen | 0.04 / 0.06 | 1.2; 20 | 0.41 / 0.67 | 8.2; 15 |
| editor, random | 0.14 / 0.29 | 5.5; 16 | 0.56 / 0.79 | 7.4; 14 |
| editor, chosen (headline) | 0.09 / 0.20 | 3.3; 20 | 0.54 / 0.73 | 6.4; 16 |
| particle mean, random | 0.20 / 0.36 | 7.8; 12 | 0.59 / 0.70 | 12.0; 6 |
| particle mean, chosen | 0.12 / 0.18 | 4.3; 20 | 0.48 / 0.66 | 9.5; 11 |

Paired differences (per-fold means, mm), 95% bootstrap over the 20 folds; the original gap alongside:

| first minus second | same_c10 | gap_c10 | original (reversed) gap |
|---|---|---|---|
| CMA-ES random minus no fit | **-0.83 [-1.04, -0.65]** | +0.03 [-0.13, +0.22] | -0.11 [-0.27, +0.02] |
| CMA-ES chosen minus no fit | **-0.90 [-1.09, -0.73]** | **-0.22 [-0.31, -0.12]** | **-0.22 [-0.36, -0.10]** |
| editor random minus no fit | **-0.67 [-0.88, -0.49]** | -0.10 [-0.22, +0.04] | -0.09 [-0.26, +0.04] |
| editor chosen minus no fit (headline) | **-0.76 [-0.89, -0.63]** | **-0.16 [-0.24, -0.08]** | +0.06 [-0.14, +0.23] |
| particle random minus no fit | **-0.60 [-0.77, -0.45]** | **-0.19 [-0.25, -0.13]** | **-0.13 [-0.27, -0.02]** |
| particle chosen minus no fit | **-0.78 [-0.96, -0.63]** | **-0.23 [-0.30, -0.16]** | **-0.31 [-0.44, -0.21]** |
| truth minus no fit | **-0.96 [-1.15, -0.79]** | **-0.15 [-0.28, -0.02]** | -0.08 [-0.28, +0.09] |
| CMA-ES: chosen minus random | **-0.06 [-0.12, -0.03]** | **-0.25 [-0.39, -0.13]** | **-0.11 [-0.22, -0.02]** |
| editor: chosen minus random | -0.09 [-0.22, +0.03] | -0.06 [-0.17, +0.03] | **+0.16 [+0.07, +0.25]** |
| particle: chosen minus random | **-0.18 [-0.26, -0.11]** | -0.04 [-0.08, +0.01] | **-0.18 [-0.25, -0.13]** |
| CMA-ES chosen minus editor chosen | **-0.14 [-0.22, -0.06]** | **-0.06 [-0.11, -0.01]** | **-0.28 [-0.39, -0.18]** |
| particle chosen minus editor chosen | -0.02 [-0.09, +0.05] | **-0.07 [-0.12, -0.02]** | **-0.38 [-0.49, -0.26]** |

**Verdict on A21's three claims about the gap** (the same with the middle guess):

1. **"The gap eats the headline row's gain": does not hold.** The editor on chosen pushes gains 0.16 mm [0.08, 0.24]. The gap still takes most of the gain: about 80% of the editor's, 75% of CMA-ES's & 70% of the particle mean's (chosen pushes).
2. **"CMA-ES & the particle mean on chosen pushes still gain": holds** (0.22 & 0.23 mm).
3. **"The editor's center of mass is closest, but the other two predict better": holds, weakly.** Center of mass 6.4 mm off (median) against 8.2 & 9.5 (medians only, no paired test); prediction 0.06 & 0.07 mm worse, against 0.28 & 0.38 in the original gap.

**What changes.** The direction of the friction-cone mismatch decided the original headline. In C10's direction the true center of mass is worth having (-0.15 mm, not shown before), chosen pushes no longer hurt the editor, & which calibrator to use matters little (0.06 to 0.07 mm). On random pushes neither CMA-ES nor the editor is shown to gain, so under this gap those two need the chosen pushes to pay. **What stands:** a contact gap, not the center of mass, limits prediction: even the true numbers miss by 0.74 mm.

**Limits.** Those of the original run. The editor was trained with the pyramidal cone & not retrained; it still gains 0.76 mm in same_c10, so the cost is not large, but a retrained one could do better in both realities. C10's gap is invented too: two gaps of similar kind gave different answers for the editor, so expect the real one to differ again.

## C16: keep-start, chosen test pushes & a tested uncertainty (2026-12-21)

**Choosing the test pushes made CMA-ES land 4.0 cm closer [0.7, 8.3] with 2 pushes from Part B, but that average rests on 3 of 90 episodes where random pushes ended in a lost box; for the editor the gain is not shown (1.2 cm closer, [3.0 closer, 0.9 further]). The editor almost never needed its starting guess back. The new std covers the truth far more often than the calibrators' own, mostly by being cautious; when the simulator is only robot-calibrated its 95% range holds the truth 90 to 91% of the time.** All three options are off by default. Rules: `docs/c16_rules.md`, committed before the run (`b66bc8a`).

**Read this before the numbers.** Reality is simulated; only mass & size are measured, friction & center of mass are drawn; Part B was tuned on these YCB objects. "same": reality is the planner's simulator (90 episodes: 18 objects x 5 draws). "robot": reality has Part A's pusher & the simulator was corrected by one of 3 robot calibrations (54 episodes: 18 x 3, from Part B only). One run, 22.4 minutes, 3 processes, no fixes. Intervals: 95% bootstrap over the 18 objects.

```
uv run python -m payoff.bench_c16 score --processes 3
```

### Main comparisons ("same" world, open-loop)

| | result | verdict by the rules |
|---|---|---|
| M1: chosen minus random, editor, Part B, 2 pushes | -1.2 cm [-3.0, +0.9] | not shown |
| M2: chosen minus random, CMA-ES, Part B, 2 pushes | **-4.0 cm [-8.3, -0.7]** | helps, but see below |
| M3: editor keep-start on minus off | 0.0 cm; start kept in 0 of 720 runs | not shown |
| M4: tested std, CMA-ES: truth inside 68% / 95% | 75 [72, 78] / 95 [93, 97] | overcautious at 68%, honest at 95% |
| M4: tested std, editor | 87 [84, 90] / 98 [96, 99] | overcautious |

**M2 is fragile.** Checked after the run, not in the rules: without the 3 episodes that random pushes lost (scored as 1 m) the difference is -1.2 cm [-3.2, 0.5], the median difference is -0.5 cm [-1.5, 0.9], & chosen pushes were closer in 53% of episodes. What is supported is "fewer disasters", not "closer in general".

### Chosen minus random pushes, all rows (negative: chosen lands closer)

| world | start, pushes, calibrator | open-loop, cm | closed-loop, cm |
|---|---|---|---|
| same | Part B, 2, CMA-ES | **-4.0 [-8.3, -0.7]** | **-2.4 [-5.4, -0.2]** |
| same | Part B, 2, editor | -1.2 [-3.0, 0.9] | -1.4 [-3.8, 0.1] |
| same | Part B, 5, CMA-ES | -1.9 [-4.8, 0.6] | -0.7 [-2.5, 0.3] |
| same | Part B, 5, editor | -1.6 [-4.6, 0.4] | -0.5 [-1.1, 0.0] |
| same | defaults, 2, CMA-ES | -0.8 [-3.4, 1.2] | -0.3 [-1.3, 0.7] |
| same | defaults, 2, editor | -1.1 [-3.2, 1.0] | -0.5 [-1.4, 0.1] |
| same | defaults, 5, CMA-ES | +0.4 [-0.9, 2.0] | **-1.1 [-2.5, -0.2]** |
| same | defaults, 5, editor | -0.7 [-2.7, 1.3] | **-0.8 [-1.5, -0.2]** |
| robot | Part B, 2, CMA-ES | +0.3 [-1.2, 1.8] | -0.1 [-1.0, 0.8] |
| robot | Part B, 2, editor | 0.0 [-1.8, 1.7] | -0.8 [-1.9, 0.3] |
| robot | Part B, 5, CMA-ES | -0.5 [-2.2, 1.5] | +0.4 [-0.6, 1.4] |
| robot | Part B, 5, editor | -1.2 [-3.3, 0.7] | 0.0 [-1.0, 1.0] |

### Landing, numbers & cost

Mean landing error, cm. Number errors are medians. A run is one push simulated in one world; seconds are on a shared M1 Pro. The tested std costs another 160 worlds, each through every push (0.5 s on average).

| world | row | open-loop | closed-loop | friction | mass | center of mass, mm | runs | seconds |
|---|---|---|---|---|---|---|---|---|
| same | truth | 1.1 [0.9, 1.2] | 0.4 [0.3, 0.6] | 0% | 0% | 0 | 0 | 0 |
| same | Part B, no pushes (prior only) | 17.1 [14.9, 19.3] | 11.5 [8.3, 15.1] | 60% | 16% | 7.2 | 0 | 0 |
| same | Part B + 2 random, CMA-ES | 11.6 [7.4, 17.3] | 4.7 [1.9, 8.6] | 32% | 26% | 7.2 | 208 | 0.24 |
| same | Part B + 2 chosen, CMA-ES | 7.6 [6.2, 9.3] | 2.3 [1.4, 3.3] | 19% | 21% | 4.5 | 1,072 | 1.13 |
| same | Part B + 2 random, editor | 7.2 [5.9, 8.8] | 2.7 [1.0, 5.6] | 6% | 7% | 3.5 | 12 | 0.03 |
| same | Part B + 2 chosen, editor | 6.0 [4.0, 8.9] | 1.3 [1.0, 1.8] | 5% | 3% | 1.8 | 876 | 0.91 |
| same | Part B + 5 random, CMA-ES | 7.2 [4.5, 11.1] | 1.8 [0.8, 3.6] | 9% | 7% | 1.8 | 1,520 | 1.47 |
| same | Part B + 5 chosen, CMA-ES | 5.3 [3.8, 6.9] | 1.1 [0.9, 1.3] | 6% | 5% | 1.3 | 3,824 | 3.83 |
| same | Part B + 5 random, editor | 6.2 [3.8, 9.8] | 1.3 [0.8, 2.0] | 5% | 4% | 1.6 | 30 | 0.05 |
| same | Part B + 5 chosen, editor | 4.6 [3.3, 6.0] | 0.9 [0.7, 1.0] | 2% | 2% | 1.0 | 2,334 | 2.39 |
| same | defaults, no pushes (prior only) | 40.4 [28.6, 52.7] | 40.3 [26.9, 54.6] | 57% | 100% | 7.2 | 0 | 0 |
| same | defaults + 2 random, CMA-ES | 10.7 [8.3, 13.9] | 3.9 [3.1, 4.7] | 46% | 32% | 8.1 | 208 | 0.23 |
| same | defaults + 2 chosen, CMA-ES | 9.9 [8.5, 11.5] | 3.6 [2.7, 4.7] | 30% | 28% | 7.5 | 1,072 | 1.10 |
| same | defaults + 2 random, editor | 7.5 [5.8, 9.5] | 2.0 [1.3, 3.2] | 8% | 4% | 2.9 | 12 | 0.03 |
| same | defaults + 2 chosen, editor | 6.4 [5.4, 7.6] | 1.5 [1.2, 1.9] | 5% | 3% | 2.1 | 876 | 0.89 |
| same | defaults + 5 random, CMA-ES | 5.1 [3.8, 6.6] | 2.2 [1.2, 3.7] | 9% | 8% | 1.5 | 1,520 | 1.37 |
| same | defaults + 5 chosen, CMA-ES | 5.5 [4.4, 6.8] | 1.1 [0.9, 1.3] | 8% | 6% | 1.3 | 3,824 | 3.74 |
| same | defaults + 5 random, editor | 5.4 [3.9, 7.2] | 1.5 [0.9, 2.3] | 5% | 2% | 1.0 | 30 | 0.05 |
| same | defaults + 5 chosen, editor | 4.7 [3.6, 5.9] | 0.7 [0.6, 0.9] | 2% | 2% | 0.8 | 2,334 | 2.35 |
| robot | truth | 4.6 [2.8, 6.6] | 3.7 [1.8, 5.9] | 0% | 0% | 0 | 0 | 0 |
| robot | Part B, no pushes (prior only) | 14.1 [11.7, 16.6] | 9.7 [6.6, 13.3] | 64% | 16% | 5.8 | 0 | 0 |
| robot | Part B + 2 random, CMA-ES | 8.6 [6.3, 10.9] | 5.0 [3.1, 7.2] | 39% | 35% | 5.2 | 208 | 0.25 |
| robot | Part B + 2 chosen, CMA-ES | 8.9 [6.7, 11.0] | 4.9 [2.9, 7.1] | 33% | 33% | 4.2 | 1,072 | 1.19 |
| robot | Part B + 2 random, editor | 7.9 [5.6, 10.2] | 4.4 [2.5, 6.7] | 37% | 28% | 4.4 | 12 | 0.03 |
| robot | Part B + 2 chosen, editor | 7.9 [5.9, 9.9] | 3.7 [1.8, 5.8] | 23% | 13% | 2.9 | 876 | 0.96 |
| robot | Part B + 5 random, CMA-ES | 7.1 [5.0, 9.4] | 4.2 [2.3, 6.4] | 30% | 25% | 1.8 | 1,520 | 1.56 |
| robot | Part B + 5 chosen, CMA-ES | 6.6 [4.3, 9.2] | 4.6 [2.6, 6.9] | 18% | 19% | 1.7 | 3,824 | 4.06 |
| robot | Part B + 5 random, editor | 8.1 [5.7, 10.4] | 3.6 [1.8, 5.9] | 53% | 38% | 2.2 | 30 | 0.05 |
| robot | Part B + 5 chosen, editor | 6.8 [4.5, 9.2] | 3.7 [1.9, 5.7] | 15% | 11% | 2.0 | 2,334 | 2.54 |

Keep-start rows equal their editor rows, except in the robot world, where the start was kept in 2 of 216 runs: with 2 random pushes -0.2 cm [-0.5, 0.0], with 2 chosen 0.0 [-0.1, 0.0].

Chosen pushes are stronger where the estimate is good & gentler where it is not: from defaults 17% of random pushes sent the object out of view, 0.4% of chosen ones.

### Coverage

Share of the four numbers whose truth lies inside the 68% / 95% range, pooled over all rows of a calibrator without keep-start (friction & mass on a log scale). Std: median over episodes, friction & mass, log scale (0.17 is about 17%).

| world | estimate | whose std | inside 68% | inside 95% | std |
|---|---|---|---|---|---|
| same | Part B, prior only | Part B's | 83 [77, 89] | 96 [92, 100] | 0.51, 0.48 |
| same | defaults, prior only | defaults' | 78 [72, 83] | 93 [88, 97] | 0.55, 0.86 |
| same | CMA-ES | own | 45 [42, 49] | 68 [65, 70] | 0.11, 0.10 |
| same | CMA-ES | tested | 75 [72, 78] | 95 [93, 97] | 0.29, 0.24 |
| same | editor | own | 63 [58, 67] | 84 [79, 87] | 0.05, 0.04 |
| same | editor | tested | 87 [84, 90] | 98 [96, 99] | 0.17, 0.13 |
| robot | Part B, prior only | Part B's | 83 [77, 89] | 96 [92, 100] | 0.51, 0.48 |
| robot | CMA-ES | own | 37 [33, 42] | 55 [51, 58] | 0.08, 0.08 |
| robot | CMA-ES | tested | 66 [60, 72] | **90 [84, 94]** | 0.29, 0.27 |
| robot | editor | own | 41 [35, 48] | 62 [57, 68] | 0.06, 0.06 |
| robot | editor | tested | 69 [64, 74] | **91 [87, 95]** | 0.26, 0.25 |

Per number, tested std, 68% / 95%, 5 random pushes in the robot world (the worst rows): CMA-ES friction 44 / 67, mass 57 / 76, com x 87 / 94, com y 85 / 96; editor friction 37 / 81, mass 59 / 87, com x 80 / 98, com y 94 / 100. The script prints every row.

### What it says

- **Chosen pushes give better numbers; closer landings are mostly not shown.** The editor's errors drop in both worlds (robot, 5 pushes: mass 38% to 11%, friction 53% to 15%), but the open-loop interval excludes 0 in only 1 of 12 rows, the fragile M2. In the robot world no landing difference is shown.
- **The price is simulation:** 876 runs instead of 12 for the editor with 2 pushes, about 1 s. The robot makes no extra pushes.
- **Part of the gain may come from sizing, not choosing.** Chosen pushes are also re-sized after every push. In development a random safe push from the same candidates got part of the way (editor friction error, Part B, 2 pushes: random 11%, re-sized 7%, chosen 4%); this was not scored.
- **keep-start is a free safeguard that nearly never acts here.** In all but 2 of 936 runs one of the editor's rounds fitted the recording better than the start.
- **The calibrators' own stds are too small,** worst for CMA-ES (95% ranges that hold the truth 68% of the time, 55% in the robot world). The tested std repairs most of that, & for the editor in the easy world is still about 3 times narrower than Part B's own. By the rules' test its 95% range is still too narrow in the robot world, & worst for friction & mass. A wrong robot setting shifts every push the same way, which no number of pushes reveals.

### Recommendations

- **Chosen pushes:** worth a benchmark row, not a new default. M2 passes its rule, with the caveat above.
- **Tested std:** use it wherever a calibrated std is read; treat its 95% as about 90% when the simulator is not exact.
- **keep-start:** harmless & free, no measured benefit; no row of its own needed.

### Limits

- 5 & 3 draws per object: intervals are wide. One editor, one held-out reality, 3 robot fits. Many rows were compared, so single rows that just pass are not settled.
- The development pick for the std pooled both worlds, including the robot world it is scored in (other draws, same reality & the same 3 robots), & its 95% range still fell short there.
- The width is limited by 160 worlds & a floor of 8 effective worlds, more than by the recordings; hence the overcaution for the editor. The center of mass's prior is twice as wide as the truth's spread, which makes its coverage generous.
- **Scanned objects are harder for the chooser.** Measured by the C15 agent, not here, on one draw per object: on scans that slide, no candidate was under the 5% risk limit in 24% of choices (59% for the first push), & on scans that roll in 88%; in this box world it was 0%. There the chooser falls back on the least risky pushes, so it is partly handicapped. The rule stays as scored; `max_tilt=math.inf` (added after the run, default unchanged) lets rolling objects turn over.
- **Coverage may not carry over to Benchmark v2,** whose camera also has a 2 mm offset per push that this noise model lacks.

## Benchmark v2: planned pushes on 29 scanned objects, scored per class (C15, 2026-12-21)

> **Rerun on another computer (master agent, 2026-12-21, after the results below).** The same code, seeds & test on a 64-core Linux ARM machine. Rounding differs slightly between the two, which grows through contacts & the search: 40% of the open-loop errors are identical, 5 of the robot fits were redone, the rest of the differences are chance. On sliding objects, open-loop, the main answers repeat: calibrating helps (14.7 cm here, 14.6 there), Part B helps before pushing (23.3, 23.9) & is not shown to after (0.4, -1.8 [-4.7, 0.7]), the robot fit costs 4.5 & 4.3 cm, the surface 3.4 & 3.5. **Two do not:** chosen pushes with CMA-ES & 2 pushes, 2.2 cm [0.7, 4.0] closer here, are 0.0 [-2.6, 2.5] there, so treat that gain as not shown; & the scan's small gain with true numbers (1.3 [0.2, 2.4]) has an interval touching 0 there ([-0.2, 2.7]). Single rows move by up to about 2 cm between the runs, so read smaller differences with care.

**On objects that slide, planning works again once reality differs from the simulator only in things that physically differ: guess from a photo, push 5 times, calibrate, & the object lands 8.9 cm from the target (median 3.5) instead of 24.8 cm if left alone; looking once between the two pushes brings that to 4.9 cm (median 1.2). Calibration does most of it. Part B helps a lot before pushing & is not shown to help after. What is left comes mostly from the robot calibration & the surface: planning with the object's true numbers lands no closer. On objects that tip, only knowing every setting of reality is shown to beat not pushing. On objects that roll, some rows beat it, but the main one (Part B + 5 CMA-ES) is not shown to.**

Rules: `docs/bench_v2_rules.md`, committed (`b765228`) before any scored run. Code: `payoff/bench_v2.py`. One run, 35.0 minutes on 6 processes (robot fits done beforehand), no crash fixes, no API calls. Anything marked *post hoc* was computed after the run & is not in the rules.

**Read this before the numbers.** Reality is still MuJoCo & has the planner's convex hull; mass is measured (YCB), center of mass & inertia assume one density, friction is drawn. No object is unseen: Part B's search was tuned on the C6 set & the v1 set has been studied since. 10 random realities (pusher, motor, contact softness, turning resistance), each met once by every object. Intervals: 95% bootstrap over objects, 17 that slide, 7 that can tip, 5 that can roll. They do not cover the choice of realities. Bold differences exclude 0.

### Answers, sliding objects, open-loop (positive: the second lands closer)

| question | comparison | cm | verdict |
|---|---|---|---|
| a. Does calibrating help? | Part B vs + 5 pushes, CMA-ES | **14.7 [7.4, 23.9]** | yes |
| | defaults vs + 5 pushes, CMA-ES | **37.6 [25.5, 49.7]** | yes |
| b. Does Part B help? | defaults vs Part B, no pushes | **23.3 [11.2, 36.5]** | yes, before pushing |
| | the same, both + 5 pushes | 0.4 [-3.3, 3.1] | not shown after pushing |
| c. Does calibrating the robot help? | Part B + 5 pushes: uncorrected vs calibrated | 0.7 [-1.9, 3.4] | not shown (main comparison) |
| | true numbers: uncorrected vs calibrated | **3.0 [1.2, 4.8]** | yes |
| d. What is the ceiling? | Part B + 5 pushes vs true numbers | 0.1 [-2.5, 3.7] | no gap shown |
| | true numbers vs true robot too | **4.5 [3.2, 5.9]** | the robot fit's error costs this |
| | true robot vs every setting known | **3.4 [2.3, 4.7]** | the surface costs this |
| e. Does the scan help? | Part B + 5 pushes: box vs scan | 3.1 [-0.5, 6.6] | not shown (main comparison) |
| | true numbers: box vs scan | **1.3 [0.3, 2.4]** | a little |

### Sliding objects: all rows

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | median | within 2 cm | lost |
|---|---|---|---|---|---|---|---|---|
| truth, all known | 1.0 [0.8, 1.2] | 0.8 [0.7, 0.9] | 93% | 0% | 1.1 [0.4, 2.3] | 0.3 [0.2, 0.4] | 96% | 1% |
| truth, true robot | 4.4 [3.2, 5.7] | 1.6 [1.4, 2.4] | 54% | 1% | 1.6 [0.8, 2.8] | 0.6 [0.5, 0.7] | 89% | 1% |
| truth | 8.8 [7.5, 10.4] | 6.3 [5.1, 8.1] | 17% | 1% | 3.5 [2.5, 4.9] | 1.7 [1.4, 2.0] | 56% | 1% |
| truth, robot uncorrected | 11.9 [10.3, 13.6] | 9.3 [8.2, 10.8] | 11% | 1% | 5.9 [4.6, 7.5] | 3.0 [2.4, 3.7] | 38% | 1% |
| truth, box | 10.2 [8.3, 12.4] | 7.9 [6.2, 9.8] | 9% | 1% | 5.1 [3.3, 7.1] | 2.6 [2.0, 3.7] | 37% | 1% |
| defaults | 47.0 [34.9, 59.2] | 31.9 [21.0, 57.2] | 1% | 25% | 52.7 [37.9, 67.2] | 45.8 [15.6, 100.0] | 6% | 38% |
| Part B | 23.6 [16.5, 33.1] | 16.2 [12.9, 20.4] | 5% | 6% | 22.4 [12.8, 34.2] | 9.9 [4.7, 15.4] | 19% | 11% |
| defaults + 5 CMA-ES | 9.3 [6.8, 12.2] | 5.6 [3.8, 8.2] | 24% | 2% | 3.9 [2.4, 5.9] | 1.8 [1.3, 2.3] | 54% | 1% |
| Part B + 5 CMA-ES | 8.9 [5.8, 13.0] | 3.5 [2.5, 5.2] | 34% | 2% | 4.9 [1.8, 9.2] | 1.2 [0.9, 1.8] | 71% | 3% |
| Part B + 5 editor | 8.3 [6.1, 11.0] | 4.5 [3.7, 6.6] | 24% | 1% | 3.4 [2.1, 5.1] | 1.4 [1.0, 2.0] | 64% | 1% |
| Part B + 2 CMA-ES | 10.3 [8.2, 13.0] | 7.9 [5.8, 10.1] | 12% | 1% | 5.7 [2.9, 10.4] | 2.2 [1.7, 3.0] | 48% | 2% |
| Part B + 5 CMA-ES, robot uncorrected | 9.7 [7.5, 12.1] | 5.8 [4.7, 8.3] | 20% | 2% | 5.5 [3.2, 8.7] | 1.9 [1.5, 2.8] | 52% | 1% |
| Part B + 5 CMA-ES, true robot | 6.1 [3.8, 9.4] | 2.8 [2.3, 4.0] | 36% | 1% | 3.4 [1.3, 6.0] | 0.8 [0.7, 1.0] | 79% | 2% |
| Part B + 5 CMA-ES, box | 12.0 [8.9, 16.1] | 8.1 [5.9, 10.4] | 14% | 2% | 6.8 [3.8, 11.3] | 2.7 [1.8, 3.9] | 39% | 2% |
| Part B + 2 chosen CMA-ES | 8.0 [6.8, 9.6] | 6.0 [4.7, 7.7] | 16% | 0% | 3.9 [2.5, 5.7] | 1.9 [1.5, 2.6] | 51% | 1% |
| Part B + 5 chosen CMA-ES | 6.6 [5.1, 8.2] | 3.8 [3.0, 4.9] | 29% | 1% | 2.8 [1.7, 4.4] | 1.1 [0.8, 1.4] | 69% | 1% |
| Part B + 5 chosen editor | 9.3 [7.6, 11.2] | 5.9 [4.6, 6.9] | 20% | 1% | 5.5 [3.1, 8.0] | 1.6 [1.1, 2.6] | 55% | 2% |
| (not pushing at all) | 24.8 | 24.4 | 0% | 0% | 24.8 | 24.4 | 0% | 0% |

| first | second | open-loop: first minus second, cm | closed-loop |
|---|---|---|---|
| Part B | Part B + 5 CMA-ES | **14.7 [7.4, 23.9]** | **17.5 [7.5, 29.9]** |
| defaults | defaults + 5 CMA-ES | **37.6 [25.5, 49.7]** | **48.8 [33.9, 63.7]** |
| defaults | Part B | **23.3 [11.2, 36.5]** | **30.2 [15.5, 46.9]** |
| defaults + 5 CMA-ES | Part B + 5 CMA-ES | 0.4 [-3.3, 3.1] | -1.0 [-4.8, 1.2] |
| Part B + 5 CMA-ES, robot uncorrected | Part B + 5 CMA-ES | 0.7 [-1.9, 3.4] | 0.6 [-1.3, 2.5] |
| truth, robot uncorrected | truth | **3.0 [1.2, 4.8]** | **2.4 [0.6, 4.2]** |
| Part B + 5 CMA-ES | Part B + 5 CMA-ES, true robot | **2.8 [1.2, 4.6]** | 1.5 [-0.7, 3.9] |
| Part B + 5 CMA-ES | truth | 0.1 [-2.5, 3.7] | 1.4 [-1.4, 5.6] |
| truth | truth, true robot | **4.5 [3.2, 5.9]** | **1.9 [0.7, 3.5]** |
| truth, true robot | truth, all known | **3.4 [2.3, 4.7]** | **0.5 [0.3, 0.7]** |
| Part B + 5 CMA-ES, box | Part B + 5 CMA-ES | 3.1 [-0.5, 6.6] | 1.9 [-2.3, 5.8] |
| truth, box | truth | **1.3 [0.3, 2.4]** | **1.6 [0.7, 2.7]** |
| Part B + 5 CMA-ES | Part B + 5 editor | 0.6 [-2.3, 4.0] | 1.5 [-0.9, 5.1] |
| Part B + 2 CMA-ES | Part B + 5 CMA-ES | 1.3 [-1.0, 3.5] | 0.8 [-1.4, 2.5] |
| not pushing | Part B + 5 CMA-ES | **15.9 [11.8, 19.1]** | **19.9 [15.7, 23.2]** |
| Part B + 2 CMA-ES | Part B + 2 chosen CMA-ES | **2.2 [0.6, 4.1]** | 1.8 [-0.8, 5.5] |
| Part B + 5 CMA-ES | Part B + 5 chosen CMA-ES | 2.4 [-0.2, 5.5] | 2.1 [-1.4, 6.3] |
| Part B + 5 editor | Part B + 5 chosen editor | -1.0 [-2.9, 1.1] | **-2.1 [-4.0, -0.4]** |

Rows use the calibrated robot & the scan unless they say otherwise. "+ 5 CMA-ES": calibrated from 5 test pushes.

- **Closed-loop** (push, wait, look, push) is better in nearly every row: Part B + 5 CMA-ES 4.9 cm, median 1.2, within 2 cm in 71% of episodes. a & b read the same as open-loop. c & e are again not shown for the calibrated rows & shown for the true numbers.
- **Means are pulled by a few objects.** Part B + 5 CMA-ES averages 36 cm on the padlock & 18 & 16 cm on the mustard bottle & spatula; the other 14 average 2 to 9 cm. *Post hoc,* leaving out the few lost episodes, scan against box becomes 3.0 cm [1.5, 4.8]; the rules' interval, which includes them, stands.
- **Numbers, median error, Part B + 5 CMA-ES:** mass 21%, friction 15%, center of mass 2.7 mm (Part B alone: 35%, 35%, 1.9 mm). With the box: 32%, 25%, 15.6 mm.

### The three rows added before the run: chosen test pushes (C16)

| twin | open-loop, cm (positive: chosen closer) | closed-loop | simulated runs, random -> chosen |
|---|---|---|---|
| 2 pushes, CMA-ES | **2.2 [0.6, 4.1]** | 1.8 [-0.8, 5.5] | 208 -> 1,072 |
| 5 pushes, CMA-ES | 2.4 [-0.2, 5.5] | 2.1 [-1.4, 6.3] | 1,520 -> 3,824 |
| 5 pushes, editor | -1.0 [-2.9, 1.1] | **-2.1 [-4.0, -0.4]** | 30 -> 2,334 |

Mixed. With CMA-ES & 2 pushes chosen pushes land closer, & not only because fewer objects were lost (*post hoc:* 1.7 cm [0.5, 3.1] without them). With the editor they land farther closed-loop. On tipping objects "5 pushes, CMA-ES" is worse with chosen pushes (**-5.3 [-9.4, -0.5]**). Three secondary comparisons on three classes: none is settled. The chooser is also handicapped on scans (see the rules).

### Objects that can tip (7)

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | median | within 2 cm | lost |
|---|---|---|---|---|---|---|---|---|
| truth, all known | 7.8 [1.9, 18.5] | 1.8 [1.0, 3.5] | 53% | 4% | 8.0 [1.1, 21.1] | 0.7 [0.4, 1.4] | 73% | 6% |
| truth, true robot | 28.1 [16.4, 39.5] | 10.2 [2.9, 16.3] | 24% | 21% | 26.8 [11.4, 45.5] | 2.2 [1.0, 12.1] | 49% | 24% |
| truth | 26.0 [17.5, 35.9] | 11.8 [7.9, 17.4] | 9% | 17% | 24.5 [13.6, 36.4] | 4.3 [3.3, 9.2] | 27% | 20% |
| truth, robot uncorrected | 27.2 [15.1, 42.0] | 14.1 [8.7, 19.4] | 4% | 17% | 29.5 [16.5, 43.6] | 9.0 [4.3, 15.9] | 17% | 24% |
| defaults | 51.3 [30.6, 75.8] | 31.0 [22.6, 100.0] | 0% | 36% | 60.0 [38.1, 84.2] | 100.0 [18.0, 100.0] | 3% | 51% |
| Part B | 31.6 [21.3, 45.8] | 18.1 [14.0, 27.0] | 4% | 19% | 32.9 [20.2, 47.9] | 15.4 [6.7, 24.7] | 11% | 24% |
| defaults + 5 CMA-ES | 30.3 [19.1, 43.1] | 11.2 [9.7, 18.0] | 9% | 21% | 32.3 [16.9, 49.6] | 5.1 [2.1, 12.3] | 30% | 29% |
| Part B + 5 CMA-ES | 30.9 [18.6, 44.0] | 9.4 [4.7, 19.0] | 13% | 24% | 33.8 [18.4, 49.6] | 3.6 [1.8, 22.1] | 39% | 31% |
| Part B + 5 editor | 37.5 [22.8, 51.1] | 12.9 [5.6, 28.8] | 11% | 30% | 35.4 [18.0, 51.9] | 4.8 [2.0, 47.5] | 29% | 31% |
| Part B + 5 CMA-ES, box | 38.5 [24.8, 53.0] | 15.0 [8.3, 31.1] | 10% | 30% | 39.1 [22.1, 56.2] | 8.9 [5.5, 100.0] | 17% | 34% |
| (not pushing at all) | 25.1 | 24.2 | 0% | 0% | 25.1 | 24.2 | 0% | 0% |

Knocked over, open-loop: every setting known 4% [0, 13], true numbers 17% [9, 27], Part B 19% [6, 37], Part B + 5 CMA-ES 24% [11, 39], defaults 31% [7, 61].

- **Not shown to beat leaving the object alone** (not pushing minus Part B + 5 CMA-ES: -5.8 cm [-19.3, 6.4]). Medians are far better than means: it lands well or it falls over.
- **With every setting known it works** (7.8 cm, median 1.8), so the failures come from the mismatch. Even the true robot & true numbers knock over 21%: here the surface settings matter most (**20.2 cm [10.0, 31.6]**).
- The scan helps more than for sliding objects: box minus scan **7.5 [4.3, 11.1]** for Part B + 5 CMA-ES, **12.2 [4.1, 19.2]** for the true numbers. Calibration from Part B is not shown to help (0.7 [-7.2, 7.7]).
- The pitcher base fails in every row (39 cm even with everything known).

### Objects that can roll (5)

Distance without the tilt rule, since turning over is how they move.

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | median | within 2 cm | lost |
|---|---|---|---|---|---|---|---|---|
| truth, all known | 3.2 [2.1, 4.6] | 1.9 [1.2, 2.5] | 52% | 0% | 5.2 [1.0, 13.0] | 0.7 [0.4, 1.5] | 72% | 2% |
| truth, true robot | 12.5 [9.2, 15.5] | 9.5 [7.1, 11.3] | 12% | 0% | 10.1 [3.8, 21.3] | 3.3 [1.8, 8.4] | 38% | 4% |
| truth | 19.1 [11.2, 32.9] | 13.3 [8.2, 19.5] | 4% | 4% | 12.6 [5.9, 24.8] | 5.7 [3.0, 7.4] | 20% | 6% |
| truth, robot uncorrected | 17.2 [12.5, 22.6] | 16.3 [12.5, 19.8] | 6% | 0% | 9.2 [6.5, 13.3] | 6.1 [4.7, 8.0] | 12% | 2% |
| truth, box | 36.1 [24.5, 53.9] | 23.4 [19.5, 54.6] | 0% | 10% | 36.3 [18.8, 57.7] | 16.3 [9.3, 50.5] | 12% | 22% |
| defaults | 52.5 [39.9, 64.4] | 35.5 [27.7, 68.4] | 0% | 26% | 64.7 [50.4, 78.6] | 89.3 [42.6, 100.0] | 0% | 44% |
| Part B | 16.6 [12.4, 19.7] | 15.7 [12.3, 19.0] | 6% | 0% | 11.9 [8.6, 15.1] | 11.3 [6.6, 14.2] | 6% | 0% |
| defaults + 5 CMA-ES | 24.8 [13.9, 37.4] | 15.2 [10.0, 24.4] | 0% | 6% | 21.1 [7.6, 38.4] | 9.3 [5.6, 18.0] | 12% | 10% |
| Part B + 5 CMA-ES | 20.6 [11.3, 32.6] | 12.9 [8.2, 20.1] | 8% | 2% | 17.3 [7.8, 33.2] | 6.6 [5.2, 15.3] | 18% | 6% |
| Part B + 5 editor | 22.1 [16.8, 30.5] | 19.1 [13.9, 21.2] | 0% | 2% | 21.2 [13.7, 32.7] | 11.4 [8.9, 13.9] | 4% | 4% |
| (not pushing at all) | 24.9 | 26.0 | 0% | 0% | 24.9 | 26.0 | 0% | 0% |

Turned by more than 30 degrees, open-loop: 56 to 84% of episodes, depending on the row.

- **Part B + 5 CMA-ES is not shown to beat not pushing** (4.4 cm [-8.5, 13.8]), nor Part B without test pushes (-4.0 [-15.0, 1.9]).
- *Post hoc,* the rows that do beat not pushing open-loop: every setting known (21.7 cm [19.5, 23.8]), the true robot (12.4 [8.8, 16.1]), 5 chosen pushes with CMA-ES (10.1 [7.3, 13.4]), Part B without test pushes (8.3 [5.7, 12.6]) & the true numbers with the robot uncorrected (7.8 [1.5, 12.8]). 5 of 17 rows on 5 objects, so a hint.
- The scan clearly beats the box: **3.7 [2.4, 4.9]** & **17.0 [11.7, 22.4]**. 5 objects: read this as a hint.

### The v1 set alone: the fairer check of Part B (7 sliding objects)

| planned with | open-loop mean, cm | median | within 2 cm | lost | closed-loop mean, cm | median | within 2 cm | lost |
|---|---|---|---|---|---|---|---|---|
| truth, all known | 1.0 [0.8, 1.4] | 0.7 [0.6, 0.8] | 91% | 0% | 2.1 [0.4, 4.9] | 0.3 [0.2, 0.4] | 93% | 1% |
| truth | 8.6 [7.1, 10.0] | 6.3 [3.8, 8.7] | 20% | 0% | 3.6 [2.4, 4.9] | 1.7 [1.2, 2.2] | 54% | 0% |
| defaults | 62.2 [47.1, 77.9] | 57.5 [31.6, 100.0] | 0% | 40% | 67.8 [52.6, 83.2] | 100.0 [46.0, 100.0] | 0% | 51% |
| Part B | 34.4 [19.1, 53.0] | 19.4 [10.4, 36.3] | 4% | 16% | 40.1 [20.4, 61.5] | 18.5 [3.2, 79.3] | 19% | 26% |
| defaults + 5 CMA-ES | 9.6 [5.1, 15.7] | 4.9 [2.4, 7.9] | 23% | 3% | 4.6 [2.4, 8.0] | 2.1 [1.0, 3.6] | 49% | 1% |
| Part B + 5 CMA-ES | 7.4 [5.1, 10.6] | 3.5 [2.7, 5.6] | 31% | 1% | 3.8 [1.5, 7.3] | 1.7 [1.1, 2.6] | 64% | 1% |
| Part B + 5 editor | 7.6 [4.7, 11.7] | 4.6 [3.2, 6.2] | 20% | 1% | 4.2 [2.1, 7.5] | 1.9 [1.2, 3.2] | 53% | 1% |
| (not pushing at all) | 24.0 | 23.2 | 0% | 0% | 24.0 | 23.2 | 0% | 0% |

| first | second | open-loop: first minus second, cm | closed-loop |
|---|---|---|---|
| Part B | Part B + 5 CMA-ES | **27.0 [12.9, 43.1]** | **36.3 [17.5, 57.6]** |
| defaults | defaults + 5 CMA-ES | **52.7 [40.7, 66.5]** | **63.2 [48.5, 78.4]** |
| defaults | Part B | **27.8 [9.6, 50.0]** | **27.7 [10.6, 49.4]** |
| defaults + 5 CMA-ES | Part B + 5 CMA-ES | 2.1 [-0.6, 5.2] | 0.8 [-0.0, 1.7] |
| Part B + 5 CMA-ES, robot uncorrected | Part B + 5 CMA-ES | **2.3 [1.0, 3.3]** | 0.8 [-0.9, 2.1] |
| Part B + 5 CMA-ES | truth | -1.1 [-3.4, 1.3] | 0.2 [-2.4, 3.8] |
| Part B + 5 CMA-ES, box | Part B + 5 CMA-ES | 2.8 [-1.4, 6.0] | **1.9 [0.8, 3.1]** |

Much the same picture, except that calibrating the robot is shown to help here (2.3 cm). Without pushing, Part B beats defaults but not doing nothing (34.4 against 24.0 cm). After pushing, its 2.1 cm lead is not shown.

### What each kind of mismatch costs (sliding objects, 2 draws each, mean open-loop / closed-loop, cm)

| reality | every setting known | true numbers, robot uncorrected | true numbers, robot calibrated | Part B + 5, uncorrected | Part B + 5, calibrated |
|---|---|---|---|---|---|
| no mismatch | 1.0 / 0.5 | 1.0 / 0.5 | 5.2 / 1.4 | 4.2 / 1.2 | 5.4 / 2.0 |
| robot only | 2.6 / 2.5 | 19.2 / 14.1 | 3.8 / 3.5 | 12.4 / 8.1 | 8.3 / 7.0 |
| surface only | 1.0 / 0.5 | 2.5 / 0.6 | 5.5 / 2.3 | 4.7 / 2.1 | 5.2 / 3.5 |
| robot & surface | 2.5 / 2.8 | 18.3 / 13.7 | 5.9 / 3.7 | 17.6 / 14.2 | 8.3 / 7.8 |

- **An uncorrected robot is the expensive one:** 2.6 -> 19.2 cm for the true numbers when the robot is far off. The surface alone costs 1.5 cm.
- **The robot calibration pays only when the robot is really off.** It saves 15.3 cm [13.1, 17.3] in "robot only", & where the robot was already right its error costs 4.2 cm [2.6, 6.0] (no mismatch) & 3.0 [1.4, 4.6] (surface only). That probably explains why question c is not shown for the main row over the random realities.
- **Light objects fall short under "robot only" even with everything known** (gelatin box, scissors, foam brick: up to 16 cm). Probably the planner's force limit, which scales with the object's weight & C6's light puck, cannot move a 0.3 kg pusher far enough; not checked.

### Spread over the 10 random realities, & the robot fits

| reality | pusher_mass, true -> fitted | pusher_damping, true -> fitted | force_gain, true -> fitted |
|---|---|---|---|
| random 0 | 0.21 -> 0.28 | 2.73 -> 2.25 | 0.77 -> 0.74 |
| random 1 | 0.11 -> 0.09 | 0.64 -> 1.67 | 0.82 -> 1.08 |
| random 2 | 0.19 -> 0.18 | 1.11 -> 1.10 | 1.23 -> 1.15 |
| random 3 | 0.23 -> 0.23 | 0.78 -> 0.89 | 0.78 -> 0.86 |
| random 4 | 0.17 -> 0.16 | 3.02 -> 3.50 | 1.16 -> 1.27 |
| random 5 | 0.05 -> 0.02 | 0.61 -> 1.40 | 0.85 -> 0.83 |
| random 6 | 0.10 -> 0.17 | 1.62 -> 1.07 | 1.13 -> 1.17 |
| random 7 | 0.08 -> 0.06 | 1.30 -> 2.69 | 1.20 -> 1.44 |
| random 8 | 0.38 -> 0.40 | 0.63 -> 0.98 | 1.11 -> 1.17 |
| random 9 | 0.08 -> 0.09 | 0.69 -> 1.48 | 0.86 -> 1.00 |
| no mismatch | 0.10 -> 0.09 | 1.00 -> 1.37 | 1.00 -> 1.07 |
| robot only | 0.30 -> 0.35 | 3.00 -> 3.48 | 0.80 -> 0.84 |
| surface only | 0.10 -> 0.07 | 1.00 -> 1.08 | 1.00 -> 0.90 |
| robot & surface | 0.30 -> 0.48 | 3.00 -> 4.36 | 0.80 -> 0.93 |

- **Mean open-loop error per reality** runs from 4.0 to 15.0 cm for the true numbers, 3.6 to 15.2 for Part B + 5 CMA-ES & 4.1 to 15.2 for the editor (sd 3.1 to 3.6 cm).
- *Update: C18 & C19 replace this robot calibration with a more accurate one for new work; over 40 fresh realities it lands 2 to 4 cm closer than the one used here.*
- **The robot calibration is not reliably better than none:** Part B + 5 CMA-ES is closer uncorrected in 3 of 10 realities, most in 5 & 6. *Post hoc,* resampling realities instead of objects gives the same verdicts on a, b, c & d; for e the box-minus-scan interval then just excludes 0 (3.1 [0.1, 6.8]).
- **The fits are loose** (gain up to 32% off, damping up to 2.6 times, pusher mass once 2.5 times), & the fitted pair can be wrong together & still explain the kit. They are blind to pusher friction, which `payoff/robot_cal.py` does not fit; "true robot" includes it.
- **Landing cost of the loose fit:** 4.5 cm [3.2, 5.9] with the true numbers, 2.8 cm [1.2, 4.6] with Part B + 5 CMA-ES (6.1 cm with the true robot).

### Does this support retraining the editor?

**No, not on this evidence.** Sliding objects, calibrated robot, 5 random pushes:

| | open-loop, cm | closed-loop, cm |
|---|---|---|
| Part B + 5, CMA-ES | 8.9 [5.8, 13.0] | 4.9 [1.8, 9.2] |
| Part B + 5, editor | 8.3 [6.1, 11.0] | 3.4 [2.1, 5.1] |
| the true numbers | 8.8 [7.5, 10.4] | 3.5 [2.5, 4.9] |
| CMA-ES minus editor | 0.6 [-2.3, 4.0] | 1.5 [-0.9, 5.1] |
| editor minus truth (*post hoc*) | -0.5 [-2.5, 1.6] | -0.1 [-1.4, 1.5] |

- **A calibrator that found the exact numbers would gain nothing we can show:** the editor already lands where the true numbers do; the interval allows at most 1.6 cm. For CMA-ES the gap is 0.1 cm, at most 3.7.
- **The rest is elsewhere.** The true numbers' 8.8 cm split into the robot fit's error 4.5, the surface 3.4 & a floor of 1.0.
- **Two caveats.** The true numbers are not a strict floor: in a wrong simulator, wrong numbers can compensate. *Post hoc,* Part B + 5 chosen CMA-ES lands 2.3 cm [0.7, 4.0] closer than the truth. & once the robot is right, better numbers might count again: CMA-ES is then 1.8 cm [-0.9, 5.0] behind the truth (closed-loop 1.8 [0.1, 4.2]).
- **Not tested:** the editor with the true robot, & an editor trained on scans or on these realities. This editor was trained on boxes. On tipping objects it trails the truth by 11.5 cm [0.6, 22.6] (*post hoc*), but there CMA-ES's gap is not shown.

The larger & better-supported target is the robot calibration. The decision is the owner's.

### What this corrects in Benchmark v1 & C12

- **"Planning fails even with the true numbers" (v1: 26.8 cm against 24.8 for not pushing) holds for the average, not for objects that slide.** In v1's own results the 7 of its objects that slide land 10.4 cm off with the true numbers, against 24.6 for not pushing; the other 7 land 43.3 cm off & supply 67 of the 68 lost episodes (*post hoc*, v2's classes on v1's saved results). In v2 the same 7 land 8.6 cm off (24.0 for not pushing). **v2 does not make the pooled number better:** averaged over all 14 with v1's rule, the true numbers land 26.4 cm off, not pushing 24.3.
- **"No row beats leaving the object where it is" (v1, C11, C12)** is wrong for sliding objects: all v2 rows but the two without test pushes from a guess (defaults, Part B) do. In C12's own results the scan-aware rows land 8.9 cm (truth) & 9.6 cm (Part B + 5 pushes) off on those 7. For tipping objects it stands, unless everything is known. For rolling ones it is mixed: 5 of 17 rows beat not pushing (*post hoc*), the main row is not shown to.
- **C12's "contact settings dominate"** was mostly the friction cone, a numerical choice (audit: 1.4 -> 10.2 cm on 9 objects). With the same cone everywhere, unknown surface settings cost the true numbers 1.5 cm (surface only) to 3.4 cm (random realities) on sliding objects. An uncorrected robot costs them 17 cm in the "robot only" case, whose offsets are large, & 3.0 cm more than a calibrated one over the random realities. For tipping objects the surface still costs 20 cm.
- **C12's "the shape does not clearly help" stands** for calibrated sliding objects (3.1 [-0.5, 6.6]); for tipping & rolling ones the scan now clearly beats the box.

### Limits & oddities

- 17, 7 & 5 objects, 1 draw per object & random reality; the tipping & rolling classes are too small to settle anything. Many secondary comparisons: single ones that just pass are not settled.
- **The "still moving after 5 s" column in the run's output is not usable.** Some objects at rest jitter in the simulator above the waiting threshold (dice, large marker, tuna can, foam brick, pudding box). Checked at rest on 6 objects in 4 realities: they drift 0.5 mm or less in 5 s, so scores should not be affected; the robot only waits longer.
- The class rule says what can happen. No sliding object was expected to tip, but the light spatula was lost in reality 3 by several rows, in one case even with everything known (closed-loop).
- Realities were chosen by us, not measured on a robot.

Reproduce (data under `data/`, not committed):

```
uv run python -m payoff.bench_v2 --classes      # objects & classes
uv run python -m payoff.bench_v2 --self-check   # no mismatch, true numbers: median 0.88 cm open, 0.31 closed
uv run python -m payoff.bench_v2                # ~35 min on 6 processes, + ~10 for the robot fits the first time
```

## C18: a more accurate robot calibration, from the robot's own motion (2026-12-21)

*Update: C19 (below) repeated the main comparison on 40 fresh realities. The new fit's gain is confirmed there, the guard did not help robots that are only nearly right, & the default is now the new fit without its surface settings.*

**The new fit finds the pusher & motor to about 3% instead of 6 to 33% (medians), & the whole pipeline (Part B + 5 pushes) lands 5.3 cm from the target instead of 7.9. But the test set beforehand is not fully passed: with the true object numbers the gain (5.9 to 4.1 cm) holds over objects & is not shown over the 10 realities. Where the robot was already right, a guard keeps the default settings & the calibration costs nothing, instead of 1.9 to 5.9 cm. The more precise fit needs more data than today's: joint encoders & a few free moves.**

Rules: `docs/c18_rules.md`, committed (`b778728`) before any held-out reality was used. Code: `payoff/robot_id.py`, `payoff/bench_c18.py`. One run at `dae274d`, 63 minutes on 4 processes, no crash fixes. *Post hoc* marks what is not in the rules.

### What was wrong with today's fit

Checked on the development realities (random 100 to 109). Today's score (mean squared path error, 1e-5 m²) at three places:

| | 10 random realities, range (median) |
|---|---|
| today's fit | 1.5 to 72.6 (5.7) |
| the true mass, damping & gain, the rest at C6's values | 8.0 to 256 (18.8) |
| every true setting | 1.4 to 1.9 (1.6) |

- **It could not have found the truth.** The three true settings score worse than its wrong ones in all 10, because pusher friction & the surface stay at C6's values & the fit bends the robot to make up for them.
- **The search also stops short.** With every setting true the score is lower than the fit's in all 10.
- **Information was not the main lack.** Near the truth, camera films alone would pin each robot setting to about 1 or 2% & the surface to 1 to 5% (from the slopes of the paths at the truth in 4 realities; optimistic, since it ignores how rough the score is). The good region is a narrow hole in a field of others: in the one reality checked, a local search started only 2% off did not get back.
- **Free moves give the ratios only,** as proposed: gain / mass & damping / mass to about 0.2%, & nothing about the common scale (0.5, 1 & 2 times all three look identical, a test checks it). Pushing objects of known mass gives the scale.

### The new fit

1. **More data:** the hand's position from joint encoders (0.5 mm noise per reading & per push, our assumption) during the kit pushes & 4 free moves. Kit pushes stay 3 objects x 5, but get 1.4 times harder when the object hardly moved (many of today's do not move it at all) & softer when it went too far.
2. **More settings:** pusher friction, contact softness & turning resistance too.
3. **A search built for the problem:** ratios from the free moves, then the one open scale on three shrinking grids with every kit object fitted separately, then a joint refinement. The sensors' noise is inflated at first, which smooths the score. 2.6 minutes per fit on one core; today's took 4.1.
4. **A guard:** C6's settings are kept if they explain the recordings about as well.

| error of a fitted setting, median (worst) | pusher mass | damping | motor gain | pusher friction | contact softness |
|---|---|---|---|---|---|
| today's fit | 31% (122%) | 33% (126%) | 6% (37%) | 39%, not fitted | 37%, not fitted |
| new fit | 3% (9%) | 3% (8%) | 3% (8%) | 1% (2%) | 10% (169%) |

10 held-out random realities, error as a factor. Turning resistance is not found (off by 2.3 times in the median, 25 times at worst).

### Landing: 17 sliding objects x 10 held-out random realities

Mean over 170 episodes, cm, with 95% intervals over objects & over realities. Lost counts 1 m.

| planned with | open-loop | over objects | over realities | median | lost | closed-loop | median | lost |
|---|---|---|---|---|---|---|---|---|
| true numbers, robot uncorrected | 14.0 | [12.8, 15.1] | [12.0, 16.1] | 14.7 | 0 | 7.5 | 6.4 | 1 |
| true numbers, today's fit | 5.9 | [5.1, 6.7] | [4.5, 7.3] | 4.4 | 0 | 3.6 | 1.6 | 2 |
| **true numbers, new fit** | **4.1** | [2.9, 5.8] | [2.9, 5.8] | 2.1 | 1 | 1.6 | 0.7 | 1 |
| true numbers, true robot | 3.0 | [2.3, 3.8] | [2.5, 3.5] | 1.3 | 0 | 1.5 | 0.5 | 1 |
| true numbers, every setting known | 1.1 | [0.9, 1.3] | [1.0, 1.3] | 0.8 | 0 | 0.7 | 0.2 | 0 |
| Part B + 5, robot uncorrected | 13.4 | [9.6, 18.0] | [11.0, 15.8] | 8.6 | 5 | 7.5 | 2.4 | 5 |
| Part B + 5, today's fit | 7.9 | [5.7, 10.6] | [6.2, 9.7] | 4.4 | 2 | 4.4 | 1.6 | 3 |
| **Part B + 5, new fit** | **5.3** | [3.7, 7.1] | [3.7, 7.3] | 2.0 | 1 | 2.9 | 0.7 | 2 |
| Part B + 5, true robot | 6.4 | [4.3, 8.9] | [5.0, 7.9] | 2.4 | 2 | 2.9 | 0.7 | 1 |

First minus second, cm (positive: the second lands closer; bold: both intervals exclude 0):

| first | second | open-loop | over objects | over realities | realities closer | closed-loop (objects) (realities) |
|---|---|---|---|---|---|---|
| **main:** true numbers, today's fit | new fit | 1.7 | [0.3, 2.8] | [-1.0, 4.1] | 7 of 10 | 2.0 [1.2, 3.3] [-0.2, 4.1] |
| **main:** Part B + 5, today's fit | new fit | **2.6** | [0.7, 4.5] | [0.2, 4.9] | 8 of 10 | 1.5 [-0.3, 3.8] [-0.5, 3.7] |
| true numbers, uncorrected | new fit | **9.8** | [8.0, 11.6] | [6.6, 13.0] | 10 of 10 | **5.9** [4.5, 7.2] [3.1, 8.6] |
| Part B + 5, uncorrected | new fit | **8.1** | [5.4, 11.4] | [5.4, 11.1] | 10 of 10 | **4.6** [1.9, 8.5] [1.6, 7.3] |
| true numbers, new fit | true robot | 1.2 | [-0.1, 2.6] | [-0.0, 2.9] | 6 of 10 | 0.2 [-1.5, 1.7] [-1.6, 2.0] |
| Part B + 5, new fit | true robot | -1.1 | [-2.5, 0.2] | [-3.3, 1.2] | 4 of 10 | 0.0 [-1.5, 1.3] [-1.9, 2.0] |

**Verdict by the rules**

- **Closer: not passed for the true numbers,** since the interval over realities includes 0. **Passed for Part B + 5 pushes,** the pipeline as it would be used, but only just.
- **Not harmful: passed.** The new fit lands closer than uncorrected in all 10 random realities, for both kinds of numbers, & exactly as uncorrected where nothing was wrong.

**What decides the first one** (*post hoc*, so it does not change the verdict): one episode, the bowl in reality 208, was lost with the new fit & counts 1 m. Without that reality the difference is 2.7 cm [2.2, 3.3] over objects & [1.0, 4.7] over realities. In that reality the scale is 8% too high & the contact softness half its true value; with the softness & turning resistance left at C6's values the bowl lands 7 cm off. Within 2 cm of the target: 22% of episodes with today's fit, 49% with the new one (Part B + 5: 28% & 50%). Conversely, resampling objects & realities together, neither main comparison is shown ([-1.9, 4.3] & [-1.1, 6.2]).

Today's fit did better here than in Benchmark v2 (5.9 against 8.8 cm) & in development (9.1), where the new fit's lead was 4.9 cm: these 10 realities were kinder to it. The new fit landed 4.2 cm off in development & 4.1 here.

### Where the robot was already right (4 draws x 17 objects, open-loop, cm)

| planned with | robot uncorrected | today's fit | new fit | new fit, no guard |
|---|---|---|---|---|
| true numbers | 1.0 | 6.9 | 1.0 | 5.5 |
| Part B + 5 | 5.0 | 6.9 | 5.0 | not run |

- **All of the safety comes from the guard.** Without it the new fit costs 4.5 cm [3.1, 6.2] over objects & [2.8, 7.1] over draws, not shown to be less than today's fit's 5.9.
- The guard chose rightly 14 out of 14 times, with a wide margin (the default robot explained the films 0.5 to 0.8 times as badly as the fit where nothing was wrong, 5 to 16 times where something was). It is judged on the fit's own recordings, not on held-out pushes.
- It helps this much only because the "right" robot equals C6's settings exactly, which no real one does. For a robot that is nearly right, the no-guard column is the honest number.
- That the default explains the films *better* than the fit shows the new search does not reach the best answer either.

### What each part is worth (true numbers, open-loop, cm; secondary)

First 5 random realities, 85 episodes:

| fit | lands | gain over the row above, over objects & realities | what it adds |
|---|---|---|---|
| today's | 6.6 | | |
| new search, camera only | 7.6 | -1.1 [-3.6, 0.7] [-4.7, 2.6] | better fitting & more settings, same recording |
| + encoders & free moves | 5.3 | 2.4 [0.6, 4.7] [-0.2, 4.9] | information |
| + kit pushes that adapt | 3.3 | **2.0** [1.1, 2.9] [0.4, 4.1] | information |

- **Better fitting alone is not shown to help.** On today's recording the new search finds pusher friction (11% off in the median) but not the damping (63% off). It has no free moves to separate the ratios, which is what it was built around, so a better camera-only search is not ruled out.
- **The gain shown comes with the extra information,** together with a search that uses it. Over all 10 realities adaptive pushes gain only 0.6 cm [-1.1, 1.8] [-1.5, 2.5]: not shown.
- **Fitting the surface does not pay:** leaving softness & turning resistance at C6's values after the fit gives 3.5 cm against 4.1 (-0.6 [-1.9, 0.4] [-1.9, 0.4], not shown either way). *Post hoc,* that version beats today's fit by 2.3 cm [1.5, 3.3] over objects & [0.6, 4.1] over realities. It was picked after seeing the result, so it needs fresh realities.

### Recommendation

- **Use the new fit as the default for new work,** where encoders & free moves can be assumed: it recovers the settings far better, helps the full pipeline & did no harm. Not because the landing gain is settled: it is about 2 cm, with an interval that nearly touches 0.
- **Next, if anyone returns to this:** fit the surface but do not pass it on, tested on fresh realities; & a finer search for the common scale, still 3% off in the median & 9% at worst.

### Limits

- The encoders' noise is assumed, & motion is taken as proportional to the motor's force: no stiction, lag or drift. Free moves are worth less on a robot that has those.
- The fit & reality share MuJoCo's equations & the kit's exact shape & mass.
- 10 realities, 1 draw each, all from Benchmark v2's ranges. Benchmark v2's rerun showed single rows moving by up to 2 cm between computers, about the size of the gains here, & this ran on one. Tipping & rolling objects were not run.
- The adaptive pushes differ from today's in force, direction & noise, so that comparison is not a clean twin.

Reproduce (needs Benchmark v2's meshes & estimates under `data/`; raw results in `data/c18/held_out/`, not committed):

```
uv run python -m payoff.bench_c18            # 63 min on 4 processes; picks up where it stopped
uv run python -m payoff.bench_c18 --report   # the tables only
```

## C19: the new robot calibration, confirmed on 40 fresh robots (2026-12-21)

*Update: C20 (below) replaces the search inside this calibration, as a correction; a gain over C19's is not shown.*

**The new robot fit lands closer than today's on 40 fresh random realities: 5.0 cm from the target instead of 9.1 with the true object numbers, & 6.3 instead of 8.4 with the whole pipeline (Part B + 5 pushes). C18's main comparison is confirmed for new robots; the objects are the same 17. By the rules, the default for new work is now the new fit with its two surface settings put back to C6's ("no-surface"). It wins by the rules' tie-break, not because it was shown to be better than the full new fit. For robots that are already within 10% of right, no benefit of any calibration is shown.**

Rules: `docs/c19_rules.md`, committed before any of these realities was fitted or run. Method unchanged from C18. One run at `bc0b3a7` on one 64-core Linux ARM machine (c8g.16xlarge): 100 fits & 850 episode jobs in 15 minutes, no crash fixes, nothing reused from C18. The coordinator recomputed the main numbers with separate code. *Post hoc* marks what is not in the rules.

### Landing: 17 sliding objects x 40 random realities

Mean over 680 episodes, cm. Lost counts 1 m. The rules report the interval that resamples objects & realities together for the comparisons further down; here the two are shown separately.

| planned with | open-loop | over objects | over realities | median | lost | closed-loop | median | lost |
|---|---|---|---|---|---|---|---|---|
| true numbers, robot uncorrected | 12.7 | [11.8, 13.7] | [11.4, 14.2] | 12.0 | 1 | 7.0 | 4.6 | 5 |
| true numbers, today's fit | 9.1 | [7.8, 10.3] | [7.9, 10.2] | 6.5 | 7 | 4.2 | 2.1 | 8 |
| true numbers, new fit | 5.0 | [4.3, 5.9] | [4.3, 5.7] | 2.5 | 2 | 1.8 | 0.9 | 2 |
| **true numbers, no-surface** | **5.4** | [4.5, 6.3] | [4.6, 6.3] | 2.3 | 3 | 2.0 | 0.8 | 3 |
| true numbers, true robot | 4.6 | [3.5, 5.8] | [3.8, 5.5] | 1.7 | 7 | 2.6 | 0.6 | 10 |
| Part B + 5, robot uncorrected | 10.9 | [9.3, 12.7] | [9.9, 12.0] | 8.0 | 5 | 6.4 | 2.4 | 12 |
| Part B + 5, today's fit | 8.4 | [6.7, 10.6] | [7.3, 9.7] | 4.9 | 8 | 4.7 | 1.5 | 13 |
| Part B + 5, new fit | 6.3 | [4.6, 8.5] | [5.6, 7.2] | 2.5 | 6 | 2.9 | 0.8 | 6 |
| **Part B + 5, no-surface** | **6.1** | [4.7, 7.9] | [5.2, 7.0] | 2.8 | 4 | 3.4 | 0.9 | 9 |
| Part B + 5, true robot | 7.4 | [5.1, 10.2] | [6.2, 8.5] | 2.6 | 10 | 3.9 | 0.8 | 12 |

First minus second, cm (positive: the second lands closer), with the interval that decides: 95%, objects & realities resampled together.

| first | second | numbers | open-loop | realities closer | closed-loop | verdict (open-loop) |
|---|---|---|---|---|---|---|
| **main:** today's fit | new fit | true | 4.0 [2.5, 5.8] | 34 of 40 | 2.4 [1.0, 4.2] | **closer** |
| | | Part B + 5 | 2.1 [0.5, 3.8] | 31 of 40 | 1.8 [0.5, 3.7] | |
| today's fit | no-surface | true | 3.7 [2.0, 5.5] | 33 of 40 | 2.2 [0.8, 4.0] | **closer** |
| | | Part B + 5 | 2.4 [0.7, 4.3] | 32 of 40 | 1.3 [-0.4, 3.3] | |
| new fit | no-surface | true | -0.4 [-1.8, 1.1] | 17 of 40 | -0.2 [-1.6, 1.1] | not shown |
| | | Part B + 5 | 0.3 [-1.2, 1.9] | 23 of 40 | -0.5 [-1.9, 0.6] | |
| uncorrected | no-surface | true | 7.3 [4.9, 9.7] | 37 of 40 | 5.0 [2.9, 7.3] | closer |
| | | Part B + 5 | 4.8 [2.9, 6.8] | 38 of 40 | 2.9 [1.0, 5.3] | |
| no-surface | true robot | true | 0.8 [-0.9, 2.2] | 24 of 40 | -0.6 [-2.6, 0.7] | not shown |
| | | Part B + 5 | -1.3 [-3.3, 0.3] | 14 of 40 | -0.4 [-2.5, 1.0] | |

- **The main comparison is confirmed,** by the strictest interval & for both kinds of numbers. For the true numbers the gain is larger than C18's 1.7 cm because today's fit did worse here (9.1 against 5.9), as in Benchmark v2 (8.8); the new fit did a little worse too (5.0 against 4.1).
- **No-surface against the full new fit is undecided.** The two are within 0.4 cm & the signs differ between the kinds of numbers. The rules pick no-surface because it passes on two fewer settings. C18's 0.6 cm in its favour did not repeat. Closed-loop, no-surface's gain over today's fit is not shown for Part B + 5; the full new fit's is.
- **Lost episodes are not what decides it.** Leaving out every pair with a lost episode, the gains are 3.4 & 1.8 cm (new fit), 3.1 & 2.0 (no-surface) (*post hoc*).
- **How often it lands well** (*post hoc*): within 2 cm in 14% of episodes with today's fit, 44% with no-surface & 56% with the true robot (true numbers); 24%, 39% & 41% for Part B + 5. Looking once in between: 48%, 78% & 86%; 60%, 75% & 79%.
- **The remaining gap to the true robot is not shown on random realities.** That row is no floor here: it keeps C6's surface, which is wrong in every random reality, & it lost more episodes than the fits (7 & 10). Its medians are lower or about equal.

### Robots that are nearly right (10 realities, 170 episodes)

Pusher mass, damping & gain each within 10% of C6's, everything else C6's. Open-loop, cm:

| planned with | uncorrected | today's fit | new fit | no-surface | true robot |
|---|---|---|---|---|---|
| true numbers | 5.8 | 5.2 | 4.5 | 3.8 | 1.1 |
| Part B + 5 | 6.7 | 7.0 | 6.8 | 6.7 | 5.6 |

Uncorrected minus each fit, both resampled together: today's 0.6 [-1.7, 3.1] & -0.3 [-3.3, 2.4]; new 1.3 [-1.0, 3.5] & -0.1 [-4.2, 3.2]; no-surface 2.1 [-0.4, 4.4] & -0.0 [-3.8, 3.4].

- **Harm: "not settled" for all three fits, none shown.** With Part B + 5 the intervals reach further below 0 than the 1 cm the rules allow. **No benefit is shown either.** With Part B + 5, uncorrected & all three fits land 6.7 to 7.0 cm off.
- **The guard kept C6's robot in 0 of 10.** That is right in the sense that the recordings do show a difference, but C18's "the calibration costs nothing where the robot was already right" holds only for a robot that equals C6's exactly. It does not carry over to real robots.
- **A robot only up to 10% off is already expensive:** 5.8 cm against 1.1 with the true robot & true numbers, a cost of 4.7 [3.0, 6.7] (*post hoc* interval). No-surface still leaves 2.6 [1.4, 4.2] of it, though its fitted mass, damping & gain are off by only 1% in the median (the new fit's own errors, 10% at worst). In `near 3`, the worst fit (10% off), it lands 6.9 cm off against 1.8 uncorrected.
- Closed-loop, the true numbers land 1.4 cm off uncorrected, 1.0 with no-surface & 0.6 with the true robot. Part B + 5 lands 3.3 to 4.0 cm off in every row. Lost: none with true numbers; with Part B + 5, 1 or 2 of 170 open-loop & 3 or 4 closed-loop.

### The fits, & the bad ones

| error of a fitted setting, median (worst) | pusher mass | damping | motor gain | pusher friction | contact softness |
|---|---|---|---|---|---|
| today's fit | 20% (310%) | 32% (569%) | 15% (57%) | 32%, not fitted | 41%, not fitted |
| new fit | 4% (63%) | 3% (51%) | 3% (54%) | 1% (5%) | 30% (217%) |

40 random realities, error as a factor. Turning resistance is off by 2.7 times in the median, 30 times at worst. One fit took 5.5 minutes (today's) & 3.5 (new) on this machine.

**The worst case is much worse than C18's** (9% there). The new fit's pusher mass is more than 10% off in 5 of 40 realities & more than 15% in 4: 300 (34%), 301 (30%), 305 (20%) & 331 (63%). In all four, damping & gain are wrong by about the same factor & all three are too low: it is the common scale that is missed. Today's fit is more than 15% off in 25 of 40.

Why, all *post hoc*:

- **All four have a heavy pusher,** 0.33 to 0.37 kg; the 30 realities under 0.25 kg are at most 11% off. A heavy pusher is slowed less by the kit's objects (0.25 to 0.67 kg), so the kit probably says less about the scale; not tested. Six other realities with a heavy pusher came out within 7%.
- **The search missed the truth; the recordings did not hide it.** Scoring the true settings on the same recordings (made again on the Mac, no fitting) gives 475 to 623 in every reality, against 556 to 2,089 for the fits. The truth explains the recordings better in 40 of 40, by 4.2 times in 331. C18 guessed this from its no-mismatch draws.
- **A bad fit partly gives itself away.** A good fit should score about 500, which is known without knowing the truth. The three worst fits all score above 1,600 (as does the worst nearly right one, `near 3`), but so do three fits that are 1 to 5% off (318, 322, 335). Searching again when the score is high is an obvious next step; not tried.
- **What it costs:** in those 4 realities the new fit lands 7.7 cm off with the true numbers against 4.7 in the other 36, about what today's fit does there (7.3); no-surface, the default, lands 9.1 cm off there against 5.0. With Part B + 5 no cost is visible (3.9 against 6.6), which fits the idea that calibrating the object makes up for a robot whose settings are all wrong by one factor. 4 realities are too few to be sure of either.

### The default from now on

`payoff.robot_id.robot_to_plan_with(sims, recorded, free)`: fit, guard, surface put back. It needs joint encoders & 4 free moves. Benchmark v2 & C18 keep their own rows & do not use it.

### Limits

- **New robots, not new objects:** the 17 objects are Benchmark v2's & C18's. Tipping & rolling objects were not run.
- The realities come from the ranges the method was developed on, & share MuJoCo's equations with the fit. Encoder noise is assumed; no stiction, motor lag or drift.
- 10 nearly right robots are too few to settle harm.
- Two candidates had a chance to replace today's fit, with no correction for that; both passed.
- One draw per object & reality, one machine.

Reproduce (needs `data/bench_v1/meshes`, `data/bench_v1/part_b` & `data/payoff/part_b_ycb`; raw results in `data/c19/`, not committed):

```
uv run python -m payoff.bench_c18 --confirm --processes 64   # 15 min on 64 cores; picks up where it stopped
uv run python -m payoff.bench_c18 --confirm --report         # the tables & the decision only
```


## C20: a better search for the robot's overall scale (2026-12-21)

**The new search becomes the default for new work, as a correction only: over 40 fresh random robots a smaller scale error is not shown (0.029 against 0.034), & neither is a closer landing.** For 20 fresh robots within 10% of right the scale error does shrink (0.020 against 0.048), but by the rules that decides nothing. One random robot came out much worse than with the old search: 25% too light.

Rules: `docs/c20_rules.md`, committed before any of these realities was touched. Run at `f402a6d` on one 64-core Linux ARM machine (c8g.16xlarge). **One restart:** with 64 processes the machine ran out of memory (about 2.3 GB per process) & killed 34 of them; the 52 finished fits were kept & the other 68 run with 42 processes. No code changed & every fit has its own fixed seed. The coordinator recomputed the main numbers with separate code. *Post hoc* marks what is not in the rules.

**What changed in the search.** (1) The free moves were read with the pusher's mass held at 0.1 kg, so a heavy pusher with a weak motor hit the gain's lower limit; now the gain is held instead. (2) The scale was tried on a grid with each kit object fitted alone & roughly; now the scale & all objects are searched together.

### Main: size of the scale error, |ln(fitted / true pusher mass)|

| realities | search | mean | median | worst | more than 10% off |
|---|---|---|---|---|---|
| 40 random | C19's | 0.034 | 0.025 | 0.123 | 3 |
| | **C20's** | **0.029** | 0.014 | 0.284 | 1 |
| 20 nearly right | C19's | 0.048 | 0.033 | 0.207 | 3 |
| | **C20's** | **0.020** | 0.016 | 0.050 | 0 |

C19's minus C20's, 95% over realities: random 0.005 [-0.014, 0.020], smaller in 23 of 40; nearly right 0.028 [0.009, 0.052], smaller in 14 of 20.

- **C19's search did well on this draw:** 3 of 40 over 10% off & none over 13%, against 5 of 40 & up to 63% in C19. There was little to repair.
- **The limit (1) was never hit here** (*post hoc*): no reality had gain / mass below 3 per kg. So this run says nothing about that part of the fix; the evidence is C19's bad robots, on which it was developed.
- **The bad one, random 400** (*post hoc*): mass, damping & gain are all about 25% too low, a missed scale again. Its score (694) looks good, so a high score is no reliable alarm. The old search was 5% off there & scored better (673).
- **Taking the better-scoring of both searches** (*post hoc*, not adopted): 0.023 on the random robots with 1 of 40 over 10% off & 0.021 on the nearly right ones. It repairs random 400. It would need its own fresh test.
- C20's score is lower in 33 of 40 & 16 of 20 (medians 746 against 845 & 932 against 1,101).
- **It costs more:** 8.2 minutes per random fit in the median against 3.4, on a crowded machine, & much more memory.

### Second: landing, 17 sliding objects

Open-loop mean, cm (closed-loop in brackets). Lost counts 1 m.

| planned with | random, true numbers | random, Part B + 5 | nearly right, true numbers | nearly right, Part B + 5 |
|---|---|---|---|---|
| uncorrected | 13.7 (7.7) | 10.9 (6.0) | 7.2 (1.9) | 5.7 (2.6) |
| C19's default | 4.9 (1.7) | 6.1 (3.4) | 5.1 (1.5) | 5.8 (3.0) |
| **new default** | **4.0 (1.8)** | **6.3 (3.5)** | **3.8 (1.1)** | **5.7 (2.6)** |
| true robot | 4.2 (1.7) | 5.8 (2.7) | 1.1 (0.6) | 6.6 (3.7) |
| C19's minus new, objects & realities together | 0.9 [-0.3, 2.3] | -0.2 [-2.1, 1.6] | 1.3 [-0.8, 3.5] | 0.1 [-1.9, 1.9] |

- **C19's default against the new one: not shown,** in both groups, as the rules expected.
- **Calibrating at all is confirmed once more** on fresh random robots: both defaults land closer than uncorrected, by 8.8 & 9.7 cm (true numbers) & 4.8 & 4.6 (Part B + 5).
- **Nearly right robots:** with Part B + 5 all rows but the true robot are 5.7 to 5.8 cm off, so calibrating shows no benefit there. With true numbers the new default beats uncorrected by 3.4 [0.9, 6.3] but still leaves 2.7 [1.6, 4.4] to the true robot.

### Limits

As in C19: the same 17 objects, MuJoCo on both sides, ideal encoders but for noise. Adopting without proof was fixed in the rules beforehand, because the old limit is a plain fault that strikes about 1 random robot in 10.

Reproduce (data as in C19; raw results in `data/c20/`, not committed):

```
uv run python -m payoff.bench_c18 --search --fits-only --processes 42   # about 2.3 GB of memory per process
uv run python -m payoff.bench_c18 --search --processes 64               # the episodes, then the tables
```

## A22: can the editor work on a gantry rig with a force sensor? (simulated rig) (2026-12-21)

**With a force sensor the editor recovers mass & friction to about 1.5 to 4% when its simulator matches the rig, & fails the 10% bar in every cell where it doesn't.** Without the sensor, mass stays about 31% off. The slowest sensor (80 readings a second) & the gentlest gantry (0.5 m/s^2) are already enough in the matched world. But with a softer spring, a 3% force scale error & a 10 ms clock delay, no method tried gets both numbers within 10% (CMA-ES was not run with those alone), & the force reading makes friction *worse* than having no sensor. The rig is not ruled out; its spring & timing must be known before this editor is trusted on it. Everything here is simulated; no rig exists yet.

Rules: `docs/a22_rules.md` (last changed in commit 27ffe35, before any code or training). Code (commit 52db4bc, before the run): `payoff/gantry.py` (the rig), `payoff/a22_editor.py` (editors, CMA-ES, hand formula), `payoff/bench_a22.py` (steps & scoring), `tests/test_a22.py`.

### Setup

- **Rig:** a rod on a carriage follows a commanded path & pushes a box 10 cm, 5 pushes per calibration; the spring between carriage & rod is the force sensor. Unknown: friction 0.1 to 1.2, mass 0.05 to 1 kg, center of mass x & y.
- **Editors:** E0 (no force), E80, E320 & E1000 (readings a second), each trained on the same 200,000 simulated pairs, 30 epochs, one seed. None saw the contact gap or the rig faults.
- **Test:** 500 objects, the same in every cell, first guess drawn independently of the truth. *Contact gap*: C10's contact change. *Rig faults*: spring 2,500 N/m instead of 5,000, force read 3% high, force clock 10 ms late. CMA-ES on the first 100 objects, same & both only.
- **The one run:** no crashes, no fixes. Generation 81.9 min on 22 processes (1 push redrawn, 0 objects dropped), training 144 min on the RTX 5060 Ti, scoring 112.5 min. No scored push was redrawn. At 3 m/s^2 the hand formula had no speeding-up frames for 3 objects.

```
uv run python -m payoff.bench_a22 generate
uv run python -m payoff.bench_a22 train
uv run python -m payoff.bench_a22 score
```

### Results (columns: reality, acceleration in m/s^2)

Median error, %, friction / mass (bold: both at most 10%):

| row | same, 0.5 | same, 1 | same, 3 | contact gap, 0.5 | contact gap, 1 | contact gap, 3 | rig faults, 0.5 | rig faults, 1 | rig faults, 3 | both, 0.5 | both, 1 | both, 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first guess | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 | 62.1 / 64.9 |
| middle | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 | 56.1 / 62.1 |
| E0 | 14.9 / 31.8 | 14.4 / 31.8 | 9.0 / 31.2 | 47.8 / 52.4 | 48.3 / 50.9 | 45.6 / 50.4 | 17.3 / 45.4 | 17.3 / 43.2 | 9.9 / 43.9 | 51.6 / 46.2 | 47.5 / 44.1 | 44.8 / 45.3 |
| E80 | **3.2 / 3.7** | **2.5 / 2.5** | **2.5 / 2.5** | 11.1 / 11.3 | 11.0 / 9.4 | 11.5 / 7.9 | 29.6 / 24.6 | 26.9 / 21.0 | 25.9 / 19.5 | 31.4 / 31.2 | 21.4 / 23.2 | 17.1 / 18.8 |
| E320 | **2.2 / 2.3** | **1.5 / 1.6** | **1.5 / 1.5** | 11.3 / 10.5 | 13.3 / 9.9 | 13.0 / 7.2 | 33.7 / 24.6 | 29.5 / 19.6 | 21.2 / 15.6 | 30.6 / 27.6 | 19.8 / 19.9 | 13.6 / 15.0 |
| E1000 | **2.1 / 2.3** | **1.4 / 1.5** | **1.4 / 1.5** | 11.8 / 10.3 | 13.5 / 9.9 | 13.3 / 7.2 | 35.3 / 23.8 | 29.9 / 19.1 | 20.2 / 15.3 | 30.4 / 26.8 | 18.3 / 18.3 | 13.6 / 14.7 |
| CMA-ES | **5.6 / 4.5** | **4.8 / 4.3** | **3.8 / 3.4** | - | - | - | - | - | - | 35.1 / 35.4 | 32.5 / 29.6 | 39.2 / 41.6 |
| hand formula | 23.0 / 23.9 | 20.4 / 20.1 | 25.2 / 26.2 | 32.9 / 31.4 | 29.0 / 23.0 | 31.9 / 25.2 | 32.8 / 39.2 | 33.6 / 38.6 | 38.9 / 44.4 | 25.7 / 27.0 | 21.6 / 28.9 | 26.8 / 41.1 |

Worst tenth, %, friction / mass:

| row | same, 0.5 | same, 1 | same, 3 | contact gap, 0.5 | contact gap, 1 | contact gap, 3 | rig faults, 0.5 | rig faults, 1 | rig faults, 3 | both, 0.5 | both, 1 | both, 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first guess | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 | 302.9 / 314.2 |
| middle | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 | 185.6 / 201.5 |
| E0 | 42.3 / 102.2 | 47.2 / 101.0 | 30.1 / 102.7 | 366.8 / 85.9 | 330.6 / 84.7 | 301.9 / 86.7 | 49.8 / 159.3 | 52.5 / 155.6 | 36.2 / 153.2 | 357.8 / 100.0 | 325.5 / 103.7 | 289.1 / 111.7 |
| E80 | 11.9 / 12.1 | 10.6 / 9.8 | 10.5 / 9.7 | 29.0 / 28.7 | 26.5 / 24.7 | 24.9 / 21.0 | 77.4 / 46.2 | 61.7 / 38.1 | 78.8 / 40.4 | 96.8 / 54.4 | 61.1 / 41.9 | 60.7 / 40.4 |
| E320 | 8.8 / 9.1 | 6.2 / 6.2 | 5.9 / 5.4 | 28.9 / 28.8 | 26.6 / 24.1 | 24.4 / 19.4 | 72.5 / 42.1 | 56.2 / 34.5 | 59.5 / 35.8 | 82.5 / 48.7 | 49.4 / 38.5 | 42.7 / 36.0 |
| E1000 | 8.7 / 8.3 | 5.8 / 6.0 | 5.2 / 5.6 | 28.4 / 29.5 | 26.9 / 25.3 | 24.6 / 19.6 | 72.5 / 40.4 | 54.2 / 32.9 | 60.9 / 36.4 | 83.4 / 48.7 | 50.0 / 37.1 | 43.3 / 35.0 |
| CMA-ES | 25.8 / 33.4 | 24.6 / 29.5 | 25.8 / 35.3 | - | - | - | - | - | - | 101.1 / 108.6 | 180.2 / 85.8 | 287.9 / 95.0 |
| hand formula | 83.2 / 93.6 | 68.0 / 89.9 | 51.9 / 73.4 | 67.9 / 102.2 | 60.5 / 86.7 | 55.2 / 63.8 | 158.5 / 92.8 | 159.1 / 91.6 | 235.9 / 92.8 | 82.3 / 91.9 | 110.5 / 89.9 | 193.2 / 92.2 |

Friction x mass, median error, %:

| row | same, 0.5 | same, 1 | same, 3 | contact gap, 0.5 | contact gap, 1 | contact gap, 3 | rig faults, 0.5 | rig faults, 1 | rig faults, 3 | both, 0.5 | both, 1 | both, 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first guess | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 | 80.3 |
| middle | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 | 66.6 |
| E0 | 25.8 | 26.5 | 27.5 | 41.2 | 43.3 | 39.6 | 51.8 | 55.5 | 47.8 | 40.5 | 38.0 | 39.4 |
| E80 | 1.4 | 1.3 | 1.5 | 5.9 | 7.3 | 7.8 | 4.1 | 4.1 | 4.4 | 8.2 | 6.5 | 6.5 |
| E320 | 1.2 | 1.2 | 1.1 | 6.3 | 7.4 | 8.0 | 3.3 | 4.5 | 5.2 | 6.6 | 5.7 | 5.8 |
| E1000 | 1.3 | 1.2 | 1.0 | 6.2 | 7.3 | 7.8 | 4.2 | 5.0 | 5.6 | 6.2 | 5.7 | 5.9 |
| CMA-ES | 1.7 | 1.9 | 2.2 | - | - | - | - | - | - | 8.2 | 10.2 | 8.5 |
| hand formula | 13.4 | 13.3 | 12.9 | 21.3 | 21.8 | 21.7 | 15.3 | 16.1 | 16.5 | 22.3 | 23.6 | 25.4 |

Center of mass, median error, mm:

| row | same, 0.5 | same, 1 | same, 3 | contact gap, 0.5 | contact gap, 1 | contact gap, 3 | rig faults, 0.5 | rig faults, 1 | rig faults, 3 | both, 0.5 | both, 1 | both, 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first guess | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 | 17.6 |
| middle | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 |
| E0 | 0.9 | 0.9 | 0.8 | 7.5 | 7.7 | 7.3 | 0.9 | 1.0 | 0.8 | 7.8 | 7.6 | 7.4 |
| E80 | 1.0 | 0.9 | 1.0 | 9.4 | 9.5 | 9.4 | 2.1 | 1.9 | 2.0 | 8.1 | 8.2 | 8.2 |
| E320 | 0.9 | 0.9 | 0.9 | 9.5 | 9.8 | 9.7 | 2.6 | 2.5 | 2.4 | 8.0 | 8.2 | 8.3 |
| E1000 | 0.9 | 0.9 | 0.9 | 9.5 | 9.7 | 9.6 | 2.7 | 2.5 | 2.2 | 8.2 | 8.1 | 7.9 |
| CMA-ES | 0.9 | 0.8 | 0.8 | - | - | - | - | - | - | 10.1 | 10.3 | 10.1 |
| hand formula | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 |

Position on 10 held-out pushes per object, median error, mm:

| row | same, 0.5 | same, 1 | same, 3 | contact gap, 0.5 | contact gap, 1 | contact gap, 3 | rig faults, 0.5 | rig faults, 1 | rig faults, 3 | both, 0.5 | both, 1 | both, 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first guess | 13.78 | 13.85 | 14.11 | 18.55 | 18.12 | 18.28 | 13.82 | 13.81 | 14.00 | 18.22 | 17.83 | 18.11 |
| middle | 10.30 | 10.12 | 10.70 | 16.66 | 16.39 | 16.15 | 10.14 | 10.33 | 10.52 | 16.11 | 16.03 | 15.73 |
| E0 | 0.99 | 1.08 | 1.05 | 11.90 | 11.55 | 11.51 | 0.99 | 1.05 | 1.09 | 11.85 | 11.52 | 11.30 |
| E80 | 0.96 | 0.99 | 1.00 | 11.99 | 11.76 | 11.58 | 1.69 | 1.53 | 1.99 | 11.68 | 11.67 | 11.39 |
| E320 | 0.94 | 0.97 | 0.97 | 12.00 | 11.84 | 11.73 | 1.85 | 1.73 | 1.84 | 11.89 | 11.63 | 11.48 |
| E1000 | 0.93 | 0.98 | 1.00 | 11.96 | 11.82 | 11.68 | 1.97 | 1.82 | 1.82 | 11.78 | 11.35 | 11.41 |
| CMA-ES | 0.95 | 0.88 | 0.96 | - | - | - | - | - | - | 12.70 | 12.73 | 12.06 |
| hand formula | 11.05 | 10.67 | 10.87 | 16.65 | 16.57 | 16.73 | 11.52 | 11.74 | 11.78 | 16.11 | 15.67 | 15.78 |

Paired error ratios, friction; mass (below 1: the first is closer) [95% bootstrap over objects]. They are exp(mean difference of |log error|), so they sit nearer 1 than the ratio of the medians:

| reality, acceleration | E80 / E0 | E320 / E80 | E1000 / E320 | E80 / CMA-ES | E80 / hand formula |
|---|---|---|---|---|---|
| same, 0.5 | 0.87 [0.86, 0.88]; 0.69 [0.67, 0.71] | 0.99 [0.98, 0.99]; 0.99 [0.98, 0.99] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.00] | 0.94 [0.91, 0.97]; 0.95 [0.92, 0.97] | 0.72 [0.70, 0.75]; 0.59 [0.55, 0.63] |
| same, 1 | 0.86 [0.85, 0.87]; 0.68 [0.66, 0.70] | 0.98 [0.98, 0.99]; 0.99 [0.98, 0.99] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.00] | 0.92 [0.86, 0.97]; 0.92 [0.87, 0.97] | 0.76 [0.74, 0.78]; 0.65 [0.61, 0.69] |
| same, 3 | 0.91 [0.90, 0.92]; 0.68 [0.66, 0.70] | 0.98 [0.98, 0.99]; 0.98 [0.98, 0.99] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.00] | 0.92 [0.87, 0.97]; 0.91 [0.84, 0.96] | 0.74 [0.73, 0.76]; 0.72 [0.69, 0.75] |
| contact gap, 0.5 | 0.59 [0.56, 0.62]; 0.54 [0.52, 0.57] | 1.01 [1.00, 1.02]; 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.00] | - | 0.71 [0.68, 0.73]; 0.71 [0.68, 0.75] |
| contact gap, 1 | 0.60 [0.57, 0.63]; 0.54 [0.51, 0.56] | 1.02 [1.01, 1.03]; 0.99 [0.99, 1.00] | 1.00 [1.00, 1.01]; 1.00 [1.00, 1.01] | - | 0.76 [0.74, 0.78]; 0.77 [0.74, 0.81] |
| contact gap, 3 | 0.63 [0.60, 0.66]; 0.53 [0.50, 0.55] | 1.01 [1.00, 1.02]; 0.99 [0.98, 0.99] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.01] | - | 0.76 [0.74, 0.77]; 0.81 [0.78, 0.84] |
| rig faults, 0.5 | 1.09 [1.06, 1.11]; 0.84 [0.81, 0.88] | 1.02 [1.01, 1.03]; 0.99 [0.98, 1.00] | 1.00 [0.99, 1.01]; 0.99 [0.99, 1.00] | - | 0.87 [0.84, 0.91]; 0.58 [0.54, 0.63] |
| rig faults, 1 | 1.04 [1.02, 1.06]; 0.80 [0.77, 0.83] | 1.01 [1.00, 1.02]; 0.98 [0.97, 0.99] | 0.99 [0.99, 1.00]; 0.99 [0.98, 0.99] | - | 0.86 [0.82, 0.89]; 0.54 [0.49, 0.58] |
| rig faults, 3 | 1.15 [1.12, 1.17]; 0.80 [0.77, 0.83] | 0.95 [0.93, 0.97]; 0.96 [0.94, 0.98] | 0.99 [0.99, 1.00]; 0.99 [0.99, 1.00] | - | 0.81 [0.78, 0.84]; 0.47 [0.43, 0.50] |
| both, 0.5 | 0.71 [0.67, 0.75]; 0.82 [0.78, 0.87] | 0.97 [0.96, 0.99]; 0.95 [0.94, 0.96] | 1.00 [1.00, 1.01]; 0.99 [0.98, 1.00] | 0.82 [0.74, 0.91]; 0.88 [0.78, 0.98] | 0.96 [0.92, 0.99]; 0.78 [0.73, 0.84] |
| both, 1 | 0.66 [0.63, 0.69]; 0.74 [0.70, 0.78] | 0.97 [0.96, 0.98]; 0.96 [0.95, 0.97] | 1.00 [0.99, 1.00]; 0.98 [0.98, 0.99] | 0.75 [0.67, 0.84]; 0.75 [0.65, 0.84] | 0.92 [0.89, 0.94]; 0.67 [0.62, 0.72] |
| both, 3 | 0.67 [0.64, 0.70]; 0.69 [0.66, 0.72] | 0.95 [0.94, 0.97]; 0.96 [0.94, 0.97] | 1.00 [0.99, 1.00]; 0.99 [0.99, 1.00] | 0.70 [0.63, 0.76]; 0.66 [0.59, 0.75] | 0.83 [0.81, 0.86]; 0.51 [0.48, 0.55] |

Can the object coast (acceleration above friction x g)? At 3 m/s^2, median error, %, friction / mass (at 0.5 none can & at 1 only one object):

| reality | row | can coast (n 237) | cannot coast (n 263) |
|---|---|---|---|
| same | E0 | 5.9 / 40.8 | 12.3 / 25.6 |
| same | E80 | 1.8 / 1.7 | 3.2 / 3.4 |
| same | E320 | 1.2 / 1.1 | 2.1 / 2.1 |
| contact gap | E0 | 78.8 / 63.5 | 33.7 / 45.1 |
| contact gap | E80 | 9.8 / 6.2 | 12.9 / 10.2 |
| contact gap | E320 | 12.0 / 6.3 | 14.4 / 8.7 |
| rig faults | E0 | 5.6 / 35.5 | 14.2 / 57.1 |
| rig faults | E80 | 25.3 / 18.1 | 26.8 / 22.0 |
| rig faults | E320 | 17.1 / 12.2 | 28.2 / 21.0 |
| both | E0 | 88.6 / 55.7 | 36.3 / 37.6 |
| both | E80 | 13.1 / 12.0 | 21.6 / 25.1 |
| both | E320 | 9.8 / 10.0 | 20.1 / 22.5 |

### Verdict (rules fixed before the run)

- **(i) Does the force reading matter? Yes in "same",** for friction & mass at every acceleration. Also yes for both with the contact gap & with both changes. With the rig faults alone it is yes for mass, but for friction E80 is *worse* than E0 at every acceleration (1.04 to 1.15, intervals above 1).
- **(ii) What gantry is needed? 0.5 m/s^2,** the lowest tested, for each of E80, E320 & E1000.
- **(iii) Which sensor is needed? 80 readings a second:** an HX711 set to 80 Hz is enough. E320 is a little closer (medians about 1.5 against 2.5% at 1 & 3 m/s^2); E1000 adds almost nothing over E320 in "same".
- **(iv) Does it survive a real rig's faults? No:** not good enough with the contact gap, the rig faults or both, at any acceleration, for any editor. The contact gap is a near miss (E80 at 1 m/s^2: 11.0 / 9.4%). No claim about the real rig either way.
- **(v) Editor against CMA-ES: E80 better** for friction & mass in all six cells where both ran, with 6 worlds instead of 608.

(ii) is not "none tested", so the rule's advice against building the rig does not apply.

### What this shows

- **The sensor buys mass.** Without it mass is about 31% off in "same" at any acceleration, though friction reaches 9% at 3 m/s^2, where some objects coast.
- **The rig faults mostly spoil the split between mass & friction, not their product.** With rig faults alone E80's product is 4.1 to 4.4% off while friction is 26 to 30% & mass 20 to 25% off. The product comes from the steady force; the split comes from the short speeding-up part, where stiffness & timing act. A 3% scale error looks too small to do this alone, so the spring or the delay is the likely cause. The three faults were not tested apart, so this is a guess.
- **With both changes, harder acceleration helps:** E80 goes from 31.4 / 31.2% at 0.5 m/s^2 to 17.1 / 18.8% at 3, though "same" shows no need for it.
- **Better numbers did not mean better predictions here.** In "same", E0 predicts held-out pushes as closely as E80 (about 1 mm) despite its 31% mass error: on a path-driven rig mass hardly changes where the object ends up. With the contact gap every editor is about 12 mm off.
- **The hand formula is not enough:** 20 to 26% off even in "same". The rod's friction presses the box down, which raises the steady force. In "both" at 0.5 m/s^2 its median friction error is below E80's (25.7 against 31.4%), though the paired ratio still favors E80.

### Limits

- **The simulated forces have not settled at the timestep used.** The rules' check moved it from 0.001 to 0.0005 s, as fixed. Halving it again still changed some force frame by more than 0.02 N in 70 to 97% of pushes (median largest change 0.04 to 0.10 N, by sensor rate) & the pose by a median 0.54 mm. The box rattles on its four corners; straight, centered pushes do settle. "Same" uses one timestep on both sides, so it does not feel this; a real rig would.
- **Choices the rules left open:** the rod is modelled as a ball of its radius at the contact height, & its contact is stiffer than MuJoCo's default (`TIP_SOLREF`).
- One seed per editor. One size of each fault, & only together. CMA-ES on 100 objects, so its medians are not over the same objects as the editors' (the paired ratios are).
- The rest is in the rules: the engraver's acceleration & push force are unknown; no force limit, belt resonance, stepper vibration, or gap or preload at the start; boxes only, up to 1 kg.

### What this suggests next

1. **Test the faults one at a time** (spring, scale, delay), under new rules, to learn which one the real rig must measure & how closely.
2. **On the real rig, measure the spring's stiffness & the delay between force & camera first,** & put both in the simulator (A19's lesson: fix the robot's settings before calibrating objects). Whether that restores the accuracy is not tested.
3. Use the highest acceleration the engraver allows, & keep 320 readings a second if the amplifier is already bought.

## A23: which rig fault breaks the force-reading editor, & how closely must it be known? (simulated rig) (2026-12-22)

**The force clock's delay does it. Force & camera must agree in time to about 2 ms; the spring barely matters & the scale needs to be good to about 3%.** A 10 ms delay alone puts the 80-a-second editor's friction 24 to 30% & mass 20 to 25% off, about as bad as all three of A22's faults together. With the delay taken out & the other two left in, it is back within 10% at every acceleration (5 to 8% off). Everything here is simulated, without a contact gap; no rig exists yet.

Rules: `docs/a23_rules.md` (commit 1a25f72, before any code or scoring). Code: `payoff/bench_a23.py`, `tests/test_a23.py` (commit ed4921e, before the run). A22's rig, trained editors, 500 objects & random streams, unchanged; no training. One run, 67.7 min on 22 processes, no crashes or fixes, no pushes redrawn. The 9,000 answers A22 also has came out identical.

```
uv run python -m payoff.bench_a23 score    # needs checkpoints/a22_*.pt
```

### Results (columns: editor, acceleration in m/s^2)

The editor's simulator always has a 5,000 N/m spring, scale 1 & no delay, except in "told", where it has the rig's true three values. "All" is 2,500 N/m, 1.03 & 10 ms. Delay in ms, positive when the force clock runs behind the camera's. Median error, %, friction / mass (bold: both at most 10%):

| condition | E80, 0.5 | E80, 1 | E80, 3 | E320, 0.5 | E320, 1 | E320, 3 |
|---|---|---|---|---|---|---|
| same | **3.2 / 3.7** | **2.5 / 2.5** | **2.5 / 2.5** | **2.2 / 2.3** | **1.5 / 1.6** | **1.5 / 1.5** |
| spring 2500 | **7.8 / 8.4** | **5.3 / 5.6** | **5.5 / 4.9** | **6.6 / 7.6** | **4.4 / 4.7** | **3.6 / 3.7** |
| spring 3500 | **5.5 / 5.6** | **3.3 / 3.7** | **4.1 / 3.9** | **3.7 / 4.4** | **3.0 / 3.2** | **2.5 / 2.3** |
| spring 4250 | **4.1 / 4.5** | **3.1 / 2.9** | **3.1 / 2.9** | **2.7 / 3.3** | **1.9 / 2.1** | **1.8 / 1.9** |
| spring 5750 | **3.6 / 3.9** | **3.2 / 3.2** | **3.3 / 3.1** | **2.6 / 2.7** | **1.8 / 1.8** | **1.9 / 2.0** |
| spring 7500 | **5.0 / 4.9** | **4.2 / 4.1** | **4.5 / 4.5** | **3.4 / 4.0** | **2.8 / 3.5** | **2.6 / 2.8** |
| spring 10000 | **6.4 / 6.4** | **6.0 / 5.8** | **6.1 / 5.8** | **5.9 / 6.5** | **5.0 / 5.8** | **3.3 / 3.9** |
| scale 0.90 | 4.4 / 11.7 | 3.3 / 11.0 | 3.3 / 10.6 | 3.4 / 12.1 | 2.8 / 11.6 | 2.4 / 10.8 |
| scale 0.97 | **3.6 / 5.2** | **2.7 / 3.9** | **2.7 / 3.8** | **2.5 / 4.4** | **1.7 / 3.6** | **1.5 / 3.3** |
| scale 1.03 | **3.2 / 4.3** | **2.5 / 3.5** | **2.6 / 3.9** | **2.3 / 3.8** | **1.6 / 3.8** | **1.7 / 3.8** |
| scale 1.10 | 3.2 / 10.5 | 2.9 / 10.6 | 3.3 / 10.6 | 2.7 / 12.0 | 2.2 / 12.2 | 2.2 / 11.8 |
| delay -10 | 16.5 / 19.1 | 12.8 / 13.9 | 15.6 / 16.0 | 24.0 / 29.7 | 19.2 / 22.4 | 11.8 / 11.9 |
| delay -5 | 10.9 / 11.5 | **8.9 / 8.7** | **8.5 / 8.7** | 13.9 / 15.1 | 12.8 / 13.9 | **7.7 / 7.1** |
| delay -2 | **5.2 / 5.4** | **4.8 / 4.6** | **5.2 / 4.7** | **5.9 / 5.8** | **5.6 / 5.4** | **4.4 / 4.1** |
| delay 2 | **7.4 / 7.0** | **5.9 / 5.1** | **4.3 / 4.3** | **7.5 / 6.3** | **6.8 / 5.5** | **5.4 / 4.2** |
| delay 5 | 16.5 / 14.6 | 13.7 / 11.9 | **9.5 / 8.8** | 17.4 / 14.2 | 17.1 / 13.1 | 13.7 / 11.2 |
| delay 10 | 29.5 / 24.8 | 28.4 / 22.7 | 24.1 / 19.8 | 35.5 / 24.8 | 34.4 / 23.3 | 25.8 / 19.6 |
| all but spring | 28.5 / 21.8 | 28.7 / 20.1 | 24.6 / 17.6 | 34.2 / 22.0 | 33.4 / 20.3 | 25.8 / 16.8 |
| all but scale | 29.2 / 26.8 | 26.9 / 23.4 | 27.1 / 21.6 | 34.4 / 27.1 | 29.0 / 21.6 | 21.3 / 17.7 |
| all but delay | **7.6 / 7.6** | **5.3 / 5.6** | **5.3 / 6.9** | **6.0 / 6.2** | **3.9 / 4.3** | **3.2 / 5.0** |
| all | 29.6 / 24.6 | 26.9 / 21.0 | 25.9 / 19.5 | 33.7 / 24.6 | 29.5 / 19.6 | 21.2 / 15.6 |
| told | 9.1 / 10.3 | **7.7 / 8.5** | **5.5 / 5.8** | **6.3 / 6.8** | **4.3 / 5.2** | **3.4 / 3.4** |

Worst tenth, %, friction / mass:

| condition | E80, 0.5 | E80, 1 | E80, 3 | E320, 0.5 | E320, 1 | E320, 3 |
|---|---|---|---|---|---|---|
| same | 11.9 / 12.1 | 10.6 / 9.8 | 10.5 / 9.7 | 8.8 / 9.1 | 6.2 / 6.2 | 5.9 / 5.4 |
| spring 2500 | 22.8 / 23.6 | 16.4 / 16.5 | 16.8 / 17.1 | 23.4 / 20.5 | 13.1 / 13.7 | 11.1 / 11.3 |
| spring 3500 | 16.1 / 17.0 | 11.3 / 11.8 | 13.3 / 13.0 | 13.0 / 12.4 | 9.0 / 9.1 | 8.1 / 8.0 |
| spring 4250 | 13.7 / 13.0 | 11.0 / 10.6 | 10.3 / 9.7 | 10.6 / 10.1 | 7.0 / 7.0 | 6.9 / 6.8 |
| spring 5750 | 11.1 / 11.3 | 12.3 / 11.0 | 12.1 / 11.6 | 8.1 / 8.6 | 6.5 / 7.0 | 7.1 / 7.5 |
| spring 7500 | 15.4 / 14.9 | 13.0 / 13.2 | 17.4 / 15.1 | 11.1 / 12.2 | 8.6 / 8.9 | 9.2 / 10.0 |
| spring 10000 | 21.0 / 19.8 | 21.3 / 19.0 | 23.4 / 19.7 | 14.2 / 16.7 | 12.9 / 13.8 | 10.8 / 11.9 |
| scale 0.90 | 14.5 / 19.8 | 11.6 / 17.4 | 12.1 / 16.6 | 11.8 / 18.9 | 8.4 / 17.1 | 7.5 / 15.7 |
| scale 0.97 | 13.0 / 13.1 | 10.9 / 11.0 | 10.4 / 11.2 | 9.3 / 10.3 | 6.3 / 7.8 | 6.1 / 7.0 |
| scale 1.03 | 11.5 / 12.5 | 10.0 / 10.6 | 10.0 / 11.3 | 9.1 / 10.4 | 5.9 / 8.4 | 5.8 / 9.0 |
| scale 1.10 | 11.6 / 21.8 | 10.6 / 19.3 | 10.3 / 19.3 | 8.4 / 20.3 | 7.1 / 18.3 | 6.8 / 17.9 |
| delay -10 | 31.9 / 48.9 | 26.6 / 35.4 | 44.5 / 36.9 | 40.9 / 72.8 | 35.8 / 56.4 | 29.6 / 34.9 |
| delay -5 | 20.1 / 26.9 | 18.0 / 21.8 | 21.6 / 24.0 | 24.4 / 33.6 | 21.7 / 28.5 | 18.4 / 22.2 |
| delay -2 | 14.1 / 15.9 | 11.8 / 12.8 | 13.7 / 13.7 | 12.9 / 14.4 | 11.0 / 12.6 | 10.4 / 11.8 |
| delay 2 | 18.1 / 15.5 | 13.5 / 12.3 | 12.2 / 12.0 | 16.4 / 14.1 | 13.3 / 12.1 | 11.9 / 10.7 |
| delay 5 | 36.0 / 27.7 | 28.2 / 21.9 | 25.7 / 21.2 | 33.7 / 25.2 | 30.5 / 23.5 | 28.5 / 22.6 |
| delay 10 | 71.7 / 43.5 | 59.5 / 38.0 | 57.3 / 36.9 | 62.0 / 39.3 | 59.0 / 37.3 | 59.4 / 37.0 |
| all but spring | 71.5 / 42.0 | 58.7 / 35.7 | 58.4 / 35.3 | 61.4 / 36.3 | 56.5 / 35.0 | 59.4 / 35.6 |
| all but scale | 77.1 / 47.8 | 63.4 / 41.2 | 79.5 / 42.6 | 75.1 / 44.5 | 56.4 / 36.5 | 62.0 / 39.2 |
| all but delay | 23.3 / 23.3 | 16.3 / 17.7 | 17.0 / 18.8 | 22.9 / 20.5 | 12.4 / 12.4 | 10.6 / 12.8 |
| all | 77.4 / 46.2 | 61.7 / 38.1 | 78.8 / 40.4 | 72.5 / 42.1 | 56.2 / 34.5 | 59.5 / 35.8 |
| told | 20.1 / 22.5 | 15.3 / 17.3 | 17.1 / 14.8 | 17.3 / 17.9 | 10.4 / 11.3 | 11.8 / 10.8 |

Median signed error, %, friction / mass:

| condition | E80, 0.5 | E80, 1 | E80, 3 | E320, 0.5 | E320, 1 | E320, 3 |
|---|---|---|---|---|---|---|
| same | +0.4 / -0.5 | +0.0 / -0.1 | -0.0 / +0.2 | +0.1 / -0.3 | +0.1 / +0.3 | +0.0 / +0.3 |
| spring 2500 | +2.9 / -4.6 | +0.4 / -0.4 | -1.9 / +2.4 | +3.4 / -5.5 | +2.5 / -2.9 | +0.5 / +0.3 |
| spring 3500 | +1.4 / -2.2 | -1.1 / +0.7 | -0.9 / +1.5 | +1.8 / -2.4 | +1.4 / -1.2 | +0.6 / +0.4 |
| spring 4250 | +0.5 / -0.9 | -0.1 / +0.0 | -0.5 / +1.0 | +0.8 / -1.0 | +0.6 / -0.4 | +0.3 / +0.5 |
| spring 5750 | +0.8 / -0.6 | +0.5 / -0.2 | +0.9 / -0.9 | -0.0 / -0.0 | -0.4 / +0.6 | -0.2 / +0.3 |
| spring 7500 | +1.8 / -0.9 | +1.2 / -1.1 | +1.6 / -2.1 | -1.3 / +1.9 | -1.6 / +1.8 | -0.2 / +0.8 |
| spring 10000 | +1.9 / -0.5 | +1.5 / -0.5 | +3.2 / -3.5 | -4.0 / +4.8 | -3.7 / +4.3 | -0.6 / +1.1 |
| scale 0.90 | +1.5 / -11.6 | +0.5 / -10.9 | +0.4 / -10.4 | +1.8 / -12.1 | +1.9 / -11.6 | +1.6 / -10.8 |
| scale 0.97 | +1.0 / -4.0 | +0.2 / -3.2 | +0.0 / -3.0 | +0.9 / -3.7 | +0.6 / -3.4 | +0.4 / -3.0 |
| scale 1.03 | +0.1 / +2.9 | +0.1 / +3.0 | -0.1 / +3.2 | +0.0 / +3.2 | -0.5 / +3.7 | -0.2 / +3.7 |
| scale 1.10 | -0.3 / +10.4 | -0.2 / +10.6 | -0.5 / +10.5 | -1.1 / +12.0 | -1.5 / +12.2 | -1.3 / +11.8 |
| delay -10 | -15.8 / +19.1 | -10.8 / +11.7 | +7.2 / -7.8 | -24.0 / +29.7 | -19.2 / +22.4 | -3.9 / +3.9 |
| delay -5 | -10.4 / +11.4 | -7.9 / +8.0 | +1.2 / -0.9 | -13.9 / +15.1 | -12.8 / +13.9 | -7.4 / +6.8 |
| delay -2 | -4.4 / +4.3 | -4.1 / +3.8 | -1.2 / +0.7 | -5.6 / +5.6 | -5.4 / +5.4 | -4.2 / +3.9 |
| delay 2 | +6.2 / -5.8 | +5.1 / -4.5 | +2.6 / -1.8 | +6.8 / -5.9 | +6.7 / -5.4 | +5.3 / -4.0 |
| delay 5 | +16.4 / -14.5 | +13.5 / -11.9 | +8.3 / -7.0 | +17.4 / -14.2 | +17.1 / -13.1 | +13.7 / -11.2 |
| delay 10 | +29.5 / -24.8 | +28.4 / -22.7 | +24.1 / -19.8 | +35.5 / -24.8 | +34.4 / -23.3 | +25.8 / -19.6 |
| all but spring | +28.5 / -21.8 | +28.7 / -20.1 | +24.6 / -17.6 | +34.2 / -22.0 | +33.4 / -20.3 | +25.8 / -16.8 |
| all but scale | +29.2 / -26.5 | +26.9 / -23.4 | +27.1 / -21.3 | +34.4 / -27.1 | +29.0 / -21.2 | +21.1 / -16.9 |
| all but delay | +2.7 / -1.5 | -0.3 / +3.1 | -2.2 / +6.0 | +3.1 / -1.7 | +2.0 / +0.6 | +0.0 / +3.9 |
| all | +29.6 / -24.1 | +26.9 / -20.5 | +25.9 / -18.2 | +33.7 / -24.6 | +29.5 / -19.3 | +21.0 / -13.9 |
| told | -5.9 / +7.5 | -4.7 / +6.9 | +1.8 / +0.6 | -4.6 / +5.4 | -2.9 / +4.3 | +2.1 / +0.0 |

E80, paired error ratios, friction; mass (below 1: the first is closer) [95% bootstrap over objects]. As in A22 they are exp(mean difference of |log error|), so they sit nearer 1 than the ratio of the medians:

| comparison | 0.5 m/s^2 | 1 m/s^2 | 3 m/s^2 |
|---|---|---|---|
| spring 2500 / same | 1.06 [1.05, 1.07]; 1.07 [1.06, 1.08] | 1.03 [1.03, 1.04]; 1.03 [1.03, 1.04] | 1.04 [1.03, 1.05]; 1.03 [1.03, 1.04] |
| scale 1.03 / same | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.01] | 1.00 [1.00, 1.00]; 1.01 [1.01, 1.01] | 1.00 [1.00, 1.00]; 1.01 [1.01, 1.01] |
| delay 10 / same | 1.26 [1.24, 1.28]; 1.28 [1.26, 1.30] | 1.23 [1.21, 1.25]; 1.24 [1.22, 1.26] | 1.22 [1.21, 1.24]; 1.23 [1.21, 1.25] |
| told / same | 1.06 [1.05, 1.07]; 1.06 [1.06, 1.07] | 1.04 [1.04, 1.05]; 1.05 [1.04, 1.06] | 1.04 [1.03, 1.05]; 1.04 [1.03, 1.04] |
| all but spring / all | 0.99 [0.97, 1.00]; 0.96 [0.95, 0.98] | 1.00 [0.99, 1.01]; 0.98 [0.97, 0.99] | 0.96 [0.95, 0.98]; 0.97 [0.96, 0.99] |
| all but scale / all | 1.00 [1.00, 1.01]; 1.03 [1.03, 1.04] | 1.00 [1.00, 1.01]; 1.03 [1.02, 1.03] | 1.01 [1.00, 1.01]; 1.03 [1.03, 1.04] |
| all but delay / all | 0.83 [0.81, 0.84]; 0.81 [0.80, 0.83] | 0.83 [0.82, 0.85]; 0.84 [0.83, 0.86] | 0.82 [0.80, 0.83]; 0.85 [0.83, 0.86] |
| told / all | 0.83 [0.82, 0.85]; 0.82 [0.80, 0.84] | 0.84 [0.83, 0.86]; 0.85 [0.84, 0.86] | 0.82 [0.80, 0.83]; 0.84 [0.82, 0.85] |

### Verdict (rules fixed before the run; the same for E80 & E320 unless stated)

- **(i) Which fault breaks it? The delay,** the only one that fails the 10% bar alone at A22's size, & the main cause at all three accelerations by both tests (worst alone, & leaving it out helps most).
- **(ii) How closely must each be known,** the others being right, at all three accelerations:

| | holds at | fails at |
|---|---|---|
| delay | -2 & +2 ms | -5 & +5 ms |
| force scale | 0.97 & 1.03 | 0.90 & 1.10 (mass only) |
| spring, set to 5,000 N/m | 2,500 & 10,000 N/m, the furthest tested | none tested |

  E80 also holds at -5 ms from 1 m/s^2 up & at +5 ms at 3 m/s^2.
- **(iii) Does knowing them repair it? Yes for E80 at 1 & 3 m/s^2, partly at 0.5** (9.1 / 10.3%, a near miss); yes for E320 at all three. It does not get back to "same" (E80: 5.5 to 10.3% against 2.5 to 3.7%).
- **(iv) What to measure first: the delay.**

### What this shows

- **A22's guess was half right:** it named the spring or the delay. It is the delay.
- **The likely reason timing matters so much:** friction x mass stays within about 3% under a 10 ms delay: it comes from the steady force. Mass on its own shows only while the pusher speeds up, & a late force makes that part look smaller, so a late clock (+) reads as too little mass & too much friction, & at 0.5 & 1 m/s^2 an early one (-) as the reverse.
- **A scale error goes straight into mass:** force read 10% high gives mass about 10% high & friction almost right.
- **A faster sensor does not loosen the timing need.** E320 is hurt as much by a delay as E80.
- **Without force (E0) the spring matters more:** at 2,500 N/m its mass error rises from 32 to 45%. The force readers hardly need the spring's stiffness.

### Limits

- A22's: a simulated rig, boxes only, one seed per editor, forces not settled at the timestep. **Its contact gap still fails the bar on its own** (11.0 / 9.4% at best for E80), & A23 does not touch that.
- The limits in (ii) are for one fault at a time. Several small faults together were not tested, & nothing between the tested values was.
- The delay is constant. One that varies from push to push, or smoothing inside a real amplifier, was not tested.
- "Told" & "all but delay" use exact values, the best case of measuring them.

### What this suggests next

1. **On the real rig, line up the force & camera clocks to 2 ms or better first.** That is much finer than one camera frame here (37.5 ms) or one reading at 80 a second (12.5 ms), so it needs an event both can see (e.g. a sharp tap), repeated & fitted, or a shared trigger.
2. Then check the force scale with a known weight, to 3% or better. The spring's stiffness can wait: within a factor of 2 is enough.
3. **The contact gap is now the main open problem** for this rig in simulation.

## C22: planning over the set of object numbers that explain the test pushes (2026-12-22)

**A gain from planning over 8 plausible worlds instead of one best guess is not shown, so by the rules the single guess stays.** On 40 fresh random robots the set lands 3.8 cm off against 4.6 for a single guess given the same amount of simulation: 0.8 cm closer, but the interval reaches below 0 ([-0.2, 1.9]). **What is shown is that today's pipeline is given too little simulation:** the same single guess with about 4 times as many simulated pushes lands closer than today's on random & on nearly right robots.

Rules: `docs/c22_rules.md`, committed before any of these realities was fitted or run. One run at `a0a9bb6` on one 64-core Linux ARM machine (c8g.16xlarge): 60 robot fits & 1,020 episodes, no crash fixes. The master agent recomputed the means & intervals from the raw episodes with separate code. *Post hoc* marks what is not in the rules.

### Landing, mean over 17 sliding objects, cm (lost counts 1 m)

| planned with | random, open-loop | lost | closed-loop | lost | near, open-loop | lost | closed-loop | lost | simulated pushes |
|---|---|---|---|---|---|---|---|---|---|
| true object numbers | 4.4 | 1 | 1.2 | 0 | 5.6 | 4 | 1.8 | 3 | 768 |
| today | 6.0 | 5 | 2.9 | 7 | 7.6 | 9 | 3.9 | 8 | 2,287 |
| larger budget | 4.6 | 4 | 2.3 | 6 | 4.2 | 0 | 1.4 | 0 | 9,218 |
| independent draws | 4.4 | 3 | 2.7 | 5 | 4.5 | 2 | 2.6 | 3 | 9,222 |
| set | 3.8 | 2 | 2.3 | 4 | 3.4 | 1 | 1.1 | 0 | 9,225 |

Random: 680 episodes, 40 robots. Near: 340 episodes, 20 robots.

First minus second, cm (positive: the second lands closer), 95%, objects & realities resampled together:

| first - second | random, open-loop | closed-loop | near, open-loop | closed-loop |
|---|---|---|---|---|
| **main:** larger budget - set | 0.77 [-0.24, 1.87] | -0.04 [-1.00, 1.22] | 0.75 [-1.17, 2.57] | 0.27 [-0.42, 1.47] |
| today - set | 2.20 [1.03, 3.66] | 0.58 [-0.50, 1.95] | 4.16 [1.45, 7.97] | 2.74 [0.33, 6.56] |
| independent - set | 0.63 [-0.33, 1.62] | 0.37 [-0.52, 1.42] | 1.02 [-0.57, 2.94] | 1.44 [0.36, 3.63] |
| today - larger budget | 1.43 [0.25, 2.93] | 0.62 [-0.36, 1.80] | 3.41 [1.07, 6.63] | 2.47 [0.47, 5.66] |

- **The main comparison is not shown.** It is about the size development led us to expect at the low end (0.5 to 1.5 cm), & about the smallest gain this run could find. So this is "undecided & small", not "no effect".
- **The set is no better in the typical case:** the median difference is -0.1 cm (random) & -0.3 (near), & the larger budget lands within 2 cm more often (58% against 51%; 57% against 51%). As in development, what it saves is some large misses.
- **More simulation helps today's pipeline,** open-loop in both groups & closed-loop on near robots. Closed-loop on random robots it is not shown. This was a listed comparison but not the main one. The run cannot say whether the gain comes from the calibration (460 worlds instead of 300) or from the planner (9 times the plans).
- **The true numbers do not land closest open-loop** (4.4 cm). That row plans with today's small budget, so part of what looked like "calibration error" is the planner's search.
- **The ranges are honest one number at a time in near robots & a little narrow in random ones:** the truth is inside 68% / 95% in 77 / 92 & 69 / 87 of cases. All four numbers together: 58 / 76 & 45 / 59, clearly too narrow.

### Where the remaining miss sits (*post hoc*)

- **A few episodes hold most of it:** the worst 5% hold 58% (random) & 71% (near) of today's closed-loop miss; with the larger budget 66% & 58%.
- **They are the ones with wrong object numbers.** Random robots, today, closed-loop, by quarter of the error in friction & mass (sum of the two |log errors|): 0.07, 0.18, 0.40 & 1.21 give 1.1, 1.6, 2.7 & 6.2 cm.
- **The worst object is the padlock:** 12.7 cm closed-loop on random robots, its mass more than 25% off in 57% of episodes. Part B guesses 103 g for its 304 g, & all five test pushes are sized from that guess.
- The robot also never corrects its numbers after a task push, though it sees where the object went.

### Limits

C19's & C20's: MuJoCo on both sides, objects that are not new, ideal encoders but for noise.

### What this suggests next

C25: size later test pushes from what the earlier ones showed, keep re-estimating during the task, & spend the simulation where it helps.

## C24: pilot of the training experiment (2026-12-23)

**Question.** Is a full run of the training experiment worth its cost? Small policies learn by trial & error to push an object to a target, each in a different practice world, & are then tested in the same simulated "reality". Rules, written first: `docs/c24_rules.md`. Code: `payoff/bench_c24.py`, `payoff/train_push.py`.

**Decision by the rules: no full run as planned.** One of the five gates failed: arm 4 had not finished learning. The other four passed.

**A pilot cannot show that one arm beats another.** It has 6 objects, 4 robots & 2 seeds, all objects & robots were seen before, & the rules forbid such claims. The table says what happened here & nothing more.

24 pairs of object & robot, 100 targets each, 3 pushes, 15 to 35 cm away. Success: at rest within 2 cm.

| practised in | within 2 cm | lost | mean miss, cm |
|---|---|---|---|
| 1 default numbers | 12% | 34.8% | 48.1 |
| 2 Part B's guess, no pushes | 13% | 6.4% | 20.1 |
| 3 wide randomization | 63% | 0.3% | 2.9 |
| 4 wide randomization, & sees the 5 test pushes | 73% | 0.1% | 2.6 |
| 5 calibrated, one set of numbers | 89% | 1.1% | 2.6 |
| 6 calibrated, narrow randomization | 94% | 0.0% | 0.9 |
| 7 true physics (the ceiling) | 100% | 0.1% | 0.4 |
| planner with arm 5's numbers | 81% | 0.0% | 1.7 |
| planner with true physics | 93% | 0.0% | 0.8 |

| gate | measured | |
|---|---|---|
| 1. arm 7 at most 10 points below the planner with true physics | 6 points above | pass |
| 2. arm 7 at least 20 points above arm 1 | 88 | pass |
| 3. learning curves flat (at most 3 points gained in the last fifth of practice) | arm 4: 7.2; the others at most 1.8 | **fail** |
| 4. at most 1 core-hour per million pushes | 0.47 | pass |
| 5. arm 7 at least 10 points above arm 3 | 37 | pass |
| stop if arm 6 trails arm 3 by over 10 points | arm 6 is 31 above | no stop |

### What it says

- **Physics matters in this task,** & wide randomization left room, which the smoke run on one easy object had put in doubt.
- **Part B's guess alone was not enough to practise in:** 13%. Arms 5 & 6 add both the test pushes & a calibrated robot, so this pilot cannot say how much each of the two gives.
- **Arm 4 is the opponent to get right.** It was still improving in its practice worlds when it stopped, so its 73% may be too low. Giving it 5 million pushes & calling it beaten would be unfair. Its score with half the practice was within the limit (2.0 points), so more practice may also change little; the gate asks for both.
- **The spatula is the hard object:** 53% & 81% for arms 5 & 6, 17% for arm 4, 100% with true physics.

### Limits

Everything is MuJoCo, "reality" too. Wide randomization used one mass range, a factor of 75, for all objects; a range around a guess would be a stronger opponent (the rules say so). The objects were used to develop Part B's search.

### Before a full run could be proposed

New rules that give arm 4 enough practice to flatten, add a wide arm centred on the guess, separate the robot's calibration from the object's, & use fresh objects & robots. It needs a new cost estimate & the owner's yes.

**Checked:** the table & gates 1, 2 & 5 were recomputed from the raw scores with separate code & agree; gates 3 & 4 are the benchmark's own. 390 of 390 policy scores & 48 of 48 planner scores are in.

## C21: does feeling the push help calibrate an object? (2026-12-23)

**A force sensor does not make pushes land closer, but it does find the object's real mass more accurately.** Rules, written first: `docs/c21_rules.md`. Code: `payoff/force_cal.py`, `payoff/bench_c21.py`. 60 simulated robots x 17 sliding objects = 1,020 episodes, 5 test pushes, starting from Part B's guess.

40 random robots, 680 episodes:

| fit | real mass off, median (mean) | open-loop, cm | closed-loop, cm |
|---|---|---|---|
| true numbers | | 4.8 | 1.9 |
| today's | 15.5% (27.8%) | 6.2 | 4.0 |
| noise units, no force | 12.1% (22.6%) | 6.4 | 3.1 |
| good sensor | 8.1% (18.3%) | 6.4 | 3.4 |
| sensor 5 times worse | 10.3% (20.7%) | 6.4 | 3.4 |

- **Main comparison, not shown:** no force minus good sensor, open-loop, random robots: 0.03 cm [-1.52, 1.54]. The interval stays below 2 cm, so by the rules a gain of that size is ruled out. Robots within 10% of right: -0.38 cm [-1.99, 0.93].
- **Real mass, shown on random robots:** the mean error falls by 4.3 points [0.8, 8.4]. On the nearly right robots it is not shown: 2.5 [-1.2, 6.8]. This is what the rules predicted: a robot calibrated too heavy makes the object come out too heavy too, which cancels when planning; only a force reading reveals it.
- **The noise-unit loss,** open-loop against today's: -0.18 cm [-1.8, 1.5] on random robots. Today's loss stays the default. Its mass numbers are better (5.2 points [1.5, 10.0]; a comparison the rules only report).
- **The bad sensor:** no difference in landing or real mass is shown to either neighbour.

**For the project:** on this evidence a force sensor is not worth buying to land pushes. Where one is there, `measured_mass` is the mass to state. A22's question (a gantry following a set path) is a different one & is not touched by this.

**Limits:** MuJoCo on both sides, objects that are not new, assumed sensor errors without lag or drift. C22's results on the same robots were seen before this run, but C21's method & rules were fixed before that. One test was rewritten after the rules: it had passed only for lucky search seeds (10 of 24 seeds missed it on macOS). The method was not changed.

## C25: calibration that keeps learning (2026-12-23)

**The pick did not repeat, so nothing is adopted.** Rules, written before any landing with it: `docs/c25_confirmation.md`. Code: `payoff/online.py`, `payoff/bench_c25.py`; all options are off by default. 1 test push, a fit, 4 more pushes sized from that fit, the first guess as a prior, another fit after the first task push, 9 times today's plans. Compared with one fit given the same simulation. 2,312 episodes on development's 17 robots & 17 objects; only the episodes were new.

| start | today | same cost | the pick | same cost - pick, closed-loop, cm | |
|---|---|---|---|---|---|
| `defaults` (decides) | 3.06 | 2.49 | 1.83 | 0.66 [-0.52, 1.69] | not shown |
| true numbers (must not be worse) | 2.17 | 1.42 | 1.39 | 0.03 [-1.34, 1.10] | not shown |
| mass 3 times too light (reported only) | 4.40 | 4.25 | 1.38 | 2.87 [0.69, 5.88] | closer |

- **9 times the plans did not repeat either:** 0.45 cm [-0.35, 1.31] from `defaults`; from the true start 0.83 [0.16, 2.11].
- **From a guess 3 times too light it was clearly closer,** open-loop too (3.17 cm [1.54, 5.27]). The rules let this row decide nothing, & the robots & objects are the ones it was developed on. It is a lead, not a result.
- **Learning from the task push adds little:** -0.05, 0.15 & 0.09 cm from the three starts; only the last, from true numbers, is shown (0.09 [0.01, 0.22]).
- By the rules no further option is added. Not tested: the pick from Part B's own guesses.

## C26: calibration that checks itself (2026-12-23, development only)

**The warning finds bad fits & extra pushes repair their numbers, but landing closer than with the same number of extra pushes given blindly is not shown.** Code: `payoff/self_check.py` (off by default), `payoff/bench_c26.py`; proposed confirmation, not run: `docs/c26_confirmation.md`. After 5 pushes & a fit, two readings of the same films are compared; if they disagree on mass & friction by more than 0.50 (log), 3 more pushes & a second fit follow. Two signals were tried on half the robots; this one was fixed before the other half ran.

Second half, 238 episodes, closed-loop:

| arm | cm | extra pushes |
|---|---|---|
| larger budget | 4.21 | 0 |
| extra pushes given blindly | 3.65 | 0.72 |
| self-check | 2.90 | 0.72 |
| always 3 more | 1.85 | 3 |

- **Blind minus self-check: 0.74 cm [-0.94, 2.63], not shown.**
- **The numbers do improve:** the error in log mass + log friction falls from 1.14 to 0.48 in the 57 episodes with a warning, from 0.37 to 0.29 in the others.
- **It does not only recognise objects:** AUC for the worst 5% is 0.80, & 0.83 within objects.
- **No confirmation is run.** From Part B's guesses the warning fires in 12.6% of C22's episodes, & even a perfect repair there would be worth 0.36 cm, 0.04 without the padlock.

### C21, C25 & C26 together

Better numbers did not reliably turn into closer landings. The clearest gain, from sizing later pushes by an earlier fit, came where the first guess was badly wrong.

**Checked:** C21's & C25's main numbers & intervals were recomputed from the raw episodes with separate code & agree. C26's are the benchmark's own.

## A25: which part of the contact gap breaks the force-reading editor, & does calibrating the contact repair it? (simulated rig) (2026-12-23)

**The friction cone does the damage, & calibrating the contact once from three known boxes brings the editor back within 10%.** With the whole gap, the 80-a-second editor (E80) goes from 11.5 to 11.8% off in friction & 7.7 to 11.0% in mass to 7.8 to 9.0% & 5.9 to 8.5%: a pass at all three accelerations, narrow at 0.5 m/s^2. Pusher & torsional friction, the other two parts, only need to be known roughly.

**But the cone is a simulator setting, not something a rig has.** MuJoCo's pyramidal cone makes the table about 30% less grippy halfway between its axes than along them; real dry friction is usually close to the same in every direction. So most of A22's contact failure comes from how C10's gap was invented. With the gap's other two parts & a cone like real friction, the unrepaired editor is already within 3.9 to 5.1%. **On the real rig, first check whether table friction depends on direction. If it does, by 30%, this repair does not help.** Everything here is simulated.

Rules: `docs/a25_rules.md`. Step 1's were committed before any code (ec6abb2), step 2's after step 1 was read & before step 2's code (7e23d23). Code: `payoff/bench_a25.py` & `tests/test_a25.py` (b31cbe7), `payoff/bench_a25_repair.py` & `tests/test_a25_repair.py` (57350b2), each before its run. A22's rig & trained editors, no training, CPU only, one run per step, no crashes, no pushes redrawn.

```
uv run python -m payoff.bench_a25 score                        # step 1; needs checkpoints/a22_*.pt & data/a22/results.json
uv run python -m payoff.bench_a25_repair score --objects 250   # step 2
```

**Stated departures & early looks**

- Step 1 took 258 minutes against 85 predicted, over the rules' 4 hour limit, which was checked against the prediction. Nothing was cut.
- Step 2 used the first 250 of the 500 fresh objects, as the rules allow, because timing predicted 4.5 hours for all. It took 159 minutes.
- Step 2's direction check (last table) was seen while its test was written, before the run. No repair score was.

### Step 1: which part? (A22's 500 objects)

The gap is pusher friction 0.5 instead of 0.3, torsional friction 0.005 m instead of none, & a pyramidal cone instead of an elliptic one. The editor's simulator never has the gap, except in "told", where it is given the true value of the parts named. "Same" & "all" repeat A22: 9,000 answers compared, largest difference 0. Median error, %, friction / mass, by editor & acceleration in m/s^2 (bold: both at most 10%):

| condition | E80, 0.5 | E80, 1 | E80, 3 | E320, 0.5 | E320, 1 | E320, 3 | E0, 0.5 | E0, 1 | E0, 3 |
|---|---|---|---|---|---|---|---|---|---|
| same | **3.2 / 3.7** | **2.5 / 2.5** | **2.5 / 2.5** | **2.2 / 2.3** | **1.5 / 1.6** | **1.5 / 1.5** | 14.9 / 31.8 | 14.4 / 31.8 | 9.0 / 31.2 |
| friction 0.1 | **7.8 / 9.6** | **6.1 / 7.7** | **6.5 / 7.0** | 8.8 / 10.2 | **6.7 / 8.0** | **5.2 / 6.4** | 160.7 / 45.7 | 154.5 / 46.0 | 142.2 / 45.7 |
| friction 0.2 | **5.3 / 5.9** | **3.7 / 4.1** | **4.2 / 3.8** | **4.7 / 5.1** | **3.5 / 3.8** | **3.0 / 3.0** | 80.6 / 37.9 | 84.0 / 36.4 | 59.2 / 37.6 |
| friction 0.25 | **3.6 / 3.8** | **3.1 / 2.9** | **3.0 / 2.6** | **3.0 / 3.4** | **2.1 / 2.1** | **1.9 / 1.9** | 33.5 / 33.5 | 36.0 / 33.4 | 25.0 / 33.4 |
| friction 0.35 | **3.6 / 3.6** | **2.9 / 3.1** | **3.0 / 3.1** | **2.7 / 2.8** | **2.0 / 2.2** | **1.8 / 2.2** | 21.7 / 33.8 | 21.9 / 33.1 | 17.2 / 35.1 |
| friction 0.4 | **4.0 / 3.9** | **3.3 / 3.8** | **3.3 / 3.7** | **3.3 / 3.8** | **2.5 / 3.4** | **2.5 / 3.2** | 28.1 / 36.8 | 29.7 / 35.0 | 24.6 / 35.7 |
| friction 0.5 | **4.3 / 4.5** | **4.4 / 4.6** | **4.5 / 4.9** | **4.3 / 5.1** | **3.9 / 4.3** | **3.6 / 4.6** | 39.0 / 40.8 | 39.3 / 42.0 | 33.1 / 38.1 |
| friction 0.7 | **5.4 / 6.0** | **5.0 / 5.4** | **5.3 / 5.8** | **5.4 / 6.5** | **5.0 / 5.8** | **5.2 / 6.1** | 46.2 / 42.2 | 46.6 / 42.0 | 38.9 / 42.1 |
| torsional 0.001 | **3.1 / 3.4** | **2.6 / 2.2** | **2.8 / 2.5** | **2.3 / 2.4** | **1.5 / 1.6** | **1.5 / 1.5** | 13.4 / 33.0 | 13.5 / 31.1 | 7.9 / 31.3 |
| torsional 0.002 | **3.3 / 3.7** | **2.6 / 2.5** | **2.8 / 2.6** | **2.5 / 2.4** | **1.5 / 1.6** | **1.6 / 1.5** | 14.0 / 33.7 | 14.7 / 31.4 | 9.9 / 33.1 |
| torsional 0.005 | **3.3 / 3.4** | **3.0 / 2.8** | **2.7 / 2.8** | **2.6 / 2.8** | **1.8 / 1.8** | **1.9 / 2.0** | 21.0 / 35.4 | 21.3 / 33.3 | 15.7 / 32.9 |
| torsional 0.01 | **3.8 / 3.9** | **3.4 / 3.1** | **3.4 / 3.2** | **3.2 / 3.5** | **2.2 / 2.3** | **2.2 / 2.3** | 32.4 / 36.6 | 30.6 / 35.5 | 24.1 / 34.4 |
| torsional 0.02 | **4.9 / 4.8** | **3.6 / 3.4** | **3.6 / 3.6** | **4.5 / 4.7** | **2.7 / 2.9** | **2.8 / 3.0** | 40.3 / 40.7 | 40.7 / 40.7 | 31.6 / 38.5 |
| cone | 11.7 / 11.9 | 11.2 / 9.8 | 12.5 / 8.5 | 11.8 / 9.3 | 13.5 / 9.3 | 13.8 / 6.5 | 120.5 / 53.8 | 128.4 / 54.5 | 110.8 / 54.5 |
| all but friction | 12.4 / 12.4 | 11.3 / 9.9 | 11.8 / 8.2 | 12.0 / 9.2 | 13.0 / 8.2 | 13.6 / 6.2 | 121.2 / 55.6 | 119.2 / 56.0 | 114.2 / 56.2 |
| all but torsional | 10.9 / 10.5 | 10.8 / 9.2 | 11.1 / 7.9 | 11.5 / 10.4 | 13.6 / 10.1 | 14.1 / 7.8 | 56.5 / 50.7 | 52.0 / 50.7 | 44.8 / 50.0 |
| all but cone | **4.4 / 5.1** | **4.0 / 4.8** | **4.1 / 4.8** | **4.8 / 5.4** | **3.9 / 4.5** | **3.6 / 4.1** | 46.2 / 42.7 | 46.8 / 42.4 | 39.0 / 39.5 |
| all | 11.1 / 11.3 | 11.0 / 9.4 | 11.5 / 7.9 | 11.3 / 10.5 | 13.3 / 9.9 | 13.0 / 7.2 | 47.8 / 52.4 | 48.3 / 50.9 | 45.6 / 50.4 |
| told friction | 10.8 / 12.0 | 11.3 / 9.5 | 10.8 / 7.7 | 10.5 / 10.1 | 12.2 / 8.3 | 11.6 / 5.6 | 82.9 / 51.6 | 80.1 / 52.7 | 71.7 / 51.6 |
| told torsional | 11.5 / 12.1 | 11.3 / 9.8 | 10.9 / 8.4 | 10.8 / 10.4 | 13.0 / 10.1 | 13.4 / 7.9 | 80.2 / 52.2 | 77.9 / 50.7 | 76.0 / 52.1 |
| told cone | **9.2 / 9.5** | **8.7 / 7.9** | **8.5 / 8.4** | **8.2 / 8.2** | **7.5 / 6.7** | **6.4 / 5.3** | 36.5 / 47.2 | 35.6 / 48.6 | 29.5 / 48.6 |
| told friction & torsional | 11.1 / 12.4 | 11.0 / 10.3 | 10.3 / 7.8 | 10.4 / 10.2 | 12.1 / 8.8 | 11.5 / 6.0 | 109.7 / 53.1 | 113.4 / 52.2 | 104.6 / 52.2 |
| told friction & cone | **8.4 / 7.9** | **8.3 / 6.4** | **8.1 / 6.5** | **7.7 / 6.9** | **7.5 / 6.1** | **6.7 / 4.6** | 30.5 / 47.5 | 30.0 / 47.9 | 25.5 / 48.6 |
| told torsional & cone | **8.5 / 9.0** | **8.5 / 8.1** | **8.5 / 7.9** | **7.3 / 7.1** | **7.3 / 6.8** | **6.2 / 5.6** | 33.0 / 45.5 | 31.3 / 49.6 | 29.5 / 47.0 |
| told | **8.5 / 7.6** | **7.7 / 6.3** | **7.8 / 5.9** | **7.4 / 6.9** | **7.0 / 5.9** | **6.4 / 4.6** | 27.6 / 47.1 | 25.0 / 47.9 | 22.2 / 47.3 |

E80, paired error ratios, friction; mass (below 1: the first is closer) [95% bootstrap over objects]. They compare *error factors*, exp(mean difference of |log error|): 1.10 means the answers are on average a further 10% off, not that the error is 10% larger.

| comparison | 0.5 m/s^2 | 1 m/s^2 | 3 m/s^2 |
|---|---|---|---|
| friction 0.5 / same | 1.01 [1.01, 1.02]; 1.02 [1.01, 1.02] | 1.02 [1.01, 1.02]; 1.03 [1.02, 1.03] | 1.02 [1.01, 1.02]; 1.03 [1.02, 1.03] |
| torsional 0.005 / same | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.00] | 1.00 [1.00, 1.01]; 1.00 [1.00, 1.01] | 1.00 [1.00, 1.01]; 1.00 [1.00, 1.01] |
| cone / same | 1.10 [1.09, 1.12]; 1.11 [1.09, 1.12] | 1.11 [1.09, 1.12]; 1.09 [1.08, 1.10] | 1.11 [1.10, 1.13]; 1.07 [1.06, 1.08] |
| told / same | 1.05 [1.04, 1.06]; 1.05 [1.04, 1.05] | 1.05 [1.04, 1.06]; 1.04 [1.04, 1.05] | 1.06 [1.05, 1.06]; 1.04 [1.03, 1.04] |
| all but friction / all | 1.01 [1.00, 1.03]; 1.02 [1.01, 1.03] | 1.00 [0.99, 1.01]; 1.01 [1.00, 1.02] | 1.00 [0.99, 1.01]; 1.01 [1.00, 1.02] |
| all but torsional / all | 1.00 [0.99, 1.01]; 1.00 [0.99, 1.01] | 1.00 [0.99, 1.01]; 1.00 [0.99, 1.00] | 1.00 [0.99, 1.01]; 1.00 [0.99, 1.01] |
| all but cone / all | 0.93 [0.92, 0.94]; 0.93 [0.92, 0.94] | 0.93 [0.92, 0.94]; 0.95 [0.94, 0.96] | 0.92 [0.91, 0.93]; 0.97 [0.96, 0.98] |
| told cone / all | 0.98 [0.97, 0.99]; 0.98 [0.97, 0.98] | 0.97 [0.96, 0.98]; 0.98 [0.97, 0.99] | 0.97 [0.96, 0.98]; 1.01 [1.00, 1.01] |
| told / all | 0.96 [0.96, 0.97]; 0.96 [0.95, 0.96] | 0.96 [0.95, 0.96]; 0.96 [0.96, 0.97] | 0.96 [0.95, 0.96]; 0.98 [0.97, 0.98] |

- **(i) Main cause: the cone,** at every acceleration & for both force editors. It is the only part that fails alone, & leaving it out is the only removal that helps. The parts hardly add up: the cone alone is as bad as all three.
- **(ii) How closely must the others be known,** everything else right? E80 holds at every value tested: pusher friction 0.1 to 0.7 (simulator 0.3) & torsional friction up to 0.02 m. E320 holds from 0.2 to 0.7 & fails at 0.1 (8.8 / 10.2% at 0.5 m/s^2).
- **(iii) What must the simulator be told?** The cone alone is enough here (9.2 / 9.5% at worst for E80). No set without it passes.
- My guess before the run, pusher friction, was wrong.

### Step 2: the repair (250 fresh objects)

**The repair.** Push 3 boxes of known size & mass 5 times each, fit pusher & torsional friction (& each box's own friction & center of mass) once with each cone by CMA-ES, & keep the cone that fits better. That contact goes into the editor's simulator; the editor is not retrained. 10 separate kits per reality, each used for a tenth of the objects.

"Directional r" has no gap, but the table's friction across the push is r times that along it, which neither cone describes. Median error, %, friction / mass:

| condition | E80, 0.5 | E80, 1 | E80, 3 | E320, 0.5 | E320, 1 | E320, 3 |
|---|---|---|---|---|---|---|
| same | **3.5 / 3.2** | **2.6 / 2.7** | **2.6 / 2.3** | **2.7 / 2.6** | **1.6 / 1.6** | **1.7 / 1.5** |
| same, calibrated | **3.8 / 3.5** | **3.0 / 2.7** | **2.8 / 2.7** | **3.1 / 2.7** | **1.9 / 1.6** | **1.8 / 1.7** |
| all | 11.5 / 11.0 | 11.6 / 9.5 | 11.8 / 7.7 | 11.3 / 10.4 | 13.4 / 9.6 | 13.1 / 6.9 |
| all, calibrated | **9.0 / 8.5** | **7.8 / 5.9** | **8.6 / 6.1** | **8.4 / 6.9** | **7.8 / 6.1** | **6.7 / 4.2** |
| all, told | **9.2 / 9.1** | **7.5 / 6.1** | **8.0 / 5.3** | **8.1 / 6.6** | **7.3 / 5.7** | **6.3 / 4.4** |
| all, told cone | 9.9 / 10.0 | **9.4 / 8.0** | **7.3 / 6.7** | **9.0 / 7.7** | **7.2 / 6.3** | **6.6 / 5.1** |
| all but cone | **4.4 / 5.0** | **3.9 / 4.2** | **4.0 / 4.8** | **5.1 / 5.9** | **3.5 / 3.8** | **3.4 / 4.4** |
| all but cone, calibrated | **4.0 / 3.7** | **3.2 / 3.0** | **3.2 / 3.1** | **3.1 / 2.9** | **2.0 / 2.1** | **2.0 / 2.0** |
| all, told friction 0.3 | **9.6 / 9.1** | **8.5 / 7.1** | **8.1 / 7.1** | **8.3 / 7.6** | **6.9 / 6.6** | **6.8 / 5.0** |
| all, told friction 0.4 | **9.3 / 9.2** | **8.5 / 7.1** | **8.2 / 6.7** | **7.6 / 6.6** | **6.9 / 5.9** | **6.3 / 4.2** |
| all, told friction 0.6 | **8.9 / 8.4** | **7.9 / 6.2** | **8.8 / 6.4** | **8.1 / 7.1** | **8.1 / 6.1** | **7.0 / 4.2** |
| all, told friction 0.7 | **9.1 / 8.3** | **8.1 / 6.9** | **9.5 / 6.7** | **9.7 / 7.6** | **9.4 / 7.0** | **7.8 / 4.6** |
| all, told torsional 0 | **9.0 / 9.3** | **7.5 / 5.5** | **8.0 / 6.0** | **8.4 / 7.2** | **7.4 / 5.6** | **6.7 / 4.2** |
| all, told torsional 0.01 | **9.0 / 9.7** | **8.1 / 6.6** | **7.5 / 6.2** | **8.2 / 7.8** | **7.1 / 5.8** | **6.5 / 5.0** |
| all, told torsional 0.02 | 10.3 / 9.8 | **8.4 / 7.2** | **7.9 / 5.9** | **9.3 / 8.1** | **7.5 / 6.8** | **6.7 / 5.3** |
| directional 0.9 | **5.0 / 4.7** | **4.3 / 3.8** | **3.8 / 3.3** | **4.0 / 3.6** | **3.8 / 3.1** | **2.4 / 2.4** |
| directional 0.8 | **7.5 / 6.4** | **6.8 / 5.2** | **5.2 / 4.4** | **7.9 / 6.4** | **6.4 / 5.2** | **4.6 / 3.2** |
| directional 0.7 | 11.0 / 8.2 | **9.8 / 7.7** | **8.4 / 6.2** | 11.6 / 8.7 | 10.2 / 8.5 | **7.5 / 5.1** |
| directional 0.7, calibrated | 11.6 / 11.8 | 10.5 / 9.9 | **9.3 / 9.3** | 13.0 / 13.5 | 12.1 / 12.4 | **8.8 / 8.8** |

Worst tenth, %, friction / mass:

| condition | E80, 0.5 | E80, 1 | E80, 3 | E320, 0.5 | E320, 1 | E320, 3 |
|---|---|---|---|---|---|---|
| same | 11.4 / 10.8 | 10.7 / 9.0 | 9.7 / 9.3 | 9.2 / 8.6 | 6.1 / 5.8 | 5.4 / 5.0 |
| same, calibrated | 11.5 / 11.0 | 9.4 / 8.4 | 9.9 / 9.6 | 9.4 / 9.7 | 6.9 / 6.7 | 5.2 / 4.7 |
| all | 33.1 / 33.7 | 24.6 / 24.2 | 23.6 / 21.0 | 28.9 / 29.9 | 25.9 / 24.8 | 24.2 / 18.5 |
| all, calibrated | 23.2 / 23.9 | 20.3 / 20.8 | 20.6 / 18.8 | 19.8 / 20.6 | 18.4 / 18.1 | 15.2 / 13.5 |
| all, told | 23.3 / 23.3 | 18.7 / 19.2 | 18.4 / 17.3 | 18.7 / 20.4 | 17.7 / 18.1 | 14.3 / 13.4 |
| all, told cone | 27.8 / 27.8 | 23.8 / 24.3 | 21.7 / 21.8 | 22.3 / 23.6 | 18.9 / 19.5 | 16.7 / 16.3 |
| all but cone | 12.9 / 16.8 | 11.7 / 16.2 | 13.2 / 16.2 | 14.5 / 17.7 | 10.5 / 13.3 | 9.5 / 13.0 |
| all but cone, calibrated | 12.2 / 12.4 | 10.3 / 10.5 | 10.6 / 12.1 | 10.6 / 11.6 | 7.2 / 7.7 | 7.1 / 7.4 |
| all, told friction 0.3 | 25.2 / 24.6 | 23.9 / 25.8 | 20.7 / 22.9 | 19.4 / 21.9 | 18.0 / 20.0 | 16.4 / 16.8 |
| all, told friction 0.4 | 25.6 / 23.4 | 21.7 / 23.6 | 19.7 / 18.8 | 18.0 / 19.2 | 17.5 / 17.8 | 15.0 / 14.0 |
| all, told friction 0.6 | 23.8 / 23.2 | 20.7 / 21.7 | 19.9 / 19.4 | 20.4 / 23.3 | 18.7 / 18.0 | 15.5 / 13.2 |
| all, told friction 0.7 | 25.3 / 24.8 | 20.2 / 23.3 | 21.1 / 20.4 | 23.9 / 25.2 | 19.8 / 19.7 | 17.3 / 14.8 |
| all, told torsional 0 | 24.5 / 24.1 | 18.6 / 17.9 | 18.2 / 18.7 | 21.2 / 21.6 | 17.2 / 16.3 | 14.9 / 12.1 |
| all, told torsional 0.01 | 27.0 / 25.7 | 19.8 / 19.6 | 19.2 / 17.8 | 21.1 / 21.4 | 17.4 / 18.3 | 15.5 / 14.9 |
| all, told torsional 0.02 | 34.5 / 26.4 | 23.1 / 20.4 | 21.4 / 20.9 | 22.9 / 22.4 | 18.8 / 18.9 | 17.3 / 17.1 |
| directional 0.9 | 14.8 / 15.5 | 10.6 / 10.2 | 11.3 / 11.1 | 12.0 / 13.2 | 9.0 / 9.6 | 7.5 / 7.3 |
| directional 0.8 | 19.7 / 20.9 | 16.2 / 16.4 | 15.4 / 15.3 | 19.6 / 22.6 | 15.2 / 16.2 | 12.6 / 13.9 |
| directional 0.7 | 25.4 / 28.9 | 21.4 / 23.3 | 21.3 / 24.4 | 26.7 / 31.9 | 22.3 / 24.6 | 17.7 / 18.8 |
| directional 0.7, calibrated | 28.2 / 38.4 | 22.5 / 30.3 | 21.7 / 26.4 | 29.2 / 44.1 | 25.0 / 31.7 | 20.6 / 26.0 |

E80, paired error ratios, friction; mass [95%]:

| comparison | 0.5 m/s^2 | 1 m/s^2 | 3 m/s^2 |
|---|---|---|---|
| all, calibrated / all | 0.96 [0.95, 0.97]; 0.95 [0.94, 0.97] | 0.96 [0.95, 0.97]; 0.97 [0.96, 0.98] | 0.97 [0.96, 0.97]; 0.99 [0.98, 1.00] |
| all, calibrated / all, told | 1.00 [0.99, 1.00]; 0.99 [0.99, 1.00] | 1.00 [1.00, 1.01]; 1.00 [1.00, 1.01] | 1.01 [1.00, 1.01]; 1.01 [1.00, 1.01] |
| all, calibrated / same | 1.06 [1.05, 1.07]; 1.06 [1.05, 1.07] | 1.06 [1.05, 1.07]; 1.05 [1.04, 1.06] | 1.07 [1.06, 1.08]; 1.05 [1.04, 1.06] |
| all, told / all | 0.97 [0.96, 0.97]; 0.96 [0.95, 0.97] | 0.96 [0.95, 0.97]; 0.97 [0.96, 0.98] | 0.96 [0.95, 0.97]; 0.98 [0.97, 0.99] |
| all, told cone / all | 0.97 [0.96, 0.98]; 0.97 [0.96, 0.99] | 0.98 [0.97, 0.99]; 0.99 [0.98, 1.00] | 0.97 [0.96, 0.98]; 1.00 [0.99, 1.01] |
| same, calibrated / same | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.01] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.01] | 1.00 [1.00, 1.00]; 1.00 [1.00, 1.00] |
| all but cone / same | 1.01 [1.00, 1.02]; 1.02 [1.01, 1.03] | 1.02 [1.01, 1.02]; 1.02 [1.02, 1.03] | 1.02 [1.01, 1.03]; 1.03 [1.02, 1.04] |
| all but cone, calibrated / all but cone | 0.99 [0.99, 1.00]; 0.98 [0.98, 0.99] | 0.99 [0.99, 0.99]; 0.98 [0.98, 0.99] | 0.99 [0.98, 0.99]; 0.98 [0.97, 0.98] |
| directional 0.9 / same | 1.02 [1.01, 1.02]; 1.02 [1.01, 1.02] | 1.01 [1.01, 1.02]; 1.01 [1.01, 1.02] | 1.01 [1.01, 1.02]; 1.01 [1.00, 1.02] |
| directional 0.8 / same | 1.05 [1.04, 1.06]; 1.04 [1.03, 1.05] | 1.04 [1.03, 1.05]; 1.03 [1.02, 1.04] | 1.03 [1.02, 1.04]; 1.02 [1.02, 1.03] |
| directional 0.7 / same | 1.09 [1.08, 1.11]; 1.07 [1.06, 1.08] | 1.08 [1.07, 1.10]; 1.06 [1.05, 1.07] | 1.07 [1.06, 1.08]; 1.05 [1.04, 1.06] |
| directional 0.7, calibrated / directional 0.7 | 1.01 [1.01, 1.02]; 1.03 [1.02, 1.04] | 1.02 [1.01, 1.02]; 1.03 [1.02, 1.04] | 1.01 [1.01, 1.02]; 1.02 [1.02, 1.03] |

Slowing force of a sliding box over friction x weight, by direction of sliding:

| table | 0 deg | 15 deg | 30 deg | 45 deg | 60 deg | 75 deg | 90 deg |
|---|---|---|---|---|---|---|---|
| elliptic | 1.00 | 1.00 | 1.01 | 1.00 | 1.01 | 1.00 | 1.00 |
| pyramidal | 0.99 | 0.91 | 0.75 | 0.70 | 0.75 | 0.91 | 0.99 |
| directional 0.7 | 1.00 | 0.97 | 0.90 | 0.86 | 0.77 | 0.72 | 0.69 |

**Verdicts (fixed before the run; the same for E80 & E320 unless stated)**

- **Repaired? Yes,** at all three accelerations. It does as well as being told the exact contact (ratios 0.99 to 1.01).
- **Harmless? Yes.** With no gap it costs at most 0.4 points; with the gap minus the cone it helps (4.4 / 5.0% to 4.0 / 3.7% at 0.5 m/s^2).
- **Right cone kept? In all 10 kits of each reality that has a right one.** The wrong cone's loss was 2 to 15 times the right one's.
- **How wrong may the numbers be, with the cone right?** Pusher friction 0.3 to 0.7 (true 0.5) & torsional 0 to 0.01 m (true 0.005) all pass. Torsional 0.02 fails for E80, by a little & only at 0.5 m/s^2 (10.3 / 9.8%); E320 passes. The kits' own answers, 0.40 to 0.57 & 0.0005 to 0.008 m, sit inside that.
- **How much direction dependence is survived, unrepaired?** Friction across the push 0.8 times that along it passes (7.5 / 6.4% at worst); 0.7 does not (11.0 / 8.2%).
- **Does the repair help there? No, it makes it slightly worse** (11.6 / 11.8% at 0.5 m/s^2; ratios 1.01 to 1.03, all intervals above 1). Neither cone fits, & the fit bends pusher friction instead (0.05 to 0.33, true 0.3).

### What this shows

- **Being told the cone alone is borderline.** It passed in step 1, but on the fresh objects E80 misses at 0.5 m/s^2 by a hair (9.9 / 10.0%, just above 10 before rounding). Fitting the two numbers as well gives a little room.
- **The repair passes the bar but does not remove the damage.** Even told the exact contact, E80 is 5.3 to 9.2% off, against 2.3 to 3.5% with no gap. Friction still reads low (-4 to -7% at 1 & 3 m/s^2). The editor was trained only with the elliptic cone, which may be why; that was not tested.
- **The center of mass suffers more than the headline shows:** 0.9 to 1.0 mm off with no gap, about 11 with it, about 6 repaired.

### Limits

- **The kit chose between two cones, & one was exactly right.** On a real rig neither will be. Directional 0.7 is the only test of that, & the repair fails it.
- **The fit gives no clear warning when neither cone is right.** The better cone's loss was 28 to 86 for directional 0.7, against 7 to 61 where a right cone existed.
- **The pass at 0.5 m/s^2 is not firm.** The 95% intervals of E80's medians there reach 10.1% for friction & 10.2% for mass (worked out after the run, not part of the verdict). At 1 & 3 m/s^2 they stay below 10%. A tenth of the repaired answers are still more than about 19 to 24% off.
- Directional tables were tested only with *less* friction across the push than along it, at 0.7, 0.8 & 0.9, & with nothing else wrong.
- The known boxes' mass & size are exact, & a rig's contact never changes. Rig faults (A23) & the contact gap were not tested together.
- A22's limits: a simulated rig, boxes only, one seed per editor, forces not settled at the timestep. The gap is an invented one.

### What to measure on the real rig

1. **Does table friction depend on direction?** Drag one box of known weight, without letting it turn, at 0, 45 & 90 degrees to the push direction, & compare the steady force. The pyramid's sign is a dip at 45 degrees only (1.00, 0.70, 1.00); a brushed surface falls steadily (1.00, 0.86, 0.69).
   - Within about 20% of each other: keep the elliptic cone. In simulation 20% less across the push still passed, with nothing else wrong; a 20% dip at 45 degrees was not tested.
   - More than that: change the surface. The repair here does not cover it.
2. **Pusher & torsional friction: only roughly.** For pusher friction, 0.3 to 0.7 all passed for a true 0.5. The three-box calibration gives both, & does no harm where it is not needed.
3. The timing (2 ms) & force scale (3%) from A23 still come first.

## A26: a dress rehearsal for the real rig, many small errors at once (simulated) (2026-12-26)

**Not ready as planned, & nearly all of it is one thing: the push must start exactly touching.** With nine groups of small errors together, A22's 320-a-second editor (E320) is 16.6 / 14.0% off in friction / mass at 1 m/s^2, & only 1 of 25 pretend rigs gets its own 20 boxes within 10%. Without the start error it is 5.4 / 5.0% off & all 25 rigs pass. The start error was a tip anywhere from 0.3 mm short of the box to 0.04 mm past touching. At 1 m/s^2 the carriage needs about 24 ms to cross 0.3 mm, so the force comes late, which A23 already found to be the worst fault.

**It looks fixable without training (exploratory, below):** start pressed lightly on the box, keep the gap to 0.02 mm, or tell the simulator the gap to within 0.05 mm.

The sizes of all errors are guesses, not measurements. Everything here is simulated.

Rules: `docs/a26_rules.md` (542c82b, before any code). Code: `payoff/rehearsal.py`, `payoff/bench_a26.py`, `tests/test_a26.py` (f8c2eba, before the run). A22's editors, no training, CPU only. One run, 59.0 min, no crashes, no pushes redrawn.

```
uv run python -m payoff.bench_a26 score      # needs checkpoints/a22_*.pt
uv run python -m payoff.bench_a26_start      # the exploratory check
```

### Results (25 rigs x 20 boxes)

Median error, %, friction / mass (bold: both at most 10%), & how many of 25 rigs pass on their own boxes:

| condition | m/s^2 | E320 | E320 rigs | E80 | E80 rigs | hand formula |
|---|---|---|---|---|---|---|
| clean | 0.5 | **2.3 / 2.6** | 25 | **2.9 / 3.2** | 25 | 23.8 / 24.6 |
| clean | 1 | **1.5 / 1.8** | 25 | **2.4 / 2.6** | 25 | 18.6 / 19.9 |
| clean | 3 | **1.6 / 1.7** | 25 | **3.3 / 3.4** | 25 | 18.1 / 15.6 |
| half | 0.5 | 16.1 / 13.9 | 4 | 13.3 / 13.2 | 10 | 26.9 / 31.0 |
| half | 1 | 10.9 / 9.5 | 10 | **8.8 / 8.6** | 14 | 21.4 / 25.8 |
| half | 3 | **6.5 / 6.1** | 23 | **6.2 / 5.8** | 24 | 16.6 / 16.0 |
| expected | 0.5 | 20.9 / 18.3 | 1 | 21.2 / 21.2 | 0 | 34.8 / 37.7 |
| expected | 1 | 16.6 / 14.0 | 1 | 13.8 / 13.8 | 4 | 28.8 / 33.8 |
| expected | 3 | 10.4 / 9.4 | 10 | **9.0 / 9.2** | 12 | 17.6 / 20.9 |
| double | 0.5 | 29.5 / 23.4 | 0 | 26.9 / 26.1 | 0 | 45.3 / 45.5 |
| double | 1 | 22.5 / 17.4 | 0 | 19.7 / 20.2 | 0 | 42.0 / 42.7 |
| double | 3 | 17.3 / 13.9 | 0 | 15.5 / 14.8 | 0 | 24.4 / 28.7 |
| only force timing | 1 | **2.3 / 2.2** | 25 | **3.3 / 3.3** | 25 | 18.0 / 20.2 |
| only path start | 1 | **3.8 / 3.8** | 25 | **4.1 / 3.9** | 25 | 18.2 / 20.9 |
| only force scale | 1 | **1.7 / 2.0** | 25 | **2.7 / 2.8** | 25 | 18.5 / 20.6 |
| only vibration | 1 | **2.1 / 2.0** | 25 | **2.9 / 2.7** | 25 | 18.4 / 20.9 |
| only spring & contact | 1 | **2.7 / 2.9** | 25 | **3.8 / 3.9** | 25 | 18.4 / 20.8 |
| only table | 1 | **3.1 / 2.3** | 25 | **3.6 / 2.7** | 25 | 18.3 / 20.0 |
| only start | 1 | 17.2 / 14.0 | 1 | 13.2 / 12.9 | 4 | 27.2 / 32.5 |
| only box | 1 | **2.0 / 2.0** | 25 | **3.3 / 3.2** | 25 | 18.3 / 20.5 |
| only camera | 1 | **1.6 / 1.8** | 25 | **2.7 / 2.8** | 25 | 18.1 / 19.9 |
| all but force timing | 1 | 16.6 / 14.1 | 3 | 13.5 / 13.6 | 3 | 28.2 / 34.1 |
| all but path start | 1 | 17.8 / 14.0 | 3 | 13.7 / 13.6 | 4 | 29.5 / 33.1 |
| all but force scale | 1 | 17.1 / 14.4 | 3 | 13.0 / 12.8 | 2 | 28.8 / 33.3 |
| all but vibration | 1 | 17.0 / 14.2 | 2 | 12.8 / 13.5 | 4 | 28.8 / 34.0 |
| all but spring & contact | 1 | 15.9 / 13.9 | 0 | 14.0 / 13.4 | 0 | 27.2 / 32.9 |
| all but table | 1 | 18.0 / 14.8 | 2 | 14.0 / 13.9 | 2 | 29.1 / 34.4 |
| all but start | 1 | **5.4 / 5.0** | 25 | **5.6 / 5.2** | 24 | 18.5 / 20.6 |
| all but box | 1 | 16.4 / 13.6 | 2 | 12.5 / 13.0 | 7 | 27.9 / 32.0 |
| all but camera | 1 | 16.7 / 13.8 | 2 | 13.0 / 13.4 | 5 | 28.6 / 34.6 |
| vibration 0.3 N | 1 | 17.3 / 14.0 | 4 | 13.4 / 13.0 | 3 | 28.6 / 33.5 |
| vibration 1 N | 1 | 17.3 / 14.1 | 2 | 14.5 / 13.9 | 4 | 28.1 / 33.3 |
| vibration 3 N | 1 | 19.7 / 16.1 | 1 | 18.4 / 16.4 | 1 | 29.3 / 36.9 |
| not told | 1 | 15.0 / 13.0 | 2 | 12.8 / 12.8 | 1 | 28.8 / 33.8 |

- **Every other group alone is harmless:** 1.6 to 4.1% off, 25 of 25 rigs.
- **The errors have a direction:** friction reads too high (+16.5%) & mass too low (-13.8%), as with a late force. More boxes therefore do not average it away.
- **Center of mass:** 2.9 mm off in "expected", 0.9 in "clean".
- **Faster is better here:** at 3 m/s^2 E80 passes over all boxes (9.0 / 9.2%) but on only 12 of 25 rigs.

First 4 boxes of each rig (100), 1 m/s^2:

| row | clean | expected |
|---|---|---|
| E320 | **1.5 / 1.9** | 15.4 / 14.3 |
| E80 | **2.8 / 3.2** | 12.8 / 12.6 |
| CMA-ES | **4.5 / 4.2** | **9.5 / 9.8** |
| hand formula | 19.9 / 20.0 | 25.2 / 31.3 |

### Verdicts (fixed before the run)

- **(i) Ready? No** for E320 at 0.5, 1 & 3 m/s^2. E80: no, no, "partly" at 3. Neither has room: "double" fails everywhere.
- **(ii) What costs most? The start,** for both editors: leaving it out gives a ratio of 0.899 [0.880, 0.920] for E320 (E80 0.924 [0.906, 0.941]). It is also the worst alone (1.164 [1.146, 1.183] against "clean").
- **(iii) How much vibration? No size passes by the rule,** because "expected" fails without any. That says nothing about vibration itself: 0.3 & 1 N change the medians by under 1 point, & 3 N adds 2 to 3 for E320.
- **(iv) Is measuring spring & tip worth it? Not shown** (not told / told: 0.997 [0.983, 1.010]). The start error may hide a difference.
- **(v) How many boxes?** 5 to 20 boxes pass in only 13 to 19% of draws (E320): not a useful number until the start is fixed.
- **(vi) Retrain? "Yes" by the rule,** since CMA-ES passes where the editors do not, by a hair (9.5 / 9.8% on 100 boxes). The check below suggests a cheaper repair first.

My guess was wrong: I expected "partly", with path start or force timing the worst.

### How exact must the start be? (exploratory: written after the results above were read)

66 boxes on 22 fresh rigs, 1 m/s^2, all other errors at "expected". Median error, %, friction / mass:

| start | E320 | E80 |
|---|---|---|
| exactly touching | 5.6 / 4.4 | 5.2 / 5.3 |
| pressed on, 0 to 0.04 mm | 6.3 / 4.8 | 5.2 / 5.5 |
| gap 0.02 mm | 6.3 / 5.5 | 5.3 / 4.6 |
| gap 0.05 mm | 8.5 / 7.4 | 8.4 / 7.5 |
| gap 0.1 mm | 13.9 / 11.9 | 12.1 / 9.2 |
| gap 0.3 mm | 23.4 / 17.6 | 17.9 / 17.4 |
| as A26 (0.3 short to 0.04 past) | 11.6 / 8.9 | 11.8 / 9.3 |
| as A26, simulator told the start exactly | 5.7 / 4.5 | 5.9 / 5.2 |
| as A26, told to +-0.05 mm | 6.2 / 4.3 | 5.8 / 5.1 |

"As A26" is milder here than in the scored run (16.6 / 14.0%): 66 boxes is a small sample, so read the table for its pattern, not its decimals. How to know a gap to 0.05 mm on the real rig was not tested.

### Limits

- The error sizes are guesses. The start error in particular: a rig that creeps until the load cell reads a force & does not back off may never have a gap.
- Pressing on harder than 0.04 mm (about 0.2 N at 5,000 N/m) was not tested.
- Vibration is only in the reading: it does not shake the box. No stick-slip, no friction that changes with speed, no belt resonance or skipped steps, no corner pads.
- MuJoCo on both sides & one seed per editor.

## C28: is "shove & slide" a fair test of the calibration layer? (simulated) (2026-12-27)

**Yes, with the spring: friction, mass & center of mass all matter a lot (full pass). With the plain arm, only friction & center of mass do.** The decision by the rules: **use the spring, after checking that one can be built.** Until then it is a design on paper. This does not mean buying an arm yet: calibrated training must first beat well-trained randomization in simulation.

Rules: `docs/c28_rules.md`, fixed before the run. Code: commit `0172195`. One scored run on 100 boxes (4.7 hours, 12 processes), no crash fixes. The arm's mass verdict was unclear, so the one allowed extension was used: 100 fresh boxes, plain arm only (1.5 hours). So the arm has 200 boxes, the others 100; 4 targets a box.

### Success, %

| the planner believes | arm (200) | spring (100) | force, control (100) | slow path, control (100) |
|---|---|---|---|---|
| truth | 75.9 | 75.8 | 76.2 | 87.8 |
| mass wrong | 67.8 | 6.2 | 1.8 | 86.8 |
| friction wrong | 9.1 | 4.8 | 0.8 | 85.0 |
| center wrong | 27.9 | 28.0 | 21.2 | 27.5 |
| all wrong (uncalibrated) | 4.9 | 14.0 | 8.0 | 27.8 |
| all close (calibrated) | 60.5 | 50.2 | 43.5 | 73.8 |
| randomized, no test shoves | 9.0 | 6.8 | 5.8 | 30.8 |
| fitted to 5 test shoves | 55.1 | 61.5 | - | - |
| randomized + the same 5 test shoves | 54.9 | 56.8 | - | - |

### Verdicts (points, 95% intervals)

| rule | arm | spring |
|---|---|---|
| 1. truth at least 70% | yes | yes |
| 2. mass: drop | 8.1 [5.1, 11.2]: **unclear, so not shown to matter** | 69.5 [64.2, 74.5]: matters |
| 2. friction: drop | 66.8 [63.1, 70.1]: matters | 71.0 [66.2, 75.5]: matters |
| 2. center of mass: drop | 48.0 [43.8, 52.1]: matters | 47.8 [42.5, 53.0]: matters |
| 3. all close - all wrong | 55.6 [52.1, 59.1]: yes | 36.2 [31.0, 41.5]: yes |
| 4. all close - randomized | 51.5 [48.0, 55.0]: yes | 43.5 [38.8, 48.2]: yes |
| **result** | **pass, not for mass** | **full pass** |
| method check: fitted - (randomized + tests) | 0.2 [-3.4, 3.9]: holds up | 4.8 [0.5, 9.5]: holds up |

**Rule 0 holds:** with the force pusher mass & friction matter (74.5 & 75.5 points); on the slow path mass does not (1.0 [-1.0, 3.0]).

**What may be said:** calibration beats *blind* randomization on this task. **Not** that it beats randomization: given the same test shoves, both do about equally well. The spring's 4.8 points are under the 10 the rules ask for.

### The extension changed the arm's numbers

| arm | first 100 boxes | the 100 added | all 200 |
|---|---|---|---|
| truth | 80.0 | 71.8 | 75.9 |
| mass: drop | 12.5 [8.5, 16.8] | 3.8 [-0.5, 7.8] | 8.1 [5.1, 11.2] |

Mass probably costs a little on the arm, but far less than friction or the center of mass. The added boxes were harder even with the truth. Every other verdict is the same in both halves.

### Also reported

- **Calibration's accuracy** (median error of "fitted"): arm, friction 8.5%, mass 38.4%, center of mass 2.7 / 2.6% of the side; spring, 18.2%, 17.7%, 2.4 / 2.5%. So the 10% assumed for "all close" is **not** reached for mass on either pusher, nor for friction on the spring. "Fitted" still scores above "all close" on the spring (61.5 against 50.2%), perhaps because its errors in mass & friction partly cancel; that was not tested.
- **Errors that cancel.** Spring, mass & friction wrong the same way / opposite ways: all wrong 2.0 / 26.0%, all close 33.5 / 67.0%. On the arm it makes little difference (6.0 / 3.8, 62.0 / 59.0).
- **A second shove after a look** does not wipe out the gap: all close against all wrong is 83.8 / 45.4% (arm) & 94.8 / 39.0% (spring).
- **Shove noise:** without it / twice as much, the truth gives 84.8 / 57.2% (arm) & 83.5 / 55.5% (spring). A real arm less repeatable than guessed would fail rule 1.
- **The arm's motors** are at their limit for 44% of the sweep.
- **The clouds are still a little too sure:** their middle 80% holds the truth 83, 64, 81, 80% of the time on the arm & 68, 68, 90, 88% on the spring (friction, mass, center x, y).

**The guesses:** right that the arm passes without mass, that the spring is a full pass & that the method check comes out about equal. Wrong that rule 4 was the likeliest to fail: it passed by a wide margin.

### Limits

- MuJoCo on both sides, with the robot known exactly. Real errors come on top.
- The spring has not been built, & the shove noise is a guess.
- Plain boxes with invented numbers. The pass must be repeated on scans of objects whose data is online.
- A planner that is told the numbers, not a trained policy.

## C30: post-training on boxes where friction & weight both matter (simulated) (2026-12-27)

**Without touching the object, practice around our guess beats randomized practice. With five test pushes, a calibrated simulator is no better than a randomized policy that reads the same pushes.** Rules: `docs/c30_rules.md`, fixed before any scored run. Practice in MuJoCo, test in Drake, which stands in for reality.

One scored run: 64 boxes, 3 seeds, 1,344 trainings of 1 million pushes, 100 targets per policy, 2 pushes. Every gate had passed in the pilot (8 other boxes). No crash, no changed setting.

- **A. Search only minus randomized: +12.8 points [+8.5, +17.1], is better; & search only minus randomized that knows the size: +10.5 points [+2.9, +18.3].**
- **B. Calibrated minus randomized + test pushes: +0.1 points [-2.2, +2.6], no difference that matters.**

### Drake, the headline

| arm | within 2 cm, % | median miss, cm | with 1 more push, % |
|---|---|---|---|
| 0 start | 9.9 | 28.1 | 14.2 |
| 1 uncalibrated | 11.2 | 29.0 | 14.5 |
| 2 randomized | 51.9 | 1.9 | 82.2 |
| 2b randomized, knows the size | 54.2 | 1.8 | 88.0 |
| 3 search only | 64.7 | 1.3 | 89.8 |
| 4 randomized + test pushes | 93.2 | 0.5 | 98.8 |
| 5 calibrated | 93.3 | 0.4 | 98.0 |
| 6 ceiling | 98.3 | 0.3 | 99.7 |

Reported, deciding nothing (points): test pushes add 41.3 [33.9, 48.4] to randomizing & 28.6 [22.2, 35.3] to searching. Calibrated minus uncalibrated: 82.0 [73.6, 89.4]. Search only minus the true numbers: -33.7 [-40.7, -27.1]. A is +15.3 on the 36 boxes whose weight guess was within 1.5x & +9.6 on the other 28.

### MuJoCo with the true numbers (report only)

| arm | within 2 cm, % | median miss, cm | with 1 more push, % |
|---|---|---|---|
| 0 start | 8.6 | 26.2 | 14.0 |
| 1 uncalibrated | 9.3 | 27.4 | 14.4 |
| 2 randomized | 48.0 | 2.1 | 79.2 |
| 2b randomized, knows the size | 50.8 | 2.0 | 85.1 |
| 3 search only | 60.4 | 1.5 | 87.3 |
| 4 randomized + test pushes | 92.0 | 0.5 | 98.1 |
| 5 calibrated | 93.5 | 0.4 | 98.3 |
| 6 ceiling | 99.2 | 0.3 | 99.9 |

The same picture: A +12.4 [+8.3, +16.6], against 2b +9.6 [+2.5, +16.9], B +1.6 [-0.6, +3.8].

### How even is it?

By box (mean of 3 seeds; the 2-point band was chosen after the run):

| | first ahead by over 2 points | behind by over 2 | within 2 | std over boxes, points |
|---|---|---|---|---|
| search only against randomized | 42 | 8 | 14 | 16.6 |
| search only against randomized, knows the size | 34 | 30 | 0 | 31.0 |
| calibrated against randomized + test pushes | 10 | 10 | 44 | 9.5 |

So the gain over 2b is an average: on almost half of the boxes 2b was ahead. Seeds agree: A 12.2, 11.9 & 14.3 points; B -0.5, 0.1 & 0.7.

### What may be said, & what not

- **"Search only" means guessed from a saved photo & a material table, not looked up on the web.** No web page was used for these boxes.
- **It is search's best case.** The materials of both surfaces are taken as recognised, which the photo path does not do today. How much of the gain comes from friction & how much from weight was not separated.
- **Not "calibration beats randomization".** It beats *blind* randomization by a lot, but so does randomization that sees the test pushes. C28 found the same with a planner instead of trained policies.
- **Knowing the object matters most with few looks.** One more push takes randomized from 52 to 82% & search only from 65 to 90%.
- Simulation only; rigid boxes; listed weights; frictions measured on other objects; positions, not images; a pusher with a set force.

**The guesses in the rules were wrong about A** (+3 points, & about 0 against 2b) & right about B (about 0), 4 minus 2 (+25 to +40; it was 41) & roughly 5 minus 3.

**About an arm, by the rules' table:** go on towards one, with a test that needs no test pushes; with test pushes the claim is only "as good as randomization that sees them". C28 adds that weight matters on the SO-101 only with the spring. Not tested yet: search only against randomized on that arm.

The run was shared by three machines, each doing a third of the boxes with the runner's own jobs; their starting policies were identical. The headline was recomputed from the raw distances with separate code. Raw scores: `data/c30_full/` (not in git).

### Exploratory: would a second search after the pushes help? (2026-12-27)

Idea: when the test pushes disagree with the guess, search the web again for a page that fits the felt weight. Checked for free on old data, outside C30's boxes; the script is not in the repo.

- **Best case, the exact weight given after 5 test pushes** (10 YCB objects x 6 draws, Drake, C30's planner, no training): within 2 cm after 2 shoves 87% against 83%, +3 [-3, +12]. After 1 shove +10 [-3, +25], after 3 +12 [+2, +23]. The bar set before the run was 10 points; which number of shoves counts was not written down, & 2 is C30's task. Pushes alone already get the weight to 1.08x in the median.
- **Saved pages:** some usable page lists a weight for 15 of the 18 objects the search was tuned on & 3 of 14 others; within 10% of the scale for 8 & 2.

Not worth building for now.

## C32: search only against randomized on the simulated SO-101, before buying one (2027-01-01)

**With the spring tip, practice around our guess ties with randomized practice, so the check fails & the arm should not be bought for this claim.** The rules were written before the run: search only had to beat randomized & randomized that knows the size, by at least 5 points each with an interval above 0.

43 of C30's 130 product boxes fit the arm (footprint 5-20 cm, height 3-15 cm, weight x friction at most 1 N). 4 targets each, C28's planner, noise & scoring (2 cm & 15 degrees), 32 worlds per belief, 2 shoves; worlds that disagree with the first shove are dropped. No training. One scored run, no box dropped.

| spring tip | 1 shove, % | 2 shoves, % | median miss after 1 / 2, cm |
|---|---|---|---|
| uncalibrated | 2.3 | 5.2 | 17.1 / 11.9 |
| randomized | 8.7 | 77.9 | 6.4 / 1.1 |
| randomized, knows the size | 12.2 | 66.3 | 6.2 / 1.1 |
| search only | 13.4 | 77.3 | 5.2 / 1.0 |
| true numbers | 76.7 | 98.3 | 1.1 / 0.4 |

- **Search only minus randomized: -0.6 points [-9.3, +8.7], no difference that matters.** Ahead on 10 boxes, behind on 11.
- **Search only minus randomized that knows the size: +11.0 [+0.6, +22.1], better.**
- The setup is valid: the true numbers reach 98.3% (the rules asked for 70).

### Side question: the plain tip at two motor voltages (decides nothing, by the rules)

2 targets a box, so half the data.

| 2 shoves, % | 5 V | 12 V |
|---|---|---|
| uncalibrated | 22.1 | 22.1 |
| randomized | 46.5 | 37.2 |
| randomized, knows the size | 46.5 | 48.8 |
| search only | 59.3 | 53.5 |
| true numbers | 84.9 | 84.9 |
| search only minus randomized | +12.8 [+1.2, +25.6] | +16.3 [+3.5, +27.9] |
| search only minus randomized, knows the size | +12.8 [0.0, +25.6] | +4.7 [-7.0, +16.3] |

Here search only is ahead of randomized at both voltages. That is a lead, not a result: it was a side question, the intervals are wide, & neither voltage clears both comparisons with an interval above 0. The stronger motors did not raise success.

### Limits

- The same boxes & guesses as C30, so not a fresh test of the guesses. "Search only" has C30's meaning: a saved photo & a material table, no web lookup.
- A planner, not trained policies; MuJoCo on both sides; the spring tip has not been built; the 12 V motor speed is unverified.
- It differs from C30 (+12.8 points) in the pusher, the boxes, the planner & the simulator, so the cause of the different answer is not known.
- Calibration from test pushes was not tested here. C28 & C30 found it level with randomization that sees the same pushes.

Raw scores & the script: `data/arm_check/` (not in git).
