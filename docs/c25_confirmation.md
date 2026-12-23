# C25: does the development pick repeat on new development episodes?

Written & committed before any landing with the pick was run, on any episode. Code: `payoff/bench_c25.py confirm`. If the pick does not repeat, no further option is added & the negative is written up.

## The pick

Five test pushes as before, but **1, then a fit, then 4 sized from that fit**; the loss is `film_nll` (camera noise & 10% model error, C22) with the first guess as a prior; after each task push but the last, its film joins the data & the fit is refined from the last answer (72 worlds); 9 times today's plans.

**The prior is C7's** (`MapCalibrator`), which was negative on fresh draws: 9.0 against 9.2 cm, & good masses got worse. C8 traced that to a search that stopped short of its own best answer. What differs now: 430 worlds in the last fit instead of 104, 5 pushes instead of 2, each error std widened by the model error & then by C22's factor 3 (C7 counted camera noise alone), & a calibrated robot. The prior is always the first guess, never a later fit.

## Why it was picked

From about 30 rows, on episode numbers 800 to 816 only. So its numbers there are too good. Errors are |log mass| + |log friction|, mean +- standard error, 96 episodes per start:

| fit, about 2,320 simulated pushes | `defaults` start | 3 times too light | true mass & friction |
|---|---|---|---|
| one fit, today's loss | 0.384 +- 0.061 | 0.609 +- 0.065 | 0.293 +- 0.033 |
| one fit, noise loss | 0.309 +- 0.043 | 0.640 +- 0.070 | 0.283 +- 0.031 |
| one fit, prior | 0.300 +- 0.044 | 0.538 +- 0.053 | 0.263 +- 0.033 |
| 2+3, prior | 0.317 +- 0.036 | 0.434 +- 0.045 | 0.272 +- 0.027 |
| 1+1+3, prior | 0.336 +- 0.039 | 0.357 +- 0.042 | 0.231 +- 0.024 |
| **1+4, prior** | **0.280 +- 0.030** | **0.364 +- 0.041** | **0.242 +- 0.026** |

Paired, one fit with today's loss minus 1+4 with the prior: 0.10 +- 0.12, 0.25 +- 0.13 & 0.05 +- 0.07 (95%). Only the too-light start is clear.

Landings were run only without the prior (289 episodes from `defaults`, 145 too light, planned with today's number of plans unless said). No stage row was shown to land closer. Learning after the task push was shown once in 10 looks, from the too-light start: 0.20 cm [0.02, 0.52]. Today minus larger budget (460 worlds & 9 times the plans), closed-loop from `defaults`: 0.92 cm [0.16, 2.45]; the plans alone 0.77 [-0.58, 2.94], the worlds alone 0.22 [-1.74, 2.67].

## The run

17 sliding objects x development's 17 robots, new friction & targets (episode numbers 817 to 884, unused). Starts: `defaults` 4 draws, 3 times too light 2, true mass & friction 2: 2,312 episodes. The robots & objects are the ones the pick was made on; only the episodes are new.

**Same cost:** one fit with today's loss, given the simulated pushes of the pick's three fits (545 worlds), & the same 9 times the plans.

## What counts as repeating

Closed-loop landing error (lost counts 1 m), draws averaged, 95% bootstrap over objects & robots together (C19's `both`).

- **The pick repeats** if same cost minus pick lies above 0 from the `defaults` start & not below 0 from the true start.
- **The budget split repeats** if today minus 9 times the plans does, by the same two conditions.

Everything else (open loop, the too-light start, each ingredient, number errors) is reported & decides nothing.
