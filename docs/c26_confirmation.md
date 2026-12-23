# C26: is a calibration that checks itself worth its extra pushes?

Written after development & before anything was run on the robots & episode numbers below. Code: `payoff/self_check.py`, `payoff/bench_c26.py`. **The confirmation has not been run.** Afterwards only crash fixes, each stated.

## The pick

5 test pushes & one fit of 460 worlds, as in C22's larger budget. Then a warning is computed from the same films: the fit's best world against the middle of C22's cloud of worlds that explain them, |difference in log mass| + |in log friction|. **Above 0.50: 3 more pushes sized from the fit, & a second fit of 460 worlds on all 8 films.** It starts from the first fit's numbers with the first guess's spread. Then plan with 9 times today's plans. Below 0.50 nothing changes.

The two answers are not independent searches: the cloud starts from the first 304 worlds of the same fit. An error they share, such as a wrong robot, gives no warning.

## Development: what was seen

17 sliding objects, starting from the `defaults` guess & from a guess 3 times too light. Robots of C20 that C22 & C25 did not use. **Two variants were tried** (this signal & the cloud's width, each at its own 80th percentile, with the same extra pushes). Both were judged on half A (random 400 to 404, near 10 & 11). The rule for choosing was the larger closed-loop main comparison. The choice was committed (`c0ebd73`) before half B (random 405 to 409, near 12 & 13) was run. The robots had been landed on in C20; episode numbers 910 to 943 were new.

Landing, cm (lost counts 1 m), 238 episodes per half, 95% bootstrap over objects & robots together:

| arm | half A, open / closed | half B, open / closed | extra pushes, A / B | simulated pushes, A / B |
|---|---|---|---|---|
| today | 6.52 / 2.60 | 8.66 / 6.29 | 0 | 2,287 / 2,282 |
| larger budget, 5 pushes | 6.13 / 2.85 | 6.98 / 4.21 | 0 | 9,232 / 9,203 |
| self-check | 4.63 / 1.64 | 5.39 / 2.90 | 0.61 / 0.72 | 10,781 / 10,902 |
| random extra, same average number | 5.88 / 2.70 | 6.37 / 3.65 | 0.61 / 0.72 | 9,979 / 10,099 |
| extra pushes always | 4.89 / 2.10 | 4.45 / 1.85 | 3 | 12,934 / 12,944 |

| first minus second, cm; positive: the second lands closer | half A, closed-loop (picked here) | half B, open-loop | half B, closed-loop |
|---|---|---|---|
| **main: random extra - self-check** | 1.05 [0.10, 2.79] | 0.98 [-0.08, 2.25] | **0.74 [-0.94, 2.63]: not shown** |
| the same without the padlock | 1.13 [0.09, 3.00] | 1.06 [-0.05, 2.49] | 0.82 [-0.93, 2.81] |
| the same, random within each object | 0.92 [0.04, 2.63] | 0.86 [-0.23, 2.06] | 0.74 [-0.86, 2.66] |
| larger budget - self-check | 1.20 [0.08, 3.56] | 1.59 [0.24, 3.34] | 1.31 [-0.87, 3.85] |
| self-check - always | -0.46 [-3.24, 1.27] | 0.94 [-0.39, 2.80] | 1.05 [-0.03, 3.97] |

- **Extra pushes repair the numbers where the warning fires.** Error in log mass + log friction, half B: 1.14 -> 0.48 in 57 warned episodes, 0.37 -> 0.29 in 181 others. Random extra minus self-check in that error (*post hoc*): 0.11 [0.04, 0.18].
- **That this lands closer than random extra pushes is not shown on half B,** the only fair check. A few lost objects decide the landing average: over both halves, extra pushes saved 3 of the warned episodes from being lost & lost 2 others.
- **It does not only pick out objects.** AUC for the worst 5%, half B: 0.80, & 0.83 comparing episodes of one object only. The padlock is no longer the worst object from these starts. On C22's episodes: 0.83, within objects 0.75, without the padlock 0.75.
- **Most of the effect comes from the too-light start.** Both halves, closed-loop: 1.47 [-0.32, 3.51] from it, with 33% warned, & 0.21 [-0.18, 0.74] from `defaults`, with 11% warned.

## What it can be worth from Part B's guesses: little

C22's fresh episodes started from Part B's guesses & have all the numbers for the signal. At 0.50 it warns in 12.6% of them. If extra pushes made **every** episode land as with the true numbers (its lost ones replaced by the object's median), the main comparison would be 0.36 cm, & 0.04 without the padlock. A run from those guesses could not show that: simulated, it finds a perfect repair at most 10% of the time. So the confirmation asks whether the self-check works when the guess may be bad, not whether today's pipeline gets better on these 17 objects.

## The run

- **Robots:** `random 540` to `579` & `near 50` to `69`, never fitted or run; fitted by C20's recipe on the spot. All 60 are pooled.
- **Episodes:** 17 sliding objects x 60 robots x 2 starts (`defaults`, 3 times too light) = **2,040**. Episode numbers 710 to 829.
- **Arms:** the five above. "Random extra" is an exact expectation, (1 - share) x larger budget + share x always, with the self-check's own share of warned episodes.
- **No tuning:** signal, 0.50, 3 pushes & budgets stay.

## The pass rule

Closed-loop landing, lost counts 1 m, 95% bootstrap over objects & robots drawn together (`decide`):

- **Works:** random extra - self-check lies above 0 **and** larger budget - self-check does too.
- **Picks the wrong episodes:** random extra - self-check lies below 0.
- **Otherwise not shown,** & it stays off.

If it works, it becomes an option for objects with poor guesses, not a default: the row "always" is reported next to it, & where 3 more pushes cost nothing, always pushing may be simply better. Open loop, each start, results within objects & without the padlock, number errors & costs are reported & decide nothing.

## Power

Development's 476 episodes redrawn at 17 x 60 (both parts of the rule):

| true main difference | 40 robots | 60 robots | 100 robots |
|---|---|---|---|
| 0.9 cm (as measured over both halves) | 70% | **87%** | 94% |
| 0.7 cm | 56% | 74% | 92% |
| 0.45 cm | 36% | 50% | 78% |

Optimistic: half of these episodes chose the signal, the 14 robots are redrawn cell by cell, & objects are the same 17. The smaller rows are the likelier ones.

## Cost

One c8g.16xlarge (64 cores, $2.55 an hour), scaled from C22's run: 60 robot fits 11 minutes; 2,040 episodes of about 33 s on 64 processes 18 minutes; setup about 7. **About 36 minutes, $1.50 to $2.** No API calls & no private data. Meshes: `data/bench_v1/meshes` & `data/bench_v2/meshes`.

```
uv run --locked python -m payoff.bench_c26 confirm --processes 64
```
