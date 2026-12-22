# C22: rules for planning over all object numbers that explain the test pushes

Written & committed before any fresh reality was fitted, run or looked at. Code: `payoff/posterior.py` & `payoff/bench_c22.py`; the decision is computed by its `decide`. One run on one machine; afterwards only crash fixes, each stated.

**Question:** after 5 test pushes, do planned pushes land closer if the plan has to work on average in 8 worlds that all explain the films, instead of in the single best one?

## The method

1. **CMA-ES as today** (300 worlds, same answer), with every world it simulated kept.
2. **A sampler** starts from the good ones, simulates 160 more worlds & weighs each by how well it explains the films. 8 equally likely worlds are picked from it, with their correlations: typically more mass goes with less friction (-0.9).
3. **The planner** scores each plan by its mean cost over the 8. Forces are sized with the middle of the cloud.

**How wide.** Each frame may be off by the camera's noise & by 10% of how far the object had moved (C16's constant, not tuned again). On top comes one factor, `WIDEN` = **3**: misfits count as if all error stds were 3 times larger. It was picked on development realities as the one of 3, 4 & 5 whose 68% & 95% ranges missed their promise least in total. Before that, factors 1 to 7.7 & two other error models (the camera's noise alone, & 3% instead of 10%) were tried on 41 to 145 of the same episodes; the narrow ones held the truth far too rarely, 7.7 too often.

**The mean, not the worst case.** The mean of the worst 2 of 8 worlds landed 0.5 cm (random) & 0.9 cm (near) farther than the mean of all, neither shown. It is dropped.

## Seen before this file

Development: 17 objects x 11 random & 6 nearly right realities of C19 (their fits by C20's search), one draw each, starting from the `defaults` estimate because Part B's files are private. 289 episodes, open-loop / closed-loop mean, cm:

| planned with | random | near | simulated pushes |
|---|---|---|---|
| true object numbers | 4.6 / 1.3 | 4.7 / 1.9 | 768 |
| today's single guess | 6.5 / 2.5 | 7.3 / 3.5 | 2,287 |
| single guess, larger budget | 4.9 / 1.6 | 6.3 / 2.9 | 9,232 |
| independent draws | 4.5 / 1.7 | 5.6 / 4.5 | 9,232 |
| **set** | **3.4 / 1.6** | **4.1 / 2.2** | 9,232 |
| middle of the cloud, single guess | 5.1 / 1.5 | 7.5 / 2.1 | 3,088 |

- Larger budget minus set, open-loop: 1.5 [0.3, 2.8] random, 2.2 [0.4, 4.7] near. Closed-loop: 0.0 [-0.7, 0.9] & 0.7 [-0.5, 2.5].
- **The gain is fewer large misses, not a better typical landing:** the median difference is 0.1 cm, & the larger budget lands within 2 cm slightly more often (52% against 48%).
- Independent minus set: 1.1 [-0.3, 3.4] & 1.5 [-3.7, 7.0]. That the correlations matter is not shown.
- The set also lands closer than the true object numbers (1.2 cm, not shown). A plan that works in several worlds may also forgive a slightly wrong robot & surface.
- **The ranges are not fully honest:** the truth is inside 68% / 95% in 74 / 89 (random) & 75 / 91 (near) of cases; for the mass 64 / 82 in random realities. All four numbers together: 53 / 68 & 71 / 80, so the joint shape is still too narrow. Friction & mass stds are about 0.11 on a log scale.

`WIDEN` & the mean were picked on these same episodes, so the numbers are somewhat too good.

Of the fresh realities nothing was fitted, run or looked at. The tests check only their names & episode numbers.

## The run

- **Realities:** `random 500` to `539` & `near 30` to `49`, shared with C21. Scored apart.
- **Robots:** `robot_id.robot_to_plan_with`'s recipe (C20's search, the guard, the surface put back). Read from `data/c21/fits.jsonl` where present, else fitted by this script.
- **Objects:** the 17 that slide, once per reality, new friction & target (episode numbers 600 to 659).
- **Rows,** all from Part B's estimate + the same 5 random pushes + CMA-ES: today's single guess, single guess with the larger budget, independent draws, the set. Also the true object numbers.
- **Larger budget:** as many simulated pushes as the set. CMA-ES gets the sampler's 160 worlds; the planner tries 9 times the plans (3 times per round, 3 times the rounds), since the set plans in 8 worlds & in their middle.
- **Independent draws:** the set's own 8 values of each number, dealt out to the worlds at random. Same spread, same middle, no correlation.

## Main comparison

**Larger budget minus set, open-loop, random realities.** Landing error, lost counts 1 m, paired by object & reality; positive means the set lands closer. 95% bootstrap interval of the mean that draws objects & realities anew together, 10,000 draws, as in C19. *Closer* if it lies above 0, *farther* if below, else *not shown*.

The larger budget is the opponent because today's guess is cheaper: beating only that could be bought with computing alone.

## What is adopted

The first line that applies (all open-loop):

| outcome | result |
|---|---|
| the main comparison is *farther*, in the random or the near realities | the single guess stays |
| it is not *closer* in the random realities | the single guess stays; a gain is not shown |
| it is *closer*, but today minus set is not | the single guess stays |
| both are *closer* & independent minus set too | plan over the set where all pushes are planned up front; the correlations are part of the gain |
| both are *closer*, independent minus set is not | the same; that the correlations matter is not shown |

Adopted means the default for new work that plans all pushes up front. For planning with a look in between, the closed-loop result is reported with its interval & no gain is claimed unless that interval excludes 0. Medians, shares within 2 cm, lost objects & the coverage of the ranges are reported & decide nothing.

## What the run can detect

Development's differences, split into object, reality & leftover parts & redrawn at 17 x 40:

| true gain | larger budget minus set (main) | today minus set | independent minus set |
|---|---|---|---|
| 0.5 cm | 20% | 3% | 4% |
| 0.75 cm | 68% | 14% | 13% |
| 1 cm | 95% | 29% | 24% |
| 1.5 cm | 100% | 73% | 70% |
| 2 cm | 100% | 96% | 94% |

So the main comparison finds about **0.8 to 1 cm**. This is optimistic: 17 development realities showed almost no spread between objects or realities, & one lost object more or less changes a mean by 0.15 cm.

## What is expected

- **Open-loop: a smaller gain than in development, about 0.5 to 1.5 cm** over the larger budget. Part B's estimate is better than `defaults`, so the test pushes are gentler & the fits may be better or worse; C3 also found little to gain from good guesses. "Not shown" is quite possible.
- **Today minus set:** 1.5 to 3 cm, part of which is only the larger budget.
- **Closed-loop:** nothing.
- **Correlations:** probably not shown.

## Limits

As in `docs/c19_rules.md`: MuJoCo on both sides, objects that are not new, ideal encoders but for noise. The start from Part B's files was tested only on a made-up box. The set needs about 4 times the simulated pushes of today's guess.
