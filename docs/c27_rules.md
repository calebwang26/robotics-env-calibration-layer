# C27: rules for C25's pick, started from Part B's own guesses

Written & committed before any robot or episode below was fitted, run or looked at. Code: `payoff/bench_c27.py`; its `decide` computes the decision. One run on one machine; afterwards only crash fixes, each stated.

**Question:** when the first guess is the one Part B really gives, does C25's pick land pushes closer than one fit with the same amount of simulation?

## Why this run exists, openly

- **C25 failed its own rule.** From the `defaults` start the pick was 0.66 cm closer [-0.52, 1.69]: not shown, so nothing was adopted.
- **This run was prompted by a row that decided nothing there:** from a guess 3 times too light the pick was 2.87 cm closer [0.69, 5.88]. That row was seen before this file was written. A follow-up chosen because one of several rows looked good is a second chance, so it gets one comparison, new robots & no further follow-up.
- **Nothing about the pick is new.** No option is added & no setting changed: the rows are C25's `CONFIRM` recipes themselves (a test holds this). C25 listed Part B's start as not tested.

## The run

- **Robots:** `random 540` to `579` & `near 50` to `69`. C26 reserved them & never fitted or ran them. Fitted here by C20's search with its guard, the surface put back (`robot_id.robot_to_plan_with`'s recipe).
- **Objects:** the 17 that slide. They are not new: the pick was developed on them.
- **Start:** Part B's saved estimates, as in C22.
- **Episodes:** 7 per object & robot, **7,140** in all, each with a new friction & target. Episode numbers: the first 420 of `FREE` in the code (30 to 99, 152 to 199, 265 to 279, 312 to 339, 357 to 399, 414 to 499, 560 to 599, 660 to 699, 944 to 993), used or reserved by no item.
- **Rows:** `same cost` (one fit, 545 worlds, 9 times the plans) & `pick` in every episode; `today` & `truth` in the first of the 7 only, because they decide nothing.

## The one main comparison

**Same cost minus pick, closed-loop landing, all 60 robots together.** Lost counts 1 m, the 7 episodes of a cell are averaged, 95% bootstrap over objects & robots drawn anew together (C19's `both`). *Closer* if the interval lies above 0, *farther* if below, else *not shown*. Both groups are pooled because each alone would be weaker still.

**No harm:** the same comparison on the 20 nearly right robots alone must not be *farther*. Its interval will be about +-0.7 cm wide, so a smaller harm can go unseen; the interval is reported.

| all robots | near robots | what is adopted |
|---|---|---|
| any | *farther* | nothing |
| *closer* | otherwise | the pick, as the default for new work that starts from Part B's guesses & looks between pushes |
| *not shown* | otherwise | nothing; the pick is closed, with no further follow-up |
| *farther* | otherwise | nothing |

Reported beside it, deciding nothing: `today` & `truth`, open loop, errors of the numbers, medians, lost episodes, each object, all without the padlock, & whether the gain sits where the first guess was bad (objects whose mass is guessed 1.5 times too light, nearly right, 1.5 times too heavy; & quarters of the first guess's error).

## What the run can detect: probably not enough

**A gain of 0.6 cm is found in 85 to 92% of runs only if every object gains it. If it all comes from the padlock, in 2%.** The second looks closer to the truth.

Share of simulated runs in which the main comparison comes out *closer*. Two sources of episode noise, C25's & C22's, each object's mean removed & the gain put in its place:

| gain, cm, on average | 1 episode per cell | 3 | 5 | **7** |
|---|---|---|---|---|
| 1.0 on every object | 46 to 59% | 90 to 96% | 98 to 99% | **100%** |
| 0.6 on every object | 19 to 20% | 48 to 55% | 74 to 79% | **85 to 92%** |
| 0.6, half of it from the padlock | 12 to 17% | 26 to 43% | 42 to 65% | **56 to 78%** |
| 0.6, all of it from the padlock | 2% | 1 to 2% | 1 to 2% | **2%** |
| 0.3 on every object | 4% | 9 to 11% | 18 to 27% | **30 to 32%** |

More episodes do not help the padlock case: a bootstrap over 17 objects leaves any one of them out in 36% of its draws.

**Why the padlock case is the likely one:**

- **Few guesses are too light.** The pick's clear gain came from guesses 3 times too light. Of Part B's 17 masses, as calibration receives them, only the padlock is like that: 37 g for a true 304 g (its estimate says 103 g on average; calibration starts from the median). The pudding box is 1.5 times too light. Six are 1.9 to 7 times too heavy, as most of C25's `defaults` start was (up to 23 times), where no gain was shown. Nine are within 1.5 times.
- **There is little left to win elsewhere.** In C22, also from Part B's guesses, the larger budget landed 0.56 cm farther than the true numbers, closed-loop, over its 60 robots: 11.6 cm on the padlock & -0.1 on the other 16 together. The true numbers there had a ninth of the plans, so the real room is somewhat larger.

So *not shown* is the expected outcome, even if the pick does repair guesses like the padlock's. The by-object table would show that as a lead about one object, not as a result.

## Cost

About **77 minutes on one c8g.16xlarge, $3.30**: setup 8, 60 robot fits 11, episodes 56, loading 2. The episodes' time comes from C25's confirmation (1.43 ms per simulated push at 64 processes). The limit is 90 minutes. If the machine is stopped first there is no decision; the same command resumes, but more time needs a new yes.

## Limits

As in `docs/c22_rules.md`: MuJoCo on both sides, objects that are not new, one guess per object, 2 task pushes & so 1 refit per episode.

The code was run once from robot fit to report on used robots (`--smoke`: random 400 & near 10, the bowl & the plate, episode numbers 0 to 3), after this file was committed.
