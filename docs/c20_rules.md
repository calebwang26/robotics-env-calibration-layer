# C20: rules for testing the new search

Written & committed before any of its realities was fitted, run or looked at. Code: `payoff/bench_c18.py --search`; the decision is computed by its `decide_search`. One run on one machine; afterwards only crash fixes, each stated.

**Question:** does C20's search (`robot_id.C20`) find the robot's common scale (pusher mass, damping & motor gain, all off by one factor) better than C19's (`robot_id.Recipe()`), & should it become the default for new work?

## What was wrong & what changed

Same recordings, same settings fitted, same score. Only the search differs.

1. **A limit was hit.** The free moves were fitted with the pusher's mass held at 0.1 kg. A pusher of 0.35 kg with gain 0.9 then needs gain 0.26, below the allowed 0.3. The fit stopped at the limit with gain / mass up to 28% wrong, & every scale tried afterwards kept that error. Now the gain is held at 1 instead.
2. **The scale was chosen by luck.** Each kit object was fitted alone & roughly: even at the true scale the answers scored several times worse than the truth, so scales could not be told apart. The refinement after that could not repair it: it moved the mass alone, which breaks the ratios the free moves fix within 0.2%, so it never moved. Now the scale & all objects' numbers are searched together (CMA-ES), & the refinement moves mass, damping & gain together.

No score threshold & no retry is used: searching again from a bad answer gave better scores but not better masses.

## Seen before this file

Development on random 300, 301, 305, 331, 339 & near 3 (the bad ones), random 102, 203, 208, 310, 318, 320 & near 5, & the no-mismatch draws 100 & 101. The last tuning step (32 robots per round instead of 16) was chosen on 300, 305, 339 & near 3. Results are in the pull request. All of C18 & C19 was known.

Of random 400 to 439 & near 10 to 29: nothing was fitted, run or looked at. The tests check only their names, seeds & episode numbers.

## The run

- **Realities:** `random 400` to `439` (Benchmark v2's ranges) & `near 10` to `29` (mass, damping & gain each within 10% of C6's). Scored apart.
- **Fits:** both searches on the same recordings, both on this machine.
- **Objects:** the same 17 that slide as in C19, each once per reality, with a new friction & target (episode numbers 205 to 264, never used).
- **Rows,** for true object numbers & for Part B + 5 random pushes + CMA-ES: uncorrected, C19's default, new default, true robot. Both defaults are the guarded fit with the surface put back to C6's.

## Main: the size of the scale error

|ln(fitted / true pusher mass)|, before the guard. C19's minus C20's, paired, mean over the 40 random realities, with a 95% bootstrap interval over realities. Next to it: in how many each search is more than 10% off (above ln 1.1). The nearly right robots get the same table; it decides nothing.

## Second: landing

Open-loop landing error (lost counts 1 m), C19's default minus the new default, judged as in C19: 95% & 97.5% intervals that draw objects & realities anew together, & one verdict from the two kinds of numbers (*closer*, *farther* or *not shown*), for random & for near realities.

## What is adopted

The first line that applies:

| outcome | default for new work |
|---|---|
| landing is *farther* in the random or the near realities | C19's search stays |
| the mean scale error is larger with C20's search, or more fits are over 10% off | C19's search stays |
| the interval of the main comparison lies above 0 | C20's search; its smaller scale error is confirmed |
| otherwise: smaller, but the interval includes 0 | C20's search, as a correction only; the report must say that a gain is not shown |

**Why the last line adopts without proof:** the limit is a plain fault, & it strikes only about 1 random robot in 10 (gain / mass below 3 per kg). In 40 realities that is about 4, & a bootstrap interval cannot exclude 0 if fewer than about 4 of 40 carry the gain, however large it is. So "not shown" can easily happen by the luck of the draw.

If C20's search is adopted, `robot_to_plan_with` switches to it. C18's & C19's rows keep the old search in every case. Closed-loop errors, medians, lost episodes, scores & fit times are reported & decide nothing.

## What landing gain is likely

**Little, & probably not shown.** In C19 the 4 bad fits of 40 landed 9.1 cm off with the true numbers against 5.0 for the others. Repairing them entirely gives about 0.4 cm on average. With Part B + 5 pushes the bad fits cost nothing visible (3.9 against 6.6 cm), so about 0 there. C19's design finds 2 cm about 80% of the time & 1 cm 20%. The case for the new search is therefore fewer badly wrong robots, not a better average landing.

## Limits

As in `docs/c19_rules.md`: the reality is MuJoCo with the fit's own equations, the objects are not new, & encoders are ideal but for noise. C20's search needs the free moves.
