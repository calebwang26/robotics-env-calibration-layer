# C19: rules for the confirmation run

Written & committed before any of its realities was fitted or run. Code: `payoff/bench_c18.py --confirm`; the decision below is computed by its `decide`. One run on one machine; afterwards only crash fixes, each stated. The method (`payoff/robot_id.py`) & every constant are C18's, unchanged.

**Question:** which robot calibration should be the default: today's fit, the new fit, or the new fit without its two surface settings ("no-surface": contact softness & turning resistance put back to C6's before planning)?

## Seen before this file

All of C18, 10 held-out realities (200 to 209) & 17 objects, open-loop, cm:

| | uncorrected | today's fit | new fit | no-surface | true robot |
|---|---|---|---|---|---|
| true numbers | 14.0 | 5.9 | 4.1 | 3.5 | 3.0 |
| Part B + 5 | 13.4 | 7.9 | 5.3 | never run | 6.4 |

- Today's minus new: true numbers 1.7 [0.3, 2.8] over objects, [-1.0, 4.1] over realities, [-1.9, 4.3] both together; Part B + 5 2.6, [0.7, 4.5], [0.2, 4.9], [-1.1, 6.2]. C18's own criterion was not met for the true numbers.
- Today's minus no-surface, true numbers: 2.3, looked at only afterwards. **No-surface is a candidate because of that look**, so C18 is no evidence for it.
- No mismatch at all: new fit 1.0 (the guard kept C6's robot), today's 6.9, new without the guard 5.5.
- The development realities (100 to 109 & no-mismatch draws 100 & 101), on which the method was built.

Of realities 300 to 339 & the nearly right robots: nothing was fitted, run or looked at (a unit test once generated the settings of `near 0` to `9` to check their range, printing nothing). A smoke check after this file uses 1 object in development reality 100.

## The run

- **Random realities:** `random 300` to `339` (Benchmark v2's ranges).
- **Nearly right robots:** `near 0` to `9`: pusher mass, damping & gain each off by a factor drawn between 1/1.1 & 1.1; pusher friction & the surface are C6's. Scored apart.
- **Objects:** the same 17 that slide, each once per reality, with a new friction & target (episode numbers 102 to 151, never used). The objects are not new, so the result speaks for new robots more than for new objects.
- **Rows,** for true numbers & for Part B + 5 random pushes + CMA-ES: uncorrected, today's fit, new fit, no-surface, true robot.
- Today's fit & the new fit are both redone on this machine. Nothing is reused from C18.

## Comparisons

Open-loop landing error (lost counts 1 m), paired by object & reality; positive means the second lands closer.

1. **Main:** today's fit minus the new fit, for both kinds of numbers.
2. **Also registered:** today's fit minus no-surface, & the new fit minus no-surface, for both kinds.

**Intervals:** percentile bootstrap of the mean over the 17 x 40 table, 10,000 draws. Objects alone & realities alone are shown, but **the one that decides draws objects & realities anew together**. It is the strictest: in C18-like data it is wider than the true uncertainty.

**Two kinds of numbers, one verdict** (Hochberg's rule): a comparison is *closer* if the 95% intervals of both kinds lie above 0, or if one kind's 97.5% interval does & the other's 95% interval does not lie below 0. *Farther* is the mirror image. Anything else is *not shown*, which does not mean "no difference".

**Three comparisons:** there is no further correction between them. Two candidates get a chance to replace today's fit, so the chance of a wrong replacement is up to twice that of one comparison (each at most about 2.5% in that direction; under 1% in simulations shaped like C18). The main comparison is always reported first, whatever the others say.

## Which one becomes the default

A candidate **qualifies** if it is *closer* than today's fit in the random realities & not *farther* than today's fit on the nearly right robots.

| outcome | default |
|---|---|
| neither qualifies | today's fit stays |
| only the new fit qualifies | new fit |
| only no-surface qualifies | no-surface |
| both qualify, no-surface is *farther* than the new fit | new fit |
| both qualify, otherwise | no-surface: it hands two fewer fitted settings to the planner |

If only no-surface qualifies, the report must say that the main comparison did not confirm the new fit. Closed-loop errors, medians, lost episodes & the number of realities won are reported & decide nothing.

## Harm on nearly right robots

Real robots are nearly right, never exactly right, & C18's guard was only tested on exactly right ones. For each fit, uncorrected minus the fit on `near 0` to `9`:

- **harm:** for either kind of numbers, the fit's mean is more than 1 cm worse & the interval (both together, 95%) lies below 0;
- **no harm:** for both kinds, the interval stays above -1 cm;
- **not settled:** anything else. With 10 realities this is a likely answer.

Harm against *uncorrected* does not block a candidate, since today's fit is likely to be harmful there too; being *farther than today's fit* does. If the chosen default harms, the report must say in its first lines that a robot already within 10% should not be calibrated with it. How often the guard kept C6's robot is reported.

## What 40 realities can show

Simulated from C18's differences, split into object, reality & leftover parts, & judged by the verdict above: a gain of **2 cm** in both kinds is found about 80% of the time (1.5 cm: 50%, 1 cm: 20%, 2.5 cm: 95%). If C18's gains (1.7 & 2.6) are real, the main comparison comes out *closer* about 87% of the time. New against no-surface can only show differences above about 1.1 cm (true numbers), so "not shown" is expected there. These rest on 10 realities' spread, so they are rough.

## Limits

As in `docs/c18_rules.md`: the reality is MuJoCo with the fit's own equations, all objects share one surface softness, & encoders are ideal but for noise.
