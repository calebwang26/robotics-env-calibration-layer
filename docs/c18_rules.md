# C18: rules for the held-out run

Written & committed before any held-out reality was drawn, fitted or run. Code: `payoff/robot_id.py` (the calibration), `payoff/bench_c18.py` (this run). One run; afterwards only crash fixes, each stated.

**Question:** does a more accurate robot calibration make planned pushes land closer than today's (A19's fit, as in Benchmark v2), & is it safe where the robot was already right?

**Seen before this file:** everything about realities random 100 to 109 & "no mismatch" draws 100 & 101, on which the method was developed. In its final form it landed 4.2 cm off there with the true object numbers against 9.1 for today's fit, & 3.1 against 1.1 uncorrected where nothing was wrong (no guard yet). The Part B rows were never run. Realities 200 & up: nothing. A Mac reboot interrupted development; no held-out job had been started.

## The method ("new fit")

1. **Recorded:** the camera as in Benchmark v2; the hand's position from the robot's joint encoders at the same 25 frames per push (0.5 mm error per reading & 0.5 mm per push, stated by us, worse than an industrial arm's); 4 free moves with nothing in the way.
2. **Kit pushes:** the same 3 objects x 5 pushes, but one by one: 1.4 times harder after a push that moved the object under 5 cm, softer after one over 30 cm.
3. **Fitted:** pusher mass, damping, gain, pusher friction, contact softness & turning resistance, plus each object's hidden friction & center of mass.
4. **Search:** free moves give gain / mass & damping / mass; the remaining scale is found on three shrinking grids, each object fitted on its own; the best four are refined jointly. The sensors' noise is inflated by 10, then 3, then 1 mm on the way.
5. **Guard:** C6's own settings are kept if they explain the free moves as well (half chi-square within 4.6) & the kit's films about as well (score under 1.2 times the fit's). It is judged on the recordings of the fit, not on held-out pushes. In development it separated cleanly: 0 & 0.7 to 0.9 with no mismatch, over 390 & over 5 in every random reality.

All constants are those in `payoff/robot_id.py` at this commit.

## Held out

- **Realities:** `random_reality(200..209)` (Benchmark v2's ranges) & 4 draws with no mismatch ("same" 200 to 203: the recordings, kit friction & search differ, the robot is C6's).
- **Objects:** Benchmark v2's 17 that slide. Each meets each reality once, with a new friction & target (episode numbers 400 to 413). Tipping & rolling objects are not run.
- **Today's fit** is run on the same realities with the same kit objects & kit friction, on its own recording (camera, random pushes), at its own budget.

## Rows

True object numbers, & Part B + 5 random pushes + CMA-ES, each planned with: the robot uncorrected, today's fit, the new fit, the true robot. True numbers also with every setting known, & for what each part is worth:

| row | what it isolates |
|---|---|
| new search, camera only (first 5 realities: it is slow) | better fitting & more settings, on today's recording |
| new fit, random pushes | + encoders & free moves |
| new fit | + kit pushes that adapt |
| new fit, C6's surface | without its two surface settings |
| new fit, no guard (no-mismatch draws) | without the guard |

The camera-only search has no free moves to give it the ratios, so it draws whole robots at random: it is a different, weaker search, & what it lacks is not all information.

## Scores

Open-loop landing error (v2's: lost counts 1 m), closed-loop next to it. 95% bootstrap intervals over the 17 objects & separately over the realities; the second matters most, since realities are what varies. Means, medians, lost episodes & the settings' errors.

**Main comparison:** today's fit minus the new fit, open-loop, random realities, for the true numbers & for Part B + 5.

**Success:**

1. *Closer:* for the true numbers, both intervals lie above 0. For Part B + 5 the same is claimed only if both of its own do.
2. *Not harmful:* with no mismatch, the new fit's mean is within 1 cm of uncorrected, for both kinds of numbers; & in no random reality is it more than 1 cm worse than uncorrected (mean over the 17 objects).

Everything else is secondary. An interval that includes 0 means "not shown", not "no effect".

## Limits, stated now

- The guard helps exactly where the robot equals C6's settings, which no real robot does. The row without it says what a fit costs then.
- All objects of a reality share contact softness & turning resistance, so fitting them on the kit carries over to the scored objects by construction.
- The reality is MuJoCo with the same equations as the fit: no motor lag, stiction or encoder drift.
