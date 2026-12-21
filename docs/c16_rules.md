# C16: keep-start, chosen test pushes & a tested uncertainty (rules)

Written & committed before any scoring draw. Tracker item C16. No paid API calls, no training. Simulation only: "reality" is simulated, friction & center of mass are drawn, only mass & size are measured (YCB).

## The three options (all off by default)

1. **keep-start** (`payoff/editor.py`): the editor's starting estimate competes with its 5 rounds on `path_loss`. No extra simulation.
2. **chosen pushes** (`payoff/active.py`, `choose_pushes`): 12 candidate pushes, each made as `plan_pushes` does but sized to another plausible weight & friction; each simulated in 32 worlds drawn from the belief; candidates with more than a 5% believed chance of tipping (20 degrees) or leaving the 1 m view are dropped (if all are, the least risky are kept); of the rest, make the one that should leave the least summed variance of the four numbers (in prior variances). Then update the belief with the recording (96 worlds) & repeat. The belief starts at the estimate's mean & std (lognormal for mass & friction). The truth is reached only by making the push.
3. **tested std** (`tested_belief`, `with_std`): 160 worlds drawn around the calibrator's answer, weighted by prior x likelihood / how often they would be drawn; the std is the root mean square distance of the weighted worlds from the calibrator's answer. The means do not change.

A8 scores a push by telling particles apart pair by pair. Here the score is the same quantity (expected remaining variance) from a straight-line fit instead, because nearly any push tells 32 worlds in 4 dimensions apart. A8's score was not run here, so this is a design argument & not a result.

## What was looked at first (development draws only, seed offsets 700 to 720)

- **Tempering for the tested std.** Misfit divided by T in {3, 10, 30, 100}, each frame's error std widened by a share s in {0, 0.03, 0.1} of the distance moved: 72 episodes (18 objects x 2 draws x both worlds below), CMA-ES & editor, 2 & 5 pushes. **Rule: the narrowest pair (geometric mean std of friction & mass) whose coverage, pooled over calibrators, push counts & the four numbers, is at least 68% & 95% in each world.** It picks **T = 3, s = 0.03** (83% / 96% where reality is the simulator, 73% / 96% in the robot world). An earlier grid (offset 700, drawing worlds from the prior rather than around the answer) had been seen when the rule was written down, & motivated drawing around the answer.
- That grid also showed what limits the width: 160 worlds, & the floor of 8 effective worlds, more than T. The recording usually has to be counted less than fully (`power` < 1). So the tested std is a cautious width, not a sharp posterior.
- **Choosing** uses T = 30, s = 0.1, set once by hand after the first grid. One comparison was seen (36 episodes, numbers only, no landings): chosen pushes cut the editor's friction error from 11% to 4% (Part B, 2 pushes) but did not help CMA-ES at 2 pushes (25% to 36%). "Resized" pushes (same candidates & belief, a random safe one) were in between; they are not in the scored run, to save time.
- keep-start never kept the start in 432 development runs. The scored run is expected to show no difference.
- 12 timing episodes; their landing tables were printed to a log & only the truth row in the robot world was read.

## The scored run

- Seeds 1000 x YCB number + **900** + draw; 18 objects. One run, crash fixes only, each stated.
- **same:** reality is the planner's simulator. 5 draws per object, from Part B & from defaults.
- **robot:** reality has Part A's pusher (0.5 kg, damping 5); the simulator was corrected by a robot calibration on 3 known objects (A19's method, 3 kits fitted for this item, `bench_c16.ROBOTS`; draw d uses robot d mod 3). 3 draws per object, from Part B only.
- Rows: truth, each start without pushes (the "prior only" row), & {start} x {2, 5 pushes} x {random, chosen} x {CMA-ES (C6's 100 / 300 worlds), editor (`c6_editor_300k.pt`), editor + keep-start}. 2 pushes are the first 2 of the 5.
- Landing error open- & closed-loop as in C6; error of each number; coverage at 68% & 95% of the calibrator's own std & the tested std, on the scale of the prior (log for friction & mass); runs simulated (one push in one world) & seconds.
- Paired by episode; 95% bootstrap over the 18 objects (`payoff/metrics.py`).

## Main comparisons, fixed now

Open-loop landing in the "same" world:

- **M1:** chosen minus random, editor, Part B, 2 pushes.
- **M2:** chosen minus random, CMA-ES, Part B, 2 pushes.
- **M3:** keep-start on minus off, editor, over all its rows.
- **M4:** coverage of the tested std, pooled over the four numbers, for CMA-ES & the editor.

Verdicts:

- M1 & M2: "helps" if the interval lies below 0, "hurts" if above, else "not shown". The other chosen-minus-random rows (5 pushes, defaults, closed-loop, robot world) are reported next to them, none dropped, & not called settled on their own.
- M3: "helps", "hurts" or "not shown" the same way; if the start is never kept, say so.
- M4: "honest" if the pooled 68% & 95% coverage intervals over objects do not lie wholly below 68% & 95%; "overcautious" if they lie wholly above. The same is reported for each calibrator's own std.
- Recommendation: an option is recommended for a benchmark only if its main comparison helps (or its coverage is honest where the calibrator's own is not). The cost in simulated runs is stated next to it.

## Limits, known now

Few draws (5 & 3 per object), one editor, one held-out reality with 3 robot fits. Part B was tuned on these YCB objects. The prior's std for the center of mass (14% of the side) is twice what the truth is drawn from (7%), which alone makes center-of-mass coverage generous. Reality & simulator are both boxes in MuJoCo.
