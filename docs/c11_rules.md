# C11: plan from the median of Part B's mass (rules)

Written & committed before the reruns. Tracker item C11, approved by the owner.

**The change.** Part B writes a mass as the mean & std of a lognormal. The planner, the test-push sizing, CMA-ES's start & the editor's start used that mean; for a wide spread it sits far above the median (bowl: 385 g median became 967 g). `payoff/median.py` (`centred_on_median`, one small helper with a test) re-writes Part B's starting estimate so that mass & friction (the two quantities the calibrators' search treats on a log scale) read as their median exp(mu), mu = ln(mean) - s2/2, s2 = ln(1 + (std/mean)^2). It is applied in one place, `real_objects.starting_estimate`, which both C6 & Benchmark v1 call for the Part B rows. The std is scaled by the same factor, so the log-scale spread the calibrators use for CMA-ES's first step (`search_coordinates`) is unchanged; the search ranges & step limits are unchanged. `ParamEstimate` & the shared format are not touched.

**Nothing else changes.** Same code for the planner, calibrators, editor, reality, seeds & draws; no API calls (Part B estimates replayed from the saved files); same row list.

**Rows expected to change:** the Part B rows only: "Part B", "Part B + small calibration", "Part B + large calibration" (C6), & the Part B + 2 / + 5 pushes rows with CMA-ES & the editor (Benchmark v1 & the C6 editor run). Calibrated answers are point estimates, so they are not re-centered; they change only because they start from, & their test pushes are sized from, the median.

**Rows expected to reproduce exactly:** truth (std 0 is returned untouched) & defaults (the C3 default is not passed through the helper: its 0.65 kg is the mean of its lognormal & stays the number planned with), with & without calibration. Checked after the runs by comparing every episode's numbers against the saved results of the previous runs; the outcome is stated in RESULTS.md & the PR.

**Not changed, on purpose:** the C3 defaults (see above), the sampling planners of C3 (they use `mass_log`), & the MAP prior's weight. C7's & C8's scripts, if rerun, also start Part B from the median now; their published numbers are as they were.
