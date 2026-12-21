# B30 rules: does combining two weight guesses beat each alone?

Written & committed BEFORE any paid call & before any per-object result was seen, fixed by the master agent.
Code: `physest/estimator/b30.py`. Results: the "B30" section at the end of Part B in `RESULTS.md`.

## Inputs (B29's methods, rerun exactly as merged)

Same 393 weighed objects as B29 (HILO, Physics 101, image2mass household). Same code & prompts
(`physest/estimator/b29.py`: `estimator_answer`, `ask("direct", ...)`, `DIRECT_PROMPT`, the max_tokens crash retry).
Classify-then-weigh is not run (no classify calls, no density table). Data & checkpoints are copied from
`b15-estimator-v2`. The cache is new, so the run costs about $0.21 (Haiku, ledgered); cap $1.

- **Estimator:** `exp(mu)` is its median `m_e`; log-std `s_e = (ln high - ln low) / 2`, which is exactly the sigma
  b29 recovered from the estimate's mean & std.
- **Direct:** point `m_d` = `mass_kg`; log-std `s_d = (ln high_kg - ln low_kg) / 2`. The prompt asks for a range it is
  about 68% sure holds the truth, which is already a one-std interval in log space, so no conversion is needed.

## Combinations (fixed; not tuned or changed)

All in log space.
- **C1 (primary):** log mass = (ln m_e + ln m_d) / 2; log-std = `s_e`.
- **C2 (secondary):** `w = (1/s_e^2) / (1/s_e^2 + 1/s_d^2)`; log mass = `w ln m_e + (1-w) ln m_d`;
  log-std = `1 / sqrt(1/s_e^2 + 1/s_d^2)`.
- A prediction's range is `exp(log mass -/+ log-std)`, so "truth inside" means inside mean +- 1 log-std.

## Missing answers

- An answer is missing if it is absent, failed to parse, or has a non-positive mass or range end.
- Missing one: the combination uses the other alone (its own median & log-std). The count is reported.
- Direct with a valid mass but a degenerate range (`s_d <= 0`, i.e. high <= low): C1 still uses it (C1 needs no `s_d`);
  C2 falls back to the estimator alone for that object (counted).
- Both missing: the object is dropped for every method (count reported). Estimator & direct are scored on the
  same objects as the combinations.

## Metrics (per set & pooled; as in B29)

For prediction p & truth t, e = |ln(p / t)|: median & mean e, share within 1.5x & 2x, truth inside mean +- 1 log-std,
for estimator, direct, C1, C2.

Paired comparison: for each object d = e(C1) - e(other), other = estimator or direct. Report the mean d with a
95% bootstrap interval over objects (seed 0, 4000 resamples, percentile). Negative = C1 better.
Pooled only (per set also listed).

## Caveat fixed in advance

These are the SAME 393 objects B29 reported on; the combination was chosen after seeing B29's tie. A gain here
needs confirming on fresh objects.
