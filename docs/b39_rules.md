# B39, step 2: can a direct guess beat "0.20 for everything"? (rules)

Written 2026-12-27, before any paid call. **Approved by the owner on 2026-12-27** (about $0.10, cap $1). **Run the same day: the gate failed, so the final test was not made.** Step 1's results are in `RESULTS.md`, "B39".

**In short**
- Step 1: today's friction table does not beat a single constant on household objects, & names alone can't get below about 0.34 (mean abs ln error).
- So the bar is **one constant, 0.20**, not the table. A constant helps every side of a comparison, so it can't make search win.
- About $0.10 with the pipeline's own model, cap $1.

## The three candidates

1. **One constant, 0.20** (free). What two labs that dragged or pushed whole household objects agree on (0.21 & 0.18). This is the bar for the other two.
2. **The model's direct guess** (paid): "how much friction has *this object* on *this surface* while it slides?", with a middle value & a range. From names; with a photo where there is one.
3. **The average (in ln) of 2 & the names regression** of `eval/answer_keys/friction_b39.py`, trained on every other source. Equal weights, as in B30; not tuned.

## What is asked

`claude-haiku-5-5`, the model the search chain uses, one request per pair, no web search. The prompt gives the two names & asks for the kinetic coefficient as `low`, `middle`, `high`, about 68% sure. It names no data set & shows no example values. One wording, fixed & committed before the first call; at most 5 test calls on made-up pairs to see that the answer parses.

| part | pairs | used for |
|---|---|---|
| development, names only | 272: Yale 215, Factbook 23, IDPP 28, NeRF2Physics 6 | the gate below |
| development, with a photo | IDPP's pairs with a released clip (23) | does a photo add anything to the names? Reported only |
| memory check | 20 Yale pairs: "what did Matheus & Dollar 2010 measure for ...?" | if 5 or more come back within 2% of the paper's number, Yale is no test & the gate uses IDPP & Factbook only |
| **held out**, once | PhyPush (arXiv 2605.26284): 33 + 14 conditions, 4 objects, at most 12 different pairs | the final test |

**Held out also means:** the values are read from PhyPush's figures only after the gate is passed & the guesses for its pairs are saved. A second untouched source, PEER 2005/05 (lab equipment on lab benches), is added if its table can be read. The friction-from-vision set (43 floor surfaces with photos, a robot's foot) stays untouched for a later photo question.

## Gate, on the development pairs

e = |ln(guess / truth)|, static values x 0.78. Paired against the constant 0.20, objects drawn anew, 4,000 draws, seed 0.

- **Go on** if candidate 2 or 3 is at least 0.05 better than the constant on Yale, with the whole 95% interval below 0, & not more than 0.05 worse on IDPP. If both pass, the one with the lower mean over the four sources goes on.
- **Stop otherwise**, & use the constant with an honest range.

The constant comes from these same sources, so it has a head start there. That makes the gate harder, on purpose.

## Final test

One candidate against the constant 0.20 on the held-out pairs, each object & surface pair counted once.

| result | what may be said |
|---|---|
| at least 0.05 better, interval below 0 | a direct guess beats a constant on new objects |
| better, interval includes 0 | not shown |
| worse | don't use it |

**Expect "not shown".** With 12 pairs the interval is about ±0.17. Only a gain of about 0.25 would be found reliably, & names have at most about 0.1 to give. PhyPush also varies weight on the same plastic cube, so its 47 conditions are not 47 tests.

My guess: candidate 2 ends between 0.32 & 0.40 on Yale, so it may pass the gate by a little, & the final test shows nothing.

## Cost

| | requests | estimate |
|---|---|---|
| names, 272 pairs | 272 | $0.06 |
| photos | 23 | $0.01 |
| memory check & parse test | 25 | $0.01 |
| held out | up to 40 | $0.01 |
| **total** | **about 360** | **about $0.10**, cap $1 |

From B36: 847 requests to the same model cost $0.21. A stronger model on the same 272 pairs (Sonnet 5.5 at the prices in `physest/search/ledger.py`, 500 tokens in & 300 out) would be about $1.10 more. Not in the plan.

## What it can't settle

Even a perfect names-only guess is too rough for one blind shove (see the need table in `RESULTS.md`). Passing would improve a default, not make search enough for friction.

## Settled before the first call

What the rules above left open, committed together with the prompt (`PROMPT` in `physest/estimator/b39.py`):

- **Names** are the sources' own words. IDPP's & two of Yale's short labels are written out ("disk" becomes "plastic disk", "veneer" becomes "birch wood veneer"): `WORDS`.
- **A failed answer** is asked once more with a longer limit. If that fails too, candidate 2 counts as 0.20 & candidate 3 as the regression alone. The number of failures is reported.
- **The names regression** never sees the source it answers, as in step 1.
- **Memory check:** 20 pairs drawn from Yale's 215 with seed 39, asked first. If it fires, the gate's first two conditions are judged on the plain average of Factbook & IDPP.
- **Photo:** the last frame of a pair's first clip, with the same prompt plus one line.
- **Final test:** PhyPush only.
