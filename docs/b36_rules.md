# B36 rules: the old weight guess against the new one, on weighed objects never used here before

Written & committed BEFORE any paid call & before any weight guess, by either path, was computed on these objects. Code:
`physest/estimator/b36.py` (runner & scorer), `physest/datasets/weighed_fresh.py` (labels & photos). Object list:
`docs/b36_objects.csv`.

## Why

#77, #79 & #80 (B33 to B35) changed how a weight is guessed. They were checked only on the objects that had suggested
the changes, so the gains reported there are flattered. This test asks: on objects nobody here has looked at, is the new
guess better, worse, or can we not tell?

## 1. The objects

| set | what | weight | size | photo | licence |
|---|---|---|---|---|---|
| `arc` | shop products of the Amazon Robotics Challenge 2017 | weighed by the JSK lab, University of Tokyo (its file says "Measured on 2017/06/24"); a second team, ACRV, weighed its own copies | Amazon's item file | JSK's photo from above, on black | BSD-3-Clause repository |
| `asos` | supermarket products, Australian Supermarket Object Set (arXiv 2509.09720) | the paper's Table 2. **How it was obtained is not stated.** Tins weigh more than their printed contents (baked beans 485 g), so it is not copied from the label | same table | render of a photographed 3D model, on white | CC BY 4.0 (dataset record) |
| `met` | tableware & small household things, Metropolitan Museum of Art | the museum's catalogue weight, required to agree with the pounds & ounces printed next to it | same catalogue text | museum photo | CC0 (public-domain objects only) |

None of the weights comes from a shop listing. Nothing downloaded is committed; the list holds ids & names only.

**Not used before.** Used so far for training, tuning, scoring or audits: ABO (& ABO-500), image2mass & its household set,
HILO, Physics 101, VisPhysQuant, 32 YCB objects, the search chain's product lists, XDen-1K (derived mass), Open Food
Facts & the 1999 packaging thesis (containers), EMMa (metadata). Left out on purpose: the other YCB objects (the
Benchmark v1 rules were written while looking at them).

**Selection, fixed in code, by name, size, label text & photo only:**
1. `arc`: every product JSK weighed that has a size & a photo in the repository. `asos`: all 50.
2. `met`: public domain; object name on a fixed list of vessels, tableware, lights, boxes & small tools; exactly one weight &
   one full size (three sides, or height & diameter) in the text; no wording about parts, pairs, fragments; metric &
   imperial weight agree within 5% (or 2 g); 5 g to 20 kg; every side 1 mm to 1.5 m; has an open-access photo.
3. `met` photos were looked at by eye. 21 that do not show one whole object (pairs & sets, broken pieces, one underside)
   are named in the code & dropped, together with their near-copies.
4. In a shuffled order (seed 36), drop an object that is the same product as an earlier test object (Windex, YCB 022), or
   whose photo has a SigLIP 2 similarity of 0.9 or more (B31's & B32's near-copy rule) with **any** photo in the ABO, image2mass,
   HILO, Physics 101, household or VisPhysQuant embeddings or of the 32 YCB objects, or with an object of this list
   already kept; & keep at most 40 `met` objects of one name.

Result: **380 objects.** `arc` 38 of 40, `asos` 50 of 50, `met` 292 of 538 (dropped: 168 near-copies inside the list,
41 over the limit per name, 37 for the photo). Exactly one fresh photo reached 0.9 against an earlier photo (an `arc` product
against image2mass) & it is out. Weights: products 0.013 to 1.46 kg (median 0.13), museum 0.006 to 18.1 kg (median 0.45).
Unfamiliar photos: 55 of 88 products, 150 of 292 museum.

The same *kind* of product can still occur in an earlier set (e.g. crayons, aluminum foil, a toilet brush in HILO), with
another size or weight. Those stay in. A search of the product names in the search chain's code, `eval/`, `docs/` &
`RESULTS.md` found none of these products.

## 2. The two paths

Same photo, same trained model (the default ABO + image2mass bundle), same vision model (`claude-haiku-5-5`) & the very
same vision answer for both, so only the code change can make a difference.

| | old: live before B33 | new: live now |
|---|---|---|
| size given | `b30.combine` (C1) of the estimator with `as_published=True` & the vision answer to B29's `DIRECT_PROMPT` | `b30.combine_live` of the estimator as it is now & the same answer |
| size not given | the photo-only estimator with `as_published=True`, alone (no vision call was made without a size) | `b30.combine_live` of the photo-only estimator as it is now & the vision answer to B32's `PHOTO_PROMPT` |

An object for which a path gives no usable answer is left out for both & counted. Retries as in B29 (`max_tokens` 600, then 3000). If a vision call still fails, each path falls back to the estimator alone, as
it does live; the number is reported.

**What this does not test.** #77 (label reading) & #79 (search result fused with the photo guess) act only when a web page
gives a weight. None of these runs searches the web, so a result here says nothing about those two. Also untested: photo
rotation, transparency & impossible sizes (B35's points 4 & 5).

## 3. Measures

e = |ln(guess / true)|, the guess being the median. Two groups: **products** (`arc` & `asos`) & **museum** (`met`). A pooled number is
the plain average of the two group means, so several hundred old vessels cannot drown the everyday products, which
are closer to what a robot will meet.

- **Primary: mean e, new minus old, size given**, with a paired bootstrap 95% interval (objects resampled inside each
  group, 10,000 draws, seed 0).
- **Second: the same with no size given.** Its own verdict; the two are not combined & not corrected for being two.
- **Ranges:** share of true weights inside +-1 (nominal 68%) & +-1.96 (nominal 95%) log-stds, old & new; & the log loss
  (minus the log density of the true ln weight), new minus old, same bootstrap. The log loss judges center & range
  together, so a range that is only wider or only narrower does not win by itself.
- Also shown: median e.

**Verdict, for each of the two questions:**
- **better:** the whole interval of new minus old is below 0. **worse:** all of it above 0. **undecided:** it contains 0.
- An undecided result whose interval lies within +-0.03 is called "no difference that matters" (3% in weight).
- "Better" is reported with a warning if either group alone is clearly worse (its interval above 0).
- **Ranges** are called worse if the log loss interval is above 0, better if below 0, whatever the accuracy verdict.
  Coverage (average of the two groups) is called too narrow if the new 68% share is under 60% or the 95% share under 90%.

**Subgroups, fixed now, for description only (no verdict):** each group; `arc` & `asos` apart; familiar photo (the familiarity
check gives full trust, weight 1) against unfamiliar (weight below 1), as marked in the object list. With a size & a familiar photo the two
paths have the same center by construction: only the range can differ there.

One run, after a cost check on 6 objects. No prompt, rule or list changes after a guess has been seen; only crash fixes,
each stated.

## 4. Sample size

The spread of the paired difference is taken from B35's published intervals (std = half-width / 1.96 x sqrt n): 0.142 for
its three sets pooled with a size (0.237 on unfamiliar photos, 0 center change on familiar ones) & 0.37 with no size.
With 88 products & 292 museum objects, both groups weighing the same:

| question | expected half-width of the 95% interval | smallest true change found 80% of the time | if B35's gain is real | chance to call it | if the gain is half that |
|---|---|---|---|---|---|
| size given | 0.022 | 0.031 | -0.035 (its -0.061 on unfamiliar photos x the 57% unfamiliar here) | about 88% | about 34% |
| no size | 0.044 | 0.063 | -0.068 | about 86% | about 33% |

(88 products carry most of the uncertainty; more museum objects would hardly help.)

These use the spread seen on the audit's own objects, & B35's gains (0.061 on unfamiliar photos with a size, 0.068 without) are probably too
high because the fixes were chosen there. If the real gain is half as large, "undecided" is the likely answer.

## 5. Limits known in advance

- Museum pieces are not robot objects: much silver, glazed clay & glass, old shapes. Heavy metal is over-represented.
- `asos` pictures are renders, & how its weights were obtained is not stated. Printed net weights may be legible in some
  product photos; both paths see the same answer, so this cannot favor one, but it makes absolute errors look good.
- The vision model may know some museum objects or products. Same remark.
- Near-copies are judged by photo similarity, which can miss a product photographed differently.
