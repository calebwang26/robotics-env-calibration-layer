# B8 rules: does the photo model guess a weight better when it is shown similar objects with known weights?

Written & committed BEFORE any paid call & before any weight guess, by any method, was computed on these objects. Code:
`physest/estimator/b8.py` (anchors, runner, cost, scorer), `physest/datasets/weighed_b8.py` (labels & photos). Object &
anchor list: `docs/b8_objects.csv`. **Stage 1 only: nothing has been spent. The paid run waits for the owner's yes.**

## 1. The three arms

Same object, photo, size & model (`claude-haiku-5-5`), one answer each.

| arm | prompt |
|---|---|
| A | today's live prompt (`b29.DIRECT_PROMPT`), unchanged byte for byte |
| B | A + 5 **similar** objects, one line each: name, size, weight ("anchors") |
| C | A + 5 **unrelated** objects of about the same volumes, from the same kinds of source, in the same words |

B & C both say: "None of them is the object in the photo, & they may or may not be similar to it. Use them only as far as
they help." C separates "similar objects help" from "any list of real weights helps".

Also scored: the final combined guess per arm (`b30.combine_live`: the trained estimator & the vision answer, as live
today), & two baselines with no model call: the anchors' median weight, & their median density x the object's volume.

## 2. Test objects: 600, never used here before

| group | what | weight | size | licence | labelled | photos fetched | in the test |
|---|---|---|---|---|---|---|---|
| products (`stow`) | shop products from above in an Amazon robot cell (ARMBench Stow, arXiv 2505.04572) | Amazon's item record, "from manifest". **How Amazon got it is not stated** | same record, & within 10% (or 5 mm) of what the cell's cameras measured | CC BY 4.0 | 10,930 | 480 at random | 300 |
| museum (`met2`) | Metropolitan Museum objects of the kinds B36 did not take | catalogue weight, grams agreeing with the printed ounces | same catalogue text | CC0 | 1,114 | 1,114 | 300 |

**Said plainly:** we have run out of unused shop products that somebody demonstrably put on a scale. B36 used the last good
sets. `stow` is the best left: real products in a real robot cell with a warehouse weight. The museum group is mostly arms, armor & riding
gear (about 167 of 300), far from what a robot handles. So the groups are always reported apart, & products matter more
for the project.

Looked at & not used: 32 leftover robotics-challenge products (about 14 have sizes, no photos on disk); Smithsonian
(about 66 objects with weight & free photo, mostly aircraft); the other YCB objects (Benchmark rules were written while looking at
them); image2mass & EMMa (non-commercial research licences, & image2mass trained the estimator); AKB-48 (dead link).

**Selection, fixed in code, by size, label text & photo only:**
1. 5 g to 20 kg, plausible density, one full size & one weight; one entry per distinct weight & size.
2. `stow` photos are cropped to the item (which also cuts the worker out) with the listed size, which every arm is told anyway. 19 of
   480 without a readable laser cross are left out.
3. Looked at by eye: 28 museum photos (pairs, sets, broken vessels) & 1 `stow` photo (a hand) are out, by id in the code.
   Rapiers & swords are out by name: the museum mostly photographed only the hilt.
4. Shuffled (seed 8); dropped if the photo is 0.9 or more similar (SigLIP 2, the rule of B31, B32 & B36) to any photo used
   here before, training included, or to one already kept; at most 25 of one museum name; stop at 300.

A side effect of 4: many plain brown boxes look alike & only some stay in, so the test has fewer of them than the robot cell.

## 3. Where the anchors come from

| | (i) paid web search | (ii) nearest neighbors on disk (**chosen**) |
|---|---|---|
| what | "near match" pages of the search chain | 18,440 objects with a name, size & weight: ABO shop listings, HILO, the household set, B36's objects, the other Met objects |
| cost | about $0.04 an object (B14: 20 products, $0.81), so about $24 for 600 | none |
| in real use | what a live robot could get today for a product, late & at a price | a table shipped with the code: instant, free, the same every time |
| weakness here | robot-cell photos have no product name to search; museum objects have no shop pages; pages change, so no rerun; a page may be the very product | product anchors are rough: listed weights, some of them for multipacks |

(ii) for the main test. It is the cheapest live feature, it can be repeated exactly, & 956 of the 1,500 product anchors are shop
listings, the nearest free stand-in for what a web search returns. **What it cannot say:** whether web anchors, which may
be closer, would help more. If B wins, (i) is worth a small test; if B loses, that does not rule (i) out.

**Similar (B).** The 5 best by [match between the object's photo & the pool object's name] minus 0.035 x |ln volume
ratio|, no two of them variants of each other. The 0.035 was picked on B36's objects. Photo against photo was tried first &
dropped: for the robot-cell photos it found pictures of the same style, not things of the same kind. That was seen in the
anchors' names for `stow` objects; no weight of a test object was looked at.

**Unrelated (C).** For each B anchor, one object from the same kind of source (shop, weighed set, museum), volume within 20% if there is one,
drawn at random from those in the lower half both by name match & by photo similarity.

**Not usable as anchors:** image2mass's shop products (no names), Physics 101 & VisPhysQuant (no box).

### Leakage rules (enforced in `allowed`, tested in `tests/test_b8.py`)

An anchor is never:
- a test object, of either group (they are taken out of the pool);
- an object whose photo is 0.9 or more similar to the test photo;
- an object whose three sides are all within 10% of the test object's, turned any way (the same product, or its other color);
- a museum piece within 5 numbers in the same lot (pairs & sets sit side by side in the catalogue).

The object's own weight never enters the choice: dropping anchors because their weight is close would itself tell the
model something. So an anchor may by chance weigh the same; that is not a leak.

**The estimator & the anchors.** The trained estimator learned from ABO, so for products the anchors tell it nothing new;
any gain in the *combined* guess may be smaller than in the vision guess. It never trained on `stow`, `met2` or B36's
objects. Could a `stow` product also be listed in ABO? With size & weight both within 2%, 0 of 300 have a match; within 5%, 25 do, against
27 when the weights are shifted on purpose. No more than chance.

## 4. Measures & verdicts

e = |ln(guess / true)|. A pooled number is the plain average of the two group means. Interval: paired bootstrap 95%, objects
resampled inside each group, 10,000 draws, seed 0.

- **Primary: mean e of the vision guess, B - A. Second: B - C.** Both on all 600 objects.
- A failed vision answer (after today's second try) is replaced by the estimator, as live. The object still counts; the
  number per arm is reported.

| result | verdict |
|---|---|
| B - A & B - C both wholly below 0 | similar anchors help, & it is their similarity that helps |
| only B - A wholly below 0 | similar anchors help, but unrelated weights cannot be shown to help less |
| B - A wholly above 0 | similar anchors hurt |
| B - A within +-0.03 | no difference that matters |
| anything else | undecided |

A warning is added if B is clearly worse on one group. **Worth building into the live path** only if B - A is wholly below 0 for the vision guess
AND for the combined guess, with at least 0.03 gained in the combined one.

**Objects with poor anchors.** Everything counts in the main score; no object is dropped for bad anchors, because live use
could not drop it either. For description only, no verdict: the half of each group with the better best-anchor name match
against the other half; each group; familiar against unfamiliar photo. Also reported: the name match & how often the anchors'
density lands within a factor 1.5.

**What to expect.** On B36's objects (not in this test) the anchors alone, with no model, gave a mean e of 0.61 for
products & 0.40 for museum pieces (density x volume); today's vision guess had 0.36 & 0.51. So product anchors are clearly worse than
the model they are meant to help, & museum anchors better. A gain on museum pieces only is a likely outcome, & would mean little for the robot.

One run, after a cost check on 6 of these objects (its answers are kept & reused). No prompt, anchor, rule or list change
after a guess has been seen; only crash fixes, each stated.

## 5. Sample size

The spread of the paired difference between two prompts is not known. From B36's saved answers: two quite different
prompts (with & without the size) differ per object with a std of 0.39 (products) & 0.47 (museum), the pessimistic case.
Two answers sharing most of the prompt should agree better; planning value: about 0.30 (errors of 0.38 & 0.37 std, correlated 0.7,
an assumption).

| objects | half-width of the interval | smallest true change found 80% of the time | same, pessimistic | one group alone |
|---|---|---|---|---|
| 150 + 150 | 0.033 | 0.047 | 0.070 | 0.068 |
| 200 + 200 | 0.029 | 0.041 | 0.061 | 0.059 |
| **300 + 300** | **0.023** | **0.033** | **0.050** | **0.048** |

A gain under about 0.05 (5% in weight) would not be worth the extra code, so 300 + 300 is enough even in the pessimistic case.

## 6. Cost

| item | value | source |
|---|---|---|
| Haiku 5.5 | $0.10 per million tokens in, $0.50 out | Anthropic's pricing page, read 2026-12-21; same as `physest/search/ledger.py` |
| tokens in, arm A | 448 + photo pixels / 745 | fitted to B36's 462 saved requests (at most 15 off) |
| tokens in, anchors | characters / 2.5 | assumption, on the high side |
| tokens out | 387 a request | mean of B36's 462 requests |
| second tries | 1.216 requests an answer | B36: 462 requests for 380 answers |

B36's own ledger agrees: $0.135 for 380 answers = $0.000355 each.

| | an answer | 600 objects |
|---|---|---|
| A | $0.00034 | $0.20 |
| B | $0.00037 | $0.22 |
| C | $0.00037 | $0.22 |
| **total** | **$0.0011 an object** | **$0.64** |
| if every answer needed both tries & filled them | | $3.60; **the cap stops the run at $2.00** |

| option | cost | what it buys |
|---|---|---|
| smaller: 150 + 150 | $0.32 | finds a change of 0.047 (pessimistic 0.070) |
| **recommended: 300 + 300** | **$0.64** | 0.033 (0.050) |
| larger: 300 + 300, 3 answers each (`--repeats 3`) | $1.93, cap to be raised to about $4 | averages out the model's own randomness; how much that helps is unknown |

The smaller option needs `PER_SET = 150` & a new list, committed before the run.

**Hard cap.** Before each call the most it could cost is set aside; if spent + set aside would pass $2.00, the call is not
made. Earlier runs count (own ledger in `data/b8/api_cache`), so restarting does not reset it. A call that broke off without an answer
is booked at its full reserve, since it may have been billed. The SDK's hidden retries are
off. Answers are cached as they arrive: a stopped run resumes without paying twice.

## 7. Limits known in advance

- `stow` weights come from an item record, not from a scale we know of, & are those of the packed item (which is also what the photo shows).
- The robot-cell photos are dim, seen from above, & many show only a box or bag. Labels & printed net weights can be legible;
  all arms see the same photo.
- Museum anchors are named with their material ("helmet, steel"), which tells the model more than most shop names do.
- The vision model may know some museum objects.
- Near-copies are judged by photo & size; the same product in another pack could pass.
- A few objects appear as anchors many times (one flashlight 34 times), so errors are not fully independent.
- One model, one prompt wording, 5 anchors. A failure of this version is not a failure of every version.
