# Restitution (bounciness) table

Tracker item B25. Given a material name, & optionally what the object lands on, this returns a coefficient of restitution as "best guess ± uncertainty" in the shared estimate format (`estimates/`).

The coefficient of restitution `e` is rebound speed divided by impact speed. 0 means the object lands dead; 1 means it bounces back to the height it fell from. Rebound height / drop height = e².

**Read this first: restitution is not a property of a material, & this table failed its test.** Restitution belongs to two bodies, & on top of that it changes with impact speed, the size & shape of the bodies, how thick the target is & the temperature. Nearly every row here is a millimetre-sized ball dropped on a thick slab at about 1 to 2 m/s. A mug, a box or a tool landing on a table is a different event.

On 21 measured bounces the table had never seen, its mean error was 0.197; always answering with its own wide default (0.74 ± 0.255) had a mean error of 0.102, & the table could not put the cases in order (rank correlation +0.06). See "How it scored" below & `RESULTS.md`, section "B25". **Use the default's width as a prior if you need one; do not trust the per-material means.**

It is a saved file, not a live search. Every number was copied from a page or PDF that was opened & read on 2026-12-20, & the files record which one, with the source's own wording. Nothing was filled in from memory.

## Using it

```python
from physest.materials import restitution_estimate, restitution_lookup

restitution_estimate("glass")                      # counter-body unknown: 0.846 ± 0.149 (tier 3)
restitution_estimate("glass", against="granite")   # that exact pair:      0.920 ± 0.188 (tier 1)
restitution_estimate("glass", against="marble")    # no such pair; glass against other hard surfaces: 0.846 ± 0.144 (tier 2)
restitution_estimate("glass", against="rubber")    # a glass ball on a rubber block: 0.415 ± 0.188 (tier 1)
restitution_estimate("glass", against="carpet")    # nothing against any fibrous surface: 0.846 ± 0.225, std widened
restitution_estimate("oak")                        # no oak row: derived from "wood", source='similar_material': 0.620 ± 0.241
restitution_estimate("cork")                       # nothing: wide default, source='default': 0.740 ± 0.255

r = restitution_lookup("steel", against="steel")   # the same lookup with the full story
r.tier, r.tier_name                                # 1, 'exact pair'
r.low, r.high, r.grade, r.n_independent            # 0.55, 1.0, 'A', 4
r.rows                                             # the published rows that were used
r.floor, r.level                                   # the smallest std allowed here, & which measurement set it
r.estimate                                         # the ParamEstimate that restitution_estimate returns
```

Every estimate's `note` starts with the tier, then the range, the number of rows & independent sources, what kind of test the rows are, & where the std came from. Its `reference` holds the source URL(s). For `restitution_estimate("glass", against="granite")`:

```
tier 1 of 5 (exact pair): restitution of glass against granite; e 0.87 to 0.97 from 4 pair rows;
grade C, 1 independent source [sandeep2020 0.87-0.97]; tests: sphere on plate; sizes 2 mm, 3 mm,
4 mm; speeds 1.74 to 2.43 m/s; std is at least 0.19 (how far the table's own rows disagree at the
'same_kind' level, 175 row pairs). Restitution also depends on impact speed, shape, size &
thickness, which this lookup does not know; keep draws inside 0 to 1
```

A pair is looked up the same way whichever body is named first. Names & aliases are the material table's own (`materials.csv`), so "PMMA" finds acrylic & "aluminium" finds aluminum.

`uv run --locked python -m physest.materials.restitution` prints the table's size, what it measured about itself, & the answer for every material.

## The files

| File | One row is | Rows |
|---|---|---|
| `restitution_sources.csv` | a publication: key, URL, title, type, independence group, what it is, the date it was read | 8 |
| `restitution_pairs.csv` | one published value for a **pair of bodies**, with its test conditions & the source's wording | 59 (57 used) |
| `restitution.py` | the loader, the checks & the lookup | |

Nothing in `table.py`, `materials.csv`, `friction_pairs.csv` or `sources.csv` was changed. Material names, aliases, families (`families.csv`) & surface kinds (`surface_classes.csv`) are read from the material table.

Columns of `restitution_pairs.csv`:

| Column | Meaning | When the source is silent |
|---|---|---|
| `body_a`, `body_b` | the two bodies in the source's words; `a` is the one that moves when that is clear | always given |
| `material_a`, `material_b` | the material-table entry for each body | empty (an unnamed "plastic", a bearing-grade ceramic ball) |
| `geometry` | `sphere_on_plate`, `sphere_on_sphere`, `block_on_plate`, `block_on_block` | `not_stated` |
| `size`, `impact_speed`, `drop_height`, `target_thickness`, `temperature`, `surface_finish` | as stated | empty |
| `published_as` | `cor` (a coefficient) or `rebound_percent` (rebound height as a percent of drop height) | always given |
| `published_low`, `published_high` | the numbers exactly as printed | always given |
| `source`, `source_says` | the source key & its own wording for this row | always given |
| `use` | `yes`, or `no` = recorded but kept out of every answer | `no` needs a reason in `note` |

Speed or drop height is stated for 18 of the 59 rows. Nothing was guessed for the rest.

`rebound_percent` rows are the foam industry's "ball rebound resilience": a steel ball is dropped on the foam & the rebound height is read as a percent of the drop height. The loader converts with `e = sqrt(percent / 100)`; the file keeps the published percent.

Loading refuses the files if: a number is missing, not finite, outside 0 to 1 (0 to 100 for percent) or low is above high; a material key is not a name in `materials.csv`; a row names no material at all; a source is unknown, has no URL, type or independence group, or is cited by no row; the source's wording is empty; or a row is kept out without a reason.

## How a lookup is answered: five tiers

`restitution_estimate(material, against=None)` uses the most specific rows it has & says which tier that was.

| Tier | Used when | Rows used | std floor measured on |
|---|---|---|---|
| 1 exact pair | `against` is given & rows exist for exactly that pair | those rows | two sources' rows for one pair (see below) |
| 2 same surface kind | no such pair, but the material has rows against another surface of the same **kind** as `against` | those rows | rows of one material against different surfaces of one kind |
| 3 material only | `against` is unknown, or nothing matches it | the material's own rows (next section) | rows of one material against anything; the whole-table value if `against` was known but its kind is not covered |
| 4 family-derived | the material has no rows, but its family in `families.csv` does | the family's rows, labelled `DERIVED, not sourced`, `source="similar_material"`, grade D | any two rows in the table |
| 5 wide default | nothing above applies | none: `source="default"`, no reference | the whole table's envelope |

Surface kinds are the friction table's: hard, fibrous, rubbery, foam, rough mineral. Grades count independent sources exactly as the friction table does (A: two or more, one of them a primary measurement; B: two or more, none primary; C: one; D: derived). A grade is a count of evidence, not a promise of accuracy.

Where things stand for the 55 materials when the counter-body is unknown: 20 answer from their own rows (tier 3: 8 grade A, 12 grade C), 11 are derived from a family (tier 4), & 24 get the default (tier 5).

### Which rows describe a material "in general"

When the counter-body is unknown, a row counts for a material only if the bounce it reports can fairly be put down to that material:

- the other body is the same material, a rigid kind of surface (hard or rough mineral), or not named; or
- the material is itself the soft body in the row.

So "glass ball on a rubber block, 0.37 to 0.46" is a row about rubber, not about glass, & "steel ball on foam" is about the foam. Without this rule every hard material's range would stretch down to the softest thing anyone dropped it on. Asking for the pair outright (`against="rubber"`) still finds those rows. The rule is a judgement; it is applied by code from the surface kinds, not row by row.

## From a range to "mean ± std"

- **mean** = midpoint of the envelope (lowest low to highest high) of the rows used.
- **std** = the envelope read as a central 95% interval, `(high − low) / (2 × 1.96)`, but never below a floor.
- **The floor is measured from the table's own disagreement, not chosen.** Following the friction table (tracker item B16), `measure_spread` takes every two usable rows that describe "the same thing" at some level & records how far apart their midpoints are. `d` is the 68th percentile of those gaps, a typical disagreement. If one row is a noisy reading of the answer, the answer's own scatter is `d / √2`, & an answer resting on `n` different situations gets `floor = (d / √2) × √(1 + 1/n)`.

What the shipped rows measure:

| Two rows that share | d | measured on | used as the floor for |
|---|---|---|---|
| the exact pair, from two **different** sources | 0.311 | 15 row pairs | nothing: under the 20-pair minimum, so tier 1 borrows the next line |
| a material, against two different surfaces of one kind | 0.188 | 175 | tiers 1 & 2 |
| a material, against anything (its "in general" rows) | 0.195 | 232 | tier 3 |
| nothing at all (any two rows) | 0.295 | 1,596 | tier 4, & tier 3 when `against` is known but uncovered |
| *the exact pair, within one source* | *0.046* | *28* | *not used* |

The gaps are differences in e, not ratios, because e lives on a fixed 0-to-1 scale & a ratio would explode for the foam rows near 0. The 20-pair minimum is the friction table's (`SPREAD_MIN_PAIRS`).

Two things in that table are the main result of building it:

1. **One lab agrees with itself to 0.05; two sources disagree about the same pair by 0.31.** Steel on steel is published as 1.00 (3 mm bearing balls colliding), 0.95 (a 16 mm ball on a hardened plate), 0.64 to 0.72 (the same ball on a mild steel plate), 0.60 to 0.70 (a vendor page) & "below 0.55" (a 30 mm sphere on a structural steel wall at the top of its speed range). All are correct. Size, hardness & speed, none of which a material name carries, move the answer across half the scale.
2. **Knowing the material buys little.** A typical answer is ± 0.15 to 0.19 on a quantity that runs from 0 to 1; the know-nothing default is ± 0.255.

Because a mean near 0.9 with a std of 0.19 reaches past 1, anything that draws from an estimate must keep the draw inside 0 to 1. The estimate's note says so.

## The default (tier 5)

Built from the table, not typed in: mean = the median of the per-material midpoints (0.74); std = the envelope of every usable row (0.00 to 1.00) read as a 95% interval (0.255). It says "some pair like the ones in the table" & nothing about the object.

## Where the numbers come from

| Source | Type | Rows (used) | Materials it feeds | What it is |
|---|---|---|---|---|
| [Cornell impact chart](https://grainflowresearch.mae.cornell.edu/impact/data/Impact%20Results.html) (Louge group) | primary measurement | 24 (24) | 12 | 2 to 6 mm spheres against a like sphere or a flat plate, photographed with a strobe; e with its own ± |
| [Sandeep, Luo & Senetakis 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7079616/), Table 2 | primary measurement | 12 (12) | 4 | 2 to 4 mm glass balls on brass, granite & rubber blocks, 1.74 to 2.43 m/s |
| [Meyer et al. 2022](https://publikationen.bibliothek.kit.edu/1000144661/148635022) | primary measurement | 5 (4) | 4 | a 30 mm steel sphere against steel, aluminum, PVC & silicone rubber walls; values from the text |
| [Alonso-Marroquín et al. 2014](https://arxiv.org/abs/1405.3049), Tables 3.2 & 3.3 | primary measurement | 2 (2) | 2 | angular wood particles on an acrylic plate & against each other |
| [Radil & Palazzolo 1994](https://ntrs.nasa.gov/citations/19950004401) (NASA TM 106485) | compiled (second-hand) | 3 (2) | 1 | its summary of Groper's steel ball on mild & hardened steel plates |
| [Mattress foam report 2024](https://mattressrecyclingcouncil.org/wp-content/uploads/2024/04/Mattress-Foam-Characterization-Report-2024.pdf) (Iyer & Srivastava) | primary measurement | 2 (2) | 2 | ball rebound of 111 used polyurethane foam layers |
| [Polyurethane Foam Association](https://pfa.org/foam-performance/) | compiled | 1 (1) | 2 | the industry's ball-rebound range, 20 to 80 percent |
| [Stanford Advanced Materials](https://samaterials.com/content/coefficient-of-restitution.html) | compiled | 10 (10) | 7 | a vendor page of ranges per pair, with no source, method, speed or shape |

How far to trust them:

- **Almost everything is a small sphere on a thick target.** 52 of the 59 rows are spheres; 3 are blocks (all wood). No row is a hollow object, a box, a bottle or anything with a lid. A sphere touches at one point & cannot rattle, tip or land on an edge.
- **Speeds are about 0.6 to 3 m/s where stated**, which is a drop of 2 to 45 cm. That happens to be the tabletop range. But 41 rows state neither a speed nor a drop height.
- **The vendor page is the only source for concrete & copper, & the only one that names a wooden block.** It gives no method & reads like marketing copy ("Bounces like your morning energy"). It is kept, as one independence group of type `compiled_table`, because the friction table keeps uncited handbook rows on the same terms; `RESULTS.md` reports the scoring with & without it. Its sports-ball, lead, ice, magnesium & battery rows were not entered.
- **Wood rests on one paper's angular particles** (species not stated) plus the vendor row. The paper's text swaps its two table means; the tables were used.
- **Foam is a steel ball on a foam slab**, converted from a height percent. The "viscoelastic" row has only an upper bound in the source (under 12 percent); its lower bound of 0 is the physical limit, not a published number.
- **Meyer et al.'s steel & aluminum rows are the high-speed plateau only** ("drops below 0.55", "about 0.5"). The same pairs are much higher at low speed; the curve is in a figure that was not read off. The steel value is entered as 0.55, which is an upper bound for that plateau.
- **Radil & Palazzolo's rows are second-hand** (Groper's results as the report retells them). The report's own measurements are in figures & were not read off.
- The Cornell page states no impact speed. A literature survey ([Güttler et al. 2012](https://arxiv.org/abs/1204.0001), Table 1) lists the same group's experiments at 0.3 to 1.7 & 0.2 to 1.9 m/s; that is context, not a value in the file.

Recorded but kept out (`use = no`): Meyer et al.'s thin silicone layers on a steel block (only the low-speed limit is in the text); Groper's mild steel range across −68 to 99 °C (a temperature sweep).

Read & deliberately not entered:

- Cornell rows for materials with no table entry (acetal / Delrin, Teflon, cellulose acetate against itself, titanium, Elgiloy, Nitinol), & its "bump", "cylinder" & glued-sphere rows, which are not flat-on-flat or sphere-on-sphere impacts (two of them report e = 1.064, above the physical limit).
- Papers whose values are only in figures: [King et al. 2002](https://arxiv.org/abs/cond-mat/0209490) (metals & acetal on steel & granite; shows e is not even monotonic in speed), [Montaine et al. 2011](https://arxiv.org/abs/1104.0049) (steel on glass; shows a large scatter between identical drops), [Sakai et al. 2022](https://www.jstage.jst.go.jp/article/jsms/71/7/71_603/_article/-char/en) (a plastic ball on several wood species: e depends on the wood's density).
- Sports balls from any source. They are hollow, inflated or layered objects, not materials, & they are held back as a test (`RESULTS.md`, "B25").

Could not be opened, so nothing from them is here: a 2015 paper on 6 mm plastic spheres against steel, glass & plastic plates (the host served a bot check), a discrete-element paper with glass-on-steel values (same), Rod Cross's "The bounce of a ball" (server unreachable), Marinack et al. 2013 & Aryaei et al. 2010 (paywalled).

## Not sourced

- **Default (24):** plywood, MDF, particleboard, hardboard, cork, cast iron, ceramic, PET, expanded polystyrene, leather, artificial leather, paper, cardboard, corrugated cardboard, fabric, cotton, linen, velvet, silk, laminate, carpet, terry cloth, brick, painted metal. No source was found that drops something on, or drops, any of these & reports a rebound. That list is most of what a tabletop scene contains.
- **Derived from a family (11):** oak, pine, maple, beech, walnut, bamboo (from wood); borosilicate glass (from glass); stone, marble (from granite); ABS (from polystyrene); foam rubber (from polyurethane foam).

## What the table cannot represent

- Impact speed, size, shape, wall thickness, hollowness, what the object is filled with, & temperature. Each is recorded where a source states it & none is used to adjust a value.
- Which body gives way. The lookup treats a pair symmetrically, though a ceramic ball on a titanium ball (0.88) & the reverse (0.81) differ in the one source that tried both.
- Anything but a square-on impact. Real objects land on corners & edges, spin, & hit again.

## How it scored

`eval/answer_keys/restitution.py` scores the table against 21 drop tests of balls from three sources that are not table sources, plus one fitted value for a cube tossed on a table. The rules (`eval/answer_keys/restitution_rules.md`), cases & mapping were committed before the one run.

| Estimator | mean abs error | inside 1 std | inside 2 std |
|---|---|---|---|
| table | 0.197 | 12/21 | 20/21 |
| the table's wide default for every case | 0.102 | 19/21 | 21/21 |
| flat guess 0.5 ± 0.289 | 0.214 | 16/21 | 21/21 |
| table without the vendor page | 0.237 | 10/21 | 19/21 |

The worst misses come from something a material pair cannot express: "rubber against a hard surface" in the table is a glass ball landing on a rubber block (about 0.4), while a rubber ball landing on steel, tile or wood measured 0.68 to 0.89. For the one box-shaped object (an acrylic cube on a wooden table, fitted restitution 0.125) the table's exact-pair answer was 0.62. Nothing in the table was changed after scoring.

## How a simulator uses a restitution

MuJoCo has no restitution coefficient. `scenes/restitution.py` turns a target restitution into MuJoCo contact settings & `scenes/README.md` documents the mapping & where it breaks (a separate pull request; the scene builder does not use it).

## Adding or changing a row

1. Open the source & read the value. Add the source to `restitution_sources.csv` if it is new, with its type & an independence group (reuse a group if it copies, or shares authors with, a source already there).
2. Add the pair to `restitution_pairs.csv`: both bodies in the source's words, the material keys (leave one empty if the table has no such entry), the geometry, every test condition the source states & nothing it does not, the numbers as printed, & the source's wording.
3. If the row should not feed answers, set `use` to `no` & say why in `note`.
4. Run `uv run --locked python -m pytest -q tests/test_restitution.py`.
