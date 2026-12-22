# Material table

Tracker item B6 (the material-table half). Given a material name, & optionally the context (what it rests on, whether it is already sliding, dry or greasy), this folder returns a friction & a density estimate, each as "best guess ± uncertainty" in the shared estimate format (`estimates/`).

Stiffness (Young's modulus, Poisson's ratio) & Shore hardness have their own files in this folder & their own guide: [`STIFFNESS_HARDNESS.md`](STIFFNESS_HARDNESS.md).

It is a saved file, not a live search. Every sourced number was copied from a published table or paper that was opened & read on 2026-12-19, & the files record which one. Nothing was filled in from memory. Where no source was found the cell is empty; the lookup then answers from similar materials or from a wide default, & says which.

## Using it

```python
from physest.materials import lookup, friction_estimate, friction_lookup, density_estimate

lookup("PP").name                       # 'polypropylene'   (None if the name is unknown)

friction_estimate("cast iron")          # default: kinetic, dry, counter-surface unknown
                                        #   0.355 ± 0.157   (range 0.15 to 0.56, grade C)
friction_estimate("cast iron", against="oak")        # that exact pair: 0.49 ± 0.171
friction_estimate("cast iron", state="static")       # to START it moving: 0.65 ± 0.263 (0.2 to 1.1)
friction_estimate("cardboard")          # only static rows exist: CONVERTED to kinetic, 0.40 ± 0.22
friction_estimate("abs", against="glass")            # no such pair; ABS's & glass's rows against other hard surfaces, mixed: 0.33 ± 0.24
friction_estimate("abs", against="cotton")           # ABS has no row on a fabric; mixed with cotton's own rows: 0.30 ± 0.33
friction_estimate("steel", against="steel", condition="lubricated")   # 0.0825 ± 0.025
friction_estimate("hardboard")          # no source: derived from plywood, MDF & particleboard; source='similar_material', grade D
friction_estimate("unobtainium")        # wide default, source='default'

r = friction_lookup("cast iron", against="oak")      # the same lookup, with the full story
r.tier, r.tier_name                     # 1, 'exact pair'
r.low, r.high, r.grade, r.n_independent # 0.49, 0.49, 'C', 1
r.match, r.converted, r.floor_rel       # 'pair', False, 0.35: how the rows relate to the question
r.pairs                                 # the published pair rows that were used
r.estimate                              # the ParamEstimate that friction_estimate returns

density_estimate("stainless steel")     # mean 7740, std 580, units 'kg/m^3'
```

Every estimate's `note` starts with the tier it came from & carries the state, the range & the grade; its `reference` holds the source URL(s) & nothing else. Both are saved to JSON, so the reasoning survives. For `friction_estimate("oak")`:

```
tier 2 of 5 (this material in this state, other counter-surfaces): kinetic friction of oak, dry,
0.287 to 0.52 from 6 pair rows; counter-surface not known, so every row is used; grade A,
3 independent sources [zhang2016 0.287-0.374; handbook_friction_tables 0.32-0.52;
fpl_wood_handbook 0.3-0.5], their midpoints 0.09 apart; std is at least 45% of the mean
(0.58/sqrt2 x sqrt(1+1/5) from the table's own kinetic any, 176 row pairs)

reference: https://arxiv.org/abs/1603.07998; https://www.engineeringtoolbox.com/...; https://...
```

Names are matched after lower-casing & replacing punctuation with spaces, against each row's name & its alias list ("PP", "aluminium", "steel, stainless"). There is no fuzzy matching: "steel wool" is not "steel".

## The files

| File | One row is | Rows |
|---|---|---|
| `sources.csv` | a publication: key, URL, title, its **type** (primary measurement, supplier datasheet, compiled table, design standard, encyclopedia), its **independence group**, the date it was read | 37 |
| `friction_pairs.csv` | one published friction value for a **pair** of surfaces, with its context & the source's own wording | 216 |
| `materials.csv` | a material: aliases, a density range & three sourced friction ranges (combined, kinetic, static) | 55 |
| `families.csv` | a group of similar materials, with a one-line reason | 11 |
| `surface_classes.csv` | a material category & the **kind of surface** it is (hard, fibrous, rubbery, foam, rough mineral), with a reason | 15 |
| `table.py` | the loader, the checks, & the lookups above | |
| `selfcheck.py` | prints the table's own disagreement & a leave-one-source-out test of the std (`uv run python -m physest.materials.selfcheck`) | |

Of the 55 materials, 43 have a sourced density & 49 a sourced friction range (40 kinetic, 39 static).

Loading runs these checks & refuses the files if one fails: low ≤ high; finite, positive numbers; a number never appears without a source (nor a source without a number); every source has a URL, a known type & an independence group; every pair row has a known state & condition; a lubricated or wet row feeds no dry range; no duplicate names or aliases; each material's combined friction range equals the envelope of the pair rows that apply to it, its kinetic range the envelope of its kinetic rows, & its static range the envelope of its static rows; every family member exists & sits in one family. So a friction number cannot be typed into `materials.csv` on its own: there has to be a published pair row behind it.

## Friction depends on context, so the table keeps the context

A friction coefficient describes two surfaces rubbing together under some conditions. Cast iron shows why one number is not enough: its published dry values run from 0.15 to 1.1, but that spread is mostly *context*. Cast iron on cast iron is 1.1 to start moving & 0.15 once sliding, in the same source row.

Each row of `friction_pairs.csv` therefore records:

| Column | Meaning | When the source is silent |
|---|---|---|
| `surface_a`, `surface_b` | the two surfaces, in the source's words | always given |
| `material_a`, `material_b` | which table entry each surface is | empty (an unnamed "metal", concrete, a paper's unstated counter-surface) |
| `state` | `static` (to start sliding), `kinetic` (while sliding) or `unspecified` | `unspecified` |
| `condition` | `dry`, `clean`, `lubricated`, `wet` | `not_stated` |
| `surface_finish` | e.g. "sled polished to 400 grit", "laminated external surface" | empty |
| `sliding_speed`, `load`, `temperature` | as stated | empty |
| `applies_to` | the entries whose any-counter-surface ranges this row feeds | empty = kept out, `note` says why |

The finish, speed, load & temperature cells are filled for 68 of the 216 rows. The big handbook tables state none of them, & nothing was guessed.

### How a lookup is answered: five tiers

`friction_estimate(material, against=None, state="kinetic", condition="dry")` uses the most specific evidence it has & says which tier that was.

| Tier | Used when | Range |
|---|---|---|
| 1 exact pair | `against` is given & rows exist for exactly that pair & condition | envelope of those rows; converted if they are in the other state |
| 2 this state | the material has rows in the asked state | envelope of its rows in that state, against the same kind of surface as `against` when there are any, else all of them |
| 3 another state | it has rows, but none in the asked state | the same, with every row **converted** to the asked state; the note says so |
| 4 family-derived | it has no sourced friction, but similar materials do | envelope of the family's sourced members, **labelled DERIVED**, grade D |
| 5 default | nothing above applies | a wide value built from the whole table, `source="default"` |

The default state is **kinetic**, because a pushed object is sliding. The default condition is **dry**, which also accepts rows marked `clean` or `not_stated`. `state="combined"` asks for every row whatever its state, as published.

Details worth knowing:

- **Tier 1 sees rows the general ranges leave out.** Aluminum on aluminum (1.05 to 1.35) is kept out of aluminum's general range because aluminum is not a tabletop, but it is the right answer to `friction_estimate("aluminum", against="aluminum", state="static")`.
- **If `against` is not in the table, or the pair has no row,** the lookup moves on & the note says so. It never guesses a pair.
- **Swapping object & surface gives the same answer** (B37). With no row for the exact pair, both materials' own answers are found & mixed, each weighted by 1 / floor², with a std that also covers the gap between them. Tier, grade & source are the weaker side's. One asymmetry is intended: an object with no friction data (cork, a name not in the table) gets the default even when the surface has rows, because judging a pair by its surface alone is an unproven rule a caller must ask for.
- **Lubricated & wet** rows are only ever used when that condition is asked for, or when a name says it is wet ("wet oak"). Tiers 4 & 5 hold dry data only, so a wet or lubricated lookup with no row on either side gets the dry default, with its std widened by the largest disagreement the table measures between its own rows (87% of the mean for kinetic, in quadrature) & a note that says `WET CONTACT, DRY NUMBERS`. No wet correction factor is applied: the table has too few wet-&-dry pairs to measure one.
- **When two kinds of evidence are on offer** (say, the exact pair but in the wrong state, & the right state but other counter-surfaces), the one with the smaller std floor is used. The floors are measured, see "From a range to mean ± std".

### A kinetic question is never answered with raw static numbers

Static friction (to start something moving) is higher than kinetic friction (to keep it sliding). Before tracker item B16 a material with static rows only (cardboard, acrylic, paper) answered a kinetic question with its static numbers & a note. Scored against measured sliding friction that was the table's largest error.

Now such rows are converted. The factor is not typed in: it is the **median kinetic/static ratio over the pairs in this table that publish both** (33 pairs, ratio 0.78; `Spread.kinetic_over_static`).

| Row says | Asked kinetic | Asked static |
|---|---|---|
| static | low × 0.78, high × 0.78 | as published |
| kinetic | as published | low ÷ 0.78, high ÷ 0.78 |
| does not say | low × 0.78, high (it may be either) | low, high ÷ 0.78 |

The ratio itself varies from pair to pair (68% of the 33 are within a factor e^0.21 of the median), so a converted answer's std floor has that 21% added in quadrature. The note says `CONVERTED`, gives the published numbers & the factor, & `FrictionResult.converted` is True.

### Kinds of counter-surface

Friction belongs to a pair, & a plastic brick on a towel is not a plastic brick on steel. When `against` is given but the exact pair has no row, the lookup looks at what **kind** of surface it is. `surface_classes.csv` sorts the material categories into five kinds by how the surface behaves under a sliding object:

| Kind | Categories | Why it is its own kind |
|---|---|---|
| hard | wood, wood panels, metal, glass, stone, ceramic, plastic, composite | stiff & fairly smooth: contact at a few high spots |
| fibrous | paper, fabric, leather (& plants) | fibres or pile that bend, catch & compress |
| rubbery | elastomers | soft: sticks over a large real contact area |
| foam | foams | crushes under load |
| rough mineral | concrete, brick | hard but gritty |

- Rows against the **same kind** of surface as `against` are used if the material has any (`match == "same_class"`).
- If it has none, all its rows are used & the std floor is the wider one measured for rows against **different kinds** of surface (`"cross_class"`). The note says the std was widened.
- If `against` is not given or not in the table, all rows are used (`"any"`).

The kinds are a judgement about mechanisms, written down with reasons in the file. How much wider "different kind" is than "same kind" is measured from the table's own rows, not chosen.

### The any-counter-surface ranges (tiers 2 & 3)

Part B often does not know what the object will sit on. For that case each material has three ranges in `materials.csv`, each an envelope (lowest low to highest high) of the pair rows whose `applies_to` names it:

| Range | Built from | Columns |
|---|---|---|
| kinetic | kinetic rows only | `friction_kinetic_low`, `friction_kinetic_high` |
| static | static rows only | `friction_static_low`, `friction_static_high` |
| combined | every row: kinetic, static & unspecified | `friction_low`, `friction_high` |

A row is given an `applies_to` entry when it names the material, is dry, & has a counter-surface that could plausibly be a tabletop or tray: wood, steel or an unnamed "metal", cast iron, glass, stone, a plastic, cardboard, rubber, the material itself for non-metals, or an unstated counter-surface in a measurement paper. That rule is a judgement, applied row by row & auditable in the file.

Splitting by state narrows the wide ranges. Cast iron: combined 0.15 to 1.1, kinetic 0.15 to 0.56, static 0.2 to 1.1. Copper: combined 0.21 to 1.05, kinetic 0.21 to 0.53. Glass: combined 0.4 to 1.0, kinetic 0.4 to 0.53. Knowing the counter-surface narrows them further (cast iron on oak, kinetic: 0.49).

Rows recorded but kept out of these ranges (empty `applies_to`, reason in `note`); tier 1 can still use the ones with material keys:

- rubber on asphalt (tyre data). Wood on concrete or brick & rubber on concrete feed the concrete & brick entries only, not wood's or rubber's any-surface range;
- clean like-on-like non-ferrous metal pairs (aluminum on aluminum, copper on copper);
- expanded polystyrene foam on itself (0.61 to 1.16), since a foam block is not a tabletop;
- the 20 rows from the CTU cargo-securing code, which are *recommended design values*, not measurements;
- every lubricated & wet row (43 rows);
- glass on nickel, leather fibre board, composite flooring (no matching entry);
- a handbook row "solids on rubber, 1.0 to 4.0", which names no counter-surface, compound or method & would move the rubber midpoint to about 2. **This one is a judgement call.**

Some entries **borrow** rows (`friction_as` column): pine, maple, beech & walnut use the generic "wood" rows, because the sources' wood rows name no species; granite uses "stone"; borosilicate glass uses "glass".

### Family-derived values (tier 4)

`families.csv` groups similar materials. When a material has no sourced friction at all, tier 4 returns the envelope of its family's sourced members in the asked state (or their combined rows if none are in that state).

| Material | Derived from | Kinetic range |
|---|---|---|
| hardboard | plywood, MDF, particleboard | 0.24 to 0.68 |
| bamboo | wood, oak (& the species that borrow wood's rows) | 0.24 to 0.52 |
| silicone | rubber, polyurethane | 0.28 to 1.0 |

Rules that keep derived values honest:

- **A derived number is never written into `materials.csv`.** It is computed on request. The sourced columns hold sourced numbers only, & a test checks that every material answered at tier 4 has empty sourced friction cells.
- The estimate's `source` is `similar_material`, not `material_table`. Its note says `DERIVED, not sourced`, names the family, lists the members used & gives the family's reason. Its reference lists the members' source URLs, since nothing was published for the material itself.
- It is graded D & its std is doubled.
- A material with sourced friction is never answered from its family.
- Only friction is derived. Density is not.

The groupings & their one-line reasons are our judgement, not something a source states. Two soft foams (polyurethane foam, foam rubber) form a family with no sourced member, so they fall to the default. Rigid expanded polystyrene was deliberately not grouped with them.

## Grades: how many independent sources stand behind a range

Two handbook websites that copy the same old table are one piece of evidence, not two. Each source therefore has an `independence_group`, & what is counted is the number of different groups behind a range. Engineering ToolBox, RoyMech & the Engineers Edge rows share one group; all Engineering ToolBox density pages share one group; the CTU code & the TIMRA test report are counted as one group to be safe (the code's timber values sit close to that report's).

| Grade | Meaning |
|---|---|
| A | 2 or more independent sources, at least one a primary measurement |
| B | 2 or more independent sources, none a primary measurement |
| C | a single independent source |
| D | no source for this material: derived from its family |

**For friction the grade is a label & no longer changes the std** (tracker item B16). It used to multiply it by 1.0, 1.25, 1.5 or 2.0, numbers that were a plain choice. Two checks said to drop them. Inside the table, hiding one source & predicting its rows from the others (`selfcheck.py`) shows single-source answers are already covered as often as multi-source ones once the std floor below is in place (80% against 72% inside 1 std). Against measured friction, grade A answers were *worse* than grade C ones, so a multiplier that trusts A more points the wrong way. Density still uses the multipliers, because nothing has tested them there.

Where independent sources disagree, both are kept: the range is the envelope over all of them, & the note lists each group's own range & how far apart their midpoints are (`Evidence.by_group`, `Evidence.spread` in code). Example, polyethylene on steel: a NIST measurement gives 0.14 kinetic, a supplier 0.18 to 0.22 (state not given), a handbook 0.2 static.

Grades of the default (kinetic, dry) answer across the 55 materials: A 13, C 36, D 3, & 3 with no data at all (cork, polyurethane foam, foam rubber: default). Nine of those answers are converted from rows of another state. By state, among rows in that state: kinetic A 12, C 28; static A 11, B 1, C 27.

A grade describes the *evidence count*, not accuracy. Grade A with wide disagreement is still a wide range, & a grade C range can be narrow only because one source gave one number.

## How MuJoCo combines two geoms' friction, & what that means here

Checked against the MuJoCo documentation ([Modeling → Contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters) & the [`option/fricmix`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option) reference, read 2026-12-19), & confirmed by running the installed MuJoCo 4.2.0 on a box (friction 0.3) resting on a plane (friction 0.8):

| Setup | Documented rule | Contact friction in the check |
|---|---|---|
| Explicit `<contact><pair friction=...>` | "it has attributes specifying all contact parameters directly. In that case the parameters of the individual geoms are ignored." | the pair's value (0.45 when set to 0.45) |
| One geom has higher `priority` | "if one of the two geoms has higher priority, its friction coefficients are used" | 0.3 with `priority="1"` on the box |
| Equal priority, default | "combined element-wise according to option/fricmix: maximum (max, the default)" | 0.8 |
| Equal priority, `fricmix="geometric"` | geometric mean, √(f₁·f₂) | 0.49 |
| Equal priority, `fricmix="min"` | minimum | 0.3 |

A geom's default friction is `1 0.005 0.0001` (sliding, torsional, rolling); the first number is the sliding coefficient this table supplies.

What follows for using these values:

- **This repo's push scene already does the right thing.** `envs/push_box.py` defines the box-table contact as an explicit `<pair>` & writes `friction` straight into `pair_friction`. That matches the shared format, where `friction` is "a single sliding coefficient between the object & the table it sits on". So a value from this table should be used **as the pair's coefficient**, as is.
- **If a scene sets friction per geom instead**, the default rule is the *maximum* of the two. Putting the table value on the object & leaving the table geom at MuJoCo's default of 1 gives a contact friction of 1 for every object, & the table value is silently ignored. Either give the object geom `priority="1"` (its value then wins), or use an explicit pair, or set the support surface's friction no higher than the object's.
- **Do not put one material value on the object & another on the table & expect a sensible mix.** Under "max" the grippier surface always wins; under "geometric" you get √(f₁·f₂), which is only the intended number if both are set to the same value. The values here are already "material against some counter-surface" numbers, i.e. pair values, not half of a pair.

The scene builder (tracker item C2) is where this gets decided; nothing in this folder touches MuJoCo.

## From a range to "mean ± std"

The shared format stores a Gaussian. These choices are ours, not the sources' (constants in `table.py`):

- **mean** = midpoint of the range.
- **std**: the range is read as the central 95% interval, so `std = (high − low) / (2 × 1.96)`. 95% rather than 100% because the range is the envelope of a few published values, not a physical limit.
- **Floor on std**, as a fraction of the mean, so a material with one published value does not come out as "known exactly".
  - density 5%, times the grade multiplier (1.0, 1.25, 1.5 for A, B, C). A plain choice with no source, standing for grade & moisture differences.
  - friction: **measured from the table itself**, below.

### The friction std floor: how much do published values disagree?

Until tracker item B16 the floor was a flat 20%. Scored against measured friction the truth fell inside 1 std in 23% of cases, where an honest std gives about 68%. The floor was far too small, & it was too small for a reason that can be measured without any outside data: **published friction values for "the same thing" disagree with each other by much more than 20%.**

So the table measures its own disagreement when it loads (`measure_spread` in `table.py`; printed by `selfcheck.py`). It takes every two dry rows that describe the same situation at some level, & records how far apart they are as `|ln(value 1 / value 2)|`. `d` is the 68th percentile of those gaps, the size of a typical disagreement:

| Two rows that share | d, kinetic | d, static | Used as the floor when |
|---|---|---|---|
| the exact pair (from different sources) | 0.35 | 0.29 | tier 1 |
| the material, & the kind of counter-surface | 0.57 | 0.54 | rows against the same kind as `against` |
| the material; counter-surfaces of different kinds | 0.87 | 0.52 * | no row against that kind |
| the material, any counter-surfaces | 0.58 | 0.52 | counter-surface unknown |

\* never taken below the "any" value on its right, so the floor used is 0.52.

If one row is a noisy reading of the answer with scatter σ, two rows differ by σ√2, so σ = d/√2. An answer that averages rows for n different situations still carries its own error, giving

```
floor (as a fraction of the mean) = (d / √2) × √(1 + 1/n)        std = max(range std, floor × mean)
```

n counts different counter-surfaces (or sources, where the counter-surface is not stated). Then, in quadrature: + 21% if the rows were converted from another state; + the disagreement between two members of one family (d = 0.18, so 13%) for a tier 4 answer. Each answer's note ends with the floor & where it came from, & `FrictionResult.floor_rel` holds it.

Design-standard rows & wet or lubricated rows take no part in the measurement. If a table is too small to measure a `d` (fewer than 20 row pairs) the wider pooled value is used, & below that a fixed 0.55.

Examples. Oak kinetic 0.287 to 0.52, six rows against five counter-surfaces → 0.4035 ± 0.181 (floor 45%; the range alone would give 0.059). Cast iron on oak, one row → 0.49 ± 0.171 (floor 35%). ABS, one row, asked against cotton → 0.14 ± 0.122 (floor 87%) from ABS's side alone, before it is mixed with cotton's. Paper, one static value 0.20 → 0.20 ± 0.104.

**Is the result honest?** Two checks, both imperfect. Inside the table (`selfcheck.py`): hide one source, answer from the rest, & 78% of the hidden rows fall inside 1 std & 92% inside 2 (the old rule: 52% & 80%). Against measured friction (`RESULTS.md`, "B16"): 68% & 97% over 37 cases (old: 19% & 69%). The stds are now about as wide as the truth requires. That is a statement about the width; **the means are still not shown to beat the wide default outside one dataset**, see the same section.

The midpoint is a poor summary when a range is lopsided (polyurethane 0.28 to 1.0). The std is wide in those cases, which is the honest signal; Part A's calibration is what corrects it.

Values are not clipped to the range Part A's editor was trained on (friction 0.2 to 1.0 in `envs/push_box.py`). A few means sit at or below its lower edge: ABS & polyethylene 0.14, PET & paper 0.20, stainless steel 0.23.

## The default (tier 5)

`source="default"`, with the reason in `note` & no `reference` (no publication stands behind it). It is built from the table itself rather than chosen by hand:

- mean = the median of the per-material midpoints;
- std = the whole table's envelope read as a 95% interval.

| | mean | std | table envelope |
|---|---|---|---|
| friction, `state="kinetic"` (the default) | 0.38 | 0.224 | 0.12 to 1.0 |
| friction, `state="static"` | 0.432 | 0.263 | 0.13 to 1.16 |
| friction, `state="combined"` | 0.41 | 0.265 | 0.12 to 1.16 |
| density | 1040 kg/m³ | 2277 kg/m³ | 15 to 8940 kg/m³ |

Each material contributes the range a lookup in that state would use for it (that state's range, else its combined range). Only sourced ranges go in; derived values do not.

It carries no information about the object; it only says "some material like the ones in the table". For density the std is larger than the mean, so whoever uses it must clip to positive values. The trained estimator (B7) is the intended source of density when the material is unknown.

## Where the numbers come from

Friction: 216 pair rows, of which 146 feed the any-counter-surface ranges (60 kinetic, 75 static, 11 unspecified).

| Source | Type | Independence group | Rows (used in ranges) | Materials fed |
|---|---|---|---|---|
| [Engineering ToolBox friction table](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html) | compiled table | handbook tables | 81 (52) | 29 |
| [RoyMech friction table](https://roymech.org/Useful_Tables/Tribology/co_of_frict.html) | compiled table | handbook tables | 7 (6) | 4 |
| [Engineers Edge](https://web.archive.org/web/2024id_/https://www.engineersedge.com/coeffients_of_friction.htm), rubber belt rows only | compiled table | handbook tables | 8 (8) | 5 |
| [Zhang, Dana & Nishino 2016](https://arxiv.org/abs/1603.07998) | primary measurement | own | 13 (12) | 19 |
| [Yu et al. 2016](https://arxiv.org/abs/1604.04038) | primary measurement | own | 5 (5) | 9 |
| [Kim et al. 2019](https://koreascience.kr/article/JAKO201909358631381.page) | primary measurement (abstract only was read) | own | 6 (6) | 3 |
| [Akbar et al. 2019](https://arxiv.org/abs/1902.03573) | primary measurement (preprint) | own | 6 (3) | 7 |
| [Villacorta & Ogale 2013](https://peer.asee.org/micro-patterned-polypropylene-films-reduced-sliding-friction.pdf) | primary measurement | own | 3 (3) | 2 |
| [Thomas, Snyder & Migler (NIST)](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=936275) | primary measurement | own | 1 (1) | 2 |
| [Kukla, Wargula & Biszczanik 2021](https://www.woodresearch.sk/cms/wp-content/uploads/2021/10/Determining-The-Coefficient-Of-Friction-Of-Wood-Based-Materals-For-Furniture-Panels-In-The-Aspect-Of-Modelling-Their-Shredding-Process.pdf) | primary measurement | own | 15 (15) | 2 |
| [Luo et al. 2014](https://bioresources.cnr.ncsu.edu/wp-content/uploads/2016/06/BioRes_09_4_7372_b_Luo_LXLX_Analysis_Static_Friction_Coefficient_Workpiece_Rubber_Belt_6225.pdf) | primary measurement | own | 2 (2) | 2 |
| Syracuse Geofoam Research Center, [summary](https://geofoam.syr.edu/members/friction.html) & [direct shear](https://geofoam.syr.edu/members/FrictionRsch.html) pages | primary measurement | one group for both | 16 (4) | 1 |
| [Chrysikos, Atmatzidis & Missirlis](https://library.geosyntheticssociety.org/wp-content/uploads/resources/proceedings/E.14.06%20EPS%20geofoam%20surface%20shear%20resistance.pdf) | primary measurement | own | 4 (3) | 1 |
| [TIMRA timber test report 2008](https://moodle.lnu.se/pluginfile.php/6491815/mod_resource/content/1/TIMRA_Practical_Tests_with_Timber_Cargoes.pdf) | primary measurement | cargo securing | 3 (3) | 7 |
| [CTU Code 2014, Annex 7 Appendix 2](https://web.archive.org/web/2024id_/https://unece.org/fileadmin/DAM/trans/doc/2014/wp24/CTU_Code_January_2014.pdf) | design standard | cargo securing | 20 (0) | 0 |
| [USDA Wood Handbook 2010, ch. 4](https://web.archive.org/web/2024id_/https://www.fpl.fs.usda.gov/documnts/fplgtr/fplgtr190/chapter_04.pdf) | compiled table | own | 1 (1) | 6 |
| [AZoM / Dotmar](https://www.azom.com/article.aspx?ArticleID=4094) | supplier datasheet | own | 3 (3) | 4 |
| [INEOS polypropylene sheet](https://www.ineos.com/globalassets/ineos-group/businesses/ineos-olefins-and-polymers-usa/products/technical-information--patents/ineos-engineering-properties-of-pp.pdf) | supplier datasheet | own | 4 (4) | 2 |
| McNeall Plastics [polypropylene](https://mcneall-plastics.squarespace.com/s/Polypropylene-McNeall-Plastics-Spec-Sheet.pdf) & [polycarbonate](https://mcneall-plastics.squarespace.com/s/Polycarbonate-McNeall-Plastics-Spec-Sheet.pdf) sheets | supplier datasheet | one group for both | 2 (2) | 4 |
| [Hirai & Gunji 2000](https://www.jstage.jst.go.jp/article/transjtmsj1972/53/6/53_6_T140/_pdf), Table 3 (numbers read from the page image) | primary measurement | own | 7 (4) | 1 |
| Chang et al. review, as reproduced in [CPSC petition CP 18-2](https://www.cpsc.gov/s3fs-public/CP%2018-2%20Petition%20Floor%20Coverings%20-%20Resubmission%20-%20National%20Floor%20Safety%20Institute_0.pdf) | compiled table (second-hand) | own | 2 (2) | 1 |
| [Kibayashi, Sukigara & Yokura 2019](https://www.jstage.jst.go.jp/article/jte/65/6/65_97/_pdf), Table 3 (numbers read from the page image) | primary measurement | own | 2 (2) | 2 |
| [Ikenaga et al. 2008](https://iitk.ac.in/nicee/wcee/article/14_12-01-0077.PDF) | primary measurement | own | 2 (2) | 1 |
| [Gomez, Kanvinde & Deierlein 2011](https://ej.aisc.org/index.php/engj/article/download/1021/1020) | primary measurement | own | 1 (1) | 1 |
| [Esposito, Sasikumar & Cabboi](https://repository.tudelft.nl/file/File_3f741272-295b-4654-9317-d9140e0c5cda) | primary measurement | own | 2 (2) | 2 |

Density (number of materials citing each source; a material can cite several): Engineering ToolBox [solids](https://www.engineeringtoolbox.com/density-solids-d_1265.html) 31, [wood panels](https://www.engineeringtoolbox.com/timber-mechanical-properties-d_1789.html) 9, [wood species](https://www.engineeringtoolbox.com/wood-density-d_40.html) 7, [metals & alloys](https://www.engineeringtoolbox.com/metal-alloys-densities-d_50.html) 6, [polymers](https://www.engineeringtoolbox.com/polymer-properties-d_1222.html) 6, [ceramics](https://www.engineeringtoolbox.com/ceramics-properties-d_1227.html) 1; Wikipedia [MDF](https://en.wikipedia.org/wiki/Medium-density_fibreboard) 2, [PET](https://en.wikipedia.org/wiki/Polyethylene_terephthalate) 1, [polycarbonate](https://en.wikipedia.org/wiki/Polycarbonate) 1, [silicone rubber](https://en.wikipedia.org/wiki/Silicone_rubber) 1. Because all the ToolBox pages count as one source, 37 of the 41 densities are grade C.

How far to trust them:

- **Most metals, glass & stone still rest on one evidence group.** The handbook tables are compilations. They do not say where each row came from, how it was measured, or on what surface finish. Cast iron, copper, brass & glass have no other source: grade C.
- Zhang et al. measured real samples but do not say what object slid on them, so the counter-surface is unknown.
- Yu et al. is the cleanest match to this project (a metal block pushed across a flat surface by a robot), but covers four surfaces only.
- For Kim et al. only the abstract was read. Akbar et al. is a preprint.
- Supplier sheets (AZoM / Dotmar, INEOS, McNeall) give "typical" values with no test method. Dotmar & McNeall do not say static or kinetic, so their rows are `unspecified`. Polycarbonate rests on one such sheet alone.
- **The board measurements (Kukla et al.) use one tool-steel plate under a 39.5 kg block.** Laminated faces give 0.25 kinetic, raw MDF 0.68. The MDF range is wide because "MDF" covers both; the `surface_finish` column tells them apart.
- **Expanded polystyrene** values come from geotechnical direct shear tests on foam blocks against smooth plastic membranes, at 10 kPa & up. A light foam object on a table is a different situation. "Peak" was entered as static & "residual" as kinetic; that mapping is ours.
- **Polyethylene's default (kinetic) answer is one NIST value, 0.14,** below the 0.18 to 0.22 of the supplier & handbook rows that do not say kinetic.
- **Rubber's kinetic range is one row** (corrugated board on a rubber pad, 0.76).
- The Wood Handbook gives a one-sentence summary range, not a measurement. Its two ranges for moist wood were not recorded, because the table has no "moist" condition.
- The CTU code's values are recommended minimums for lashing cargo. They feed no range; they appear only in exact-pair lookups, next to any measured rows for the same pair.
- Three sources were read through Internet Archive copies because the publishers' sites refused the fetch; their URLs in `sources.csv` are the archive URLs that were opened.
- Density is the density of the solid material. A hollow or mixed-material object weighs less than volume × density.
- Unit conversions made here: the ToolBox solids table is in 10³ kg/m³ & its ceramics table gives specific gravity; both were multiplied by 1000. Nothing else was converted.
- One density is derived rather than quoted: generic "wood" (350 to 900) is the envelope of the oak, pine, maple, beech & walnut rows, because the source has no generic wood row.

What the table still cannot represent: humidity & dirt; wear; how friction changes with speed or load within one pair (only the stated test conditions are recorded, they are not used to adjust a value); & MuJoCo itself takes one sliding coefficient per contact, so static friction, though looked up & carried in the estimate as `friction_static`, is not simulated. For 8 of the 39 materials with static rows (stone, marble, granite, nylon, rubber, leather, fabric, cotton) the static answer is below the kinetic one, because the two come from different sources & counter-surfaces.

## Everyday surfaces added in B16, & the ones left out

Scoring against measured friction showed seven measured surfaces with no entry. Five were added, each from sources opened & re-checked on 2026-12-19:

| Entry | What stands behind it | How far to trust it |
|---|---|---|
| carpet | shoe soles & a shoe on seven nylon pile carpets by three methods (static 0.33 to 1.25), plus a second-hand drag-sled range with the only kinetic row (0.49 to 0.65) | the three methods disagree by a factor of two on the same carpets; all at a person's weight or a shoe's, none a small hard object |
| terry cloth | 16 cotton terry towels on a textile surface tester, 0.29 to 0.47 | contactor not named; state not given; one light load (0.5 N) |
| concrete | wood & rubber on concrete (handbook), steel on mortar & grout (two structural papers), brick on mortar | the mortar & grout rows stand in for concrete; loads of hundreds of kN |
| brick | wood & masonry on brick (handbook), clay brick on mortar along a cracked joint | one measurement paper |
| painted metal | a timber package on a painted steel sheet, static 0.45 | a single value |

Left out because no honest source was found: **sand** (the one measurement opened is a steel ball on sand grains glued to a plate, which its authors separate from the ploughing that dominates on loose sand; the soil-mechanics tables are design values for foundations), **grass** (studded-boot traction only), **felt** (a "typical" billiard-cloth value with no measurement behind it). A lookup for these gets the default.

**Light loads.** Tabletop objects weigh a few newtons; most rows here were measured under far more. Sources that tested a range of loads were checked for a trend. Clay brick on mortar at 6 to 38 N: "no clear dependence between the kinetic coefficient of friction and the normal force". The carpet table's shoe at 0 to 30 N of added load shows no consistent trend either (its ranges over seven carpets: 0.54 to 0.76 at 0 N, 0.64 to 0.73 at 30 N). No source gave a correction, so none is applied: the load a row was measured at is recorded in its `load` cell & nothing more.

## Not sourced

- **No sourced friction (6):** bamboo, hardboard, silicone (answered at tier 4, derived); cork, polyurethane foam, foam rubber (tier 5, default).
- **Friction but no kinetic row (9), so the default answer is converted from rows of another state:** PET, acrylic, polystyrene, polycarbonate, paper, cardboard, silk, terry cloth, painted metal.
- **No sourced density (12):** solid polyurethane, artificial leather, corrugated cardboard, generic fabric, cotton, linen, velvet, silk, laminate, carpet, terry cloth, painted metal.
- **No entry at all:** earthenware & stoneware (the ceramic row's density is porcelain's, so those names are deliberately not aliases), melamine, wool, polyester fabric, flexible (plasticised) PVC, acetal (POM), PTFE, OSB. Friction values for the last three were found but not entered, because adding an entry also needs a sourced density.

## Adding or changing a row

1. Open the source & read the value. Add the source to `sources.csv` if it is new, with its type & an independence group (reuse an existing group if it copies, or shares authors with, a source already there).
2. For friction, add the pair (a new material category also needs a row in `surface_classes.csv`); the pair goes to `friction_pairs.csv`: the source's own wording in `source_says`, the material keys, the state & condition, any finish, speed, load or temperature the source states (leave the rest empty), & the entries it feeds in `applies_to`.
3. Update the combined, kinetic & static ranges & the source keys in `materials.csv`. If a range does not match its pair rows, loading fails & the message states the range it expects.
4. Never put a guessed or derived number in `materials.csv`. To let a material borrow from similar ones, add it to a family in `families.csv`.
5. Run `uv run --locked python -m pytest -q tests/test_materials.py`.
