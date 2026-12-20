# Material table

Tracker item B6 (the material-table half). Given a material name, & optionally the context (what it rests on, whether it is already sliding, dry or greasy), this folder returns a friction & a density estimate, each as "best guess ± uncertainty" in the shared estimate format (`estimates/`).

It is a saved file, not a live search. Every sourced number was copied from a published table or paper that was opened & read on 2026-12-19, & the files record which one. Nothing was filled in from memory. Where no source was found the cell is empty; the lookup then answers from similar materials or from a wide default, & says which.

## Using it

```python
from physest.materials import lookup, friction_estimate, friction_lookup, density_estimate

lookup("PP").name                       # 'polypropylene'   (None if the name is unknown)

friction_estimate("cast iron")          # default: kinetic, dry, counter-surface unknown
                                        #   0.355 ± 0.157   (range 0.15 to 0.56, grade C)
friction_estimate("cast iron", against="oak")        # that exact pair: 0.49 ± 0.147
friction_estimate("cast iron", state="static")       # to START it moving: 0.65 ± 0.344 (0.2 to 1.1)
friction_estimate("steel", against="steel", condition="lubricated")   # 0.0825 ± 0.025
friction_estimate("hardboard")          # no source: derived from plywood, MDF & particleboard; source='similar_material', grade D
friction_estimate("unobtainium")        # wide default, source='default'

r = friction_lookup("cast iron", against="oak")      # the same lookup, with the full story
r.tier, r.tier_name                     # 1, 'exact pair'
r.low, r.high, r.grade, r.n_independent # 0.49, 0.49, 'C', 1
r.pairs                                 # the published pair rows that were used
r.estimate                              # the ParamEstimate that friction_estimate returns

density_estimate("stainless steel")     # mean 7740, std 580, units 'kg/m^3'
```

Every estimate's `note` starts with the tier it came from & carries the state, the range & the grade; its `reference` holds the source URL(s) & nothing else. Both are saved to JSON, so the reasoning survives. For `friction_estimate("oak")`:

```
tier 2 of 5 (this material in this state, any counter-surface): kinetic friction of oak, dry,
0.287 to 0.52 from 6 pair rows; grade A, 3 independent sources [zhang2016 0.287-0.374;
handbook_friction_tables 0.32-0.52; fpl_wood_handbook 0.3-0.5], their midpoints 0.09 apart

reference: https://arxiv.org/abs/1603.07998; https://www.engineeringtoolbox.com/...; https://...
```

Names are matched after lower-casing & replacing punctuation with spaces, against each row's name & its alias list ("PP", "aluminium", "steel, stainless"). There is no fuzzy matching: "steel wool" is not "steel".

## The files

| File | One row is | Rows |
|---|---|---|
| `sources.csv` | a publication: key, URL, title, its **type** (primary measurement, supplier datasheet, compiled table, design standard, encyclopedia), its **independence group**, the date it was read | 31 |
| `friction_pairs.csv` | one published friction value for a **pair** of surfaces, with its context & the source's own wording | 199 |
| `materials.csv` | a material: aliases, a density range & three sourced friction ranges (combined, kinetic, static) | 50 |
| `families.csv` | a group of similar materials, with a one-line reason | 11 |
| `table.py` | the loader, the checks, & the lookups above | |

Of the 50 materials, 41 have a sourced density & 44 a sourced friction range (37 kinetic, 35 static).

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

The finish, speed, load & temperature cells are filled for 55 of the 199 rows. The big handbook tables state none of them, & nothing was guessed.

### How a lookup is answered: five tiers

`friction_estimate(material, against=None, state="kinetic", condition="dry")` uses the most specific evidence it has & says which tier that was.

| Tier | Used when | Range |
|---|---|---|
| 1 exact pair | `against` is given & a row exists for exactly that pair, state & condition | envelope of those rows |
| 2 this state | the material has rows in the asked state | envelope of its rows in that state, any counter-surface |
| 3 combined | it has rows, but none in the asked state | envelope of all its rows; the note says the state was not available |
| 4 family-derived | it has no sourced friction, but similar materials do | envelope of the family's sourced members, **labelled DERIVED**, grade D |
| 5 default | nothing above applies | a wide value built from the whole table, `source="default"` |

The default state is **kinetic**, because a pushed object is sliding. The default condition is **dry**, which also accepts rows marked `clean` or `not_stated`. `state="combined"` asks for every row whatever its state.

Details worth knowing:

- **Tier 1 sees rows the general ranges leave out.** Aluminum on aluminum (1.05 to 1.35) is kept out of aluminum's general range because aluminum is not a tabletop, but it is the right answer to `friction_estimate("aluminum", against="aluminum", state="static")`.
- **If `against` is not in the table, or the pair has no row,** the lookup moves on to tier 2 & the note says so. It never guesses a pair.
- **Lubricated & wet** rows are only ever used when that condition is asked for. Tiers 4 & 5 hold dry data only, so a lubricated lookup with no row of its own gets the default, labelled as a dry default.
- **Tier 3 can hand back static numbers for a kinetic question** (acrylic has static rows only). The note states that the range is combined & that no kinetic row exists.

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

- outdoor surfaces: wood on concrete or brick, rubber on asphalt or concrete;
- clean like-on-like non-ferrous metal pairs (aluminum on aluminum, copper on copper);
- expanded polystyrene foam on itself (0.61 to 1.16), since a foam block is not a tabletop;
- the 20 rows from the CTU cargo-securing code, which are *recommended design values*, not measurements;
- every lubricated & wet row (40 rows);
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

| Grade | Meaning | std multiplied by |
|---|---|---|
| A | 2 or more independent sources, at least one a primary measurement | 1.0 |
| B | 2 or more independent sources, none a primary measurement | 1.25 |
| C | a single independent source | 1.5 |
| D | no source for this material: derived from its family | 2.0 |

The multipliers are our choice, not measured. They exist so that "one handbook said so" comes out visibly less certain than "two labs agree".

Where independent sources disagree, both are kept: the range is the envelope over all of them, & the note lists each group's own range & how far apart their midpoints are (`Evidence.by_group`, `Evidence.spread` in code). Example, polyethylene on steel: a NIST measurement gives 0.14 kinetic, a supplier 0.18 to 0.22 (state not given), a handbook 0.2 static.

Grades of the default (kinetic, dry) answer across the 50 materials: A 12, C 32, D 3, & 3 with no data at all (cork, polyurethane foam, foam rubber: default). By state, among sourced ranges: kinetic A 11, C 26; static A 9, B 1, C 25; combined A 25, C 19. Density: B 4, C 37.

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
- **Floor on std**, as a fraction of the mean, so a material with one published value does not come out as "known exactly":
  - friction 20%. In the one source with several samples per material (Zhang et al. 2016, Table 1) the largest spread within a class is about 22% of its mean (leather: std 0.108 on mean 0.494).
  - density 5%. A plain choice with no source, standing for grade & moisture differences.
- **Grade factor**: the result is multiplied by 1.0, 1.25, 1.5 or 2.0 for grades A to D (table above).

Examples. Oak kinetic 0.287 to 0.52, grade A → 0.4035 ± 0.081 (the floor: the range alone would give 0.059). Cast iron kinetic 0.15 to 0.56, grade C → 0.355 ± 0.157 (range gives 0.105, × 1.5). Paper, one value 0.20, grade C → 0.20 ± 0.06 (floor 0.04, × 1.5).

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

Friction: 199 pair rows, of which 129 feed the any-counter-surface ranges (56 kinetic, 65 static, 8 unspecified).

| Source | Type | Independence group | Rows (used in ranges) | Materials fed |
|---|---|---|---|---|
| [Engineering ToolBox friction table](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html) | compiled table | handbook tables | 80 (48) | 27 |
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
| [TIMRA timber test report 2008](https://moodle.lnu.se/pluginfile.php/6491815/mod_resource/content/1/TIMRA_Practical_Tests_with_Timber_Cargoes.pdf) | primary measurement | cargo securing | 3 (3) | 6 |
| [CTU Code 2014, Annex 7 Appendix 2](https://web.archive.org/web/2024id_/https://unece.org/fileadmin/DAM/trans/doc/2014/wp24/CTU_Code_January_2014.pdf) | design standard | cargo securing | 20 (0) | 0 |
| [USDA Wood Handbook 2010, ch. 4](https://web.archive.org/web/2024id_/https://www.fpl.fs.usda.gov/documnts/fplgtr/fplgtr190/chapter_04.pdf) | compiled table | own | 1 (1) | 6 |
| [AZoM / Dotmar](https://www.azom.com/article.aspx?ArticleID=4094) | supplier datasheet | own | 3 (3) | 4 |
| [INEOS polypropylene sheet](https://www.ineos.com/globalassets/ineos-group/businesses/ineos-olefins-and-polymers-usa/products/technical-information--patents/ineos-engineering-properties-of-pp.pdf) | supplier datasheet | own | 4 (4) | 2 |
| McNeall Plastics [polypropylene](https://mcneall-plastics.squarespace.com/s/Polypropylene-McNeall-Plastics-Spec-Sheet.pdf) & [polycarbonate](https://mcneall-plastics.squarespace.com/s/Polycarbonate-McNeall-Plastics-Spec-Sheet.pdf) sheets | supplier datasheet | one group for both | 2 (2) | 4 |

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

What the table still cannot represent: humidity & dirt; wear; how friction changes with speed or load within one pair (only the stated test conditions are recorded, they are not used to adjust a value); & MuJoCo itself takes one sliding coefficient per contact, so static friction, though now looked up separately, is not simulated.

## Not sourced

- **No sourced friction (6):** bamboo, hardboard, silicone (answered at tier 4, derived); cork, polyurethane foam, foam rubber (tier 5, default).
- **Friction but no kinetic row (7), so the default answer is their combined range:** PET, acrylic, polystyrene, polycarbonate, paper, cardboard, silk.
- **No sourced density (9):** solid polyurethane, artificial leather, corrugated cardboard, generic fabric, cotton, linen, velvet, silk, laminate.
- **No entry at all:** earthenware & stoneware (the ceramic row's density is porcelain's, so those names are deliberately not aliases), melamine, wool, polyester fabric, flexible (plasticised) PVC, acetal (POM), PTFE, OSB. Friction values for the last three were found but not entered, because adding an entry also needs a sourced density.

## Adding or changing a row

1. Open the source & read the value. Add the source to `sources.csv` if it is new, with its type & an independence group (reuse an existing group if it copies, or shares authors with, a source already there).
2. For friction, add the pair to `friction_pairs.csv`: the source's own wording in `source_says`, the material keys, the state & condition, any finish, speed, load or temperature the source states (leave the rest empty), & the entries it feeds in `applies_to`.
3. Update the combined, kinetic & static ranges & the source keys in `materials.csv`. If a range does not match its pair rows, loading fails & the message states the range it expects.
4. Never put a guessed or derived number in `materials.csv`. To let a material borrow from similar ones, add it to a family in `families.csv`.
5. Run `uv run --locked python -m pytest -q tests/test_materials.py`.
