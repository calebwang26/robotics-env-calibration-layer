# Material table

Tracker item B6 (the material-table half). Given a material name, this folder returns a density & a sliding-friction estimate, each as "best guess ± uncertainty" in the shared estimate format (`estimates/`).

It is a saved file, not a live search. Every number was copied from a published table or paper that was opened & read on 2026-12-19, & the files record which one. Nothing was filled in from memory. Where no source was found the cell is empty & the lookup returns a clearly labelled default instead.

## Using it

```python
from physest.materials import lookup, friction_estimate, density_estimate

lookup("PP").name                  # 'polypropylene'   (None if the name is unknown)
friction_estimate("oak")           # kinetic by default:
                                   # ParamEstimate(mean=0.4035, std=0.0807, units='dimensionless',
                                   #   source='material_table',
                                   #   reference='kinetic (sliding) friction, envelope of 5 pair rows: https://...')
friction_estimate("oak", kind="static")    # 0.41 ± 0.107, reference starts 'static friction, ...'
friction_estimate("oak", kind="combined")  # 0.41 ± 0.107, every row together
friction_estimate("PET")           # no kinetic row -> combined, & the reference says so:
                                   #   'combined friction (...), envelope of 1 pair row (no kinetic pair row for 'pet'): https://...'
density_estimate("stainless steel")  # mean 7740, std 387, units 'kg/m^3'
friction_estimate("unobtainium")   # wide default, source='default'
```

Names are matched after lower-casing & replacing punctuation with spaces, against each row's name & its alias list ("PP", "aluminium", "steel, stainless"). There is no fuzzy matching: "steel wool" is not "steel".

## The files

| File | One row is | Rows |
|---|---|---|
| `sources.csv` | a publication: short key, URL, title, what kind of source it is, the date it was read | 20 |
| `friction_pairs.csv` | one published friction value for a **pair** of surfaces, with the source's own wording, & which material entries it feeds | 98 |
| `materials.csv` | a material: aliases, a density range & three friction ranges (combined, kinetic, static), with source keys & notes | 50 |
| `table.py` | the loader, the checks, & the helpers above | |

Of the 50 materials, 41 have a density & 41 have a friction range. Of those 41, 33 have a kinetic range & 29 a static range.

Loading runs these checks & refuses the files if one fails: low ≤ high; finite, positive numbers; a number never appears without a source (nor a source without a number); every source key resolves to a URL; no duplicate names or aliases; & each material's combined friction range equals the envelope of the pair rows that apply to it, its kinetic range the envelope of its kinetic rows, & its static range the envelope of its static rows. The last check means a friction number cannot be typed into `materials.csv` on its own: there has to be a published pair row behind it.

## Friction belongs to a pair of surfaces, not to a material

A friction coefficient describes two surfaces rubbing together: oak on oak is 0.48 to 0.62 while leather on oak is 0.52 to 0.61 & cast iron on oak is 0.49. The sources publish pairs, so `friction_pairs.csv` keeps them as pairs, each with its condition (dry) & kind:

- **static**: the coefficient that must be overcome to start sliding;
- **kinetic** (also called sliding or dynamic): the coefficient while sliding;
- **unspecified**: the source gives a number without saying which (two supplier sources, 5 rows).

A simulator, though, wants one number per object, & Part B does not know what the object will sit on. So one range per material is built like this.

**The simplification.** A material's friction ranges are each an envelope (lowest low to highest high) of every pair row that:

1. names that material on either side,
2. is dry (no grease, oil or water), &
3. has a counter-surface that could plausibly be a tabletop or tray: wood, steel or an unnamed "metal", cast iron, glass, stone, a plastic, cardboard, rubber, the material itself for non-metals, or an unstated counter-surface in a measurement paper.

Each row's `applies_to` cell lists the entries it feeds, so the rule can be audited row by row. From the rows that pass, three ranges are kept per material:

| Range | Built from | Columns in `materials.csv` |
|---|---|---|
| kinetic | kinetic rows only | `friction_kinetic_low`, `friction_kinetic_high` |
| static | static rows only | `friction_static_low`, `friction_static_high` |
| combined | every row: kinetic, static & unspecified | `friction_low`, `friction_high` |

### Which range `friction_estimate` returns

An object being pushed is sliding, so the simulator's sliding coefficient should be the **kinetic** value where one was published. `friction_estimate(name, kind=...)`:

| `kind` | Returns |
|---|---|
| `"auto"` (default) | the kinetic range if the material has at least one kinetic pair row; otherwise the combined range |
| `"kinetic"` | kinetic rows only |
| `"static"` | static rows only |
| `"combined"` | every row together |

The estimate's `reference` text begins with the range that was used ("kinetic (sliding) friction, envelope of 5 pair rows: ...") & says when `"auto"` fell back ("... (no kinetic pair row for 'pet')"), so the choice is visible downstream. Asking for `"kinetic"` or `"static"` explicitly never falls back to another kind: if the material has no row of that kind you get the labelled default.

Eight materials have friction but no kinetic row, so `"auto"` gives their combined range: polyethylene, PET, acrylic, polystyrene, polycarbonate, paper, cardboard, silk.

Splitting the kinds narrows the wide ranges a lot. Cast iron: combined 0.15 to 1.1, kinetic 0.15 to 0.56. Copper: combined 0.21 to 1.05, kinetic 0.21 to 0.53. Glass: combined 0.4 to 1.0, kinetic 0.4 to 0.53.

What this throws away, & what it gets wrong:

- **The counter-surface.** The range answers "this material against some common surface", not "against your table". The true value for a specific table can sit anywhere in the range, or outside it.
- **Static friction is not simulated.** Static & kinetic differ (cast iron on cast iron is 1.1 static & 0.15 kinetic in the same source row). MuJoCo takes one sliding coefficient per contact, so the default hands it the kinetic one; the extra force needed to start an object moving is not represented. A kinetic range is also built from fewer rows than the combined one (rubber's is a single row, corrugated board on a rubber pad, 0.76), so narrower does not always mean better known.
- **Surface finish, dirt, humidity, load & speed.** Not represented. One source shows polyurethane going from 0.28 to 1.0 with sliding speed.
- **Coverage is uneven.** Some ranges rest on one pair from one paper (ABS: stainless steel sliding on an ABS sheet). The `friction_note` column says what each range is built from. A narrow range means few sources, not a well-known value.

Rows recorded but **not used** (empty `applies_to`, reason in `note`):

- outdoor surfaces: wood on concrete or brick, rubber on asphalt or concrete;
- clean like-on-like non-ferrous metal pairs (aluminum on aluminum 1.05 to 1.35, copper on copper 1.6), since aluminum & copper are not tabletop surfaces;
- glass on nickel, leather fibre board, composite flooring (no matching entry);
- a handbook row "solids on rubber, 1.0 to 4.0", which names no counter-surface, compound or method & would move the rubber midpoint from 0.73 to 2.1. **This one is a judgement call.** To include it, put `rubber` in its `applies_to` cell & update the rubber row in `materials.csv`; the loader will tell you the new range.

Some entries **borrow** a range (`friction_as` column): pine, maple, beech & walnut use the generic "wood" range, because the sources' wood rows name no species; granite uses "stone"; borosilicate glass uses "glass".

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

Example: oak combined friction 0.2 to 0.62 → 0.41 ± 0.107. Oak kinetic friction 0.287 to 0.52 → 0.4035 ± 0.081 (the floor: the range alone would give 0.059). Paper friction, one value 0.20 → 0.20 ± 0.04 (floor).

The midpoint is a poor summary when a range is lopsided (polyurethane 0.28 to 1.0; copper's combined range 0.21 to 1.05). The std is wide in those cases, which is the honest signal; Part A's calibration is what corrects it.

Values are not clipped to the range Part A's editor was trained on (friction 0.2 to 1.0 in `envs/push_box.py`). A few means sit at or below its lower edge: ABS 0.14, polyethylene, PET & paper 0.20, stainless steel 0.23.

## The default (unknown material, or no sourced value)

`source="default"`, with the reason in `reference`. It is built from the table itself rather than chosen by hand:

- mean = the median of the per-material midpoints;
- std = the whole table's envelope read as a 95% interval.

| | mean | std | table envelope |
|---|---|---|---|
| friction, `kind="auto"` (the default) | 0.38 | 0.224 | 0.12 to 1.0 |
| friction, `kind="kinetic"` | 0.38 | 0.224 | 0.12 to 1.0 |
| friction, `kind="static"` | 0.41 | 0.258 | 0.15 to 1.16 |
| friction, `kind="combined"` | 0.41 | 0.265 | 0.12 to 1.16 |
| density | 1040 kg/m³ | 2277 kg/m³ | 15 to 8940 kg/m³ |

The friction default is built from the ranges of the kind asked for. With `"auto"` each material contributes what it would return by default (kinetic, else combined).

It carries no information about the object; it only says "some material like the ones in the table". For density the std is larger than the mean, so whoever uses it must clip to positive values. The trained estimator (B7) is the intended source of density when the material is unknown.

## Where the numbers come from

Friction (number of pair rows used, out of 88 used rows: 42 kinetic, 41 static, 5 unspecified; 10 more are recorded but unused):

| Source | What it is | Rows used | Materials it feeds |
|---|---|---|---|
| [Engineering ToolBox friction table](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html) | compiled handbook table; no primary source per row | 48 | 27 |
| [Zhang, Dana & Nishino 2016](https://arxiv.org/abs/1603.07998) | peer-reviewed; kinetic friction of 137 surface samples on an inclined plane | 12 | 19 |
| [RoyMech friction table](https://roymech.org/Useful_Tables/Tribology/co_of_frict.html) | compiled handbook table | 6 | 4 |
| [Kim et al. 2019](https://koreascience.kr/article/JAKO201909358631381.page) | peer-reviewed; corrugated board & paperboard | 6 | 3 |
| [Yu et al. 2016](https://arxiv.org/abs/1604.04038) | peer-reviewed; stainless steel blocks pushed over ABS, acetal, plywood, polyurethane | 5 | 9 |
| [Akbar et al. 2019](https://arxiv.org/abs/1902.03573) | preprint; blocks sliding down a PVC gutter | 3 | 7 |
| [AZoM / Dotmar](https://www.azom.com/article.aspx?ArticleID=4094) | supplier table; plastics against steel; static or kinetic not stated | 3 | 4 |
| [Villacorta & Ogale 2013](https://peer.asee.org/micro-patterned-polypropylene-films-reduced-sliding-friction.pdf) | conference paper; kinetic friction of polypropylene film, stainless steel sled | 3 | 2 |
| [McNeall Plastics polypropylene sheet](https://mcneall-plastics.squarespace.com/s/Polypropylene-McNeall-Plastics-Spec-Sheet.pdf) | supplier spec sheet; one value against steel, kind & method not stated | 1 | 2 |
| [McNeall Plastics polycarbonate sheet](https://mcneall-plastics.squarespace.com/s/Polycarbonate-McNeall-Plastics-Spec-Sheet.pdf) | supplier spec sheet; one range against steel, kind & method not stated | 1 | 2 |

Density (number of materials citing each source; a material can cite several): Engineering ToolBox [solids](https://www.engineeringtoolbox.com/density-solids-d_1265.html) 31, [wood panels](https://www.engineeringtoolbox.com/timber-mechanical-properties-d_1789.html) 9, [wood species](https://www.engineeringtoolbox.com/wood-density-d_40.html) 7, [metals & alloys](https://www.engineeringtoolbox.com/metal-alloys-densities-d_50.html) 6, [polymers](https://www.engineeringtoolbox.com/polymer-properties-d_1222.html) 6, [ceramics](https://www.engineeringtoolbox.com/ceramics-properties-d_1227.html) 1; Wikipedia [MDF](https://en.wikipedia.org/wiki/Medium-density_fibreboard) 2, [PET](https://en.wikipedia.org/wiki/Polyethylene_terephthalate) 1, [polycarbonate](https://en.wikipedia.org/wiki/Polycarbonate) 1, [silicone rubber](https://en.wikipedia.org/wiki/Silicone_rubber) 1.

How far to trust them:

- The Engineering ToolBox & RoyMech tables are compilations. They do not say where each row came from, how it was measured, or on what surface finish. The two overlap heavily & probably share ancestors, so agreement between them is not independent confirmation. They supply most of the table.
- Zhang et al. measured real samples but do not say what object slid on them, so the counter-surface is unknown.
- Yu et al. is the cleanest match to this project (a metal block pushed across a flat surface by a robot), but covers four surfaces only.
- For Kim et al. only the abstract was read. Akbar et al. is a preprint. AZoM / Dotmar is a supplier's table of named stock-shape grades, which may not behave like the plastic in a household object; it speaks of "sliding resistance" but does not say static or kinetic, so its rows are marked unspecified & feed the combined range only.
- Polypropylene's kinetic range comes from one conference paper on thin film (film against a stainless steel sled 0.34, film on film 0.193); a moulded tub may differ. Polycarbonate rests on a single supplier spec sheet (0.52 to 0.58 against steel) that gives neither the test method nor static vs kinetic, so it has no kinetic range.
- Wikipedia is used for four densities where the handbook had one value or none.
- Density is the density of the solid material. A hollow or mixed-material object weighs less than volume × density.
- Unit conversions made here: the ToolBox solids table is in 10³ kg/m³ & its ceramics table gives specific gravity; both were multiplied by 1000. Nothing else was converted.
- Where sources disagree the envelope is taken & the row's note says so. One density is derived rather than quoted: generic "wood" (350 to 900) is the envelope of the oak, pine, maple, beech & walnut rows, because the source has no generic wood row.

## Not sourced

Left empty on purpose, so they fall back to the default:

- **Friction (9):** bamboo, MDF, particleboard, hardboard, cork, silicone, polyurethane foam, foam rubber, expanded polystyrene.
- **Kinetic friction (8 more, which have a combined range only):** polyethylene, PET, acrylic, polystyrene, polycarbonate, paper, cardboard, silk.
- **Density (9):** solid polyurethane, artificial leather, corrugated cardboard, generic fabric, cotton, linen, velvet, silk, laminate.
- **No entry at all:** earthenware & stoneware (the ceramic row's density is porcelain's, so those names are deliberately not aliases), melamine, wool, polyester fabric, flexible (plasticised) PVC.

## Adding or changing a row

1. Open the source & read the value. Add the source to `sources.csv` if it is new.
2. For friction, add the pair to `friction_pairs.csv` with the source's own wording in `source_says` & the entries it feeds in `applies_to`.
3. Update the combined, kinetic & static ranges & the source keys in `materials.csv`. If a range does not match its pair rows, loading fails & the message states the range it expects.
4. Run `uv run --locked python -m pytest -q tests/test_materials.py`.
