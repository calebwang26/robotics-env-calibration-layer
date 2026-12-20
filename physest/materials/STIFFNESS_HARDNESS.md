# Stiffness & hardness

Tracker item B22. The friction table next door (`README.md`) is about a pair of surfaces. The properties here belong to one material: how stiff it is (Young's modulus, Poisson's ratio) & how hard its surface is to dent (Shore A & Shore D hardness). Same discipline as for friction: every number was copied from a page or PDF that was opened & read (2026-12-19 & 2026-12-20), each row keeps the source's own wording & conditions, & nothing was filled in from memory. Where no source was found there is no row, & the lookup says where its answer came from instead.

Restitution (bounciness) is not here; it has its own files in this folder.

## Using it

```python
from physest.materials import (stiffness_estimate, stiffness_lookup,
                               hardness_estimate, hardness_lookup, poisson_estimate)

stiffness_estimate("steel")                     # Young's modulus, units "Pa": about 2.1e11, x/÷ 1.13
stiffness_estimate("oak")                       # along the grain (what a handbook's one number means)
stiffness_estimate("pine", direction="across")  # across the grain: about 14 times softer
stiffness_estimate("foam_rubber")               # no row of its own: DERIVED from polyurethane foam
stiffness_estimate("category:plastic")          # "some plastic, kind unknown"
stiffness_estimate("velvet")                    # no source for any fabric: wide default

hardness_estimate("rubber")                     # Shore A (units "shore_a"): 55 ± 18
hardness_estimate("polypropylene")              # Shore D (units "shore_d"): 76.5 ± 10
hardness_estimate("polyurethane", "shore_d")    # CONVERTED from Shore A with suppliers' charts
hardness_estimate("steel", "shore_d")           # a BOUND: nobody publishes Shore hardness for steel
hardness_estimate("velvet", "shore_d")          # nothing known: the whole scale, 50 ± 25.5

poisson_estimate("steel")                       # 0.28, units "dimensionless"

r = stiffness_lookup("rubber")                  # the full story
r.tier, r.grade, r.n_independent, r.rows        # where it came from & the published rows used
r.t_mean, r.t_std                               # natural log of pascals, & its std
```

All four return a `ParamEstimate` (`estimates/`). Its `source` is `material_table` for a published value of that material, `similar_material` for anything derived (family, category, converted, bound) & `default` when nothing is known. Its `note` starts with the tier & carries the range, the grade, the sources & how the std was built; `reference` holds the source URLs.

Parameter names in the shared format: `youngs_modulus` (Pa), `shore_a`, `shore_d`. Poisson's ratio has no reserved name yet; `poissons_ratio` (dimensionless) is what the data files call it.

## The files

| file | what it holds |
|---|---|
| `stiffness.csv` | 361 published rows: Young's modulus (260 used) & Poisson's ratio (66 used); 35 more are recorded but feed nothing, each with a note starting "not used" |
| `hardness.csv` | 81 published rows: Shore D (47 used), Shore A (24 used), 10 recorded but not used |
| `hardness_scales.csv` | 23 paired Shore A / Shore D points from three suppliers' comparison charts |
| `mechanics_sources.csv` | the 98 sources: URL, title, type, independence group (44 groups), date read |
| `mechanics.py` | shared machinery: loading & checking rows, the tiers, how the std is built |
| `stiffness.py`, `hardness.py` | the lookups |

A row is "this material, this value or range, as this source prints it": the number & unit as printed (GPa, psi, N/mm2 ...; converted when loaded), the kind of test if stated (tensile, flexural, compressive), the condition (grade, moisture, rigid or plasticised), the direction (along or across the grain, in the plane of a sheet), the temperature & the foam density where the source gives them, & `source_says`, the source's wording.

## What each property is, & what a simulator can do with it

**Young's modulus** (Pa) is how hard a material is to stretch or squeeze: stress divided by strain. It spans seven orders of magnitude across household things (steel 2e11, hard plastic 2e9 to 3e9, rubber 1e6 to 1e8, soft foam 1e4 to 1e7), so everything is done on a log scale & an answer reads "a factor of 1.3 either way", never "± 1 GPa". The `ParamEstimate` stores the geometric centre as its mean & half the width of the 1-std interval as its std, & says so in the note; use `stiffness_lookup(...).t_mean / .t_std` for the true shape.

**Poisson's ratio** (no unit) is how much a material bulges sideways when squeezed: 0 for cork, about 0.3 for metals, nearly 0.5 for rubber. Only entered for materials that are the same in every direction: wood, paper, board, cork & leather have several ratios (one per pair of directions; leather's published value is 0.6) & those are left out.

**Shore hardness** is what a durometer reads: a spring-loaded pin pressed on the surface, 0 (the pin sinks fully in) to 100 (no dent). Shore A uses a blunt pin & a soft spring & is meant for rubber; Shore D uses a sharp pin & a spring about five times stronger & is meant for hard plastics. They are two instruments, not two units. See below for how they relate.

What MuJoCo, a rigid-body simulator, can use:

| property | rigid-body simulation | deformable simulation or grasp planning |
|---|---|---|
| Young's modulus | **Not used directly.** Bodies do not deform. Contact softness is set by `solref` (a time constant & damping ratio, default "0.02 1", or a stiffness & damping given directly as negative numbers) & `solimp`. Those describe the contact as a whole (shapes, masses, how far it is allowed to sink in), not a material constant, so a modulus does not convert into them; it can at most order materials from soft to hard contact. | **Used directly**: MuJoCo's `flexcomp` takes `<elasticity young="..." poisson="..."/>`. Also what any finite-element or soft-body simulator asks for. |
| Poisson's ratio | Not used. | Used with Young's modulus, as above. |
| Shore hardness | Not used: no simulator takes it as an input. | Useful to a grasp planner as "does this surface give under a fingertip", & as a check on a modulus for rubbers (the two are related for elastomers). Its real value here is that it is what our measured truth is in. |

So for today's rigid-body pipeline these numbers change nothing by themselves. They matter once objects are simulated as deformable, or a gripper needs to know whether a thing is squashy.

## How an answer is found (tiers)

Stiffness & Poisson's ratio:

1. rows published for this material;
2. rows for similar materials (its family in `families.csv`), labelled DERIVED;
3. rows for every material of its category, labelled DERIVED (also the answer to `category:plastic`);
4. a wide default: the middle of all materials that have a value.

Of the 55 materials, 44 have a Young's modulus of their own, 2 borrow from their family (foam rubber, artificial leather), 1 from its category (painted metal) & 8 get the default (the fabrics, carpet, laminate: sources give the modulus of a single fibre, which says little about a cloth).

Hardness has six tiers:

1. rows for this material on the asked scale (15 materials on Shore D, 4 on Shore A);
2. rows on the other scale, read across the comparison charts, labelled CONVERTED;
3. a BOUND, for a rigid material (metal, glass, ceramic, stone, concrete, brick) whose Young's modulus is above that of everything with a published value on that scale: it reads between the hardest published value & 100;
4. family; 5. category; 6. nothing known: the whole scale, 50 ± 25.5.

Wood is answered along the grain unless `direction="across"` is asked. Across-grain rows exist for beech, pine, walnut & generic wood only; for other woods the along-grain answer comes back with a warning.

## How wide an answer is

Nothing is typed in as "± 20%". As for friction, the table measures its own disagreement: for every material that two independent source groups give a value for, how far apart are their centres? `d` is the 68th percentile of those gaps, per broad class when the class has at least 10 gaps:

| class | Young's modulus: d (log ratio) | gaps |
|---|---|---|
| metal, glass, stone, ceramic | 0.15 (about 16%) | 49 |
| plastic | 0.13 | 87 |
| wood & wood panels | 0.29 | 36 |
| rubber, foam, leather, paper | 2.3 (a factor of 10) | 9: too few, the pooled 0.20 is used |

An answer's std is the larger of the published range (read as a 95% interval) & `(d/√2)·√(1+1/n)` for `n` independent sources. Family & category answers add the measured disagreement between members. For Shore hardness `d` is 11.7 points for plastics & 14.9 for wood on Shore D; Shore A has 9 gaps (they give 14 points), one short of the threshold, so the fallback of 5 points is used. That makes Shore A answers too narrow; see the B22 section of `RESULTS.md`.

Sources that copy each other count once. The groupings are deliberately coarse: every Wikipedia & Engineering ToolBox page is one group (they share rows), the Wood Handbook & the ToolBox timber page are one, the Cambridge data book & AZoM are one (both from the Granta database), all Curbell pages are one, the six wood hardness papers sharing an author are one.

## Shore A & Shore D: how they relate, & the caveats

- **They overlap only in the middle.** Suppliers' charts line the two scales up so that Shore A 100 sits at Shore D 50 to 60. The three charts in `hardness_scales.csv` disagree by up to 12 points: Shore A 70 is Shore D 22 (Walker Rubber), 26 (Pleiger, between its two printed points) or 30 (Mykin). One of the three is headed "For comparison purposes only. Do not use as a conversion chart."
- **Sources say not to convert.** MatWeb: "the correlation between the two Shore Durometer hardness scales is weak; attempts at conversion between the scales are therefore discouraged." So a converted answer is labelled, uses the envelope over the charts, & gets extra scatter (8 points, measured from the charts' disagreement).
- **Both scales are unreliable near their ends.** A durometer vendor's summary of the standard: "readings below 10 and above 90 are not to be considered reliable". The usual practice (& the one the NeRF2Physics measurements follow) is to switch to Shore D when Shore A reads above 90.
- **Rigid things read at the top.** Two durometer makers say a Shore A gauge reads 99 to 100 on glass or steel, & one warns that doing this with a Shore D gauge may damage it. Those rows are recorded in `hardness.csv` but not used as hardness values: 100 means only "too hard for this scale". They are the published support for the bound tier.
- **The bound is an argument, not a measurement.** It says a stiffer material dents less. A real hand-held reading on steel or glazed ceramic comes out below 100 (see `RESULTS.md`, B22: 84 to 97), & a crumbly surface lower still.
- **Hand-held readings scatter.** One paper notes the standard itself warns that hand-held use "will cause variations in the results".

## Where the numbers come from

Young's modulus & Poisson's ratio: the Cambridge University Engineering Department Materials Data Book, Kaye & Laby (UK National Physical Laboratory), Engineering ToolBox, Wikipedia, MakeItFrom, the US Forest Products Laboratory Wood Handbook (chapters 5 & 12), Curbell Plastics & Professional Plastics property tables, two geotechnical "useful numbers" sheets for stone & concrete, manufacturers' datasheets (birch plywood, MDF, borosilicate glass, expanded polystyrene, cast polyurethane, porcelain) & papers that measured leather, bamboo, cork, paper, corrugated board, silicone & upholstery foam.

Shore hardness: the Curbell, Omnexus & Professional Plastics tables for plastics; seven papers that measured Shore D on solid wood; suppliers' charts of everyday objects for rubber & leather (rubber band, tyre tread, shoe sole, leather belt); MISUMI's catalogue & a 2026 paper for polyurethane & silicone.

## Not sourced, or weak

- **No Shore value found** for metals, glass, ceramic, stone, brick, concrete (see the bound), plywood, MDF, particleboard, hardboard, walnut, bamboo, foams (they are sold by Shore OO or by firmness), paper, cardboard, fabrics, carpet & laminate. "Book cover, 40 Shore D" from one chart is recorded but not used for cardboard.
- **Leather & rubber hardness** rest on example charts ("leather belt: 80 Shore A"), not on measurements.
- **Ceramic stiffness** is one maker's porcelain (104 GPa). Alumina values (220 to 416 GPa) are recorded & not used: a dinner plate is not a technical ceramic.
- **Brick** is one range from one data book (10 to 50 GPa).
- **Fabrics, carpet, laminate**: no usable modulus.
- **Polyethylene** mixes low- & high-density grades in one entry, so its range is wide (0.1 to 1.6 GPa).
- **Nylon** stiffness depends on how much water it has absorbed; no source used here says which state it measured.
- **Rubber, silicone, polyurethane & foams** have ranges of a factor of 3 to 4 either way. That is real: the modulus depends on the grade, & for foams on the density, which a photo does not show.
- **Green (freshly cut) wood** rows are recorded but not used; household wood is dry.

## Adding or changing a row

1. Open the source & read the value. Add the source to `mechanics_sources.csv` if it is new (reuse an independence group if it copies, or shares authors with, one already there).
2. Add the row to `stiffness.csv` or `hardness.csv` with the number & unit as printed, the conditions, the source's wording in `source_says` & the table entries it feeds in `applies_to`. A row that feeds nothing needs a note starting "not used" & the reason.
3. Run `uv run --locked python -m pytest -q tests/test_mechanics.py tests/test_stiffness_hardness_data.py`.
