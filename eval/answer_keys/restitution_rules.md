# Restitution held-out check: rules written before scoring

Tracker item B25. This file & `restitution_heldout.csv`, `restitution_mapping.csv` & `restitution.py` were committed **before** the scoring script was run on the real table. The script is run once. Nothing in the table, the lookup, the mapping or these rules is changed afterwards because of what the score shows; if something is found to be wrong, the fix & both scores are reported.

## What is honest & what is not about this test

- **The answers were seen first.** The four sources below were read while searching for restitution data, before these rules were written, so their numbers were known when the mapping & the rules were chosen. The table's rows were entered before the held-out sources were chosen, & no table row came from them. This is a weaker guarantee than a sealed test & the report must say so.
- **It is small**: 21 directly measured cases from 3 sources, & 1 fitted value from a fourth. A tennis ball appears 5 times & a golf ball 3 times.
- **It is the wrong kind of object.** 17 of the 21 are structured balls (hollow, inflated, layered or assembled), most of them sports balls built to bounce, & not what a robot finds on a table. Only 4 are solid single-material objects (steel, glass, wood, cast resin), & all 4 are balls from one classroom page. The only box-shaped object on a table is the fitted one.
- No dataset of measured restitution for identified everyday objects was found. IDPP's "elasticity" split is balls in online videos with no stated material, & its `gt_restitution` key holds friction.

## The held-out sources (none is a source of the table)

| Key | What | Cases |
|---|---|---|
| `bennett2005` | Bennett & Meepagala, "Coefficients of Restitution", The Physics Factbook (a school lab report, 2005): 9 balls dropped 92 cm on a concrete floor, 5 trials each. https://hypertextbook.com/facts/2006/restitution.shtml | 9 |
| `haron2012` | Haron & Ismail, IOP Conf. Ser.: Mater. Sci. Eng. 36 012038 (2012): golf, table tennis, hockey & cricket balls dropped 1.3 to 1.7 m on 25 mm steel & wood plates. https://doi.org/10.1088/1757-899X/36/1/012038 | 8 |
| `chanda2026` | A Research Square preprint (not peer reviewed): one tennis ball dropped 1.000 m on concrete, ceramic tile, a wooden board & a rubber mat, 10 trials each; values from the abstract. https://doi.org/10.21203/rs.3.rs-11184187/v1 | 4 |
| `acosta2021` | Acosta, Yang & Posa, arXiv 2110.00541, Table I: a 10 cm acrylic cube tossed on a wooden table, restitution 0.125 "determined by minimizing the prediction error", i.e. fitted to trajectories, not read from a rebound. | 1 (reported apart) |

Left out: basketball & tennis-ball rebound limits in sports rule books (a specification window, not a measurement of an object), & anything whose numbers could not be opened.

## Rules

1. **One case per (source, object, surface).** Where a source gives several drop heights (Haron: five), the truth is their mean.
2. **Mapping** (`restitution_mapping.csv`, one reason per row). An object or surface is mapped to a material-table entry only if the source names the material or the object has one well-known construction. Structured objects: a layered solid is the material that fills most of it; a hollow object is its shell. An unknown plastic, resin or metal stays unmapped.
3. **What is asked.** `restitution_estimate(object material, against=surface material)`. If the object is unmapped, the surface's material is asked about alone (the rule used for friction in B9). If neither is mapped the case is listed as unmapped & not scored.
4. **Object kind**, fixed in `restitution_heldout.csv` before scoring: `solid` (one material all the way through) or `structured` (hollow, inflated, layered or assembled).
5. **Headline** = every scored case with a directly measured rebound (`measurement = rebound_height`). The fitted cube is scored & shown on its own line, never averaged in.
6. **Estimators compared on the same cases:**
   - the table (all usable rows);
   - the table's own wide default for every case (tier 5: knows nothing about the object);
   - a flat guess, 0.5 ± 0.289 (the mean & std of "anything from 0 to 1");
   - sensitivity, fixed now: the table without the uncited vendor page; & the table with primary measurements only.
7. **Numbers reported:** mean absolute error, bias, share of truths inside 1 & 2 std with a 95% range for each share, the rank correlation between the table's guess & the truth, & breakdowns by object kind, source & lookup tier. Every case is listed.
8. **How the result will be read** (fixed now):
   - the table "helps" if its mean absolute error is lower than the default's by more than 0.02 on the headline; "no better" if within 0.02 either way; "worse" otherwise;
   - its uncertainty is "overconfident" if the 95% range of the inside-2-std share lies wholly below 95%, or that of the inside-1-std share wholly below 68%;
   - a result on fewer than 10 cases is described as an anecdote whatever it shows.

## What is expected (written before the run)

The table is mostly millimetre-sized hard spheres in a lab, where steel & glass return 0.8 to 1.0. The held-out objects are larger, dropped from about 1 m onto floors & plates, & mostly return 0.6 to 0.8. So the table is expected to guess too high for the solid objects, & to have nothing specific to say about most of the sports balls. A table that "beats" the default here would be a surprise.
