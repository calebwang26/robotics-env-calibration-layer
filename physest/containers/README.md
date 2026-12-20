# Containers

Tracker item B26. A bottle, can, jar, box or bin is a shell plus contents, & its mass depends far more on the contents than on the shell: by the numbers in this folder a full 750 ml glass bottle weighs about 2.7 times the empty one, & a full half-litre plastic bottle about 19 times. One wrong assumption (full or empty) is a mass error of that size, & the payoff experiment (`RESULTS.md`, Part C) found mass error to be the costliest kind.

This folder answers, for one container: what does it weigh at a stated fill, where is its center of mass, & how sure are we. It is plain arithmetic plus three small tables built from measured or published numbers. Nothing in it is trained.

## The pieces

| File | What it is |
|---|---|
| `model.py` | The arithmetic. `solve(...)` takes whatever is known (empty mass, capacity, net contents, contents name, fill, total mass, height) & works out the rest, each with an uncertainty & a line saying how. |
| `contents.py`, `contents.csv`, `contents_sources.csv` | Density of 38 common contents (water, milk, oil, sugar, flour, rice, cereal, bleach, ...), each stored as the source's own words. |
| `sourcecheck.py` | Downloads the sources & checks that every quote in `contents.csv` is really on its page. |
| `allowance.py`, `packaging_allowance.csv` | Typical shell mass for a kind of package, as a function of the net contents. Fitted to weighed packaging. |
| `package_types.py` | Names the kind of package (glass jar, food can, plastic bottle, carton, ...) from a description of its parts. |
| `extract.py` | Reads net contents, pack count, capacity, empty weight, rated load & the packaging's description out of a product page's text or a label the describer read. |
| `estimate.py` | Converts a solved container into the project's shared estimate format (`estimates/`). |
| `evals/fetch_off.py`, `evals/off.py`, `evals/fit_allowance.py` | Download the weighed-packaging slice of Open Food Facts, load it, & fit the allowance on half of it. |
| `evals/ycb_containers.csv` | The fixed inputs for the YCB check (see the protocol below). |
| `evals/rated_load_products.csv`, `evals/rated_load_readings.csv` | The 16 products chosen for the rated-load check, & my own reading of each page. |

## Using it

```python
from physest.containers import solve, mass_at_fill, com_z_at_fill, FULL, EMPTY, UNKNOWN_FILL
from physest.containers import allowance

# A can of soup: the label says NET WT 305 g, nothing else is known.
s = solve(net_mass=0.305, fill_fraction=FULL, allowance=allowance.for_type("food_can"))
s["mass"]         # 0.358 +- 0.022 kg     label + a typical can
s["mass_empty"]   # 0.053 +- 0.022 kg     "packaging allowance for food_can: typical shell 52.8 g ..."

# A 750 ml bottle of water whose empty mass the page states.
s = solve(net_volume=750e-6, contents="water", mass_empty=0.5, height=0.30)
s.missing["mass"]                 # fill level not given, so no total mass is claimed
mass_at_fill(s, FULL)             # 1.249 kg
mass_at_fill(s, EMPTY)            # 0.5 kg
mass_at_fill(s, UNKNOWN_FILL)     # 0.875 +- 0.217 kg: could be anything from empty to full
com_z_at_fill(s, 0.3)             # -0.033 m: center of mass 3.3 cm below the middle
```

Every quantity is in SI units & may be given as a number, a `(mean, std)` pair or a `Value`. `solve` never fills a gap silently: with no fill level there is no total mass, & `UNKNOWN_FILL` has to be passed on purpose. If more is given than is needed & the numbers contradict each other (a 12-pack's weight next to one item's net contents), the solution carries a warning.

`estimate.to_params(solution, source)` returns `ParamEstimate`s under the names the shared format reserves: `mass`, `mass_empty`, `capacity`, `fill_fraction`, `com_z`.

## The model & what it leaves out

```
net_mass       = density x capacity                 contents when full
contents_mass  = fill_fraction x net_mass           contents now
mass           = mass_empty + contents_mass         what a scale reads
mass_empty     = allowance(package type, net_mass)  only if nothing better is known
```

- **Capacity** means the volume of contents when the container is as full as it is sold. The air gap under the lid is not modelled, so a net volume printed on a pack is taken as the capacity.
- **Center of mass** uses the simplest model that can be right for an upright container: a straight prism (the same cross-section from bottom to top), an empty shell balanced at half its height, & contents that fill level from the bottom. So `com_z` is zero when empty or full & negative in between, lowest at a fill of `(sqrt(1 + r) - 1) / r` where `r` is net mass over empty mass. It is wrong for a bottle with a long neck or a heavy base, & says nothing about a tilted or moving container, where a liquid moves.
- **Uncertainty** is carried to first order. Each given number & each table lookup is an independent source of doubt, & every derived value remembers how much of its std comes from which source, so a doubt shared by two terms is counted once.

## Contents densities

`contents.csv` has one row per kind of contents & stores quotes, not numbers:

```
water, ..., liquid, "fao_density: Water, liquid, 20 °C 0.998 TB || fao_density: Water 1 CG x"
```

The density range of a row is computed when the table loads, by reading the number at the end of each quote & converting it with the source's unit. A number can only enter the table inside a quote. `sourcecheck` then checks each quote against the downloaded page (99 quotes, all found on 2026-12-20):

```
uv run --locked --with pypdf python -m physest.containers.sourcecheck fetch
uv run --locked python -m physest.containers.sourcecheck check
```

(`pypdf` is used for that one command to read two PDF sources; it is not a project dependency.)

Sources: the FAO/INFOODS Density Database v2.0 (most rows), two Engineering ToolBox tables, & two makers' safety data sheets (bleach, liquid laundry detergent). The best guess is the middle of the range the quotes span & the std is that range divided by sqrt(12), with a floor: 1% for a liquid with several quotes, 3% for a liquid with one, 12% for powders & grains. The floors are a judgement & are explained in `contents.py`.

What to know before trusting a row:

- **Granular rows are bulk densities** (air gaps included) & depend on how the product settled. The sources disagree by 16 to 33% for sugar, flour & rice.
- 13 of the 38 rows rest on one quote. Bleach & laundry detergent are one product's data sheet each.
- The FAO table is itself compiled from other tables; it is not a set of fresh measurements.
- No row for condensed soup, long pasta, powder detergent, dish soap, shampoo, glass cleaner, honey, ketchup or mustard: no source was opened for them.

## Packaging allowance

When the empty mass is not known, `allowance.shell_mass(package_type, net_mass_kg)` supplies a typical one:

```
shell mass (g) = exp(a) x (net contents in g) ^ b        within a factor exp(sigma) for two packages in three
```

| kind of package | weighed products | typical shell / contents | shell for 300 g of contents | scatter (factor) |
|---|---|---|---|---|
| glass jar | 338 | 0.68 | 200 g | 1.18 |
| glass bottle | 208 | 0.67 | 220 g | 1.33 |
| food can | 177 | 0.18 | 52 g | 1.50 |
| carton box | 352 | 0.12 | 38 g | 1.84 |
| tray pack | 615 | 0.095 | 23 g | 1.71 |
| paper bag | 190 | 0.095 | 20 g | 2.86 |
| plastic pot or tub | 503 | 0.066 | 19 g | 1.76 |
| plastic bottle | 234 | 0.043 | 23 g | 1.50 |
| drink can | 124 | 0.039 | 12 g | 1.32 |
| beverage carton | 112 | 0.037 | 21 g | 1.43 |
| flexible plastic (bag, pouch, film) | 1,739 | 0.026 | 7 g | 1.90 |
| other | 344 | 0.067 | 21 g | 3.11 |
| unknown (all of the above) | 4,936 | 0.060 | 18 g | 3.32 |

**Where the numbers come from.** Open Food Facts volunteers have weighed the empty packaging parts of some products (`weight_measured`, grams). `evals/fetch_off.py` downloads the 17,352 products with at least one weighed part (about 300 MB of transfer out of a 7.8 GB file, 16 MB kept). A product is used only if its packaging list is marked complete, every part has a weight, the net quantity is 5 g to 5 kg, & the packaging is between 0.1% & 500% of the net quantity (`evals/off.py: usable`). A hash of the barcode puts each product in the **fit half** or the **held-out half**. The table above is fitted on the 4,936 usable fit-half products & nothing else:

```
uv run --no-project --with duckdb python -I physest/containers/evals/fetch_off.py --out data/containers/off_packagings
uv run --locked python -m physest.containers.evals.fit_allowance
```

**Choices made inside the fit half** (by leaving out a fifth at a time & predicting it from the rest; the held-out half was not opened):

| choice | alternatives | what decided it |
|---|---|---|
| power law in net contents | constant fraction | median error of the shell mass 34% against 44% |
| typical value = median | mean of the fitted distribution | median error of the total mass 2.0% against 2.4 to 2.7% |
| sigma from the 16th & 84th percentiles | plain std of the residuals | the plain std is inflated by a few wild entries; with it 76% of left-out products fell inside "1 sigma" on a log scale instead of 68% |
| std in grams = typical x sinh(sigma) | the lognormal's own std; typical x sigma | closest to 68% inside 1 std (73%); all three reach only about 90% inside 2 std, because the errors have heavier tails than a bell curve |

So the expectation, before any held-out score: about 73% of true shell masses inside 1 std & about 90% inside 2 std.

**Limits.** The products are food & drink, mostly European, entered by volunteers. "Complete" is the volunteer's tick, not a check. Millilitre labels were read as grams when fitting (water density), which the low exponents make harmless. The kind of package is decided by a fixed order of shapes (`package_types.py`), written from the fit half's tags. Nothing here covers non-food containers (a paint tin, a storage bin, a mug).

Contains information from [Open Food Facts](https://world.openfoodfacts.org), made available under the Open Database License (ODbL) 1.0. The raw download stays in the git-ignored `data/`; only the 13 fitted lines are committed.

## Reading it from documentation

```python
from physest.containers import extract, solve, FULL

facts = extract.extract_facts(page_text, title=page_title, url=url)   # one cheap model call, cached
facts = extract.extract_facts_regex(page_text, title=page_title)      # no model, free, weaker
facts = extract.facts_from_description(description)                   # a label the describer read

facts.net_mass        # SpecValue(0.340 kg, quote="NET WT 12 OZ (340g)")
facts.pack_count      # 12 for "Pack of 12", else None
facts.max_load        # SpecValue(544 kg, quote="1,200 lb. total weight capacity ...", note="total; maker's rating")
facts.stated()        # which fields the page states at all
s = solve(fill_fraction=FULL, **extract.to_solve_kwargs(facts, package_type="food_can"))
```

It follows the project's rule for anything read by a model (`physest/search/extract.py`, whose checker it reuses): a value is kept only if its quote is in the text & the number can be parsed from that quote by `physest/search/units.py`. The stored value is the parsed one. What failed is listed in `facts.dropped`.

Decisions made in code, not by the model:

- **Weight or volume** is decided by which parser can read the quote: "oz" inside "23 fl oz" is a volume.
- **Packs.** "Pack of 12", "6/Carton", "4 x 125 g" set `pack_count` (the count must be in its own quote). A net amount marked as the whole pack's is divided by the count; "4 x 125 g" settles whether 500 g is one item or four without asking the model.
- **Several sizes on one page.** If the page lists 500 ml, 750 ml & 1 L, the one that also appears in the page title is used; otherwise none is, & all are kept in `net_options`.
- **Rated load.** Every rating is kept in `max_load_options` with the page's words for what it covers. `max_load` is the rating for the whole product if there is one, else the first per-part rating, labelled as such. A rating is the maker's figure, with a safety margin of unknown size; it is not a measured failure load.
- **Fill level is never set** by `to_solve_kwargs`: a page describes the product as sold & cannot know how full the object in front of the robot is.

The model call goes through `physest.search.llm` (on-disk cache, usage ledger) & uses `claude-haiku-5-5`, the cheapest model the project uses; a page costs about a tenth of a cent. The prompt, the per-part rule & the regex reader's line handling were adjusted on 7 pages that are in none of the evaluation sets (4 pack listings from the durable-goods half of the YCB run, 3 maker pages for a shelf, a stool & a shelf unit).

## Results

In `RESULTS.md`, section B26. In one line each: the allowance cuts the median error of a full package's mass from 5.9% (net alone) to 2.0% on held-out Open Food Facts & from 10.2% to 3.4% on a 1999 US thesis that weighed everything; the stated std is honest on the first & too small on the second; net contents are on 9 product pages in 10 & are read correctly; a load rating is on 7 of 16 hardware pages & is read correctly; fill level, empty mass on its own & center of mass cannot be had from documentation.

The scripts are in `evals/`: `run_off`, `run_ycb`, `run_thesis`, `run_pages`, `run_rated_load`, with `scoring.py` shared by the first three.

## Evaluation protocol (written before any scoring)

This section was committed with the model, before the held-out half was read or any score computed. The evaluation code & its results come in a later pull request & must follow it. Rule: run once, report whatever comes out, change nothing afterwards. A bug in the scoring code may be fixed, & is then reported with the before & after.

**What is predicted.** Gross mass of a full, unopened package from the net contents printed on it: `solve(net_mass or net_volume + contents, fill_fraction=FULL, allowance=for_type(kind))`, with the files in this folder as committed here.

**Baseline.** Net contents alone, as the search chain does today (`RESULTS.md`, B9 part 2).

**Reported for each set:** number of products; median & mean relative error of the gross mass, model & baseline; share within 5% & within 10%; share of true values inside 1 & 2 std of the prediction; the same per kind of package; & the error of the shell mass alone. Also the same with the kind of package withheld (the "unknown" line), which is what a caller gets when it cannot tell.

**Set 1: Open Food Facts, held-out half.** Every held-out product passing `off.usable`. True shell mass = the weighed parts. True gross = net contents + weighed parts. This set has no weighing of the full pack: its gross is the printed net plus the measured shell, so it tests the allowance, not the label. Products labelled in grams use the printed net as the net mass. Products labelled in millilitres use volume x the contents-table density for the category (`off.CATEGORY_TO_CONTENTS`); those with no mapped category are left out of the gross-mass scores & counted.

**Set 2: YCB, weighed on a scale.** Gross mass from Table 2 of the YCB paper (`eval/answer_keys/ycb_table2.csv`), for the ten packaged foods & two cleaners that B9 part 2 used. The net contents must not come from anyone who has seen the scale reading, so they are taken only from what the B9 run's describe step wrote down from the photos (its cached outputs, both runs):

- Tier A, the label was read: the describe step's `model_text` contains the printed net weight.
- Tier B, the size was guessed: a size appears only in the describe step's features or search queries. Used as it stands, even where B9 suspected it wrong.
- Left out: objects for which the describe step gave no size, or two different ones.

The kind of package for each object is my own reading of the YCB photo, written down in `evals/ycb_containers.csv` before scoring. Twelve objects at most: this set can show a gross failure, not measure a rate.

**Set 3: Fitchko 1999, weighed on a scale, both halves.** A Michigan State thesis ("Reduced packaging analysis of consumer goods", https://d.lib.msu.edu/etd/28254) weighed the product & each packaging part of 252 US grocery products on a Mettler PM 2000 to 0.01 g. Its tables survive only as scanned text. A product is used if a parser recovers, from that text, a label weight in grams & ounces that agree within 3%, a measured product weight between 0.5 & 1.5 times the label, & a packaging total; the kind of package comes from `package_type_from_text` on the thesis's own description. True gross = measured product + measured packaging. Products sold by volume were measured in a graduated cylinder, not weighed, & are scored on shell mass only. If fewer than 50 products can be recovered, the set is reported as unusable rather than scored. This is the only set that is independent of the fit in place & time (United States, 1999).

**Set 4: how often pages state each field, & how well it is read** (added with the extractor, before it was run on any of these pages). Pages: every page text the B9 part 2 run sent to its extractor for the ten packaged foods & two cleaners (`RESULTS.md`, B9 part 2), one copy per URL, at least 500 characters long. For each, `extract_facts` is run once. Reported: the share of pages on which each field is stated (net contents, pack count, package, capacity, empty weight, rated load), & for how many of the 12 objects at least one page gives net contents. Accuracy: for 20 of the pages, picked by a hash of the URL, I read the page myself & write down the net contents & pack count before the extractor runs; the extractor is then compared with my reading. "My reading" is one reader's, not a second measurement. These pages were found by a search for YCB's products, so this is not a random sample of the web.

**Set 5: rated load.** The 16 products in `evals/rated_load_products.csv` (shelves, hooks, step stools, carts, storage bins from six makers whose sites answer a plain request), each picked as the first match in the maker's own catalogue order & not for what its page says. `evals/rated_load_readings.csv` holds my own reading of every page, written before the extractor was run on any of them: 7 of the 16 state a load rating (this line first said 8, a miscount of that same file; the file was not changed). Reported: whether the extractor agrees that a rating is or is not stated; whether every rating I read is among its options & nothing else is; & whether its `max_load` equals the one my reading gives under the same rule (whole product if stated, else the first per-part rating). No measured failure loads exist to compare with; this checks reading, not truth.

**Not evaluated, & why.** Fill level from a photo: a search found no dataset of household containers with measured fill & photos (the CORSMAL set has nominal 0, 50 & 90% classes on 9 cups & boxes, & its site is offline; LabLiquidVolume measures lab glassware from above). Fill level of an opened container needs interaction (lifting or tilting), which is Part A's side. The center-of-mass model is not scored: no measured center of mass of filled containers was found.
