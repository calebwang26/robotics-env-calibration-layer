# EMMa: what it is, its terms, its file format & how we read it

EMMa ("An Extensible, Multimodal Dataset of Product Metadata with Smart
Labeling", Standley, Gao, Chen, Wu & Savarese, ICLR 2023;
<https://emma.stanford.edu/>) is 2,883,698 Amazon listings with photos, text,
mass, price, category & a 182-node material taxonomy. Tracker item B21 asks
what it is worth to us, from the metadata only.

This page covers terms, format, safety & the record layout. The counts
(how many listings have a seller-listed mass, a size, a material label;
overlap with ABO; which images would be worth fetching) are in `RESULTS.md`
under "B21", computed by `eval/emma/stats.py`.

**Before training on EMMa:** use `emma.iter_training_records`, never
`iter_records`. 13 of the 500 ABO-500 benchmark objects are in EMMa, & the 6
that are ABO-500 *test* objects all sit in EMMa's Train split. The function
skips all 500 & keeps to EMMa's Train split.

## Terms: non-commercial research only, nothing in this repo

The download link is given after filling in a Google Form linked from the
project page. The form's text (read 2026-12-20, form title "EMMa Dataset
Download (2023)"; it calls the data "the image2mass database", evidently
carried over from the authors' earlier dataset) is:

> (the "Researcher") has requested permission to use the image2mass database
> (the "Database"). In exchange for such permission, Researcher hereby agrees
> to the following terms and conditions:
>
> 1. Researcher shall use the Database only for non-commercial research and
>    educational purposes.
> 2. Neither Stanford University nor any member of the EMMa team make any
>    representations or warranties regarding the Database, including but not
>    limited to warranties of non-infringement or fitness for a particular
>    purpose.
> 3. Researcher accepts full responsibility for his or her use of the
>    Database and shall defend and indemnify the EMMa team and Stanford
>    University, including their employees, Trustees, officers and agents,
>    against any and all claims arising from Researcher's use of the Database,
>    including but not limited to Researcher's use of any copies of
>    copyrighted images that he or she may create from the Database.
> 4. Researcher may provide research associates and colleagues with access to
>    the Database provided that they first agree to be bound by these terms
>    and conditions.
> 5. Stanford University reserves the right to terminate Researcher's access
>    to the Database at any time.
> 6. If Researcher is employed by a for-profit, commercial entity,
>    Researcher's employer shall also be bound by these terms and conditions,
>    and Researcher hereby represents that he or she is fully authorized to
>    enter into this agreement on behalf of such employer.
> 7. The law of the State of California shall apply to all disputes under
>    this agreement.

The paper, the project page & the downloads page contain no other licence
text. What follows for this project:

- **Non-commercial research & education only.** Anything trained on EMMa
  inherits that limit in practice. If this project ever becomes a product,
  EMMa-trained parts would have to be retrained without it.
- **No redistribution.** This repository is public, so no EMMa file, record,
  ASIN list, image, embedding or table derived record-by-record from it is
  committed. `data/` is git-ignored. Aggregate statistics (counts, medians)
  in our write-ups are our own analysis, not the data.
- The photos are Amazon listing photos, copyright their owners; term 3 puts
  the responsibility for copies on the user.
- A second person on the project who wants the files must fill in the form
  themselves (term 4).
- The list of 182 material names in `physest/datasets/emma.py` is from
  Figure 2 of the published paper, not from the data files.

## The files

From the downloads page (all under
`https://downloads.cs.stanford.edu/downloads/emma/`):

| file | size | what |
|---|---|---|
| `EMMa_v1.1.fdd` | 6.7 GB (6,692,678,168 bytes) | every listing's text, image hashes & attributes, keyed by ASIN |
| `splits_v1.1.fdd` | 75.7 MB | ASIN lists: All 2,883,694; Train 2,806,806; Val 26,532; Test 26,940; Held Out 53,472 (= Val + Test); Calibration 23,416 |
| `EMMa_all_images_v1.1.fdd` | 185 GB | JPEG bytes keyed by image hash (7,389,213 images, 500 x 500 per the paper). NOT downloaded |
| `object_embedding_2048_v1.1.fdd` | 12.3 GB | one 2048-number vector per ASIN from the authors' model. NOT downloaded |
| `MTL_img_features_v1.1.fdd` | 4.9 GB | image features per ASIN, averaged over the listing's images. NOT downloaded |
| `MTL_nlp_features_v1.1.fdd`, `MP_net_v2_nlp_features_v1.1.fdd` | 4.9 GB each | text features per ASIN. NOT downloaded |
| `dataset_explorer_search_files_1.1.zip` | 5.2 GB | for the authors' explorer app. NOT downloaded |

Only the first two are approved for download. They go in `data/emma/`.

## The `.fdd` format is pickle, so we do not use its package

The downloads page says to `pip install freeze_dried_data` & open the files
with it. We did not install it. Its source (version 2.6.4 from PyPI, MIT
licence, written by the dataset's first author; read without installing)
shows:

- **Layout** (the original layout, which is what EMMa's files use):
  `record, record, ..., index, index length`. Each record is
  `pickle.dumps(value)`. The index is a pickled dict
  `{key: (start byte, length)}`, optionally holding file-level properties
  under the key `FDD_CUSTOM_ATTRIBUTES`. The last 8 bytes are the index's
  length as a little-endian integer. Records & index can be compressed
  (zlib, bz2, gzip); EMMa's are not.
- The package reads all of it with `pickle.loads`. Newer versions add a
  column/split layout, fall back to `dill` (which can store whole functions)
  & can keep user code in the file.

**Why that matters.** A pickle is a small program, not passive data: it can
contain instructions to import any Python function & call it. Calling
`pickle.loads` on a file from the internet therefore lets the file's author
(or anyone who tampered with it on the way) run code on the machine. We have
no reason to distrust the authors, but "no reason to distrust" is not a
control.

**What the files actually contain** (checked with `pickletools`, which lists
a pickle's instructions without running them, before loading anything):

- `splits_v1.1.fdd`: the index & all six records import nothing. They are
  plain lists of strings.
- `EMMa_v1.1.fdd`: the index (70,367,004 bytes, fetched ahead of the rest
  with a byte-range request) imports nothing: 2,883,694 keys (the paper says
  2,883,698), no file-level properties. Records are plain dicts of strings, numbers & lists, plus
  small numpy arrays. Those ask to import exactly `numpy.ndarray`,
  `numpy.dtype`, `numpy.core.multiarray._reconstruct` &, in some records,
  `numpy.core.multiarray.scalar`. Nothing else was seen in the first 13,465
  records; if anything else ever appears, the reader stops with an error
  instead of importing it.

**Our reader** (`physest/datasets/fdd.py`, about 300 lines, no new
dependency):

- `SafeUnpickler` refuses every import that is not explicitly allowed. The
  allow-list is empty by default.
- The four numpy names are not allowed either. They are answered with small
  stand-ins of our own that only record the shape, number type & raw bytes,
  & the array is then built by `np.frombuffer`. Only plain number types are
  accepted; "object" arrays, which can hide further pickles, are refused. So
  neither the file's code nor numpy's own unpickling code runs.
- `pickle_imports(data)` lists what a pickle would import without running
  it, for inspecting a new file first.
- `FddFile` checks that the index length & every (start, length) pair lie
  inside the file, & reports the newer split layout instead of misreading
  it.
- `iter_head_records` reads records from the front of a file whose download
  has not finished (records are back to back from byte 0; only the keys need
  the index at the end).

Limits, plainly: this stops code execution through imports, which is the
known attack on pickle. It does not bound memory (a hostile file could
declare a gigantic list), & it has been exercised on two files. The tests
(`tests/test_emma.py`) build synthetic files in the same layout, including a
record that pickles to "call `os.system`", which must be refused.

## What one record holds

Keys seen in every one of the first 13,465 records of `EMMa_v1.1.fdd`:

| key | what |
|---|---|
| `title`, `features`, `description` | listing text |
| `image_hashes` | list of keys into the image file (1 to 8+ per listing) |
| `mass` | a number, in **pounds** (values such as 0.4375 = 7 oz; the paper's example reads "Weight 2.16 lbs") |
| `price` | US dollars |
| `materials` | 182 float32 **probabilities**, one per taxonomy node; not a list of names |
| `category` | path in EMMa's category tree as integer ids, padded with -1 |
| `ratings` | share of 1 to 5 star reviews, then the review count |
| `quantity` | items per listing |
| `custom` | 5 probabilities: the properties the authors added with their "smart labeling" tool |
| `filled in with EM` | which values were **filled in by the authors' model**: a 184-bit mask over the materials, then 4 flags |

Present in only some records: `dimensions` (the item's size, one triple, in
**inches**) & `package_dimensions` (the shipping box's size). There is no
separate package-weight field in the file, although the paper describes one.

Record order: the file is not sorted by ASIN & is not in the order of the
splits file's `All` list. It is not shuffled either: the first 200,000
records are all from the Train split, while Val, Test & Calibration listings
only appear later. So the front of the file is not a fair sample of the
whole; any statistic from a partial download must say which part it used.

Three things about this layout decide how EMMa can be used:

1. **Model-filled values are mixed in with listed ones.** The paper says its
   model was used "to fill in missing attributes". The file marks them, & a
   careless reader would never notice: every record has a `mass`, a `price`
   & 182 material numbers. `EmmaRecord.mass_filled`, `.price_filled` &
   `.material_filled` expose the marks. The flags are undocumented; their
   meaning was inferred (flag 1 is set exactly when the price is not a whole
   number of cents, flag 2 exactly when the mass carries float32 noise such
   as 1.5693054 instead of a listed 0.15). Training or scoring mass on
   model-filled masses would be scoring one model against another.
2. **Material labels are probabilities with three different origins.** In the
   paper's words: "The raw data for materials is simply a list of
   seller-entered strings ... We used heuristics to match seller-entered
   materials strings to nodes in the hierarchy when possible in order to
   create the final materials labels." Then: "11% percent of the entries in
   the calibration set were manually labeled, focusing on the most difficult
   instances", & "we applied the smart-labeling process (Section 5) to 19 of
   the material nodes ... to refine the the labels for every object in the
   dataset". So for a given listing & node the number is one of: (a) from the
   seller's text via string-matching heuristics (not marked filled), (b) from
   the authors' classifier for the 19 smart-labelled nodes, which include the
   big ones (Metal, Plastic, Wood, Fabric, Leather; never marked filled, but
   a model output for every object), or (c) filled in by the model (marked).
   None of them is a human looking at the object, apart from part of the
   23,416-listing calibration split. `EmmaRecord.seller_materials()` returns
   only (a).
3. **The vector's order is not written in the file.** Position -> name was
   established from the data: the positions are the 182 names sorted
   alphabetically ignoring case. Evidence: exactly 19 positions are never
   marked filled in the first 13,465 records, & under alphabetical order
   they are exactly the 19 smart-labelled nodes the paper lists; under the
   paper's figure order they are an unrelated set. Listings whose text says
   "hardwood", "pine" or "suede" also score highest at the alphabetical
   positions of Wood & Leather. This is strong evidence, not documentation;
   treat any single rare node with care until checked against listing text.

## Using it

```python
from physest.datasets import emma

splits = emma.load_splits("data/emma/splits_v1.1.fdd")       # {"Train": [asin, ...], ...}
for record in emma.iter_records("data/emma/EMMa_v1.1.fdd"):  # needs the complete file
    if record.mass_filled:
        continue                       # the authors' model's guess, not a listing
    record.mass_kg                     # pounds converted to kg
    record.dimensions_in               # (a, b, c) inches or None
    record.effective_density()         # kg/m3 from mass & bounding box, or None
    record.seller_materials()          # taxonomy names from the seller's text only
```

`emma.iter_head(path, stop_at=bytes_arrived)` does the same on the front of a
partial download, without ASINs.
