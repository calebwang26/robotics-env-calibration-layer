"""EMMa (Standley et al., ICLR 2023): 2.88 million Amazon listings with mass,
materials, price & category. This module turns the raw records of
`EMMa_v1.1.fdd` into something the rest of the project can use.

What it is for us: a large set of (photos, mass, material) examples. What to
keep in mind before using any number from it (details in docs/emma.md):

  * It is NOT in this repository & must never be: the terms allow only
    non-commercial research & education, & sharing only with colleagues who
    accept the same terms. Download it yourself after filling in the form.
  * Many values were FILLED IN BY A MODEL by the dataset's authors, not
    listed by a seller. Each record says which ("filled in with EM"). Every
    count & every training label must separate the two, which is what
    `mass_filled`, `price_filled` & `material_filled` are for.
  * Materials are 182 probabilities (one per node of a material taxonomy),
    not a list of names.
  * Mass is in pounds; dimensions are in inches (inferred from the values,
    e.g. a king mattress listed as 80 x 10 x 76; the paper does not say).

The file is read with our own restricted reader (`physest.datasets.fdd`),
never with the `freeze_dried_data` package: the format is pickle, which can
run code when loaded.

    from physest.datasets import emma
    for record in emma.iter_records("data/emma/EMMa_v1.1.fdd"):
        if not record.mass_filled:
            record.mass_kg, record.seller_materials()

For TRAINING use `iter_training_records`, not `iter_records`: it keeps to
EMMa's Train split & leaves out the ABO-500 benchmark objects, six of whose
test objects are in EMMa's Train split.
"""

from dataclasses import dataclass, field

import numpy as np

from physest.datasets import abo, fdd

LB_TO_KG = 0.45359237
INCH_TO_M = 0.0254

# ---- the material taxonomy --------------------------------------------------------
# The 182 node names are from Figure 2 of the paper. The file does not name the
# 182 positions of a record's `materials` vector; the order below (alphabetical,
# ignoring upper/lower case) was established from the data on 2026-12-20:
#   * the paper names 19 nodes whose labels were refined for every object by
#     "smart labeling"; exactly 19 positions are never marked "filled in" in the
#     first 13,465 records, & under alphabetical order those 19 positions are
#     exactly those 19 names (Cardboard, Cardstock, Cherry, Diamond, Electronics,
#     Fabric, Faux-Fur, Food, Genuine Leather, Gold, Lace, Leather, Liquid,
#     Marble, Metal, Nylon, Nylon Plastic, Plastic, Wood). Under the paper's
#     figure order they are an unrelated set;
#   * listings whose text says "hardwood", "pine" or "paint" score highest at
#     the alphabetical position of Wood, "suede" at Leather, "chrome" at Metal.
# Each line is one branch of the paper's tree, parent first; "Parent > Child".
_TREE = """
Metal > Aluminum, Copper, Zinc, Chrome, Tin, Nickel, Silver, Titanium, Cobalt, Gold, Tungsten, Other Metal, Iron, Alloy
Aluminum > Hard-Anodized Aluminum, Cast Aluminum, Other Aluminum
Iron > Cast Iron, Wrought Iron, Other Iron
Alloy > Brass, Carbide, Zinc Alloy, Pewter, Aluminum Alloy, Bronze, Diecast, Sterling Silver, Steel
Steel > Carbon Steel, High Speed Steel, Galvanized Steel, Other Steel, Stainless Steel
Stainless Steel > 18/8 Steel, 18/10 Steel, Other SS
Fabric > Natural Fabric, Synthetic Fabric, Blend
Natural Fabric > Cotton, Wool, Silk, Flannel, Jute, Rayon, Linen, Canvas
Synthetic Fabric > Polyester, Nylon, Microfiber, Plush, Fleece, Velvet, Felt, Oxford, Microsuede, Faux-Fur, Chenille, Elastane, Lace, Satin
Blend > Other Blend, Denim
Paper Material > Paper, Cardboard, Cardstock, Other Paper
Ceramic > Porcelain, Enamel, China, Clay, Other Ceramic
China > Bone China, Vitreous China
Clay > Stoneware, Earthenware
Leather > Faux Suede, Faux Leather, Genuine Leather
Genuine Leather > Patent-Leather, Sheepskin, Nubuck, Suede, Other Leather
Gem > Cubic-Zirconia, Diamond, Amethyst, Peridot, Amber, Topaz, Onyx, Citrine, Pearl, Opal, Garnet, Sapphire, Ruby, Other Gem
Glass > Tempered Glass, Crystal, Regular Glass
Plastic > Thermoplastic, Thermosetting Plastic, Fiberglass, Elastomer
Thermoplastic > TPU, PLA, Acrylic, Tritan, Polyethylene, EVA, ABS, PVC, Polypropylene, Polycarbonate, PET, Nylon Plastic, Other TP
Thermosetting Plastic > Polyurethane, Melamine, Neoprene, Polyresin, Resin, Silicone, Other TSP
Wood > Hardwood, Softwood, Other Wood
Hardwood > Oak, Beechwood, Rosewood, Cherry, Maple, Birch, Mahogany, Teak, Walnut, Rubberwood, Basswood, Other Hardwood
Softwood > Pine, Cedar, Redwood, Other Softwood
Other Wood > MDF, Plywood, Laminate, Cork, Engineered Wood, Manufactured Wood
"""
# Nodes with no parent & no children (the figure draws them as loose top-level
# nodes): each is its own tree.
_LOOSE = ("Rubber, Foam, Wax, Ink, Memory Foam, Latex, Wicker, Rattan, Graphite, Urethane, Nitrile, "
          "Liquid, Carbon Fiber, Elastic, Adhesive, Aluminum Oxide, Stone, Marble, Paint, Food, "
          "Electronics, Other Material")
# How the tree's shape was established: the paper's figure, flattened to text,
# gives the names in depth-first order but not who is whose parent. A parent's
# label always accompanies its child's (a listing labelled Steel is also
# labelled Alloy & Metal), so the shape was checked against which labels
# occur together in about 4,000 seller-labelled listings (2026-12-20): 100 of
# 127 testable links agreed at first, & the rest were corrected to what the
# data shows (Steel sits under Alloy; MDF, Plywood, Laminate & Cork under
# Other Wood; Suede & Sheepskin under Genuine Leather; Stoneware under Clay;
# Rubber, Foam, Stone, Marble & the other loose nodes have no parent). Links
# of rare nodes (under 5 listings in that sample) are from the figure's order
# alone. The 182 NAMES are exact.


def _parse_tree(text):
    parent = {}
    for line in text.strip().splitlines():
        top, children = line.split(" > ")
        parent.setdefault(top.strip(), None)
        for child in children.split(", "):
            parent[child.strip()] = top.strip()
    for name in _LOOSE.split(", "):
        parent[name] = None
    return parent


PARENT = _parse_tree(_TREE)                              # node -> its parent (None at the top)
TAXONOMY = tuple(sorted(PARENT, key=str.lower))          # position in the vector -> node name
NODE_INDEX = {name: i for i, name in enumerate(TAXONOMY)}
N_MATERIALS = 182
assert len(TAXONOMY) == N_MATERIALS, len(TAXONOMY)

# The 19 nodes the paper says were re-labelled for EVERY object with its
# "smart labeling" tool (a classifier trained on a few hand labels). They are
# never marked "filled in", but they are model outputs all the same.
SMART_LABELLED = ("Nylon Plastic", "Nylon", "Cardboard", "Cardstock", "Diamond", "Liquid",
                  "Electronics", "Food", "Gold", "Genuine Leather", "Lace", "Marble", "Faux-Fur",
                  "Cherry", "Leather", "Fabric", "Wood", "Metal", "Plastic")

# The record key that says which values the authors' model filled in: a list
# [bit mask over the materials, flag, flag, flag, flag]. The meaning of the
# flags is not documented anywhere we could find. From the first 13,465
# records: flag 1 is set exactly when the price is not a whole number of cents
# (8,617 of 8,619), & flag 2 exactly when the mass has float32 noise in it
# (e.g. 1.5693054...) instead of a listed value like 0.15. Flags 0 & 3 were
# almost never set; their meaning is a guess (category & ratings, by the order
# of the record's keys) & nothing here relies on them.
FILLED_KEY = "filled in with EM"
_FLAG_PRICE, _FLAG_MASS = 1, 2


class EmmaError(ValueError):
    """A record does not look like an EMMa record. The message says why."""


@dataclass
class EmmaRecord:
    """One listing.

    asin               Amazon's product id (the file's key), or None if unknown
    title              listing title
    mass_lb, mass_kg   mass as stored (pounds) & converted; None if absent
    mass_filled        True if the authors' model produced the mass (not a seller)
    price, price_filled   US dollars; same idea
    dimensions_in      item size as listed, 3 numbers in inches (order as given,
                       not sorted), or None. Most records have none.
    package_dimensions_in   the shipping box's size, inches, or None
    material_probs     182 probabilities, one per TAXONOMY node
    material_filled    182 booleans: True where the model filled the value in
    image_hashes       keys into the (185 GB) image file
    category           path in EMMa's own category tree, as integer node ids
                       (-1 = no deeper level)
    quantity           items per listing (a 12-pack has 12)
    fill_flags         the record's 4 raw 'filled in' flags (see FILLED_KEY above)
    """

    asin: str | None
    title: str
    mass_lb: float | None
    mass_filled: bool
    price: float | None
    price_filled: bool
    dimensions_in: tuple | None
    package_dimensions_in: tuple | None
    material_probs: np.ndarray = field(repr=False)
    material_filled: np.ndarray = field(repr=False)
    image_hashes: tuple = ()
    category: tuple = ()
    quantity: int = 1
    fill_flags: tuple = ()   # the 4 raw flags; only [1] price & [2] mass are understood

    @property
    def mass_kg(self):
        return None if self.mass_lb is None else self.mass_lb * LB_TO_KG

    def volume_m3(self, package=False):
        """Bounding-box volume (length x width x height) in cubic metres, from
        the item's dimensions or (package=True) the box's. None if absent."""
        dims = self.package_dimensions_in if package else self.dimensions_in
        if dims is None:
            return None
        return float(np.prod([d * INCH_TO_M for d in dims]))

    def effective_density(self, package=False):
        """mass / bounding-box volume, kg per cubic metre: what our estimator
        sees when it multiplies a size by a density. None if either is missing
        or the volume is zero."""
        volume = self.volume_m3(package)
        if self.mass_lb is None or not volume:
            return None
        return self.mass_kg / volume

    def seller_materials(self, threshold=0.5):
        """Names of the taxonomy nodes this listing is labelled with, counting
        ONLY values that came from the seller's text (not model-filled, & not
        the 19 smart-labelled nodes, which are model outputs for every object).
        """
        skip = {NODE_INDEX[name] for name in SMART_LABELLED}
        keep = (self.material_probs >= threshold) & ~self.material_filled
        return [TAXONOMY[i] for i in np.flatnonzero(keep) if i not in skip]

    def labelled_materials(self, threshold=0.5):
        """Like seller_materials but also counting the 19 smart-labelled nodes
        (the authors' classifier, trained on hand labels, run on every object).
        """
        keep = (self.material_probs >= threshold) & ~self.material_filled
        return [TAXONOMY[i] for i in np.flatnonzero(keep)]

    @property
    def has_seller_materials(self):
        """True if at least one material value came from the seller's text
        (some position outside the 19 smart-labelled nodes is not filled in)."""
        skip = [NODE_INDEX[name] for name in SMART_LABELLED]
        rest = np.delete(self.material_filled, skip)
        return bool((~rest).any())


def leaves_only(names):
    """Drop every node that is an ancestor of another node in `names`: a
    listing labelled Metal, Steel & Stainless Steel is "Stainless Steel"."""
    names = list(names)
    ancestors = set()
    for name in names:
        up = PARENT.get(name)
        while up is not None:
            ancestors.add(up)
            up = PARENT.get(up)
    return [name for name in names if name not in ancestors]


def _one_box(value, what):
    """EMMa stores dimensions as a list holding one (a, b, c) tuple."""
    if value is None:
        return None
    if not (isinstance(value, list) and len(value) == 1 and len(value[0]) == 3):
        raise EmmaError(f"{what} is {value!r}, expected a list with one triple")
    return tuple(float(x) for x in value[0])


def parse_record(raw, asin=None):
    """Turn one raw record (the dict stored in the file) into an EmmaRecord."""
    if not isinstance(raw, dict) or "materials" not in raw or FILLED_KEY not in raw:
        raise EmmaError("not an EMMa record: no 'materials' or no 'filled in with EM'")
    probs = np.asarray(raw["materials"], dtype=np.float32)
    if probs.shape != (N_MATERIALS,):
        raise EmmaError(f"materials has shape {probs.shape}, expected ({N_MATERIALS},)")
    filled = raw[FILLED_KEY]
    if not (isinstance(filled, list) and len(filled) == 5):
        raise EmmaError(f"'{FILLED_KEY}' is {filled!r}, expected [mask, 4 flags]")
    # the mask is 23 bytes = 184 bits, one per material, highest bit first
    mask = np.unpackbits(np.asarray(filled[0], dtype=np.uint8))[:N_MATERIALS].astype(bool)
    if mask.shape != (N_MATERIALS,):
        raise EmmaError(f"the material mask has {mask.size} bits, expected at least {N_MATERIALS}")
    mass = raw.get("mass")
    price = raw.get("price")
    return EmmaRecord(
        asin=asin,
        title=raw.get("title", ""),
        mass_lb=None if mass is None else float(mass),
        mass_filled=bool(filled[1 + _FLAG_MASS]),
        price=None if price is None else float(price),
        price_filled=bool(filled[1 + _FLAG_PRICE]),
        dimensions_in=_one_box(raw.get("dimensions"), "dimensions"),
        package_dimensions_in=_one_box(raw.get("package_dimensions"), "package_dimensions"),
        material_probs=probs,
        material_filled=mask,
        image_hashes=tuple(raw.get("image_hashes", ())),
        category=tuple(raw.get("category", ())),
        quantity=int(raw.get("quantity", 1)),
        fill_flags=tuple(bool(flag) for flag in filled[1:]),
    )


def open_fdd(path):
    """Open an EMMa .fdd file with the restricted reader. Nothing in the file
    can import or run code; numpy arrays are rebuilt by our own stand-ins."""
    return fdd.FddFile(path, standins=fdd.NUMPY_STANDINS)


def iter_records(path):
    """Every listing in a COMPLETE `EMMa_v1.1.fdd`, as EmmaRecords, in file order."""
    with open_fdd(path) as f:
        for asin, raw in f.items():
            yield parse_record(raw, asin)


def iter_head(path, limit=None, stop_at=None):
    """Listings from the front of a file that is still downloading (no index
    yet, so no ASINs: `asin` is None). `stop_at` = bytes known to have arrived
    from the front (see fdd.iter_head_records)."""
    for _offset, raw in fdd.iter_head_records(path, standins=fdd.NUMPY_STANDINS, limit=limit,
                                              stop_at=stop_at):
        yield parse_record(raw)


def load_splits(path):
    """`splits_v1.1.fdd` as {split name: list of ASINs}. Names in the file:
    All, Train, Val, Test, Held Out, Calibration."""
    with fdd.FddFile(path) as f:
        return {name: f[name] for name in f.keys()}


def iter_training_records(emma_path, splits_path, listed_mass_only=True):
    """The ONLY way EMMa records should reach a training set of ours.

    Yields records that are all of:
      * in EMMa's own Train split (its Val, Test & Calibration stay unseen);
      * NOT one of the 500 ABO-500 benchmark objects. 13 of them are in EMMa
        (checked by ASIN on the full index, 2026-12-20), & the 6 that are
        ABO-500 TEST objects all sit in EMMa's Train split. Training on them
        would leak the benchmark we report against, so all 500 are skipped;
      * (listed_mass_only) carrying a mass a seller listed, not one the
        authors' model filled in.

    Not handled here, because ASINs cannot detect it: the same product under
    a different ASIN (ABO & EMMa are both Amazon catalogues), & overlap with
    image2mass, whose records carry no ASIN or title. Those need look-alike
    checks on image embeddings.
    """
    train = set(load_splits(splits_path)["Train"])
    benchmark = set(abo.load_abo500())
    for record in iter_records(emma_path):
        if record.asin not in train or record.asin in benchmark:
            continue
        if listed_mass_only and (record.mass_lb is None or record.mass_filled):
            continue
        yield record


# ---- small helpers for the counts in docs/emma.md ---------------------------------
MASS_BANDS = (("under 10 g", 0.0, 0.01), ("10-100 g", 0.01, 0.1), ("100 g-1 kg", 0.1, 1.0),
              ("1-10 kg", 1.0, 10.0), ("over 10 kg", 10.0, float("inf")))


def mass_band(mass_kg):
    """Which of the five bands a mass falls in ("under 10 g" ... "over 10 kg")."""
    for name, low, high in MASS_BANDS:
        if low <= mass_kg < high:
            return name
    raise EmmaError(f"mass {mass_kg!r} kg is not a non-negative number")
