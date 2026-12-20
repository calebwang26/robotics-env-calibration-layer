"""Step B6, search half: turn a match verdict & page specs into a mass estimate.

The match checker (B4) says how a product page relates to our object; the spec
extractor (B5) says what the page lists. This file combines the two into the
project's shared record, an `ObjectEstimate` (see estimates/README.md): mass as
"best guess +- one standard deviation", with where it came from.

    verdict   what the page gave        result
    -------   ----------------------    -----------------------------------------
    exact     item weight               mass = that weight, tight std, "exact_match"
    exact     shipping weight only      mass below that weight, wide std, noted
    near      item weight               mass scaled to our size if the sizes can be
                                        trusted (see "Scaling" below), wider std,
                                        "near_match"; NOT scaled when the photo check
                                        confirmed the product
    near      shipping weight only      both adjustments, widest std
    any       net weight only           contents + a packaging allowance, std widened
              (a packaged consumable)   to cover the allowance
    any       a listing for N units     the weight divided by N if N is stated outright,
                                        no mass if it is not
    none      anything                  no mass: the caller uses the learned estimator
    any       no weight on the page     no mass
    any       several item weights,     midpoint of them, std widened by half
              can't tell which is ours  their range (see extract.choose_item_weight)

Only mass is written here. Friction & center of mass come from the material
tables & defaults in the other half of B6.

EVERY STD BELOW IS A FIRST GUESS. None has been measured against data yet. The
plan is to calibrate them in the evaluation step (B9): collect (estimate, true
mass) pairs per row of the table above & set each std to the spread actually
observed. Until then, treat them as "the right order of magnitude".
"""

import math

from estimates.format import ObjectEstimate, ParamEstimate
from physest.search.extract import UNLABELLED_NOTE
from physest.search.match import DIM_CLOSE_TOL
from physest.search.types import MatchVerdict, ProductSpecs

# All stds are RELATIVE: a fraction of the estimated mass. An error in a listed
# weight scales with the weight (rounding to 2 digits, a missing lid), so a
# fixed number of grams would be too loose for a mug & too tight for a chair.

# Exact match, page states an item weight. What is still uncertain: listings
# round (to 0.1 lb or 1 oz); the stated weight may or may not include a lid,
# batteries or accessories; seller-entered weights are noisy (TRACKER.md notes
# 1.0 lb is the most common value in ABO); & units vary slightly in
# manufacture. 5% is a guess at the sum for a correctly matched product.
EXACT_REL_STD = 0.05

# Exact match, but the page says only "weight" without saying item or shipping.
# It is probably the item weight, but if it is a boxed weight the true mass is
# lower by the packaging share (see below), so the std is doubled.
EXACT_UNLABELLED_REL_STD = 0.10

# Near match: a similar product, not ours. Its weight is first scaled by the
# ratio of bounding-box volumes (ours / theirs), which assumes both fill their
# boxes with the same average density. That assumption is the main error:
# products of one kind differ in wall thickness & material. 30% is a guess at
# that spread within a product category.
NEAR_REL_STD = 0.30
# Near match where the sizes can't be compared (ours or the listing's is
# missing), so no scaling is possible & the reference may be a different size
# altogether. Wider again.
NEAR_NO_DIMS_REL_STD = 0.50

# ---- Scaling a near match's weight to our size ---------------------------------
# A scaled weight is only as good as the two sizes it is computed from, & a
# page's "size" is often not the item's: a package, an open length next to a
# closed one, two numbers of three. One live run turned a correct 142 g into
# 12 g this way. So scaling is done only when all of this holds:
#
# 1. The photo check did NOT confirm the page as this very product. If it
#    did, the page's weight is the answer & a size difference is more likely
#    bad page data than a real one, so the weight is used as listed.
# 2. The two boxes have about the same shape. Sides are sorted & compared
#    pairwise; sibling sizes of one product (a bottle 20% taller, a table a
#    size up) change every side by a similar factor. If one side's factor is
#    more than SHAPE_MISMATCH_MAX times another's, the listed size is not of
#    a sibling of our object, whatever it is of.
SHAPE_MISMATCH_MAX = 1.5
# 3. The volume ratio is within these bounds. "Same density, different box"
#    is a fair guess between neighbouring sizes. Past a factor of 2 either way
#    it is not: walls, lids, handles & electronics don't grow with the box, &
#    a page that far from our size is probably about something else.
SCALE_MIN, SCALE_MAX = 0.5, 2.0
# When one of these fails the weight is used unscaled with the wide
# NEAR_NO_DIMS_REL_STD, & the note says why.
#
# A scaled weight also gets a wider std the further it was moved: this share
# of the correction is counted as one more independent error. A weight scaled
# by 1.1 gains 5%; one scaled by 2.0 gains 50%.
SCALE_STD_SHARE = 0.5

# Shipping weight only. The parcel weighs at least as much as the product, so
# the listed number is an UPPER BOUND on the mass. A Gaussian can't express a
# hard bound, so we centre the estimate below it: packaging is assumed to be
# 15% of the parcel (light for dense goods, far more for fragile ones in foam),
# & the std is also 15% of the parcel weight. That puts the listed shipping
# weight exactly one std above the mean: about 84% of the probability sits
# below the bound, & masses down to 55% of the parcel weight are within 2 std.
SHIPPING_ITEM_FRACTION = 0.85
SHIPPING_REL_STD_OF_PARCEL = 0.15

# ---- Net weight: the contents of a packaged consumable -------------------------
# A food or cleaner's page states the NET weight: what is inside. The object
# on the table is contents + can, box or bottle. On three weighed YCB foods
# the scale read 12 to 24% above the label's net weight (RESULTS.md, "B9,
# part 2"). So: mass = net weight x (1 + 18%), the middle of that range, &
# the allowance brings its own std of 15% of the mass. That is wider than the
# 12-to-24% range itself on purpose, because three foods are thin evidence: a
# film bag adds 2% (1 std below), a glass jar 50% (2 std above).
PACKAGING_ALLOWANCE = 0.18
PACKAGING_REL_STD = 0.15

# ---- A listing for several units ---------------------------------------------------
# "Pack of 12" markers: the listed weight is for 12. It is divided by the
# count, & because the pack's own box & the rounding of a small per-unit
# number are unknown, this much relative std is added.
PACK_REL_STD = 0.15

# No std is ever smaller than this. Listings round to 1 g at best, & a 5%
# std on a 20 g object would claim 1 g precision that no page supports.
MIN_MASS_STD_KG = 0.005


def _volume(dims):
    return dims[0] * dims[1] * dims[2]


def scale_factor(ours, listed):
    """The volume ratio (ours / listed) for scaling a near match's weight, or
    why it must not be used. Returns (ratio, "") or (None, reason). See the
    "Scaling" constants above."""
    sides = [a / b for a, b in zip(sorted(ours), sorted(listed))]
    if max(sides) > SHAPE_MISMATCH_MAX * min(sides):
        return None, (f"the page's listed size has a different shape from ours (side "
                      f"ratios {min(sides):.2f} to {max(sides):.2f}), so it may be a "
                      "package or an opened-out length")
    ratio = _volume(ours) / _volume(listed)
    if not SCALE_MIN <= ratio <= SCALE_MAX:
        return None, (f"the volume ratio {ratio:.2f} is outside {SCALE_MIN} to {SCALE_MAX}, "
                      "too far to scale a weight by")
    return ratio, ""


def mass_from_match(verdict: MatchVerdict, specs: ProductSpecs, dimensions_m=None,
                    photo_check=None, identified=True, pack_count=1):
    """The mass estimate for one page, or None if the page supports none.

    photo_check  the photo check's answer for this page ("same", "sibling",
                 ...) or None if it was not run. "same" switches scaling off.
    identified   False when no brand could be read off the object. A near
                 match is then only a look-alike of the same kind: a photo
                 check's "same" is not taken as confirmation, & the std is
                 never below NEAR_NO_DIMS_REL_STD.
    pack_count   how many units the listing is for (extract.pack_count): 1, a
                 stated count (item & shipping weights are divided by it; a
                 net weight is per unit already), or None when the listing is
                 for several units but does not say how many: no mass.

    Returns a ParamEstimate (mean & std in kg, source, reference, note). The
    reference is the page URL alone; `note` holds a plain-language remark
    whenever the number is anything other than a straight item weight, so a
    reader of the saved file can see what was done to it.
    """
    if verdict.level not in ("exact", "near"):
        return None
    if pack_count is None:
        return None
    weight = specs.item_weight or specs.net_weight or specs.shipping_weight
    if weight is None or weight.value <= 0:
        return None
    net_only = specs.item_weight is None and specs.net_weight is not None

    mean, notes = weight.value, []
    # Relative-std contributions, combined at the end as independent errors
    # (root of the sum of squares), the usual rule for unrelated uncertainties.
    rel_stds = []

    if net_only:
        # Net weight only: the contents. Add the packaging (see the constants).
        mean = weight.value * (1 + PACKAGING_ALLOWANCE)
        rel_stds.append(PACKAGING_REL_STD)
        notes.append(f"page gives only the net weight of the contents, {weight.value:.3g} kg; "
                     f"{PACKAGING_ALLOWANCE:.0%} added for the packaging, which is a guess "
                     "(12 to 24% on three weighed foods), so the std is wide")
        exact_std = EXACT_REL_STD
    elif specs.item_weight is None:
        # Shipping weight only: an upper bound (see the constants above).
        mean = weight.value * SHIPPING_ITEM_FRACTION
        rel_stds.append(SHIPPING_REL_STD_OF_PARCEL / SHIPPING_ITEM_FRACTION)
        notes.append(f"page lists only a shipping weight of {weight.value:.3g} kg, which is an "
                     f"upper bound; item assumed to be {SHIPPING_ITEM_FRACTION:.0%} of it")
        exact_std = None
    elif UNLABELLED_NOTE in weight.note:
        exact_std = EXACT_UNLABELLED_REL_STD
        notes.append("page says only 'weight', taken as the item weight")
    else:
        exact_std = EXACT_REL_STD

    if verdict.level == "exact":
        source = "exact_match"
        if exact_std is not None:
            rel_stds.append(exact_std)
    else:
        source = "near_match"
        comparable = bool(dimensions_m and specs.dimensions_m)
        if photo_check == "same" and identified:
            # The photo check confirmed the product, so its weight is not
            # scaled. The tighter near std only if the sizes also agree.
            sizes_agree = (verdict.dimension_error is not None
                           and verdict.dimension_error <= DIM_CLOSE_TOL)
            rel_stds.append(NEAR_REL_STD if sizes_agree else NEAR_NO_DIMS_REL_STD)
            notes.append("the photo check confirmed this product, so the page's weight is "
                         "used as listed, not scaled"
                         + ("" if sizes_agree or not comparable else
                            "; the page's listed size does not fit ours, so the std is wide"))
        elif comparable:
            ratio, problem = scale_factor(dimensions_m, specs.dimensions_m)
            if problem:
                rel_stds.append(NEAR_NO_DIMS_REL_STD)
                notes.append(f"similar product; weight used unscaled because {problem}")
            else:
                mean *= ratio
                rel_stds.append(math.hypot(NEAR_REL_STD, SCALE_STD_SHARE * abs(ratio - 1)))
                notes.append(f"similar product; its weight scaled by the volume ratio "
                             f"{ratio:.2f} (ours / theirs)")
        else:
            rel_stds.append(NEAR_NO_DIMS_REL_STD)
            notes.append("similar product; sizes could not be compared, weight used unscaled")
        if not identified and rel_stds[-1] < NEAR_NO_DIMS_REL_STD:
            rel_stds[-1] = NEAR_NO_DIMS_REL_STD
            notes.append("no brand could be read off the object, so this is a look-alike "
                         "of the same kind, not a known sibling: wide std")

    if pack_count > 1 and not net_only:
        mean /= pack_count
        rel_stds.append(PACK_REL_STD)
        notes.append(f"the listing is for {pack_count} units, so its weight was divided by "
                     f"{pack_count}")

    std = mean * math.sqrt(sum(r * r for r in rel_stds))

    # The page listed several item weights (sizes, or with & without a battery)
    # & the extractor could not tell which is ours: it used their midpoint &
    # recorded half their range. Add that as one more independent error, so
    # every listed weight ends up within one std of the mean. It is scaled
    # like the mean was (a near match's volume ratio applies to it too).
    spread = specs.item_weight_spread
    if specs.item_weight is not None and spread:
        scaled_spread = spread * (mean / weight.value)  # scaled & divided like the mean
        std = math.hypot(std, scaled_spread)
        notes.append(f"page lists several item weights; midpoint used & std widened by "
                     f"{scaled_spread:.3g} kg to cover them")
    std = max(std, MIN_MASS_STD_KG)
    return ParamEstimate(mean=mean, std=std, units="kg", source=source, reference=specs.url,
                         note="; ".join(notes) if notes else None)


def to_estimate(object_id: str, verdict: MatchVerdict, specs: ProductSpecs,
                dimensions_m=None, label: str = "") -> ObjectEstimate:
    """Build the shared-format record for one object from one candidate page.

    object_id     the object's id (ObjectQuery.id)
    verdict       step B4's output for this page
    specs         step B5's output for this page
    dimensions_m  OUR measured size (x, y, z) in meters, if known. Stored on
                  the record & used to scale a near match's weight.
    label         free-text description for humans

    The result always validates against the shared format. `params` holds
    "mass" when the page supports an estimate & is EMPTY otherwise (verdict
    "none", or no weight on the page): an empty `params` is the signal for the
    caller to fall back to the learned estimator (B7). Check with
    `"mass" in estimate.params`.
    """
    mass = mass_from_match(verdict, specs, dimensions_m)
    return ObjectEstimate(id=object_id, label=label, dimensions_m=dimensions_m,
                          params={"mass": mass} if mass is not None else {})
