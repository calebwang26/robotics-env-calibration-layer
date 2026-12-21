"""Step B6, search half: turn a match verdict & page specs into a mass estimate.

The match checker (B4) says how a product page relates to our object; the spec
extractor (B5) says what the page lists. This file combines the two into the
project's shared record, an `ObjectEstimate` (see estimates/README.md): mass as
"best guess +- one standard deviation", with where it came from. The weight a
page lists is taken as the MEDIAN of a lognormal (as likely too low as too
high), so the stored mean is a little above it: see fuse.py.

    verdict   what the page gave        result
    -------   ----------------------    -----------------------------------------
    exact     item weight               mass = that weight, tight std, "exact_match"
    exact     shipping weight only      mass below that weight, wide std, noted
    near      item weight               mass scaled to our size if the sizes can be
                                        trusted (see "Scaling" below), wider std,
                                        "near_match"; NOT scaled when the photo check
                                        confirmed the product
    near      shipping weight only      both adjustments, widest std
    any       net weight only           contents + the typical shell for that KIND of
              (a packaged consumable)   package (physest/containers/allowance.py), std
                                        widened by that line's measured scatter
    any       a listing for N units     the weight divided by N if N is stated outright,
                                        no mass if it is not
    none      anything                  no mass: the caller uses the learned estimator
    any       no weight on the page     no mass
    any       several item weights,     midpoint of them, std widened by half
              can't tell which is ours  their range (see extract.choose_item_weight)

Only mass is written here by default. Friction & center of mass come from the
material tables & defaults in the other half of B6 (pipeline.py); `to_estimate`
adds a friction only when it is handed a recognised support surface.

EVERY STD BELOW IS A FIRST GUESS, except the packaging allowance's, which is
the scatter measured on weighed packaging. None of the others has been
measured against data yet. The
plan is to calibrate them in the evaluation step (B9): collect (estimate, true
mass) pairs per row of the table above & set each std to the spread actually
observed. Until then, treat them as "the right order of magnitude".
"""

import math
import re

from estimates.format import ObjectEstimate, ParamEstimate
from physest.containers import allowance as shell_allowance
from physest.containers.package_types import package_type
from physest.search import units
from physest.search.extract import UNLABELLED_NOTE
from physest.search.fuse import mean_and_std
from physest.search.match import DIM_CLOSE_TOL
from physest.search.types import MatchVerdict, ProductSpecs

# All stds are RELATIVE: a fraction of the estimated mass. An error in a listed
# weight scales with the weight (rounding to 2 digits, a missing lid), so a
# fixed number of grams would be too loose for a mug & too tight for a chair.

# Exact match, page states an item weight. What is still uncertain, besides the
# rounding of the printed number (`rounding_error`): the stated weight may or may not include a lid,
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
# weight exactly one std above the middle: about 84% of the probability sits
# below the bound, & masses down to 55% of the parcel weight are within 2 std.
SHIPPING_ITEM_FRACTION = 0.85
SHIPPING_REL_STD_OF_PARCEL = 0.15

# ---- Net weight: the contents of a packaged consumable -------------------------
# A food or cleaner's page states the NET weight: what is inside. The object
# on the table is contents + can, box or bottle. How much the shell adds
# depends on the kind of package far more than on anything else: a glass jar
# weighs about 68% of its contents, a plastic bottle about 4%. So:
#
#     mass = net weight + shell_mass(kind of package, net weight)
#
# where `shell_mass` is tracker item B26's line for that kind, fitted on
# weighed packaging from Open Food Facts (physest/containers/allowance.py).
# Its std is that line's own measured scatter, in kg, & is combined with the
# other errors below. Nothing about the allowance is set in this file.
#
# The kind of package is read by `package_kind` below from the describer's
# words & the page's title. When neither names one, B26's "unknown" line is
# used: fitted on every kind together, so its shell is small (about 6% of the
# contents) & its scatter is a factor of 3.3 either way.
#
# (Until B27 this was a flat +18% with a 15% std, which was far too little for
# glass & too much for film.)

# Label text such as "NET WT 12 OZ" is not a description of the packaging,
# but B26's word lists count "net" as a kind of bag (a net of oranges).
_NET_LABEL_RE = re.compile(r"\bnet\s*(wt|weight|contents?)\b", re.IGNORECASE)


def _kind(text, material=""):
    """B26's kind of package for one piece of free text, or None if it names
    none. `material` only says what the named shape is made of (a "bottle" of
    "plastic"); shape words inside it are not read. B26 answers "other" both
    for "nothing recognised" & for an odd pairing (a metal bottle); either way
    we do not know the kind."""
    text = _NET_LABEL_RE.sub(" ", text or "")
    # Cut into parts the way package_types.package_type_from_text does.
    pieces = [p for p in re.split(r",|;|\bwith\b|\band\b|&|\+", text) if p.strip()]
    kind = package_type([(piece, material) for piece in pieces])
    return None if kind == "other" else kind


def package_kind(description=None, page_title=""):
    """(kind of package, where it was read from), or (None, "") if not known.

    The kind is one of B26's names ("glass_jar", "food_can", ...; see
    physest/containers/package_types.py, whose frozen word lists do the
    reading). Sources, first one that names a kind wins:

      1. the describer's category with its main material ("pasta sauce jar" +
         "glass"): it looked at the object itself;
      2. the describer's features ("tall plastic squeeze bottle");
      3. the page's title ("... 12 oz Can"): last, because a near match's
         page may sell the same contents in another package.

    The page's body text is NOT read: running text is full of "can", "box" &
    "case" used in other senses.
    """
    if description is not None:
        material = description.materials[0] if description.materials else ""
        kind = _kind(description.category, material)
        if kind:
            return kind, f"the photo description's '{description.category}'"
        for feature in description.features:
            kind = _kind(feature)
            if kind:
                return kind, f"the photo description's '{feature}'"
    kind = _kind(page_title)
    if kind:
        return kind, "the page's title"
    return None, ""


# ---- A listing for several units ---------------------------------------------------
# "Pack of 12" markers: the listed weight is for 12. It is divided by the
# count, & because the pack's own box & the rounding of a small per-unit
# number are unknown, this much relative std is added.
PACK_REL_STD = 0.15

# No std is ever smaller than this. Listings round to 1 g at best, & a 5%
# std on a 20 g object would claim 1 g precision that no page supports.
MIN_MASS_STD_KG = 0.005


# ---- The rounding of a printed weight ----------------------------------------------
# "0.1 lb" is printed for anything from 0.05 to 0.15 lb (23 to 68 g). Half a
# step of the last printed digit is therefore one more independent error. It is
# negligible for "1.90 lb" & dominates for "0.1 lb" or "1 lb".
_LAST_WEIGHT_RE = re.compile(
    r"(\d+/\d+|\d[\d,]*(?:\.\d+)?|\.\d+)\s*-?\s*([a-z]+)\.?\s*$")
_BARE_NUMBER_RE = re.compile(r"(?<![\w.,/])\d+(?:[.,]\d+)?(?![\w/])")


def _last_digit(number):
    """The size of one step of a printed number's last digit: 0.1 for "1.9",
    1 for "150", 0.25 for "3/4"."""
    if "/" in number:
        return 1 / float(number.split("/")[1])
    # "1.9", or a decimal comma as units.py reads it: "2,5", "0,250", "1250,375".
    decimals = re.search(r"\.(\d+)$|^(?:0|\d{4,}),(\d+)$|^\d+,(\d{1,2})$", number)
    return 10.0 ** -len(next(filter(None, decimals.groups()))) if decimals else 1.0


def rounding_error(weight):
    """Half the last printed digit of a page's weight, in kg.

    weight  a SpecValue: its value in kg & the quote it was read from

    When the quote prints one weight twice ("0.1 lb (45 g)") the finer print
    counts. 0.0 when the number can't be found again in the quote.
    """
    text = units.normalize(weight.quote)
    halves = []
    for start, end, kg, _ in units.scan(text, "weight"):
        last = _LAST_WEIGHT_RE.search(text[start:end])
        if last:
            half = units.convert(_last_digit(last.group(1)), last.group(2), "weight") / 2
            if abs(kg - weight.value) <= half * 1.001:
                halves.append(half)
    if not halves:  # "Weight (g): 136": the unit is not next to the number
        for number in _BARE_NUMBER_RE.findall(text):
            value = float(number.replace(",", "."))
            halves += [_last_digit(number) * factor / 2
                       for factor in units.WEIGHT_TO_KG.values()
                       if math.isclose(value * factor, weight.value, rel_tol=1e-6)]
    return min(halves, default=0.0)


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
                    photo_check=None, identified=True, pack_count=1, package_type=None,
                    package_from=""):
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
    package_type the kind of package (`package_kind`), used only when the page
                 gives a net weight alone; None means not known, & the
                 allowance's "unknown" line is used.
    package_from where that kind was read from, for the note.

    Returns a ParamEstimate (mean & std in kg, source, reference, note), whose
    MEDIAN is the weight worked out from the page (fuse.mean_and_std). The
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

    median, notes = weight.value, []
    # Relative-std contributions, combined at the end as independent errors
    # (root of the sum of squares), the usual rule for unrelated uncertainties.
    rel_stds = []

    if net_only:
        # Net weight only: the contents. Add the typical shell for this kind
        # of package, with that line's own scatter (see the comment above).
        shell, shell_std, how = shell_allowance.shell_mass(
            package_type or shell_allowance.UNKNOWN, weight.value)
        median = weight.value + shell
        rel_stds.append(shell_std / median)
        known = (f"kind of package read from {package_from}" if package_type and package_from
                 else "kind of package given" if package_type
                 else "kind of package not recognised, so the all-packages line is used")
        notes.append(f"page gives only the net weight of the contents, {weight.value:.3g} kg; "
                     f"{shell * 1000:.3g} +- {shell_std * 1000:.3g} g added for the packaging "
                     f"({known}; {how})")
        exact_std = EXACT_REL_STD
    elif specs.item_weight is None:
        # Shipping weight only: an upper bound (see the constants above).
        median = weight.value * SHIPPING_ITEM_FRACTION
        rel_stds.append(SHIPPING_REL_STD_OF_PARCEL / SHIPPING_ITEM_FRACTION)
        notes.append(f"page lists only a shipping weight of {weight.value:.3g} kg, which is an "
                     f"upper bound; item assumed to be {SHIPPING_ITEM_FRACTION:.0%} of it")
        exact_std = None
    elif UNLABELLED_NOTE in weight.note:
        exact_std = EXACT_UNLABELLED_REL_STD
        notes.append("page says only 'weight', taken as the item weight")
    else:
        exact_std = EXACT_REL_STD

    # The rounding of the printed number. For a midpoint of several weights,
    # the coarsest of them.
    printed = (specs.item_weight_options if specs.item_weight and specs.item_weight_spread
               else (weight,))
    rounding = max((rounding_error(w) for w in printed), default=0.0)
    rel_stds.append(rounding / (median if net_only else weight.value))
    if rel_stds[-1] > EXACT_REL_STD:
        notes.append(f"the page's weight is rounded: +- {rounding * 1000:.3g} g from the last "
                     "printed digit is in the std")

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
                median *= ratio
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
        median /= pack_count
        rel_stds.append(PACK_REL_STD)
        notes.append(f"the listing is for {pack_count} units, so its weight was divided by "
                     f"{pack_count}")

    std = median * math.sqrt(sum(r * r for r in rel_stds))

    # The page listed several item weights (sizes, or with & without a battery)
    # & the extractor could not tell which is ours: it used their midpoint &
    # recorded half their range. Add that as one more independent error, so
    # every listed weight ends up within one std of the middle. It is scaled
    # like the middle was (a near match's volume ratio applies to it too).
    spread = specs.item_weight_spread
    if specs.item_weight is not None and spread:
        scaled_spread = spread * (median / weight.value)  # scaled & divided like the median
        std = math.hypot(std, scaled_spread)
        notes.append(f"page lists several item weights; midpoint used & std widened by "
                     f"{scaled_spread:.3g} kg to cover them")
    std = max(std, MIN_MASS_STD_KG)
    mean, std = mean_and_std(median, std)
    return ParamEstimate(mean=mean, std=std, units="kg", source=source, reference=specs.url,
                         note="; ".join(notes) if notes else None)


def to_estimate(object_id: str, verdict: MatchVerdict, specs: ProductSpecs,
                dimensions_m=None, label: str = "", package_type=None,
                surface=None) -> ObjectEstimate:
    """Build the shared-format record for one object from one candidate page.

    object_id     the object's id (ObjectQuery.id)
    verdict       step B4's output for this page
    specs         step B5's output for this page
    dimensions_m  OUR measured size (x, y, z) in meters, if known. Stored on
                  the record & used to scale a near match's weight.
    label         free-text description for humans
    package_type  the kind of package, if known (see `package_kind`); only
                  matters when the page gives a net weight alone
    surface       optional: what the object rests on, a `SurfaceEstimate`
                  from `physest.surface.identify_surface`. When given, the
                  record also gets "friction": the page's first material
                  against that surface (`friction_with_surface`), &
                  "friction_static" if the table publishes one. When not
                  given (the default) nothing is added & nothing is called.

    The result always validates against the shared format. `params` holds
    "mass" when the page supports an estimate & has no "mass" otherwise
    (verdict "none", or no weight on the page): that is the signal for the
    caller to fall back to the learned estimator (B7). Check with
    `"mass" in estimate.params`.
    """
    mass = mass_from_match(verdict, specs, dimensions_m, package_type=package_type)
    params = {"mass": mass} if mass is not None else {}
    if surface is not None:
        # Imported here so that the default path never loads the surface code.
        from physest.surface.friction import friction_with_surface, static_with_surface
        material = specs.materials[0] if specs.materials else None
        params["friction"] = friction_with_surface(material, surface)
        static = static_with_surface(material, surface)
        if static is not None:
            params["friction_static"] = static
    return ObjectEstimate(id=object_id, label=label, dimensions_m=dimensions_m, params=params)
