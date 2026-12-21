"""Step B4, the match checker: is this product page our object?

Search (step B3) returns candidate pages. Before any spec from a page is
trusted, this step decides how the page relates to the object we scanned:

    "exact"  the same product           -> its listed weight is our weight
    "near"   a similar product          -> its weight is a useful reference
    "none"   not usefully related       -> ignore the page

The decision uses deterministic evidence only (no model call), gathered first
& combined second, so every verdict can be explained line by line:

    dimensions   our measured size vs the page's listed size. The strongest
                 check: three independent numbers have to line up.
    model text   a model number printed on the object, found on the page
    brand        the brand seen on the object, found on the page
    category     the kind of thing ("office chair"), found on the page
    image        OPTIONAL photo-similarity score supplied by the caller. No
                 image model is wired in yet; the argument is the hook.

Thresholds are named constants below, each with the reasoning behind it. They
are first guesses, to be tuned once there is a labelled set of matches.
"""

import re
from urllib.parse import urlparse

from physest.search.types import (Candidate, MatchVerdict, ObjectDescription,
                                  ObjectQuery, ProductSpecs)

# ---- thresholds -------------------------------------------------------------------
# Dimension error is relative: |listed - ours| / ours, worst of the three sides.
#
# "Agree" means "could be the same object". Two honest sources of mismatch
# remain even then: listings round (to 0.5 in, or to 1 cm: up to 5% on a 10 cm
# side), & a size measured from a 3D scan is off by a few millimeters. 5% is
# about the sum of the two for a hand-sized object.
DIM_AGREE_TOL = 0.05
# "Close" means "same kind of product, similar size": the next size up of the
# same bottle, or a competitor's version. At 20% per side the volume (& so
# roughly the mass) can differ by up to 1.7x, which is about the limit of a
# reference point being useful; beyond it the page describes a different-sized
# thing.
DIM_CLOSE_TOL = 0.20
# Beyond "close" but within this, a page that names the same brand AND the
# same kind of product is still a near match: makers sell one design in several
# sizes (a 1.0 & a 1.5 quart bottle), & the estimate builder scales a near
# match's weight by the volume ratio. Without the brand it stays "none": a
# different maker's bigger bottle says little about ours. 50% is a first guess.
DIM_SIBLING_TOL = 0.50
# A difference this small in absolute terms never counts against a side. Without
# it thin objects fail unfairly: 2 mm on a 1 cm-thick phone is "20% off" but is
# just scan & rounding noise. 3 mm is roughly the scan accuracy we expect.
DIM_ABS_SLACK_M = 0.003

# Printed text counts as a model number only if it is at least this long &
# contains a digit ("KSM150", "TG-6"). Shorter or all-letter text ("PRO",
# "MAX") is on thousands of unrelated pages, so finding it proves nothing.
MODEL_TEXT_MIN_CHARS = 4
# A product NAME without a digit ("Huntsman", "Butterfly XT") is weaker than a
# model number: such words turn up in body text of unrelated pages. It counts
# only when the whole name appears, word for word, in the page TITLE, & only
# if what is left after removing the brand has at least this many letters
# (so a bare brand, or "Pro", is not a name).
PRODUCT_NAME_MIN_LETTERS = 4

# Words that say what a thing is made of or where. They are printed on thousands
# of unrelated products ("TITANIUM", "Stainless Steel", "Made in China"), so
# they never count as a product name or model text.
GENERIC_WORDS = frozenset("""
    titanium stainless steel steels inox iron cast aluminium aluminum copper brass bronze chrome
    zinc tin metal alloy carbon plastic plastics nylon silicone rubber polypropylene polyethylene
    polystyrene acrylic melamine abs pvc glass ceramic ceramics porcelain stoneware earthenware
    enamel wood wooden bamboo oak pine leather cotton polyester wool
    made in of by the product imported designed assembled origin country
    china prc taiwan japan korea india vietnam thailand indonesia malaysia pakistan turkey
    germany france italy spain portugal poland sweden denmark finland england britain uk eu
    europe usa america canada mexico brazil
    """.split())

# The photo check (verify.py): a model looks at our photo(s) next to one
# candidate's title, variant & stated size, & answers with one of these.
#   same       visible evidence says it is this model & variant
#   sibling    same product line, but another size, revision or variant
#   different  not the same product at all
#   unclear    the photo cannot tell this model from its siblings
# The model only answers; `check_match` below decides what the answer does.
PHOTO_CHECKS = ("same", "sibling", "different", "unclear")

# Image-similarity hook (0 to 1, higher = more alike). PLACEHOLDER values: no
# image model has been chosen, & these numbers mean nothing until one is, at
# which point they must be set from that model's score distribution.
IMAGE_SAME_MIN = 0.90       # at or above: counts as identity evidence, like a brand match
IMAGE_DIFFERENT_MAX = 0.50  # at or below: counts against an "exact" verdict

# Scores are a ranking aid for choosing among several candidates, NOT
# probabilities: nothing has been calibrated.
_SCORE = {"exact": 0.85, "near": 0.50, "none": 0.10}
_SCORE_BONUS = 0.10  # exact with both model & brand; near with a strong signal


# ---- evidence ---------------------------------------------------------------------
# ---- quantities in product names ------------------------------------------------
# A number & a unit: "40 oz", "1.5 qt", "NET WT 12 OZ (340g)". The look-behind
# keeps "10 3/4 OZ" from being read as "4 oz".
_QUANTITY = re.compile(
    r"(?<![\d/.,])(\d+(?:\.\d+)?)\s*(fl\.?\s*oz|oz|ml|litres?|liters?|l|qt|quarts?|gal|"
    r"gallons?|inch(?:es)?|in|cm|mm|lbs?|kg|g|gb|tb|\")(?![a-z])", re.IGNORECASE)
_UNIT_NAMES = {"litre": "l", "litres": "l", "liter": "l", "liters": "l", "quart": "qt",
               "quarts": "qt", "gallon": "gal", "gallons": "gal", "inch": "in",
               "inches": "in", '"': "in", "lbs": "lb", "floz": "fl oz", "fl.oz": "fl oz"}
# For comparing "12 oz" on the pack with "340 g" on the page: (kind, SI factor).
_UNIT_SI = {"oz": ("mass", 28.3495), "lb": ("mass", 453.592), "g": ("mass", 1.0),
            "kg": ("mass", 1000.0), "fl oz": ("volume", 29.5735), "ml": ("volume", 1.0),
            "l": ("volume", 1000.0), "qt": ("volume", 946.353), "gal": ("volume", 3785.41)}
# Two stated sizes are the same if within this fraction (12 oz is 340.2 g;
# labels print 340 g).
STATED_SIZE_TOL = 0.03


def quantity_pairs(text):
    """The quantities named in a text as (number, unit) pairs, unit normalised."""
    out = []
    for number, unit in _QUANTITY.findall(text or ""):
        unit = "".join(unit.lower().split())
        unit = _UNIT_NAMES.get(unit, unit)
        out.append((float(number), unit))
    return out


def quantities(text):
    """The quantities named in a text, as a set like {"40 oz", "1.5 qt"}."""
    return {f"{number:g} {unit}" for number, unit in quantity_pairs(text)}


def stated_size_match(ours_text, page_text):
    """A size or amount stated on our object that the page states too, or "".

    Only weights & volumes count ("12 oz" on the pack & "340 g" on the page
    are the same statement). Returns the matching pair as text."""
    ours = [(n, u) for n, u in quantity_pairs(ours_text) if u in _UNIT_SI]
    theirs = [(n, u) for n, u in quantity_pairs(page_text) if u in _UNIT_SI]
    for n1, u1 in ours:
        kind1, f1 = _UNIT_SI[u1]
        for n2, u2 in theirs:
            kind2, f2 = _UNIT_SI[u2]
            a, b = n1 * f1, n2 * f2
            if kind1 == kind2 and a > 0 and abs(a - b) <= STATED_SIZE_TOL * a:
                return f"{n1:g} {u1} on the object, {n2:g} {u2} on the page"
    return ""


def stated_size_conflict(ours_text, page_text):
    """Both state a weight (or both a volume) & no pair agrees: the text
    saying so, else "". "12 oz" against "340 g" is agreement, not conflict."""
    if stated_size_match(ours_text, page_text):
        return ""
    ours = [(n, u) for n, u in quantity_pairs(ours_text) if u in _UNIT_SI]
    theirs = [(n, u) for n, u in quantity_pairs(page_text) if u in _UNIT_SI]
    for n1, u1 in ours:
        for n2, u2 in theirs:
            if _UNIT_SI[u1][0] == _UNIT_SI[u2][0]:
                return f"{n1:g} {u1} on the object, {n2:g} {u2} on the page"
    return ""


def name_word_in_title(model_text, brand, title):
    """True if at least one word of the product name printed on the object
    (letters only, 4 or more, not the brand, not a unit) is in the page title."""
    brand_words = set(_words(brand or ""))
    title_words = set(_words(title or ""))
    return any(w.isalpha() and len(w) >= 4 and w not in brand_words and w not in _NAME_STOP
               and w not in GENERIC_WORDS
               and w in title_words for w in _words(model_text or ""))


_NAME_STOP = {"net", "wt", "weight", "oz", "lb", "lbs", "fl", "ml", "the", "and", "with",
              "for", "new", "made", "usa"}


def name_words_in_title(model_text, brand, title):
    """True if the product name printed on the object is in the page title:
    at least two of its words (letters only, 3 or more, brand & unit words
    left out), & at least two thirds of them. Conservative on purpose."""
    brand_words = set(_words(brand or ""))
    words = [w for w in dict.fromkeys(_words(model_text or ""))
             if w.isalpha() and len(w) >= 3 and w not in brand_words and w not in _NAME_STOP
             and w not in GENERIC_WORDS]
    if len(words) < 2:
        return False
    title_words = set(_words(title or ""))
    hits = sum(w in title_words for w in words)
    return hits >= 2 and hits * 3 >= len(words) * 2


def dimension_error(ours, listed):
    """Relative size mismatch between two (x, y, z) sizes in meters.

    Both triples are sorted first, so axis order doesn't matter: our scan might
    call the long side "x" while the listing gives height first. Returns the
    worst side's |listed - ours| / ours: 0.0 is a perfect match, 0.10 means one
    side is 10% off. This is the number stored in MatchVerdict.dimension_error.
    """
    return max(abs(b - a) / a for a, b in zip(sorted(ours), sorted(listed)))


def _dimension_level(ours, listed):
    """'agree', 'close' or 'disagree', applying the absolute slack per side."""
    worst = 0.0
    for a, b in zip(sorted(ours), sorted(listed)):
        diff = abs(b - a)
        if diff > DIM_ABS_SLACK_M:
            worst = max(worst, diff / a)
    if worst <= DIM_AGREE_TOL:
        return "agree"
    return "close" if worst <= DIM_CLOSE_TOL else "disagree"


def _squash(text):
    """Lowercase & drop everything but letters & digits, so "TG-6", "tg 6" &
    "TG6" all compare equal."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _words(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _candidate_text(candidate):
    # The URL is included because its last part often spells out the brand &
    # model ("/products/acme-tg-6-bottle"), which helps when the page text
    # was never fetched & only the title & snippet are available.
    return " ".join([candidate.title, candidate.snippet, candidate.page_text, candidate.url])


_YEAR = re.compile(r"(?:19|20)\d\d")
# Prefixes of standards & material grades: "ISO9001" is not a product.
_STANDARD = re.compile(r"(?:iso|en|din|ansi|astm|bs|aisi|sae|sus)\d")


def _joined(text):
    """A pattern for `text` that ignores spaces & punctuation, like _squash, but
    never splits a number or starts or ends inside a longer one: "KT-200" is
    in "the kt 200 kettle", not in "KT-2000"; "3062" is not in "$30.62"."""
    parts = re.findall(r"[a-z]|\d+", text.lower())
    return r"(?<!\d)" + r"[^a-z0-9]*".join(parts) + r"(?!\d)"


def _model_token_found(token, words, text):
    """True if one word of the printed text is by itself a model number that is
    on the page. Two forms count:
      letters then 3+ digits   "KT-200": the same token, a suffix allowed
      4+ digits, not a year    "3062": inside a letter-led code ("FG3062PRPERI"),
                               or alone. Alone, 4 digits are too common on long
                               pages, so another word of the printed text
                               (`words`) must be there too.
    """
    if re.fullmatch(r"[a-z]+\d[a-z0-9]*", token):
        return (sum(c.isdigit() for c in token) >= 3 and not _STANDARD.match(token)
                and bool(re.search(r"(?<![a-z0-9])" + _joined(token), text)))
    if not re.fullmatch(r"\d{4,9}|\d{12,14}", token) or _YEAR.fullmatch(token):
        return False  # 10 & 11 digits are phone numbers
    if re.search(rf"(?<![a-z0-9])[a-z]{{1,6}}-?{token}(?!\d)", text):
        return True
    alone = re.search(rf"(?<![\w$\u00a3\u20ac.,]){token}(?!\w|[.,]\d)", text)
    on_page = set(_words(text))
    return bool(alone) and (len(token) >= 5 or any(w in on_page or w + "s" in on_page for w in words))


def model_text_found(model_text, text):
    """True / False if the object's model number is / isn't in the page text;
    None if there is no usable model number (see MODEL_TEXT_MIN_CHARS).

    The printed text counts as a whole ("KT-200" as "kt 200"), or by one word
    of it that is a model number itself ("Ice Guard Pitcher 3062" on a page
    for "FG3062PRPERI"). A size stamped on a tool ("1/4 x 4") counts only as a
    whole. Text of only material & origin words, with at most a grade or a year
    ("18/10 Stainless Steel", "Made in China 2019"), gives None.
    """
    squashed = _squash(model_text)
    if len(squashed) < MODEL_TEXT_MIN_CHARS or not any(c.isdigit() for c in squashed):
        return None
    core = re.sub(r"\d+\s*/\s*\d+", " ", _QUANTITY.sub(" ", model_text)).lower()
    all_words = re.findall(r"[a-z]+", core)
    words = [w for w in all_words if w not in GENERIC_WORDS]
    if all_words and not words and all(len(n) < 4 or _YEAR.fullmatch(n)
                                       for n in re.findall(r"\d+", core)):
        return None
    text = (text or "").lower()
    if re.search(_joined(model_text), text):
        return True
    names = [w for w in words if len(w) >= 4]
    return any(_model_token_found(_squash(token), names, text)
               for token in re.split(r"[\s,;/()|]+", core) if token)


def product_name_found(model_text, brand, title):
    """True if the object's product name is, word for word, in the page title.

    For names with no digit, which `model_text_found` refuses. The brand's
    own words are removed first ("Victorinox Huntsman" -> "huntsman"), & the
    rest must have at least PRODUCT_NAME_MIN_LETTERS letters. Returns None,
    never False, when it does not apply or is not found: a missing name is
    not evidence against a page (shops retitle products freely).
    """
    brand_words = set(_words(brand))
    name = [w for w in _words(model_text) if w not in brand_words]
    if not name or any(c.isdigit() for w in name for c in w):
        return None
    # Material & origin words don't count towards the letters needed, so
    # "TITANIUM" or "Made in China" alone is no name.
    if sum(len(w) for w in name if w not in GENERIC_WORDS) < PRODUCT_NAME_MIN_LETTERS:
        return None
    return True if f" {' '.join(name)} " in f" {' '.join(_words(title))} " else None


def is_maker_page(brand, url):
    """True if the page is on the brand's own website.

    The test is simple on purpose: the brand, without spaces or punctuation,
    appears in the site's host name ("Klean Kanteen" in www.kleankanteen.com,
    "Stanley" in eu.stanley1913.com). A reseller whose address happens to
    contain the brand would pass too; none has been seen so far.
    """
    wanted = _squash(brand)
    if len(wanted) < 3:
        return False
    host = (urlparse(url).hostname or "").lower()
    return wanted in _squash(host.rsplit(".", 1)[0])


def brand_found(brand, text):
    """True / False if the brand is / isn't named on the page; None if the
    describer saw no brand. All of the brand's words must appear, in order."""
    brand_words = _words(brand)
    if not brand_words:
        return None
    return " ".join(brand_words) in " ".join(_words(text))


def category_found(category, text):
    """True if the page is about the same kind of thing; None if there is no
    category to look for.

    The describer writes categories with adjectives a shop may not use
    ("insulated water bottle" for a page titled "water bottle"), so asking for
    every word misses real matches. The rule: the LAST word, which in English
    names the thing itself ("bottle", "chair"), must be on the page, & so must
    at least half of all the category's words. A plural "s" is allowed. So
    "office chair" matches "office chairs" but not "office desk".

    A category with no word of 3+ letters ("yo-yo") is compared with spaces &
    punctuation removed instead ("yoyo").
    """
    wanted = [w for w in _words(category) if len(w) >= 3]
    if not wanted:
        squashed = _squash(category)
        return squashed in _squash(text) if len(squashed) >= 3 else None
    have = set(_words(text))
    found = [w in have or w + "s" in have or w.rstrip("s") in have for w in wanted]
    return found[-1] and sum(found) * 2 >= len(found)


# ---- the verdict ------------------------------------------------------------------
def check_match(query: ObjectQuery, description: ObjectDescription, candidate: Candidate,
                specs: ProductSpecs, image_similarity: float | None = None,
                photo_check: str | None = None) -> MatchVerdict:
    """Decide whether a candidate page is our object: exact, near or none.

    query             our object: its measured dimensions, if known
    description       what the vision model said it is (brand, model text, category)
    candidate         the page found by search
    specs             what step B5 extracted from that page (its listed dimensions)
    image_similarity  optional 0-to-1 photo similarity from a future image model.
                      Leave as None (the default) & it plays no part.

    What "exact" PROMISES: the page's listed dimensions agree with our measured
    ones on all three sides (within DIM_AGREE_TOL, in any axis order), AND the
    page names the brand or the model number seen on the object (or the image
    hook reports the same product). Size & identity both have to line up.

    What "exact" does NOT promise:
    - That it is the same variant. Colours share a size; so can a steel & an
      aluminium version, which differ in weight.
    - That the page's weight is right, or is an item weight rather than a
      shipping weight. That is step B5's job & is checked there.
    - That the listed dimensions are the product's own. If the page gave
      package dimensions & B5 let them through, agreement here is an accident.
    - Anything when our own dimensions are missing: without a size to compare,
      the best possible verdict is "near", however well the text matches.
    - Any probability. `score` only ranks candidates against each other.

    "near" means the page is a usable reference for a similar product: same
    model in another size, same size from another brand, or same kind of thing
    at a comparable size. "none" means there is no evidence it is related, or
    the size contradicts it with nothing to explain why.

    `photo_check` is the answer of the photo check (verify.check_photo), one
    of PHOTO_CHECKS, or None if it was not run. It can only lower the verdict:
    "sibling" or "unclear" caps an "exact" at "near", "different" gives "none".

    One exception, for pages that list no dimensions at all (grocery pages
    never do, so by the rule above they could never be exact). Such a page is
    "exact" when ALL of these hold: the brand is on the page; the product
    name printed on the object is in the page title (name_words_in_title);
    a size or amount printed on the object ("NET WT 12 OZ") is stated on the
    page too (stated_size_match, title or net weight); & the photo check
    answered "same". Any one missing, & it stays "near".

    Every verdict carries `reasons`: one short line per piece of evidence, then
    the rule that decided the level.
    """
    text = _candidate_text(candidate)
    reasons = []

    # 1. Dimensions.
    dim_err, dim = None, "unknown"
    if query.dimensions_m and specs.dimensions_m:
        dim_err = dimension_error(query.dimensions_m, specs.dimensions_m)
        dim = _dimension_level(query.dimensions_m, specs.dimensions_m)
        ours = " x ".join(f"{d * 100:.1f}" for d in sorted(query.dimensions_m))
        theirs = " x ".join(f"{d * 100:.1f}" for d in sorted(specs.dimensions_m))
        reasons.append(f"dimensions {dim}: ours {ours} cm vs listed {theirs} cm "
                       f"(worst side {dim_err:.0%} off)")
    else:
        missing = "ours" if not query.dimensions_m else "the listing's"
        reasons.append(f"dimensions not compared: {missing} are missing")

    # 2. Text.
    model = model_text_found(description.model_text, text)
    brand = brand_found(description.brand, text)
    category = category_found(description.category, text)
    if model is not None:
        reasons.append(f"model text '{description.model_text}' "
                       f"{'found' if model else 'NOT found'} on the page")
    elif product_name_found(description.model_text, description.brand, candidate.title):
        model = True
        reasons.append(f"product name '{description.model_text}' is in the page title")
    if brand is not None:
        reasons.append(f"brand '{description.brand}' "
                       f"{'found' if brand else 'NOT found'} on the page")
    if category is not None:
        reasons.append(f"category '{description.category}' "
                       f"{'found' if category else 'NOT found'} on the page")

    # 3. Optional image evidence.
    image_same = image_different = False
    if image_similarity is not None:
        image_same = image_similarity >= IMAGE_SAME_MIN
        image_different = image_similarity <= IMAGE_DIFFERENT_MAX
        verdict_word = "same" if image_same else "different" if image_different else "inconclusive"
        reasons.append(f"image similarity {image_similarity:.2f}: {verdict_word}")

    # 4. Combine. `identity` = something says it is this very product;
    #    `same_kind` = something says it is at least this sort of product.
    identity = bool(model) or bool(brand) or image_same
    same_kind = identity or bool(category)

    if dim == "agree":
        if identity and not image_different:
            level, why = "exact", "size agrees on all three sides & the page names this product"
        elif identity:
            level, why = "near", "size & text agree but the photos look different"
        else:
            level, why = "near", "size agrees but nothing on the page identifies this product"
    elif dim == "close":
        if same_kind:
            level, why = "near", "similar size & the same kind of product"
        else:
            level, why = "none", "similar size only; nothing says it is the same kind of product"
    elif dim == "disagree":
        if model:
            level, why = "near", "model number matches but the size does not: likely another size or variant"
        elif brand and category and dim_err <= DIM_SIBLING_TOL:
            level, why = "near", ("same brand & kind of product in another size: likely a "
                                  "sibling in the same range")
        else:
            level, why = "none", "size contradicts the listing & no model number ties them together"
    else:  # no dimensions to compare
        if model or (brand and category) or image_same:
            level, why = "near", "text matches, but with no size check it cannot be called exact"
        elif brand and brand_found(description.brand, candidate.title) and name_word_in_title(
                description.model_text, description.brand, candidate.title):
            # A shop's page need not use our word for the category ("canned
            # meat"); the brand & a word of the printed name in its TITLE do.
            level, why = "near", ("the brand & part of the printed product name are in the "
                                  "page title; no size check, so not exact")
        else:
            level, why = "none", "too little evidence: no size check & no model or brand-plus-category match"

    # 5. The photo check can only lower a verdict, never raise it. "exact"
    # needs it not to contradict: a sibling or an undecided answer leaves a
    # usable reference for a similar product ("near", with its wider
    # uncertainty), & "different" leaves nothing.
    if photo_check is not None:
        if photo_check not in PHOTO_CHECKS:
            raise ValueError(f"unknown photo_check {photo_check!r}; allowed: {PHOTO_CHECKS}")
        reasons.append(f"photo check: {photo_check}")
        if photo_check == "different" and level != "none":
            level, why = "none", "the photo check says this is a different product"
        elif photo_check in ("sibling", "unclear") and level == "exact":
            level = "near"
            why = ("size & text agree, but the photo check says this is a sibling variant"
                   if photo_check == "sibling" else
                   "size & text agree, but the photo cannot tell this model from its siblings")
    # 6. The one way up: a page without dimensions (see the docstring).
    if (level == "near" and not specs.dimensions_m and photo_check == "same" and brand
            and name_words_in_title(description.model_text, description.brand, candidate.title)):
        page_sizes = " ".join([candidate.title,
                               specs.net_weight.quote if specs.net_weight else ""])
        size = stated_size_match(description.model_text, page_sizes)
        if size:
            level = "exact"
            why = ("the page lists no dimensions, but brand, product name & stated size "
                   f"({size}) all match & the photo check says same")
    reasons.append(f"verdict {level}: {why}")

    score = _SCORE[level]
    if level == "exact" and model and brand:
        score += _SCORE_BONUS
    elif level == "near" and (dim == "agree" or model):
        score += _SCORE_BONUS
    return MatchVerdict(level=level, score=round(score, 2), dimension_error=dim_err,
                        reasons=tuple(reasons))
