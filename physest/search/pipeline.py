"""The search layer end to end: photo(s) of an object -> a physics estimate.

This file joins the steps that were built separately (tracker item B13):

    ObjectQuery (photos, measured size)
      -> describe      what is it?                        (describe.py, B2)
      -> search        candidate product pages            (search.py,   B3)
                       + pages showing the same photo, if turned on
                                                       (reverse_image.py, B28)
      -> for each candidate page:
           get its text  search's copy, or our own HTTP fetch (fetch.py)
           extract       weight, size, materials, quoted  (extract.py,  B5)
           check_match   exact / near / none              (match.py,    B4)
      -> photo check   look at the photo again next to the best pages; an
                       "exact" must survive it                (verify.py)
      -> second reading (only if nothing is exact): re-read the photo in the
                       light of the pages found, & search once more if that
                       corrected the name or no page gave a weight (verify.py)
      -> pick the best candidate, the maker's own page first
      -> to_estimate   mass +- std                        (to_estimate.py, B6)
      -> fuse          combine it with the photo estimate (fuse.py,     B34)
                       (no mass found: the photo estimate alone, fallback.py)
      -> fill in what search can't give: friction from the material table,
         the project's wide default for center of mass
    = ObjectEstimate (the shared format in estimates/) + a trace

The trace is as important as the estimate. For every candidate page it
records which text was read, what was extracted (with the quotes), what was
thrown away & why, the match verdict & its reasons; then which page was
chosen & why, anything suspicious (flags), & what the run cost. A number
without that trail can't be checked by a person.

Rules this file enforces:

  * Specs come only from page text. A candidate's `snippet` is written by a
    model during search & is treated as a hint for ordering pages, never as a
    source: it is blanked before extraction & matching.
  * `blocked_domains` applies to search AND to our own fetches.
  * Every model call goes through the shared cache & ledger (llm.py), & every
    page we fetch ourselves is cached too, so a rerun costs nothing & reads
    exactly the same text.

Command line:

    uv run --env-file .env python -m physest.search.pipeline --image mug.jpg \\
        --dims 0.08 0.08 0.10 --block-amazon

prints the trace & writes the estimate to data/estimates/<id>.json.
"""

import argparse
import dataclasses
import json
import math
import os
import statistics
from dataclasses import dataclass, field
from urllib.parse import urlparse

from estimates.format import ObjectEstimate, ParamEstimate, save
from physest import materials
from physest.estimator.estimate import COM_STD_FRACTION
from physest.search import ledger, reverse_image as image_search
from physest.search.cache import DEFAULT_CACHE_DIR, Cache, CacheMiss
from physest.search.describe import DEFAULT_MODEL, DescribeError, describe
from physest.search.extract import UNLABELLED_NOTE, ExtractError, extract_specs_detailed
from physest.search.fetch import FetchError, fetch_page, is_challenge_page
from physest.search.extract import object_counts, pack_count
from physest.search.fallback import C1_MARK, learned_mass
from physest.search.fuse import (add_note, from_log, fuse, log_parts, median_and_spread,
                                 with_median)
from physest.search.match import (DIM_CLOSE_TOL, dimension_error, quantities,
                                  stated_size_conflict)
from physest.search.match import (brand_found, category_found, check_match, is_maker_page,
                                  model_text_found)
from physest.search.search import (AMAZON_DOMAINS, DEFAULT_FETCH_PAGES, DEFAULT_MAX_QUERIES,
                                   is_blocked, normalize_url, search)
from physest.search.to_estimate import mass_from_match, package_kind
from physest.search.types import (Candidate, MatchVerdict, ObjectDescription,
                                  ObjectQuery, ProductSpecs)
from physest.search.verify import (PhotoCheck, Revision, VerifyError, check_photo,
                                   revise_description)

# ---- settings -------------------------------------------------------------------
# How many candidate pages are read (fetched if needed, then one extraction
# call each). Two search queries return up to about 20 results; reading them
# all would cost about 10x the search itself for pages that are mostly
# irrelevant. Candidates are ordered most-promising first (see
# `reading_order`), so the cut drops the least likely ones.
DEFAULT_MAX_CANDIDATES = 6
# A page that cannot be read at all (the site refuses our request & search
# did not fetch it) costs nothing, so it does not use up one of those slots:
# the next candidate is tried instead. This caps the tries, as a multiple of
# the number of pages wanted, so a run of dead links ends.
MAX_TRIES_PER_SLOT = 3

# How many candidates get a photo check (one small model call each, with the
# photo). They are checked best first: if a check lowers the best page's
# verdict the next best is checked, until the best page has been checked or
# this many calls are used. A second reading gets the same number again.
DEFAULT_PHOTO_CHECKS = 3
# After a second reading, how many NEW pages from its one extra search are read.
REVISED_MAX_CANDIDATES = 3
# How many pages of the brand's own website are moved to the front of the
# reading order. Not all of them: a maker's site can fill every slot with
# pages that don't list a weight at all.
MAKER_FIRST_PAGES = 2
# How the photo check ranks pages of the same match level: confirmed first,
# then pages not checked yet, then the ones the check could not settle or
# called a sibling.
_CHECK_RANK = {"same": 3, None: 2, "unclear": 1, "sibling": 0, "different": 0}
# When none of the pages read gives a weight for our object, one more search is run with these words added to the product's name: spec
# sheets & comparison pages answer to them, shop listings often don't.
WEIGHT_QUERY_SUFFIX = "weight specifications"

# Search's page text is capped at about 5,000 tokens (search.MAX_CONTENT_TOKENS),
# which was seen to bite at 12,000 to 15,000 characters (spec tables are full
# of numbers, which take more tokens per character than prose). Text at least
# this long has probably hit that cap, so the spec table may be missing: we then fetch the
# page ourselves & use our copy if it is longer.
SEARCH_TEXT_PROBABLY_CUT_CHARS = 12_000

# ---- density cross-check ----------------------------------------------------------
# "Bounding-box density" = mass / (width x depth x height). An object can't be
# denser than the solid material it is made of, because it can't fill more
# than its whole box. Above the densest named material's upper value times
# this factor, something is wrong: the mass (a shipping weight? another
# variant?), the size, or the material. 1.2 leaves room for rounded
# dimensions (3 sides each 5% small is 16%) without excusing a 2x error.
DENSITY_OVER_FACTOR = 1.2
# At the other end, a real object fills SOME of its box. Below 1% of the
# lightest named material's density it would be thinner-walled than a drinks
# can for its size, so the mass or size MAY be wrong. A first guess: hollow
# objects such as mugs & bottles sit at roughly 5 to 30%. But an open frame is
# mostly air: an aluminium chair of 3.2 kg is at 0.7% & right. So this only
# raises a flag for a person (LIGHT_MARK); the mass keeps its source & std.
MIN_FILL_FRACTION = 0.01
LIGHT_MARK = "unusually light for its size: flagged only"
# Lighter than the air its box holds (1.2 kg/m^3 at room temperature) is no
# chair either (0.28 g for a kettle): that still fails the check.
AIR_DENSITY = 1.2

# The same checks failing means the chosen page's data can't be right for
# this object, however well its text matched. The mass is then kept only as a
# rough guide: it is relabelled a near match & its std is raised to at least
# this fraction of the mean, & the run is flagged.
SANITY_FAIL_REL_STD = 0.50

# When a failed density check BLOCKS the mass (search then gives no mass)
# instead of only downgrading it. Two bounds, either is enough:
#   - denser than solid steel (or than the object's own described material,
#     if that is denser still: brass, lead), with the usual 20% slack. Hardly
#     anything in a home or shop is, so this holds whatever the object is
#     made of, & also when its material is unknown (a set of 12 padlocks
#     came out at 37,000 kg/m^3; a pack of markers taken for one, 24,000);
#   - more than SANITY_BLOCK_FACTOR times the densest material the object
#     was described as. The described material is what the surface looks
#     like; a motor or a battery inside can be a few times denser, so up to
#     this factor the mass is only downgraded (wide std, flagged). 3 is a
#     judgment call, set with one case in view: a cordless drill described
#     as rubber & plastic at 2.8 times solid rubber, where the weight was
#     right & the size table was wrong.
# A mass that is too LIGHT is never blocked: there the measured size is as
# likely to be the wrong number (see MIN_FILL_FRACTION).
SANITY_BLOCK_FACTOR = 3.0
SANITY_BLOCK_DENSITY = 8050.0  # kg/m^3, the top of the range for steel
BLOCK_MARK = "Too dense to be this object: BLOCKED"

# ---- editions of one model --------------------------------------------------------
# One maker often sells a model in several colours or editions, each with its
# own page & a slightly different listed weight. Exact pages on the SAME site
# whose weights differ by more than this are treated as such editions: the
# estimate is their midpoint & half their range goes into the std. The photo
# check is not asked to pick one: tried on a live case, it called the right
# edition a "sibling" & the wrong one "same". A page that an earlier photo
# check already ruled out is no longer exact, so it does not count. 2% is
# above rounding & below any real edition difference seen so far.
EDITION_TOL = 0.02

# Two "exact" pages whose masses differ by more than this fraction disagree:
# one of them is wrong, or they are different variants. The chosen page's
# value is kept (the maker's own page is preferred when choosing), the
# disagreement goes into the mass's note & a flag, & the std is widened so
# the other value lies within one std. "Near" pages that differ by more than
# this are pooled instead: see step 5 of run_pipeline.
EXACT_DISAGREE_TOL = 0.10

# ---- center of mass: the project's default ---------------------------------------
# Search can't tell where an object's weight sits, so it hands on the same
# wide default as the learned estimator (physest/estimator/estimate.py):
# mean 0 (the geometric centre), std = COM_STD_FRACTION (about 14%) of the
# object's size along that axis, which is a flat spread over +- a quarter of
# the size, the range Part A calibrates over. With no measured size there is
# nothing to take 14% of; 2 cm stands in.
COM_STD_M_WITHOUT_SIZE = 0.02
COM_NOTE = ("no evidence: geometric center, with the std of a flat spread over "
            "+- a quarter of the object's {side} ({size:.3f} m), the range Part A calibrates over")
COM_NOTE_WITHOUT_SIZE = ("no evidence & no measured size: geometric center, std "
                         f"{COM_STD_M_WITHOUT_SIZE} m as a stand-in")

_LEVEL_RANK = {"exact": 2, "near": 1, "none": 0}


# ---- the trace ----------------------------------------------------------------------
@dataclass
class CandidateTrace:
    """Everything that happened to one candidate page."""

    url: str
    title: str = ""
    query: str = ""            # the search query that found it
    text_source: str = "none"  # "search fetch", "own fetch" or "none"
    text_note: str = ""        # why that source, & anything odd about it
    text_chars: int = 0
    skipped: str = ""          # if set, the page was not read: this is why
    specs: ProductSpecs | None = None
    dropped: tuple = ()        # values the model gave that failed a check
    verdict: MatchVerdict | None = None
    mass: ParamEstimate | None = None  # the mass this page alone would give
    maker: bool = False        # the page is on the brand's own website
    photo_check: PhotoCheck | None = None  # None: this page was not checked
    round: int = 1             # 1: first search; 2: found after the second reading
    insane: str = ""           # if set, this page's mass failed the data sanity check: why
    units: int = 1             # how many units the listed weight was divided by
    pack: str = ""             # if set, the listing is for several units: what was done


@dataclass
class PipelineTrace:
    """The full record of one run. `format_trace` prints it."""

    query: ObjectQuery
    blocked_domains: tuple = ()
    description: ObjectDescription | None = None
    candidates_found: int = 0          # how many search returned
    # (url, title) of EVERY result search returned, read or not: to see later
    # whether the right page was found at all.
    candidates_all: list = field(default_factory=list)
    revision: Revision | None = None   # the second reading, if one was made
    revised_description: ObjectDescription | None = None  # set if it changed anything
    extra_query: str = ""              # the one extra search that was run, if any
    blocked_mass: ParamEstimate | None = None  # a mass the sanity check refused, if any
    fallback: str = ""         # set when search gave no mass: why, & what the estimator did
    fusion: str = ""           # how search's mass & the photo estimate were combined
    candidates: list = field(default_factory=list)  # CandidateTrace, in reading order
    chosen: int | None = None          # index into `candidates`
    chosen_why: str = ""
    material: str | None = None        # the material-table row used for friction
    notes: list = field(default_factory=list)   # how each non-mass value was set
    flags: list = field(default_factory=list)   # things a person should look at
    errors: list = field(default_factory=list)  # tool or step failures
    cost: dict = field(default_factory=dict)    # ledger totals for this run
    # (url, title) of every page reverse image search gave, including ones the
    # text search found too. None: that step was off.
    reverse_image_pages: list | None = None
    reverse_image_cost: dict = field(default_factory=dict)  # Google's, not in `cost`


# ---- getting a page's text ------------------------------------------------------------
def page_text_for(candidate, fetch, blocked_domains=()):
    """Decide which text of a candidate page the extractor will read.

    Returns (title, text, source, note). `source` is "search fetch" (the copy
    Claude's web-fetch tool returned during search), "own fetch" (our plain
    HTTP request) or "none".

    The rule: use search's copy when it exists & looks complete. When it is
    missing, or long enough to have hit search's cap, fetch the page ourselves
    & use our copy if we got one (& it is the longer of the two). A shop's bot
    check (fetch.is_challenge_page) is not page text, from either source.
    """
    have = candidate.page_text or ""
    if is_challenge_page(have):
        have = ""
    probably_cut = len(have) >= SEARCH_TEXT_PROBABLY_CUT_CHARS
    if have and not probably_cut:
        return candidate.title, have, "search fetch", ""

    if is_blocked(candidate.url, blocked_domains):
        # Search already drops blocked sites; this guards our own request.
        return candidate.title, "", "none", "site is on the blocked list"
    try:
        title, own = fetch(candidate.url)
    except FetchError as e:
        if have:
            return (candidate.title, have, "search fetch",
                    f"probably cut off at {len(have):,} characters; own fetch failed ({e})")
        return candidate.title, "", "none", f"search did not fetch it; own fetch failed ({e})"

    if is_challenge_page(own):
        if have:
            return (candidate.title, have, "search fetch",
                    f"probably cut off at {len(have):,} characters; own fetch got a bot check")
        return candidate.title, "", "none", "the site answered with a bot check, not the page"
    if have and len(own) <= len(have):
        return (candidate.title, have, "search fetch",
                f"probably cut off at {len(have):,} characters, but our own fetch was "
                f"no longer ({len(own):,}): the page likely needs JavaScript")
    if not own.strip():
        return candidate.title, "", "none", "own fetch returned an empty page"
    note = (f"search's copy was probably cut off at {len(have):,} characters" if have
            else "search did not fetch this page")
    return candidate.title or title, own, "own fetch", note


def reading_order(candidates, description):
    """Candidates sorted most-promising first, so a cap drops the weakest.

    First up to MAKER_FIRST_PAGES pages on the brand's own website (the
    authority on its product), then the pages search itself chose to open (the model picked them as the
    likeliest product pages), then by how many of the object's model number,
    brand & category appear in the title, snippet & URL. The snippet is used
    here, & only here: as a hint about which pages are worth reading.
    """
    def hits(c):
        text = " ".join([c.title, c.snippet, c.url])
        return sum(bool(found) for found in (
            model_text_found(description.model_text, text),
            brand_found(description.brand, text),
            category_found(description.category, text)))
    indexed = list(enumerate(candidates))
    indexed.sort(key=lambda ic: (not ic[1].page_text, -hits(ic[1]), ic[0]))
    ordered = [c for _, c in indexed]
    maker = [c for c in ordered if is_maker_page(description.brand, c.url)][:MAKER_FIRST_PAGES]
    return maker + [c for c in ordered if not any(c is m for m in maker)]


def page_keys(url, title):
    """Keys under which two search results count as the same page: the same
    address without its "?..." part, or the same site & the same title (shops
    list one product under several addresses, one per colour or collection)."""
    parts = urlparse(url)
    host = parts.netloc.lower().removeprefix("www.")
    keys = {(host, "path", parts.path.rstrip("/").lower())}
    if title.strip():
        keys.add((host, "title", " ".join(title.lower().split())))
    return keys


# ---- choosing among candidates ----------------------------------------------------------
def choose_candidate(traces):
    """Pick the page to build the estimate from. Returns (index or None, why).

    Order of preference, each a tie-break for the one before:
      1. a page that yields a mass at all beats one that doesn't, & a mass
         that passes the data sanity check beats one that fails it;
      2. better match level (exact > near > none);
      3. what the photo check said: "same" beats a page not checked yet,
         which beats "unclear" or "sibling";
      4. an item weight beats a net weight (contents only), which beats a
         shipping weight;
      5. the brand's own website beats a reseller: when they disagree the
         maker is the authority on its own product;
      6. a single item weight beats a midpoint of several;
      7. a weight the page labels as the item's ("Item Weight", "Net Weight")
         beats a bare "Weight", which may include packaging;
      8. higher match score, then smaller dimension error, then search order.
    """
    def key(i):
        t = traces[i]
        specs, verdict = t.specs, t.verdict
        weight_rank = (3 if specs.item_weight else 2 if specs.net_weight
                       else 1 if specs.shipping_weight else 0)
        unambiguous = specs.item_weight_spread is None
        labelled = bool(specs.item_weight) and UNLABELLED_NOTE not in specs.item_weight.note
        dim_err = verdict.dimension_error if verdict.dimension_error is not None else 1e9
        checked = _CHECK_RANK[t.photo_check.relation if t.photo_check else None]
        return (t.mass is not None, not t.insane, _LEVEL_RANK[verdict.level], checked,
                weight_rank, t.maker,
                unambiguous, labelled, verdict.score, -dim_err, -i)

    read = [i for i, t in enumerate(traces) if t.verdict is not None]
    if not read:
        return None, "no candidate page could be read"
    best = max(read, key=key)
    t = traces[best]
    if t.verdict.level == "none":
        return best, ("no candidate matched: the closest page is still verdict 'none', "
                      "so search gives no mass")
    if t.mass is None:
        return best, (f"best match is '{t.verdict.level}' but no matching page lists a "
                      "weight, so search gives no mass")
    kind = ("an item weight" if t.specs.item_weight else
            "a net weight of the contents" if t.specs.net_weight else "only a shipping weight")
    if t.maker:
        kind += ", on the maker's own site"
    others = sum(1 for i in read if i != best and traces[i].mass is not None)
    return best, (f"best verdict '{t.verdict.level}' (score {t.verdict.score:.2f}) among "
                  f"{len(read)} pages read, with {kind}; {others} other page(s) also gave a mass")


# ---- materials: friction & the density cross-check -----------------------------------------
def resolve_material(name):
    """Find a material-table row for free text such as "18/8 stainless steel".

    Tries the whole name, then every shorter run of its words, longest first
    ("18/8 stainless steel" -> "stainless steel"). Returns the row or None.
    """
    words = name.replace(",", " ").split()
    for size in range(len(words), 0, -1):
        for start in range(len(words) - size + 1):
            row = materials.lookup(" ".join(words[start:start + size]))
            if row is not None:
                return row
    return None


def _condition(name, against, surface):
    """"wet" when any of the texts we have about the contact says so, else "dry"."""
    texts = (name, against, surface.what_it_is if surface is not None else "")
    return "wet" if any(materials.says_wet(t) for t in texts) else "dry"


def _wet_surface(against):
    """"wet oak table" -> "oak"; anything not described as wet is returned as
    it is. The table itself reads "wet oak" but not the extra words."""
    row = resolve_material(against) if materials.says_wet(against) else None
    return row.name if row is not None else against


def _named_as(names, material):
    """The first of `names` that the table reads as `material`, or None."""
    return next((n for n in names if (row := resolve_material(n)) and row.name == material), None)


def friction_from_materials(names, against=None, surface=None, surface_alone=False):
    """(friction estimate, material name or None, note) for a list of material
    names, best first.

    Each name is looked up in the material table, which answers in tiers:
    sourced rows for the material (source `material_table`), a value derived
    from similar materials (`similar_material`), or its wide default. The
    first name that gets anything better than the default is used.

    against  what the object rests on, if known (e.g. "oak"); passed to the
             table so it can use a row for that exact pair. The pipeline
             itself never knows this; a caller that does can pass it in.
    surface  what the object rests on as recognised from a photo: a
             `SurfaceEstimate` from `physest.surface.identify_surface`
             (tracker item B24). The friction is then
             `friction_with_surface`'s confidence-weighted mix of table
             lookups, for the first name the table has friction data for.
             Ignored when `against` is given: a surface the caller states
             outright beats a recognised one.
    surface_alone  what to do when no name has friction data but `surface` is
             given. False (the default): the wide default, as without a
             surface. True: look the recognised surface up on its own (rule R4
             of `friction_with_surface`). Off since C17, as unproven: on the 18
             measured pairs of B24 its mean error was a little smaller (0.173
             against 0.196), but it was closer 8 times & farther 7, reads
             higher (bias +0.105 against +0.089) & was far off on towels.
    """
    # A name, `against` or the surface's description may say it is wet ("wet
    # oak"): then wet friction is asked for. With no wet row the table widens
    # its dry default & says so.
    if surface is not None and against is None:
        return _friction_on_surface(names, surface, surface_alone)
    tried = []
    for name in names:
        row = resolve_material(name)
        if row is not None:
            result = materials.friction_lookup(row.name, against=_wet_surface(against),
                                               condition=_condition(name, against, surface))
            if result.estimate.source != "default":
                return (result.estimate, row.name,
                        f"friction for '{row.name}' (named as '{name}'), "
                        f"evidence tier {result.tier}: {result.tier_name}")
        tried.append(name)
    why = (f"none of {tried} has friction data in the material table" if tried
           else "no material named by the page or the description")
    condition = _condition(" ; ".join(names), against, surface)
    return materials.default_friction(why=why, condition=condition), None, f"friction is the wide default: {why}"


def _friction_on_surface(names, surface, surface_alone):
    """`friction_from_materials` for a recognised support surface."""
    # Imported here so that a run without a surface never loads this code.
    from physest.surface.friction import friction_with_surface
    for name in names:
        row = resolve_material(name)
        if row is not None:
            estimate = friction_with_surface(row.name, surface,
                                             condition=_condition(name, None, surface))
            if estimate.source != "default":
                return (estimate, row.name,
                        f"friction for '{row.name}' (named as '{name}') on the recognised "
                        f"support surface ({surface.what_it_is or 'no description'})")
    condition = _condition(" ; ".join(names), None, surface)
    if not surface_alone:
        why = ("no material named by the page or the description has friction data in the "
               f"material table; the support surface ({surface.what_it_is or 'no description'}) "
               "alone is not used")
        return (materials.default_friction(why=why, condition=condition), None,
                f"friction is the wide default: {why}")
    estimate = friction_with_surface(None, surface, condition=condition)
    return (estimate, None,
            "friction from the recognised support surface alone "
            f"({surface.what_it_is or 'no description'}): no material named by the page or "
            "the description has friction data in the material table")


def static_friction_from_materials(names, material, against=None, surface=None):
    """Static friction (to START sliding) for the material that
    `friction_from_materials` settled on, or None.

    Only a published static value counts. A material with no static row of its
    own, or an answer converted from kinetic rows, gives None: "no source"
    means the parameter is absent, not guessed.
    """
    name = _named_as(names, material)
    if name is None:
        return None
    condition = _condition(name, against, surface)
    if surface is not None and against is None:
        from physest.surface.friction import static_with_surface
        return static_with_surface(material, surface, condition)
    result = materials.friction_lookup(material, against=_wet_surface(against), state="static",
                                       condition=condition)
    published = result.estimate.source == "material_table" and not result.converted
    return result.estimate if published else None


def density_check(mass_kg, dimensions_m, names, packaged=False):
    """Compare the mass with what the named materials allow for this size.

    Returns (note, flag): exactly one is a non-empty string, or both are empty
    when the check can't be made. A flag means the mass is not to be trusted:
    the caller downgrades it, or drops it when the flag carries BLOCK_MARK
    (see SANITY_BLOCK_FACTOR), or only shows the flag when it carries
    LIGHT_MARK (see MIN_FILL_FRACTION).

    packaged=True is for a packaged consumable (a box of sugar, a can of
    soup): the named material is the packaging, & what is inside is often
    denser than cardboard, so only the steel bound is applied from above.
    """
    if not dimensions_m or not mass_kg:
        return "", ""
    volume = dimensions_m[0] * dimensions_m[1] * dimensions_m[2]
    box_density = mass_kg / volume
    rows = [r for r in (resolve_material(n) for n in names) if r is not None and r.has_density]
    densest = max(rows, key=lambda r: r.density_high) if rows else None
    top_name, top = "steel", SANITY_BLOCK_DENSITY
    if densest is not None and densest.density_high > top:
        top_name, top = densest.name, densest.density_high
    if box_density > top * DENSITY_OVER_FACTOR:
        return "", (f"density check FAILED: {mass_kg:.3g} kg in a {volume * 1e3:.3g} litre "
                    f"bounding box is {box_density:,.0f} kg/m^3, above solid {top_name} "
                    f"({top:,.0f}). The mass or the size is wrong. {BLOCK_MARK}")
    if not rows:
        return "", ""
    lightest = min(rows, key=lambda r: r.density_low)
    if box_density > densest.density_high * DENSITY_OVER_FACTOR and not packaged:
        block = (f" {BLOCK_MARK}" if box_density > densest.density_high * SANITY_BLOCK_FACTOR
                 else "")
        return "", (f"density check FAILED: {mass_kg:.3g} kg in a {volume * 1e3:.3g} litre "
                    f"bounding box is {box_density:,.0f} kg/m^3, above solid {densest.name} "
                    f"({densest.density_high:,.0f}). The mass, the size or the material is "
                    f"wrong.{block}")
    if box_density < lightest.density_low * MIN_FILL_FRACTION:
        what = (f"{box_density:,.3g} kg/m^3 for the bounding box is under "
                f"{MIN_FILL_FRACTION:.0%} of solid {lightest.name} ({lightest.density_low:,.0f})")
        if box_density < AIR_DENSITY:
            return "", (f"density check FAILED: {what} & lighter than air. "
                        "The mass or the size is wrong")
        return "", (f"density check: {what}. An open frame can be, a solid or hollow "
                    f"object can't; {LIGHT_MARK}")
    main = rows[0]
    main_density = (main.density_low + main.density_high) / 2
    return (f"density check passed: bounding-box density {box_density:,.0f} kg/m^3 is "
            f"{box_density / main_density:.0%} of solid {main.name}", "")


def page_density_flag(specs, names, units=1):
    """A flag if the page's OWN weight & size can't both be right: together
    they are denser than the solid material. Empty string otherwise.

    units  how many units the listing's weight is for (CandidateTrace.units).
           The listed size is usually one unit's, so one unit's weight is used."""
    rows = [r for r in (resolve_material(n) for n in names) if r is not None and r.has_density]
    if not rows or specs is None or specs.item_weight is None or not specs.dimensions_m:
        return ""
    volume = specs.dimensions_m[0] * specs.dimensions_m[1] * specs.dimensions_m[2]
    densest = max(rows, key=lambda r: r.density_high)
    weight = specs.item_weight.value / units
    box_density = weight / volume
    if box_density > densest.density_high * DENSITY_OVER_FACTOR:
        return (f"page data check FAILED: the page's own weight ({weight:.3g} "
                f"kg{f' for each of {units} units' if units > 1 else ''}) & size give {box_density:,.0f} kg/m^3, above solid {densest.name} "
                f"({densest.density_high:,.0f}). Its weight or its size is wrong")
    return ""


def revision_problem(description, revision, pages_read, dimensions_m):
    """Why a second reading's correction must be refused, or "" if it may stand.

    pages_read  the (title, url, specs, relation) list the second reading saw

    Two rules, both checked here in code, not left to the model:
      1. `model_text` of the first reading is text read off the object. Any
         part of it that carries a number (a size, a model number) must
         survive in the corrected name.
      2. A correction that names a quantity the first reading did not (its
         printed text or its search queries) changes the size or variant. It
         stands only if the page it cites lists a size within DIM_CLOSE_TOL
         of the measured one.
    """
    after = quantities(f"{revision.model_text or ''} {revision.query}")
    for printed in sorted(quantities(description.model_text) - after):
        return f"it would drop '{printed}', which the first reading read off the object"
    squashed = "".join(c for c in (revision.model_text or "").lower() if c.isalnum())
    for token in (description.model_text or "").split():
        core = "".join(c for c in token.lower() if c.isalnum())
        if any(c.isdigit() for c in core) and any(c.isalpha() for c in core) \
                and not quantities(token) and core not in squashed:
            return (f"it would drop '{token}', which the first reading read off the object")
    before = quantities(" ".join([description.model_text or "", *description.search_queries]))
    new = after - before
    if not new:
        return ""
    named = ", ".join(sorted(new))
    if not dimensions_m:
        return f"it names a new size ({named}) & there is no measured size to support it"
    if not revision.support_page:
        return f"it names a new size ({named}) without a page whose stated size supports it"
    listed = pages_read[revision.support_page - 1][2].dimensions_m
    if not listed:
        return (f"it names a new size ({named}), but the page it cites "
                f"([{revision.support_page}]) states no size")
    error = dimension_error(dimensions_m, listed)
    if error > DIM_CLOSE_TOL:
        return (f"it names a new size ({named}), but the page it cites "
                f"([{revision.support_page}]) is {error:.0%} off the measured size")
    return ""


def default_center_of_mass(dimensions_m):
    """com_x & com_y as the project's wide, centred default (see COM_NOTE).
    Length is taken as the x axis & width as y, as in the learned estimator."""
    out = {}
    for axis, (name, side) in enumerate((("com_x", "length"), ("com_y", "width"))):
        if dimensions_m:
            std = COM_STD_FRACTION * dimensions_m[axis]
            note = COM_NOTE.format(side=side, size=dimensions_m[axis])
        else:
            std, note = COM_STD_M_WITHOUT_SIZE, COM_NOTE_WITHOUT_SIZE
        out[name] = ParamEstimate(mean=0.0, std=std, units="m", source="default", note=note)
    return out


def _material_names(description):
    """The describer's materials, contact material first."""
    contact = ((description.contact_material,) if description.contact_material
               else description.materials[:1])
    return (*contact, *(m for m in description.materials if m not in contact))


def _label(description):
    parts = [description.brand, description.model_text, description.category]
    return " ".join(p for p in parts if p)


def _hints(description):
    """Text that identifies our object, for choosing between a page's variants."""
    return tuple(p for p in (description.model_text, description.brand, description.category,
                             *description.features) if p)


def run_pipeline(query: ObjectQuery, blocked_domains=(), cache=None, client=None,
                 fetch=None, complete=None, check=None, revise=None, against=None,
                 photo_checks=DEFAULT_PHOTO_CHECKS, second_reading=True, model=DEFAULT_MODEL,
                 max_queries=DEFAULT_MAX_QUERIES, fetch_pages=DEFAULT_FETCH_PAGES,
                 max_candidates=DEFAULT_MAX_CANDIDATES, estimator=None,
                 estimator_checkpoints=None, surface=None, reverse_image=False,
                 image_post=None, vision=None, surface_alone=False):
    """Run one object through the whole search layer.

    query            photos & (optionally) the measured size
    blocked_domains  sites that must not be used, e.g. search.AMAZON_DOMAINS
    cache            the shared on-disk Cache (default folder if None)
    client           a fake API client for tests; None means the real one
    fetch            `fetch(url) -> (title, text)` for our own page fetches;
                     default is fetch.fetch_page through the cache
    complete         a fake extraction call for tests; None means the cached
                     Claude call
    check            a fake photo check for tests, `check(query, description,
                     title, url, specs) -> PhotoCheck`; None means the cached
                     Claude call (verify.check_photo)
    revise           a fake second reading for tests, `revise(query,
                     description, pages) -> Revision`; None means the cached
                     Claude call (verify.revise_description)
    photo_checks     how many candidates get a photo check per round; 0 turns
                     the check off
    second_reading   whether to re-read the photo & search once more when no
                     page is an exact match
    against          the surface the object rests on, if known ("oak"), for
                     the friction lookup; None means unknown
    max_candidates   how many candidate pages are read (pages that cannot be
                     fetched at all are skipped & do not count)
    estimator        the photo estimate, used alone when search gives no mass &
                     combined with search's mass otherwise (fuse.fuse). None (the
                     default): ask the learned estimator (fallback.learned_mass). False:
                     ask nothing, so the mass is search's alone & a missing
                     one means "search found none"
                     (the evaluation scripts that score search alone want
                     this). A function: a stand-in for
                     physest.estimator.predict.predict, for tests.
    vision           B32: when the learned estimator answers (so for every object,
                     unless estimator=False), combine it with one paid
                     vision-model call (C1: mean of log masses, a range that
                     grows with their disagreement; fallback.combine_with_vision). None or True: do so when
                     `client` is given or an API key is set; False: the estimator
                     alone, no API call (replays of cached runs pass False)
    estimator_checkpoints  folder with the estimator's trained heads; None
                     for its default (checkpoints/physest_estimator)
    surface          optional: what the object rests on as recognised from a
                     photo, a `SurfaceEstimate` from
                     `physest.surface.identify_surface`. Friction is then
                     `friction_with_surface`'s answer for that surface. The
                     pipeline never makes that vision call itself: None (the
                     default) leaves friction exactly as before. Ignored when
                     `against` is given.
    surface_alone    True: when no material is known, take friction from
                     `surface` alone instead of the wide default (off by
                     default; see `friction_from_materials`)
    reverse_image    also look the photos up with Google Cloud Vision & add
                     the pages that show them to the candidates. Sends the
                     photos to Google; needs GOOGLE_CLOUD_VISION_API_KEY
                     (reverse_image.MissingKeyError without it).
    image_post       a fake HTTP POST for that step, for tests

    Returns (estimate, trace). The estimate always validates against the
    shared format. "mass" comes from search when a matching page lists a
    weight (source `exact_match` or `near_match`); a near match is averaged
    with the photo estimate, & `trace.fusion` says how. When search gives none, it
    is the learned estimator's own answer, passed through untouched: source
    `learned_estimator`, or `default` when the estimator itself declined
    because the photo is unlike its training photos. `trace.fallback` then
    says why search failed. "mass" is absent only when the estimator is
    turned off, has no trained heads on disk, or failed; `trace.fallback`
    says which. "friction_static" is present only when the material table
    publishes one. "friction", "com_x" & "com_y" are always present; their
    `source` says whether they came from the material table (`material_table`,
    or `similar_material` when derived from related materials) or are defaults.
    """
    cache = cache if cache is not None else Cache()
    blocked_domains = tuple(blocked_domains)
    if fetch is None:
        def fetch(url):
            return fetch_page(url, cache)
    spent_before = len(ledger.read(cache.root))
    google_before = len(image_search.read_ledger(cache.root))
    trace = PipelineTrace(query=query, blocked_domains=blocked_domains)

    def finish(mass=None, material_names=(), specs=None, units=1):
        """Assemble the estimate from whatever was found & close the trace."""
        params = {}
        friction, trace.material, note = friction_from_materials(material_names, against,
                                                                 surface, surface_alone)
        params["friction"] = friction
        static = static_friction_from_materials(material_names, trace.material, against, surface)
        if static is not None:
            # Carried for later use. "friction" (kinetic) stays the one number
            # the simulator & the calibrators read.
            params["friction_static"] = static
        trace.notes.append(note)
        contact_name = _named_as(material_names, trace.material) or " ; ".join(material_names)
        if _condition(contact_name, against, surface) == "wet":
            trace.flags.append("the contact is described as wet: friction uses the table's wet "
                               "rows where it has them, else a widened dry default (see its note)")
        if mass is not None:
            # Sanity check of the chosen page's data, separate from the photo
            # check (which asks "is this the product", not "are its numbers
            # sane"): the mass against our measured size, & the page's own
            # weight against its own size, both against what the material
            # allows. A failure downgrades the mass & is flagged.
            note, flag = density_check(median_and_spread(mass)[0], query.dimensions_m, material_names,
                                       packaged=bool(specs and specs.net_weight))
            if note:
                trace.notes.append(note)
            failed = [f for f in (flag, page_density_flag(specs, material_names, units)) if f]
            trace.flags += failed
            failed = [f for f in failed if LIGHT_MARK not in f]
            if any(BLOCK_MARK in f for f in failed):
                trace.notes.append("the mass found was blocked by the data sanity check "
                                   "(see the flags), so search gives no mass")
                trace.blocked_mass = mass
                mass = None
            elif failed:
                middle, spread = median_and_spread(mass)
                mass = with_median(
                    mass, middle, max(spread, SANITY_FAIL_REL_STD * middle), source="near_match",
                    note=add_note(mass, "the data sanity check failed (see the flags), so this "
                                        "is a rough guide only & its std was widened"))
        if estimator is not False:
            # The photo estimate: one paid vision call when `vision` is on.
            names = [n for n in material_names if n]
            guess, problem = learned_mass(
                query, material=names[0] if names else None,
                checkpoint_dir=estimator_checkpoints,
                predict_fn=estimator if callable(estimator) else None,
                vision=vision, cache=cache, client=client)
        if mass is not None and estimator is not False:
            before = mass
            mass, trace.fusion = fuse(before, guess, problem)
            if mass is not before and before.source != "near_match":
                trace.flags.append(trace.fusion)
        elif estimator is not False:
            # Search has no mass: the photo estimate stands alone, & the trace
            # records why search failed next to whatever it answers.
            blocked = trace.blocked_mass is not None
            why = ("the weight found failed the data sanity check" if blocked else
                   trace.chosen_why or "; ".join(trace.errors) or "no page was chosen")
            mass = guess
            if mass is not None and (mass.note or "").startswith(C1_MARK):
                trace.fallback = (f"search gave no mass ({why}); the mass is C1: the learned estimator's "
                                  f"answer combined with one vision-model call, source '{mass.source}'")
            elif mass is not None:
                trace.fallback = (f"search gave no mass ({why}); the mass is the learned "
                                  f"estimator's answer, source '{mass.source}', unchanged")
            else:
                trace.fallback = f"search gave no mass ({why}); {problem}, so there is no mass"
        if mass is not None:
            params = {"mass": mass, **params}
        params.update(default_center_of_mass(query.dimensions_m))
        trace.notes.append("center of mass is the project's wide default (no evidence)")
        trace.cost = ledger.total(cache.root, since=spent_before)
        if reverse_image:
            trace.reverse_image_cost = image_search.total(cache.root, since=google_before)
        described = trace.revised_description or trace.description
        label = _label(described) if described else ""
        return ObjectEstimate(id=query.id, label=label, dimensions_m=query.dimensions_m,
                              params=params), trace

    # 0. Reverse image search, if turned on. It needs only the photos, so it
    # goes first: a missing key then stops the run before anything is spent.
    by_image = []
    if reverse_image:
        by_image = image_search.reverse_image_search(
            query.image_paths, cache, blocked_domains, post=image_post, errors=trace.errors)
        trace.reverse_image_pages = [(c.url, c.title) for c in by_image]

    # 1. Describe.
    try:
        description = describe(query, model=model, cache=cache, client=client)
    except DescribeError as e:
        trace.errors.append(f"describe failed: {e}")
        trace.chosen_why = "the object could not be described, so nothing was searched"
        return finish()
    trace.description = description

    if check is None:
        def check(q, d, title, url, specs):
            return check_photo(q, d, title, url, specs, model=model, cache=cache, client=client)
    if revise is None:
        def revise(q, d, pages):
            return revise_description(q, d, pages, model=model, cache=cache, client=client)

    pages = {}  # id(CandidateTrace) -> the page (title & text) it was built from
    seen_pages = set()  # page_keys of every page read, to skip repeats
    repeats = []        # addresses skipped as repeats

    def read(candidates, described, round_no, wanted):
        """Fetch, extract & match candidates, best first, until `wanted` pages
        have been read (unreadable ones don't count); append their traces."""
        hints = _hints(described)
        done = 0
        tries = 0
        for candidate in candidates:
            if done >= wanted or tries >= wanted * MAX_TRIES_PER_SLOT:
                break
            keys = page_keys(candidate.url, candidate.title)
            if keys & seen_pages:
                repeats.append(candidate.url)
                continue
            tries += 1
            t = CandidateTrace(url=candidate.url, title=candidate.title, query=candidate.query,
                               round=round_no, maker=is_maker_page(described.brand, candidate.url))
            trace.candidates.append(t)
            title, text, t.text_source, t.text_note = page_text_for(candidate, fetch,
                                                                    blocked_domains)
            t.text_chars = len(text)
            if not text.strip():
                t.skipped = f"no page text ({t.text_note})"
                continue
            seen_pages.update(keys)  # only a page that could be read blocks its repeats
            # The page as the later steps see it: real title & text, NO snippet.
            page = Candidate(url=candidate.url, title=title, snippet="", page_text=text,
                             query=candidate.query, retrieved_at=candidate.retrieved_at)
            try:
                t.specs, dropped = extract_specs_detailed(
                    page, complete=complete, hints=hints, cache=cache, client=client, model=model)
            except ExtractError as e:
                t.skipped = f"extraction failed: {e}"
                continue
            t.dropped = tuple(dropped)
            pages[id(t)] = page
            judge(t)
            done += 1

    def judge(t):
        """(Re)compute one page's verdict & mass from everything known about it.

        The evidence about our object is always the FIRST reading. A second
        reading is made with the pages in view & often copies a page's title
        into the product name; taken as text printed on the object it would
        let that page confirm itself. The corrected name steers the search,
        the choice between a page's variants & the label, & nothing else."""
        described = trace.description
        relation = t.photo_check.relation if t.photo_check else None
        t.verdict = check_match(query, described, pages[id(t)], t.specs, photo_check=relation)
        # Without a brand read off the object, a page can only be a
        # look-alike of the same kind, whatever the photo check says.
        # A listing for several units ("pack of 12"): read from the title &
        # the weight quotes. If the describer's own words give the same
        # count, our object IS that pack & nothing is divided.
        s = t.specs
        count, phrase = pack_count(pages[id(t)].title, *(
            v.quote for v in (s.item_weight, s.shipping_weight, s.net_weight) if v))
        ours = object_counts(described.model_text, *described.features,
                             *described.search_queries)
        net_only = s.item_weight is None and s.net_weight is not None
        t.pack = ""
        if count is None:
            t.pack = f"'{phrase}': several units, count not stated, so no mass from this page"
        elif count > 1 and count in ours:
            count = 1
        elif count > 1 and net_only:
            t.pack = (f"'{phrase}': a listing for {count}; the net weight is taken as "
                      "one unit's (what its label prints), so not divided")
        elif count > 1:
            t.pack = f"'{phrase}': weight divided by {count}"
        # Another size of a packaged product: the object's own label states
        # an amount ("NET WT 10.5 OZ") & this page's net weight is a different
        # one (30.5 oz). Its weight says nothing about ours, whatever the
        # photo check thought, so the page gives no mass.
        other_size = ""
        if s.net_weight is not None:
            other_size = stated_size_conflict(described.model_text, s.net_weight.quote)
        if other_size:
            t.pack = (t.pack + "; " if t.pack else "") + (
                f"another size of this product ({other_size}), so no mass from this page")
            count = None
        # A net weight alone needs the packaging added: by kind of package,
        # read from the describer's words or this page's title.
        kind, kind_from = package_kind(described, pages[id(t)].title) if net_only else (None, "")
        t.units = count if count and not net_only else 1
        t.mass = mass_from_match(t.verdict, t.specs, query.dimensions_m, photo_check=relation,
                                 identified=bool(described.brand), pack_count=count,
                                 package_type=kind, package_from=kind_from)
        t.maker = is_maker_page(described.brand, t.url)
        # Data sanity, per page, so that a page with an impossible number
        # (0.28 g for a mug) loses to a sane one instead of being chosen.
        t.insane = ""
        if t.mass is not None:
            names = (*_material_names(described), *t.specs.materials)
            _, flag = density_check(median_and_spread(t.mass)[0], query.dimensions_m, names,
                                    packaged=bool(t.specs.net_weight))
            if LIGHT_MARK in flag:
                flag = ""  # not a reason to prefer another page; `finish` shows it
            t.insane = flag or page_density_flag(t.specs, names, t.units)
            if BLOCK_MARK in t.insane:
                t.mass = None  # physically impossible for this object: not a candidate

    def photo_check_best(described, budget):
        """Check the best page against the photo; if the answer is not "same"
        that page drops behind the unchecked ones of its level (see
        choose_candidate), so check the new best; stop when the best page has
        been checked or the budget is used. Only a page that would give a
        mass is worth a call."""
        while budget > 0:
            best, _ = choose_candidate(trace.candidates)
            if best is None:
                return
            t = trace.candidates[best]
            if t.photo_check is not None or t.mass is None:
                return
            budget -= 1
            try:
                t.photo_check = check(query, described, pages[id(t)].title, t.url, t.specs)
            except VerifyError as e:
                # No answer is treated as "unclear": an unverified page must
                # not stay "exact".
                trace.errors.append(f"photo check failed for {t.url}: {e}")
                t.photo_check = PhotoCheck("unclear", f"check failed: {e}")
            judge(t)

    # 2. Search.
    candidates = search(description, blocked_domains=blocked_domains, max_queries=max_queries,
                        fetch_pages=fetch_pages, model=model, cache=cache, client=client,
                        errors=trace.errors)
    # Pages only the photo led to go in front, so they win ties in
    # `reading_order`; a page the text search found as well stays as it was.
    known = {normalize_url(c.url) for c in candidates}
    candidates = [c for c in by_image if normalize_url(c.url) not in known] + candidates
    trace.candidates_found = len(candidates)
    trace.candidates_all = [(c.url, c.title) for c in candidates]

    # 3. Read, extract & match the most promising candidates, then look at
    # the photo again next to the best of them.
    read(reading_order(candidates, description), description, 1, max_candidates)
    photo_check_best(description, photo_checks)

    # 4. Second reading: nothing is an exact match, so the first reading of
    # the photo may have been wrong. Show the model the pages & ask again.
    best, _ = choose_candidate(trace.candidates)
    best_level = trace.candidates[best].verdict.level if best is not None else "none"
    if second_reading and best_level != "exact":
        read_so_far = [(pages[id(t)].title, t.url, t.specs,
                        t.photo_check.relation if t.photo_check else None)
                       for t in trace.candidates if id(t) in pages]
        try:
            trace.revision = revise(query, description, read_so_far)
        except VerifyError as e:
            trace.errors.append(f"second reading failed: {e}")
        if trace.revision is not None and trace.revision.changed:
            problem = revision_problem(description, trace.revision, read_so_far,
                                       query.dimensions_m)
            if problem:
                trace.revision = dataclasses.replace(trace.revision, changed=False,
                                                     rejected=problem)
        # One more search, at most: for the corrected name if the second
        # reading changed it; otherwise, if no page read so far gives a mass,
        # for the product's spec sheet. That includes the case where no page
        # matched at all: the first queries may simply have found the wrong
        # pages. Costs at most one paid search per object, plus reading up to
        # REVISED_MAX_CANDIDATES pages.
        extra_query = ""
        no_mass = not any(t.mass is not None for t in trace.candidates)
        if trace.revision is not None and trace.revision.changed:
            description = dataclasses.replace(
                description, brand=trace.revision.brand, model_text=trace.revision.model_text)
            trace.revised_description = description
            extra_query = trace.revision.query
            if no_mass:
                extra_query += " " + WEIGHT_QUERY_SUFFIX
        elif no_mass:
            # The describer's first query is its best guess at the product's
            # full name (model_text holds only what is printed on the object).
            name = description.search_queries[0] if description.search_queries \
                else _label(description)
            extra_query = f"{name} {WEIGHT_QUERY_SUFFIX}"
        if extra_query:
            trace.extra_query = extra_query
            seen = {url for url, _ in trace.candidates_all}
            again = dataclasses.replace(description, search_queries=(extra_query,))
            more = [c for c in search(again, blocked_domains=blocked_domains,
                                      max_queries=1, fetch_pages=fetch_pages, model=model,
                                      cache=cache, client=client, errors=trace.errors)
                    if c.url not in seen]
            trace.candidates_found += len(more)
            trace.candidates_all += [(c.url, c.title) for c in more]
            read(reading_order(more, description), description, 2, REVISED_MAX_CANDIDATES)
            photo_check_best(description, photo_checks)

    # 5. Choose.
    if repeats:
        trace.notes.append(f"{len(repeats)} search result(s) skipped as repeats of a page "
                           "already read (same address or same site & title)")
    trace.chosen, trace.chosen_why = choose_candidate(trace.candidates)
    if trace.chosen is None:
        return finish(material_names=description.materials)
    chosen = trace.candidates[trace.chosen]
    if chosen.mass is None:
        # Say so when the reason is a block, not a missing weight.
        trace.flags += [f"{t.url}: {t.insane}" for t in trace.candidates
                        if BLOCK_MARK in t.insane]
        trace.notes += [f"{t.url}: {t.pack}" for t in trace.candidates
                        if t.pack and "no mass" in t.pack]

    # From here on a mass is compared & changed by its median (`kg`), the
    # weight the page lists, & its spread around that: see fuse.py.
    def kg(t):
        return median_and_spread(t.mass)[0]

    # Editions of one model (see EDITION_TOL): other exact pages on the chosen
    # page's site with a different weight.
    def editions():
        host = urlparse(chosen.url).netloc.lower()
        return [t for t in trace.candidates
                if t is not chosen and t.mass is not None and t.verdict.level == "exact"
                and urlparse(t.url).netloc.lower() == host
                and abs(kg(t) - kg(chosen)) > EDITION_TOL * kg(chosen)]

    mass = chosen.mass
    same_model = editions() if mass is not None and chosen.verdict.level == "exact" else []
    if same_model:
        middle, spread = median_and_spread(mass)
        values = [middle] + [kg(t) for t in same_model]
        half_range = (max(values) - min(values)) / 2
        text = (f"{len(same_model)} other exact page(s) on the same site list this model at "
                f"{', '.join(f'{v:.3g}' for v in values[1:])} kg against "
                f"{middle:.3g} kg here (colours or editions); the midpoint is used & "
                "half their range is added to the std")
        trace.flags.append(text)
        mass = with_median(mass, (max(values) + min(values)) / 2,
                           math.hypot(spread, half_range), note=add_note(mass, text))

    # Other "exact" pages that disagree on mass: keep the chosen value, say
    # so, & widen the std until the furthest of them is within one std.
    if mass is not None and chosen.verdict.level == "exact":
        middle, spread = median_and_spread(mass)
        rivals = [t for t in trace.candidates
                  if t is not chosen and t.mass is not None and t.verdict.level == "exact"
                  and not any(t is e for e in same_model)
                  and abs(kg(t) - middle) > EXACT_DISAGREE_TOL * middle]
        if rivals:
            who = "the maker's page" if chosen.maker else "the chosen page"
            listed = "; ".join(f"{t.url} gives {kg(t):.3g} kg" for t in rivals)
            text = (f"another exact match disagrees with {who} ({middle:.3g} kg): {listed}; "
                    "std widened to cover it")
            trace.flags.append(text)
            gap = max(abs(kg(t) - middle) for t in rivals)
            mass = with_median(mass, middle, max(spread, gap), note=add_note(mass, text))

    # "near" pages that disagree: none of them is our product for certain, so
    # no single one is the authority. Take the middle one on the log scale
    # (one page that is 3x off can't pull it) & add their scatter, the
    # standard deviation of the log weights, to the chosen page's own std.
    if mass is not None and chosen.verdict.level == "near":
        near = [t for t in trace.candidates
                if t.mass is not None and t.verdict.level == "near" and not t.insane]
        if any(abs(kg(t) - kg(chosen)) > EXACT_DISAGREE_TOL * kg(chosen) for t in near) \
                and not chosen.insane:
            logs = [math.log(kg(t)) for t in near]
            sigma = math.hypot(log_parts(mass)[1], statistics.stdev(logs))
            text = (f"{len(near)} near pages disagree ("
                    f"{', '.join(f'{kg(t):.3g}' for t in near)} kg); their log-median is used "
                    "& their scatter is added to the std")
            trace.flags.append(text)
            mass = from_log(mass, statistics.median(logs), sigma, note=add_note(mass, text),
                            reference="; ".join(dict.fromkeys(
                                [chosen.url, *(t.url for t in near)])))

    # 6. Materials. The describer's contact material comes first: the surface
    # that touches the table, which is what friction is about (if it gave
    # none, its main material stands in). After it, an exact page describes
    # this very product, so its materials come before the photo's other
    # materials; for a near match the other way round.
    contact = ((description.contact_material,) if description.contact_material
               else description.materials[:1])
    others = tuple(m for m in description.materials if m not in contact)
    page_materials = chosen.specs.materials if chosen.verdict.level != "none" else ()
    if chosen.verdict.level == "exact":
        names = (*contact, *page_materials, *others)
    else:
        names = (*contact, *others, *page_materials)
    return finish(mass=mass, material_names=names, specs=chosen.specs, units=chosen.units)


# ---- printing & saving -------------------------------------------------------------------------
def _param_line(name, p):
    return f"  {name:9s} {p.mean:.4g} +- {p.std:.3g} {p.units}  [{p.source}]"


def format_trace(estimate, trace):
    """The whole run as text a person can read top to bottom."""
    out = [f"== Object '{trace.query.id}' =="]
    dims = trace.query.dimensions_m
    out.append("measured size: " + (" x ".join(f"{d * 100:.1f}" for d in dims) + " cm"
                                    if dims else "(not given)"))
    if trace.blocked_domains:
        out.append("blocked sites: " + ", ".join(trace.blocked_domains))

    out.append("\n== 1. Description ==")
    d = trace.description
    if d is None:
        out.append("(none)")
    else:
        out += [f"category:   {d.category}", f"brand:      {d.brand or '(not identified)'}",
                f"model text: {d.model_text or '(none seen)'}",
                f"materials:  {', '.join(d.materials) or '(none)'}",
                f"confidence: {d.confidence:.2f}",
                "queries:    " + " | ".join(d.search_queries)]

    out.append(f"\n== 2. Candidates: search returned {trace.candidates_found}, "
               f"read {len(trace.candidates)} ==")
    if trace.reverse_image_pages is not None:
        out.append(f"reverse image search gave {len(trace.reverse_image_pages)} page(s)")
    for i, t in enumerate(trace.candidates):
        mark = "  <== CHOSEN" if i == trace.chosen else ""
        tags = (" (maker's site)" if t.maker else "") + (" (round 2)" if t.round == 2 else "")
        tags += " (reverse image search)" if t.query == image_search.QUERY_LABEL else ""
        out.append(f"\n[{i + 1}] {t.title or '(no title)'}{tags}{mark}\n    {t.url}")
        out.append(f"    text: {t.text_source}, {t.text_chars:,} characters"
                   + (f" ({t.text_note})" if t.text_note else ""))
        if t.skipped:
            out.append(f"    SKIPPED: {t.skipped}")
            continue
        s = t.specs
        for label, value in (("item weight", s.item_weight), ("net weight ", s.net_weight),
                             ("shipping wt", s.shipping_weight)):
            if value is not None:
                out.append(f"    {label}: {value.value:.4g} kg  from {value.quote!r}")
                if value.note:
                    out.append(f"                 note: {value.note}")
        for n, opt in enumerate(s.item_weight_options, 1):
            out.append(f"      option {n}: {opt.value:.4g} kg (variant: {opt.note or 'no label'}) "
                       f"from {opt.quote!r}")
        if s.item_weight is None and s.shipping_weight is None and s.net_weight is None:
            out.append("    no weight found on this page")
        if s.dimensions_m:
            out.append("    listed size: " + " x ".join(f"{x * 100:.1f}" for x in s.dimensions_m)
                       + " cm")
        if s.materials:
            out.append("    materials:   " + ", ".join(s.materials))
        for dropped in t.dropped:
            out.append(f"    dropped: {dropped}")
        if t.photo_check is not None:
            out.append(f"    photo check: {t.photo_check.relation}: {t.photo_check.evidence}")
        out.append(f"    verdict: {t.verdict.level} (score {t.verdict.score:.2f})")
        for reason in t.verdict.reasons:
            out.append(f"      - {reason}")
        if t.mass is not None:
            out.append(f"    mass from this page: {t.mass.mean:.4g} +- {t.mass.std:.3g} kg "
                       f"(median {median_and_spread(t.mass)[0]:.4g})")
        if t.pack:
            out.append(f"    pack: {t.pack}")
        if t.insane:
            out.append(f"    SANITY: {t.insane}")

    if trace.revision is not None:
        r = trace.revision
        out.append("\n== Second reading of the photo ==")
        if r.changed:
            out.append(f"corrected to: {r.brand or ''} {r.model_text or ''}".rstrip())
            out.append(f"new query:    {r.query}")
        elif r.rejected:
            out.append(f"it proposed: {r.brand or ''} {r.model_text or ''}".rstrip())
            out.append(f"REFUSED:      {r.rejected}")
        else:
            out.append("nothing better than the first reading")
        out.append(f"reason:       {r.reason}")
    if trace.extra_query:
        out.append(f"extra search: {trace.extra_query}")
    out.append("\n== 3. Choice ==")
    out.append(trace.chosen_why)
    out.append("\n== 4. Estimate ==")
    for name, p in estimate.params.items():
        out.append(_param_line(name, p) + (
            f"  (median {median_and_spread(p)[0]:.4g})" if name == "mass" else ""))
        if name in ("mass", "friction", "friction_static"):
            if p.reference:
                out.append(f"            source: {p.reference}")
            if p.note:
                out.append(f"            note: {p.note}")
    if "mass" not in estimate.params:
        out.append("  mass      (none)")
    if trace.fallback:
        out.append(f"  FALLBACK: {trace.fallback}")
    if trace.fusion:
        out.append(f"  photo estimate: {trace.fusion}")
    for note in trace.notes:
        out.append(f"  note: {note}")
    for flag in trace.flags:
        out.append(f"  FLAG: {flag}")
    for error in trace.errors:
        out.append(f"  error: {error}")
    out.append("\n== 5. Cost of this run ==")
    out.append(ledger.format_total(trace.cost) if trace.cost else "(not recorded)")
    if trace.reverse_image_cost:
        out.append(image_search.format_total(trace.reverse_image_cost))
    return "\n".join(out)


def trace_to_dict(trace):
    """The trace as plain JSON-safe data, for saving next to the estimate."""
    return dataclasses.asdict(trace)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", nargs="+", required=True, metavar="PATH",
                    help="photo(s) of the object: jpg, png, gif or webp")
    ap.add_argument("--dims", nargs=3, type=float, metavar=("A", "B", "C"),
                    help="measured size in metres (x y z). Without it no page can be "
                         "an exact match")
    ap.add_argument("--block", nargs="*", default=[], metavar="DOMAIN",
                    help="sites to exclude, e.g. amazon.com or 'amazon.*'")
    ap.add_argument("--block-amazon", action="store_true",
                    help="exclude every Amazon site (needed when testing on ABO)")
    ap.add_argument("--against", default=None, metavar="MATERIAL",
                    help="what the object rests on, if known (e.g. oak), for friction")
    ap.add_argument("--id", default=None, help="name for the object (default: first file name)")
    ap.add_argument("--out", default=None,
                    help="where to write the estimate JSON (default data/estimates/<id>.json)")
    ap.add_argument("--trace-out", default=None, help="also write the trace as JSON here")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id for every step")
    ap.add_argument("--max-queries", type=int, default=DEFAULT_MAX_QUERIES,
                    help="queries to run; each is one paid web search")
    ap.add_argument("--fetch-pages", type=int, default=DEFAULT_FETCH_PAGES,
                    help="pages search itself opens per query")
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES,
                    help="candidate pages to read; each is one extraction call")
    ap.add_argument("--photo-checks", type=int, default=DEFAULT_PHOTO_CHECKS,
                    help="candidates compared with the photo per round (0 = off)")
    ap.add_argument("--no-second-reading", action="store_true",
                    help="don't re-read the photo & search again when nothing is exact")
    ap.add_argument("--no-estimator", action="store_true",
                    help="search alone: do not ask the learned estimator, neither to combine "
                         "with search's mass nor when search gives none")
    ap.add_argument("--no-vision", action="store_true",
                    help="do not add the paid vision-model call (C1) to the learned estimator: "
                         "the estimator alone, no API call")
    ap.add_argument("--reverse-image", action="store_true",
                    help="also look the photo(s) up with Google Cloud Vision: SENDS THEM TO "
                         "GOOGLE & needs GOOGLE_CLOUD_VISION_API_KEY")
    ap.add_argument("--checkpoints", default=None, metavar="DIR",
                    help="folder with the estimator's trained heads (default: its own)")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore saved results & call the API again (costs money)")
    ap.add_argument("--offline", action="store_true",
                    help="never call the API or the web; fail if something isn't saved")
    a = ap.parse_args(argv)

    cache = Cache(a.cache_dir, refresh=a.no_cache, offline=a.offline)
    query = ObjectQuery(
        id=a.id or os.path.splitext(os.path.basename(a.image[0]))[0],
        image_paths=tuple(a.image),
        dimensions_m=tuple(a.dims) if a.dims else None,
    )
    blocked = tuple(a.block) + (AMAZON_DOMAINS if a.block_amazon else ())
    try:
        estimate, trace = run_pipeline(
            query, blocked_domains=blocked, cache=cache, against=a.against, model=a.model,
            max_queries=a.max_queries, fetch_pages=a.fetch_pages,
            photo_checks=a.photo_checks, second_reading=not a.no_second_reading,
            max_candidates=a.max_candidates,
            estimator=False if a.no_estimator else None,
            estimator_checkpoints=a.checkpoints, reverse_image=a.reverse_image,
            vision=False if a.no_vision else None)
    except (CacheMiss, image_search.MissingKeyError) as e:
        raise SystemExit(str(e))
    print(format_trace(estimate, trace))

    out = a.out or os.path.join("data", "estimates", f"{query.id}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save(estimate, out)
    print(f"\nestimate written to {out}")
    if a.trace_out:
        os.makedirs(os.path.dirname(a.trace_out) or ".", exist_ok=True)
        with open(a.trace_out, "w", encoding="utf-8") as f:
            json.dump(trace_to_dict(trace), f, indent=1, ensure_ascii=False)
        print(f"trace written to {a.trace_out}")
    return estimate, trace


if __name__ == "__main__":
    main()
