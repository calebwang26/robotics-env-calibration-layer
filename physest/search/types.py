"""Record types passed between the steps of the search layer.

These are the contract between the pieces, which are built by different
people & agents in parallel:

    photos + size --describe--> ObjectDescription          (B2)
    ObjectDescription --search--> list[Candidate]          (B3)
    Candidate + our object --check--> MatchVerdict         (B4)
    Candidate --extract--> ProductSpecs                    (B5)

Plain dataclasses with no logic on purpose: change this file only through a
pull request that says which steps are affected.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ObjectQuery:
    """What we know about an object before any search: the input to the layer."""

    id: str
    image_paths: tuple[str, ...]  # local photo files, one or more views
    dimensions_m: tuple[float, float, float] | None = None  # measured size, if known


@dataclass(frozen=True)
class ObjectDescription:
    """Step B2 output: what a vision model says the object is."""

    category: str  # e.g. "office chair"
    brand: str | None = None
    model_text: str | None = None  # printed text or model number seen on the object
    materials: tuple[str, ...] = ()  # e.g. ("steel", "polypropylene"); best guess first
    # The material of the outer surface the object rests on (feet, base,
    # underside): what friction depends on. "" if the describer gave none.
    contact_material: str = ""
    features: tuple[str, ...] = ()  # short distinguishing details
    search_queries: tuple[str, ...] = ()  # text queries worth trying, best first
    confidence: float = 0.0  # 0 to 1: how sure the model is of the identification


@dataclass(frozen=True)
class Candidate:
    """Step B3 output: one web page that might be this exact product."""

    url: str
    title: str = ""
    snippet: str = ""  # short text the search engine showed
    page_text: str = ""  # readable text of the page, if it was fetched
    image_urls: tuple[str, ...] = ()
    query: str = ""  # the query that found it
    retrieved_at: str = ""  # ISO 8601 time, for the on-disk cache


# Step B4 verdict levels, strongest first.
MATCH_LEVELS = ("exact", "near", "none")


@dataclass(frozen=True)
class MatchVerdict:
    """Step B4 output: is this candidate the same product as our object?"""

    level: str  # one of MATCH_LEVELS
    score: float = 0.0  # 0 to 1
    dimension_error: float | None = None  # relative size mismatch, if both sizes known
    reasons: tuple[str, ...] = ()  # short human-readable evidence


@dataclass(frozen=True)
class SpecValue:
    """One extracted fact, with the evidence for it."""

    value: float
    units: str  # SI: "kg", "m", "kg/m^3", ...
    quote: str = ""  # the exact text on the page the value was read from
    note: str = ""  # e.g. "shipping weight, not item weight"


@dataclass(frozen=True)
class ProductSpecs:
    """Step B5 output: what the page says about the product."""

    url: str
    item_weight: SpecValue | None = None  # the product itself
    shipping_weight: SpecValue | None = None  # boxed; kept separate on purpose
    dimensions_m: tuple[float, float, float] | None = None
    materials: tuple[str, ...] = ()
    capacity: SpecValue | None = None  # e.g. volume of a bottle
    other: dict[str, SpecValue] = field(default_factory=dict)
    # A page may list several weights for "the product" (sizes, or with &
    # without a battery). Every distinct one is kept here, in kg, with its
    # quote; each one's `note` is the page's own label for that variant.
    # Empty when the page lists one weight or none. `item_weight` above is the
    # one chosen from them (see extract.choose_item_weight).
    # Net weight of the CONTENTS of a packaged consumable, as printed on the
    # pack ("NET WT 12 OZ (340g)", "1 lb Box"). Not the item's weight: the
    # can, box or bottle is on top of it. None for anything else.
    net_weight: SpecValue | None = None
    item_weight_options: tuple[SpecValue, ...] = ()
    # When the options could not be told apart, `item_weight` is their
    # midpoint & this is half their range in kg; otherwise None.
    item_weight_spread: float | None = None
