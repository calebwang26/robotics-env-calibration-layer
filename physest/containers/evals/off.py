"""Loader for the weighed-packaging slice of Open Food Facts (see fetch_off.py).

One product becomes one `OffProduct`: the net quantity printed on the pack,
& the list of packaging parts a volunteer weighed empty. From those:

    packaging_g = sum over parts of (number of units x weight of one, grams)

That sum is the measured answer for "how much does the shell weigh". Open
Food Facts has NO weighing of the full pack, so the "gross" mass used in the
evaluation is net (as printed) + packaging (as weighed): half printed, half
measured. The README says so wherever the number is used.

The rules for which products count (`usable`) & for which half a product is
in (`half`) are fixed here, in code, & were written before any score was
computed. Only the standard library is used.
"""

import hashlib
import json
import os
from dataclasses import dataclass

from physest.containers.package_types import package_type

DEFAULT_PATH = os.path.join("data", "containers", "off_packagings",
                            "off_weighed_packagings.jsonl")

# A product is scored only if its net quantity is in this range: things a
# robot arm meets on a table. Outside it the entries are mostly catering
# packs or typing slips.
NET_RANGE = (5.0, 5000.0)      # grams or millilitres, as printed
# & only if the weighed packaging is between 0.1% & 5 times the net quantity.
# Outside that, a unit was mistyped (kilograms entered as grams, or the full
# pack weighed instead of the empty one). The window is deliberately wide: a
# small glass jar of spice really is 2 to 3 times its contents.
RATIO_RANGE = (0.001, 5.0)

# Open Food Facts category tag -> a row of our contents table, for products
# labelled in millilitres (a mass needs a density). First match wins, so the
# specific tags come first. A product whose categories match none of these
# has no density & is left out of the GROSS-mass scores (it still counts for
# the packaging-mass scores).
CATEGORY_TO_CONTENTS = (
    ("en:olive-oils", "vegetable oil"),
    ("en:vegetable-oils", "vegetable oil"),
    ("en:soy-sauces", "soy sauce"),
    ("en:syrups", "syrup"),
    ("en:soups", "soup"),
    ("en:yogurts", "yoghurt"),
    ("en:creams", "cream"),
    ("en:milks", "milk"),
    ("en:beers", "beer"),
    ("en:wines", "wine"),
    ("en:fruit-juices", "fruit juice"),
    ("en:sodas", "soft drink"),
    ("en:waters", "water"),
)


@dataclass(frozen=True)
class Part:
    """One packaging part as entered: e.g. a glass jar, a steel lid."""

    shape: str         # "en:jar", "en:lid", ... or "" if not given
    material: str      # "en:glass", "en:pp-5-polypropylene", ... or ""
    units: int         # how many of this part one product has
    weight_g: float | None   # weight of ONE, measured empty; None if not weighed


@dataclass(frozen=True)
class OffProduct:
    code: str          # barcode
    name: str
    quantity_text: str         # the net quantity as printed, e.g. "2 x 180g"
    net: float | None          # the same as one number, in `net_unit`
    net_unit: str              # "g", "ml" or ""
    parts: tuple[Part, ...]
    complete: bool             # the volunteer ticked "all parts are listed"
    categories: tuple[str, ...]

    @property
    def all_weighed(self):
        return bool(self.parts) and all(p.weight_g is not None and p.weight_g > 0
                                        for p in self.parts)

    @property
    def packaging_g(self):
        """Total weighed packaging in grams, or None if a part was not weighed."""
        if not self.all_weighed:
            return None
        return sum(p.units * p.weight_g for p in self.parts)

    @property
    def package_type(self):
        return package_type([(p.shape, p.material) for p in self.parts], self.net_unit)

    @property
    def contents_name(self):
        """The contents-table row for a millilitre product, or None."""
        for tag, name in CATEGORY_TO_CONTENTS:
            if tag in self.categories:
                return name
        return None


def _float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # NaN is not a number


def parse_product(d):
    """One JSON line of the download -> OffProduct."""
    parts = []
    for p in d.get("packagings") or []:
        units = p.get("number_of_units")
        parts.append(Part(shape=p.get("shape") or "", material=p.get("material") or "",
                          # A missing count means one: the form's default.
                          units=int(units) if units else 1,
                          weight_g=_float(p.get("weight_measured"))))
    return OffProduct(
        code=str(d.get("code") or ""), name=d.get("product_name") or "",
        quantity_text=d.get("quantity") or "", net=_float(d.get("product_quantity")),
        net_unit=d.get("product_quantity_unit") or "", parts=tuple(parts),
        complete=bool(d.get("packagings_complete")),
        categories=tuple(d.get("categories_tags") or ()))


def load(path=DEFAULT_PATH):
    with open(path, encoding="utf-8") as f:
        return [parse_product(json.loads(line)) for line in f if line.strip()]


def usable(p):
    """The fixed rule for which products are scored. Returns (ok, reason)."""
    if not p.complete:
        return False, "packaging list not marked complete"
    if not p.all_weighed:
        return False, "a packaging part has no measured weight"
    if p.net is None or p.net_unit not in ("g", "ml"):
        return False, "no net quantity in g or ml"
    if not NET_RANGE[0] <= p.net <= NET_RANGE[1]:
        return False, "net quantity outside 5 g to 5 kg"
    ratio = p.packaging_g / p.net
    if not RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]:
        return False, "packaging weight implausible next to the net quantity"
    return True, ""


def half(code):
    """"fit" or "held_out", decided by a hash of the barcode alone.

    A hash scrambles the barcode into a number that has nothing to do with
    the product, so taking the even ones is a fair coin flip per product that
    gives the same answer on every machine & every run.
    """
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    return "fit" if int(digest, 16) % 2 == 0 else "held_out"
