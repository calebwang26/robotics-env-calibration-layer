"""Set 3 of the protocol: products & their packaging weighed on a laboratory
scale for a 1999 Michigan State thesis (Fitchko, "Reduced packaging analysis
of consumer goods", https://d.lib.msu.edu/etd/28254).

    uv run --locked python -m physest.containers.evals.run_thesis

The thesis is in copyright, so its text is NOT in the repository: put the
scanned text of the PDF at data/containers/sources/msu_fitchko_1999/full_text.txt
(any PDF-to-text tool). The tables survive only as scanned text, with the
usual damage ("1 13" for 113), so the parser keeps a product only when the
row checks itself, as fixed in ../README.md before scoring:

  - the label weight in grams & in ounces agree within 3%,
  - the measured product weight is 0.5 to 1.5 times the label,
  - a packaging TOTAL row with the same product number exists.

Products sold by volume (label in ml & fl oz) were measured in a graduated
cylinder, not weighed: they are scored on the shell mass only.
"""

import argparse
import os
import re
from dataclasses import dataclass

from physest.containers import allowance, model
from physest.containers.evals import scoring
from physest.containers.package_types import package_type_from_text

DEFAULT_PATH = os.path.join("data", "containers", "sources", "msu_fitchko_1999",
                            "full_text.txt")
APPENDIX = "Additional Product Category Data Tables"
G_PER_OZ = 28.349523125
ML_PER_FLOZ = 29.5735295625
AGREE = 0.03                 # label grams vs ounces
MEASURED_RANGE = (0.5, 1.5)  # measured weight / label weight
MIN_PRODUCTS = 50            # fewer recovered than this: the set is unusable

_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")
_ROW = re.compile(r"^(\d{1,3}) (.+)$")
_TOTAL = re.compile(r"^(\d{1,3}) TOTAL (\d+(?:\.\d+)?)\b(.*)$")


@dataclass(frozen=True)
class ThesisProduct:
    number: int
    name: str            # category & brand as printed
    by_volume: bool      # label in ml & fl oz
    label: float         # g, or ml
    measured: float      # g, or ml
    packaging_g: float
    description: str     # the thesis's words for the packaging
    package_type: str


def _product_row(line):
    """(number, name, a, b, c) for a row "69 Baby Food Gerber 454 16 459.62 ...":
    the first three numbers in a row after the name."""
    m = _ROW.match(line)
    if not m:
        return None
    tokens = m.group(2).split()
    for i in range(1, len(tokens) - 2):
        if all(_NUMBER.match(t) for t in tokens[i:i + 3]):
            a, b, c = (float(t) for t in tokens[i:i + 3])
            return int(m.group(1)), " ".join(tokens[:i]), a, b, c
    return None


def parse(text):
    """(products, counts): every product that passes the fixed rule."""
    start = text.find(APPENDIX)
    lines = [ln.strip() for ln in text[start:].splitlines() if ln.strip()]
    rows, totals, by_volume_section = {}, {}, False
    counts = {"candidate rows": 0, "label units disagree": 0, "measured weight out of range": 0,
              "no packaging total": 0}
    for i, line in enumerate(lines):
        if re.search(r"Product Group$", line):
            # A table whose header (the next few lines) is in ml is by volume.
            header = " ".join(lines[i + 1:i + 5])
            by_volume_section = bool(re.search(r"\bml\b", header))
            continue
        total = _TOTAL.match(line)
        if total:
            # Drop the numeric columns, token by token ("3-piece" is a word).
            tokens = total.group(3).split()
            while tokens and _NUMBER.match(tokens[0]):
                tokens.pop(0)
            words = " ".join(tokens)
            # The description may run onto the next line ("... plastic outer" / "wrap").
            if i + 1 < len(lines) and not re.search(r"\d", lines[i + 1]):
                words += " " + lines[i + 1]
            totals.setdefault(int(total.group(1)), (float(total.group(2)), words))
            continue
        row = _product_row(line)
        if row and row[0] not in rows:
            rows[row[0]] = (*row[1:], by_volume_section)
    products = []
    for number, (name, a, b, c, by_volume) in sorted(rows.items()):
        counts["candidate rows"] += 1
        per = ML_PER_FLOZ if by_volume else G_PER_OZ
        if b <= 0 or abs(a / (b * per) - 1) > AGREE:
            counts["label units disagree"] += 1
            continue
        if not MEASURED_RANGE[0] <= c / a <= MEASURED_RANGE[1]:
            counts["measured weight out of range"] += 1
            continue
        if number not in totals:
            counts["no packaging total"] += 1
            continue
        packaging, words = totals[number]
        products.append(ThesisProduct(
            number, name, by_volume, a, c, packaging, words,
            package_type_from_text(words, "ml" if by_volume else "g")))
    return products, counts


def cases(products):
    """Gross-mass cases for the products sold by weight."""
    out = []
    for p in products:
        if p.by_volume:
            continue
        s = model.solve(net_mass=p.label / 1000.0, fill_fraction=model.FULL,
                        allowance=allowance.for_type(p.package_type))
        out.append(scoring.Case(
            id=str(p.number), kind=p.package_type, predicted=s["mass"].mean, std=s["mass"].std,
            truth=(p.measured + p.packaging_g) / 1000.0, net=p.label / 1000.0,
            shell_predicted=s["mass_empty"].mean, shell_truth=p.packaging_g / 1000.0))
    return out


def shell_errors(products):
    """Relative shell-mass error for every recovered product, liquids included
    (a litre label is read as that many kilograms, as the allowance expects)."""
    errors = []
    for p in products:
        shell, _, _ = allowance.shell_mass(p.package_type, p.label / 1000.0)
        errors.append(abs(shell * 1000.0 - p.packaging_g) / p.packaging_g)
    return sorted(errors)


def report(products, counts):
    by_weight = cases(products)
    lines = [f"Candidate rows (lines starting with a product number & three numbers): {counts['candidate rows']}. Kept: {len(products)} "
             f"({len(by_weight)} sold by weight, {len(products) - len(by_weight)} by volume). "
             "Dropped: " + "; ".join(f"{k} {v}" for k, v in counts.items()
                                     if k != "candidate rows") + "."]
    if len(products) < MIN_PRODUCTS:
        return "\n".join(lines + [f"Fewer than {MIN_PRODUCTS} products recovered: "
                                  "the set is unusable & is not scored."])
    measured = sorted(abs(p.measured - p.label) / p.label for p in products if not p.by_volume)
    lines += ["", scoring.table([("sold by weight, kind of package from the description",
                                  by_weight)]), "",
              "By kind of package:", "", scoring.table(scoring.by_kind(by_weight)), ""]
    errors = shell_errors(products)
    lines.append(f"Shell mass alone, all {len(errors)} recovered products: median error "
                 f"{scoring.pct(errors[len(errors) // 2], 0)}; within a factor of 2 above for "
                 f"{scoring.pct(sum(e <= 1.0 for e in errors) / len(errors), 0)}.")
    lines.append("How far the measured contents are from the label (sold by weight): median "
                 f"{scoring.pct(measured[len(measured) // 2])}, 90th percentile "
                 f"{scoring.pct(measured[int(0.9 * len(measured))])}.")
    signed = scoring.summarise(by_weight)["median_signed_error"]
    lines.append(f"Median signed error of the gross mass: {scoring.pct(signed, 2)}.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--text", default=DEFAULT_PATH)
    args = ap.parse_args(argv)
    with open(args.text, encoding="utf-8", errors="replace") as f:
        products, counts = parse(f.read())
    print(report(products, counts))


if __name__ == "__main__":
    main()
