"""Set 1 of the protocol: the allowance on the HELD-OUT half of the weighed
packaging in Open Food Facts.

    uv run --locked python -m physest.containers.evals.run_off

Prints the tables for RESULTS.md. Follows ../README.md, "Evaluation
protocol": every held-out product passing `off.usable`; predicted gross =
net contents + allowance for the kind of package; true gross = net contents
+ the weighed packaging. Run once.
"""

import argparse
import collections

from physest.containers import allowance, contents, model
from physest.containers.evals import off, scoring


def predict(product, package_type):
    """(Case or None, reason). None when the product has no usable net mass."""
    kwargs = {"fill_fraction": model.FULL, "allowance": allowance.for_type(package_type)}
    if product.net_unit == "g":
        kwargs["net_mass"] = product.net / 1000.0
    else:
        name = product.contents_name
        if name is None:
            return None, "millilitre label with no mapped category"
        kwargs["net_volume"] = product.net * 1e-6
        kwargs["contents"] = name
    s = model.solve(**kwargs)
    net = s["net_mass"].mean
    shell_truth = product.packaging_g / 1000.0
    return scoring.Case(id=product.code, kind=product.package_type, predicted=s["mass"].mean,
                        std=s["mass"].std, truth=net + shell_truth, net=net,
                        shell_predicted=s["mass_empty"].mean, shell_truth=shell_truth), ""


def shell_only_errors(products):
    """Relative error of the shell mass for EVERY usable product, including
    millilitre ones with no density (the shell needs none)."""
    errors = []
    for p in products:
        water_kg = p.net / 1000.0  # grams, or millilitres read as grams
        shell, _, _ = allowance.shell_mass(p.package_type, water_kg)
        errors.append(abs(shell * 1000.0 - p.packaging_g) / p.packaging_g)
    return sorted(errors)


def run(path=off.DEFAULT_PATH):
    products = [p for p in off.load(path) if off.half(p.code) == "held_out"]
    reasons = collections.Counter(off.usable(p)[1] or "usable" for p in products)
    usable = [p for p in products if off.usable(p)[0]]
    typed, untyped, in_grams, skipped = [], [], [], collections.Counter()
    for p in usable:
        case, why = predict(p, p.package_type)
        if case is None:
            skipped[why] += 1
            continue
        typed.append(case)
        untyped.append(predict(p, None)[0])
        in_grams.append(p.net_unit == "g")
    return {"held_out": len(products), "reasons": reasons, "usable": usable, "typed": typed,
            "untyped": untyped, "in_grams": in_grams, "skipped": skipped}


def report(r):
    out = [f"Held-out products: {r['held_out']:,}. Passing the usable rule: "
           f"{len(r['usable']):,}. Left out of the gross-mass scores: "
           f"{dict(r['skipped']) or 'none'}.", "",
           "Not usable, by reason: " + "; ".join(f"{k} {v:,}" for k, v in
                                                 r["reasons"].most_common() if k != "usable"),
           "", scoring.table([("kind of package known", r["typed"]),
                              ("kind of package withheld", r["untyped"])]), "",
           "By kind of package (kind known):", "",
           scoring.table(scoring.by_kind(r["typed"])), ""]
    grams = [c for c, g in zip(r["typed"], r["in_grams"]) if g]
    millilitres = [c for c, g in zip(r["typed"], r["in_grams"]) if not g]
    out += ["By label unit:", "",
            scoring.table([("labelled in grams", grams),
                           ("labelled in millilitres (density from the contents table)",
                            millilitres)]), ""]
    errors = shell_only_errors(r["usable"])
    out.append(f"Shell mass alone, all {len(errors):,} usable held-out products: median error "
               f"{scoring.pct(errors[len(errors) // 2], 0)}; within a factor of 2 for "
               f"{scoring.pct(sum(e <= 1.0 for e in errors) / len(errors), 0)} "
               "(error at most 100% above; below is bounded by 100%).")
    signed = scoring.summarise(r["typed"])["median_signed_error"]
    out.append(f"Median signed error of the gross mass: {scoring.pct(signed, 2)}.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=off.DEFAULT_PATH)
    args = ap.parse_args(argv)
    # Loading the tables first makes a missing file fail before any scoring.
    contents.table()
    allowance.lines()
    print(report(run(args.data)))


if __name__ == "__main__":
    main()
