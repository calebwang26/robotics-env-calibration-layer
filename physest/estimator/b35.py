"""B35: did fixing the photo guess change its accuracy? A regression check, offline & free.

NOT fresh evidence: every object here was already used in the audit that suggested the fixes. It can show
that nothing got worse & that the ranges came out as expected; it cannot confirm the gains.

  old   the live path before B35: the saved estimator answer (center pulled to the prior on unfamiliar
        photos) & the saved vision answer, through b30.combine. With no size: the estimator alone.
  new   the live path now: the head's own center, the same vision answer, through b30.combine_live.
        With no size: combined too.

The heads run on photo embeddings already on disk (YCB's 14 photos are embedded here); the vision answers
are the ones saved by B30, B31, B32 & Benchmark v1. No API call, no download.

Needs, under the folder it is run from: data/{abo, hilo, phys101, image2mass, image2mass_household, ycb},
the result files below, & both bundles (b29.CHECKPOINTS & b32.CLEAN_DIR).

Run:  uv run python -m physest.estimator.b35            the tables
      uv run python -m physest.estimator.b35 --cache    also: every saved vision answer is still found
"""
import argparse
import json
import math
import os

import numpy as np

from physest.estimator import b29, b30, b31, b32
from physest.estimator.estimate import size_problem

YCB_RESULTS = os.path.join("data", "bench_v1", "mass_results.jsonl")
ROW = "| {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.0%} | {:.0%} | {:.0%} | {:.0%} | {:.2f} | {:.2f} | {} |"
HEAD = ("| set | n | ALDE old | ALDE new | median old | median new | 68% range old | new | 95% range old | new "
        "| typical log-std old | new | new - old, paired |\n|" + "---|" * 13)


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def rows_of(objs):
    return [dict(item_id=o["id"], product_type="", length_m=o["dims"][0], width_m=o["dims"][1],
                 height_m=o["dims"][2]) for o in objs]


def new_estimates(predictor, objs, embeddings, saved, with_size=True):
    """The estimator's answers under the live rule, & how far the published rule, recomputed from the
    stored embeddings, is from the saved answers (largest |ln ratio|; the embeddings are rounded)."""
    rows = rows_of(objs)
    mu, sigma, _, w = predictor.predict_rows(rows, embeddings, with_size)
    old, _, _, _ = predictor.predict_rows(rows, embeddings, with_size, as_published=True)
    drift = max(abs(m - math.log(s[0])) for m, s in zip(old, saved))
    return [b30.to_answer(float(m), float(s)) for m, s in zip(mu, sigma)], w, drift


def load():
    """One record per object: set, true, old, new (& the estimator alone, est_old & est_new), weight."""
    from payoff.bench_v1 import candidates
    from eval.answer_keys import ycb_mass
    from physest.estimator.embed import Encoder, cache_path, load_embeddings
    from physest.estimator.predict import Predictor
    default, clean = Predictor(b29.CHECKPOINTS), Predictor(b32.CLEAN_DIR)
    out = []

    def add(name, objs, predictor, emb, saved, direct, with_size=True, old_combined=True, extra=None):
        new, w, drift = new_estimates(predictor, objs, emb, saved, with_size)
        print(f"{name}: {len(objs)} objects, {int((w < 1).sum())} with an unfamiliar photo; published rule "
              f"recomputed vs saved: largest |ln ratio| {drift:.4f}")
        for o, e_old, e_new, d, weight in zip(objs, saved, new, direct, w):
            old = b30.combine(e_old, d)[0] if old_combined else list(e_old)
            out.append(dict(set=name, id=o["id"], true=o["mass"], est_old=e_old, est_new=e_new, old=old,
                            new=b30.combine_live(e_new, d)[0], weight=float(weight),
                            center_only=b30.combine(e_new, d)[0], range_only=b30.combine_live(e_old, d)[0],
                            **(extra(o) if extra else {})))

    b30_saved = {(r["set"], r["id"]): r for r in read(b30.RESULTS)}
    for s in b29.SETS:
        objs = [o for o in b29.items() if o["set"] == s]
        recs = [b30_saved[s, o["id"]] for o in objs]
        emb = load_embeddings(os.path.join("data", "image2mass_household" if s == "household" else s,
                                           "embeddings", "full.npz"))
        key = (lambda o: os.path.splitext(os.path.basename(o["photo"]))[0]) if s == "household" else (lambda o: o["id"])
        add(s, objs, default, {o["id"]: emb[key(o)] for o in objs}, [r["estimator"] for r in recs],
            [r["direct"] for r in recs])

    abo = b31.items()
    emb, saved = load_embeddings(cache_path(b31.ABO_DIR)), {r["id"]: r for r in read(b32.RESULTS)}
    tag = lambda o: dict(clean=o["clean"], refused=bool(size_problem(o["dims"])))      # noqa: E731
    for v, with_size in (("size", True), ("nosize", False)):
        add("abo500" + ("" if with_size else ", no size"), abo, clean, emb, [saved[o["id"]][f"estimator_{v}"] for o in abo],
            [saved[o["id"]][f"direct_{v}"] for o in abo], with_size, with_size, tag)

    ycb, objs = {r["scan"]: r for r in read(YCB_RESULTS)}, []
    for o in candidates()[0]:
        if o["scan"] in ycb:
            objs.append(dict(id=o["scan"], mass=ycb[o["scan"]]["true"], dims=o["dimensions_m"],
                             photo=ycb_mass.fetch_photos(o["scan"])[0]))
    vectors = Encoder().encode([o["photo"] for o in objs])
    add("ycb14", objs, default, dict(zip([o["id"] for o in objs], vectors)),
        [ycb[o["id"]]["estimator"] for o in objs], [ycb[o["id"]]["direct"] for o in objs])
    return out


def table_row(name, recs, a="old", b="new"):
    """One line: accuracy, range coverage & range width of answers a & b, & b30's paired bootstrap of b - a."""
    t = np.log([r["true"] for r in recs])
    cells = []
    for m in (a, b):
        mu, s = np.array([b30.parts(r[m]) for r in recs]).T
        e = np.abs(mu - t)
        cells.append((e.mean(), np.median(e), np.mean(e <= s), np.mean(e <= 1.96 * s), np.median(s)))
    diff = "{:+.3f} [{:+.3f}, {:+.3f}]".format(*b30.paired(recs, b, a))
    return ROW.format(name, len(recs), *(x for pair in zip(*cells) for x in pair), diff)


def report(recs):
    pick = lambda s: [r for r in recs if r["set"] == s]      # noqa: E731
    three = [r for r in recs if r["set"] in b29.SETS]
    groups = [("HILO", pick("hilo")), ("Physics 101", pick("phys101")), ("household", pick("household")),
              ("these three pooled", three), ("... of them, unfamiliar photo", [r for r in three if r["weight"] < 1]),
              ("ABO-484 clean", [r for r in pick("abo500") if r["clean"]]), ("YCB-14", pick("ycb14"))]
    out = ["", "Combined guess, size given", HEAD] + [table_row(n, g) for n, g in groups]
    out += ["", "Same, only the center changed", HEAD] + [table_row(n, g, "old", "center_only") for n, g in groups]
    out += ["", "Same, only the range changed", HEAD] + [table_row(n, g, "old", "range_only") for n, g in groups]
    out += ["", "Estimator alone (vision=False), size given", HEAD]
    out += [table_row(n, g, "est_old", "est_new") for n, g in groups]
    bare = pick("abo500, no size")
    out += ["", "No size (old: estimator alone; new: combined)", HEAD,
            table_row("ABO-484 clean", [r for r in bare if r["clean"]])]
    refused = {r["id"] for r in pick("abo500") if r["refused"]}
    if refused:
        with_size = {r["id"]: r["old"] for r in pick("abo500")}
        swapped = [dict(r, old=with_size[r["id"]]) for r in bare if r["id"] in refused]
        out += ["", "ABO-500 objects whose size is now refused (old: size used; new: photo only)", HEAD,
                table_row("refused sizes", swapped)]
    return "\n".join(out)


def check_cache(cache_dir=b29.CACHE_DIR):
    """Rebuild every benchmark's vision request with today's code & look it up, offline: a miss raises."""
    from physest.search.cache import Cache
    cache, objs = Cache(cache_dir, offline=True), b29.items()
    for o in objs + b31.items():
        b29.ask("direct", o, cache)
    for o in b31.items():
        b32.ask_photo(o, cache)
    print(f"cache: all {len(objs)} + 500 size-given & 500 photo-only answers found")


def check_photos():
    """The new photo loader must not change any benchmark photo (else old embeddings would be stale)."""
    from PIL import Image
    from physest.estimator.embed import open_rgb
    changed, objs = [], b29.items() + b31.items()
    for o in objs:
        with Image.open(o["photo"]) as im:
            if not np.array_equal(np.asarray(im.convert("RGB")), np.asarray(open_rgb(o["photo"]))):
                changed.append(o["id"])
    print(f"photos read differently than before: {len(changed)} of {len(objs)} {changed[:10]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", action="store_true", help="also check the saved vision answers & photos")
    a = ap.parse_args()
    if a.cache:
        check_photos()
        check_cache()
    print(report(load()))


if __name__ == "__main__":
    main()
