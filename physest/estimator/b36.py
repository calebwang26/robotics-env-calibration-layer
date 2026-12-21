"""B36: the old weight guess (before B33) against the new one, on weighed objects nothing here had used before.

Rules, fixed before any score: docs/b36_rules.md. In order:

  select()   which objects: labels from physest/datasets/weighed_fresh.py, minus near-copies of anything already
             used (training photos & every earlier test set), minus near-copies of each other. Looks at photos &
             names only, never at a guess. Writes the frozen list docs/b36_objects.csv.
  run()      both paths per object. The estimator runs here; the two vision answers (size given, photo only) go
             through the cached & ledgered client. Needs --yes-spend to make a paid call.
  score()    accuracy, range coverage, paired bootstrap & the verdict, by the rules.

Both paths share the same photo, the same trained model & the same vision answer, so only the code change differs:

                 old (before B33)                                     new (now)
  size given     b30.combine(estimator as_published, vision)          b30.combine_live(estimator, vision)
  no size        the photo-only estimator as_published, alone         b30.combine_live(photo-only estimator, vision)

Run:  uv run python -m physest.estimator.b36 --select             (free; rebuilds the list & checks it)
      uv run python -m physest.estimator.b36 --estimate           (free; what the paid run would cost)
      uv run --env-file <repo .env> python -m physest.estimator.b36 --yes-spend --limit 6    (cost check)
      uv run --env-file <repo .env> python -m physest.estimator.b36 --yes-spend              (once)
      uv run python -m physest.estimator.b36 --score
"""
import argparse
import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from physest.datasets import weighed_fresh as fresh
from physest.estimator import b29, b30, b32
from physest.search import ledger
from physest.search.cache import Cache

LIST = os.path.join("docs", "b36_objects.csv")
RESULTS = os.path.join(fresh.DEFAULT_DIR, "results.jsonl")
EMBEDDINGS = os.path.join(fresh.DEFAULT_DIR, "embeddings.npz")
THRESHOLD = b32.THRESHOLD                # 0.9: the near-copy rule of B31 & B32
MAX_PER_NAME = 40                        # of one kind of Met object (bowls & vases would swamp the rest)
SEED = 36
DRAWS = 10_000
CLOSE = 0.03                             # a difference in mean |ln error| under this does not matter in practice
GROUPS = {"products": ("arc", "asos"), "museum": ("met",)}
SAME_PRODUCT = {("arc", "windex"): "YCB 022, one of C6's 18 objects"}
# Met photos looked at by eye before any guess was made: the photo is not one whole object.
BAD_PHOTO = {**dict.fromkeys(("1339", "204889", "204944", "205295", "206581", "211482", "2718", "443095", "447104",
                              "454007", "4778", "7203"), "photo shows several objects or loose pieces"),
             **dict.fromkeys(("450088", "452623", "453301", "453590", "454063", "449565",
                              "454062", "449981"), "photo shows a broken object"),
             "2688": "photo shows only the underside"}
USED = (("training & ABO-500 (ABO photos)", "data/abo/embeddings/google__siglip2-base-patch16-224.npz"),
        ("training (image2mass photos)", "data/image2mass/embeddings/google__siglip2-base-patch16-224.npz"),
        ("HILO", "data/hilo/embeddings/full.npz"),
        ("Physics 101", "data/phys101/embeddings/full.npz"),
        ("image2mass household", "data/image2mass_household/embeddings/full.npz"),
        ("VisPhysQuant", "data/visphysquant/embeddings/full.npz"))
YCB_PHOTOS = os.path.join("data", "ycb", "photos")      # one folder per YCB object already used


# ---- 1. the objects -----------------------------------------------------------------------
def nearest(vectors, others, block=20000):
    """Highest cosine similarity of each vector to any of `others`."""
    from physest.estimator.familiarity import unit
    q, best = unit(vectors), np.full(len(vectors), -1.0, np.float32)
    for i in range(0, len(others), block):
        best = np.maximum(best, (q @ unit(others[i:i + block]).T).max(axis=1))
    return best


def choose(items, vectors, used_similarity, max_per_name=MAX_PER_NAME, seed=SEED):
    """(kept items, {reason: how many dropped}). Fixed order: a seeded shuffle, then one by one drop an object that
    is the same product as an earlier test object, has a photo that is not one whole object, has a photo >= 0.9 similar
    to such a photo, to one already used here or to a kept object of this list, or is one more of a Met kind that has
    max_per_name already."""
    from physest.estimator.familiarity import unit
    v, kept, dropped, per_name = unit(vectors), [], {}, {}
    bad = [i for i, o in enumerate(items) if o["set"] == "met" and o["id"] in BAD_PHOTO]    # & their near-copies go too
    for i in np.random.default_rng(seed).permutation(len(items)):
        item = items[i]
        if (item["set"], item["id"]) in SAME_PRODUCT:
            why = "same product as an earlier test object"
        elif item["set"] == "met" and item["id"] in BAD_PHOTO:
            why = BAD_PHOTO[item["id"]]
        elif used_similarity[i] >= THRESHOLD:
            why = "near-copy of a photo already used"
        elif bad and (v[bad] @ v[i]).max() >= THRESHOLD:
            why = "near-copy of a photo that is not one whole object"
        elif kept and (v[kept] @ v[i]).max() >= THRESHOLD:
            why = "near-copy of another object of this list"
        elif item["set"] == "met" and per_name.get(item["name"], 0) >= max_per_name:
            why = f"more than {max_per_name} of one kind"
        else:
            kept.append(i)
            per_name[item["name"]] = per_name.get(item["name"], 0) + 1
            continue
        key = (item["set"], why)
        dropped[key] = dropped.get(key, 0) + 1
    order = {s: n for n, s in enumerate(fresh.SETS)}
    return sorted((items[i] for i in kept), key=lambda o: (order[o["set"]], o["id"])), dropped


def embed(items, encoder=None):
    """{(set, id): photo embedding}, cached in data/b36."""
    from physest.estimator.embed import Encoder, load_embeddings, save_embeddings
    have = load_embeddings(EMBEDDINGS)
    todo = [o for o in items if f"{o['set']}/{o['id']}" not in have]
    if todo:
        new = (encoder or Encoder()).encode([o["photo"] for o in todo])
        have.update({f"{o['set']}/{o['id']}": e for o, e in zip(todo, new)})
        save_embeddings(EMBEDDINGS, have)
    return {(o["set"], o["id"]): have[f"{o['set']}/{o['id']}"] for o in items}


def select(checkpoint_dir=b29.CHECKPOINTS):
    """Build the list, print what was dropped & why, & write LIST. Computes no weight guess."""
    from physest.estimator.embed import Encoder, load_embeddings
    from physest.estimator.familiarity import Familiarity
    items = fresh.load()
    vectors = embed(items)
    vectors = np.stack([vectors[o["set"], o["id"]] for o in items])
    best = np.full(len(items), -1.0)
    for name, path in USED:
        used = load_embeddings(path)
        if not used:
            raise FileNotFoundError(f"{path}: needed to rule out near-copies of {name}")
        sim = nearest(vectors, np.stack(list(used.values())))
        print(f"{name}: {len(used)} photos; fresh objects with one >= {THRESHOLD}: {int((sim >= THRESHOLD).sum())}")
        best = np.maximum(best, sim)
    ycb = [os.path.join(d, f) for d, _, fs in os.walk(YCB_PHOTOS, followlinks=True) for f in sorted(fs) if f.endswith(".jpg")]
    if not ycb:
        raise FileNotFoundError(f"{YCB_PHOTOS}: needed to rule out near-copies of the YCB objects")
    sim = nearest(vectors, Encoder().encode(ycb))
    print(f"YCB: {len(ycb)} photos; fresh objects with one >= {THRESHOLD}: {int((sim >= THRESHOLD).sum())}")
    kept, dropped = choose(items, vectors, np.maximum(best, sim))
    for (s, why), n in sorted(dropped.items()):
        print(f"dropped from {s}: {n} ({why})")
    check = Familiarity.load(os.path.join(checkpoint_dir, "familiarity"))
    at = {(o["set"], o["id"]): i for i, o in enumerate(items)}
    weight = check.weight(check.similarity(vectors))
    with open(LIST, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["set", "id", "name", "familiar"])
        for o in kept:
            out.writerow([o["set"], o["id"], o["name"], int(weight[at[o["set"], o["id"]]] >= 1)])
    for s in fresh.SETS:
        w = np.array([weight[at[o["set"], o["id"]]] for o in kept if o["set"] == s])
        print(f"{s}: {len(w)} objects; photo familiar {int((w >= 1).sum())}, partly {int(((w > 0) & (w < 1)).sum())}, "
              f"very unfamiliar {int((w == 0).sum())}")
    return kept


def items(path=LIST, root=fresh.DEFAULT_DIR):
    """The frozen list with its labels & photos; an object missing on disk is an error, not a smaller test."""
    with open(path, encoding="utf-8") as f:
        wanted = [(r["set"], r["id"], r["familiar"] == "1") for r in csv.DictReader(f)]
    have = {(o["set"], o["id"]): o for o in fresh.load(root)}
    missing = [w[:2] for w in wanted if w[:2] not in have]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed objects are not in {root} (first: {missing[0]}); fetch them "
                                "with `uv run python -m physest.datasets.weighed_fresh --fetch-tables --fetch-photos`")
    return [dict(have[s, i], familiar=fam) for s, i, fam in wanted]


# ---- 2. the answers -----------------------------------------------------------------------
def paths(estimates, direct, photo_only):
    """The two paths' answers from the shared ingredients.
    estimates: {(with_size, as_published): (median, low, high)}; direct & photo_only: the vision answers, or None
    when the call failed (then each path falls back to the estimator alone, as it does live)."""
    return dict(size_old=b30.combine(estimates[True, True], direct)[0],
                size_new=b30.combine_live(estimates[True, False], direct)[0],
                nosize_old=list(estimates[False, True]),
                nosize_new=b30.combine_live(estimates[False, False], photo_only)[0])


def estimator_answers(objs, vectors, predictor):
    """Per object {(with_size, as_published): (median, low, high)}, from the photo embeddings."""
    rows = [dict(item_id=f"{o['set']}/{o['id']}", product_type="", length_m=o["dims"][0], width_m=o["dims"][1],
                 height_m=o["dims"][2]) for o in objs]
    emb = {r["item_id"]: vectors[o["set"], o["id"]] for r, o in zip(rows, objs)}
    out = [{} for _ in objs]
    for with_size in (True, False):
        for as_published in (True, False):
            mu, sigma, _, _ = predictor.predict_rows(rows, emb, with_size, as_published)
            for o, m, s in zip(out, mu, sigma):
                o[with_size, as_published] = b30.to_answer(float(m), float(s))
    return out


def vision_answers(obj, cache, client=None):
    """({kind: [mass, low, high] or None}, {kind: error}) for the size-given & the photo-only prompt."""
    out, errors = {}, {}
    for kind, ask in (("direct", lambda: b29.ask("direct", obj, cache, client)),
                      ("photo", lambda: b32.ask_photo(obj, cache, client))):
        try:
            d = ask()
            out[kind] = [float(d[k]) for k in ("mass_kg", "low_kg", "high_kg")]
        except Exception as e:      # noqa: BLE001  keep going; counted & reported
            out[kind], errors[kind] = None, f"{type(e).__name__}: {e}"[:200]
    return out, errors


def spread_sample(objs, n):
    """n objects spread over the list, for the cost check."""
    return [objs[i] for i in np.linspace(0, len(objs) - 1, min(n, len(objs))).astype(int)]


def run(limit=None, spend=False, workers=4, client=None, cache_dir=b29.CACHE_DIR, results=RESULTS):
    """Everything per object -> one JSON line. Without spend, only answers already in the cache are used."""
    from physest.estimator.predict import Predictor
    objs = items()
    chosen = spread_sample(objs, limit) if limit else objs
    cache = Cache(cache_dir, offline=not spend)
    before = len(ledger.read(cache_dir))
    with ThreadPoolExecutor(workers) as ex:
        vision = list(ex.map(lambda o: vision_answers(o, cache, client), chosen))
    spent = ledger.total(cache_dir, since=before)
    print("this run's API spend:", ledger.format_total(spent))
    if limit:
        print(f"full run ({len(objs)} objects) about ${spent['cost_usd'] / len(chosen) * len(objs):.2f}; "
              f"failed: {[e for _, e in vision if e]}")
        return
    if not spend and any(e for _, e in vision):
        raise SystemExit("some vision answers are not in the cache; a paid run needs --yes-spend")
    estimates = estimator_answers(objs, embed(objs), Predictor(b29.CHECKPOINTS))
    os.makedirs(os.path.dirname(results), exist_ok=True)
    with open(results, "w", encoding="utf-8") as f:
        for o, e, (v, errors) in zip(objs, estimates, vision):
            f.write(json.dumps(dict(
                set=o["set"], id=o["id"], name=o["name"], familiar=o["familiar"], true=o["mass"],
                estimator={f"{'size' if s else 'nosize'}_{'old' if p else 'new'}": x for (s, p), x in e.items()},
                direct=v["direct"], photo=v["photo"], errors=errors, **paths(e, v["direct"], v["photo"]))) + "\n")
    print("wrote", results)


def estimate_cost(objs):
    """Dollars for the photo test: image tokens (width x height / 750, at most 1,568) & the token counts B31 & B32
    paid per call: about 330 prompt & schema tokens in, 527 (size given) & 161 (photo only) out."""
    from PIL import Image
    price, total = ledger.PRICES[b29.MODEL], 0.0
    for o in objs:
        with Image.open(o["photo"]) as im:
            tokens = min(im.width * im.height / 750, 1568)
        total += (2 * (tokens + 450) * price["input"] + (527 + 161) * price["output"]) / 1e6
    return total


# ---- 3. scoring ---------------------------------------------------------------------------
def group_of(rec):
    return next(g for g, sets in GROUPS.items() if rec["set"] in sets)


def abs_error(recs, key):
    return np.array([abs(math.log(r[key][0] / r["true"])) for r in recs])


def log_loss(recs, key):
    """Minus the log density of the true ln mass under the stated bell curve: lower is better. It rewards a center
    near the truth & a range as wide as the errors really are, so it judges center & range together."""
    mu, s = np.array([b30.parts(r[key]) for r in recs]).T
    s = np.maximum(s, 1e-3)
    t = np.log([r["true"] for r in recs])
    return 0.5 * ((t - mu) / s) ** 2 + np.log(s) + 0.5 * math.log(2 * math.pi)


def inside(recs, key, z=1.0):
    mu, s = np.array([b30.parts(r[key]) for r in recs]).T
    return np.abs(np.log([r["true"] for r in recs]) - mu) <= z * s


def group_mean(values, groups, draws=DRAWS, seed=0):
    """(estimate, low, high) of the plain average of the group means, with a 95% bootstrap interval that resamples
    objects inside each group. One group: the ordinary paired bootstrap."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    rng, names = np.random.default_rng(seed), sorted(set(groups))
    parts = [values[groups == g] for g in names]
    boot = np.mean([[p[rng.integers(0, len(p), len(p))].mean() for _ in range(draws)] for p in parts], axis=0)
    return float(np.mean([p.mean() for p in parts])), *(float(x) for x in np.percentile(boot, [2.5, 97.5]))


def verdict(low, high, close=CLOSE):
    """The rule for one comparison (new minus old, lower is better)."""
    word = "better" if high < 0 else "worse" if low > 0 else "undecided"
    return word + (f" (& within {close} of each other)" if -close < low and high < close else "")


HEAD = ("| objects | n | ALDE old | new | median old | new | 68% range old | new | 95% range old | new "
        "| log loss old | new | ALDE new - old | log loss new - old |\n|" + "---|" * 14)


def line(name, recs, kind):
    old, new = kind + "_old", kind + "_new"
    groups = [group_of(r) for r in recs]
    eo, en, lo, ln = abs_error(recs, old), abs_error(recs, new), log_loss(recs, old), log_loss(recs, new)
    diffs = ["{:+.3f} [{:+.3f}, {:+.3f}]".format(*group_mean(d, groups)) for d in (en - eo, ln - lo)]
    avg = lambda x: np.mean([np.mean(np.asarray(x)[np.array(groups) == g]) for g in sorted(set(groups))])  # noqa: E731
    cells = [f"{avg(eo):.3f}", f"{avg(en):.3f}", f"{np.median(eo):.3f}", f"{np.median(en):.3f}"]
    cells += [f"{avg(inside(recs, k, z)):.0%}" for z in (1.0, 1.96) for k in (old, new)]
    cells += [f"{avg(lo):.2f}", f"{avg(ln):.2f}"] + diffs
    return f"| {name} | {len(recs)} | " + " | ".join(cells) + " |"


def verdicts(recs, kind, title):
    """The rules' sentences for one question: accuracy (with a warning if one group is clearly worse) & ranges."""
    old, new, groups = kind + "_old", kind + "_new", np.array([group_of(r) for r in recs])
    d = abs_error(recs, new) - abs_error(recs, old)
    out = [f"Verdict, {title}: new is {verdict(*group_mean(d, groups)[1:])}"]
    out += [f"  warning: clearly worse on {g} alone" for g in sorted(set(groups))
            if group_mean(d[groups == g], groups[groups == g])[1] > 0]
    word = verdict(*group_mean(log_loss(recs, new) - log_loss(recs, old), groups)[1:], close=0)
    narrow = [f"{share:.0%} range holds {got:.0%}" for share, z, least in ((.68, 1.0, .60), (.95, 1.96, .90))
              if (got := np.mean([inside(recs, new, z)[groups == g].mean() for g in set(groups)])) < least]
    return out + [f"Ranges, {title}: new is {word}" + (f"; too narrow ({', '.join(narrow)})" if narrow else "")]


def score(recs):
    """The tables & verdicts. Groups weigh the same, whatever their size (docs/b36_rules.md)."""
    usable = [r for r in recs if all(b30.valid(r[k]) for k in ("size_old", "size_new", "nosize_old", "nosize_new"))]
    failed = sum(bool(r["errors"]) for r in usable)
    out = [f"{len(usable)} of {len(recs)} objects scored; {failed} of them with a failed vision call "
           "(both paths then fall back as they do live)."]
    for kind, title in (("size", "Size given (primary)"), ("nosize", "Size not given")):
        out += ["", title, HEAD, line("**all, both groups weighing the same**", usable, kind)]
        subsets = [(g, [r for r in usable if group_of(r) == g]) for g in GROUPS]
        subsets += [("  " + s, [r for r in usable if r["set"] == s]) for s in ("arc", "asos")]
        subsets += [("familiar photo", [r for r in usable if r["familiar"]]),
                    ("unfamiliar photo", [r for r in usable if not r["familiar"]])]
        out += [line(name, sub, kind) for name, sub in subsets if len(sub) > 1]
        out += [""] + verdicts(usable, kind, title.lower())
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--select", action="store_true", help="rebuild the object list (free)")
    ap.add_argument("--estimate", action="store_true", help="what the paid run would cost (free)")
    ap.add_argument("--yes-spend", action="store_true", help="allow paid calls")
    ap.add_argument("--limit", type=int, help="cost check on this many objects")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.select:
        select()
    elif a.estimate:
        objs = items()
        print(f"{len(objs)} objects, 2 vision calls each: about ${estimate_cost(objs):.2f}")
    elif a.score:
        with open(RESULTS, encoding="utf-8") as f:
            print(score([json.loads(x) for x in f]))
    else:
        run(a.limit, a.yes_spend)


if __name__ == "__main__":
    main()
