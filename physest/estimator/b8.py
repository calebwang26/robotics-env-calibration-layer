"""B8: does the photo model guess an object's weight better when it is also shown similar objects with known weights?

Result (RESULTS.md, B8): yes for museum pieces, not shown for products, so nothing in the live path uses this.
Rules, fixed before any paid call: docs/b8_rules.md. Three arms, same object, photo, size & model (Haiku):
  A  today's prompt (b29.DIRECT_PROMPT), unchanged
  B  the same + 5 similar objects (name, size, weight), called anchors here
  C  the same + 5 unrelated objects of the same sizes & sources, in the same words

What is here, in the order it runs:
  load_pool()     every object that may serve as an anchor: ABO shop listings & the small weighed sets
  similar()       the 5 anchors of arm B; unrelated() the 5 of arm C; allowed() the leakage rules for both
  select()        the test objects (labels & photos: physest/datasets/weighed_b8.py) & their anchors, frozen in
                  docs/b8_objects.csv. Never looks at a guess
  Meter           a client wrapper that refuses any call that could take B8 past the spending cap
  run()           the vision answers (cached, ledgered, resumable), the estimator & the combined guess
  score()         the comparisons & verdicts of the rules, & the two baselines that need no model call

Run:  uv run python -m physest.estimator.b8 --select                                      (free; rebuilds the list)
      uv run python -m physest.estimator.b8 --estimate                                    (free; itemised cost)
      uv run python -m physest.estimator.b8                                               (free; dry run: what is missing)
      uv run --env-file <repo .env> python -m physest.estimator.b8 --yes-spend --limit 6  (cost check)
      uv run --env-file <repo .env> python -m physest.estimator.b8 --yes-spend            (once; resumes if stopped)
      uv run python -m physest.estimator.b8 --score
"""
import argparse
import csv
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from physest.datasets import weighed_b8 as wb
from physest.datasets import weighed_fresh as fresh
from physest.estimator import b29, b30, b36
from physest.search import ledger
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text

LIST = os.path.join("docs", "b8_objects.csv")
OUT = wb.DEFAULT_DIR
RESULTS = os.path.join(OUT, "results.jsonl")
EMBEDDINGS = os.path.join(OUT, "embeddings.npz")
CACHE_DIR = os.path.join(OUT, "api_cache")   # B8's own cache, so its ledger holds B8's spending & nothing else
ARMS = ("A", "B", "C")
K = 5                                    # anchors per object
SIZE_PULL = 0.035                        # a factor e in volume costs as much as 0.035 of photo-to-name similarity
NEAR_COPY = 0.9                          # the near-copy rule of B31, B32 & B36
SAME_SIDES = 0.10                        # all three sides within 10%: may be the same product or its color variant
SAME_NAME = 0.95                         # two anchors with names this alike are variants of one product
SEED = 8
PER_SET = 300
MAX_PER_NAME = 25                        # test objects of one museum name
CAP_USD = 2.00                           # hard cap on everything B8 ever spends (its own ledger)
CLOSE = b36.CLOSE
GROUPS = {"products": ("stow",), "museum": ("met2",)}
ENGLISH = ("amazon.com", "amazon.co.uk", "amazon.ca", "amazon.com.au", "amazon.in")
KIND = {"abo": "shop", "hilo": "weighed", "household": "weighed", "arc": "weighed", "asos": "weighed",
        "met": "museum", "met2": "museum"}

JUNK = re.compile(r"\btest\d*\b|dummy", re.I)   # ABO holds a few hundred made-up listings ("Global Macro Test2-41")

ANCHOR_TEXT = """

For reference, here are {n} other objects whose size & weight are known. None of them is the object in the photo, & they may or may not be similar to it. Use them only as far as they help.
{lines}"""


# ---- 1. the anchor pool -------------------------------------------------------------------
def short(name, limit=90):
    name = re.sub(r"\s+", " ", name).strip()
    return name if len(name) <= limit else name[:limit].rsplit(" ", 1)[0]


class Pool:
    """Objects with a name, size, weight, photo embedding v & (for choosing) name embedding t. SigLIP 2 puts photos &
    texts in one space, so a photo can be compared with a name directly."""

    def __init__(self, items, vectors, names=None):
        from physest.estimator.familiarity import unit
        self.items, self.v = items, unit(np.asarray(vectors, np.float32))
        self.t = None if names is None else unit(np.asarray(names, np.float32))
        self.volume = np.log([math.prod(o["dims"]) for o in items])
        self.sides = np.log(np.sort([o["dims"] for o in items], axis=1))
        self.kind = np.array([KIND[o["set"]] for o in items])
        self.at = {(o["set"], o["id"]): i for i, o in enumerate(items)}
        self.numbers = [accession(o.get("number", "")) for o in items]


def accession(number):
    """'04.3.196a' -> (('04', '3'), 196): the museum's lot & the place in it. Pairs sit next to each other."""
    m = re.match(r"^(.*?)[.\-](\d+)\D*$", number)
    return (m[1], int(m[2])) if m else None


def embed_names(names, path=os.path.join(OUT, "names.npz")):
    """One SigLIP 2 text embedding per name, cached; a changed list of names is embedded again."""
    if os.path.exists(path):
        z = np.load(path)
        if z["names"].tolist() == names:
            return z["emb"]
    emb = b29.embed_texts(names)
    np.savez(path, names=np.array(names), emb=emb)
    return emb


def load_pool(exclude=(), names=False):
    """ABO's English shop listings, HILO, the image2mass household set, B36's objects & the Met objects not in the
    test. image2mass's shop products have no names & Physics 101 & VisPhysQuant no box, so they cannot serve."""
    from physest.datasets import hilo, image2mass_household
    from physest.datasets.abo import read_csv
    from physest.estimator.embed import load_embeddings
    exclude, items, vecs = set(exclude), [], []

    def add(set_, id_, name, dims, mass, vec, **more):
        if (set_, id_) not in exclude and vec is not None and name.strip():
            items.append(dict(set=set_, id=id_, name=short(name), dims=[float(d) for d in dims], mass=float(mass), **more))
            vecs.append(vec)

    e = load_embeddings(os.path.join("data", "abo", "embeddings", "google__siglip2-base-patch16-224.npz"))
    for r in read_csv(b29.ABO_CSV):
        if r["domain_name"] in ENGLISH and not JUNK.search(r["name"]):
            add("abo", r["item_id"], r["name"], [r[k] for k in ("length_m", "width_m", "height_m")], r["weight_kg"],
                e.get(r["item_id"]))
    for name, module in (("hilo", hilo), ("household", image2mass_household)):
        e = load_embeddings(os.path.join(module.DEFAULT_DIR, "embeddings", "full.npz"))
        for r in module.load():
            if r.info.get("multipack") != "True":           # a pack's weight may be of one piece or of all
                key = next((k for k in (r.object_id, r.object_id + "_1") if k in e), None)
                add(name, r.object_id, r.label or r.object_id, [r.values[f"size_{a}_m"] for a in "xyz"],
                    r.values["mass"], e.get(key))
    e = load_embeddings(b36.EMBEDDINGS)
    with open(os.path.join(OUT, "met_numbers.json"), encoding="utf-8") as f:
        numbers = json.load(f)
    for o in fresh.load():
        if o["id"] not in b36.BAD_PHOTO:
            add(o["set"], o["id"], described(o), o["dims"], o["mass"], e.get(f"{o['set']}/{o['id']}"),
                number=numbers.get(o["id"], ""))
    e = load_embeddings(EMBEDDINGS)
    for o in wb.load():
        if o["set"] == "met2":
            add("met2", o["id"], described(o), o["dims"], o["mass"], e.get(f"met2/{o['id']}"), number=o["number"])
    return Pool(items, vecs, embed_names([o["name"] for o in items]) if names else None)


def described(o):
    return f"{o['name']}, {o['material'].lower()}" if o.get("material") else o["name"]


# ---- 2. choosing anchors ------------------------------------------------------------------
def allowed(obj, vec, pool):
    """(mask, match). False for anything that may be the object itself or a variant of it: the same id, a photo 0.9
    similar, all three sides within 10%, or a museum piece at most 5 numbers away in the same lot (pairs, sets).
    The object's own weight is never looked at: using it to drop anchors would tell the model something.
    match: how well each pool object's NAME fits the test object's photo. Photo against photo was tried first &
    rejected: for the robot-cell photos it finds photos of the same style, not objects of the same kind."""
    vec = vec / np.linalg.norm(vec)
    ok = (pool.v @ vec < NEAR_COPY) & (
        np.abs(pool.sides - np.log(np.sort(obj["dims"]))).max(axis=1) > math.log(1 + SAME_SIDES))
    i = pool.at.get((obj["set"], obj["id"]))
    if i is not None:
        ok[i] = False
    mine = accession(obj.get("number", ""))
    if mine:
        ok &= [n is None or n[0] != mine[0] or abs(n[1] - mine[1]) > 5 for n in pool.numbers]
    return ok, pool.t @ vec


def similar(obj, vec, pool, k=K):
    """Arm B: the k best by name match minus SIZE_PULL x |ln volume ratio|, no two of them variants of each other."""
    ok, match = allowed(obj, vec, pool)
    rank = np.where(ok, match - SIZE_PULL * np.abs(pool.volume - math.log(math.prod(obj["dims"]))), -np.inf)
    out = []
    for i in np.argsort(-rank, kind="stable"):
        if len(out) == k or rank[i] == -np.inf:
            break
        if not out or ((pool.v[out] @ pool.v[i]).max() < NEAR_COPY and (pool.t[out] @ pool.t[i]).max() < SAME_NAME):
            out.append(int(i))
    return out, match


def unrelated(obj, vec, pool, anchors, rng):
    """Arm C: for each anchor of arm B one object from the same kind of source & of about the same volume (within
    20%, else the nearest), drawn at random from those in the lower half of that source both by name match & by photo
    similarity (by name alone a "cabasset" passed as unrelated to a helmet). So B & C carry the same kind of weights
    for the same sizes, & differ in what the objects are."""
    ok, match = allowed(obj, vec, pool)
    look = pool.v @ (vec / np.linalg.norm(vec))
    out = []
    for a in anchors:
        same = pool.kind == pool.kind[a]
        far = ok & same & (match <= np.median(match[same])) & (look <= np.median(look[same]))
        far[out] = False
        gap = np.where(far, np.abs(pool.volume - pool.volume[a]), np.inf)
        near = np.flatnonzero(gap <= math.log(1.2))
        out.append(int(rng.choice(near)) if len(near) else int(np.argmin(gap)))
    return out


# ---- 3. the test objects ------------------------------------------------------------------
def embed(items, encoder=None):
    """{(set, id): photo embedding}, cached in data/b8."""
    from physest.estimator.embed import Encoder, load_embeddings, save_embeddings
    have = load_embeddings(EMBEDDINGS)
    todo = [o for o in items if f"{o['set']}/{o['id']}" not in have]
    if todo:
        new = (encoder or Encoder()).encode([o["photo"] for o in todo])
        have.update({f"{o['set']}/{o['id']}": e for o, e in zip(todo, new)})
        save_embeddings(EMBEDDINGS, have)
    return {(o["set"], o["id"]): have[f"{o['set']}/{o['id']}"] for o in items}


def pick(items, vectors, used_similarity, bad=(), n=PER_SET, max_per_name=MAX_PER_NAME, seed=SEED):
    """(kept, {reason: count}): in a shuffled order, drop bad photos, near-copies of photos used before or already
    kept, & more than max_per_name of one museum name; stop at n."""
    from physest.estimator.familiarity import unit
    v, kept, why, names = unit(vectors), [], {}, {}
    for i in np.random.default_rng(seed).permutation(len(items)):
        o, reason = items[i], None
        if (o["set"], o["id"]) in bad:
            reason = "photo or record"
        elif used_similarity[i] >= NEAR_COPY:
            reason = "near-copy of a photo already used"
        elif kept and (v[kept] @ v[i]).max() >= NEAR_COPY:
            reason = "near-copy inside the list"
        elif o["name"] and names.get(o["name"], 0) >= max_per_name:
            reason = f"more than {max_per_name} of one name"
        elif len(kept) == n:
            reason = "not needed"
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        kept.append(i)
        names[o["name"]] = names.get(o["name"], 0) + 1
    return sorted((items[i] for i in kept), key=lambda o: o["id"]), why


def key(o):
    return f"{o['set']}/{o['id']}"


def select():
    """Choose the test objects, then their anchors from everything else, & write LIST (ids & names only)."""
    from physest.estimator.embed import load_embeddings
    from physest.estimator.familiarity import Familiarity
    items = wb.load()
    vectors = embed(items)
    used = [np.stack(list(load_embeddings(p).values())) for _, p in b36.USED]
    used.append(np.stack(list(load_embeddings(b36.EMBEDDINGS).values())))
    bad = {(s, i) for s, ids in BAD_PHOTO.items() for i in ids}
    bad |= {(o["set"], o["id"]) for o in items if HILT_ONLY.search(o["name"])}
    chosen = []
    for name in ("stow", "met2"):
        sub = [o for o in items if o["set"] == name]
        vec = np.stack([vectors[o["set"], o["id"]] for o in sub])
        kept, why = pick(sub, vec, np.max([b36.nearest(vec, u) for u in used], axis=0), bad)
        print(f"{name}: {len(kept)} of {len(sub)}; dropped {why}")
        chosen += kept
    pool = load_pool({(o["set"], o["id"]) for o in chosen} | bad, names=True)
    check = Familiarity.load(os.path.join(b29.CHECKPOINTS, "familiarity"))
    weight = check.weight(check.similarity(np.stack([vectors[o["set"], o["id"]] for o in chosen])))
    with open(LIST, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["set", "id", "name", "familiar", "nearest", "similar", "unrelated"])
        for n, o in enumerate(chosen):
            vec = vectors[o["set"], o["id"]]
            b, match = similar(o, vec, pool)
            c = unrelated(o, vec, pool, b, np.random.default_rng([SEED, n]))
            out.writerow([o["set"], o["id"], o["name"], int(weight[n] >= 1), f"{match[b].max():.3f}",
                          " ".join(key(pool.items[i]) for i in b), " ".join(key(pool.items[i]) for i in c)])
    print(f"wrote {LIST}: {len(chosen)} objects, anchors from a pool of {len(pool.items)}")


# Looked at by eye before any guess: the photo does not show one whole object. In met2 pairs, sets & broken vessels, a
# whole armor instead of its helmet; in stow a worker's hand in the picture.
BAD_PHOTO = {"stow": ("run_4077a99521",), "met2": tuple("""
    1032 22052 22980 22981 23129 27272 189810 202946 202947 202948 202949 202953 204014 206600
    444594 445004 446159 447024 447025 450298 450305 450313 450775 450798 452938 770982 834036
    898967""".split())}
HILT_ONLY = re.compile(r"rapier|sword", re.I)   # the museum mostly photographed only the hilt of these


def test_objects(path=LIST):
    """The frozen list with labels, photos & both anchor lists; anything missing on disk is an error."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    have = {key(o): o for o in wb.load()}
    pool = load_pool()
    known = {key(o): o for o in pool.items}
    out = []
    for r in rows:
        k = f"{r['set']}/{r['id']}"
        anchors = {arm: r[col].split(" ") for arm, col in (("B", "similar"), ("C", "unrelated"))}
        missing = [x for x in [k] if x not in have] + [x for v in anchors.values() for x in v if x not in known]
        if missing:
            raise FileNotFoundError(f"{missing[0]} is in {path} but not on disk; see physest/datasets/weighed_b8.py")
        out.append(dict(have[k], familiar=r["familiar"] == "1", nearest=float(r["nearest"]),
                        anchors={arm: [known[x] for x in v] for arm, v in anchors.items()}))
    return out


# ---- 4. the prompts & the paid calls ------------------------------------------------------
def grams_or_kg(kg):
    """Three significant digits, always in kg, as the prompt asks for kg."""
    return f"{float(f'{kg:.3g}'):.10g}"


def anchor_line(a):
    x, y, z = (100 * d for d in a["dims"])
    return f"- {a['name']}: {x:.1f} x {y:.1f} x {z:.1f} cm, {grams_or_kg(a['mass'])} kg"


def request(arm, obj, max_tokens=600):
    """Arm A is b29's request, byte for byte. B & C add the same words with different objects."""
    req = b29.build_request("direct", obj["photo"], obj["dims"], max_tokens)
    if arm != "A":
        anchors = obj["anchors"][arm]
        req["messages"][0]["content"][1]["text"] += ANCHOR_TEXT.format(
            n=len(anchors), lines="\n".join(anchor_line(a) for a in anchors))
    return req


class SpendCap(RuntimeError):
    """The next call could take B8 past its cap."""


class Meter:
    """An API client that keeps B8 under its cap, whatever happens.

    Before a call the most it could cost (longest answer, largest photo) is set aside; if what is spent, set aside &
    this do not fit under the cap, the call is not made. Afterwards the real usage replaces it. What earlier runs
    spent is read from the ledger, so stopping & restarting does not reset the cap. The SDK's own silent retries
    are off: a refused request (429, 5xx) is free & tried again here; one that broke off without an answer is counted
    at its full reserve, since it may have been billed, & written to the ledger as step "b8_lost"."""

    def __init__(self, cache_dir, cap=CAP_USD, client=None, tries=4, pause=2.0):
        self.messages, self.cap, self.tries, self.pause = self, cap, tries, pause
        self.client, self.lock, self.cache_dir = client, threading.Lock(), cache_dir
        self.spent, self.held = ledger.total(cache_dir)["cost_usd"], 0.0

    @staticmethod
    def most_usage(req):
        text = "".join(b.get("text", "") for b in req["messages"][0]["content"])
        return dict(input_tokens=2600 + 600 + math.ceil(len(text) / 2), output_tokens=req["max_tokens"])

    @classmethod
    def most(cls, req):
        return ledger.cost_usd(req["model"], ledger.usage_fields(cls.most_usage(req)))

    def _api(self):
        with self.lock:
            if self.client is None:
                import anthropic
                self.client = anthropic.Anthropic(max_retries=0, timeout=120)
            return self.client

    def create(self, **req):
        api, worst = self._api(), self.most(req)
        for attempt in range(self.tries):
            with self.lock:
                if self.spent + self.held + worst > self.cap:
                    raise SpendCap(f"${self.spent:.4f} spent & ${self.held:.4f} under way; one more call could pass "
                                   f"the ${self.cap:.2f} cap. Answers so far are saved")
                self.held += worst
            cost = worst
            try:
                got = api.messages.create(**req)
                usage = got.get("usage") if isinstance(got, dict) else got.usage.model_dump()
                cost = ledger.cost_usd(req["model"], ledger.usage_fields(usage))
                return got
            except Exception as e:      # noqa: BLE001  every kind is either tried again or raised
                status = getattr(e, "status_code", None)
                if status is not None:
                    cost = 0.0
                else:
                    ledger.record(self.cache_dir, "b8_lost", req["model"], self.most_usage(req))
                if attempt == self.tries - 1 or (status is not None and status != 429 and status < 500):
                    raise
            finally:
                with self.lock:
                    self.held -= worst
                    self.spent += cost
            time.sleep(self.pause * 2 ** attempt)


def ask(arm, obj, cache, client=None, repeat=0):
    """[mass, low, high] for one arm. The same second try as today: a cut-off or unreadable answer is asked again
    with a longer limit (b29.ask)."""
    err = ""
    for max_tokens in (600, 3000):
        record, _ = call_claude(f"b8_{arm}{repeat}", request(arm, obj, max_tokens), cache, client)
        try:
            d = json.loads(final_text(record["response"]))
            out = [float(d[k]) for k in ("mass_kg", "low_kg", "high_kg")]
            if b30.valid(out):
                return out
            err = f"unusable numbers {out}"
        except (ValueError, KeyError, TypeError) as e:
            err = f"{type(e).__name__}: {e}"
    raise ValueError(err[:200])


def answers(obj, cache, client=None, repeats=1):
    """({arm: [answer or None per repeat]}, [errors]). The arms are asked one after the other, so a change on the
    server's side in the middle of the run hits all three alike."""
    out, errors = {a: [] for a in ARMS}, []
    for r in range(repeats):
        for arm in ARMS:
            try:
                out[arm].append(ask(arm, obj, cache, client, r))
            except SpendCap:
                raise
            except Exception as e:      # noqa: BLE001  counted & reported; the estimator stands in, as it does live
                out[arm].append(None)
                errors.append(f"{arm}{r} {type(e).__name__}: {e}"[:200])
    return out, errors


def baselines(anchors, dims):
    """No model call: the anchors' median weight, & their median density times the object's box volume."""
    kg = [a["mass"] for a in anchors]
    density = [a["mass"] / math.prod(a["dims"]) for a in anchors]
    return dict(median_mass=float(np.median(kg)), median_density=float(np.median(density)) * math.prod(dims))


def estimator_answers(objs, predictor):
    """(median, low, high) per object from today's live estimator, size given."""
    vectors = embed(objs)
    rows = [dict(item_id=key(o), product_type="", length_m=o["dims"][0], width_m=o["dims"][1], height_m=o["dims"][2])
            for o in objs]
    mu, sigma, _, _ = predictor.predict_rows(rows, {key(o): vectors[o["set"], o["id"]] for o in objs}, True)
    return [b30.to_answer(float(m), float(s)) for m, s in zip(mu, sigma)]


def record(obj, est, got, errors):
    """One result line. guess = the vision answer (the estimator's if the call failed), combined = the live C1."""
    return dict(set=obj["set"], id=obj["id"], name=obj["name"], familiar=obj["familiar"], nearest=obj["nearest"],
                true=obj["mass"], estimator=est, errors=errors,
                guess={a: [g or est for g in got[a]] for a in ARMS},
                combined={a: [b30.combine_live(est, g)[0] for g in got[a]] for a in ARMS},
                baseline={a: baselines(obj["anchors"][a], obj["dims"]) for a in ("B", "C")})


def run(limit=None, spend=False, repeats=1, workers=4, client=None, cache_dir=CACHE_DIR, results=RESULTS, cap=CAP_USD):
    objs = test_objects()
    chosen = b36.spread_sample(objs, limit) if limit else objs
    cache = Cache(cache_dir, offline=not spend)
    before = len(ledger.read(cache_dir))
    if not spend:
        missing = sum(cache.get(f"b8_{a}{r}", b29.MODEL, _inputs(a, o)) is None
                      for o in chosen for a in ARMS for r in range(repeats))
        if missing:
            print(f"dry run, nothing sent: {len(chosen)} objects x {len(ARMS)} arms x {repeats} = "
                  f"{len(chosen) * len(ARMS) * repeats} answers wanted, {missing} not in the cache")
            return
    meter = Meter(cache_dir, cap, client)
    stop = None
    with ThreadPoolExecutor(workers) as ex:
        jobs = [ex.submit(answers, o, cache, meter, repeats) for o in chosen]
        try:
            got = [j.result() for j in jobs]
        except SpendCap as e:
            stop = e
            for j in jobs:
                j.cancel()
    spent = ledger.total(cache_dir, since=before)
    print("this run's API spend:", ledger.format_total(spent))
    if stop:
        raise SystemExit(f"stopped by the cap: {stop}")
    if limit:
        print(f"full run ({len(objs)} objects) about ${spent['cost_usd'] / len(chosen) * len(objs):.2f}; "
              f"failed: {[e for _, errors in got for e in errors]}")
        return
    from physest.estimator.predict import Predictor
    est = estimator_answers(objs, Predictor(b29.CHECKPOINTS))
    os.makedirs(os.path.dirname(results), exist_ok=True)
    with open(results, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(record(o, e, g, errors)) + "\n" for o, e, (g, errors) in zip(objs, est, got))
    print("wrote", results)


def _inputs(arm, obj):
    from physest.search.llm import redact_images
    return redact_images(request(arm, obj))


# ---- 5. cost -------------------------------------------------------------------------------
# Haiku per answer to today's prompt, from B36's saved run (462 requests for 380 objects): a least-squares fit gives
# 448 tokens in + 1 per 745 photo pixels (at most 15 tokens off); 387 tokens out per request; 82 second tries.
B36_TEXT_IN, B36_OUT, B36_TRIES, PIXELS_PER_TOKEN = 448, 387, 462 / 380, 745
CHARS_PER_TOKEN = 2.5                    # numbers & names split into more tokens than prose (about 4); checked low


def photo_tokens(path):
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return w * h / PIXELS_PER_TOKEN


def estimate_cost(objs, repeats=1):
    """[(arm, dollars expected, dollars at worst)]. Worst: every answer needs both tries & fills them to the limit."""
    price, out = ledger.PRICES[b29.MODEL], []
    for arm in ARMS:
        usual = worst = 0.0
        for o in objs:
            extra = 0 if arm == "A" else len(ANCHOR_TEXT) + sum(len(anchor_line(a)) for a in o["anchors"][arm])
            tokens = photo_tokens(o["photo"]) + B36_TEXT_IN + extra / CHARS_PER_TOKEN
            usual += B36_TRIES * (tokens * price["input"] + B36_OUT * price["output"]) / 1e6
            worst += (2 * tokens * price["input"] + 3600 * price["output"]) / 1e6
        out.append((arm, usual * repeats, worst * repeats))
    return out


# ---- 6. scoring ----------------------------------------------------------------------------
def group_of(rec):
    return next(g for g, sets in GROUPS.items() if rec["set"] in sets)


def errors_of(recs, what, arm):
    """|ln(guess / true)| per object; with repeats, the mean over them (the error of ONE call, as used live)."""
    if what in ("median_mass", "median_density"):
        return np.array([abs(math.log(r["baseline"][arm][what] / r["true"])) for r in recs])
    if what == "estimator":
        return np.array([abs(math.log(r["estimator"][0] / r["true"])) for r in recs])
    return np.array([np.mean([abs(math.log(g[0] / r["true"])) for g in r[what][arm]]) for r in recs])


def compare(recs, x, y, draws=b36.DRAWS):
    """Mean of x - y, both groups weighing the same, with the paired 95% interval. x & y: (what, arm)."""
    d = errors_of(recs, *x) - errors_of(recs, *y)
    return b36.group_mean(d, [group_of(r) for r in recs], draws)


def verdict(recs, draws=b36.DRAWS):
    """The rules' conclusion from the two comparisons of the vision guess, & whether to use it live."""
    ba, bc = (compare(recs, ("guess", "B"), ("guess", other), draws) for other in "AC")
    if ba[2] < 0 and bc[2] < 0:
        word = "similar anchors help, & it is their similarity that helps"
    elif ba[2] < 0:
        word = "similar anchors help, but unrelated weights cannot be shown to help less"
    elif ba[1] > 0:
        word = "similar anchors hurt"
    elif -CLOSE < ba[1] and ba[2] < CLOSE:
        word = "no difference that matters"
    else:
        word = "undecided"
    out = [f"Verdict: {word}"]
    for g in GROUPS:
        sub = [r for r in recs if group_of(r) == g]
        if len(sub) > 1 and compare(sub, ("guess", "B"), ("guess", "A"), draws)[1] > 0:
            out.append(f"  warning: clearly worse on {g} alone")
    c = compare(recs, ("combined", "B"), ("combined", "A"), draws)
    live = ba[2] < 0 and c[2] < 0 and c[0] <= -CLOSE
    out.append(f"Live use: {'worth building' if live else 'not supported'} (combined guess, B - A: "
               f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]; needs its whole interval below 0 & at least {CLOSE} gained)")
    return out


ROWS = (("vision guess", "guess", "ABC"), ("combined guess", "combined", "ABC"),
        ("anchors' median weight", "median_mass", "BC"), ("anchors' median density x volume", "median_density", "BC"))
PAIRS = (("PRIMARY: vision guess, B - A", ("guess", "B"), ("guess", "A")),
         ("SECOND: vision guess, B - C", ("guess", "B"), ("guess", "C")),
         ("vision guess, C - A", ("guess", "C"), ("guess", "A")),
         ("combined guess, B - A", ("combined", "B"), ("combined", "A")),
         ("combined guess, B - C", ("combined", "B"), ("combined", "C")),
         ("vision guess B - its anchors' density x volume", ("guess", "B"), ("median_density", "B")))


def subsets(recs):
    out = [("**all, both groups weighing the same**", recs)]
    out += [(g, [r for r in recs if group_of(r) == g]) for g in GROUPS]
    middle = {g: np.median([r["nearest"] for r in recs if group_of(r) == g] or [0]) for g in GROUPS}
    out += [("closer anchors (better half of each group)", [r for r in recs if r["nearest"] >= middle[group_of(r)]]),
            ("poorer anchors (other half)", [r for r in recs if r["nearest"] < middle[group_of(r)]]),
            ("familiar photo", [r for r in recs if r["familiar"]]),
            ("unfamiliar photo", [r for r in recs if not r["familiar"]])]
    return [(n, s) for n, s in out if len(s) > 1]


def score(recs, draws=b36.DRAWS):
    lines = [f"{len(recs)} objects, all scored; failed vision answers (the estimator stands in): "
             f"{ {a: sum(e.startswith(a) for r in recs for e in r['errors']) for a in ARMS} }", "",
             "| mean abs log error | A | B similar | C unrelated |", "|---|---|---|---|"]

    def avg(what, arm):
        e, g = errors_of(recs, what, arm), np.array([group_of(r) for r in recs])
        return f"{np.mean([e[g == x].mean() for x in set(g)]):.3f}"
    for name, what, arms in ROWS:
        lines.append(f"| {name} | " + " | ".join(avg(what, a) if a in arms else "" for a in ARMS) + " |")
    lines += [f"| estimator alone | {avg('estimator', 'A')} | | |", ""]
    lines += ["| objects | n | " + " | ".join(p[0] for p in PAIRS) + " |", "|" + "---|" * (len(PAIRS) + 2)]
    for name, sub in subsets(recs):
        cells = ["{:+.3f} [{:+.3f}, {:+.3f}]".format(*compare(sub, x, y, draws)) for _, x, y in PAIRS]
        lines.append(f"| {name} | {len(sub)} | " + " | ".join(cells) + " |")
    lines.append("")
    for g in GROUPS:
        sub = [r for r in recs if group_of(r) == g]
        if sub:
            near = [r["nearest"] for r in sub]
            hit = np.mean(errors_of(sub, "median_density", "B") < math.log(1.5))
            lines.append(f"Anchor quality, {g}: name match of the best anchor, median {np.median(near):.3f} (10% to 90%: "
                         f"{np.percentile(near, 10):.3f} to {np.percentile(near, 90):.3f}); the anchors' density gets "
                         f"within a factor 1.5 for {hit:.0%}")
    lines.append("")
    return "\n".join(lines + verdict(recs, draws))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--select", action="store_true", help="rebuild the object & anchor list (free)")
    ap.add_argument("--estimate", action="store_true", help="what the paid run would cost (free)")
    ap.add_argument("--yes-spend", action="store_true", help="allow paid calls")
    ap.add_argument("--limit", type=int, help="cost check on this many objects")
    ap.add_argument("--repeats", type=int, default=1, help="answers per object & arm")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.select:
        select()
    elif a.estimate:
        objs = test_objects()
        rows = estimate_cost(objs, a.repeats)
        for arm, usual, worst in rows:
            print(f"arm {arm}: ${usual:.3f} (${usual / len(objs) / a.repeats:.6f} an answer), at worst ${worst:.2f}")
        print(f"{len(objs)} objects, {a.repeats} per arm: ${sum(r[1] for r in rows):.2f}, at worst "
              f"${sum(r[2] for r in rows):.2f}; hard cap ${CAP_USD:.2f}")
    elif a.score:
        with open(RESULTS, encoding="utf-8") as f:
            print(score([json.loads(x) for x in f]))
    else:
        run(a.limit, a.yes_spend, a.repeats)


if __name__ == "__main__":
    main()
