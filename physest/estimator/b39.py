"""B39, step 2: can the model's direct friction guess beat "0.20 for everything"?

Rules, fixed before any call: docs/b39_rules.md. The model gets two names ("mug, ceramic" on "granite"), & for IDPP
also a photo, & answers with a kinetic friction coefficient & a range. The names regression & the measured values
come from step 1 (eval/answer_keys/friction_b39.py). The held-out pairs are not in this file: they are only added if
the gate is passed.

    uv run python -m physest.estimator.b39 --estimate                              (free)
    uv run --env-file <repo .env> python -m physest.estimator.b39 --parse-test     (5 made-up pairs)
    uv run --env-file <repo .env> python -m physest.estimator.b39 --yes-spend      (once: names, photos, memory check)
    uv run python -m physest.estimator.b39 --score                                 (free: the gate)

Every paid call goes through b8.Meter, which sets aside the most a call can cost before it is made & refuses it if
the $1 cap could be passed.
"""

import argparse
import glob
import json
import math
import os

import numpy as np

from eval.answer_keys import friction_b39 as step1
from physest.estimator import b8, b29
from physest.search import ledger
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text

MODEL = b29.MODEL
CAP_USD = 1.00
CACHE_DIR = os.path.join("data", "b39_step2", "api_cache")
RESULTS = os.path.join("data", "b39_step2", "answers.json")
FRAMES = os.path.join("data", "idpp_frames")
CONSTANT = 0.20
SEED, MEMORY_PAIRS, MEMORY_CLOSE, MEMORY_LIMIT = 39, 20, 0.02, 5

PROMPT = """How slippery is this contact? An object slides across a flat, level, dry surface in an ordinary room.
Object: {object}
Surface: {surface}
Estimate the kinetic (sliding) friction coefficient between the two: the sideways force that keeps the object sliding slowly, divided by its weight.
Think about what the part of the object that touches the surface is really made of, its finish & how hard it is. Everyday things are not the clean lab samples of handbook tables.
Give your best estimate as middle, & a range low to high that you are about 68% sure (roughly two chances in three) contains the true value."""
PHOTO_LINE = "\nThe photo shows this object on this surface."
SCHEMA = {
    "type": "object",
    "properties": {"contact": {"type": "string"}, "low": {"type": "number"}, "middle": {"type": "number"},
                   "high": {"type": "number"}},
    "required": ["contact", "low", "middle", "high"], "additionalProperties": False}

MEMORY_PROMPT = """The paper "Benchmarking Grasping and Manipulation: Properties of the Objects of Daily Living" (Matheus & Dollar, IROS 2010) lists measured static friction coefficients of household objects on common surfaces.
Which value does it give for the object "{object}" on the surface "{surface}"?
Answer from memory with the number as printed. If you do not remember it, still give your best guess & set remembered to false."""
MEMORY_SCHEMA = {
    "type": "object", "properties": {"value": {"type": "number"}, "remembered": {"type": "boolean"}},
    "required": ["value", "remembered"], "additionalProperties": False}

# The sources' own words, where step 1's short labels say less than the source does.
WORDS = {
    ("yale", "surface"): {"veneer": "birch wood veneer", "linoleum": "furniture linoleum"},
    ("idpp", "object"): {"disk": "plastic disk", "lego": "plastic LEGO brick", "paper-box": "paper box",
                         "pencil-box": "metal pencil box", "wooden-box": "wooden box"},
    ("idpp", "surface"): {"gray-towel": "gray towel", "red-towel": "red towel", "kitchen-paper": "kitchen paper",
                          "plastic-paperboard": "cardboard", "table": "wooden table", "table-cloth": "tablecloth"},
    ("nerf2physics", "surface"): {"gray_mat": "gray mat", "carpet (in drawer scene)": "carpet",
                                  "table (in gray_mat scene)": "table"},
}
MADE_UP = (("rubber duck", "bathroom tile"), ("steel spoon", "glass shelf"), ("cardboard shoe box", "carpet"),
           ("wooden spoon", "marble counter"), ("silicone oven mitt", "plastic tray"))


def words(source, role, name):
    return WORDS.get((source, role), {}).get(name, name)


def request(obj, surface, photo=None, max_tokens=600):
    text = PROMPT.format(object=obj, surface=surface) + (PHOTO_LINE if photo else "")
    content = ([b29.photo_block(photo)] if photo else []) + [{"type": "text", "text": text}]
    return {"model": MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}],
            "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}


def memory_request(obj, surface, max_tokens=600):
    return {"model": MODEL, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": MEMORY_PROMPT.format(object=obj, surface=surface)}]}],
            "output_config": {"format": {"type": "json_schema", "schema": MEMORY_SCHEMA}}}


def ask(step, build, check, cache, client=None):
    """The parsed answer; asked once more with a longer limit if it is cut off or unusable. None if both fail."""
    for max_tokens in (600, 3000):
        record, _ = call_claude(step, build(max_tokens), cache, client)
        try:
            d = json.loads(final_text(record["response"]))
            if check(d):
                return d
        except (ValueError, KeyError, TypeError):
            pass
    return None


def usable(d):
    return 0 < d["low"] <= d["middle"] <= d["high"]


def photo_of(row):
    """The last frame of the pair's first released clip (the object at rest on the surface), or None."""
    found = sorted(glob.glob(os.path.join(FRAMES, f"{row.object}_{row.surface}_c*.jpg"))) if row.source == "idpp" else []
    return found[0] if found else None


def memory_rows(rows):
    yale = [r for r in rows if r.source == "yale"]
    return [yale[i] for i in sorted(np.random.default_rng(SEED).choice(len(yale), MEMORY_PAIRS, replace=False))]


def key(r):
    return f"{r.source}|{r.object}|{r.surface}"


def run(rows, spend=False, client=None, cache_dir=CACHE_DIR, results=RESULTS):
    cache, meter = Cache(cache_dir, offline=not spend), b8.Meter(cache_dir, CAP_USD, client)
    names = lambda r: (words(r.source, "object", r.object), words(r.source, "surface", r.surface))  # noqa: E731
    out = {"names": {}, "photo": {}, "memory": {}}
    for r in memory_rows(rows):
        out["memory"][key(r)] = ask("b39_memory", lambda n: memory_request(*names(r), n), lambda d: d["value"] > 0, cache, meter)
    for r in rows:
        out["names"][key(r)] = ask("b39_names", lambda n: request(*names(r), max_tokens=n), usable, cache, meter)
    for r in rows:
        photo = photo_of(r)
        if photo:
            out["photo"][key(r)] = ask("b39_photo", lambda n: request(*names(r), photo, n), usable, cache, meter)
    os.makedirs(os.path.dirname(results), exist_ok=True)
    with open(results, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print({k: f"{len(v)} asked, {sum(x is None for x in v.values())} failed" for k, v in out.items()})
    print(ledger.format_total(ledger.total(cache_dir)))


# ---- the gate ----------------------------------------------------------------------
def candidates(rows, answers):
    """{name: ln(guess)}. A failed direct answer counts as the constant; the average then is the regression alone."""
    reg = step1.leave_one_source_out(rows)["groups regression"]
    got = [answers["names"][key(r)] for r in rows]
    direct = np.array([math.log(d["middle"] if d else CONSTANT) for d in got])
    average = np.array([(math.log(d["middle"]) + g) / 2 if d else g for d, g in zip(got, reg)])
    return {"one constant, 0.20": np.full(len(rows), math.log(CONSTANT)), "direct guess": direct,
            "direct guess & names regression": average, "names regression alone": reg}


def gate(diff, idpp_diff):
    """The rule: (mean, draws) of the candidate minus the constant on the judging source(s), & the mean on IDPP."""
    mean, draws = diff
    return bool(mean <= -0.05 and np.quantile(draws, 0.975) < 0 and idpp_diff <= 0.05)


def score(rows, answers):
    y, src = np.array([r.y for r in rows]), np.array([r.source for r in rows])
    guesses, W = candidates(rows, answers), step1.object_draws(rows)
    base = np.abs(guesses["one constant, 0.20"] - y)
    memory = [(r, answers["memory"][key(r)]) for r in memory_rows(rows)]
    k = step1.materials.default_table().spread.kinetic_over_static
    hits = sum(d is not None and abs(d["value"] / (math.exp(r.y) / k) - 1) <= MEMORY_CLOSE for r, d in memory)
    claimed = sum(bool(d and d["remembered"]) for _, d in memory)
    fired = hits >= MEMORY_LIMIT
    print(f"Memory check: {hits} of {len(memory)} within 2% of the paper; {claimed} said to be remembered"
          + (" -> FIRED: Yale is no test\n" if fired else "\n"))
    judges = ("factbook", "idpp") if fired else ("yale",)

    def paired(name, sources):
        d = np.abs(guesses[name] - y) - base
        cut = [(d[src == s], W[:, src == s]) for s in sources]
        return (float(np.mean([v.mean() for v, _ in cut])),
                np.mean([w @ v / w.sum(1) for v, w in cut], axis=0))

    print("| guess | " + " | ".join(step1.SOURCES) + " | mean of the four | minus the constant on "
          + " & ".join(judges) + " | on idpp | mean of the four |")
    print("|---" * 9 + "|")
    passed = {}
    for name, p in guesses.items():
        e = np.abs(p - y)
        four = float(np.mean([e[src == s].mean() for s in step1.SOURCES]))
        cells = [f"{m:+.3f} {step1.ci(d)}" for m, d in (paired(name, judges), paired(name, ("idpp",)),
                                                        paired(name, step1.SOURCES))]
        print(f"| {name} | " + " | ".join(f"{e[src == s].mean():.3f}" for s in step1.SOURCES)
              + f" | {four:.3f} | " + " | ".join(cells) + " |")
        if name.startswith("direct") and gate(paired(name, judges), paired(name, ("idpp",))[0]):
            passed[name] = four
    print("\nBias, slope of ln guess on ln truth")
    for name, p in guesses.items():
        print(f"- {name}: " + "; ".join(f"{s} {(p - y)[src == s].mean():+.2f}, {step1.slope(p[src == s], y[src == s]):.2f}"
                                        for s in step1.SOURCES))
    for kind in ("names", "photo"):
        got = [(r, answers[kind].get(key(r))) for r in rows]
        inside = [d["low"] <= math.exp(r.y) <= d["high"] for r, d in got if d]
        print(f"Stated 68% range holds the truth, {kind}: {np.mean(inside):.0%} of {len(inside)}")
    print(f"Failed answers: {sum(d is None for d in answers['names'].values())} names, "
          f"{sum(d is None for d in answers['photo'].values())} photo")
    # photo against names, the same pairs: reported only
    both = [(i, answers["photo"][key(r)], answers["names"][key(r)]) for i, r in enumerate(rows)
            if answers["photo"].get(key(r)) and answers["names"][key(r)]]
    i = np.array([b[0] for b in both])
    e = {n: np.abs(np.log([b[j]["middle"] for b in both]) - y[i]) for j, n in ((1, "photo"), (2, "names"))}
    w = W[:, i]
    keep = w.sum(1) > 0
    print(f"\nIDPP pairs with a photo ({len(i)}): photo {e['photo'].mean():.3f}, names {e['names'].mean():.3f}, "
          f"constant {base[i].mean():.3f}; photo - names {(e['photo'] - e['names']).mean():+.3f} "
          f"{step1.ci((w @ (e['photo'] - e['names']))[keep] / w.sum(1)[keep])}")
    print("\nGATE: " + (f"passed by {', '.join(passed)}; goes on: {min(passed, key=passed.get)}" if passed else "FAILED: stop"))
    return passed


def estimate(rows):
    """Dollars, with 450 tokens in (1,800 more for a photo) & 300 out per call."""
    price, photos = ledger.PRICES[MODEL], sum(photo_of(r) is not None for r in rows)
    calls = len(rows) + photos + MEMORY_PAIRS + len(MADE_UP)
    usd = (calls * (450 * price["input"] + 300 * price["output"]) + photos * 1800 * price["input"]) / 1e6
    print(f"{calls} calls ({len(rows)} names, {photos} photos, {MEMORY_PAIRS} memory, {len(MADE_UP)} parse): about ${usd:.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("--estimate", "--parse-test", "--yes-spend", "--score"):
        ap.add_argument(flag, action="store_true")
    a = ap.parse_args(argv)
    if a.parse_test:
        cache, meter = Cache(CACHE_DIR), b8.Meter(CACHE_DIR, CAP_USD)
        for o, s in MADE_UP:
            print(o, "on", s, ask("b39_parse", lambda n: request(o, s, max_tokens=n), usable, cache, meter))
        print(ledger.format_total(ledger.total(CACHE_DIR)))
        return
    rows = step1.load_rows()
    if a.estimate:
        estimate(rows)
    if a.yes_spend:
        run(rows, spend=True)
    if a.score:
        with open(RESULTS, encoding="utf-8") as f:
            score(rows, json.load(f))


if __name__ == "__main__":
    main()
