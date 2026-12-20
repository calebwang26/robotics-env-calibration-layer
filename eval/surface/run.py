"""Tracker item B24: score the support-surface step against known surfaces.

    uv run --locked python -m eval.surface.fetch                 # photos (no API)
    uv run --locked python -m eval.surface.run --dry-run         # counts & cost estimate
    uv run --locked --env-file .env python -m eval.surface.run   # the paid run (about $0.15)
    uv run --locked python -m eval.surface.run --offline         # reprint from the cache

What it does:
  1. builds the three test sets (recognition.py) & asks `identify_surface`
     about each photo, through the on-disk cache in data/surface_cache/;
  2. scores recognition: top-1 & top-3 at material, category & class level,
     against a most-common-answer baseline, with a confusion table;
  3. scores friction three ways on the measured pairs (friction.py).

The protocol was registered in physest/surface/README.md before the run.
The report is markdown on stdout; every raw answer is also saved to
data/surface_eval/answers.json so the tables can be rebuilt without the API.
"""

import argparse
import dataclasses
import json
import os

from eval.surface import friction as fr
from eval.surface import recognition as rec
from physest import materials
from physest.search import ledger
from physest.search.cache import Cache, CacheMiss
from physest.surface import SurfaceError, identify_surface
from physest.surface.identify import DEFAULT_MODEL

CACHE_DIR = os.path.join("data", "surface_cache")
OUT_DIR = os.path.join("data", "surface_eval")
# Measured on the 3-photo smoke check: about 2,400 input & 320 output tokens a
# call on small photos; full-size photos add about 2,500 input tokens.
EST_USD_PER_CALL = 0.0007

SET_TITLES = {
    "idpp": "IDPP clips (what is the object resting on? no hint, no mark)",
    "nerf2physics": "NeRF2Physics friction points (surface at the marked pixel)",
    "minc": "MINC-2500 test patches (surface at the marked centre)",
}


def all_items():
    return rec.idpp_items() + rec.nerf2physics_items() + rec.minc_items()


def ask(items, cache, model=DEFAULT_MODEL):
    """{(dataset, id): SurfaceEstimate or None}, plus {key: error text}."""
    answers, errors = {}, {}
    for n, item in enumerate(items, 1):
        key = (item.dataset, item.id)
        try:
            answers[key] = identify_surface([item.image], mark=item.mark, model=model, cache=cache)
        except (SurfaceError, CacheMiss) as e:
            # No usable reply: scored as "named nothing" & listed in the report.
            answers[key], errors[key] = None, f"{type(e).__name__}: {e}"
        if n % 25 == 0:
            print(f"  asked {n} of {len(items)}", flush=True)
    return answers, errors


def save_answers(items, answers, errors, path):
    rows = []
    for item in items:
        key = (item.dataset, item.id)
        est = answers[key]
        rows.append({"dataset": item.dataset, "id": item.id, "name": item.name,
                     "truth": dataclasses.asdict(item.truth), "mark": item.mark,
                     "answer": None if est is None else dataclasses.asdict(est),
                     "error": errors.get(key)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


def build_report(items, answers, errors, spend_text=""):
    table = materials.default_table()
    out = []
    pairs_by_set = {name: [(i, answers[(i.dataset, i.id)]) for i in items if i.dataset == name]
                    for name in SET_TITLES}
    out += ["#### Recognition", ""]
    for name, title in SET_TITLES.items():
        pairs = pairs_by_set[name]
        named = sum(1 for _, e in pairs if e is not None and e.candidates)
        unknown = sum(1 for _, e in pairs if e is not None and e.known < 0.5)
        out += [f"**{title}**: {len(pairs)} photos; a material was named for {named}; "
                f"{unknown} answered mostly 'unknown'.", "",
                rec.accuracy_table(pairs, table), ""]
        if name == "minc":
            out += ["Confusion by category (rows: truth; columns: top answer):", "",
                    rec.confusion_table(pairs, "category", table), "",
                    "Confusion by surface class:", "",
                    rec.confusion_table(pairs, "class", table), ""]
        out += [rec.by_name_table(pairs, table), ""]
    if errors:
        out += ["Photos with no usable reply (scored as wrong): " +
                "; ".join(f"{d}/{i}: {e}" for (d, i), e in errors.items()), ""]

    out += ["#### Friction, three ways", ""]
    measured = fr.load_pairs()
    scored = [(p, fr.score_pair(p, answers.get((p.dataset, p.photo_id)), table))
              for p in measured]
    subsets = [
        ("All 34 measured pairs", lambda p: True),
        ("IDPP, 28 pairs", lambda p: p.dataset == "idpp"),
        ("IDPP, the 23 pairs with their own clip", lambda p: p.dataset == "idpp" and not p.borrowed),
        ("NeRF2Physics, 6 points", lambda p: p.dataset == "nerf2physics"),
        ("Pairs whose true surface is a table entry (where 'given' can differ from 'unknown')",
         lambda p: p.surface_material is not None),
        ("Pairs whose object AND true surface are table entries",
         lambda p: p.surface_material is not None and p.object_material is not None),
        # The two subsets below were added after the scored run, to show where
        # the gain & the loss sit. They change no number above.
        ("Object is a table entry (rule R2: object against the surface)",
         lambda p: p.object_material is not None),
        ("Object is NOT a table entry (rule R4: the surface is looked up on its own)",
         lambda p: p.object_material is None),
    ]
    for title, keep in subsets:
        out += [f"{title}:", "", fr.summary_table(scored, keep), ""]
    out += ["Pair by pair, whose best guess is closer to the measured value (all 34):", "",
            fr.closer_table(scored), "",
            "Every pair:", "", fr.case_table(scored, answers), ""]
    if spend_text:
        out += [spend_text, ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="count photos & estimate the cost")
    ap.add_argument("--offline", action="store_true", help="use cached answers only")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    items = all_items()
    if a.dry_run:
        counts = {name: sum(1 for i in items if i.dataset == name) for name in SET_TITLES}
        print(f"{len(items)} photos {counts}; at about ${EST_USD_PER_CALL} a call that is "
              f"about ${len(items) * EST_USD_PER_CALL:.2f} with model {a.model} "
              f"(nothing is sent in a dry run)")
        return
    cache = Cache(CACHE_DIR, offline=a.offline)
    before = len(ledger.read(cache.root))
    answers, errors = ask(items, cache, a.model)
    spend = ledger.total(cache.root, since=before)
    save_answers(items, answers, errors, os.path.join(OUT_DIR, "answers.json"))
    print(build_report(items, answers, errors,
                       f"API use for this run: {ledger.format_total(spend)}. Whole surface "
                       f"cache so far: {ledger.format_total(ledger.total(cache.root))}."))


if __name__ == "__main__":
    main()
