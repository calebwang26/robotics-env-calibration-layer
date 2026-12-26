"""A25, step 1: which part of the contact gap breaks the force-reading editor?

Rules: `docs/a25_rules.md` (committed before this code). Rig, editors & test
objects are A22's, unchanged; only the contact differs in "reality".

    uv run python -m payoff.bench_a25 time     # allowed check: timing only
    uv run python -m payoff.bench_a25 repeat   # first: are A22's answers repeated? (no scores printed)
    uv run python -m payoff.bench_a25 score    # the one run (needs checkpoints/a22_*.pt)
    uv run python -m payoff.bench_a25 tables   # print the tables again

CPU only.
"""

import argparse
import json
import math
import time
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import gantry as g
from payoff.bench_a23 import (Believed, both, good, index_cells, medians, ratio, side_text,
                              tolerance, values)
from payoff.editor import to_params

OUT = Path("data/a25/step1.json")
ROWS = ("E80", "E320", "E0")
PARAMS = ("friction", "mass")

GAP = g.REALITIES["contact gap"]
# part: the condition with it alone at the gap's size
PARTS = {"friction": "friction 0.5", "torsional": "torsional 0.005", "cone": "cone"}
FIELD = {"friction": "pusher_friction", "torsional": "torsional", "cone": "cone"}
LEVELS = {  # tested values in order; None marks the simulator's own
    "friction": [0.1, 0.2, 0.25, None, 0.35, 0.4, 0.5, 0.7],
    "torsional": [None, 0.001, 0.002, 0.005, 0.01, 0.02],
}


def level_name(part, value):
    return "same" if value is None else f"{part} {value:g}"


def with_parts(parts):
    """The calibrators' simulator with these parts at the gap's values."""
    return g.Reality(**{FIELD[p]: getattr(GAP, FIELD[p]) for p in parts})


CONDITIONS = {
    "same": g.SAME,
    **{level_name(p, v): g.Reality(**{FIELD[p]: v}) for p, vs in LEVELS.items() for v in vs if v is not None},
    "cone": with_parts(["cone"]),
    **{f"all but {p}": with_parts([q for q in PARTS if q != p]) for p in PARTS},
    "all": GAP,
}
TOLD = {f"told {' & '.join(s)}": s for n in (1, 2) for s in combinations(PARTS, n)}
TOLD["told"] = tuple(PARTS)
CONDITIONS.update({name: GAP for name in TOLD})


def believed_reality(name):
    """What the calibrator's simulator takes the contact to be."""
    return with_parts(TOLD[name]) if name in TOLD else g.SAME


def score_object(args):
    """One of A22's test objects through every condition, with A22's random streams."""
    import torch
    from editor.model import load_editor
    torch.set_num_threads(1)
    index, ckpt, timestep, conditions, accels = args
    size, truth, guess = a22.test_object(index)
    editors = {name: load_editor(ckpt.format(name)).eval() for name in ROWS}
    sim = g.Gantry(size, timestep)
    out = []
    try:
        for accel in accels:
            for name in conditions:
                rng = np.random.default_rng([1, 2, index, 22])
                pushes, frames, bad = ae.good_pushes(rng, sim, size, ae.N_PUSH, accel,
                                                     [(to_params(truth, size), CONDITIONS[name])])
                cell = {"object": index, "accel": accel, "condition": name, "truth": truth.tolist(),
                        "redrawn": bad, "rows": {}}
                out.append(cell)
                if pushes is None:
                    continue  # counted as a cell without rows
                real = ae.add_noise(np.random.default_rng([1, 4, index, 22]), frames[0])
                believed = Believed(sim, believed_reality(name))
                for row, model in editors.items():
                    theta = ae.calibrate(model, ae.EDITORS[row], believed, pushes, real, guess)
                    cell["rows"][row] = {"theta": theta.tolist(), **a22.errors(theta, truth, size)}
    finally:
        sim.close()
    return out


# ---- verdicts --------------------------------------------------------------------------

def main_cause(by, accel, row="E80"):
    """(part or None, {part: ratio alone vs same}, {part: ratio of leaving it out vs all})."""
    alone = {p: both(by, accel, (c, row), ("same", row)) for p, c in PARTS.items()}
    without = {p: both(by, accel, (f"all but {p}", row), ("all", row)) for p in PARTS}
    worst = max(alone, key=alone.get)
    return (worst if min(without, key=without.get) == worst and without[worst] < 1 else None), alone, without


def smallest_told(by, accels, row="E80"):
    """The smallest told set that is good enough at all of `accels`, or None."""
    passing = [(len(s), max(max(medians(by, name, a, row)) for a in accels), name)
               for name, s in TOLD.items() if all(good(by, name, a, row) for a in accels)]
    return min(passing)[2] if passing else None


def told_verdict(by, accels, row="E80"):
    name = smallest_told(by, accels, row)
    if name:
        return f"yes ({name})"
    better = all(ratio(by, a, ("told", row), ("all", row), p)[2] < 1 for a in accels for p in PARAMS)
    return "partly" if better else "no"


# ---- printing --------------------------------------------------------------------------

def tables(cells):
    by, accels = index_cells(cells), a22.ACCELS
    head = " | ".join(f"{r}, {a:g}" for r in ROWS for a in accels)
    bar = "|---|" + "---|" * (len(ROWS) * len(accels))
    counts = [len(v) for v in by.values()]
    lines = [f"{min(counts)} to {max(counts)} objects a cell; {sum(c['redrawn'] for c in cells)} pushes redrawn"]

    def table(title, entry):
        lines.extend(["", title, "", f"| condition | {head} |", bar])
        for cond in CONDITIONS:
            lines.append(f"| {cond} | " + " | ".join(entry(cond, a, r) for r in ROWS for a in accels) + " |")

    def pair(f):
        return lambda *cell: " / ".join(f(*cell, p) for p in PARAMS)

    def median_entry(cond, a, r):
        text = " / ".join(f"{m:.1f}" for m in medians(by, cond, a, r))
        return f"**{text}**" if good(by, cond, a, r) else text

    def signed(cond, a, r, p):
        i = PARAMS.index(p)
        v = np.median([c["rows"][r]["theta"][i] / c["truth"][i] - 1 for c in by[cond, a].values()])
        return f"{100 * v:+.1f}"

    table("Median error, %, friction / mass (bold: both at most 10%):", median_entry)
    table("Worst tenth, %, friction / mass:",
          pair(lambda c, a, r, p: f"{np.percentile(values(by, c, a, r, p), 90):.1f}"))
    table("Median signed error, %, friction / mass:", pair(signed))
    table("Friction x mass, median error, %:", lambda c, a, r: f"{np.median(values(by, c, a, r, 'product')):.1f}")
    table("Center of mass, median error, mm:", lambda c, a, r: f"{np.median(values(by, c, a, r, 'com_mm')):.1f}")

    def ratios(title, rows):
        lines.extend(["", title, "", "| comparison | " + " | ".join(f"{a:g} m/s^2" for a in accels) + " |",
                      "|---|" + "---|" * len(accels)])
        for label, a, b in rows:
            lines.append(f"| {label} | " + " | ".join("; ".join(
                "{:.2f} [{:.2f}, {:.2f}]".format(*ratio(by, acc, a, b, p)) for p in PARAMS) for acc in accels) + " |")

    for r in ("E80", "E320"):
        ratios(f"{r}, paired error ratios, friction; mass [95%]:", [
            *((f"{c} / same", (c, r), ("same", r)) for c in CONDITIONS if c != "same"),
            *((f"{c} / all", (c, r), ("all", r)) for c in (*(f"all but {p}" for p in PARTS), *TOLD))])
    for a, b in (("E80", "E0"), ("E320", "E80")):
        ratios(f"{a} / {b} in each condition, friction; mass [95%]:", [(c, (c, a), (c, b)) for c in CONDITIONS])

    for r in ("E80", "E320"):
        lines += ["", f"Verdicts, {r}:"]
        show = lambda d: ", ".join(f"{k} {v:.2f}" for k, v in d.items())
        for a in accels:
            cause, alone, without = main_cause(by, a, r)
            broken = [p for p, c in PARTS.items() if not good(by, c, a, r)]
            lines.append(f"- {a:g} m/s^2: breaks alone: {', '.join(broken) or 'none'}; main cause: "
                         f"{cause or 'no single main cause'} (alone / same: {show(alone)}; left out / all: "
                         f"{show(without)})")
        spans = [*((f"{a:g} m/s^2", [a]) for a in accels), ("all three", accels)]
        for p, levels in LEVELS.items():
            for label, over in spans:
                ok = {v: all(good(by, level_name(p, v), a, r) for a in over) for v in levels}
                sides = zip(("below", "above"), tolerance(ok, levels), (levels[0], levels[-1]))
                text = "'same' itself fails" if not ok[None] else "; ".join(
                    f"{way}: {side_text(*s)}" for way, s, end in sides if end is not None)
                lines.append(f"- {p}, {label}: {text}")
        for label, over in spans:
            lines.append(f"- told, {label}: {told_verdict(by, over, r)}")
    return "\n".join(lines)


def check_against_a22(cells, path=a22.OUT):
    """(cells compared, largest difference of any answer from A22's in the cells both ran)."""
    names = {"same": "same", "contact gap": "all"}
    old = {(c["object"], c["accel"], names[c["reality"]]): c["rows"]
           for c in json.loads(Path(path).read_text()) if c["reality"] in names}
    gaps = [np.abs(np.subtract(c["rows"][r]["theta"], old[k][r]["theta"])).max()
            for c in cells if (k := (c["object"], c["accel"], c["condition"])) in old
            for r in ROWS if r in c["rows"] and r in old[k]]
    return len(gaps), max(gaps, default=math.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["time", "repeat", "score", "tables"])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--objects", type=int, default=a22.N_TEST)
    args = ap.parse_args()
    t0 = time.time()
    job = lambda i, conditions=tuple(CONDITIONS), accels=a22.ACCELS: (i, a22.CKPT, g.TIMESTEP, conditions, accels)
    if args.step == "time":  # a slice of the conditions, on objects outside the test set
        part = ("same", "friction 0.5", "torsional 0.005", "cone", "all but cone", "all", "told friction", "told")
        jobs = [job(100_000 + i, part, (1.0,)) for i in range(2 * args.workers)]
        with get_context("spawn").Pool(args.workers) as p:
            p.map(score_object, [job(200_000 + i, part[:1], (1.0,)) for i in range(args.workers)], chunksize=1)
            t = time.time()  # start-up is not timed
            p.map(score_object, jobs, chunksize=1)
        per_cell = (time.time() - t) / (len(jobs) * len(part))
        print(f"{len(jobs) * len(part)} cells in {time.time() - t:.0f} s: the run in about "
              f"{per_cell * args.objects * len(CONDITIONS) * len(a22.ACCELS) / 60:.0f} min")
        return
    if args.step == "repeat":
        jobs = [job(i, ("same", "all")) for i in range(2 * args.workers)]
        with get_context("spawn").Pool(args.workers) as p:
            cells = [c for cs in p.imap(score_object, jobs) for c in cs]
        print("A22's answers: {} compared, largest difference {:.2g}".format(*check_against_a22(cells)))
        return
    if args.step == "score":
        path = a22.fresh(OUT)
        with get_context("spawn").Pool(args.workers) as p:
            cells = [c for cs in p.imap(score_object, [job(i) for i in range(args.objects)]) for c in cs]
        path.write_text(json.dumps(cells))
        print(f"{(time.time() - t0) / 60:.1f} min on {args.workers} processes")
    cells = json.loads(OUT.read_text())
    if a22.OUT.exists():
        n, gap = check_against_a22(cells)
        print(f"A22's answers repeated: {n} compared, largest difference {gap:.2g}")
        if gap > 1e-6:
            raise SystemExit("STOP: A22 is not reproduced. The rules want this reported before anything else.")
    print(tables(cells))


if __name__ == "__main__":
    main()
