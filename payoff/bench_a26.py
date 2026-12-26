"""A26: a simulated dress rehearsal for the real rig.

Rules: `docs/a26_rules.md` (committed before this code). The pretend rigs:
`payoff/rehearsal.py`. A22's trained editors, unchanged; CPU only.

    uv run python -m payoff.bench_a26 time     # allowed check: timing only
    uv run python -m payoff.bench_a26 score    # the one run (needs checkpoints/a22_*.pt)
    uv run python -m payoff.bench_a26 tables   # print the tables again
"""

import argparse
import json
import math
import time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import gantry as g
from payoff import rehearsal as r
from payoff.bench_a23 import Believed

OUT = Path("data/a26/results.json")
N_RIGS, N_BOXES, CMA_BOXES = 25, 20, 4
RIGS_NEEDED = 0.8
MAIN_ACCEL, ACCELS = 1.0, (0.5, 1.0, 3.0)
EDITORS = ("E320", "E80")
ROWS = (*EDITORS, "CMA-ES", "hand formula")
PARAMS = ("friction", "mass")
NAMES = {"timing": "force timing", "path": "path start", "scale": "force scale", "vibration": "vibration",
         "contact": "spring & contact", "table": "table", "start": "start", "box": "box", "camera": "camera"}
EXPECTED = r.every(1)
VIBRATIONS = (0.3, 1.0, 3.0)   # N
LEVELS = {"clean": r.Sizes(), "half": r.every(0.5), "expected": EXPECTED, "double": r.every(2)}
CONDITIONS = {
    **LEVELS,
    **{f"only {NAMES[x]}": replace(r.Sizes(), **{x: 1.0}) for x in r.GROUPS},
    **{f"all but {NAMES[x]}": replace(EXPECTED, **{x: 0.0}) for x in r.GROUPS},
    **{f"vibration {v:g} N": replace(EXPECTED, vibration=v / r.VIBRATION) for v in VIBRATIONS},
    "not told": replace(EXPECTED, told=False),
}
CELLS = [(c, a) for c in CONDITIONS for a in (ACCELS if c in LEVELS else (MAIN_ACCEL,))]
CMA_CELLS = [("clean", MAIN_ACCEL), ("expected", MAIN_ACCEL)]
BOX_COUNTS, N_DRAWS = (5, 10, 15, 20), 2000


# ---- scoring -----------------------------------------------------------------------------

def score_box(args):
    """One box on its rig, through every cell, with the same luck in each."""
    import torch
    from editor.model import load_editor
    torch.set_num_threads(1)
    rig_no, box_no, ckpt, timestep, cells, cma_worlds = args
    rig = r.draw_rig(np.random.default_rng([26, 0, rig_no]))
    box = r.draw_box(np.random.default_rng([26, 1, rig_no, box_no]))
    luck = r.draw_pushes(np.random.default_rng([26, 2, rig_no, box_no]), ae.N_PUSH)
    editors = {name: load_editor(ckpt.format(name)).eval() for name in EDITORS}
    real_rig, sim = r.RealRig(box.size, timestep), g.Gantry(box.size, timestep)
    out = []
    try:
        for name, accel in cells:
            sizes = CONDITIONS[name]
            pushes, real, redrawn = r.record(real_rig, np.random.default_rng([26, 3, rig_no, box_no]),
                                             rig, box, luck, sizes, accel)
            cell = {"rig": rig_no, "box": box_no, "condition": name, "accel": accel,
                    "truth": box.truth.tolist(), "redrawn": redrawn, "rows": {}}
            out.append(cell)
            if pushes is None:
                continue  # counted as a cell without rows
            model = Believed(sim, r.believed(rig, sizes))
            answers = {e: ae.calibrate(m, ae.EDITORS[e], model, pushes, real, box.guess)
                       for e, m in editors.items()}
            answers["hand formula"] = ae.hand_formula(pushes, real, r.RATE)[0]
            if box_no < CMA_BOXES and (name, accel) in CMA_CELLS:
                answers["CMA-ES"] = ae.cma_es(model, pushes, real, box.guess, r.RATE,
                                              seed=1000 * rig_no + box_no, worlds=cma_worlds)
            for row, theta in answers.items():
                cell["rows"][row] = {"theta": np.asarray(theta).tolist(), **a22.errors(theta, box.truth, box.size)}
    finally:
        real_rig.close()
        sim.close()
    return out


# ---- comparing ---------------------------------------------------------------------------

class Results:
    """Cells as arrays [rig, box]; NaN where there is no answer."""

    def __init__(self, cells):
        self.rigs = 1 + max(c["rig"] for c in cells)
        self.boxes = 1 + max(c["box"] for c in cells)
        self.cells = {}
        for c in cells:
            self.cells.setdefault((c["condition"], c["accel"]), []).append(c)

    def grid(self, cond, accel, row, value, boxes=None):
        out = np.full((self.rigs, self.boxes), np.nan)
        for c in self.cells[cond, accel]:
            if row in c["rows"]:
                out[c["rig"], c["box"]] = value(c, c["rows"][row])
        return out[:, :boxes]

    def error(self, cond, accel, row, key, boxes=None):
        return self.grid(cond, accel, row, lambda c, x: x[key], boxes)

    def signed(self, cond, accel, row, i):
        return self.grid(cond, accel, row, lambda c, x: 100 * (x["theta"][i] / c["truth"][i] - 1))

    def log_error(self, cond, accel, row, i):
        return self.grid(cond, accel, row, lambda c, x: abs(math.log(x["theta"][i] / c["truth"][i])))

    def medians(self, cond, accel, row, boxes=None):
        return [float(np.nanmedian(self.error(cond, accel, row, p, boxes))) for p in PARAMS]

    def good(self, cond, accel, row, boxes=None):
        return max(self.medians(cond, accel, row, boxes)) <= a22.GOOD_ENOUGH

    def rigs_good(self, cond, accel, row):
        m = np.array([np.nanmedian(self.error(cond, accel, row, p), axis=1) for p in PARAMS])
        return int((m.max(0) <= a22.GOOD_ENOUGH).sum())

    def ratio(self, accel, a, b, which=(0, 1)):
        """a & b are (condition, row). exp(mean difference of |log error|), averaged over the
        numbers in `which`, & its 95% interval, drawing rigs, then boxes on them."""
        diff = np.mean([self.log_error(a[0], accel, a[1], i) - self.log_error(b[0], accel, b[1], i)
                        for i in which], axis=0)
        rng = np.random.default_rng(0)
        rigs = rng.integers(0, self.rigs, (a22.N_BOOT, self.rigs, 1))
        boxes = rng.integers(0, self.boxes, (a22.N_BOOT, self.rigs, self.boxes))
        means = np.nanmean(diff[rigs, boxes], axis=(1, 2))
        return tuple(float(v) for v in np.exp([np.nanmean(diff), *np.percentile(means, [2.5, 97.5])]))


def ready(res, row, accel, cond="expected"):
    if not res.good(cond, accel, row):
        return "no"
    return "yes" if res.rigs_good(cond, accel, row) >= RIGS_NEEDED * res.rigs else "partly"


def costs_most(res, row):
    """(group or None, {group: ratio of leaving it out})."""
    without = {x: res.ratio(MAIN_ACCEL, (f"all but {n}", row), ("expected", row)) for x, n in NAMES.items()}
    best = min(without, key=lambda x: without[x][0])
    return (best if without[best][2] < 1 else None), without


def vibration_allowed(res, row):
    held = None
    for v, cond in [(0.0, "all but vibration"), (r.VIBRATION, "expected"),
                    *((v, f"vibration {v:g} N") for v in VIBRATIONS)]:
        if not res.good(cond, MAIN_ACCEL, row):
            break
        held = v
    return held


def box_counts(res, row, counts=BOX_COUNTS):
    """{n: how often the median of n of a rig's boxes is good enough}."""
    e = np.stack([res.error("expected", MAIN_ACCEL, row, p) for p in PARAMS])   # [2, rig, box]
    rng, out = np.random.default_rng(0), {}
    for n in (n for n in counts if n <= res.boxes):
        pick = rng.integers(0, res.boxes, (N_DRAWS, n))   # with replacement: other boxes like these
        out[n] = float((np.nanmedian(e[:, :, pick], axis=-1).max(0) <= a22.GOOD_ENOUGH).mean())
    return out


def retrain(res):
    if any(ready(res, e, MAIN_ACCEL) == "yes" for e in EDITORS):
        return "not needed by the rules"
    if any(res.good("expected", MAIN_ACCEL, e, CMA_BOXES) for e in EDITORS):
        return "undecided: an editor is good enough on the boxes CMA-ES saw"
    if res.good("expected", MAIN_ACCEL, "CMA-ES", CMA_BOXES):
        return "yes: CMA-ES is good enough where the editors are not"
    return "no: CMA-ES is not good enough either, so the rig must be better"


def tables(cells):
    res = Results(cells)
    lines = [f"{res.rigs} rigs x {res.boxes} boxes; {sum(c['redrawn'] for c in cells)} pushes redrawn; "
             f"{sum(not c['rows'] for c in cells)} cells without answers"]

    def bold(text, yes):
        return f"**{text}**" if yes else text

    lines += ["", "Median error, %, friction / mass (bold: both at most 10%), & rigs whose own median is good enough:",
              "", "| condition | m/s^2 | " + " | ".join(f"{e} | {e} rigs" for e in EDITORS) + " | hand formula |",
              "|---|---|" + "---|" * 5]
    pair = lambda v, f="{:.1f}": " / ".join(f.format(x) for x in v)
    for c, a in CELLS:
        entries = [f"{bold(pair(res.medians(c, a, e)), res.good(c, a, e))} | {res.rigs_good(c, a, e)}" for e in EDITORS]
        lines.append(f"| {c} | {a:g} | " + " | ".join(entries) + f" | {pair(res.medians(c, a, 'hand formula'))} |")

    lines += ["", "Worst tenth, %, friction / mass; median signed error, %; center of mass, median, mm:", "",
              "| condition | m/s^2 | " + " | ".join(f"{e} worst tenth | {e} signed | {e} center" for e in EDITORS) + " |",
              "|---|---|" + "---|" * 6]
    for c, a in CELLS:
        lines.append(f"| {c} | {a:g} | " + " | ".join(
            pair([np.nanpercentile(res.error(c, a, e, p), 90) for p in PARAMS]) + " | "
            + pair([np.nanmedian(res.signed(c, a, e, i)) for i in range(2)], "{:+.1f}") + " | "
            + f"{np.nanmedian(res.error(c, a, e, 'com_mm')):.1f}" for e in EDITORS) + " |")

    show = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*v)
    for e in EDITORS:
        lines += ["", f"{e}, 1 m/s^2, paired error ratios [95%, rigs then boxes]:", "",
                  "| comparison | friction | mass | both |", "|---|---|---|---|"]
        pairs = [(f"only {n}", "clean") for n in NAMES.values()] + [(f"all but {n}", "expected") for n in NAMES.values()]
        pairs += [(x, "expected") for x in ("clean", "half", "double", "not told")]
        for x, y in pairs:
            lines.append(f"| {x} / {y} | " + " | ".join(
                show(res.ratio(MAIN_ACCEL, (x, e), (y, e), w)) for w in ((0,), (1,), (0, 1))) + " |")

    lines += ["", f"First {CMA_BOXES} boxes of each rig, 1 m/s^2, median error, %, friction / mass:", "",
              "| row | clean | expected |", "|---|---|---|"]
    for row in ROWS:
        lines.append(f"| {row} | " + " | ".join(
            bold(pair(res.medians(c, a, row, CMA_BOXES)), res.good(c, a, row, CMA_BOXES)) for c, a in CMA_CELLS) + " |")

    for e in EDITORS:
        cost, _ = costs_most(res, e)
        alone = max(NAMES, key=lambda x: res.ratio(MAIN_ACCEL, (f"only {NAMES[x]}", e), ("clean", e))[0])
        held = vibration_allowed(res, e)
        told = res.ratio(MAIN_ACCEL, ("not told", e), ("expected", e))
        lines += ["", f"Verdicts, {e}:",
                  "- (i) ready: " + ", ".join(f"{a:g} m/s^2 {ready(res, e, a)} (double: {ready(res, e, a, 'double')})"
                                              for a in ACCELS),
                  f"- (ii) costs most: {NAMES[cost] if cost else 'none stands out'}; worst alone: {NAMES[alone]}",
                  f"- (iii) vibration allowed: {'none tested' if held is None else f'{held:g} N'}",
                  f"- (iv) not told / expected: {show(told)}; not told good enough: "
                  f"{'yes' if res.good('not told', MAIN_ACCEL, e) else 'no'}",
                  "- (v) chance that n boxes' median is good enough: "
                  + ", ".join(f"{n}: {100 * v:.0f}%" for n, v in box_counts(res, e).items())]
    lines += ["", f"(vi) retrain: {retrain(res)}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["time", "score", "tables"])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--boxes", type=int, default=N_BOXES)
    args = ap.parse_args()
    t0, w = time.time(), args.workers
    if args.step == "time":  # rigs outside the scored ones
        n = w  # one full batch, as loaded as the real run
        with get_context("spawn").Pool(w) as p:
            p.map(score_box, [(5000 + i, CMA_BOXES, a22.CKPT, g.TIMESTEP, CELLS[:1], 0) for i in range(w)], 1)
            t = time.time()  # start-up is not timed
            p.map(score_box, [(1000 + i, CMA_BOXES, a22.CKPT, g.TIMESTEP, CELLS, 0) for i in range(n)], 1)
            each = (time.time() - t) / n
            t = time.time()
            p.map(score_box, [(2000 + i, 0, a22.CKPT, g.TIMESTEP, CMA_CELLS, ae.CMA_WORLDS) for i in range(w)], 1)
            cma = (time.time() - t) / w
        print(f"about {(each * N_RIGS * args.boxes + cma * N_RIGS * CMA_BOXES) / 60:.0f} min on {w} processes")
        return
    if args.step == "score":
        path = a22.fresh(OUT)
        jobs = [(i, j, a22.CKPT, g.TIMESTEP, CELLS, ae.CMA_WORLDS) for j in range(args.boxes) for i in range(N_RIGS)]
        cells = []
        with get_context("spawn").Pool(w) as p:
            for n, some in enumerate(p.imap(score_box, jobs), 1):
                cells += some
                if n % 50 == 0:
                    print(f"{n} of {len(jobs)} boxes, {(time.time() - t0) / 60:.1f} min", flush=True)
        path.write_text(json.dumps(cells))
        print(f"{(time.time() - t0) / 60:.1f} min on {w} processes")
    print(tables(json.loads(OUT.read_text())))


if __name__ == "__main__":
    main()
