"""A23: which rig fault breaks the force-reading editor, & how closely must it be known?

Rules: `docs/a23_rules.md` (committed before this code). Rig, editors & test
objects are A22's, unchanged; only the faults in "reality" differ.

    uv run python -m payoff.bench_a23 time     # allowed check: timing only
    uv run python -m payoff.bench_a23 score    # the one run (needs checkpoints/a22_*.pt)
    uv run python -m payoff.bench_a23 tables   # print the tables again
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import gantry as g
from payoff.editor import to_params
from payoff.metrics import bootstrap_ci

OUT = Path("data/a23/results.json")
ROWS = ("E80", "E320", "E0")
PARAMS = ("friction", "mass")

SPRING, SCALE, DELAY = dict(stiffness=2500.0), dict(force_scale=1.03), dict(force_delay=0.010)
FAULTS = {"spring": "spring 2500", "scale": "scale 1.03", "delay": "delay 10"}  # at A22's size
LEVELS = {  # tested values in order; None marks the simulator's own
    "spring": [2500, 3500, 4250, None, 5750, 7500, 10000],
    "scale": [0.90, 0.97, None, 1.03, 1.10],
    "delay": [-10, -5, -2, None, 2, 5, 10],
}
_MAKE = {"spring": lambda v: g.Reality(stiffness=float(v)), "scale": lambda v: g.Reality(force_scale=v),
         "delay": lambda v: g.Reality(force_delay=v / 1000)}


def level_name(fault, value):
    return "same" if value is None else f"{fault} {value:.2f}" if fault == "scale" else f"{fault} {value}"


CONDITIONS = {
    "same": g.SAME,
    **{level_name(f, v): _MAKE[f](v) for f, vs in LEVELS.items() for v in vs if v is not None},
    "all but spring": g.Reality(**SCALE, **DELAY),
    "all but scale": g.Reality(**SPRING, **DELAY),
    "all but delay": g.Reality(**SPRING, **SCALE),
    "all": g.REALITIES["rig faults"],
    "told": g.REALITIES["rig faults"],
}


@dataclass(frozen=True)
class Believed:
    """The calibrator's simulator when it is told how the rig really is."""
    sim: g.Gantry
    reality: g.Reality

    @property
    def size(self):
        return self.sim.size

    def record(self, params, pushes):
        return self.sim.record(params, pushes, self.reality)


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
                reality = CONDITIONS[name]
                rng = np.random.default_rng([1, 2, index, 22])
                pushes, frames, bad = ae.good_pushes(rng, sim, size, ae.N_PUSH, accel,
                                                     [(to_params(truth, size), reality)])
                cell = {"object": index, "accel": accel, "condition": name, "truth": truth.tolist(),
                        "redrawn": bad, "rows": {}}
                out.append(cell)
                if pushes is None:
                    continue  # counted as a cell without rows
                real = ae.add_noise(np.random.default_rng([1, 4, index, 22]), frames[0])
                believed = Believed(sim, reality if name == "told" else g.SAME)
                for row, model in editors.items():
                    if row == "E0" and name != "same" and reality.stiffness == g.STIFFNESS:
                        continue  # sees neither scale nor delay: filled in from "same"
                    theta = ae.calibrate(model, ae.EDITORS[row], believed, pushes, real, guess)
                    cell["rows"][row] = {"theta": theta.tolist(), **a22.errors(theta, truth, size)}
    finally:
        sim.close()
    return fill_e0(out)


def fill_e0(cells):
    same = {c["accel"]: c["rows"] for c in cells if c["condition"] == "same"}
    for c in cells:
        rows = same.get(c["accel"], {})
        if c["rows"] and "E0" not in c["rows"] and "E0" in rows:
            c["rows"]["E0"] = rows["E0"]
    return cells


# ---- comparing -------------------------------------------------------------------------

def index_cells(cells):
    """{(condition, accel): {object: cell}}, only cells with answers."""
    out = {}
    for c in cells:
        here = out.setdefault((c["condition"], c["accel"]), {})
        if c["rows"]:
            here[c["object"]] = c
    return out


def values(by, cond, accel, row, key):
    return np.array([c["rows"][row][key] for c in by[cond, accel].values()])


def medians(by, cond, accel, row):
    return [float(np.median(values(by, cond, accel, row, p))) for p in PARAMS]


def good(by, cond, accel, row="E80"):
    return max(medians(by, cond, accel, row)) <= a22.GOOD_ENOUGH


def ratio(by, accel, a, b, param):
    """a & b are (condition, row). exp(mean difference of |log error|) & its 95% interval."""
    first, second = by[a[0], accel], by[b[0], accel]
    objects = sorted(first.keys() & second.keys())
    diff = (a22.log_errors([first[o] for o in objects], a[1], param)
            - a22.log_errors([second[o] for o in objects], b[1], param))
    return tuple(math.exp(v) for v in (diff.mean(), *bootstrap_ci(diff, np.mean, seed=0, n_boot=a22.N_BOOT)))


def both(by, accel, a, b):
    """The ratio averaged over friction & mass, in log."""
    return math.exp(np.mean([math.log(ratio(by, accel, a, b, p)[0]) for p in PARAMS]))


def main_cause(by, accel, row="E80"):
    """(fault or None, {fault: ratio alone vs same}, {fault: ratio of leaving it out vs all})."""
    alone = {f: both(by, accel, (c, row), ("same", row)) for f, c in FAULTS.items()}
    without = {f: both(by, accel, (f"all but {f}", row), ("all", row)) for f in FAULTS}
    worst = max(alone, key=alone.get)
    return (worst if min(without, key=without.get) == worst and without[worst] < 1 else None), alone, without


def tolerance(ok, levels):
    """The unbroken run of passing values around None (the simulator's own). `ok` maps
    a value to whether it passes. Returns, per side, (last that holds, first that fails)."""
    mid = levels.index(None)
    sides = []
    for side in (levels[:mid][::-1], levels[mid + 1:]):
        holds, fails = None, None
        for v in side:
            if not ok[v]:
                fails = v
                break
            holds = v
        sides.append((holds, fails))
    return sides


def side_text(holds, fails):
    if holds is None:
        return f"fails at {fails}, the nearest tested"
    return f"holds at {holds}, " + ("the furthest tested" if fails is None else f"fails at {fails}")


def told_verdict(by, accel, row="E80"):
    if good(by, "told", accel, row):
        return "yes"
    better = all(ratio(by, accel, ("told", row), ("all", row), p)[2] < 1 for p in PARAMS)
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

    def ratios(title, rows):
        lines.extend(["", title, "", "| comparison | " + " | ".join(f"{a:g} m/s^2" for a in accels) + " |",
                      "|---|" + "---|" * len(accels)])
        for label, a, b in rows:
            lines.append(f"| {label} | " + " | ".join("; ".join(
                "{:.2f} [{:.2f}, {:.2f}]".format(*ratio(by, acc, a, b, p)) for p in PARAMS) for acc in accels) + " |")

    for r in ("E80", "E320"):
        ratios(f"{r}, paired error ratios, friction; mass [95%]:", [
            *((f"{c} / same", (c, r), ("same", r)) for c in CONDITIONS if c != "same"),
            *((f"{c} / all", (c, r), ("all", r)) for c in (*(f"all but {f}" for f in FAULTS), "told"))])
    ratios("E80 / E0 in each condition, friction; mass [95%]:",
           [(c, (c, "E80"), (c, "E0")) for c in CONDITIONS])

    for r in ("E80", "E320"):
        lines += ["", f"Verdicts, {r}:"]
        for a in accels:
            cause, alone, without = main_cause(by, a, r)
            show = lambda d: ", ".join(f"{k} {v:.2f}" for k, v in d.items())
            broken = [f for f, c in FAULTS.items() if not good(by, c, a, r)]
            lines.append(f"- {a:g} m/s^2: breaks alone: {', '.join(broken) or 'none'}; main cause: "
                         f"{cause or 'no single main cause'} (alone / same: {show(alone)}; left out / all: "
                         f"{show(without)}); told: {told_verdict(by, a, r)}")
        for f, levels in LEVELS.items():
            for label, over in [*((f"{a:g} m/s^2", [a]) for a in accels), ("all three", accels)]:
                ok = {v: all(good(by, level_name(f, v), a, r) for a in over) for v in levels}
                text = "'same' itself fails" if not ok[None] else "; ".join(
                    f"{way}: {side_text(*s)}" for way, s in zip(("below", "above"), tolerance(ok, levels)))
                lines.append(f"- {f}, {label}: {text}")
    return "\n".join(lines)


def check_against_a22(cells, path=a22.OUT):
    """Largest difference of any answer from A22's in the cells both ran."""
    names = {"same": "same", "rig faults": "all"}
    old = {(c["object"], c["accel"], names[c["reality"]]): c["rows"]
           for c in json.loads(Path(path).read_text()) if c["reality"] in names}
    gaps = [np.abs(np.subtract(c["rows"][r]["theta"], old[k][r]["theta"])).max()
            for c in cells if (k := (c["object"], c["accel"], c["condition"])) in old
            for r in ROWS if r in c["rows"] and r in old[k]]
    return f"A22's answers repeated: {len(gaps)} compared, largest difference {max(gaps):.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["time", "score", "tables"])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--objects", type=int, default=a22.N_TEST)
    args = ap.parse_args()
    t0 = time.time()
    job = lambda i: (i, a22.CKPT, g.TIMESTEP, tuple(CONDITIONS), a22.ACCELS)
    if args.step == "time":
        with get_context("spawn").Pool(args.workers) as p:
            p.map(score_object, [job(100_000 + i) for i in range(args.workers)], chunksize=1)  # not test objects
        took = time.time() - t0
        print(f"{args.workers} objects in {took:.0f} s: {args.objects} in about "
              f"{took * args.objects / args.workers / 60:.0f} min")
        return
    if args.step == "score":
        path = a22.fresh(OUT)
        with get_context("spawn").Pool(args.workers) as p:
            cells = [c for cs in p.imap(score_object, [job(i) for i in range(args.objects)]) for c in cs]
        path.write_text(json.dumps(cells))
        print(f"{(time.time() - t0) / 60:.1f} min on {args.workers} processes")
    cells = json.loads(OUT.read_text())
    if a22.OUT.exists():
        print(check_against_a22(cells))
    print(tables(cells))


if __name__ == "__main__":
    main()
