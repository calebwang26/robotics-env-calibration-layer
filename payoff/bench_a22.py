"""A22: can the editor work on a gantry rig with a force sensor?

Rules: `docs/a22_rules.md` (committed before any code or training).

    uv run python -m payoff.bench_a22 timestep   # allowed check: is 0.001 s small enough?
    uv run python -m payoff.bench_a22 time       # allowed check: timings only
    uv run python -m payoff.bench_a22 smoke      # allowed check: 2,000 pairs, 2 epochs, thrown away
    uv run python -m payoff.bench_a22 generate   # the one run: 200,000 pairs
    uv run python -m payoff.bench_a22 train      #   four editors
    uv run python -m payoff.bench_a22 score      #   the test

Each step of the one run refuses to overwrite its output.
"""

import argparse
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import gantry as g
from payoff.bench_c13 import pose_errors
from payoff.editor import to_params
from payoff.metrics import bootstrap_ci

N_PAIRS = 200_000
PAIRS = Path("data/a22/pairs.npz")
OUT = Path("data/a22/results.json")
CKPT = "checkpoints/a22_{}.pt"

N_TEST, N_CMA, N_HELD_OUT = 500, 100, 10
ACCELS = (0.5, 1.0, 3.0)
CMA_REALITIES = ("same", "both")
N_BOOT = 4000
GOOD_ENOUGH = 10.0  # %, median error of mass & of friction
ROWS = ("first guess", "middle", *ae.EDITORS, "CMA-ES", "hand formula")
COMPARE = (("E80", "E0"), ("E320", "E80"), ("E1000", "E320"), ("E80", "CMA-ES"), ("E80", "hand formula"))


# ---- allowed checks ----------------------------------------------------------------------

def timestep_check(args):
    """Largest change of any force frame, per rate, when each timestep is halved, for
    one typical calibration (drawn like training's). Also the pose's, in mm."""
    seed, steps = args
    rng = np.random.default_rng([2, seed, 22])
    size, theta = ae.sample_size(rng), ae.SPACE.from_unit(rng.uniform(size=4))
    pushes = ae.sample_pushes(rng, size, ae.N_PUSH, math.exp(rng.uniform(*np.log(ae.ACCEL))))
    recs = []
    for dt in steps:
        sim = g.Gantry(size, dt)
        recs.append(sim.record(to_params(theta, size), pushes))
        sim.close()
    ok = np.all([r.ok for r in recs], axis=0)
    out = np.full((len(steps) - 1, ae.N_PUSH, 1 + len(g.RATES)), np.nan)
    for i, (a, b) in enumerate(zip(recs, recs[1:])):
        d = np.abs(a.frames - b.frames)[ok]
        out[i, ok] = np.column_stack([1000 * d[..., :2].max((1, 2)), d[..., 3:].max(1)])
    return out


# ---- scoring -----------------------------------------------------------------------------

def test_object(index):
    """(size, theta, first guess): the same for every cell."""
    rng = np.random.default_rng([1, 1, index, 22])
    size, unit = ae.sample_size(rng), rng.uniform(size=4)
    return size, ae.SPACE.from_unit(unit), ae.SPACE.from_unit(rng.uniform(size=4))


def errors(theta, truth, size):
    pct = lambda a, b: 100 * abs(a - b) / b
    com = 1000 * np.linalg.norm((np.asarray(theta)[2:] - truth[2:]) * size[:2])
    return {"friction": pct(theta[0], truth[0]), "mass": pct(theta[1], truth[1]),
            "product": pct(theta[0] * theta[1], truth[0] * truth[1]), "com_mm": com}


def score_object(args):
    """One test object through every acceleration & reality. The pushes are drawn from
    the object's own stream, so cells differ in a push only if one had to be redrawn."""
    import torch
    from editor.model import load_editor
    torch.set_num_threads(1)
    index, ckpt, timestep, cma_worlds = args
    size, truth, guess = test_object(index)
    editors = {name: load_editor(ckpt.format(name)).eval() for name in ae.EDITORS}
    sim = g.Gantry(size, timestep)
    out = []
    try:
        for accel in ACCELS:
            for name, reality in g.REALITIES.items():
                world = [(to_params(truth, size), reality)]
                rng = np.random.default_rng([1, 2, index, 22])
                pushes, frames, bad = ae.good_pushes(rng, sim, size, ae.N_PUSH, accel, world)
                rng = np.random.default_rng([1, 3, index, 22])
                held, outcome, bad2 = ae.good_pushes(rng, sim, size, N_HELD_OUT, accel, world)
                cell = {"object": index, "accel": accel, "reality": name, "truth": truth.tolist(),
                        "coasts": bool(accel > truth[0] * ae.GRAVITY), "redrawn": bad + bad2, "rows": {}}
                out.append(cell)
                if pushes is None or held is None:
                    continue  # counted as a cell without rows
                real = ae.add_noise(np.random.default_rng([1, 4, index, 22]), frames[0])
                hand, cell["hand_steady"], cell["hand_accel"] = ae.hand_formula(pushes, real)
                answers = {"first guess": guess, "middle": ae.MIDDLE, "hand formula": hand}
                for e, model in editors.items():
                    answers[e] = ae.calibrate(model, ae.EDITORS[e], sim, pushes, real, guess)
                if index < N_CMA and name in CMA_REALITIES:
                    answers["CMA-ES"] = ae.cma_es(sim, pushes, real, guess, seed=index, worlds=cma_worlds)
                final = outcome[0][:, -1, g.POSE]
                for row, theta in answers.items():
                    pred = ae.simulate(sim, theta, held)[:, -1, g.POSE]
                    pos, ang = np.array([pose_errors(p, f) for p, f in zip(pred, final)]).mean(0)
                    cell["rows"][row] = {"theta": np.asarray(theta).tolist(), **errors(theta, truth, size),
                                         "position_mm": 1000 * pos, "angle_deg": math.degrees(ang)}
    finally:
        sim.close()
    return out


def log_errors(cells, row, param):
    i = ("friction", "mass").index(param)
    return np.array([abs(math.log(c["rows"][row]["theta"][i] / c["truth"][i])) for c in cells])


def paired(cells, a, b, param):
    """exp(mean difference of |log error|), a minus b, with its 95% interval."""
    both = [c for c in cells if a in c["rows"] and b in c["rows"]]
    if len(both) < 2:
        return None
    diff = log_errors(both, a, param) - log_errors(both, b, param)
    return tuple(math.exp(v) for v in (diff.mean(), *bootstrap_ci(diff, np.mean, seed=0, n_boot=N_BOOT)))


def tables(cells):
    lines, good = [], {}
    values = lambda cs, row, key: np.array([c["rows"][row][key] for c in cs if row in c["rows"]])
    for name in g.REALITIES:
        for accel in ACCELS:
            here = [c for c in cells if c["reality"] == name and c["accel"] == accel]
            done = [c for c in here if c["rows"]]
            lines += ["", f"**{name}, {accel:g} m/s^2** ({len(done)} of {len(here)} objects; "
                      f"{sum(c['redrawn'] for c in here)} pushes redrawn; hand formula without steady frames "
                      f"{sum(not c['hand_steady'] for c in done)}, without speeding-up frames "
                      f"{sum(not c['hand_accel'] for c in done)})", "",
                      "| row | n | friction, %: median | worst tenth | mass, %: median | worst tenth | product, % "
                      "| center of mass, mm | position, mm | angle, deg | friction / mass, %, can coast "
                      "| cannot coast |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for row in ROWS:
                if not len(values(done, row, "mass")):
                    continue
                med = lambda key, cs=done: np.median(v) if len(v := values(cs, row, key)) else math.nan
                split = [[c for c in done if c["coasts"] == k] for k in (True, False)]
                good[row, accel, name] = max(med("friction"), med("mass")) <= GOOD_ENOUGH
                lines.append(
                    f"| {row} | {len(values(done, row, 'mass'))} | {med('friction'):.1f} "
                    f"| {np.percentile(values(done, row, 'friction'), 90):.1f} | {med('mass'):.1f} "
                    f"| {np.percentile(values(done, row, 'mass'), 90):.1f} | {med('product'):.1f} "
                    f"| {med('com_mm'):.1f} | {med('position_mm'):.2f} | {med('angle_deg'):.2f} | "
                    + " | ".join(f"{med('friction', s):.1f} / {med('mass', s):.1f} (n {len(s)})" for s in split) + " |")
            lines += ["", "| error ratio, first over second [95%] | friction | mass |", "|---|---|---|"]
            for a, b in COMPARE:
                r = [paired(done, a, b, p) for p in ("friction", "mass")]
                if all(r):
                    lines.append(f"| {a} / {b} | " + " | ".join(f"{m:.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in r) + " |")
    lines += ["", "| median error at most 10% for both | " + " | ".join(
        f"{n}, {a:g}" for n in g.REALITIES for a in ACCELS) + " |", "|---|" + "---|" * (len(g.REALITIES) * len(ACCELS))]
    for row in ("E0", "E80", "E320", "E1000", "CMA-ES", "hand formula"):
        lines.append(f"| {row} | " + " | ".join(
            {True: "yes", False: "no", None: "-"}[good.get((row, a, n))] for n in g.REALITIES for a in ACCELS) + " |")
    return "\n".join(lines)


def fresh(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists: the rules allow one run. Move it away only for a stated crash fix.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["timestep", "time", "smoke", "generate", "train", "score"])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--pairs", type=int, default=N_PAIRS)
    args = ap.parse_args()
    t0 = time.time()

    if args.step == "timestep":
        steps = (0.001, 0.0005, 0.00025)
        with get_context("spawn").Pool(args.workers) as p:
            d = np.concatenate(p.map(timestep_check, [(i, steps) for i in range(200)]), axis=1)
        for i, dt in enumerate(steps[:-1]):
            v = d[i][np.isfinite(d[i]).all(1)]
            print(f"{dt} s against {steps[i + 1]} s, {len(v)} pushes")
            for j, label in enumerate(["pose, mm", *(f"force at {r}/s, N" for r in g.RATES)]):
                print(f"  largest change in a push, {label}: median {np.median(v[:, j]):.4f}, "
                      f"90% {np.percentile(v[:, j], 90):.4f}, max {v[:, j].max():.4f}"
                      + ("" if j == 0 else f", pushes over 0.02 N {100 * np.mean(v[:, j] > 0.02):.0f}%"))
    elif args.step == "time":
        jobs = [(99, i, 30, g.TIMESTEP) for i in range(3 * args.workers)]
        with get_context("spawn").Pool(args.workers) as p:
            p.map(ae.make_pairs, jobs[:args.workers], chunksize=1)  # start-up, not timed
            t = time.time()
            p.map(ae.make_pairs, jobs[args.workers:], chunksize=1)
        rate = 60 * args.workers / (time.time() - t)
        print(f"{rate:.0f} pairs a second on {args.workers} processes: {N_PAIRS:,} in {N_PAIRS / rate / 60:.0f} min")
    elif args.step == "smoke":
        ds = ae.generate(2000, seed=98, workers=args.workers)
        took = time.time() - t0
        print(f"2,000 pairs in {took:.0f} s with start-up; redrawn {ds['redrawn']} pushes, dropped {ds['dropped']} objects")
        for name, rate in ae.EDITORS.items():
            t = time.time()
            ae.train_editor(ds, rate, epochs=2, verbose=False)
            print(f"{name}: trained 2 epochs in {time.time() - t:.0f} s & thrown away")
    elif args.step == "generate":
        path = fresh(PAIRS)
        ds = ae.generate(args.pairs, seed=0, workers=args.workers)
        np.savez_compressed(path, **ds)
        print(f"{args.pairs:,} pairs in {(time.time() - t0) / 60:.1f} min; redrawn {ds['redrawn']} pushes, "
              f"dropped {ds['dropped']} objects")
    elif args.step == "train":
        from editor.model import save_editor
        paths = {name: fresh(CKPT.format(name)) for name in ae.EDITORS}
        ds = dict(np.load(PAIRS))
        for name, rate in ae.EDITORS.items():
            print(name, flush=True)
            save_editor(ae.train_editor(ds, rate), paths[name])
        print(f"trained in {(time.time() - t0) / 60:.1f} min")
    else:
        path = fresh(OUT)
        jobs = [(i, CKPT, g.TIMESTEP, ae.CMA_WORLDS) for i in range(N_TEST)]
        with get_context("spawn").Pool(args.workers) as p:
            cells = [c for cs in p.imap(score_object, jobs) for c in cs]
        path.write_text(json.dumps(cells))
        print(tables(cells))
        print(f"\n{(time.time() - t0) / 60:.1f} min on {args.workers} processes")


if __name__ == "__main__":
    main()
