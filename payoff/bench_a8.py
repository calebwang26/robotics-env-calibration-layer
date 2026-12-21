"""A8: choose the 5 calibration pushes to tell plausible numbers apart (MIT Push).

Rules: `docs/a8_rules.md` (committed before anything was scored).

C13 & A12 calibrated from 5 randomly chosen 1 cm pushes & lost to a plain
friction guess. Here the 5 pushes are chosen from the fold's other push types:

    particles   256 sets of the four numbers drawn evenly over the search box,
                each simulated on every push type's commanded path
    score       how spread out the belief stays after a set of pushes: if
                particle i were the truth, particle j stays believed in
                proportion to exp(-D_ij / (2 sigma^2)), D = C13's loss between
                their simulations, sigma = 1.5 mm; the spread is the weighted
                variance of the numbers (unit scaling), averaged over i
    (O) offline greedily the push lowering the score most, from commands only
    (S) as it goes  the same, but the belief is updated with the real recording
                of each push made, as a robot would
    (R) random  C13's own training pushes

Each set calibrates with CMA-ES (C13's (b)), A12's editor & the particles'
belief-weighted mean, & predicts the fold's 30 held-out pushes.

    uv run python -m payoff.bench_a8 particles   # simulate particles on every push type
    uv run python -m payoff.bench_a8 check       # selection end to end on simulated pushes only
    uv run python -m payoff.bench_a8 score       # the one scored run
"""

import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from payoff import a12_editor as ae
from payoff import bench_a12 as ba
from payoff import bench_c13 as c13
from payoff.metrics import bootstrap_ci
from physest.datasets import mitpush as mp

SIGMA = 0.0015          # m
N_PART = 256
PART_SEED = 81
REPEAT_SEED = 8
N_CHOOSE = c13.K_TRAIN  # 5
SIMS = Path("data/a8/particle_sims.npz")
OUT = Path("data/a8/results.json")
ZIP = ba.ZIP
CKPT = ba.CKPT
SETS = ("R", "O", "S")
CALS = ("cma", "editor", "particle")
SET_NAMES = {"R": "random (C13's)", "O": "chosen offline", "S": "chosen as it goes"}
CAL_NAMES = {"cma": "CMA-ES (608 worlds)", "editor": "editor (6 worlds)", "particle": "particle mean"}
PLAUSIBLE_MM = 10.0


def particles():
    """(unit [N, 4], theta [N, 4]): the fixed particles."""
    unit = np.random.default_rng(PART_SEED).uniform(size=(N_PART, 4))
    return unit, ae.SPACE.from_unit(unit)


def sim_type(args):
    """Worker: every particle on one commanded path -> [N, frames, 3] (NaN if blown up)."""
    tip, = args
    _, theta = particles()
    return np.stack([ae.poses(t, [tip])[0] for t in theta]).astype(np.float32)


def pair_loss(sims):
    """C13's loss between every two particles' recordings of one push: [N, frames, 3] -> [N, N].
    A blown-up simulation counts as C13's cap against everything."""
    s = sims.astype(np.float64)
    diff = s[:, None] - s[None]
    diff[..., 2] *= c13.YAW_WEIGHT
    sq = np.nan_to_num((diff ** 2).sum(-1), nan=c13.LOSS_CAP ** 2)
    return np.minimum(sq, c13.LOSS_CAP ** 2).mean(-1)


def loss_to(sims, real):
    """C13's loss of each particle's recording against one real recording: -> [N]."""
    diff = sims.astype(np.float64) - real[None]
    diff[..., 2] *= c13.YAW_WEIGHT
    sq = np.nan_to_num((diff ** 2).sum(-1), nan=c13.LOSS_CAP ** 2)
    return np.minimum(sq, c13.LOSS_CAP ** 2).mean(-1)


def score(d, prior, unit):
    """Expected spread of the belief: for each possible truth i (weight prior_i),
    the variance (unit scaling, summed over the four numbers) of particles j
    weighted prior_j * exp(-d_ij / (2 sigma^2)). d [N, N], prior [N], unit [N, 4]."""
    logw = np.log(np.maximum(prior, 1e-300))[None] - d / (2 * SIGMA ** 2)
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    mean = w @ unit
    var = w @ (unit ** 2).sum(1) - (mean ** 2).sum(1)
    return float(prior @ var)


def choose_offline(dists, candidates, unit, n=N_CHOOSE):
    """Greedy: the candidate (index into dists) lowering the score most, n times."""
    prior = np.full(len(unit), 1 / len(unit))
    acc, chosen = np.zeros_like(dists[0]), []
    for _ in range(n):
        best = min((k for k in candidates if k not in chosen), key=lambda k: score(acc + dists[k], prior, unit))
        chosen.append(best)
        acc = acc + dists[best]
    return chosen


def choose_as_it_goes(dists, candidates, unit, record, n=N_CHOOSE):
    """record(k) -> loss of every particle against the real recording of push type k
    ([N], from the particles simulated on that push's own path). Returns (chosen,
    final belief [N])."""
    logw, chosen = np.zeros(len(unit)), []
    for _ in range(n):
        prior = np.exp(logw - logw.max())
        prior /= prior.sum()
        best = min((k for k in candidates if k not in chosen), key=lambda k: score(dists[k], prior, unit))
        chosen.append(best)
        logw = logw - record(best) / (2 * SIGMA ** 2)
    belief = np.exp(logw - logw.max())
    return chosen, belief / belief.sum()


def belief_after(losses):
    """Belief over particles from summed losses against real recordings [N]."""
    logw = -losses / (2 * SIGMA ** 2)
    w = np.exp(logw - logw.max())
    return w / w.sum()


def particle_mean(belief, unit):
    return ae.SPACE.from_unit(np.clip(belief @ unit, 0, 1))


# ---- the run ---------------------------------------------------------------------------

def setup(zip_path=ZIP):
    z = mp.PushZip(zip_path)
    skip = mp.unreliable(Path(zip_path).parent)
    folds = c13.draw_folds(z.names(), skip)
    pool = ae.push_pool(z, skip)
    keys = [mp.push_type(reps[0]) for reps in pool]
    return z, folds, pool, keys


def simulate_particles(pool, zip_path, processes):
    z = mp.PushZip(zip_path)
    tips = [z.load(reps[0]).tip for reps in pool]   # first repeat in sorted order
    with Pool(processes) as p:
        sims = p.map(sim_type, [(t,) for t in tips])
    return np.stack(sims)                           # [types, N, frames, 3]


def fold_repeats(pool, index):
    rng = np.random.default_rng([REPEAT_SEED, index])
    return [reps[rng.integers(len(reps))] for reps in pool]


def particle_losses(z, names):
    """For pushes `names`: (pushes, summed loss of every particle against their real recordings)."""
    _, theta = particles()
    pushes = [z.load(n) for n in names]
    total = np.zeros(N_PART)
    for p in pushes:
        real = p.object_at(ae.frames_of(p.tip))
        sims = np.stack([ae.poses(t, [p.tip])[0] for t in theta])
        total += loss_to(sims, real)
    return pushes, total


def run_fold(args):
    import torch
    torch.set_num_threads(1)
    index, fold, zip_path, sims_path = args
    z = mp.PushZip(zip_path)
    pool, keys = _pool_keys(z, zip_path)
    unit, theta = particles()
    with np.load(sims_path) as f:
        sims = f["sims"]
    dists = [pair_loss(s) for s in sims]
    test_types = {mp.push_type(n) for n in fold["test"]}
    candidates = [k for k, key in enumerate(keys) if key not in test_types]
    reps = fold_repeats(pool, index)
    t0 = time.time()

    sets, beliefs = {}, {}
    sets["R"] = list(fold["train"])
    o = choose_offline(dists, candidates, unit)
    sets["O"] = [reps[k] for k in o]

    def record(k):
        _, loss = particle_losses(z, [reps[k]])
        return loss
    s, beliefs["S"] = choose_as_it_goes(dists, candidates, unit, record)
    sets["S"] = [reps[k] for k in s]
    for name in ("R", "O"):
        _, loss = particle_losses(z, sets[name])
        beliefs[name] = belief_after(loss)

    editor = ae.load(ae_ckpt())
    thetas, worlds = {}, {}
    for name, names in sets.items():
        pushes = [z.load(n) for n in names]
        fit, _, used = c13.calibrate(pushes, c13.FIT_B, False, index)
        thetas[f"cma_{name}"] = np.array([fit[n] for n in ae.NAMES])
        thetas[f"editor_{name}"] = ae.calibrate(editor, pushes, ae.DEFAULTS)["theta"]
        thetas[f"particle_{name}"] = particle_mean(beliefs[name], unit)
        worlds[name] = used
    thetas["a_defaults"], thetas["d_measured"], thetas["g_middle"] = ae.DEFAULTS, ae.MEASURED, ae.MIDDLE

    rows = []
    for n in fold["test"]:
        push = z.load(n)
        row = {"name": n, "travel": push.travel()}
        for key, th in thetas.items():
            body, contact = ae.world(th)
            row[key] = c13.final_errors(ae.safe_replay(body, contact, push.tip, [push.tip[-1, 0]])[0], push)
        rows.append(row)
    return {"fold": index, "sets": sets, "thetas": {k: [float(x) for x in v] for k, v in thetas.items()},
            "worlds_cma": worlds, "seconds": time.time() - t0, "rows": rows}


_CACHE = {}


def _pool_keys(z, zip_path):
    if "pool" not in _CACHE:
        pool = ae.push_pool(z, mp.unreliable(Path(zip_path).parent))
        _CACHE["pool"] = (pool, [mp.push_type(r[0]) for r in pool])
    return _CACHE["pool"]


def ae_ckpt():
    return str(CKPT)


# ---- tables ------------------------------------------------------------------------------

def row_keys():
    keys = [(f"{c}_{s}", f"{CAL_NAMES[c]}, {SET_NAMES[s]}") for c in CALS for s in SETS]
    return keys + [("a_defaults", "(a) MuJoCo defaults, nothing fitted"),
                   ("d_measured", "(d) measured friction, nothing fitted"),
                   ("g_middle", "(g) middle of the ranges, nothing fitted")]


def diff_ci(results, a, b, item):
    v = np.array([np.mean([r[a][item] - r[b][item] for r in f["rows"]]) for f in results])
    v = 1000 * v if item == 0 else np.degrees(v)
    lo, hi = bootstrap_ci(v, np.mean, seed=c13.SEED, n_boot=c13.N_BOOT)
    return f"{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def tables(results):
    rows = [r for f in results for r in f["rows"]]
    out = ["| row | position, mm: median | mean | angle, deg: median | mean |", "|---|---|---|---|---|"]
    for key, label in row_keys():
        pos = 1000 * np.array([r[key][0] for r in rows])
        ang = np.degrees([r[key][1] for r in rows])
        out.append(f"| {label} | {np.median(pos):.2f} | {pos.mean():.2f} | {np.median(ang):.2f} | {ang.mean():.2f} |")
    out += ["", "| first minus second, per-fold means | position, mm | angle, deg |", "|---|---|---|"]
    pairs = [(f"{c}_{s}", f"{c}_R") for c in CALS for s in ("O", "S")]
    pairs += [(f"{c}_{s}", ref) for ref in ("d_measured", "g_middle") for c in CALS for s in ("O", "S")]
    for a, b in pairs:
        out.append(f"| {a} minus {b} | {diff_ci(results, a, b, 0)} | {diff_ci(results, a, b, 1)} |")
    out += ["", "| numbers found, median over folds [min, max] | table friction | pusher friction "
            f"| center of mass from center, mm | folds within {PLAUSIBLE_MM:.0f} mm |", "|---|---|---|---|---|"]
    for c in CALS:
        for s in SETS:
            v = np.array([f["thetas"][f"{c}_{s}"] for f in results])
            com = 1000 * np.linalg.norm(v[:, 2:], axis=1)
            cells = [f"{np.median(x):.3g} [{x.min():.3g}, {x.max():.3g}]" for x in (v[:, 0], v[:, 1], com)]
            out.append(f"| {c}_{s} | {' | '.join(cells)} | {int((com <= PLAUSIBLE_MM).sum())} of {len(v)} |")
    for s in ("O", "S"):
        counts = Counter((mp.parse_name(n)["s"], mp.parse_name(n)["t"]) for f in results for n in f["sets"][s])
        top = ", ".join(f"s={k[0]:.1f} t={k[1]:+.1f} x{v}" for k, v in counts.most_common(12))
        out += ["", f"Chosen {SET_NAMES[s]} (contact point s, angle t rad; most common): {top}"]
    return "\n".join(out)


def check(zip_path, processes):
    """Selection & the particle estimate end to end on a simulated object; no real outcome read."""
    z, folds, pool, keys = setup(zip_path)
    with np.load(SIMS) as f:
        sims = f["sims"]
    unit, theta = particles()
    dists = [pair_loss(s) for s in sims]
    truth = ae.SPACE.from_unit(np.array([0.45, 0.55, 0.5, 0.5]))
    tips = [z.load(reps[0]).tip for reps in pool]
    candidates = list(range(len(pool)))
    sim_truth = {}

    def record(k):
        if k not in sim_truth:
            sim_truth[k] = ae.poses(truth, [tips[k]])[0]
        return loss_to(sims[k], sim_truth[k])
    o = choose_offline(dists, candidates, unit)
    s, belief = choose_as_it_goes(dists, candidates, unit, record)
    rand = list(np.random.default_rng(0).choice(len(pool), N_CHOOSE, replace=False))
    b_rand = belief_after(sum(record(k) for k in rand))
    prior = np.full(N_PART, 1 / N_PART)
    print("score with no pushes", round(score(np.zeros_like(dists[0]), prior, unit), 4))
    print("score random 5      ", round(score(sum(dists[k] for k in rand), prior, unit), 4))
    print("score offline 5     ", round(score(sum(dists[k] for k in o), prior, unit), 4))
    print("offline types:", [keys[k][45:-5] for k in o])
    print("as-it-goes types:", [keys[k][45:-5] for k in s])
    print("truth", np.round(truth, 4))
    print("particle mean, random:", np.round(particle_mean(b_rand, unit), 4))
    print("particle mean, as it goes:", np.round(particle_mean(belief, unit), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["particles", "check", "score"])
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--processes", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    if args.step == "particles":
        _, _, pool, _ = setup(args.zip)
        sims = simulate_particles(pool, args.zip, args.processes)
        SIMS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SIMS, sims=sims)
        print(f"{sims.shape} in {(time.time() - t0) / 60:.1f} min; blown up: {int(np.isnan(sims).any(axis=(2, 3)).sum())}")
    elif args.step == "check":
        check(args.zip, args.processes)
    else:
        _, folds, _, _ = setup(args.zip)
        with Pool(args.processes) as p:
            results = p.map(run_fold, [(i, f, args.zip, str(SIMS)) for i, f in enumerate(folds)])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1))
        print(tables(results))
        print(f"\n{(time.time() - t0) / 60:.1f} min on {args.processes} processes")


if __name__ == "__main__":
    main()
