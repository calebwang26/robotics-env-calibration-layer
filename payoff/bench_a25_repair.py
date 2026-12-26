"""A25, step 2: the rig's contact calibrated once from three known boxes.

Rules: `docs/a25_rules.md`, "Step 2" (committed before this code). Step 1
(`payoff/bench_a25.py`) found that the friction cone does the damage, so the
repair chooses the simulator's cone as well as its two contact numbers.

    uv run python -m payoff.bench_a25_repair time     # allowed check: timing only
    uv run python -m payoff.bench_a25_repair score    # the one run (needs checkpoints/a22_*.pt)
    uv run python -m payoff.bench_a25_repair tables   # print the tables again

CPU only.
"""

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import gantry as g
from payoff.bench_a23 import Believed, good, index_cells, medians, ratio, values
from payoff.editor import to_params
from payoff.env import BOX_ID

OUT = Path("data/a25/step2.json")
ROWS = ("E80", "E320")
PARAMS = ("friction", "mass")
FIRST, N_TEST = 500, 500   # fresh objects: A22's draw, 500 to 999

N_KITS, KIT_BOXES, KIT_ACCEL, KIT_RATE = 10, 3, 1.0, 80
CONES = ("elliptic", "pyramidal")
# Fitted numbers' ranges, log scale: the rig's contact, then each box's friction
CONTACT_LOW, CONTACT_HIGH = np.log([0.05, 0.0005]), np.log([1.0, 0.03])
CONTACT_START = np.log([0.3, 0.002])
BOX_LOW = np.array([math.log(ae.SPACE.friction_low), -ae.SPACE.com_limit, -ae.SPACE.com_limit])
BOX_HIGH = np.array([math.log(ae.SPACE.friction_high), ae.SPACE.com_limit, ae.SPACE.com_limit])
BOX_START = np.array([math.log(0.35), 0.0, 0.0])
FIT_WORLDS, FIT_POP, FIT_STEP = 1100, 16, 0.2   # candidates per cone, a generation, share of a range


@dataclass(frozen=True)
class Directional(g.Reality):
    """Table friction across the push direction, as a share of that along it."""
    across: float = 1.0


class Rig(g.Gantry):
    """The rig on a table whose friction may depend on direction. MuJoCo gives such
    friction only to explicit contact pairs, so this one has a pair for box & table;
    the contact's first axis is the table's y (across), its second x (along), however
    the box is turned."""

    def __init__(self, size, timestep=g.TIMESTEP):
        super().__init__(size, timestep)
        root = ET.fromstring(g.rig_xml(self.size, timestep))
        ET.SubElement(root.find("contact"), "pair", name=f"{BOX_ID}:table", geom1="table", geom2=BOX_ID,
                      condim="3")
        self.base = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self._data = [mujoco.MjData(self.base)]

    def model_with(self, params, reality=g.SAME):
        model = super().model_with(params, reality)
        model.pair_friction[model.pair(f"{BOX_ID}:table").id, 0] *= reality.across
        return model


def rig_for(reality, size, timestep):
    return (Rig if isinstance(reality, Directional) else g.Gantry)(size, timestep)


GAP = g.REALITIES["contact gap"]
KIT_REALITIES = {"same": g.SAME, "all": GAP, "all but cone": replace(GAP, cone="elliptic"),
                 "directional 0.7": Directional(across=0.7)}
CALIBRATED = "calibrated"
# condition: (reality, what the calibrator's simulator takes the contact to be)
CONDITIONS = {
    "same": (g.SAME, g.SAME),
    "same, calibrated": (g.SAME, CALIBRATED),
    "all": (GAP, g.SAME),
    "all, calibrated": (GAP, CALIBRATED),
    "all, told": (GAP, GAP),
    "all, told cone": (GAP, g.Reality(cone=GAP.cone)),
    "all but cone": (KIT_REALITIES["all but cone"], g.SAME),
    "all but cone, calibrated": (KIT_REALITIES["all but cone"], CALIBRATED),
    **{f"all, told friction {f:g}": (GAP, replace(GAP, pusher_friction=f)) for f in (0.3, 0.4, 0.6, 0.7)},
    **{f"all, told torsional {t:g}": (GAP, replace(GAP, torsional=t)) for t in (0.0, 0.01, 0.02)},
    **{f"directional {r:g}": (Directional(across=r), g.SAME) for r in (0.9, 0.8, 0.7)},
    "directional 0.7, calibrated": (KIT_REALITIES["directional 0.7"], CALIBRATED),
}


def kit_name(condition):
    return condition.split(",")[0]


# ---- calibrating the rig ------------------------------------------------------------------

@dataclass(frozen=True)
class KitBox:
    size: np.ndarray
    truth: np.ndarray    # only its mass is known to the fit
    pushes: g.Pushes
    real: np.ndarray     # noisy frames


def record_kit(kit, reality, timestep):
    """Three boxes pushed & recorded in `reality`. Kit k has the same boxes in every reality."""
    boxes = []
    for i in range(KIT_BOXES):
        rng = np.random.default_rng([3, kit, i, 25])
        size, truth = ae.sample_size(rng), ae.SPACE.from_unit(rng.uniform(size=4))
        sim = rig_for(reality, size, timestep)
        try:
            pushes, frames, _ = ae.good_pushes(rng, sim, size, ae.N_PUSH, KIT_ACCEL,
                                               [(to_params(truth, size), reality)])
        finally:
            sim.close()
        if pushes is None:
            raise RuntimeError(f"kit {kit}, box {i}: no working pushes")
        boxes.append(KitBox(size, truth, pushes, ae.add_noise(np.random.default_rng([4, kit, i, 25]), frames[0])))
    return boxes


LOW = np.concatenate([CONTACT_LOW, *[BOX_LOW] * KIT_BOXES])
SPAN = np.concatenate([CONTACT_HIGH, *[BOX_HIGH] * KIT_BOXES]) - LOW
START = (np.concatenate([CONTACT_START, *[BOX_START] * KIT_BOXES]) - LOW) / SPAN


def unpack(unit, cone, masses):
    """Unit cube -> (contact, each box's friction, mass & center of mass)."""
    v = LOW + np.asarray(unit) * SPAN
    contact = g.Reality(pusher_friction=math.exp(v[0]), torsional=math.exp(v[1]), cone=cone)
    return contact, [np.array([math.exp(f), m, x, y]) for (f, x, y), m in zip(v[2:].reshape(-1, 3), masses)]


def fit_kit(args):
    """One kit with one cone: the best contact found & its loss."""
    import cma
    name, kit, cone, timestep, worlds = args
    boxes = record_kit(kit, KIT_REALITIES[name], timestep)
    masses = [b.truth[1] for b in boxes]
    sims = [g.Gantry(b.size, timestep) for b in boxes]

    def loss(unit):
        contact, thetas = unpack(unit, cone, masses)
        return float(np.mean([ae.loss_of(s.record(to_params(t, b.size), b.pushes, contact).frames, b.real, KIT_RATE)
                              for s, b, t in zip(sims, boxes, thetas)]))

    try:
        es = cma.CMAEvolutionStrategy(START, FIT_STEP, {
            "bounds": [0, 1], "seed": 100 * kit + 1, "verbose": -9, "popsize": FIT_POP, "maxfevals": worlds})
        while not es.stop():
            units = es.ask()
            es.tell(units, [loss(u) for u in units])
    finally:
        for s in sims:
            s.close()
    contact, _ = unpack(np.clip(es.result.xbest, 0, 1), cone, masses)
    return {"reality": name, "kit": kit, "cone": cone, "loss": float(es.result.fbest),
            "pusher_friction": contact.pusher_friction, "torsional": contact.torsional}


def chosen(fits):
    """{(reality, kit): the fit with the lower loss}"""
    best = {}
    for f in fits:
        key = f["reality"], f["kit"]
        if key not in best or f["loss"] < best[key]["loss"]:
            best[key] = f
    return best


def contact_of(fit):
    return g.Reality(pusher_friction=fit["pusher_friction"], torsional=fit["torsional"], cone=fit["cone"])


# ---- signature ---------------------------------------------------------------------------

ANGLES = (0, 15, 30, 45, 60, 75, 90)


def signature(reality, timestep=g.TIMESTEP, friction=0.4, speed=1.0):
    """[slowing force / (friction x weight) at each launch angle] for a sliding box."""
    size, out = (0.10, 0.10, 0.03), []
    sim = rig_for(reality, size, timestep)
    try:
        model = sim.model_with({"friction": friction, "mass": 0.4, "com_x": 0.0, "com_y": 0.0}, reality)
        for angle in np.radians(ANGLES):
            data = mujoco.MjData(model)
            data.qpos[:] = [0, 0, size[2] / 2, 1, 0, 0, 0, -1]
            data.ctrl[:] = -model.jnt_stiffness[model.joint("tip_x").id]  # holds the tip 1 m away
            for _ in range(round(g.SETTLE / timestep)):
                mujoco.mj_step(model, data)
            way = np.array([math.cos(angle), math.sin(angle)])
            data.qvel[:2] = speed * way
            skip, n = round(0.02 / timestep), round(0.2 / timestep)  # long enough to average the rattle
            for _ in range(skip):
                mujoco.mj_step(model, data)
            before = data.qvel[:2] @ way
            for _ in range(n):
                mujoco.mj_step(model, data)
            out.append(float((before - data.qvel[:2] @ way) / (n * timestep) / (friction * ae.GRAVITY)))
    finally:
        sim.close()
    return out


SIGNATURES = {"elliptic": g.SAME, "pyramidal": g.Reality(cone="pyramidal"),
              "directional 0.7": KIT_REALITIES["directional 0.7"]}


# ---- scoring -----------------------------------------------------------------------------

def score_object(args):
    """One object through every condition, with A22's random streams for its number."""
    import torch
    from editor.model import load_editor
    torch.set_num_threads(1)
    index, ckpt, timestep, conditions, accels, contacts = args
    size, truth, guess = a22.test_object(index)
    editors = {name: load_editor(ckpt.format(name)).eval() for name in ROWS}
    sim, table = g.Gantry(size, timestep), Rig(size, timestep)
    out = []
    try:
        for accel in accels:
            for name in conditions:
                reality, believed = CONDITIONS[name]
                if believed == CALIBRATED:
                    believed = contacts[kit_name(name), index % N_KITS]
                rng = np.random.default_rng([1, 2, index, 22])
                pushes, frames, bad = ae.good_pushes(
                    rng, table if isinstance(reality, Directional) else sim, size, ae.N_PUSH, accel,
                    [(to_params(truth, size), reality)])
                cell = {"object": index, "accel": accel, "condition": name, "truth": truth.tolist(),
                        "redrawn": bad, "rows": {}}
                out.append(cell)
                if pushes is None:
                    continue  # counted as a cell without rows
                real = ae.add_noise(np.random.default_rng([1, 4, index, 22]), frames[0])
                for row, model in editors.items():
                    theta = ae.calibrate(model, ae.EDITORS[row], Believed(sim, believed), pushes, real, guess)
                    cell["rows"][row] = {"theta": theta.tolist(), **a22.errors(theta, truth, size)}
    finally:
        sim.close()
        table.close()
    return out


# ---- verdicts & printing -------------------------------------------------------------------

def repaired(by, accels, row="E80"):
    if all(good(by, "all, calibrated", a, row) for a in accels):
        return "yes"
    better = all(ratio(by, a, ("all, calibrated", row), ("all", row), p)[2] < 1 for a in accels for p in PARAMS)
    return "partly" if better or any(good(by, "all, calibrated", a, row) for a in accels) else "no"


def passes(by, name, accels, row="E80"):
    return all(good(by, name, a, row) for a in accels)


RATIOS = [("all, calibrated", "all"), ("all, calibrated", "all, told"), ("all, calibrated", "same"),
          ("all, told", "all"), ("all, told cone", "all"), ("same, calibrated", "same"),
          ("all but cone", "same"), ("all but cone, calibrated", "all but cone"),
          ("directional 0.9", "same"), ("directional 0.8", "same"), ("directional 0.7", "same"),
          ("directional 0.7, calibrated", "directional 0.7")]


def tables(result):
    by, accels = index_cells(result["cells"]), a22.ACCELS
    head = " | ".join(f"{r}, {a:g}" for r in ROWS for a in accels)
    counts = [len(v) for v in by.values()]
    lines = [f"{min(counts)} to {max(counts)} objects a cell; "
             f"{sum(c['redrawn'] for c in result['cells'])} pushes redrawn"]

    def table(title, entry):
        lines.extend(["", title, "", f"| condition | {head} |", "|---|" + "---|" * (len(ROWS) * len(accels))])
        for c in CONDITIONS:
            lines.append(f"| {c} | " + " | ".join(entry(c, a, r) for r in ROWS for a in accels) + " |")

    def median_entry(c, a, r):
        text = " / ".join(f"{m:.1f}" for m in medians(by, c, a, r))
        return f"**{text}**" if good(by, c, a, r) else text

    table("Median error, %, friction / mass (bold: both at most 10%):", median_entry)
    table("Worst tenth, %, friction / mass:", lambda c, a, r: " / ".join(
        f"{np.percentile(values(by, c, a, r, p), 90):.1f}" for p in PARAMS))
    table("Median signed error, %, friction / mass:", lambda c, a, r: " / ".join(
        "{:+.1f}".format(100 * np.median([x["rows"][r]["theta"][i] / x["truth"][i] - 1 for x in by[c, a].values()]))
        for i in range(2)))
    table("Center of mass, median error, mm:", lambda c, a, r: f"{np.median(values(by, c, a, r, 'com_mm')):.1f}")

    for r in ROWS:
        lines += ["", f"{r}, paired error ratios, friction; mass [95%]:", "",
                  "| comparison | " + " | ".join(f"{a:g} m/s^2" for a in accels) + " |", "|---|" + "---|" * len(accels)]
        for x, y in RATIOS:
            lines.append(f"| {x} / {y} | " + " | ".join("; ".join(
                "{:.2f} [{:.2f}, {:.2f}]".format(*ratio(by, a, (x, r), (y, r), p)) for p in PARAMS)
                for a in accels) + " |")

    lines += ["", "Kits (loss with the elliptic / pyramidal cone; what was kept):", "",
              "| reality | kit | losses | cone kept | pusher friction | torsional, m |", "|---|---|---|---|---|---|"]
    best, loss = chosen(result["fits"]), {(f["reality"], f["kit"], f["cone"]): f["loss"] for f in result["fits"]}
    for (name, kit), f in sorted(best.items()):
        lines.append(f"| {name} | {kit} | {loss[name, kit, 'elliptic']:.2f} / {loss[name, kit, 'pyramidal']:.2f} | "
                     f"{f['cone']} | {f['pusher_friction']:.3f} | {f['torsional']:.4f} |")

    lines += ["", "Slowing force / (friction x weight) of a sliding box, by direction:", "",
              "| table | " + " | ".join(f"{a} deg" for a in ANGLES) + " |", "|---|" + "---|" * len(ANGLES)]
    lines += [f"| {n} | " + " | ".join(f"{v:.2f}" for v in s) + " |" for n, s in result["signature"].items()]

    for r in ROWS:
        yes = lambda n: "yes" if passes(by, n, accels, r) else "no"
        lines += ["", f"Verdicts, {r}:", f"- repaired: {repaired(by, accels, r)}",
                  f"- harmless: same {yes('same, calibrated')}, all but cone {yes('all but cone, calibrated')}"]
        lines += [f"- {n}: {yes(n)}" for n in CONDITIONS if n.startswith(("all, told ", "directional"))]
    lines.append("")
    for name, reality in KIT_REALITIES.items():
        kept = [f["cone"] for (n, _), f in best.items() if n == name]
        right = "no right one" if isinstance(reality, Directional) else f"{kept.count(reality.cone)} of {len(kept)} right"
        lines.append(f"- cone kept, {name}: " + ", ".join(f"{c} {kept.count(c)}" for c in CONES) + f" ({right})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["time", "score", "tables"])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--objects", type=int, default=N_TEST)
    args = ap.parse_args()
    t0, w = time.time(), args.workers
    if args.step == "time":  # kits & objects outside the scored ones; full batches of w
        stand_in = {(n, k): g.SAME for n in KIT_REALITIES for k in range(N_KITS)}
        part = ("all", "all, calibrated", "directional 0.7")
        with get_context("spawn").Pool(w) as p:
            p.map(score_object, [(200_000 + i, a22.CKPT, g.TIMESTEP, part[:1], (1.0,), stand_in) for i in range(w)], 1)
            t = time.time()  # start-up is not timed
            p.map(fit_kit, [("all", 1000 + i, CONES[i % 2], g.TIMESTEP, 48) for i in range(w)], 1)
            fit = (time.time() - t) / 48 * FIT_WORLDS * math.ceil(len(KIT_REALITIES) * N_KITS * 2 / w)
            t = time.time()
            p.map(score_object, [(100_000 + i, a22.CKPT, g.TIMESTEP, part, (1.0,), stand_in) for i in range(2 * w)], 1)
            cell = (time.time() - t) / (2 * w * len(part))
        print(f"kits about {fit / 60:.0f} min, scoring about "
              f"{cell * args.objects * len(CONDITIONS) * len(a22.ACCELS) / 60:.0f} min")
        return
    if args.step == "score":
        path = a22.fresh(OUT)
        with get_context("spawn").Pool(w) as p:
            fits = p.map(fit_kit, [(n, k, c, g.TIMESTEP, FIT_WORLDS) for n in KIT_REALITIES
                                   for k in range(N_KITS) for c in CONES], 1)
            print(f"kits fitted after {(time.time() - t0) / 60:.1f} min", flush=True)
            contacts = {k: contact_of(f) for k, f in chosen(fits).items()}
            cells = [c for cs in p.imap(score_object, [
                (FIRST + i, a22.CKPT, g.TIMESTEP, tuple(CONDITIONS), a22.ACCELS, contacts)
                for i in range(args.objects)]) for c in cs]
        path.write_text(json.dumps({"fits": fits, "cells": cells,
                                    "signature": {n: signature(r) for n, r in SIGNATURES.items()}}))
        print(f"{(time.time() - t0) / 60:.1f} min on {w} processes")
    print(tables(json.loads(OUT.read_text())))


if __name__ == "__main__":
    main()
