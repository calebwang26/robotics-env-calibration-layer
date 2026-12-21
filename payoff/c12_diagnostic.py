"""C12 diagnostic: a simulator check of the planners, no learned model, nothing tuned.

The TRUTH row only (the planner is handed the true four numbers), on C10's 14
objects, 5 draws each (C10's seeds & streams), in three realities, for the
scan-aware planner (payoff/scan_world.py) & for C6's box planner:

    a  reality = the planner's own world: the same shape & the planner's contact
       settings (zero mismatch; should land near C6's 1.1 cm)
    b  the same shape with C10's changed contact settings (bench_v1.REAL_*)
    c  C10's full reality: (b) plus envs/noise.py's camera noise. The camera only
       sees test pushes & the truth row makes none, so (c) must equal (b).

Box planner: reality is a box of the table's size; scan-aware planner: the scan.
Reality starts from its own 1 s rest pose, as in C10.

    uv run python -m payoff.c12_diagnostic --processes 4
"""

import argparse
import json
import math
import multiprocessing
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from payoff import bench_v1 as bv
from payoff import real_objects as ro
from payoff.env import BOX_ID, N_STATE, Simulator, pushing_xml
from payoff.experiment import TARGET_DISTANCE
from payoff.planner import PlannerConfig
from payoff.scan_world import ScanSim, true_numbers

CASES = ("a", "b", "c")
TRUTH = ro.Row("truth", "truth")


class ChangedContactBox(Simulator):
    """A box of the given size with C10's changed contact settings (reality b & c)."""

    def __init__(self, size, nthread=1):
        super().__init__(nthread=nthread, size=size)
        root = ET.fromstring(pushing_xml(size))
        root.find("option").set("cone", bv.REAL_CONE)
        geom = root.find(f".//body[@name='{BOX_ID}']/geom")
        geom.set("condim", str(bv.REAL_CONDIM))
        geom.set("friction", f"0.5 {bv.REAL_TORSION} 0.0001")
        f = bv.REAL_PUSHER_FRICTION
        root.find("contact/pair").set("friction", f"{f} {f} 0.005 0.0001 0.0001")
        self.base = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self._datas = [mujoco.MjData(self.base) for _ in range(self.nthread)]


def rest(model):
    """Reality's start: left alone for 1 s away from the pusher, moved back to the origin."""
    data = mujoco.MjData(model)
    data.qpos[7:9] = [100.0, 100.0]
    mujoco.mj_forward(model, data)
    for _ in range(round(bv.REST_SECONDS / model.opt.timestep)):
        mujoco.mj_step(model, data)
    data.qpos[0:2] = 0.0
    data.qvel[:] = 0.0
    data.time = 0.0
    state = np.zeros(N_STATE)
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return state


def run_object(job):
    obj, seeds = job
    box, scan, real_scan = Simulator(nthread=1, size=obj["size"]), ScanSim(obj), bv.RealSim(obj)
    real_box = ChangedContactBox(obj["size"])
    config = PlannerConfig()
    out = []
    try:
        for seed in seeds:
            rng = np.random.default_rng([seed, 0])
            friction = float(rng.uniform(*bv.FRICTION_DRAW))
            distance, direction = rng.uniform(*TARGET_DISTANCE), rng.uniform(-math.pi, math.pi)
            target = distance * np.array([math.cos(direction), math.sin(direction)])
            size = tuple(obj["scan_size"])
            scan_obj = {**obj, "size": size}
            box_true, scan_true = bv.true_numbers(obj, friction), true_numbers(obj, friction)
            ep = {"seed": seed, "object": obj["scan"], "do_nothing": float(np.linalg.norm(target))}
            for planner, sim, true, o, cfg, realities in (
                    ("box", box, box_true, obj, ro.planner_config(obj["size"], config),
                     {"a": (box, box.model_with(box_true)),
                      "b": (real_box, real_box.model_with(box_true))}),
                    ("scan", scan, scan_true, scan_obj, ro.planner_config(size, config),
                     {"a": (scan, scan.model_with(scan_true)),
                      "b": (real_scan, real_scan.model_with(friction))})):
                realities["c"] = realities["b"]  # the camera only matters on test pushes
                for case in CASES:
                    real_sim, real = realities[case]
                    start = rest(real)
                    if planner == "scan":
                        scan.start = scan.seen(start)  # as payoff/bench_c12.py: the observed pose
                    ep[f"{planner} {case}"] = bv.play_row(sim, real_sim, real, start, target, true, o,
                                                          TRUTH, seed, cfg)
            out.append(ep)
    finally:
        for s in (box, scan, real_scan, real_box):
            s.close()
    return out


def table(results, objects):
    lines = ["| planner | reality | open-loop mean, cm | median | lost | closed-loop mean, cm | median | lost |",
             "|---|---|---|---|---|---|---|---|"]
    names = {"a": "a: own world (no mismatch)", "b": "b: C10's contact", "c": "c: C10's full reality"}
    for planner in ("box", "scan"):
        for case in CASES:
            cells = []
            for mode in ("open", "closed"):
                v = np.array([e[f"{planner} {case}"][mode] for e in results])
                lost = np.mean([e[f"{planner} {case}"][mode + "_lost"] for e in results])
                cells += [f"{100 * v.mean():.1f}", f"{100 * np.median(v):.1f}", f"{lost:.0%}"]
            lines.append(f"| {planner} | {names[case]} | " + " | ".join(cells) + " |")
    still = np.mean([e["do_nothing"] for e in results])
    lines.append(f"| (not pushing) | | {100 * still:.1f} | | | | | |")
    per = ["", "| object | " + " | ".join(f"{p} {c}" for p in ("box", "scan") for c in CASES) + " |",
           "|---|" + "---|" * 6]
    for obj in objects:
        mine = [e for e in results if e["object"] == obj["scan"]]
        per.append(f"| {obj['name']} | " + " | ".join(
            f"{100 * np.mean([e[f'{p} {c}']['open'] for e in mine]):.1f}" for p in ("box", "scan") for c in CASES) + " |")
    return "\n".join(lines + per)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    objects = bv.load_objects(a.only)
    jobs = [(o, [1000 * o["id"] + d for d in range(a.draws)]) for o in objects]
    with multiprocessing.get_context("spawn").Pool(a.processes) as pool:
        results = [e for part in pool.map(run_object, jobs) for e in part]
    os.makedirs(os.path.join("data", "c12"), exist_ok=True)
    with open(os.path.join("data", "c12", "diagnostic.json"), "w") as f:
        json.dump(results, f)
    print(table(results, objects))


if __name__ == "__main__":
    main()
