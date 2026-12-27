"""A26, afterthought: how exactly must a push start touching? EXPLORATORY.

Written after A26's scored run was read (the start does nearly all the damage), so it
has no rules & no verdict. Fresh rigs (100 & up), 1 m/s^2, every other error at the
"expected" size.

    uv run python -m payoff.bench_a26_start      # about 2 minutes, CPU only

"Told": the calibrator's simulator starts each push from the gap itself, known exactly or
to within +-0.05 mm. The editors are not retrained.
"""

import json
import time
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import bench_a22 as a22
from payoff import gantry as g
from payoff import rehearsal as r
from payoff.bench_a23 import Believed
from payoff.bench_a26 import EDITORS, EXPECTED, MAIN_ACCEL

OUT = Path("data/a26/start.json")
MM = 1e-3
FIRST_RIG, N_RIGS, N_BOXES = 100, 22, 3
# name: (lowest, highest start in mm, + = pressed on; what the simulator is told)
CONDITIONS = {
    "touching": (0, 0, None),
    "pressed on, up to 0.04": (0, 0.04, None),
    "gap 0.02": (-0.02, -0.02, None),
    "gap 0.05": (-0.05, -0.05, None),
    "gap 0.1": (-0.1, -0.1, None),
    "gap 0.3": (-0.3, -0.3, None),
    "as A26, 0.3 short to 0.04 past": (-0.3, 0.04, None),
    "as A26, told exactly": (-0.3, 0.04, 0.0),
    "as A26, told to 0.05": (-0.3, 0.04, 0.05),
}


@dataclass(frozen=True)
class Told:
    """A calibrator's simulator that also starts each push at the given place."""
    rig: r.RealRig
    draw: r.RigDraw       # its spring & pusher friction are the told ones
    box: r.BoxDraw
    luck: r.PushDraw

    @property
    def size(self):
        return self.rig.size

    def record(self, params, pushes):
        theta = np.array([params["friction"], params["mass"],
                          params["com_x"] / self.box.size[0], params["com_y"] / self.box.size[1]])
        box, sizes = replace(self.box, truth=theta), r.Sizes(contact=1.0, start=1.0)
        t, pose, force, ok = self.rig.run(self.draw, box, pushes, self.luck, sizes)
        only_view = r.Sizes()   # no lab errors in its own view
        _, frames = r.measure(t, pose, force, self.rig.dt, self.draw, box, pushes, self.luck, only_view, noise=False)
        return g.Recording(frames, ok)


def score_box(args):
    import torch
    from editor.model import load_editor
    torch.set_num_threads(1)
    rig_no, box_no = args
    rig = r.draw_rig(np.random.default_rng([26, 0, rig_no]))
    box = r.draw_box(np.random.default_rng([26, 1, rig_no, box_no]))
    base = r.draw_pushes(np.random.default_rng([26, 2, rig_no, box_no]), ae.N_PUSH)
    rng = np.random.default_rng([26, 4, rig_no, box_no])
    where, wrong = rng.uniform(size=ae.N_PUSH), rng.uniform(-1, 1, ae.N_PUSH)
    editors = {e: load_editor(a22.CKPT.format(e)).eval() for e in EDITORS}
    real_rig, sim = r.RealRig(box.size), g.Gantry(box.size)
    told_rig = r.believed(rig, EXPECTED)
    draw = replace(rig, stiffness=told_rig.stiffness, pusher_friction=told_rig.pusher_friction, torsional=0.0)
    out = {}
    try:
        for name, (low, high, told) in CONDITIONS.items():
            luck = replace(base, start=MM * (low + (high - low) * where))
            pushes, real, _ = r.record(real_rig, np.random.default_rng([26, 3, rig_no, box_no]),
                                       rig, box, luck, EXPECTED, MAIN_ACCEL)
            model = Believed(sim, told_rig) if told is None else Told(
                real_rig, draw, box, replace(luck, start=luck.start + MM * told * wrong))
            out[name] = {e: a22.errors(ae.calibrate(m, ae.EDITORS[e], model, pushes, real, box.guess),
                                       box.truth, box.size) for e, m in editors.items()}
    finally:
        real_rig.close()
        sim.close()
    return out


def main():
    path, t = a22.fresh(OUT), time.time()
    jobs = [(FIRST_RIG + i, j) for j in range(N_BOXES) for i in range(N_RIGS)]
    with get_context("spawn").Pool(22) as p:
        boxes = p.map(score_box, jobs, 1)
    path.write_text(json.dumps(boxes))
    print(f"{len(boxes)} boxes on {N_RIGS} rigs, {(time.time() - t) / 60:.1f} min\n")
    print("| start, mm | " + " | ".join(EDITORS) + " |\n|---|" + "---|" * len(EDITORS))
    for name in CONDITIONS:
        print(f"| {name} | " + " | ".join(" / ".join(
            f"{np.median([b[name][e][p] for b in boxes]):.1f}" for p in ("friction", "mass")) for e in EDITORS) + " |")


if __name__ == "__main__":
    main()
