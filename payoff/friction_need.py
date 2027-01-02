"""How good must a friction guess be before it helps a robot shove? (B39)

    uv run python -m payoff.friction_need        # about 5 minutes, one process, no training

C30 measured one point: friction 1.5x off costs about 10 cm (docs/c30_rules.md,
"Measured"). This fills in the smaller errors. Same planner, same ten old YCB
boxes, same targets & seeds (`bench_c30.land`, `draw`), MuJoCo on both sides.
The planner knows everything else exactly & never learns from its first push,
so this isolates the friction guess. Half the episodes have friction too high,
half too low. Needs C30's local data (data/payoff, data/idpp_friction).
"""

import numpy as np

from payoff import bench_c30 as c30
from payoff import real_objects as ro
from payoff.env import Simulator

FACTORS = (1.0, 1.1, 1.2, 1.35, 1.5)
DRAWS = 4      # per box: 40 episodes a row


def main():
    miss = {}
    frictions = c30.measured_friction()
    for scan in c30.DEV:
        obj, = ro.load_objects([scan])
        sim = Simulator(1, obj["size"])
        for i in range(DRAWS):
            seed = 100 * obj["id"] + i
            true, target = c30.draw(obj, seed, frictions)
            real = sim.model_with(true)
            for f in FACTORS:
                said = {**true, "friction": true["friction"] * f ** (1 if i % 2 else -1)}
                for pushes in (1, 2):
                    miss.setdefault((pushes, f), []).append(
                        c30.land(sim, real, said, target, seed, pushes))
        sim.close()
        print(f"{scan} done", flush=True)
    print("\n| friction off by | 1 push: median miss, cm | within 2 cm | 2 pushes: median miss, cm | within 2 cm |")
    print("|---|---|---|---|---|")
    for f in FACTORS:
        cells = []
        for pushes in (1, 2):
            d = np.array(miss[pushes, f])
            cells.append(f"{100 * np.median(d):.1f} | {(d < c30.SUCCESS_RADIUS).mean():.0%}")
        print(f"| {f:g}x | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
