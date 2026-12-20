# robotics-env-calibration-layer

A learned "simulation editor": given a nominal simulation & a few trajectories from the real system, predict the physics-parameter edits (friction, mass, center of mass) that make the simulator match.

Status: early. Phase 1 (sim-to-sim, one pushed box in MuJoCo) is in progress. See `TRACKER.md` for what is built & what is next.

## Setup

```
uv sync
```

## Phase 1 pipeline

```
uv run python -m datagen.generate --n 20000 --out data/train.npz   # paired trajectories
uv run python -m editor.train --data data/train.npz --epochs 30    # train the editor
uv run python -m eval.run_phase1                                   # editor vs baselines table
```

## Contributing

Open a pull request against `main`. Direct pushes to `main` are blocked; PRs are reviewed & merged by the coordinating agent. In the PR description say what changed, what you tested & on which commit.
