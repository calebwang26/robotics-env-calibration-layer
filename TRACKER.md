# Tracker

The only list of work for this repo. If it isn't here, it isn't planned. Kept up to date by the coordinating ("master") agent: updated when a PR opens, merges or is sent back.

Status values: `todo`, `in progress`, `in review`, `done`, `blocked`, `not planned` (in the long-term vision, no work scheduled).

## People & areas

| Who | Area |
|---|---|
| calebwang26 (owner) | project direction, approvals; Part B: looking up & predicting physics |
| Titanicspike | Part A: calibration by pushing |
| coding agent (Caleb's Claude Code) | builds Part B items for Caleb; sends every change as a PR |
| master agent (Caleb's Claude Code chat) | review, merging, conflicts, this tracker |

Item numbers match the component tables in `README.md`, which explain what each one is.

## Part A: calibration by pushing

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| A1 | Push scene | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A2 | Data generator | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A3 | Editor model & training loop (code only; not yet fully trained) | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A4 | Baselines & scoreboard | done | master agent | [#1](https://github.com/calebwang26/robotics-env-calibration-layer/pull/1) |
| A5 | First real training run, results in `RESULTS.md` | todo | Titanicspike |  |
| A6 | More shapes & held-out shape test | todo | Titanicspike |  |
| A7 | GPU data generation (MuJoCo Warp), 100k+ pairs | todo | Titanicspike |  |
| A8 | Active probing | todo | Titanicspike |  |
| A9 | Differentiable scene (MJX) | todo | Titanicspike |  |
| A10 | Gradient refinement | todo | Titanicspike |  |
| A11 | Refinement comparison | todo | Titanicspike |  |

## Part B: looking up & predicting physics

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| B1 | Data: train the predictor on ABO (direct download), holding out the ABO-500 test objects. No hand-weighed objects (owner's decision); testing uses public datasets only | in progress | calebwang26 (with coding agent) | |
| B2 | Object describer | todo | calebwang26 (with coding agent) | |
| B3 | Search with cache | todo | calebwang26 (with coding agent) | |
| B4 | Match checker | todo | calebwang26 (with coding agent) | |
| B5 | Spec extractor | todo | calebwang26 (with coding agent) | |
| B6 | Estimate builder & material tables | todo | calebwang26 (with coding agent) | |
| B7 | Learned estimator | todo | calebwang26 (with coding agent) | |
| B8 | Anchoring | todo | calebwang26 (with coding agent) | |
| B9 | Evaluation (four setups) | todo | calebwang26 (with coding agent) | |
| B10 | Self-learning loop | todo | calebwang26 (with coding agent) | |
| B11 | Joints from manuals | todo | calebwang26 (with coding agent) | |

## Part C: joining the two & showing the payoff

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| C1 | Shared estimate format | done | coding agent | [#3](https://github.com/calebwang26/robotics-env-calibration-layer/pull/3) |
| C2 | Scene builder | todo | unassigned | |
| C3 | Payoff experiment | todo | unassigned | |
| C4 | Real-robot check (optional) | not planned | unassigned | |
| C5 | Scan intake | not planned | unassigned | |

## Setup & tooling

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| S1 | CUDA build of PyTorch on Windows | done | Titanicspike | [#2](https://github.com/calebwang26/robotics-env-calibration-layer/pull/2) |

## Follow-ups noticed in review (Part A, for Titanicspike)

Reported by the coding agent while reading the code; not yet verified by the master agent. None blocks anything.

- Data generator draws the nominal & real parameters independently, so the nominal guess carries no information about the real value. In the real pipeline Part B supplies a prior; worth deciding whether training data should reflect that.
- The pusher start position isn't saved in the dataset; eval rebuilds it from float32 observations, which puts a small floor (reported mean 0.005 cm) under every trajectory-error number.
- `editor/train.py`: printed `train_nll` is the last batch only; checkpoints store bare weights with no model config or parameter ranges; no `--seed` flag.
- `datagen/generate.py` has no `--split` or `--workers` flags.
- Scene simplifications to state in `RESULTS.md`: inertia stays that of a uniform box when the center of mass shifts; observations are noise-free.
- A7 may not be needed yet: CPU generation is estimated at a few minutes for 100k pairs on this scene.
- A8 needs a model change first: the editor is fixed at 3 pushes.

## Waiting on the owner

- Nothing right now.

## Owner decisions

| Date | Decision | Covers |
|---|---|---|
| 2026-12-19 | Repo is public; private planning notes (`HANDOFF.md`, `CLAUDE.md`) stay out of it | first push of `main` & the Phase 1 scaffold PR |
| 2026-12-19 | `main` is protected: changes land through PRs merged by the master agent | all contributors |
| 2026-12-19 | Super simple changes (repo setup, tracker & doc upkeep) don't need review | master agent's own housekeeping commits |
| 2026-12-19 | Tracker lives in `TRACKER.md` | |
| 2026-12-19 | Budget of $300 for the Anthropic API, spent at the master agent's discretion ("don't spend unwisely"). Read as a one-time total, not monthly | Anthropic API calls only (not AWS or other services); coding agents still ask the master agent first |
| 2026-12-19 | Automate as much as possible: the master agent merges reviewed work without waiting for human sign-off; teammates are told after, not asked before | all PRs; not spending, deletions, secrets or public releases |
| 2026-12-19 | No hand-weighed or physically measured objects; use online datasets only | Part B data & evaluation |
| 2026-12-19 | Caleb takes Part B, Titanicspike takes Part A | owners of all A & B items |
| 2026-12-19 | The full Part A, B & C breakdown goes in the public `README.md` | README only |
| 2026-12-19 | Claude API is fine for the search layer; key lives in a git-ignored `.env` | Part B search |

## Spend log

Budget: $300 total, Anthropic API only. Spent so far: $0.

| Date | What | Estimated cost | Actual cost |
|---|---|---|---|
