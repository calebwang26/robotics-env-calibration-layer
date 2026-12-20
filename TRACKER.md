# Tracker

The only list of work for this repo. If it isn't here, it isn't planned. Kept up to date by the coordinating ("master") agent: updated when a PR opens, merges or is sent back.

Status values: `todo`, `in progress`, `in review`, `done`, `blocked`.

## People & areas

| Who | Area |
|---|---|
| calebwang26 (owner) | project direction, approvals |
| Titanicspike | teammate; area not yet assigned |
| master agent (Caleb's Claude Code chat) | review, merging, conflicts, this tracker |

## Phase 1: simulation editor, sim-to-sim

| # | Item | Status | Owner | PR |
|---|---|---|---|---|
| 1.1 | Push-box MuJoCo scene with hidden friction, mass & center of mass | in review | master agent | (pending) |
| 1.2 | Paired-trajectory data generator | in review | master agent | (pending) |
| 1.3 | Editor model & training loop | in review | master agent | (pending) |
| 1.4 | Evaluation: parameter error & re-simulated trajectory error | in review | master agent | (pending) |
| 1.5 | Baselines: CMA-ES per environment, mean prior, random guess | in review | master agent | (pending) |
| 1.6 | First full training run & results table in `RESULTS.md` | todo | unassigned | |
| 1.7 | Held-out shapes (cylinder, L-shape) for generalization tests | todo | unassigned | |
| 1.8 | Active probing experiment: informative pushes vs random pushes | todo | unassigned | |
| 1.9 | Scale data generation to 100k pairs (MuJoCo Warp on GPU) | todo | unassigned | |

Later phases are planned but not broken into tasks yet; ask Caleb.

## Waiting on the owner

- Which area does Titanicspike own?

## Owner decisions

| Date | Decision | Covers |
|---|---|---|
| 2026-12-19 | Repo is public; private planning notes (`HANDOFF.md`, `CLAUDE.md`) stay out of it | first push of `main` & the Phase 1 scaffold PR |
| 2026-12-19 | `main` is protected: changes land through PRs merged by the master agent | all contributors |
| 2026-12-19 | Super simple changes (repo setup, tracker & doc upkeep) don't need review | master agent's own housekeeping commits |
| 2026-12-19 | Tracker lives in `TRACKER.md` | |
