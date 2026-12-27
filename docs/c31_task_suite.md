# C31: which kinds of tasks does calibration help?

Agreed by the owner 2026-12-27, while C30's full run was going & before anyone had looked at its scores. This file fixes the tasks & the predictions. Each task still gets its own detailed rules, cost & owner's yes before a large run.

**Why.** C30's box shoving was designed so that weight matters. A win there says only that calibration helps when the physics is hard to ignore. The claim we can test is not "it helps all of robotics", but **where it helps, where it doesn't, & whether that can be told in advance.**

## The tasks

| | task | made by | what should matter | order |
|---|---|---|---|---|
| 1 | Shove a box to a target (C30) | us | weight & friction | running |
| 2 | FetchSlide: hit a puck so that it slides to a target (C29) | gymnasium-robotics, changed in the four ways `docs/c29_rules.md` lists | friction | next, after C30's result |
| 3 | FetchPush: push a block to a target, in contact all the way | gymnasium-robotics | friction, a little | then |
| 4 | FetchReach: move the hand to a point | gymnasium-robotics | nothing about any object | then |

Task 4 has no object, so it can only show that our procedure doesn't create a gain out of nothing. It is a check on us, not evidence for calibration.

**Changes to a stock task are kept to what the comparison needs, & every one is listed.** FetchSlide needed four, so it must not be presented as the unchanged benchmark.

**Not included, & why.** Picking up & placing: grasping would have to be rebuilt in the second engine. Doors & drawers: the push layer doesn't measure joints yet. Both are gaps in what we can claim, not evidence of no effect.

## Predictions, before any scored run of tasks 2 to 4

Calibrated minus uncalibrated, in points of success, tested in Drake:

| task | prediction |
|---|---|
| 2 FetchSlide | at least 20 |
| 3 FetchPush | between 0 & 15 |
| 4 FetchReach | within 3 of zero |

An unscored room check on FetchSlide had been seen before this was written: true numbers minus uncalibrated, 55.6 points. The other two are guesses. Calibrated against randomized with the same test pushes is reported for every task, with no prediction: C30's check without training & its pilot both pointed to a small gap or none.

## Rules for all tasks

1. The same versions & equal practice for every version within a task.
2. Practice in MuJoCo, test in Drake.
3. Every task is reported, also where calibration loses or a prediction is wrong.
4. No task is dropped or added because of a score. If a task fails its checks before scoring (e.g. no version can do it), that is reported too.
5. A result covers these four tasks & small policies that read positions. It says nothing directly about camera-based models or real arms.
