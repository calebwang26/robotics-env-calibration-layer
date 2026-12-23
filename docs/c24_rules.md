# C24: rules for the pilot of the training experiment

Written & committed before any policy was scored on the pilot's pairs. Code: `payoff/train_push.py` (the learner), `payoff/bench_c24.py` (the arms, the run & the gates, which its `gates` computes). One run on one machine; afterwards only crash fixes, each stated.

**Question:** is a full run of the C23 plan worth its cost? The question behind it: does a push policy work better in reality if it practised in a simulator calibrated to the object & the robot?

## What this pilot can & cannot show

- **It can show** that the learner works, what it costs, whether good physics matters in this task at all, & whether wide randomization leaves room to improve.
- **It cannot show that one arm beats another.** 6 objects, 4 robots & 2 seeds are far too few, & the objects & robots were seen in earlier items. The report has no significance tests & no claims of that kind may be made from it.
- "Reality" is MuJoCo, as in Benchmark v2. The objects were studied since C6 & Part B's search was tuned on them.

## Task

One object, resting; a target 15 to 35 cm away in any direction; 3 pushes with a look after each. **Success: at rest within 2 cm of the target after the third push.** A lost object (1 m off, or tilted over 30 degrees) counts as a failure.

- **Looks** are noisy: 2 mm & 1 degree. The hand is moved along the chosen line until it touches the object, for policies & planner alike.
- **Observation, the same for every arm:** target relative to the seen object, pushes left, earlier pushes & what they were seen to do. Arm 4 also sees the 5 test pushes: the commands & 5 of the 25 frames of each film.
- **Action:** push angle (up to 86 degrees from the line to the target), sideways offset (the planner's range) & raw force, 0.05 to 30 N on a log scale, for every object & arm.
- **Reward:** how much closer the object came in the practice world, with extra weight on the last centimeters. The same for every arm.
- **Learner:** PPO, 2 layers of 128, 512 episodes per round, 10 passes, learning rate 0.001 falling to 5% of that. The same for every arm.

## Arms

| arm | practises in | policies | pushes each |
|---|---|---|---|
| 1 default | default numbers (as Benchmark v2's "defaults"), C6's robot | 12 | 1 million |
| 2 Part B guess | photo & search numbers, C6's robot | 12 | 1 million |
| 3 wide | a new world every episode, ranges below | 12 | 5 million |
| 4 wide + test pushes | as 3, & sees the 5 test pushes | 12 | 5 million, plus about 1 million test pushes |
| 5 calibrated point | Part B + 5 pushes + CMA-ES, robot from C20's fit (guarded, C6's surface) | 48 | 1 million |
| 6 calibrated narrow | as 5; the object's four numbers drawn with C16's tested std | 48 | 1 million |
| 7 true physics | every setting of the test reality | 48 | 1 million |

**References:** the planner with arm 5's & with arm 7's numbers, on the same targets, with 3 pushes, the same noisy looks & no wish to keep the object's angle, since the policies have none.

**Wide ranges,** log scale except the last: mass 0.02 to 1.5 kg, friction 0.15 to 1.0, pusher mass 0.04 to 0.5 kg, damping 0.4 to 5, pusher friction 0.16 to 0.75, force gain 0.6 to 1.5, contact time 0.01 to 0.055 s, turning resistance 0.0008 to 0.012 m; center of mass up to 25% of the side from the middle. A test checks that they cover every setting of the 4 realities, all of Benchmark v2's ranges & all 6 objects. **One mass range for all objects is very wide,** a factor of 75: arm 3 knows only the shape. A range around a guess would be a stronger opponent, but it uses the guess. If the pilot passes, the full run should consider such an arm.

**No leak:** practice gets the object's shape with its mass & sideways center of mass removed, plus the world spec. A test retrains every arm with all true numbers changed: only arm 7 may change, bit for bit.

## Objects & realities, chosen before any result of this item

- **Objects,** for variety in mass, shape & how good Part B's mass is: cracker box (large box, 411 g; guess 645), tuna can (round, 171 g; 175), spatula (long, 52 g; 912), power drill (heaviest, irregular, 895 g; 989), padlock (small, dense, off-center, 304 g; 103), foam brick (lightest, 28 g; 153). Their planner results in C15 to C20 were known.
- **Realities:** random 303, 304, 309 & 313: light & heavy pushers, each with a weak & a strong motor. All seen in C19; C20's search was not developed on them.
- **Per pair:** one friction, one calibration, 100 targets (episode numbers 700 to 703 per object, never used). Seeds 0 & 1.
- Random 500 to 539 & near 30 to 49 are reserved & not touched.

## Gates

Averages over the 24 pairs, seeds averaged first. A full run may be proposed only if all pass.

1. Arm 7 comes within 10 points of the planner given the same true physics.
2. Arm 7 beats arm 1 by at least 20 points; otherwise the task doesn't need good physics.
3. Learning curves are flat, including arms 3 & 4. Measured in the practice world, for every arm: at most 3 points gained over the last fifth of the pushes, **and** for arms 3, 4 & 7 at most 3 points between half the budget & all of it.
4. Cost is at most 1 core-hour per million practice pushes.
5. Arm 7 beats arm 3 by at least 10 points.

**Stop for futility** if arm 6 trails arm 3 by over 10 points.

**Changed from the C23 plan, & why:**

- **Gate 3 has numbers, & a second test.** The learning rate falls to almost nothing, so any curve looks flat at the end. 18 extra policies (arms 3, 4 & 7, one seed, one reality) practise half as long with their own full schedule. If they do as well, the budget was enough.
- **Gate 5 is new.** The related-work check asks the pilot to show that wide randomization leaves room to improve, & the plan calls gains under 10 points small. If arm 7, the ceiling, is not 10 points above arm 3, arm 6 cannot be either.
- **Test pushes of arm 4** come on top of its 5 million. A bank of 4,096 worlds is kept, 64 are replaced per round, so a world serves about 8 episodes.

## Also reported, deciding nothing

- **Learning speed:** practice pushes until a policy first lands 25, 50 & 75% of the real targets within 2 cm (20 snapshots per policy). Before the full run it must be fixed whether success or speed is primary.
- Lost objects, mean & median distance, each object & reality, & how far the two seeds are apart.

## Seen before this file

Development, all in practice worlds, with a made-up friction of 0.4 & reality random 303. None of it used a pilot pair's friction, targets, calibration or test pushes.

- **PPO learns with true physics.** Tuna can: 100% within 2 cm (200 targets, waiting for rest) after 55,000 pushes, mean 0.2 cm after 279,000; the planner with the same truth, 30 targets: 100%, 0.4 cm. Power drill: 98.5% after 139,000, 99.5% & 0.3 cm after 279,000; planner 100%, 0.5 cm.
- **Three settings were tried** on the tuna can (512 episodes per round; 192; 192 with a slower, bolder update). All reached 99 to 100%; the first was kept.
- **Wide randomization,** tuna can, tested in its own wide worlds: 67% after 357,000 pushes, 2% lost, still rising.
- **Smoke run** of every step on another reality (random 312), the tuna can, 30,000 pushes & 20 targets, to check that the code runs. With so little practice most arms had learned next to nothing, true physics included. The exception must be told: **arm 3, with 150,000 pushes, landed 20 of 20 within 2 cm** (arm 4: 13; the planner with the truth: 20). So on easy objects wide randomization may leave no room, & gate 5 may well fail. The gates were written before this result & not changed after it.
