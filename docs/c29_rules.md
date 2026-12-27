# C29: does post-training in calibrated simulation win? (rules, step 1)

Written 2026-12-26 by a coding agent, before any C29 code was committed. **In review: no scored run until the master agent & the owner agree.** What was tried beforehand, in throwaway scripts, is listed at the end.

**Question.** Starting from the same trained policy, does more training in a *calibrated* simulator beat more training in an uncalibrated & in a randomized one, when the test is done in a different physics engine?

**What it can't show.** A small policy that reads positions, not images. Simulation only. One arm motion, round pucks, & in effect one hidden number (friction). It says nothing directly about large pre-trained robot models or real arms.

## Task

FetchSlide-v4 from gymnasium-robotics: an arm hits a puck, which slides on alone to a target. 50 steps of 0.04 s. **Success: the puck's center is within 5 cm of the target at the last step.** The stock task is changed in four ways, the same for every arm & both engines:

| change | why |
|---|---|
| The hand may not pass x = 1.15 m (a fence) | Without it the hand can carry the puck to about 1.4 m at a crawl. Many stock targets lie there, & reaching them needs no knowledge of friction |
| Targets: x 1.28 to 1.42 m, y within 12 cm of the hand's start | All beyond the hand, & inside what a sticky puck can reach (stock targets go to 1.71 m; at friction 0.15 the best of 80 random launches got to 1.49 m) |
| The hand's height is held; the policy steers x & y | Pressing on the table adds a drag that has nothing to do with the puck |
| MuJoCo's friction cone is "elliptic", not the default "pyramidal" | The default brakes x & y separately, so a diagonal slide curves. Real friction, & Drake's, points against the motion |

The policy sees the usual 25 numbers plus the target. Reward: 0 within 5 cm, else -1.

## The two realities

1. **MuJoCo with hidden numbers.** Only the numbers are wrong.
2. **Drake with hidden numbers: the headline.** The physics is wrong too: other contact & friction solver, stiffer contact. The arm is replaced by a hand on three driven sliders with the same shape, start & response, plus the pull the stretched arm shows in MuJoCo, measured as a table over the distance from the shoulder.

**Why Drake:** ready-made packages for the Mac & for ARM Linux. PyBullet has only source code on PyPI, & SAPIEN has no ARM Linux package.

**Hidden numbers.** The first guess is the stock puck: friction 0.1, 2 kg. The hidden friction & mass are each the guess times or divided by 1.35 to 1.6 (evenly on a log scale). The four up & down combinations get equally many pucks. 1.5 is C3's mass error & near what Part B's guesses miss by; for friction the project's measured errors were larger (0.17 to 0.20 on real pairs).

**Mass is not really tested.** A mass 1.5 times off moves the puck a few millimeters in either engine, since the hand is so much stiffer than the puck. It stays in as a check. **All claims are about friction.**

## Test pushes

5 fixed, scripted hits from a fixed place, recorded in the reality: the puck's x & y at 9 moments, with 2 mm of noise. The same recordings go to arms 3, 4 & 5. They are never targets, & no score is looked at to choose them.

## Arms

All continue from the same starting policy, with the same learner & settings.

| arm | practises in (always MuJoCo) | trained |
|---|---|---|
| 0 start | nothing more | - |
| 1 uncalibrated | the first guess | once per seed |
| 2 randomized | friction & mass drawn anew each episode, half to twice the guess | once per seed |
| 3 randomized, sees the test pushes | as 2, & the policy also reads the recordings of its current puck | once per seed |
| 4 calibrated | one friction & mass, fitted to the test pushes | per puck & seed |
| 5 calibrated, narrow | as 4, with 10% spread (log scale) | per puck & seed |
| 6 ceiling | the test reality itself, true numbers | per puck & seed |

**The fit:** CMA-ES over log friction & log mass, scored by the squared distance to the recordings plus a weak pull to the first guess (std 0.4), so that a mass nobody can see stays where it was.

**Practice.** Every arm gets the same number of steps, B. **Arms 2 & 3 also get a second, longer run of 4B, & the comparisons use the longer one.** This favours the opponent on purpose. C24's arm 4 had not finished learning, & that made its result unusable. They are trained once for all pucks, so this costs little.

## Main comparison, fixed now

**Arm 5 minus arm 3, success in Drake,** averaged over pucks & seeds. 95% interval from 4,000 bootstrap draws of pucks & seeds together (`bench_c18.both`).

| result | what may be said |
|---|---|
| interval above 0, & at least 5 points | calibrated post-training beats a randomized policy that knows the same test pushes |
| interval inside -5 to +5 | they are equally good here |
| interval below 0 | randomization with test pushes is better |
| anything else | not shown |

**Second:** arm 5 minus arm 2, read only as "beats blind randomization". It is an unfair fight, since arm 2 has never seen the puck. Everything else is reported & decides nothing: arm 4, the MuJoCo reality, each direction of the friction error, curves, & practice steps used.

**My guess, stated now:** 5 beats 0, 1 & 2 clearly, & ties with 3. One hidden number is easy to read from five hits. Arm 3 has one advantage a tie would hide: it is trained once for all pucks, arm 5 once per puck.

## Before anything is scored: gates

**Starting policy.** Trained here from scratch, on the stock puck, one per seed. It must reach **80% on 500 fresh targets in MuJoCo**. A seed that fails gets one retry with a new number; if two seeds fail, stop.

**Pilot,** on pucks that are never used again:

1. Ceiling: arm 6 reaches at least 70% in both realities. Otherwise targets are unreachable or the learner is too weak.
2. Room: arm 6 beats arm 1 by at least 20 points in Drake. Otherwise friction doesn't matter enough.
3. Flat curves, in practice: at most 3 points gained over the last fifth, for every arm; & for arm 3 at most 3 points between 2B & 4B. If arm 3 fails, its budget is doubled once.
4. Arm 3 really uses the recordings: with another puck's recordings it loses at least 10 points in the MuJoCo reality.
5. The fit works: in the MuJoCo reality the fitted friction is within 10% for at least 7 of 8 pucks.
6. The full run is predicted at $60 or less.

**All six pass:** propose the full run. **Any fails:** stop & report. The pilot makes no claim about which arm is better.

**Negative control.** FetchReach has no puck, so puck numbers cannot matter & every arm would be the same training run. It would test nothing here, so it is dropped. Instead: **a puck whose hidden numbers equal the first guess.** There arm 5 should not beat arm 1 in the MuJoCo reality by more than 5 points.

## Sizes

| | pilot | full |
|---|---|---|
| pucks | 8 + 1 control | 24 + 1 control |
| seeds (each with its own starting policy) | 3 | 6 |
| test episodes per policy & reality | 200 | 200 |

If the difference between arms varies by 15 points from puck to puck & 5 from seed to seed, the full run's interval is about ±7 points (1.96 x sqrt(0.15²/24 + 0.05²/6)). Both spreads are guesses; the pilot measures them. If the interval would be wider than ±8, pucks are added before the full run, within the cost gate.

Steps, times & cost: see "Measured" below.

## Limits, stated now

- **The hand is dragged, not driven by motors,** in MuJoCo by a mocap weld, in Drake by stiff sliders. That is why mass drops out.
- **The test's Drake hand was matched to MuJoCo's** in free motion. A real robot would differ more.
- Whoever wrote these rules had compared scripted hits in both engines. No policy trained by C29's learner had been scored in Drake.
- Only one engine is "different". A result may be special to Drake.

## Seen before this file

Throwaway scripts, nothing scored on a hidden puck.

- **Two traps in changing MuJoCo's numbers.** Without `mj_setConst`, a new mass changes gravity but not inertia, which fakes a mass effect of about 16 cm. With it, the hand's weld is silently shifted & the hand flies off. The fix is to call it & then put `eq_data` back.
- **Public policies** (sb3/tqc-FetchSlide-v1, kuds/fetch-slide-dense-tqc; weights only, networks rebuilt by hand): 55% & 52% on the stock task in MuJoCo, 4% & 13% in Drake (before the arm's reach was modelled there). Not used: they are not good enough, & the task has changed.
- **40 scripted hits in both engines,** with a fence at 1.2 m: at the same friction the stopping points differ by a median 2.7 to 6.6 cm. With the best single MuJoCo friction this falls to 1.8 to 2.7 cm.
- **Friction 1.5 times off** moves the stopping point 13 to 18 cm; mass 1.5 times off, 0.2 to 0.3 cm.
