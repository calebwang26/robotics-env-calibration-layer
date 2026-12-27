# C29: does post-training in calibrated simulation win? (rules, step 1)

Written 2026-12-26 by a coding agent, before any C29 code was committed. **In review: no scored run until the master agent agrees.** The owner approved the pilot &, if every gate passes, the full run in advance (2026-12-26), within $100 of AWS. What was tried beforehand, in throwaway scripts, is listed at the end.

**Question.** Starting from the same trained policy, does more training in a *calibrated* simulator beat more training in an uncalibrated & in a randomized one, when the test is done in a different physics engine?

**What it can't show.** A small policy that reads positions, not images. Simulation only. One arm motion, round pucks, & in effect two hidden numbers (friction & contact softness). It says nothing directly about large pre-trained robot models or real arms.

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

**Hidden numbers.** The first guess is the stock puck: friction 0.1, 2 kg, contact softness 15 ms. The hidden friction & mass are each the guess times or divided by 1.35 to 1.6 (evenly on a log scale). The four up & down combinations get equally many pucks. In the MuJoCo reality the contact softness is hidden the same way, up & down balanced within each combination. Drake's contacts are simply stiffer. 1.5 is C3's mass error & near what Part B's guesses miss by; for friction the project's measured errors were larger (0.17 to 0.20 on real pairs).

**Contact softness** is the time a MuJoCo contact takes to push the puck up to the hand's speed. In a short tap a soft contact launches the puck slower. It is part of the experiment because without it calibration could not follow Drake at all (see "Changed").

**Mass is not really tested.** A mass 1.5 times off moves the puck by about 0.1 cm in the median hit & at most 2.6 cm (friction: 11 to 17 cm in the median), since the hand is so much stiffer than the puck. The fit cannot find it either. It stays in as a check. **No claim is about mass.**

## Test pushes

5 fixed, scripted hits from a fixed place: three that follow through (slow, fast, slanted) & two taps that stop on contact. They are recorded in the reality: the puck's x & y at 9 moments, with 2 mm of noise. The same recordings go to arms 3, 4 & 5. They are never targets, & no score is looked at to choose them.

## Arms

All continue from the same starting policy, with the same learner & settings.

| arm | practises in (always MuJoCo) | trained |
|---|---|---|
| 0 start | nothing more | - |
| 1 uncalibrated | the first guess | once per seed |
| 2 randomized | all three numbers drawn anew each episode: friction & mass from half to twice the guess, contact softness from a third to three times | once per seed |
| 3 randomized, sees the test pushes | as 2, & the policy also reads the recordings of its current puck | once per seed |
| 4 calibrated | one set of the three numbers, fitted to the test pushes | per puck & seed |
| 5 calibrated, narrow | as 4, with 10% spread (log scale) | per puck & seed |
| 6 ceiling | the test reality itself, true numbers | per puck & seed |

**The fit:** CMA-ES over the logs of the three numbers, 150 tries, scored by the squared distance to the recordings plus a weak pull to the first guess (std 0.4; 0.8 for contact softness), so that a mass nobody can see stays where it was.

**Practice.** Every arm gets the same number of steps, B. **Arms 2 & 3 also get a second, longer run of 4B, & the comparisons use the longer one.** This favours the opponent on purpose. C24's arm 4 had not finished learning, & that made its result unusable. They are trained once for all pucks, so this costs little.

## Main comparison, fixed now

**Arm 5 minus arm 3, success in Drake,** averaged over pucks & seeds. 95% interval from 4,000 bootstrap draws of pucks & seeds together (`bench_c18.both`).

| result | what may be said |
|---|---|
| interval above 0, & at least 5 points | calibrated post-training beats a randomized policy that knows the same test pushes |
| interval inside -10 to +10, & neither row above | no difference that matters: "calibration is not worse", no more |
| interval below 0, & at least 5 points | randomization with test pushes is better |
| anything else | not shown |

**Second:** arm 5 minus arm 2, read only as "beats blind randomization". It is an unfair fight, since arm 2 has never seen the puck. Everything else is reported & decides nothing: arm 4, the MuJoCo reality, each direction of the friction error, curves, & practice steps used.

**My guess, stated now:** 5 beats 0, 1 & 2 clearly, & ties with 3. Two hidden numbers are easy to read from five hits. Arm 3 has one advantage a tie would hide: it is trained once for all pucks, arm 5 once per puck.

## Before anything is scored: gates

**Starting policy.** Trained here from scratch, on the stock puck, one per seed. It must reach **80% on 500 fresh targets in MuJoCo**. A seed that fails gets one retry with a new number; if the retry fails too, everything stops.

**Pilot,** on pucks that are never used again:

1. Ceiling: arm 6 reaches at least 70% in both realities. Otherwise targets are unreachable or the learner is too weak.
2. Room: arm 6 beats arm 1 by at least 20 points in Drake. Otherwise friction doesn't matter enough.
3. Flat curves, in practice: at most 3 points gained over the last fifth, averaged over each arm's policies, for every arm, in the run the comparisons use (4B for arms 2 & 3); & for arm 3 at most 3 points between 2B & 4B. If arm 3 fails, its budget is doubled once, for the pilot & the full run, if the total still fits.
4. Arm 3 really uses the recordings: with another puck's recordings it loses at least 10 points in the MuJoCo reality.
5. The fit works: in the MuJoCo reality the fitted friction is within 10% for at least 7 of the 8 pucks.
6. The full run is predicted at $60 or less.

**All six pass: the full run starts by itself** (owner's go in advance, 2026-12-26). **Any fails:** everything stops & is reported. Code computes the gates; nobody may wave one through. The pilot makes no claim about which arm is better.

**Negative control.** FetchReach has no puck, so puck numbers cannot matter & every arm would be the same training run. It would test nothing here, so it is dropped. Instead: **a puck whose hidden numbers equal the first guess.** There arm 5 should not beat arm 1 in the MuJoCo reality by more than 5 points.

## Sizes

| | pilot | full |
|---|---|---|
| pucks | 8 + 1 control | 48 + 1 control |
| seeds (each with its own starting policy) | 3 | 8 |
| test episodes per policy & reality | 200 | 200 |
| steps: starting policy / B / long run of arms 2 & 3 | 200,000 / 150,000 / 600,000 | the same, unless gate 3 says otherwise |

If the difference between arms varies by 15 points from puck to puck & 5 from seed to seed, the full run's interval is about ±5.5 points: 1.96 x sqrt(0.15²/48 + 0.05²/8). Both spreads are guesses; the pilot measures them. If the interval would be wider than ±7, pucks are added before the full run, within the cost gate.

## Measured (M1 Pro, 2026-12-26, commit `f4cde0a`)

All with `payoff/bench_c29.py`. The Mac was in use, so treat speeds as rough.

**The engines.** 40 scripted hits, same commands & same friction in both; mean slide 21 to 49 cm. MuJoCo's contact softness is at the first guess.

| friction in Drake | apart at the same friction, median | best MuJoCo friction | apart then |
|---|---|---|---|
| 0.067 | 4.9 cm | 0.067 | 4.9 cm |
| 0.10 | 3.6 cm | 0.11 | 2.7 cm |
| 0.15 | 2.7 cm | 0.17 | 2.1 cm |

So with friction alone a gap of 2 to 5 cm stays, next to a success radius of 5 cm. Fitting contact softness too closes part of it: the made-up slippery puck's test pushes were off by 8.1 cm without it & 3.4 cm with it.

**The fit,** 10 made-up pucks per reality. MuJoCo reality: friction within 4%, contact softness within 5%, mass not found (it stays near 2 kg). Drake: friction always 5 to 18% above the number set there & contact softness 6 to 11 ms, which is the engine gap being absorbed. About 15 s per fit.

| per second & core | 1 process | 6 at once |
|---|---|---|
| MuJoCo steps, policy included | 1,795 | 1,430 |
| Drake steps, policy included | 402 | 324 |
| learner updates (1 per 2 steps) | 330 | 218 |

**Cost** (`bench_c29 cost`), from the "6 at once" speeds:

- One step costs 1/1,430 + 0.5/218 s = 3.0 ms, or 5.4 ms when practising in Drake. B is then 7.5 minutes (13 in Drake).
- Full run: 49 pucks x 8 seeds x (5 trainings in MuJoCo + 1 in Drake) = 332 core-hours, arms 1 to 3 & the starting policies 14, tests 37. Together 383.
- **Times 2,** a guess for slower cores with all 64 busy: 766. Divided by 64 = 12.0 h, plus 1.2 h for the longest job & 0.4 h for setup.

| | trainings | hours on c8g.16xlarge | dollars |
|---|---|---|---|
| pilot | 180 | 2.6 | 6.60 |
| full | 2,400 | 13.6 | 34.70 |
| **both** | | | **about 41 of 100** |

Before the pilot, `bench_c29 speed` runs on the rented machine for a minute & the estimate is redone. If gate 3 doubles arm 3's budget, that adds about $3. Everything has ARM Linux packages (Drake's needs glibc 2.34, e.g. Ubuntu 22.04 or newer).

**Room,** a check during development, on two made-up pucks & one seed. Success in Drake, 300 targets:

| policy | sticky (friction 0.15) | slippery (0.067) |
|---|---|---|
| 0 start | 15% | 1% |
| 1 uncalibrated | 36% | 0% |
| 3 randomized, sees the test pushes, 2B | 65% | 56% |
| 5 calibrated, narrow | 76% | 61% |
| 6 ceiling | 83% | 90% |

So the test has room: wrong numbers cost 47 to 90 points. **It does not say that 5 beats 3:** one seed, two pucks, & arm 3 had half its practice. One flaw: the starting policy behind all rows had been trained with the stock scene's contact by mistake (see "Changed"). The check is being repeated with proper ones.

## Limits, stated now

- **The hand is dragged, not driven by motors,** in MuJoCo by a mocap weld, in Drake by stiff sliders. That is why mass drops out.
- **The test's Drake hand was matched to MuJoCo's** in free motion. A real robot would differ more.
- Whoever wrote these rules had compared scripted hits in both engines. While the task was being built, policies trained by C29's learner were also scored in Drake, on two made-up pucks (see "Room" under "Measured"), & contact softness was added because of what that showed.
- Only one engine is "different". A result may be special to Drake.

## Seen before this file

Throwaway scripts, nothing scored on a hidden puck.

- **Two traps in changing MuJoCo's numbers.** Without `mj_setConst`, a new mass changes gravity but not inertia, which fakes a mass effect of about 16 cm. With it, the hand's weld is silently shifted & the hand flies off. The fix is to call it & then put `eq_data` back.
- **Public policies** (sb3/tqc-FetchSlide-v1, kuds/fetch-slide-dense-tqc; weights only, networks rebuilt by hand): 55% & 52% on the stock task in MuJoCo, 4% & 13% in Drake (before the arm's reach was modelled there). Not used: they are not good enough, & the task has changed.
- **40 scripted hits in both engines,** with a fence at 1.2 m: at the same friction the stopping points differ by a median 2.7 to 6.6 cm. With the best single MuJoCo friction this falls to 1.8 to 2.7 cm. (The final scene is a little worse, see "Measured".)

## Changed after the first version of this file

The first version was committed before the code. After the code ran, still without any scored puck:

- **More pucks & seeds** (24 & 6 before), as the measured cost allows it.
- **"No difference" is now ±10 points,** not ±5. With the first sizes the interval was ±7, so that verdict could never have been reached. ±10 is also what C28's amended rules propose for "must not lose".
- **Drake's time step is 1 ms,** half of MuJoCo's. At 2 ms a hit puck sometimes rocked & stopped far too early (8 of 225 hits), & one such test push ruined a fit. At 1 ms: 0 of 225.
- **Contact softness is a third number, & two of the five test pushes are taps.** With friction & mass alone, calibrated policies failed in Drake on the made-up pucks (4% on the slippery one). The cause was Drake's stiffer contact. Arms 2 & 3 randomize the new number too, so they gain from it as well.
- **The puck & hand rest for 5 steps** before each episode, since the first move after a reset fell short in MuJoCo.
- **Drake's hand was fitted again** to MuJoCo's free motion (median error 0.24 mm per step, 99% under 2.3 mm).
- **A copied simulator turned back into the stock scene.** Sending a `MujocoSlide` to another process dropped contact softness, cone & friction without a message. Only a throwaway script did that. It now rebuilds itself with its own numbers, & a test checks it.
- **A full run follows by itself** if all gates pass, & gate 3's one doubling needs no question.
- **The sentence on mass** said "a few millimeters". That was the median; the rare large cases are now given too.
