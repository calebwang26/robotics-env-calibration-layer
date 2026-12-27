# C29: does post-training in calibrated simulation win? (rules, step 1)

**PARKED 2026-12-27, before any scored run; C30 (weight & friction) goes first.**
- **Done:** the task in both engines, the learner & the fit (#111); on branch `c29-runner`, no PR: the unattended runner `payoff/run_c29.py`, its gates, arm 7, spot machines, & the fix of Drake's contact setting.
- **Tests:** `9355b25` (before the contact fix) passed all 42 on the Mac & on ARM Linux. After the fix only the Drake tests ran, not both files.
- **Left to measure:** whether arm 7 is flat at 1B (else 2B from the start) & arm 1's gain (`arm7.py`, last sent to AWS); Drake's speed after the fix; whether contact softness is still needed as a third number.
- **Left to do:** both test files on this commit, a comment on #111 that its room check is superseded by the one below, the PR, then the pilot.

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

**Mass is not really tested.** A mass 1.5 times off moves the puck by about 0.1 cm in the median hit in MuJoCo & 0.6 cm in Drake, at most 3.4 cm (friction: 11 to 17 cm in the median), since the hand is so much stiffer than the puck. The fit cannot find it either. It stays in as a check. **No claim is about mass.**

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
| 7 search only, surface known | around a guess for this puck, as Part B's search & photo would give it; no test pushes | per puck & seed, one policy for both realities |

Arms 1 & 2 know nothing about the puck in front of them: one fixed default for all pucks. They do know the average puck, since 0.1 is the center of the hidden values by construction.

### Arm 7: what search & photo alone give

In most real places a robot can't make test pushes. Arm 7 is that case: the simulator is built from Part B's guess. **Made-up pucks can't be looked up, so its guesses are simulated,** with the errors Part B was measured to make:

| number | guess | practice spread around the guess (std of the log) | source |
|---|---|---|---|
| friction | ln(guess / 0.1) = 0.29 ln(true / 0.1) ± 0.36 | 0.54 (the table states ±58%) | today's friction table (after B37), asked for the 28 measured pairs of IDPP with the surface known |
| mass | true, off by ±0.51 (log) | 0.70 | B36, size given: mean error 0.41 & 83% of the truths inside the stated 68% range |
| contact softness | never searched: the default | a third to three times, as arm 2 | - |

A new guess is drawn per puck & seed, so that one lucky guess can't decide a puck.

- **This is search's best case.** With the surface unknown the slope is 0.05 instead of 0.29: the guess hardly follows the truth. That version is not run. Every report of arm 7 must say "surface known, best case".
- **Range.** The measured pairs center on 0.198 & the pucks on 0.1. A puck stands for a real pair with 1.98 times its friction, so 0.0625 to 0.16 stands for 0.12 to 0.32, inside the measured 0.105 to 0.54. The spread of the pucks (0.39, log) is that of the measured pairs (0.40).
- **Bias removed from both sides.** On the measured pairs the search is 1.6 times too high & the table's default (0.38) 1.9 times. Arms 1 to 3 get a default without that bias, so arm 7's guess gets none either. This costs search a small real advantage. Left in on search's side only, it would make arm 7 lose by construction.
- **The default is nearly as good as the search,** & that comes from the data, not from the choice of pucks: mean error 0.39 against 0.37 (log). Arm 7 also practises a little less near the truth than arm 2: 16% of its episodes are within 15% of the true friction, against 20%.
- **Weak spots of the source:** one lab, five objects, 28 pairs, used before to judge & improve the table.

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

**Second comparison: arm 7 minus arm 2, in Drake.** Neither sees test pushes, so it is a fair fight. Same table as above, but the words are about search:

| result | what may be said (always "for friction, in search's best case") |
|---|---|
| first row: 7 better | practising around the searched numbers beats blind randomization |
| second row: no difference | search adds nothing that matters over blind randomization |
| third row: 2 better | blind randomization is better |
| anything else | not shown |

Arm 2 has more practice than arm 7 here (4B). The difference at equal practice is reported next to it & decides nothing.

**Reported, deciding nothing:** 7 minus 1; 5 minus 7 (what test pushes add on top of search); 5 minus 2 (unfair, arm 2 has never seen the puck); arm 4; the MuJoCo reality; each direction of the friction error; curves; practice steps.

**Guesses, stated before the run** (in Drake):

| comparison | guess |
|---|---|
| 5 minus 3, main | a tie: two hidden numbers are easy to read from five hits. Arm 3 has one advantage a tie would hide: it is trained once for all pucks |
| 7 minus 2 | not above 0; a tie or slightly worse. Friction is Part B's weakest number & the one this task depends on |
| 7 minus 1 | above 0, from the spread more than from the guess |
| 5 minus 7 | clearly above 0 |
| 5 minus 0 & 1 | clearly above 0 |

**A miss of arm 7 is about friction only.** It says nothing about mass, which this task can't test.

## Before anything is scored: gates

**Starting policy.** Trained here from scratch, on the stock puck, one per seed. It must reach **80% on 500 fresh targets in MuJoCo**. A seed that fails gets one retry with a new number; if the retry fails too, everything stops.

**Pilot,** on pucks that are never used again:

1. Ceiling: arm 6 reaches at least 70% in both realities. Otherwise targets are unreachable or the learner is too weak.
2. Room: arm 6 beats arm 1 by at least 20 points in Drake. Otherwise friction doesn't matter enough.
3. Flat curves, in practice: at most 3 points gained from the checks at 70% & 80% of the practice to those at 90% & 100% (means of two, 500 episodes each, averaged over the arm's policies), for arms 1 to 5, in the run the comparisons use (4B for arms 2 & 3). For arm 3 also at most 3 points between 2B & 4B, each the mean of its last two checks. If arm 3 fails, its budget is doubled once, for the pilot & the full run, if the total still fits.
4. Arm 3 really uses the recordings: with another puck's recordings it loses at least 10 points in the MuJoCo reality.
5. The fit works: in the MuJoCo reality the fitted friction is within 10% for at least 7 of the 8 pucks.
6. The full run, with the number of pucks gate 7 needs, is predicted at $60 or less, & setup, speed check, pilot & full run together stay under $100.
7. The main interval is predicted at ±7 points or narrower (formula under "Sizes").

The control puck counts in none of these gates, & not in the main comparison.

**Arm 6's curves are reported, not a gate.** If they still rise, it is called "at least this high" wherever it appears. The ceiling is in no comparison, & a ceiling that is too low only makes gates 1 & 2 harder to pass.

**Arm 7 can't stop the run,** as the main comparison doesn't use it. Its curves are checked as in gate 3, but on their own. If they still rise, its practice is doubled once, if the pilot's extra runs & the full run can be paid. If they can't, or the curves still rise, the full run goes on without arm 7 & reports "7 minus 2: not tested: arm 7 had not finished learning". The same if arm 7 would take the money for pucks the main comparison needs, with that reason. An arm 7 that has not finished learning is never reported as a loss for search.

**All seven pass: the full run starts by itself** (owner's go in advance, 2026-12-26). **Any fails:** everything stops & is reported. Code computes the gates; nobody may wave one through. The pilot makes no claim about which arm is better.

**Negative control.** FetchReach has no puck, so puck numbers cannot matter & every arm would be the same training run. It would test nothing here, so it is dropped. Instead: **a puck whose hidden numbers equal the first guess.** There arm 5 should not beat arm 1 in the MuJoCo reality by more than 5 points.

## Sizes

| | pilot | full |
|---|---|---|
| pucks | 8 + 1 control | 48 + 1 control |
| seeds (each with its own starting policy) | 3 | 8 |
| test episodes per policy & reality | 200 | 200 |
| steps: starting policy / B / long run of arms 2 & 3 | 200,000 / 150,000 / 600,000 | the same, unless gate 3 says otherwise |

If the difference between arms varies by 15 points from puck to puck & 5 from seed to seed, the full run's interval is about ±5.5 points: 1.96 x sqrt(0.15²/48 + 0.05²/8). Both spreads are guesses; the pilot measures them.

**How many pucks the full run gets** is decided by code, from the pilot's arm 5 minus arm 3 in Drake:

> half-width = 1.96 x sqrt(sp² / pucks + ss² / seeds)

sp is the standard deviation of the 8 puck means, ss that of the 3 seed means. Starting from 48 pucks, 8 are added at a time until the half-width is 7 points or less. If the money (gate 6) runs out first, the run stops at gate 7 & says so. **Both spreads are rough:** with 8 pucks, sp may really be from 0.7 to 2 times what is measured; with 3 seeds, ss from 0.5 to 6 times. So ±7 is a plan, not a promise. The final interval is computed from the full run's own data.

## Measured (M1 Pro, 2026-12-26, commit `f4cde0a`; the engines, fits & room again after the contact fix, 2026-12-27)

All with `payoff/bench_c29.py`. The Mac was in use, so treat speeds as rough.

**The engines.** 40 scripted hits, same commands & same friction in both; mean slide 23 to 49 cm. MuJoCo's contact softness is at the first guess.

| friction in Drake | apart at the same friction, median | best MuJoCo friction | apart then |
|---|---|---|---|
| 0.067 | 3.9 cm | 0.067 | 3.9 cm |
| 0.10 | 2.6 cm | 0.10 | 2.6 cm |
| 0.15 | 2.3 cm | 0.15 | 2.3 cm |

So a gap of 2 to 4 cm stays at the true friction, next to a success radius of 5 cm. This is milder than before the contact fix (2.7 to 4.9 cm). Before the fix, the made-up slippery puck's test pushes were off by 8.1 cm without contact softness & 3.4 cm with it; not measured again since.

**The fit,** 10 made-up pucks per reality. MuJoCo reality: friction within 4%, contact softness within 5%, mass not found (it stays near 2 kg). Drake: friction 2% below to 14% above the number set there & contact softness 6 to 10 ms, which is the engine gap being absorbed. About 15 s per fit.

| per second & core | 1 process | 6 at once |
|---|---|---|
| MuJoCo steps, policy included | 1,795 | 1,430 |
| Drake steps, policy included (before the contact fix) | 402 | 324 |
| learner updates (1 per 2 steps) | 330 | 218 |

**Cost** (`bench_c29 cost`), from the "6 at once" speeds:

- One step costs 1/1,430 + 0.5/218 s = 3.0 ms, or 5.4 ms when practising in Drake. B is then 7.5 minutes (13 in Drake).
- Full run: 49 pucks x 8 seeds x (5 trainings in MuJoCo + 1 in Drake) = 332 core-hours, arms 1 to 3 & the starting policies 14, tests 37. Together 383.
- **Times 2,** a guess for slower cores with all 64 busy: 766. Divided by 64 = 12.0 h, plus 1.2 h for the longest job & 0.4 h for setup.

That is $34.70 for the full run by `bench_c29`. **The runner's own estimate** adds arm 7, the longer checks & a margin of 1.2, & schedules every job on 64 processes. It is the one gate 6 uses:

| 64 cores, $2.55 an hour | trainings | at the Mac's speeds | cores half as fast |
|---|---|---|---|
| pilot | 210 | 1.1 h, $2.70 | 2.1 h, $5.40 |
| pilot, if gate 3 doubles arm 3's practice | 213 | 1.8 h, $4.50 | 3.5 h, $9.00 |
| full, 48 pucks | 2,792 | 9.4 h, $24.00 | 18.6 h, $47.50 |
| full, 56 pucks | 3,240 | 10.9 h, $27.70 | 21.5 h, $54.80 |
| full, 64 pucks | 3,688 | 12.3 h, $31.40 | 24.4 h, $62.10: gate 6 stops it |

**On 32 cores at $0.50 an hour:**

| | at the Mac's speeds | cores half as fast |
|---|---|---|
| pilot | 1.9 h, $1.00 | 3.8 h, $1.90 |
| full, 48 pucks | 18.5 h, $9.20 | 36.6 h, $18.30 |
| full, 56 pucks | 21.4 h, $10.70 | 42.3 h, $21.20 |

`run_c29 auto` measures the speeds on the rented machine for a minute first & uses those. Hours in which a machine stands idle are not seen by the runner. Everything has ARM Linux packages (Drake's needs glibc 2.34, e.g. Ubuntu 22.04 or newer).

**Room,** a check during development, on two made-up pucks & two seeds, each with its own starting policy. Success in Drake, 200 targets per policy (seed 11 / seed 12):

| policy | sticky (friction 0.15) | slippery (0.067) | mean |
|---|---|---|---|
| 0 start | 38.0% / 33.5% | 1.0% / 0.0% | 18.1% |
| 1 uncalibrated | 43.5% / 46.5% | 0.0% / 0.0% | 22.5% |
| 3 randomized, sees the test pushes, 4B | 67.5% / 65.0% | 74.0% / 80.0% | 71.6% |
| 5 calibrated, narrow | 67.5% / 72.5% | 49.5% / 36.5% | 56.5% |
| 6 ceiling (at least this high) | 70.0% / 78.5% | 87.0% / 77.0% | 78.1% |

The test has room: ceiling minus uncalibrated is 55.6 points on average (limit 20) & 26 to 87 in the four cases. **It does not say whether 5 beats 3.** Two pucks & two seeds decide nothing, & the policies were trained before the contact fix: arm 5 around fits to the old Drake's recordings & arm 6 in the old Drake, while arm 3 read new recordings. That is unfair to arms 5 & 6. Scored in the old Drake, the same policies gave 14.8, 21.4, 69.4, 64.9 & 88.1%.

**Starting policies:** 12 of 12 seeds reach 80% on 500 fresh targets in MuJoCo (89.4% to 97.2%).

**Gate 3's measure on made-up pucks,** points gained, limit 3:

| arm | runs | mean | std from run to run |
|---|---|---|---|
| 1 uncalibrated | 2 | +2.2 | 0.1 |
| 3 randomized, sees the test pushes, 4B | 2 | +0.5 | 0.4 |
| 5 calibrated, narrow | 11 | +0.3 | 4.0 |
| 6 ceiling (no gate) | 4 | +3.3 | 3.4 |
| 7 search only | not measured yet | | |

A single run varies by about 4 points, so the gate rests on averages: the pilot has 48 calibrated policies for arm 5, but only 3 for arm 1.

## What this says about buying an arm

Fixed 2026-12-26, before any scored run. `run_c29 report` prints the matching line.

**C29 alone never says "buy".** It covers friction (& contact softness) only, for a hand that no motors drive. Buying needs three things: C29, C28 (a task that depends on friction & center of mass, on a simulated SO-101), & a training run on a simulated SO-101.

"Clearly beats" below means: in Drake, the interval is above 0 & the difference is at least 10 points.

| C29's result | then |
|---|---|
| Arm 5 does not clearly beat arm 0 & arm 1, whatever the main result | do not buy; improve the method first |
| "Randomization with test pushes is better" | do not buy; improve the method first |
| "Calibrated beats", & arm 5 clearly beats arms 0 & 1 | continue towards the arm: C28 & the SO-101 training run |
| "No difference that matters", & arm 5 clearly beats arms 0 & 1 | continue too, but what the real test may claim is "as good as randomization that sees the test pushes", not better |
| "Not shown", & arm 5 clearly beats arms 0 & 1 | no decision; the report says what size of run would settle it & what that costs |

**The claim without test pushes** gets a line of its own, from arm 7 minus arm 2. It supports or weakens that claim & never replaces the table above:

| 7 minus 2 | then |
|---|---|
| 7 better | supports "search & photo alone help", for friction with the surface known |
| no difference, or 2 better | for friction, search adds nothing over randomization; the claim must rest on test pushes |
| not shown | no conclusion |

Nothing is bought automatically in any case.

## Running it

On Ubuntu 24.04 (ARM), at least 30 GB of disk, the working folder copied by rsync without `.git` & `.venv`. Planned: a spot c8g.8xlarge, 32 cores at about $0.50 an hour. In that folder:

```
sudo apt-get update && sudo apt-get install -y libgl1 libegl1 libglib2.0-0 tmux
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --group slide
tmux new -d -s c29 'uv run --frozen --group slide python -m payoff.run_c29 auto --cores 32 --dollars-per-hour 0.50 --max-hours 60 >> c29.log 2>&1'
tail -n 5 data/c29/status.txt
```

`auto` first runs C29's own tests on the machine & stops if one fails or is skipped. The last line of `status.txt` says how the run ended.

**If the machine is lost:** copy `data/c29/` to a new one & give the same command. A file that was cut short counts as missing & is made again. Hours & dollars of earlier machines are in `spent.json` & count, plus 0.4 h of setup per machine; what happened after the last copy is not seen. Without a readable `spent.json` or its copy, the runner refuses to start.

**A cheaper machine makes the run cheaper, not bigger.** Gate 6 & the $100 use the real price. Pucks & practice are only added if the result would also cost $60 or less on the machine the sizes were agreed for (64 cores, $2.55 an hour).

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
- **Drake's contact setting is "similar", not "lagged"** (2026-12-27), because it keeps friction within its limit. With "lagged" friction went far over it in single steps while the hand hit (over a whole hit: 2 to 3% too much table friction). A freely sliding puck did not show it. Over 225 hits the puck's end is off by 0.7 cm (median; 8% by over 2 cm) against a step 8 times finer; with "lagged" it was 1.35 cm & 24%. The hand's free motion is the same in both, so it was not refitted. Half the step would leave 0.45 cm but halve Drake's speed, which could break gate 6.
- **Drake's time step is 1 ms,** half of MuJoCo's. At 2 ms a hit puck sometimes rocked & stopped far too early (8 of 225 hits), & one such test push ruined a fit. At 1 ms: 0 of 225.
- **Contact softness is a third number, & two of the five test pushes are taps.** With friction & mass alone, calibrated policies failed in Drake on the made-up pucks (4% on the slippery one). The cause was Drake's stiffer contact. Arms 2 & 3 randomize the new number too, so they gain from it as well.
- **The puck & hand rest for 5 steps** before each episode, since the first move after a reset fell short in MuJoCo.
- **Drake's hand was fitted again** to MuJoCo's free motion (median error 0.24 mm per step, 99% under 2.3 mm).
- **A copied simulator turned back into the stock scene.** Sending a `MujocoSlide` to another process dropped contact softness, cone & friction without a message. Only a throwaway script did that. It now rebuilds itself with its own numbers, & a test checks it.
- **Gate 3 compares pairs of checks with 500 episodes each** (was: single checks, 100 episodes). In a simulation by the reviewer, a policy that no longer learns failed the old version 19% of the time per arm by test luck alone, & fails the new one 0.2% of the time. The limit stays at 3: 11 calibrated runs on made-up pucks gained 0.3 on average (see "Measured").
- **Arm 6 left gate 3.** In four runs on made-up pucks it still gained +7.4, 0.0, +4.7 & +1.1 points by gate 3's measure (mean 3.3, limit 3). It is in no comparison, & rising curves there can't flatter calibration. Decided before the pilot.
- **Arm 7 is new,** asked for by the owner & Titanicspike before any scored run, & 7 minus 2 replaces 5 minus 2 as the second comparison.
- **Gate 7 & the $100 cap are new.** Adding pucks was a sentence before; now it is a formula, a gate & code.
- **A full run follows by itself** if all gates pass, & gate 3's one doubling needs no question.
- **The sentence on mass** said "a few millimeters". That was the median; the rare large cases are now given too.
