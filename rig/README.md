# The gantry rig (A24): from pushes to answers

Plan: `docs/rig_plan.md`. **Nothing here has run on real parts yet. All of it is tested on synthetic data only**: the logger against a fake chip, the clock results in simulation, the video reading on drawn videos, the engraver's moves on a stand-in that only follows the commands.

| file | what it does |
|---|---|
| `force_log.py`, `pico/` | record & load the force |
| `clock_sync.py` | line up the force & camera clocks |
| `video.py` | calibrate the camera; read lights & markers from a video |
| `newtons.py` | counts to newtons, from known weights |
| `settings.py` | the one settings file, `rig.toml` |
| `pushes.py` | the engraver's moves, & the creep to first touch |
| `assemble.py` | one push's video & force log to the editor's 40 frames |
| `answers.py` | a folder of recordings to friction, mass & center of mass |
| `pretend.py` | a synthetic folder, to try all of it without parts |

## From recordings to answers

Try it now, without parts (needs the trained editors, which are not in git; `--ckpt` says where they are):

```
uv run python -m rig.pretend data/rig/pretend
uv run python -m rig.answers data/rig/pretend
```

Push 1 of that folder is refused: its video lost two frames in a row. That is how a refusal looks; the answers then come from 4 pushes. The true values are in its `truth.json`.

With real parts, in this order:

1. **Camera.** Fix it, lock focus & exposure. `python -m rig.video sheet sheet.png`, print at 100%, glue it to something flat & measure a square. Take 12 or more pictures of it tilted each way & reaching every corner of the picture, then one of it flat on the table. Without moving the sheet, set the engraver's zero (`rig/pushes.py`), jog the rod's tip onto 4 far-apart inner corners & write `corner number, X mm, Y mm` lines into `touches.csv` (numbered from 0 at the sheet's top left, 8 to a row). Then `python -m rig.video calibrate lens/ table.png touches.csv camera.json --square 30`. Again whenever the camera, its resolution or the engraver's zero moves.
2. **Force.** Record at least 3 known weights & 0 g, loading the cell along the push as mounted; list them in `loads.csv`; `python -m rig.newtons loads.csv force.json`. It prints the scale's uncertainty.
3. **Delay.** Three shake recordings (below) in a folder with a `rig.toml`; `python -m rig.answers delay <folder>` prints `force_delay_ms`, & what it would be leaving out each speed.
4. **Settings.** `python -m rig.settings > rig.toml` prints an explained example. Use one folder per box.
5. **Moves.** `python -m rig.pushes <folder>` prints where to put the box, every line for the engraver, & dry-runs it.
6. **Record** each push as `rig/pushes.py` describes: at least 1.5 s with the rod touching nothing, the creep, 1 s of standing still, the push from right there without backing off, 1 s more. 10 s or more in all, for the lights.
7. **Answers.** `python -m rig.answers <folder>`. Read what it says about each push first.

**Video time stamps.** If the program that records the camera can write each frame's arrival time, put them beside `push1.avi` as `push1.times.csv`, one time in seconds per line. Without that file the video's own times are used, & the program says so if they are exactly even, since many programs just write frame number / 30. **Not written:** a camera recorder; it depends on how the camera connects.

**A push is refused, with the reason,** if the lights do not match the force log, a light does not blink, the marker is gone for over 80 ms (one lost frame is bridged & counted), the box was not at rest, the recording does not cover the push, the force's zero was not steady or its sign is wrong, a frame holds under 6 readings, the carriage's speed was over 3% off, or the rod did not start touching the box (below). The rest are used; below 3 there is no answer.

### How well it does on synthetic recordings

Six pretend folders, 30 pushes, a different box, axis & set of pushes in each: 960 x 540 video, rolling shutter, 0.5% dropped frames, 0.02 N noise & 0.1 N motor vibration, 6 ms amplifier delay, camera & force calibrations made from their own synthetic recordings. The simulator is told the true stiffness, friction & delay, & its contact is the same as in the "real" world, so **these are best cases, not a forecast.**

| recovered | median error | worst |
|---|---|---|
| start, with a carriage marker (10 pushes) | 0.2 ms | 0.5 ms |
| start, from the force's rise (30) | 1.3 ms | 2.3 ms |
| start, from the box & spring (30, only a check) | 0.8 ms | 9.5 ms |
| position, worst frame of a push | 0.2 mm | 0.4 mm |
| angle, worst frame of a push | 0.3 degrees | 0.5 degrees |
| measured sideways offset / start yaw | 0.04 mm / 0.1 degrees | 0.1 mm / 0.3 degrees |
| force, rms over a push | 0.02 N | 0.04 N |

| answer, error in friction / mass | median | worst of 6 |
|---|---|---|
| E320 | 2.5 / 2.5% | 5.8 / 7.0% |
| E80 | 4.0 / 3.2% | 4.9 / 5.3% |
| hand formula | 20 / 14% | 114 / 58% |

CMA-ES takes minutes & was run on one other folder: 2% off in both friction & mass. The delay from three 8 s shake recordings came within 0.1 ms in both folders tried. The tests hold looser limits: start 1.5 ms (4 ms without the carriage marker), position 1 mm, angle 1 degree, force 0.05 N rms, delay 0.5 ms.

**The first force frame matters most.** The force jumps there, & a first draft that sorted readings into frames as they came, up to one reading off, put E320 9 & 11% out on two light boxes. Readings are now interpolated to the simulator's own reading times (1 & 2%). An error of 1 to 2 ms in the start acts the same way.

**Put a second marker on the carriage.** Without one, the start time comes from the rise of the force, which leans on the measured stiffness & on the rod really touching.

**Every push must start touching.** In A26's rehearsal (simulated) this mattered more than all other small errors together: a gap of 0.02 mm was harmless, 0.05 mm cost about 3 points, 0.1 mm failed; pressed on by up to 0.04 mm was harmless. So each push's report gives two things:

- **The force just before the push.** The creep leaves 0.05 N or a little more. Under 0.02 N the push is refused, unless the gap can be measured.
- **The gap,** only with a carriage marker: how far the carriage went before the force rose. On 40 simulated boxes with gaps up to 0.1 mm & the right stiffness, 9 in 10 readings were between 0.03 mm too low & 0.07 mm too high, worse for some boxes than others; so 0.02 mm cannot be told from none. Over 0.05 mm is noted, over 0.08 mm refused. It leans on the stiffness: taken 20% too high, a touching rod can read as 0.11 mm & be refused. The value is kept in `assemble.Push.gap`, but nothing corrects for it: the editors & CMA-ES still assume a start in touch.

### Creeping to first touch

The computer sends one small jog, waits for the engraver to answer that it stands still, averages force readings that arrive after that, & decides on the next. So no delay can make it overshoot by more than one step (0.02 mm, about 0.1 N at 5,000 N/m). The Pico needs no change & no new wire. A coarse search in 0.5 mm steps comes first, then 1 mm back; recording starts there. After the creep the rod stands still for a second & the force is read again: if it has gone, the creep is repeated, up to 3 times, then everything stops. The push starts from there, never backing off.

**The motors must stay on.** GRBL normally lets go of them a moment after each move (`$1`), which could let the belts relax & open a gap just before the push. `rig.pushes` sets `$1=255` (never let go) & puts the old value back at the end.

The logic is written & tested against a stand-in (`rig.pushes.run_push`). **Not written: the few lines that connect it to the real serial ports**, on purpose, until the engraver is here & known to speak standard GRBL.

A box so light that it slides below 0.05 N (50 g at friction 0.1) would never be "touched"; the search then stops with an error.

### Markers, lights & camera

Decided by the owner, 2026-12-26, before any part was tried:

- **Box:** ArUco 4x4 marker, 40 mm black square, 56 mm with its white edge. **Carriage:** a second one, 30 mm (42 mm with its edge). Printed on matte paper at 100% & glued flat, no clear tape. Measure the black square & put that in `rig.toml`; weigh the box with its marker on.
- **Lights:** two, at the side of the picture, one near the top & one near the bottom.
- **Camera:** fixed about 65 cm above the table, focus & exposure locked, with the whole push, both markers & both lights in view.
- Still open: pushing along X or Y, whichever keeps the beam from hiding the markers.

Rules found while testing:

- **Lights at the side** of the picture, one near the top & one near the bottom. At the middle, a box pushed along Y covered one, & those recordings were refused.
- **The whole push in the picture**, marker included, with room to spare: a box pushed out of view is refused too.
- **Heights matter:** each marker is placed on the plane at its own height. From 0.65 m up, 1 mm of height is 0.15% of every distance.

### Unproven until real parts run

- Finding markers under real light: glare on the acrylic & on glossy prints, shadows, blur, focus. The drawn pictures have none.
- Whether the camera sees the box at all past the beam (plan, "To settle first").
- That the engraver speaks standard GRBL, takes `$120` & `$1=255`, keeps to a clean speed-up, cruise & stop, & answers jogs (`$J=`).
- That the force rises as the model says. In the simulator the contact between rod & box is itself a little soft, so the start from the force comes out 1 to 3 ms late; real contact is probably stiffer.
- That the touch lasts: belt slack taken up as the motors start may still open a gap. Creep & push one box several times & look at the reported gap.
- Real motor vibration. A 3-tone hum of 0.1 N was tried; close to a multiple of the reading rate it passes for a slow drift.
- The table is assumed flat & level, the box rigid & its marker flat on top.

## Lining up force & camera to 2 ms

A23: a force delay of 2 ms still passes, 5 ms fails. Four things sit between the two clocks:

| what | size | seen by lights? |
|---|---|---|
| the clocks' start, new for every recording | anything | yes |
| exposure: a frame shows its middle | half of 2 to 15 ms (assumed) | yes |
| readout: a rolling shutter takes the picture row by row | 10 to 30 ms top to bottom (assumed) | only with two lights, at different heights |
| the amplifier's own filter | **not in its data sheet**, which says only that 6 conversions (19 ms at 320 a second) flush old data; 0 to 10 ms assumed | **no** |

`uv run python -m rig.clock_sync` (about a minute) tries each method on 120 pretend rigs with these drawn at random, plus motor vibration, dropped frames & late time stamps. Error in ms:

| method | median | 95% under | within 2 ms |
|---|---|---|---|
| one tap | 2.46 | 6.61 | 44% |
| 20 taps, fitted together | 0.90 | 1.90 | 95% |
| one light | 12.70 | 21.89 | 0% |
| two lights | 4.97 | 9.52 | 19% |
| **two lights + shaking a 0.3 kg weight, once** | **0.08** | **0.24** | **100%** |
| two lights + shaking the bare 20 g rod | 0.46 | 1.44 | 98% |

**Use two lights in every recording, & shake a weight once to find the filter's delay.** Lights alone are not enough: they never touch the load cell.

- **Shaking.** Bolt about 0.3 kg to the rod, with a marker & touching nothing, & run it back & forth 10 mm each way at 1.5, 2 & 3 Hz, 20 s each, lights on. Force then equals mass x acceleration, so any lag between the two is delay. The weight need not be known. Three speeds separate delay from rubbing. 3 Hz needs 0.19 m/s & 3.6 m/s^2; if the engraver cannot, use slower speeds.
- **Taps** work as a check, not as the main method. They are always biased: the box moves only after the load cell's spring is loaded past its friction. Heavier boxes are worse (0.7 to 1 kg: median 8 ms, 48 rigs), & 20 are needed per recording.
- **Length.** Record at least 10 s with the lights running, though a push lasts 1.5 s. The lights' worst frame is within 2 ms in 90% of 3 s recordings, 98% of 5 s, 99% of 10 & 20 s.
- **Lock the camera's exposure & focus**, & keep its resolution & frame rate the same throughout: readout depends on them.

**Limits.** The sizes marked "assumed" are guesses, not measurements. The simulation takes the frame rate & the filter's delay as constant, the readout as even from top to bottom, & the marker as found to 0.3 mm. "Within 2 ms" is about these pretend rigs; on the real one, repeat the shaking & see whether the delay stays put.

`fit_lights` & `shake_delay` take plain arrays, for use on real recordings. Check `LightFit.ok`: it is False if the blink pattern was not found.

## Force logger

| Pico 2 W pin | to |
|---|---|
| 3V3, GND | amplifier power (check that the board takes 3.3 V) |
| GP4, GP5 | amplifier SDA, SCL |
| GP6 | amplifier DRDY (some boards call it INT). If it is not brought out, set `DRDY = None` in `main.py`; times are then a little less exact |
| GP15 | both lights, each through its own 330 ohm resistor to GND |

One light goes near the top of the picture & one near the bottom, both at the side, neither moving nor ever hidden by the carriage or the box.

1. Install MicroPython on the Pico & copy `rig/pico/nau7802.py` & `rig/pico/main.py` onto it.
2. Record (the port's name is in Device Manager):

   ```
   uv run --with pyserial python -m rig.force_log COM5 data/rig/test.csv --seconds 20
   ```

3. It prints the rate & any missing or late readings. Read the file with `rig.force_log.load`.

Every reading is timed on the Pico when the amplifier says it is ready, not when it reaches the computer. That matters because the amplifier's own clock is only good to 3%. Counts are stored raw; `rig/newtons.py` turns them into newtons.
