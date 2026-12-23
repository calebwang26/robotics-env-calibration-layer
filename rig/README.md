# The gantry rig (A24): force logger & clock alignment

Plan: `docs/rig_plan.md`. **Nothing here has run on real parts yet**: the logger is tested against a fake chip, & the clock results below are simulated.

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

`fit_lights` & `shake_delay` take plain arrays, for use on real recordings. Check `LightFit.ok`: it is False if the blink pattern was not found. **Not written yet:** reading the lights' brightness & the marker's position out of a video.

## Force logger

| Pico 2 W pin | to |
|---|---|
| 3V3, GND | amplifier power (check that the board takes 3.3 V) |
| GP4, GP5 | amplifier SDA, SCL |
| GP6 | amplifier DRDY (some boards call it INT). If it is not brought out, set `DRDY = None` in `main.py`; times are then a little less exact |
| GP15 | both lights, each through its own 330 ohm resistor to GND |

One light goes near the top of the picture & one near the bottom, neither moving nor hidden by the carriage.

1. Install MicroPython on the Pico & copy `rig/pico/nau7802.py` & `rig/pico/main.py` onto it.
2. Record (the port's name is in Device Manager):

   ```
   uv run --with pyserial python -m rig.force_log COM5 data/rig/test.csv --seconds 20
   ```

3. It prints the rate & any missing or late readings. Read the file with `rig.force_log.load`.

Every reading is timed on the Pico when the amplifier says it is ready, not when it reaches the computer. That matters because the amplifier's own clock is only good to 3%. Counts are stored raw; turning them into newtons is step 2 of the plan.
