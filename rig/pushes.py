"""The engraver's moves for a list of pushes, as GRBL G-code (tracker item A24).

    uv run python -m rig.pushes data/rig/box1/rig.toml       # prints everything & dry-runs it

**Nothing here opens a port or moves a machine**; `DryEngraver` stands in for one. That the real
engraver speaks standard GRBL is likely but unconfirmed. Unplug the laser; every line sent is also
checked to hold no command that could turn it on.

One push, step by step:

    1  approach   rod to the back edge, sideways onto its line, forward to 10 mm short of the box.
                  Always in that order, so the rod never sweeps sideways through the box
    2  find       0.5 mm steps until the load cell feels the box, then 1 mm back
    3  record     start the camera & force log; stand still, touching nothing (the force's zero)
    4  creep      0.02 mm steps until the cell reads 0.05 N. Stand still a second & read again: if the
                  force has gone, creep again. **Never back off here**
    5  push       from there, one 10 cm move, at the set speed & acceleration, then stand still
    6  return     stop recording; straight back to the back edge

How the three cooperate for steps 2 & 4: the Pico streams readings to the computer as it always
does; the computer sends ONE small jog, waits until the engraver answers that it stands still,
averages only readings that arrive after that, & decides on the next. So no delay of USB, Pico or
engraver can make it overshoot by more than one step: 0.02 mm, or 0.1 N at 5,000 N/m. Needs no
new wiring & no change to the Pico. (Wiring the Pico to the engraver's probe input & using G38.2
would be faster, if the board brings that input out: unknown.)

Why so careful in step 4: in A26's rehearsal (simulated) a rod that starts 0.1 mm short of the box
makes the answer fail, while starting pressed on by up to 0.04 mm is harmless. GRBL normally lets go of
its motors a moment after each move ($1), & belts can then relax; so $1=255 holds them on throughout.

Machine zero: the engraver may have no end switches, so by hand: move the rod to the front left
corner of the working area, then `G92 X0 Y0`. That zero is lost at power-off, & the camera's
`touches.csv` belongs to it: touch the sheet's corners again after setting a new one.
"""

import argparse
import math
import re
from dataclasses import dataclass

import numpy as np

from payoff import gantry as g
from rig import settings as st

MARGIN = 0.005         # m, kept free at every edge of the working area
GAP = 0.010            # m, where the approach stops short of the box
MOVE_SPEED = 0.05      # m/s, all moves but the push
COARSE, FINE = 0.5e-3, 0.02e-3   # m, steps
BACK_OFF = 1.0e-3      # m
FIND_LIMIT = 0.025     # m of coarse steps before giving up: the gap & a badly placed box
TOUCH = 0.05           # N, where the creep stops
HELD = 0.02            # N, less than this after standing still & the touch is lost
RETRIES = 3            # creeps more, before giving up
STILL = 1.0            # s at rest before & after a push

ACCEL_SETTING = {"x": 120, "y": 121}   # mm/s^2
RATE_SETTING = {"x": 110, "y": 111}    # mm/min
IDLE, ALWAYS_ON = 1, 255               # ms after a move until the motors let go; 255 = never
INCHES, LASER_MODE = 13, 32
OLD = "(old value)"


class Unsafe(ValueError):
    pass


def feed(speed):
    return round(speed * 60000, 1)   # m/s -> mm/min


def words(uv, axis):
    x, y = 1000 * st.to_machine(uv, axis) + 0.0
    return f"X{x:.3f} Y{y:.3f}"


# ---- the engraver's settings -------------------------------------------------------------

def parse_settings(lines):
    """The answer to `$$` -> {number: value}."""
    out = {}
    for line in lines:
        m = re.match(r"\s*\$(\d+)=([-\d.]+)", line)
        if m:
            out[int(m[1])] = float(m[2])
    if ACCEL_SETTING["x"] not in out:
        raise Unsafe("the answer to $$ holds no $120: this is not standard GRBL")
    return out


def prepare(engraver, accel, axis, speeds):
    """Read the settings, set the acceleration & keep the motors on, read them again. Returns the
    old values' lines, to send at the end: the engraver remembers settings after power-off."""
    number = ACCEL_SETTING[axis]
    old = parse_settings(engraver.send("$$"))
    if old.get(INCHES, 0) != 0:
        raise Unsafe("$13 is on: it reports in inches")
    if old.get(RATE_SETTING[axis], 0) < feed(max(speeds)):
        raise Unsafe(f"${RATE_SETTING[axis]} allows only {old.get(RATE_SETTING[axis], 0) / 60000:.3f} m/s, "
                     f"the fastest push needs {max(speeds):.3f}")
    if IDLE not in old:
        raise Unsafe("the answer to $$ holds no $1: the motors might let go between creep & push")
    want = {number: 1000 * accel, IDLE: ALWAYS_ON}
    engraver.send(f"${number}={1000 * accel:.3f}")
    engraver.send(f"${IDLE}={ALWAYS_ON}")
    now = parse_settings(engraver.send("$$"))
    for k, value in want.items():
        if abs(now.get(k, math.nan) - value) <= 0.01:
            continue
        raise Unsafe(f"asked for ${k}={value:.0f}, the engraver says {now.get(k, math.nan):.0f}")
    for line in ("M5 S0", "G21", "G90", "G94"):   # laser off, mm, absolute, mm a minute
        engraver.send(line)
    return f"${number}={old[number]:.3f}", f"${IDLE}={old[IDLE]:.0f}"


# ---- the moves ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Program:
    """Lines for one push; the steps between them need the load cell."""
    approach: tuple
    push: tuple
    back: tuple
    touch: float       # m, forward place of the rod where it should touch
    line: float        # m, sideways place of the rod


def corners(size, yaw):
    half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * np.asarray(size[:2]) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return half @ np.array([[c, s], [-s, c]])


def program(s, i):
    """Push number i of the settings `s`."""
    p, box, axis = s.pushes, s.box_at, s.axis
    speed, offset, yaw = p.speed[i], p.offset[i], p.yaw[i]
    limit = float(s.get("rig", "top_speed", 0.2))
    if speed > limit + 1e-9:
        raise Unsafe(f"push {i + 1}: {speed} m/s is over the engraver's {limit}")
    if speed > math.sqrt(p.accel * g.TRAVEL):
        raise Unsafe(f"push {i + 1}: {speed} m/s is never reached within 10 cm at {p.accel} m/s^2")
    area = np.array(s.get("rig", "area_mm", [315, 300]), dtype=float) / 1000
    low, high = np.sort(st.to_push([[0.0, 0.0], area], axis), axis=0)
    park, line = low[0] + MARGIN, s.lines[i]
    touch = box[0] + g.touching_x(s.size, offset, yaw)
    outline = box + corners(s.size, yaw)
    if min(touch - GAP, outline[:, 0].min() - g.TIP_RADIUS - MARGIN) < park:
        raise Unsafe(f"push {i + 1}: no room for the rod behind the box; put the box further forward")
    # Whatever way it turns, the box stays within its half diagonal.
    reach = box[0] + g.TRAVEL + math.hypot(*s.size[:2]) / 2
    if outline[:, 1].min() < low[1] or outline[:, 1].max() > high[1]:
        raise Unsafe(f"push {i + 1}: the box starts over the edge of the working area")
    if touch - GAP + FIND_LIMIT + g.TRAVEL > high[0] - MARGIN:
        raise Unsafe(f"push {i + 1}: the push would end over the edge of the working area")
    if reach > high[0]:
        raise Unsafe(f"push {i + 1}: the box could be pushed {1000 * (reach - high[0]):.0f} mm past the working area; "
                     "put it further back")
    slow, still = feed(MOVE_SPEED), f"G4 P{STILL:g}"
    forward = words([g.TRAVEL, 0.0], axis).split()[0 if axis == "x" else 1]
    # G91 & G90 stand alone, so a lost line cannot leave a long move in the wrong mode unseen.
    return Program(
        ("G90", f"G1 {words([park, line], axis)} F{slow:g}", f"G1 {words([touch - GAP, line], axis)} F{slow:g}", "G4 P0"),
        ("G91", f"G1 {forward} F{feed(speed):g}", "G90", still),
        ("G90", f"G1 {words([park, line], axis)} F{slow:g}", "G4 P0"), touch, line)


# ---- the load cell in the loop ---------------------------------------------------------------

def step_until_touch(engraver, force, axis, step, limit, threshold=TOUCH, zero=None):
    """Jog forward `step` at a time until `force()` rises by `threshold`. `force()` waits for new
    readings & returns their mean in N; it is called only while the engraver stands still.
    `zero`: the reading when touching nothing; measured first if not given. Returns the distance moved."""
    zero, letter = force() if zero is None else zero, axis.upper()
    for n in range(1, math.floor(limit / step + 1e-6) + 1):
        engraver.send(f"$J=G91 G21 {letter}{1000 * step:.3f} F{feed(0.01):g}")
        engraver.wait_until_still()
        if force() - zero >= threshold:
            return n * step
    raise Unsafe(f"no touch within {1000 * limit:.1f} mm: is the box in place & the load cell read?")


def creep(engraver, force, axis):
    """Step 4. Ends touching, with the touch seen to outlast a second of standing still."""
    zero, left = force(), BACK_OFF + COARSE
    for _ in range(1 + RETRIES):
        left -= step_until_touch(engraver, force, axis, FINE, left, zero=zero)
        engraver.send(f"G4 P{STILL:g}")
        engraver.wait_until_still()
        if force() - zero >= HELD:
            return
    raise Unsafe(f"the touch was lost {1 + RETRIES} times while standing still: loose belt, or motors that let go?")


def run_push(engraver, force, prog, axis, start_recording=lambda: None, stop_recording=lambda: None,
             stand_still=lambda: None):
    """The six steps above. `stand_still` waits out the force's zero. If anything fails the rod
    stays where it is: nothing moves again until someone has looked."""
    for line in prog.approach:
        engraver.send(line)
    engraver.wait_until_still()
    step_until_touch(engraver, force, axis, COARSE, FIND_LIMIT)
    engraver.send(f"$J=G91 G21 {axis.upper()}{-1000 * BACK_OFF:.3f} F{feed(0.01):g}")
    engraver.wait_until_still()
    start_recording()
    try:
        stand_still()
        creep(engraver, force, axis)
        for line in prog.push:
            engraver.send(line)
        engraver.wait_until_still()
    finally:
        stop_recording()
    for line in prog.back:
        engraver.send(line)
    engraver.wait_until_still()


# ---- a stand-in for the engraver ---------------------------------------------------------------

class DryEngraver:
    """Follows the few GRBL commands used here & refuses every other, any move outside the working
    area, any speed over the limit & anything that could light the laser. `place` is X & Y, m."""

    ALLOWED = {"G": {0.0, 1.0, 4.0, 21.0, 90.0, 91.0, 94.0}, "M": {5.0}, "S": {0.0}}

    def __init__(self, area=(0.315, 0.300), top_speed=0.2, settings=None):
        self.area, self.top_speed = np.asarray(area, dtype=float), top_speed
        self.settings = {1: 25, 13: 0, 32: 1, 110: 12000, 111: 12000, 120: 500, 121: 500, **(settings or {})}
        self.place, self.relative, self.feed, self.log = np.zeros(2), False, 0.0, []

    def send(self, line):
        self.log.append(line)
        if line == "$$":
            return [f"${k}={v:.3f}" for k, v in sorted(self.settings.items())] + ["ok"]
        if m := re.fullmatch(r"\$(\d+)=([\d.]+)", line):
            if int(m[1]) not in {IDLE, *ACCEL_SETTING.values()}:
                raise Unsafe(f"{line}: only the acceleration & $1 may be set")
            self.settings[int(m[1])] = float(m[2])
            return ["ok"]
        jog = line.startswith("$J=")
        code = line[3:] if jog else line
        if not re.fullmatch(r"([A-Z]-?[\d.]+\s*)+", code):
            raise Unsafe(f"{line}: not understood")
        w = [(a, float(b)) for a, b in re.findall(r"([A-Z])(-?[\d.]+)", code)]
        for letter, value in w:
            if value not in self.ALLOWED.get(letter, {value}) or letter not in "GMSXYFP":
                raise Unsafe(f"{line}: {letter}{value:g} is not allowed")
        codes, values = {v for a, v in w if a == "G"}, dict((a, v) for a, v in w if a != "G")
        relative = 91.0 in codes or (self.relative and 90.0 not in codes)
        if not jog:
            self.relative = relative
        if 4.0 in codes or not {"X", "Y"} & values.keys():
            return ["ok"]
        speed = values.get("F", None if jog else self.feed)
        if 0.0 in codes or not speed:
            raise Unsafe(f"{line}: a move without a set speed")
        if speed > feed(self.top_speed) + 0.1:
            raise Unsafe(f"{line}: over {self.top_speed} m/s")
        if not jog:
            self.feed = speed
        goal = self.place.copy()
        for j, letter in enumerate("XY"):
            if letter in values:
                goal[j] = values[letter] / 1000 + (self.place[j] if relative else 0)
        if (goal < -1e-9).any() or (goal > self.area + 1e-9).any():
            raise Unsafe(f"{line}: would go to X{1000 * goal[0]:.1f} Y{1000 * goal[1]:.1f}, outside the working area")
        self.place = goal
        return ["ok"]

    def wait_until_still(self):
        pass


def dry_run(s, misplaced=0.0, stiffness=5000.0):
    """Every push of `s` on a DryEngraver, with a pretend box `misplaced` m further forward than
    planned that pushes back like a spring. Returns the engraver, for its log & place."""
    area = np.array(s.get("rig", "area_mm", [315, 300]), dtype=float) / 1000
    engraver = DryEngraver(area, float(s.get("rig", "top_speed", 0.2)))
    old = prepare(engraver, s.accel, s.axis, s.pushes.speed)
    for i in range(len(s.pushes)):
        prog = program(s, i)
        box = [prog.touch + misplaced]

        def force():
            deep = st.to_push(engraver.place, s.axis)[0] - box[0]
            box[0] += max(deep - 1e-4, 0)   # past 0.5 N it slides
            return stiffness * min(max(deep, 0), 1e-4)
        run_push(engraver, force, prog, s.axis)
    for line in old:
        engraver.send(line)
    return engraver


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("settings", help="rig.toml, or its folder")
    s = st.load(p.parse_args().settings)
    for w in s.outside_training():
        print("WARNING:", w, "(the editors were not trained there)")
    number = ACCEL_SETTING[s.axis]
    print(f"; before the first push\n$$\n${number}={1000 * s.accel:.3f}\n${IDLE}={ALWAYS_ON}   ; keep the motors on\n$$   ; check that both took\n"
          "M5 S0\nG21\nG90\nG94")
    x, y = 1000 * st.to_machine(s.box_at, s.axis)
    for i in range(len(s.pushes)):
        prog = program(s, i)
        print(f"\n; push {i + 1}: put the box's center at X{x:.0f} Y{y:.0f}, turned "
              f"{math.degrees(s.pushes.yaw[i]):+.0f} degrees; within 2 mm & 3 degrees is enough, the camera measures it")
        print(*prog.approach, sep="\n")
        print(f"; find the box in {1000 * COARSE:g} mm steps, {1000 * BACK_OFF:g} mm back, start recording, "
              f"stand still, creep in {1000 * FINE:g} mm steps to {TOUCH} N,\n"
              f"; stand still {STILL:g} s, check that the force is still there, & push from here without backing off")
        print(*prog.push, sep="\n")
        print("; stop recording")
        print(*prog.back, sep="\n")
    print(f"\n; after the last push: ${number}={OLD} & ${IDLE}={OLD}")
    for off in (-0.005, 0.0, 0.005):
        dry_run(s, off)
    print("\n; dry run passed, with the box where planned, 5 mm nearer & 5 mm further: laser off, inside the working area, within the speed limit")


if __name__ == "__main__":
    main()
