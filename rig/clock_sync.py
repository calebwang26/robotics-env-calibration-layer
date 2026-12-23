"""How to line up the rig's force & camera times to 2 ms (tracker item A24). SIMULATED.

    uv run python -m rig.clock_sync            # the comparison in rig/README.md

What must be known, for each recording, is the time (on the Pico's clock) at which a frame
shows the box's marker, & how much earlier than its time stamp a force reading was true.
Four things stand between them:

    offset     camera & Pico clocks are unrelated, & start anew with every recording
    exposure   a frame shows the middle of its exposure, not its start or arrival
    readout    a rolling shutter takes rows one after another, top to bottom
    filter     the amplifier's digital filter reports the force of a little earlier; the
               NAU7802 data sheet gives no figure, only that 6 conversions flush old data

Lights switched by the Pico show the first three. Only something that moves AND pushes shows
the fourth: taps against a box, or shaking a known mass on the rod.

`fit_lights` & `shake_delay` take plain arrays, so the real recordings can go through them.
"""

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # cma asks for matplotlib
    import cma

LIMIT = 2e-3                # s, A23
FPS = 30.0
LIGHT_ROWS = (0.1, 0.9)     # where the two lights sit, 0 = top of the picture, 1 = bottom
BLINK = (0.070, 0.170)      # s, as rig/pico/main.py

# ---------------------------------------------------------------- the pretend rig


@dataclass(frozen=True)
class Rig:
    """Drawn once per trial; constant over its recordings, as on a real rig."""
    period: float      # s between frames on the Pico's clock
    exposure: float    # s
    readout: float     # s from the top row to the bottom row
    gain: float        # how far the lights overexpose the camera
    filter_delay: float  # s
    rate: float        # force readings a second
    row: float         # of the box's marker
    drag: float        # N, a cable or the like rubbing on the shaken mass
    vibration: float   # N, motors


def draw_rig(rng):
    return Rig(period=(1 + rng.uniform(-1e-3, 1e-3)) / FPS, exposure=rng.uniform(0.002, 0.015),
               readout=rng.uniform(0.010, 0.030), gain=rng.uniform(1.0, 4.0),
               filter_delay=rng.uniform(0.0, 0.010), rate=320 * (1 + rng.uniform(-0.03, 0.03)),
               row=rng.uniform(0.3, 0.7), drag=rng.uniform(0.0, 0.01), vibration=rng.uniform(0.0, 0.3))


@dataclass(frozen=True)
class Frames:
    """`true_mid` (time of the middle of the exposure at the top row) is for scoring only."""
    stamps: np.ndarray   # s, the computer's clock, late by a varying amount
    true_mid: np.ndarray


def film(rig, seconds, rng):
    n = np.arange(int(seconds / rig.period))
    mid = rng.uniform(1.0, 2.0) + rig.period * n   # the Pico starts first
    stamps = rng.uniform(0, 1e3) + mid + 0.02 + rng.exponential(0.002, len(n))
    stamps += np.where(rng.random(len(n)) < 0.005, rng.uniform(0.02, 0.05, len(n)), 0)  # the computer was busy
    stamps = np.maximum.accumulate(stamps + 1e-6 * n)
    kept = rng.random(len(n)) > 0.005               # dropped frames
    return Frames(stamps[kept], mid[kept])


def blink_times(seconds, rng):
    t = np.cumsum(rng.uniform(*BLINK, int(seconds / BLINK[0]) + 2))
    t = t[t < seconds]
    return t, np.arange(len(t)) % 2 == 0


def lit_time(t, edges, on):
    """Seconds the light has been on up to t, given when it switched."""
    total = np.concatenate([[0.0], np.cumsum(np.diff(edges) * on[:-1])])
    i = np.searchsorted(edges, t) - 1
    j = np.maximum(i, 0)
    return np.where(i < 0, 0.0, total[j] + (t - edges[j]) * on[j])


def lit_share(mid, exposure, edges, on):
    return (lit_time(mid + exposure / 2, edges, on) - lit_time(mid - exposure / 2, edges, on)) / exposure


def film_lights(rig, frames, edges, on, rng):
    """Brightness of each light in each frame [n, 2]. The curve is sRGB's, clipped, over some
    background; the fit below assumes a plain power, so it is never exactly right."""
    out = []
    for row in LIGHT_ROWS:
        x = np.minimum(1, rig.gain * lit_share(frames.true_mid + rig.readout * row, rig.exposure, edges, on))
        srgb = np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
        out.append(0.1 + 0.8 * srgb + rng.normal(0, 0.02, len(x)))
    return np.stack(out, 1)


def reading_times(rig, seconds, rng):
    return np.arange(rng.uniform(0, 1 / rig.rate), seconds, 1 / rig.rate)


def motors(rig, t, rng):
    """Vibration at a few step frequencies, & the noise A22 assumed."""
    out = rng.normal(0, 0.02, len(t))
    for f in rng.uniform(40, 400, 3):
        out += rig.vibration / 3 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return out


# ---------------------------------------------------------------- lights

MAX_RESIDUAL = 0.08   # good fits here leave about 0.04, lost ones 0.17 or more


def frame_numbers(stamps):
    """Count frames, leaving gaps where one was dropped; also the period between them."""
    since = stamps - stamps[0]
    usual = np.median(np.diff(stamps))
    # The period is the one at which the stamps line up best. The usual gap alone is off by up to
    # 0.4%, enough to lose count within seconds.
    step = 0.05 * usual / since[-1]
    tries = usual * (1 + np.arange(-0.01, 0.01, step))
    turn = np.array([np.exp(2j * np.pi * since / t).mean() for t in tries])
    best = np.argmax(np.abs(turn))
    period, phase = tries[best], np.angle(turn[best]) / (2 * np.pi)
    n = np.rint(since / period - phase).astype(int)
    for i in range(len(n) - 2, -1, -1):   # a late stamp cannot push a frame past the next one
        n[i] = min(n[i], n[i + 1] - 1)
    late = since - period * n
    near = np.abs(late - np.median(late)) < 0.008
    return n - n[0], np.polyfit(n[near], since[near], 1)[0]


@dataclass(frozen=True)
class LightFit:
    mid: np.ndarray      # [n] s, Pico's clock: middle of each frame's exposure at the top row
    readout: float       # s, top row to bottom row
    exposure: float
    residual: float      # rms brightness, 0 to 1

    @property
    def ok(self):
        """False: the blink pattern was not found, so the times mean nothing."""
        return self.residual < MAX_RESIDUAL

    def at(self, row):
        return self.mid + self.readout * np.asarray(row)


def fit_lights(stamps, brightness, edges, on, rows=LIGHT_ROWS, seed=1):
    """When each frame was taken, from two lights at different heights in the picture.

    stamps [n] on any clock; brightness [n, 2]; edges & on: when the lights switched & to what,
    on the Pico's clock (`rig.force_log.Log.led_t`, `.led_on`)."""
    n, period = frame_numbers(np.asarray(stamps))
    low, high = np.percentile(brightness, [5, 95], axis=0)
    seen = (brightness - low) / (high - low)

    # Coarse: slide the blink pattern along until it matches.
    span = n[-1] * period
    starts = np.arange(edges[0] - 0.1, max(edges[-1] - span, edges[0]) + 0.2, 0.004)
    share = lit_share(starts[:, None] + n * period, 0.01, edges, on)
    start = starts[np.argmin(((share[..., None] - seen) ** 2).sum((1, 2)))]

    # Fine: start time at each light, drift over the recording, exposure & the camera's curve.
    centre = n - n.mean()

    def unpack(p):
        mids = [start + period * n + (p[j] + p[2] * centre / centre.max()) * 1e-3 for j in (0, 1)]
        return mids, np.exp(np.clip(p[3], -2.5, 1.2)) * 0.01, np.exp(abs(p[4])), 0.2 + abs(p[5])

    def loss(p):
        mids, exposure, gain, power = unpack(p)
        return sum(np.mean((np.minimum(1, gain * np.maximum(lit_share(m, exposure, edges, on), 0)) ** power
                            - seen[:, j]) ** 2) for j, m in enumerate(mids))

    best = None
    for i in range(4):   # again only if the first search got stuck
        found = cma.fmin2(loss, [0, 0, 0, -0.3, 0.5, 0.3], 1.0,
                          {"CMA_stds": [8, 8, 1, 0.5, 0.5, 0.2], "verbose": -9, "seed": seed + i,
                           "tolfun": 1e-8, "tolx": 1e-3, "maxfevals": 1500})[1].result
        best = found if best is None or found.fbest < best.fbest else best
        if np.sqrt(best.fbest / 2) < MAX_RESIDUAL:
            break
    mids, exposure, _, _ = unpack(best.xbest)
    readout = np.mean(mids[1] - mids[0]) / (rows[1] - rows[0])
    return LightFit(mids[0] - readout * rows[0], readout, exposure, np.sqrt(best.fbest / 2))


# ---------------------------------------------------------------- shaking a known mass

SHAKES = (1.5, 2.0, 3.0)    # Hz, one recording each; 10 mm at 3 Hz is just under 0.2 m/s
SHAKE_SIZE = 0.010          # m
SHAKE_MASS = 0.3            # kg


def shake(rig, frames, hz, seconds, rng, mass=SHAKE_MASS):
    """Marker position in each frame, force times & forces: the mass is bolted to the rod &
    touches nothing, so force = mass x acceleration, whatever the belt & load cell do."""
    w, phase = 2 * np.pi * hz * (1 + rng.uniform(-1e-3, 1e-3)), rng.uniform(0, 2 * np.pi)
    third = rng.uniform(-0.05, 0.05)  # the path is not a clean sine

    def x(t):
        return SHAKE_SIZE * (np.sin(w * t + phase) + third * np.sin(3 * (w * t + phase)))

    def force(t):
        a = -SHAKE_SIZE * w ** 2 * (np.sin(w * t + phase) + 9 * third * np.sin(3 * (w * t + phase)))
        return mass * a + rig.drag * np.sign(np.cos(w * t + phase))

    pos = x(frames.true_mid + rig.readout * rig.row) + rng.normal(0, 3e-4, len(frames.true_mid))
    t = reading_times(rig, seconds + 3, rng)
    return pos, t, force(t - rig.filter_delay) + motors(rig, t, rng)


def _wave(t, y, w):
    A = np.stack([np.ones_like(t), np.sin(w * t), np.cos(w * t), np.sin(3 * w * t), np.cos(3 * w * t)], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return complex(c[1], c[2]), np.sum((A @ c - y) ** 2)


def shake_delay(recordings):
    """The force clock's delay behind the (light-fitted) camera times, s.

    recordings: (hz, frame times, marker position, force times, force), at two or more speeds.
    A delay turns the force's phase in proportion to speed; rubbing turns it by less as the
    acceleration grows. Fitting both keeps the rubbing out of the delay."""
    rows, turns = [], []
    for hz, t_pos, pos, t_force, force in recordings:
        w = 2 * np.pi * hz
        middle = t_pos.mean()
        for width in (3e-3, 3e-4, 3e-5):   # the commanded speed is only nearly right
            tries = w * (1 + width * np.linspace(-1, 1, 21))
            w = tries[np.argmin([_wave(t_pos - middle, pos, v)[1] for v in tries])]
        inside = (t_force > t_pos[0]) & (t_force < t_pos[-1])
        moved, _ = _wave(t_pos - middle, pos, w)
        pushed, _ = _wave(t_force[inside] - middle, force[inside], w)
        turns.append(-np.angle(pushed / -moved))
        rows.append([w, -1 / abs(pushed)])
    return np.linalg.lstsq(np.array(rows), np.array(turns), rcond=None)[0][0]


# ---------------------------------------------------------------- taps


def tap(t_hit, rng, dt=1e-4):
    """The rod runs into a light resting box at a steady 0.15 m/s: times, box position, force.
    The box moves only once the load cell's spring is loaded past its friction, so it is always
    late; a heavier box is later still, a lighter one is lost in the motors' vibration."""
    mass, friction, k = rng.uniform(0.2, 0.3), rng.uniform(0.3, 0.5), rng.uniform(2500, 7500)
    v = 0.15
    c = 2 * np.sqrt(k * 0.02)
    t = np.arange(0, 0.12, dt)
    x, u, xs, fs = 0.0, 0.0, [], []
    for time in t:
        f = max(0.0, k * (v * time - x) + c * (v - u))
        hold = friction * mass * 9.81
        net = f - hold if (u > 0 or f > hold) else 0.0
        xs.append(x)
        fs.append(f)
        u = max(0.0, u + net / mass * dt)
        x += u * dt
    return t + t_hit, np.array(xs), np.array(fs)


def tap_delay(rig, frames, hits, rng, seconds):
    """Camera time minus force time of each tap's start, as (frame count time, difference).
    The camera's start is where the box's steady slide, traced back, leaves its rest position."""
    t_force = reading_times(rig, seconds + 3, rng)
    force = motors(rig, t_force, rng)
    taps = [tap(h, rng) for h in hits]
    for t, _, f in taps:
        force += np.interp(t_force - rig.filter_delay, t, f, left=0, right=0)
    n, period = frame_numbers(frames.stamps)
    out = []
    for t, x, _ in taps:
        shown = frames.true_mid + rig.readout * rig.row
        near = (shown > t[0] - 0.3) & (shown < t[-1])
        clock = n[near] * period
        pos = np.interp(shown[near], t, x) + rng.normal(0, 3e-4, near.sum())
        grid = clock[0] + np.arange(0, clock[-1] - clock[0], 2e-4)
        ramp = np.maximum(clock - grid[:, None], 0)
        rest = pos[:5].mean()
        slope = (ramp * (pos - rest)).sum(1) / np.maximum((ramp ** 2).sum(1), 1e-12)
        ok = (ramp > 0).sum(1) >= 2
        seen = grid[np.argmin(np.where(ok, ((slope[:, None] * ramp - pos + rest) ** 2).sum(1), np.inf))]
        window = (t_force > t[0] - 0.1) & (t_force < t[-1])
        above = force[window] > 5 * np.std(force[(t_force > t[0] - 0.2) & (t_force < t[0] - 0.05)]) + 0.05
        if above.any():
            out.append((seen, seen - t_force[window][np.argmax(above)]))
    return np.array(out), n * period


# ---------------------------------------------------------------- the comparison

METHODS = ("one tap", "20 taps, fitted together", "one light", "two lights",
           "two lights + shaking, once", "two lights + shaking, no mass")
LENGTHS = (3, 5, 10, 20)


def lights_run(rig, seconds, rng):
    frames = film(rig, seconds, rng)
    edges, on = blink_times(seconds + 3, rng)
    return frames, edges, on, film_lights(rig, frames, edges, on, rng)


def shaken(rig, rng, masses):
    """The delay found with each mass, from the same films of the lights."""
    out = [[] for _ in masses]
    for hz in SHAKES:
        frames, edges, on, bright = lights_run(rig, 20, rng)
        fit = fit_lights(frames.stamps, bright, edges, on)
        for rows, mass in zip(out, masses):
            rows.append((hz, fit.at(rig.row), *shake(rig, frames, hz, 20, rng, mass)))
    return [shake_delay(rows) for rows in out]


def trial(seed):
    """Errors, s, of one pretend rig: (camera minus force time as estimated) minus the truth."""
    rng = np.random.default_rng([24, seed])
    rig = draw_rig(rng)
    err = {}

    # Taps, in one 60 s recording.
    frames = film(rig, 60, rng)
    hits = 4 + 2.6 * np.arange(20) + rng.uniform(0, 0.3, 20)
    found, clock = tap_delay(rig, frames, hits, rng, 60)
    truth = clock - (frames.true_mid + rig.readout * rig.row + rig.filter_delay)
    at = found[:, 0]
    err["one tap"] = found[0, 1] - np.interp(at[0], clock, truth)
    usual = np.abs(found[:, 1] - np.median(found[:, 1])) < 0.010
    at, gap = at[usual], found[usual, 1]
    line = np.polyfit(at - at.mean(), gap, 1)[1]
    err["20 taps, fitted together"] = line - np.interp(at.mean(), clock, truth)

    # Lights, in every recording; the filter's delay is found once, from shaking.
    light = {}
    for seconds in LENGTHS:
        frames, edges, on, bright = lights_run(rig, seconds, rng)
        fit = fit_lights(frames.stamps, bright, edges, on)
        light[seconds] = np.inf if not fit.ok else np.abs(fit.at(rig.row) - frames.true_mid - rig.readout * rig.row).max()
    camera = np.mean(fit.at(rig.row) - frames.true_mid) - rig.readout * rig.row
    err["one light"] = (np.mean(fit.at(LIGHT_ROWS[0]) - frames.true_mid) - rig.readout * rig.row
                        - rig.filter_delay)
    err["two lights"] = camera - rig.filter_delay
    heavy, bare = shaken(rig, rng, (SHAKE_MASS, 0.020))
    err["two lights + shaking, once"] = camera + heavy - rig.filter_delay
    err["two lights + shaking, no mass"] = camera + bare - rig.filter_delay
    return err, light


def describe(errors):
    size = np.abs(errors) * 1e3
    return f"{np.median(size):6.2f} {np.percentile(size, 95):8.2f} {100 * np.mean(size <= LIMIT * 1e3):8.0f}%"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trials", type=int, default=120)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = p.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"   # one thread per worker, or they fight over the cores
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(trial, range(a.trials)))
    print(f"{a.trials} pretend rigs; error in ms\n{'':32}median 95% under  within 2")
    for name in METHODS:
        print(f"{name:32}{describe(np.array([e[name] for e, _ in results]))}")
    print("\nthe lights' part alone, worst frame, by length of recording (inf: refused by its own check)")
    for seconds in LENGTHS:
        print(f"{seconds:3} s{'':27}{describe(np.array([l[seconds] for _, l in results]))}")


if __name__ == "__main__":
    main()
