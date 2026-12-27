"""One push's video & force log -> the editor's 40 frames (tracker item A24). Tested on
synthetic recordings only (`rig/pretend.py`).

The steps, & what is assumed:

    one clock    the lights' fit gives each frame's time on the Pico's clock, at the row where the
                 marker was. A force reading was true `force_delay` before its time stamp
    zero force   the mean of the first `still_seconds`, when the rod touches nothing
    start pose   the mean over the last frames at rest, after the creep
    start time   when the carriage left. Its path is known (`payoff.gantry.carriage`), so only its
                 start is unknown. Three ways, all worked out, the first available one used:
                   carriage   a marker on the carriage itself
                   force      the rise of the force: before the box slides, force = stiffness x
                              distance (+ damping), so the time to a small force is known
                   box        the rod's place worked out from the box's pose, its size & the
                              spring's bend. Only a check: it leans most on a right stiffness
    touch        the force just before the start, which the creep left there; &, with a carriage
                 marker, the gap: how far the carriage went before the force rose. In A26's
                 rehearsal (simulated) 0.02 mm was harmless, 0.05 cost 3 points, 0.1 failed
    frames       pose interpolated to 40 frames of 37.5 ms from the start; force the mean of the
                 readings since the frame before, at the simulator's reading times. x & y from the start pose, angle from the push
                 direction, as `payoff/gantry.py`

Nothing is filled in silently: frames without a marker are counted in the notes, & a gap longer
than MAX_GAP makes the push unusable.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from payoff import gantry as g
from rig import clock_sync, force_log, settings as st, video

THREADS = 4
RATES = (320, 80)
MAX_GAP = 0.080         # s between frames with a marker: one lost frame at 30 a second
MIN_READINGS = 6        # of the usual 12 in a frame
REST = 0.6              # s of frames before the start that give the start pose
MIN_REST_FRAMES = 6
STILL_BOX = 0.0005      # m, spread allowed at rest
MOVED = 0.002           # m, by then the push has surely begun
SPEED_ERROR = 0.03      # share, commanded against seen
START_SPREAD = 0.010    # s, between the ways of finding the start
ZERO_DRIFT = 0.03       # N, between the halves of the still part
RISE = 0.3              # share of the steady force at which the rise is timed
MIN_FORCE = 0.05        # N, contact
TOUCHING = 0.02         # N just before the start: less, & the rod may not have touched
# m. A gap reads right to about 0.03 mm with the right stiffness (40 simulated boxes); with none
# there, up to 0.06 showed, & up to 0.11 with the stiffness taken 20% too high.
GAP_NOTED, GAP_REFUSED = 0.05e-3, 0.08e-3


class Unusable(ValueError):
    pass


@dataclass
class Push:
    """One push, ready for the editor, or `problem` says why not."""
    frames: np.ndarray = None         # [40, 6] as gantry.Recording.frames; 1,000 a second is NaN
    offset: float = math.nan          # m, measured
    yaw: float = math.nan             # rad, measured
    start: float = math.nan           # s on the Pico's clock
    starts: dict = field(default_factory=dict)   # way -> s
    problem: str = ""
    touch: float = math.nan           # N, just before the start
    gap: float = math.nan             # m the carriage went before the force rose; NaN without its marker
    notes: list = field(default_factory=list)


# ---- frames of reference ------------------------------------------------------------------

def to_push_frame(pose, machine, axis):
    """Table poses [n, 3] -> the push frame."""
    turn = machine.angle - (math.pi / 2 if axis == "y" else 0.0)
    return np.column_stack([st.to_push(machine(pose[:, :2]), axis), pose[:, 2] + turn])


def box_center(pose, at, turned):
    """Marker poses -> the box's, for a marker stuck on at `at` (m), turned by `turned`."""
    yaw = pose[:, 2] - turned
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([pose[:, 0] - c * at[0] + s * at[1], pose[:, 1] - s * at[0] - c * at[1], yaw])


# ---- the start ----------------------------------------------------------------------------

def time_at(distance, speed, accel):
    """When the carriage has gone `distance`."""
    t = np.linspace(0, g.RECORD_SECONDS + g.TRAVEL / speed, 20001)
    return float(np.interp(distance, g.carriage(t, speed, accel)[0], t))


def fit_path(t, x, speed, accel, near, reach=0.15):
    """The start time at which the commanded path lies closest to places x [n] at times t [n]."""
    for step in (2e-3, 1e-4):
        tries = near + np.arange(-reach, reach + step / 2, step)
        off = np.abs(x - g.carriage(t - tries[:, None], speed, accel)[0])
        # Squares up to 1 mm, then straight: one bad frame must not decide.
        cost = np.where(off < 1e-3, off ** 2, 2e-3 * off - 1e-6).sum(1)
        near, reach = tries[np.argmin(cost)], 2 * step
    return float(near)


def rod_from_box(pose, size, line, start_x):
    """How far the rod has gone, from the box's poses [n, 3] if it touches; NaN where it cannot."""
    out = np.full(len(pose), np.nan)
    for i, (x, y, yaw) in enumerate(pose):
        try:
            out[i] = x + g.touching_x(size, line - y, yaw) - start_x
        except ValueError:
            pass   # the box has turned out of the rod's way
    return out


def force_rise(t, force, speed, near):
    """(time, level): when the force passes a small share of its steady value; None if unclear."""
    before = (t > near - 0.4) & (t < near - 0.08)
    after = (t > near + 0.1) & (t < near + g.TRAVEL / speed - 0.05)
    if before.sum() < 20 or after.sum() < 20:
        return None
    rest = force[before].mean()
    level = RISE * (np.median(force[after]) - rest)
    if level < max(MIN_FORCE / 2, 4 * force[before].std() / math.sqrt(5)):
        return None    # lost in the noise
    smooth = np.convolve(force, np.full(5, 0.2), mode="same") - rest
    window = np.flatnonzero((t > near - 0.08) & (t < near + 0.15))
    above = window[smooth[window] > level]
    if len(above) == 0 or above[0] == 0:
        return None
    i = above[0]
    return float(np.interp(level, smooth[[i - 1, i]], t[[i - 1, i]])), float(level)


def start_from_force(rise, speed, accel, stiffness):
    """The start, if the rod touched from the start."""
    ramp = np.linspace(0, 0.1, 10001)
    x, v = g.carriage(ramp, speed, accel)
    model = stiffness * x + g.damping_of(stiffness) * v
    return float(rise[0] - np.interp(rise[1], model, ramp))


def start_gap(rise, start, speed, accel, stiffness):
    """How far the carriage went before the rod pushed, m, for a known `start`: what is left of its
    way at the rise once the spring's bend is taken off."""
    x, v = g.carriage(np.array([rise[0] - start]), speed, accel)
    return float(x[0] - (rise[1] - g.damping_of(stiffness) * v[0]) / stiffness)


# ---- force per frame -------------------------------------------------------------------------

def force_frames(t, force, start):
    """{rate: mean force [40]} from readings at true times t; & the fewest readings in a frame.

    The simulator reads the force at 1/320 s, 2/320 s ... after the start. The amplifier reads at
    its own times & rate, so its readings are first interpolated to those. Sorting them into frames
    as they are moved the mean by up to one reading, & with it the first frame, where the force
    jumps: that alone put the 320-a-second editor 9 & 11% off on two light pretend boxes, 1 & 2% after."""
    since = t - start
    frame = np.ceil(since / g.FRAME - 1e-9).astype(int) - 1
    count = np.bincount(frame[(frame >= 0) & (frame < g.N_FRAMES)], minlength=g.N_FRAMES)
    # 80 a second as in A26: each is five of the 320's, centered on its own time.
    five = np.convolve(force, np.array([0.5, 1, 1, 1, 0.5]) / 4, mode="same")
    out = {}
    for rate, value in ((320, force), (80, five)):
        out[rate] = np.bincount(g.frame_of_reading(rate), np.interp(g.reading_times(rate), since, value),
                                g.N_FRAMES) / g.readings_per_frame(rate)
    return out, int(count.min())


# ---- one push ---------------------------------------------------------------------------------

def when(fit, track):
    """Pico times of the frames in which the marker was found."""
    return fit.at(np.where(track.found, track.row, 0.5))[track.found]


def light_fit(film, log, size):
    if film.brightness.shape[1] != 2:
        raise Unusable("two lights are needed")
    spread = np.ptp(np.percentile(film.brightness, [5, 95], axis=0), axis=0)
    if (spread < 0.05).any():
        raise Unusable(f"light {int(np.argmin(spread)) + 1} does not blink in the video: wrong place in the settings, or hidden")
    if len(log.led_t) < 10:
        raise Unusable("the force log holds fewer than 10 light switches")
    rows = [y / size[1] for _, y in film.light_places]
    fit = clock_sync.fit_lights(film.stamps, film.brightness, log.led_t, log.led_on, rows)
    if not fit.ok:
        raise Unusable(f"the lights in the video do not match the force log (left over {fit.residual:.2f}): "
                       "not the same recording, a light partly hidden, or frames lost without a trace")
    return fit


def first_move(t, pose):
    """A rough time at which the box is under way."""
    began = np.median(pose[: max(3, len(pose) // 10)], axis=0)
    far = np.hypot(*(pose[:, :2] - began[:2]).T) > 5 * MOVED
    late = np.flatnonzero(far[:-1] & far[1:])
    if len(late) == 0:
        raise Unusable("the box never moved")
    return t[late[0]]


def assemble(film, log, newtons, camera_size, machine, s, i):
    """Push i of the settings `s`. `film` from `video.read`, `log` from `force_log.load`."""
    out = Push()
    try:
        _assemble(out, film, log, newtons, camera_size, machine, s, i)
    except Unusable as e:
        out.problem = str(e)
    return out


def _assemble(out, film, log, newtons, camera_size, machine, s, i):
    speed, accel, line, size = s.pushes.speed[i], s.accel, s.lines[i], s.size
    stiffness = float(s.get("rig", "stiffness"))
    if film.even_stamps:
        out.notes.append("the video's time stamps are exactly even, so they may be made up; only the lights vouch for them")
    if log.missing or log.late:
        out.notes.append(f"{log.missing} force readings missing, {log.late} dropped as late")

    fit = light_fit(film, log, camera_size)
    t_force = log.t - float(s.get("rig", "force_delay_ms")) / 1000

    # The box
    track = film.tracks[int(s.get("box", "marker"))]
    found = track.found
    if found.sum() < 20:
        raise Unusable(f"the box's marker was found in only {found.sum()} of {len(found)} frames")
    t_all = fit.at(np.where(found, track.row, 0.5))
    t = t_all[found]
    pose = box_center(to_push_frame(track.pose[found], machine, s.axis),
                      np.array(s.get("box", "marker_at_mm", [0, 0])) / 1000, math.radians(s.get("box", "marker_turn_deg", 0)))
    near = first_move(t, pose) - time_at(5 * MOVED, speed, accel)

    # Zero force, then the start pose: twice, the second time with the exact start.
    still = log.t < log.t[0] + float(s.get("force", "still_seconds", 1.5))
    if t_force[still][-1] > near - 0.3:
        raise Unusable("the push began before the force's zero was measured: stand still longer first")
    zero = log.counts[still].mean()
    force = newtons(log.counts, zero)
    halves = np.array_split(force[still], 2)
    if abs(halves[0].mean() - halves[1].mean()) > ZERO_DRIFT:
        raise Unusable("the force was not steady while the rod should have touched nothing")
    if t_force[0] > near - REST or t_force[-1] < near + g.RECORD_SECONDS + 0.05:
        raise Unusable("the force log does not cover the whole push")
    if t_all[0] > near - 0.3 or t_all[-1] < near + g.RECORD_SECONDS + 0.05:
        raise Unusable("the video does not cover the whole push")
    if t[0] > near - 0.3 or t[-1] < near + g.RECORD_SECONDS + 0.05:
        raise Unusable("the box's marker was not in sight for the whole push: did it leave the picture?")

    if np.median(force[(t_force > near + 0.1) & (t_force < near + g.TRAVEL / speed)]) < -MIN_FORCE / 2:
        raise Unusable("the force is negative while pushing: the cell's sign is turned round")

    for _ in range(2):
        rest = (t > near - REST) & (t < near - 0.03)
        if rest.sum() < MIN_REST_FRAMES:
            raise Unusable("too few frames with the marker at rest just before the push")
        began = pose[rest].mean(0)
        if np.hypot(*(pose[rest, :2].std(0))) > STILL_BOX:
            raise Unusable("the box was not at rest before the push")
        starts = _starts(film, fit, machine, s, t, pose, began, t_force, force, speed, accel, line, stiffness, near)
        if not starts:
            raise Unusable("the carriage's start could not be found, from the force or the pictures")
        near = next(iter(starts.values()))
    out.start, out.starts = near, starts
    if s.raw["camera"].get("carriage_marker") is not None and "carriage" not in starts:
        out.notes.append("the carriage's marker was not seen well enough to give the start")
    if np.ptp(list(starts.values())) > START_SPREAD:
        out.notes.append("the ways of finding the start disagree: " + ", ".join(
            f"{k} {1000 * (v - near):+.1f} ms" for k, v in starts.items()) + "; is the stiffness right, & did the rod touch?")
    _check_speed(film, fit, machine, s, t, pose, began, force, t_force, near, speed, accel, line, stiffness)

    _check_touch(out, t_force, force, speed, accel, stiffness)

    # Frames
    offset, yaw = line - began[1], began[2]
    try:
        g.touching_x(size, offset, yaw)
    except ValueError:
        raise Unusable("the rod's line misses the box as measured: wrong calibration or settings?") from None
    grid = near + g.frame_times()
    seen = np.flatnonzero((t > near - 0.1) & (t < grid[-1] + 0.1))
    window = t[max(seen[0] - 1, 0):seen[-1] + 2]
    if np.diff(window).max() > MAX_GAP:
        raise Unusable(f"no picture of the marker for {1000 * np.diff(window).max():.0f} ms during the push")
    lost = int(((t_all > near) & (t_all < grid[-1]) & ~found).sum())
    if lost:
        out.notes.append(f"{lost} frames without a (well-shaped) marker during the push, bridged from their neighbors")
    dropped = int(np.rint(np.diff(fit.mid) / np.median(np.diff(fit.mid)) - 1).sum())
    if dropped:
        out.notes.append(f"{dropped} frames dropped by the camera in the whole video")
    frames = np.full((g.N_FRAMES, g.N_CHANNELS), np.nan)
    for j in range(3):
        frames[:, j] = np.interp(grid, t, pose[:, j]) - (began[j] if j < 2 else 0.0)
    per_frame, fewest = force_frames(t_force, force, near)
    if fewest < MIN_READINGS:
        raise Unusable(f"only {fewest} force readings in one frame of the push")
    for rate in RATES:
        frames[:, g.FORCE[rate]] = per_frame[rate]
    if np.nanmax(np.abs(per_frame[320])) > 1.2 * newtons.heaviest:
        out.notes.append(f"the force reached {np.nanmax(per_frame[320]):.1f} N, but the cell was only calibrated to {newtons.heaviest:.1f}")
    out.frames, out.offset, out.yaw = frames, float(offset), float(yaw)


def _check_touch(out, t_force, force, speed, accel, stiffness):
    """Did the push start touching? Fills in `touch` & `gap`."""
    out.touch = float(force[(t_force > out.start - 0.4) & (t_force < out.start - 0.08)].mean())
    rise = force_rise(t_force, force, speed, out.start)
    if "carriage" in out.starts and rise is not None:
        out.gap = start_gap(rise, out.start, speed, accel, stiffness)
        if out.gap > GAP_REFUSED:
            raise Unusable(f"the carriage went about {1000 * out.gap:.2f} mm before the force rose: the rod did not "
                           "start touching the box (or the stiffness in the settings is wrong)")
        if out.gap > GAP_NOTED:
            out.notes.append(f"the rod may have started {1000 * out.gap:.2f} mm short of the box")
    if out.touch < TOUCHING:
        said = f"only {out.touch:.2f} N on the rod just before the push, so it may not have been touching the box"
        if math.isnan(out.gap):
            raise Unusable(said + "; without a carriage marker the gap cannot be measured")
        out.notes.append(said)


def _carriage_track(film, fit, machine, s):
    """(times, forward places) of the carriage's marker, or None without one."""
    marker = s.raw.get("camera", {}).get("carriage_marker")
    if marker is None:
        return None
    track = film.tracks[int(marker)]
    ok = track.found
    if ok.sum() < 20:
        return None
    return when(fit, track), to_push_frame(track.pose[ok], machine, s.axis)[:, 0]


def _rod(t, pose, began, force, t_force, near, speed, line, size, stiffness):
    """(times, places) of the carriage worked out from the box, while it is surely pushed."""
    moving = (t > near + 0.03) & (t < near + g.TRAVEL / speed)
    pressed = np.interp(t, t_force, np.convolve(force, np.full(9, 1 / 9), mode="same"))
    try:
        start_x = began[0] + g.touching_x(size, line - began[1], began[2])
    except ValueError:
        return np.zeros(0), np.zeros(0)
    use = np.flatnonzero(moving & (pressed > MIN_FORCE))
    x = rod_from_box(pose[use], size, line, start_x) + pressed[use] / stiffness
    return t[use][np.isfinite(x)], x[np.isfinite(x)]


def _starts(film, fit, machine, s, t, pose, began, t_force, force, speed, accel, line, stiffness, near):
    out = {}
    carriage = _carriage_track(film, fit, machine, s)
    if carriage:
        tc, xc = carriage
        rest = (tc > near - REST) & (tc < near - 0.03)
        use = (tc > near - 0.1) & (tc < near + g.RECORD_SECONDS)
        if rest.sum() >= MIN_REST_FRAMES and use.sum() >= 10:
            out["carriage"] = fit_path(tc[use], xc[use] - xc[rest].mean(), speed, accel, near)
    rise = force_rise(t_force, force, speed, near)
    if rise is not None:
        out["force"] = start_from_force(rise, speed, accel, stiffness)
    tr, xr = _rod(t, pose, began, force, t_force, near, speed, line, s.size, stiffness)
    if len(tr) >= 5:
        out["box"] = fit_path(tr, xr, speed, accel, near)
    return out


def _check_speed(film, fit, machine, s, t, pose, began, force, t_force, near, speed, accel, line, stiffness):
    """Did the carriage go as fast as it was told?"""
    t_seen, x = (_carriage_track(film, fit, machine, s)
                 or _rod(t, pose, began, force, t_force, near, speed, line, s.size, stiffness))
    ramp = speed / accel
    cruise = (t_seen > near + ramp + 0.03) & (t_seen < min(near + g.TRAVEL / speed, near + g.RECORD_SECONDS))
    if cruise.sum() < 6 or np.ptp(x[cruise]) < 0.03:
        return   # too short to tell
    seen = np.polyfit(t_seen[cruise], x[cruise], 1)[0]
    if abs(seen / speed - 1) > SPEED_ERROR:
        raise Unusable(f"the carriage went {seen:.3f} m/s, not {speed:.3f}: skipped steps, a wrong setting or the wrong push")


# ---- a folder ----------------------------------------------------------------------------------

def markers_of(s):
    out = [video.Marker(int(s.get("box", "marker")), s.get("box", "marker_mm") / 1000, float(s.size[2]))]
    if s.raw["camera"].get("carriage_marker") is not None:
        out.append(video.Marker(int(s.get("camera", "carriage_marker")), s.get("camera", "carriage_marker_mm") / 1000,
                                s.get("camera", "carriage_marker_height_mm") / 1000))
    return out


def assemble_folder(s, newtons):
    """[Push] for the pushes of a settings file, in order."""
    camera, machine = video.load_calibration(s.path(s.get("camera", "calibration")))

    def one(i, row):
        try:
            film = video.read(s.path(row["video"]), camera, markers_of(s), s.get("camera", "lights"))
            log = force_log.load(s.path(row["force"]))
        except (OSError, ValueError, RuntimeError) as e:
            return Push(problem=f"could not be read: {e}")
        return assemble(film, log, newtons, camera.size, machine, s, i)
    rows = s.raw.get("pushes", [])
    with ThreadPoolExecutor(THREADS) as pool:   # OpenCV works outside Python's lock
        return list(pool.map(one, range(len(rows)), rows))


def measured_pushes(s, pushes):
    """The usable ones: (gantry.Pushes as measured, frames [k, 40, 6])."""
    use = [i for i, p in enumerate(pushes) if not p.problem]
    planned = s.pushes
    return (g.Pushes(planned.speed[use], np.array([pushes[i].offset for i in use]),
                     np.array([pushes[i].yaw for i in use]), planned.accel),
            np.array([pushes[i].frames for i in use]).reshape(-1, g.N_FRAMES, g.N_CHANNELS))


def shake_delay(s, newtons):
    """The force clock's delay, s, from the shake recordings; & the same leaving out each speed,
    which shows how far to trust it."""
    camera, machine = video.load_calibration(s.path(s.get("camera", "calibration")))
    marker = video.Marker(int(s.get("shake", "marker")), s.get("shake", "marker_mm") / 1000,
                          s.get("shake", "marker_height_mm") / 1000)
    runs = []
    for row in s.raw.get("shakes", []):
        film = video.read(s.path(row["video"]), camera, [marker], s.get("camera", "lights"))
        log = force_log.load(s.path(row["force"]))
        fit = light_fit(film, log, camera.size)
        track = film.tracks[marker.id]
        ok = track.found
        if ok.mean() < 0.8:
            raise Unusable(f"{row['video']}: the marker was found in only {ok.sum()} of {len(ok)} frames")
        place = to_push_frame(track.pose[ok], machine, s.axis)[:, 0]
        runs.append((float(row["hz"]), when(fit, track), place, log.t, newtons(log.counts)))
    if len(runs) < 2:
        raise Unusable("at least two [[shakes]] at different speeds are needed")
    parts = [clock_sync.shake_delay(runs[:i] + runs[i + 1:]) for i in range(len(runs))] if len(runs) > 2 else []
    return clock_sync.shake_delay(runs), parts
