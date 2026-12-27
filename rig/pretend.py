"""Pretend recordings of the rig: videos, force logs & calibration pictures, for trying the whole
chain before any part exists (tracker item A24). SIMULATED: its pictures are cleaner than real
ones, & a chain that reads these may still fail on the real thing.

    uv run python -m rig.pretend data/rig/pretend        # a folder like a real one, & truth.json
    uv run python -m rig.answers data/rig/pretend

The pushes come from `payoff/gantry.py`. What is drawn: markers moving under a tilted camera with
a bent lens, each picture row at its own time (rolling shutter) & smeared over the exposure;
two blinking lights; noise; MJPG compression; dropped frames & late time stamps; a force log on
its own clock with the amplifier's delay, noise & (if asked for) motor vibration. Not drawn: the
carriage in the way of the camera, glare, shadows, focus blur, uneven light, a table that is not flat.
"""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from payoff import a22_editor as ae
from payoff import gantry as g
from payoff.editor import to_params
from rig import clock_sync, newtons, settings as st, video

FPS = 30.0
THREADS = 4
SQUARE = 0.030
STILL, CREPT, START, TAIL = 1.6, 2.2, 3.3, 0.9   # s: free, touching, push begins, after the push
PRELOAD = 0.05     # N, what the creep leaves
WEIGHTS = (0, 100, 200, 500, 1000, 0)   # g


@dataclass(frozen=True)
class Faults:
    readout: float = 0.018       # s
    exposure: float = 0.008      # s
    gain: float = 2.0            # how far the lights overexpose
    filter_delay: float = 0.006  # s
    rate: float = 323.0          # force readings a second
    counts: float = 91_000.0     # a newton
    zero: float = 41_500.0       # counts
    noise: float = ae.FORCE_NOISE   # N a reading
    vibration: float = 0.0       # N, as rig.clock_sync's motors
    dropped: float = 0.005       # share of frames
    pixel_noise: float = 2.0     # of 255


@dataclass(frozen=True)
class World:
    """The camera, where it stands, & how the table's frame lies in the machine's."""
    camera: video.Camera
    machine: video.Machine
    faults: Faults
    rays: np.ndarray = field(repr=False)    # [h, w, 2] each pixel's direction, x/z & y/z


def look_at(eye, target, turn=0.0):
    """(rotation, shift) table to camera, for a camera at `eye` looking at `target`."""
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, [math.sin(turn), math.cos(turn), 0.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ np.asarray(eye, dtype=float)


def make_world(size=(1280, 720), faults=Faults()):
    f = 1.21 * size[0]
    matrix = np.array([[f, 0, size[0] / 2 + 8], [0, f, size[1] / 2 - 5], [0, 0, 1.0]])
    distortion = np.array([-0.12, 0.05, 0.0005, -0.0003, 0.0])
    machine = video.Machine(math.radians(1.5), np.array([0.030, 0.045]))
    middle = _to_table(np.array([[0.170, 0.150]]), machine)[0]
    R, t = look_at([middle[0] + 0.02, middle[1] - 0.05, 0.65], [*middle, 0.0], math.radians(-2))
    camera = video.Camera(matrix, distortion, R, t, tuple(size))
    v, u = np.mgrid[:size[1], :size[0]].astype(float)
    rays = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), matrix, distortion).reshape(size[1], size[0], 2)
    return World(camera, machine, faults, rays)


def _to_table(xy, machine):
    c, s = math.cos(machine.angle), math.sin(machine.angle)
    return (np.asarray(xy) - machine.shift) @ np.array([[c, -s], [s, c]])


# ---- drawing -----------------------------------------------------------------------------

def _draw(image, world, camera, texture, span, height, place, box=None, fine=3, shots=1):
    """Paint a flat picture lying `height` above the table onto `image` (float). `span` (w, h) is
    its size in m; place(rows, shot) gives its center & angle at each picture row, [n, 3].
    fine: rays a pixel, each way; at 1 the texture should be smooth already."""
    x0, y0, x1, y1 = box or (0, 0, image.shape[1], image.shape[0])
    eye = -camera.shift @ camera.rotation
    R = camera.rotation
    rays = world.rays[y0:y1, x0:x1]
    texture = texture.astype(np.float32)
    solid = np.ones_like(texture)
    way = cv2.INTER_LINEAR if fine == 1 else cv2.INTER_NEAREST
    th, tw = texture.shape
    total, cover = np.zeros(rays.shape[:2], np.float32), np.zeros(rays.shape[:2], np.float32)

    def table(r):
        k = (height - eye[2]) / (r[..., 0] * R[0, 2] + r[..., 1] * R[1, 2] + R[2, 2])
        return [eye[j] + k * (r[..., 0] * R[0, j] + r[..., 1] * R[1, j] + R[2, j]) for j in (0, 1)]
    X, Y = table(rays)
    # Within a pixel the table is flat enough to step along straight lines.
    if fine > 1:
        (Xv, Xu), (Yv, Yu) = np.gradient(X), np.gradient(Y)
    steps = (np.arange(fine) + 0.5) / fine - 0.5
    for shot in range(shots):
        p = place(np.arange(y0, y1), shot)[:, None]
        c, s = np.cos(p[..., 2]), np.sin(p[..., 2])
        for a in steps:
            for b in steps:
                x, y = X - p[..., 0], Y - p[..., 1]
                if fine > 1:
                    x, y = x + a * Xu + b * Xv, y + a * Yu + b * Yv
                column = (((c * x + s * y) / span[0] + 0.5) * tw - 0.5).astype(np.float32)
                row = ((0.5 - (c * y - s * x) / span[1]) * th - 0.5).astype(np.float32)
                total += cv2.remap(texture, column, row, way, borderValue=0)
                cover += cv2.remap(solid, column, row, way, borderValue=0)
    n = shots * fine ** 2
    here = image[y0:y1, x0:x1]
    here[:] = here * (1 - cover / n) + total / n


def marker_picture(number):
    black = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(video.DICTIONARY), number, 60)
    return 25 + 200 * (np.pad(black, 12, constant_values=255) / 255.0)   # with its white edge, 1.4 times as wide


def _photo(image, rng, noise):
    return np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)


def calibration_pictures(world, rng, views=12):
    """(views of the sheet, the sheet on the table) as gray pictures."""
    texture = 25 + 200 * (video.sheet(SQUARE).generateImage((900, 600)) / 255.0)
    texture = cv2.GaussianBlur(texture, (0, 0), 0.8)
    span = np.array(video.SQUARES) * SQUARE
    w, h = world.camera.size

    def shoot(camera):
        image = np.full((h, w), 110.0)
        _draw(image, world, camera, texture, span, 0.0,
              lambda rows, _: np.tile([*span / 2, 0.0], (len(rows), 1)), fine=1)
        return _photo(image, rng, world.faults.pixel_noise)
    out = []
    for i in range(views):
        around, lean = 2 * math.pi * i / views, rng.uniform(0.15, 0.35)
        aim = span / 2 + rng.uniform(-0.07, 0.07, 2)
        eye = [aim[0] + lean * math.cos(around), aim[1] + lean * math.sin(around), rng.uniform(0.35, 0.5)]
        R, t = look_at(eye, [*aim, 0.0], rng.uniform(-0.3, 0.3))
        out.append(shoot(video.Camera(world.camera.matrix, world.camera.distortion, R, t, (w, h))))
    return out, shoot(world.camera)


def lights_of(size):
    # At the side: a box pushed along either axis would cover lights at the middle of the picture.
    return [[0.06 * size[0], 0.055 * size[1], 0.009 * size[1]], [0.06 * size[0], 0.945 * size[1], 0.009 * size[1]]]


def film(path, world, things, edges, on, seconds, rng, hide=()):
    """Write a video & its time stamps. things: [(marker number, side, height, pose(t) -> [n, 3] on
    the table)]; times are the Pico's. Frames listed in `hide` have their markers covered.
    Returns the middle of the exposure at the top row, for each frame kept."""
    f, (w, h) = world.faults, world.camera.size
    period = (1 + rng.uniform(-1e-3, 1e-3)) / FPS
    mid = rng.uniform(0.05, 0.15) + period * np.arange(int((seconds - 0.2) / period))
    stamps = rng.uniform(0, 1e3) + mid + 0.02 + rng.exponential(0.001, len(mid))
    keep = rng.random(len(mid)) >= f.dropped
    v, u = np.mgrid[:h, :w]
    lamps = [((u - x) ** 2 + (v - y) ** 2 <= (1.8 * r) ** 2, y / h) for x, y, r in lights_of((w, h))]
    table = 105 + 12 * np.sin(u / 57.0) * np.cos(v / 43.0)
    noises = [rng.normal(0, f.pixel_noise, (h, w)).astype(np.float32) for _ in range(4)]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (w, h), False)
    if not out.isOpened():
        raise OSError(f"cannot write {path}")
    drawn = {}
    shots = 3
    for n in np.flatnonzero(keep):
        image = table.copy()
        for mask, row in lamps:
            lit = min(1.0, f.gain * float(clock_sync.lit_share(mid[n] + f.readout * row, f.exposure, edges, on)))
            image[mask] = 40 + 200 * (1.055 * max(lit, 0.0031) ** (1 / 2.4) - 0.055)
        for number, side, height, pose in () if n in hide else things:
            def place(rows, shot):
                return pose(mid[n] + f.readout * rows / h + f.exposure * ((shot + 0.5) / shots - 0.5))
            ends = place(np.array([0, h]), 1)
            center = ends.mean(0)
            half = 0.7 * side * math.sqrt(2) + 0.002
            px = world.camera.to_pixels([[center[0] + a * half, center[1] + b * half, height] for a in (-1, 1) for b in (-1, 1)])
            x0, y0 = np.maximum(px.min(0) - 3, 0).astype(int)
            x1, y1 = np.minimum(px.max(0) + 4, (w, h)).astype(int)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            key = (number, *ends.ravel(), x0, y0)
            if key not in drawn:
                still = np.ptp(ends, axis=0).max() == 0
                patch = table.copy()
                _draw(patch, world, world.camera, marker_picture(number), (1.4 * side,) * 2, height, place,
                      (x0, y0, x1, y1), shots=1 if still else shots)
                drawn = {k: v for k, v in drawn.items() if k[0] != number}
                drawn[key] = patch[y0:y1, x0:x1].copy()
            image[y0:y1, x0:x1] = drawn[key]
        out.write(np.clip(image + noises[n % 4], 0, 255).astype(np.uint8))
    out.release()
    np.savetxt(video.times_file(path), stamps[keep], fmt="%.6f")
    return mid[keep]


# ---- the force log --------------------------------------------------------------------------

def force_file(path, force, seconds, edges, on, f, rng, first=123_456_789):
    """As the Pico writes it. force(t) in N. The clock of `rig.force_log.load` starts at the first
    line, so `force` & `edges` are times on that clock."""
    t = np.arange(0, seconds, 1 / f.rate)
    value = np.asarray(force(t - f.filter_delay), dtype=float) + rng.normal(0, f.noise, len(t))
    for hz in rng.uniform(40, 400, 3):
        value = value + f.vibration / 3 * np.sin(2 * np.pi * hz * t + rng.uniform(0, 2 * np.pi))
    counts = np.rint(f.zero + f.counts * value).astype(int)
    lines = [(a, f"F,{first + round(1e6 * a)},{c},{int(rng.integers(100, 400))}") for a, c in zip(t, counts)]
    lines += [(a, f"L,{first + round(1e6 * a)},{int(b)}") for a, b in zip(edges, on) if 0 < a < seconds]
    Path(path).write_text("I,NAU7802 gain 128 rate 320 drdy 6\n" + "\n".join(x for _, x in sorted(lines)) + "\n", encoding="ascii")


# ---- whole recordings ----------------------------------------------------------------------------

def on_table(pose, world, axis):
    """Push frame [n, 3] -> table."""
    turn = (math.pi / 2 if axis == "y" else 0.0) - world.machine.angle
    return np.column_stack([_to_table(st.to_machine(pose[:, :2], axis), world.machine), pose[:, 2] + turn])


class Apart(g.Gantry):
    """The gantry with the box `gap` m out of the rod's reach at the start."""

    def __init__(self, size, gap):
        super().__init__(size)
        self.gap = gap

    def _start(self, *row):
        state = super()._start(*row)
        state[1] += self.gap     # after the time comes the box's x
        return state

    def trace(self, *args):
        t, pose, force, ok = super().trace(*args)
        pose[..., 0] -= self.gap
        return t, pose, force, ok


def push_recording(s, i, world, truth, reality, rng, misplaced=(0.0, 0.0, 0.0), hide_s=(), gap=0.0):
    """Push i of the settings into the folder. `misplaced`: how far from the plan the box really
    lies (m, m, rad). `gap`: m the rod starts short of the box, instead of touching. Returns what is true: start, offset, yaw & the noise-free frames."""
    plan, f = s.pushes, world.faults
    offset, yaw = plan.offset[i] - misplaced[1], plan.yaw[i] + misplaced[2]
    one = g.Pushes(plan.speed[[i]], np.array([offset]), np.array([yaw]), plan.accel)
    sim = Apart(s.size, gap)
    try:
        params = to_params(truth, s.size)
        t, pose, force, ok = sim.trace(params, one, reality)
        frames = sim.record(params, one, reality).frames[0]
    finally:
        sim.close()
    if not ok[0]:
        raise ValueError("the pretend box tipped over; choose another push")
    began = START + rng.uniform(0, 0.1)
    seconds = began + g.RECORD_SECONDS + TAIL
    at = s.box_at + misplaced[:2]
    row = s.raw["pushes"][i]
    edges, on = clock_sync.blink_times(seconds + 1, rng)

    def box(times):
        p = np.stack([np.interp(times - began, t, pose[0, :, j]) for j in range(3)], -1)
        c, sn = np.cos(p[:, 2]), np.sin(p[:, 2])
        mx, my = np.array(s.get("box", "marker_at_mm", [0, 0])) / 1000
        p[:, 0] += at[0] + c * mx - sn * my
        p[:, 1] += at[1] + sn * mx + c * my
        p[:, 2] += math.radians(s.get("box", "marker_turn_deg", 0))
        return on_table(p, world, s.axis)
    things = [(int(s.get("box", "marker")), s.get("box", "marker_mm") / 1000, s.size[2], box)]
    if s.raw["camera"].get("carriage_marker") is not None:
        touch = at[0] + g.touching_x(s.size, offset, yaw) - gap

        def rider(times):
            x = touch - 0.040 + g.carriage(times - began, plan.speed[i], plan.accel)[0]
            return on_table(np.column_stack([x, np.full(len(x), s.lines[i]), np.zeros(len(x))]), world, s.axis)
        things.append((int(s.get("camera", "carriage_marker")), s.get("camera", "carriage_marker_mm") / 1000,
                       s.get("camera", "carriage_marker_height_mm") / 1000, rider))
    hide = [round((began + h) * FPS) for h in hide_s]
    film(s.path(row["video"]), world, things, edges, on, seconds, rng, hide)

    steady = np.median(force[0][(t > 0.1) & (t < 0.4)])

    def pushed(times):
        # The creep's leftover force adds to the push's until the box slides.
        f_push = np.interp(times - began, t, force[0], left=0.0)
        left_over = 0.0 if gap > 0 else PRELOAD
        return reality.force_scale * np.where(times < CREPT, 0.0, f_push + left_over * np.clip(1 - f_push / steady, 0, 1)
                                              * (times < began + 0.5))
    force_file(s.path(row["force"]), pushed, seconds, edges, on, f, rng)
    return {"start": began, "offset": offset, "yaw": yaw, "frames": frames}


def shake_recording(s, row, world, rng, seconds=8.0, mass=clock_sync.SHAKE_MASS):
    w = 2 * math.pi * row["hz"]
    size, f = clock_sync.SHAKE_SIZE, world.faults
    edges, on = clock_sync.blink_times(seconds + 1, rng)

    def pose(times):
        x = 0.16 + size * np.sin(w * times)
        return on_table(np.column_stack([x, np.full(len(x), s.box_at[1]), np.zeros(len(x))]), world, s.axis)
    film(s.path(row["video"]), world, [(int(s.get("shake", "marker")), s.get("shake", "marker_mm") / 1000,
                                        s.get("shake", "marker_height_mm") / 1000, pose)], edges, on, seconds, rng)
    force_file(s.path(row["force"]), lambda t: -mass * size * w ** 2 * np.sin(w * t) + 0.005 * np.sign(np.cos(w * t)),
               seconds, edges, on, f, rng)


def calibrations(folder, world, rng):
    """Calibration recordings & what the tools make of them: `camera.json`, `force.json`."""
    folder = Path(folder)
    views, table = calibration_pictures(world, rng)
    camera, _ = video.calibrate_camera(views, table, SQUARE)
    corners = np.array([0, 7, 32, 39])
    xy = video.corner_xy(corners, SQUARE)
    touched = world.machine(xy) + rng.normal(0, 1e-4, (4, 2))    # put there by eye, to 0.1 mm
    (folder / "touches.csv").write_text("# corner, machine X mm, machine Y mm\n" + "".join(
        f"{c}, {1000 * x:.2f}, {1000 * y:.2f}\n" for c, (x, y) in zip(corners, touched)))
    video.save_calibration(folder / "camera.json", camera, video.fit_machine(*video.read_touches(folder / "touches.csv", SQUARE)))
    lines = []
    for i, grams in enumerate(WEIGHTS):
        force_file(folder / f"load{i}.csv", lambda t: np.full(len(t), grams / 1000 * newtons.GRAVITY), 2.0, [], [], world.faults, rng)
        lines.append(f"{grams}, load{i}.csv\n")
    (folder / "loads.csv").write_text("# grams, recording\n" + "".join(lines))
    newtons.save(folder / "force.json", newtons.from_file(folder / "loads.csv")[0])


def settings_text(pushes, size=(100, 100, 50), accel=1.0, stiffness=g.STIFFNESS, pusher_friction=g.TIP_FRICTION,
                  delay_ms=6.0, axis="x", carriage=False, marker_at=(0, 0), marker_turn=0, picture=(1280, 720), shakes=()):
    """A settings file for pushes [(speed, offset mm, yaw degrees)]."""
    rider = "carriage_marker = 3\ncarriage_marker_mm = 30.0\ncarriage_marker_height_mm = 60.0\n" if carriage else ""
    blocks = "".join(f'[[pushes]]\nvideo = "push{i + 1}.avi"\nforce = "push{i + 1}.csv"\nspeed = {v}\noffset_mm = {o}\nyaw_deg = {y}\n'
                     for i, (v, o, y) in enumerate(pushes))
    if shakes:
        blocks += "[shake]\nmarker = 4\nmarker_mm = 30.0\nmarker_height_mm = 40.0\n" + "".join(
            f'[[shakes]]\nvideo = "shake{i + 1}.avi"\nforce = "shake{i + 1}.csv"\nhz = {hz}\n' for i, hz in enumerate(shakes))
    return (f"[box]\nsize_mm = {list(size)}\nmarker = 7\nmarker_mm = 40.0\nmarker_at_mm = {list(marker_at)}\nmarker_turn_deg = {marker_turn}\n"
            f'[rig]\nstiffness = {stiffness}\npusher_friction = {pusher_friction}\nforce_delay_ms = {delay_ms}\naxis = "{axis}"\n'
            f'[camera]\ncalibration = "camera.json"\nlights = {[[float(v) for v in r] for r in lights_of(picture)]}\n{rider}'
            f'[force]\ncalibration = "force.json"\nstill_seconds = 1.5\n'
            f"[push]\naccel = {accel}\nbox_at_mm = {[130, 150] if axis == "x" else [150, 110]}\n{blocks}")


DEMO = ((0.10, 5, 10), (0.15, -20, -8), (0.06, 15, 4), (0.20, 0, -15), (0.12, -10, 12))
DEMO_TRUTH = np.array([0.35, 0.40, 0.05, -0.08])   # friction, mass (kg), center of mass (shares of the sides)


def make_folder(folder, truth=DEMO_TRUTH, seed=0, faults=Faults(), size=(1280, 720), pushes=DEMO, shakes=(), reality=g.SAME, gaps=None, **settings):
    """A whole folder. gaps: m, one per push, that the rod starts short of the box. Returns (settings, [what is true of each push])."""
    folder, rng = Path(folder), np.random.default_rng([24, 7, seed])
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "rig.toml").exists():
        raise FileExistsError(f"{folder} already holds a rig.toml")
    (folder / "rig.toml").write_text(settings_text(pushes, picture=size, shakes=shakes, **settings), encoding="utf-8")
    s, world = st.load(folder), make_world(size, faults)
    calibrations(folder, world, rng)
    streams = rng.spawn(len(pushes) + len(shakes))   # one each, so that the order of drawing does not matter

    def push(i):
        r = streams[i]
        return push_recording(s, i, world, truth, reality, r, (*r.uniform(-0.002, 0.002, 2), r.uniform(-0.03, 0.03)),
                              gap=gaps[i] if gaps else 0.0)
    with ThreadPoolExecutor(THREADS) as pool:
        true = pool.map(push, range(len(pushes)))
        shaken = pool.map(lambda j: shake_recording(s, s.raw["shakes"][j], world, streams[len(pushes) + j]), range(len(shakes)))
        true, _ = list(true), list(shaken)
    return s, true


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--carriage", action="store_true", help="with a marker on the carriage too")
    a = p.parse_args()
    _, true = make_folder(a.folder, seed=a.seed, size=(1920, 1080), carriage=a.carriage, shakes=clock_sync.SHAKES)
    f, m, x, y = DEMO_TRUTH
    Path(a.folder, "truth.json").write_text(json.dumps({
        "friction": f, "mass_kg": m, "com_mm": [100 * x, 100 * y],
        "pushes": [{k: float(v) for k, v in r.items() if k != "frames"} for r in true]}, indent=1))
    print(f"{a.folder}: 5 pushes, 3 shakes, calibrations & truth.json")


if __name__ == "__main__":
    main()
