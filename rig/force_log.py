"""Record the Pico's force readings & light switches to a file, & read them back.

    uv run --with pyserial python -m rig.force_log COM5 data/rig/push01.csv --seconds 20

The file holds the Pico's own lines (`rig/pico/main.py`), untouched. `load` checks them.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WRAP = 1 << 30         # us, where the Pico's ticks_us starts again
MAX_LAG = 2500         # us; read later than this, a count may be the next conversion's


@dataclass(frozen=True)
class Log:
    """Times in s on the Pico's clock, from its first line."""
    t: np.ndarray           # [n] when each force reading was ready
    counts: np.ndarray      # [n] raw
    led_t: np.ndarray       # [m] when the lights switched
    led_on: np.ndarray      # [m] to on (True) or off
    late: int               # readings dropped because they were read too late
    missing: int            # readings that never arrived, from the gaps
    bad_lines: int

    @property
    def rate(self):
        """Readings a second, from the usual gap; the chip's own clock is only good to 3%."""
        return 1 / np.median(np.diff(self.t))


def _seconds(ticks, first):
    """Unwrap. Lines may be slightly out of order, so steps back of under half a wrap stay steps back."""
    ticks = np.asarray(ticks, dtype=np.int64)
    if len(ticks) == 0:
        return np.zeros(0)
    step = (np.diff(ticks, prepend=first) + WRAP // 2) % WRAP - WRAP // 2
    return np.cumsum(step) * 1e-6


def parse(lines):
    force, led, bad, first = [], [], 0, None
    for line in lines:
        line = line.strip()
        if line.startswith("E,"):
            raise RuntimeError(f"the Pico reported: {line[2:]}")
        if not line or line.startswith("I,"):
            continue
        kind, *rest = line.split(",")
        try:
            row = [int(v) for v in rest]
        except ValueError:
            row = []
        if (kind, len(row)) not in (("F", 3), ("L", 2)):
            bad += 1  # usually the half line where recording began
            continue
        first = row[0] if first is None else first
        (force if kind == "F" else led).append(row)
    if len(force) < 2:
        raise ValueError("no force readings in the log")
    force = np.array(force, dtype=np.int64)
    led = np.array(led, dtype=np.int64).reshape(-1, 2)
    t = _seconds(force[:, 0], first)
    gaps = np.diff(t)
    missing = int(np.sum(np.maximum(np.rint(gaps / np.median(gaps)) - 1, 0)))
    keep = force[:, 2] <= MAX_LAG
    return Log(t[keep], force[keep, 1], _seconds(led[:, 0], first), led[:, 1] == 1,
               int((~keep).sum()), missing, bad)


def load(path):
    return parse(Path(path).read_text(encoding="ascii", errors="replace").splitlines())


def record(port, path, seconds):
    try:
        import serial
    except ImportError:
        raise SystemExit("needs pyserial: uv run --with pyserial python -m rig.force_log ...") from None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with serial.Serial(port, 115200, timeout=0.2) as pico, open(path, "xb") as out:
        pico.write(b"x")  # stop a run left going
        time.sleep(0.3)
        pico.reset_input_buffer()
        pico.write(b"s")
        end = None
        give_up = time.monotonic() + 5
        while end is None or time.monotonic() < end:
            data = pico.read(max(1, pico.in_waiting))
            out.write(data)
            if data and end is None:
                end = time.monotonic() + seconds
            if end is None and time.monotonic() > give_up:
                break
        pico.write(b"x")
    if end is None:
        path.unlink()  # empty, made above
        raise SystemExit(f"nothing from the Pico on {port}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("port")
    p.add_argument("path", help="a new file; an existing one is never overwritten")
    p.add_argument("--seconds", type=float, default=20)
    a = p.parse_args()
    record(a.port, a.path, a.seconds)
    log = load(a.path)
    print(f"{len(log.t)} readings over {log.t[-1] - log.t[0]:.1f} s, {log.rate:.1f} a second; "
          f"{log.missing} missing, {log.late} dropped as late, {log.bad_lines} unreadable lines")
    print(f"counts: mean {log.counts.mean():.0f}, spread {log.counts.std():.0f}; "
          f"{len(log.led_t)} light switches")


if __name__ == "__main__":
    main()
