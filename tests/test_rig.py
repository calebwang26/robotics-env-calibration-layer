"""The rig's force logger & clock alignment. The chip & the Pico are faked; nothing here is a result."""

import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from rig import clock_sync as c
from rig import force_log as f

PICO = Path(f.__file__).parent / "pico"


def pico_module(name):
    spec = importlib.util.spec_from_file_location(name, PICO / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Chip:
    """Registers only: calibration takes 3 looks, every conversion is ready at once."""

    def __init__(self, count=0, error=False):
        self.reg = {0x00: 0, 0x01: 0, 0x02: 0, 0x15: 0, 0x1F: 0x0F}
        self.count, self.error, self.busy, self.reads = count, error, 0, 0

    def writeto_mem(self, address, reg, data):
        assert address == 0x2A
        self.reg[reg] = data[0]
        if reg == 0x00 and data[0] & 0x02:
            self.reg[0x00] |= 0x08 | (0x20 if data[0] & 0x10 else 0)
        if reg == 0x02 and data[0] & 0x04:
            self.busy = 3

    def readfrom_mem(self, address, reg, n):
        if reg == 0x02 and self.busy:
            self.busy -= 1
            if not self.busy:
                self.reg[0x02] = self.reg[0x02] & ~0x04 | (0x08 if self.error else 0)
        return bytes([self.reg[reg]])

    def readfrom_mem_into(self, address, reg, buf):
        assert reg == 0x12
        self.reads += 1
        buf[:] = (self.count & 0xFFFFFF).to_bytes(3, "big")


@pytest.fixture
def pico_time(monkeypatch):
    now = [0]

    def ticks_us():
        now[0] += 50
        return now[0] % f.WRAP

    half = f.WRAP // 2
    for name, value in dict(sleep_ms=lambda ms: None, ticks_us=ticks_us, ticks_ms=lambda: now[0] // 1000,
                            ticks_add=lambda a, b: a + b,
                            ticks_diff=lambda a, b: (a - b + half) % f.WRAP - half).items():
        monkeypatch.setattr(time, name, value, raising=False)
    return now


@pytest.mark.parametrize("count", [0, 1, 0x7FFFFF, -1, -0x800000])
def test_amplifier_starts_at_320_and_reads_signed_counts(pico_time, count):
    chip = Chip(count)
    adc = pico_module("nau7802").NAU7802(chip)
    adc.start()
    assert chip.reg[0x01] == 0b00_101_111          # 3.0 V, gain 128
    assert chip.reg[0x02] == 0x70                  # 320 a second, calibration over
    assert chip.busy == 0 and chip.reads == 6
    assert adc.ready() and adc.read() == count


def test_failed_calibration_is_an_error(pico_time):
    with pytest.raises(OSError, match="calibration failed"):
        pico_module("nau7802").NAU7802(Chip(error=True)).start()


@pytest.mark.parametrize("pin_stuck", [False, True])
def test_pico_loop_output_is_what_the_host_reads(pico_time, monkeypatch, pin_stuck):
    monkeypatch.setitem(sys.modules, "machine", types.SimpleNamespace(I2C=None, Pin=None))
    monkeypatch.setitem(sys.modules, "nau7802", pico_module("nau7802"))
    main = pico_module("main")
    pico_time[0] = f.WRAP - 300_000                # the clock wraps during the run
    lines, high = [], [pin_stuck]
    next_ready = [pico_time[0] + 3125]

    class Adc:
        def read(self):
            high[0] = False
            return 1234

    class Commands:
        def poll(self, _):
            if pico_time[0] >= next_ready[0]:      # a conversion: the pin rises only from low
                next_ready[0] += 3125
                if not high[0]:
                    high[0] = True
                    main.on_ready(None)
            return pico_time[0] > f.WRAP + 700_000

    if pin_stuck:                                  # a conversion lands unseen after the first read
        first = Adc.read
        Adc.read = lambda self: (setattr(Adc, "read", first), 0)[1]
    monkeypatch.setattr(main.sys, "stdout", types.SimpleNamespace(write=lines.append))
    monkeypatch.setattr(main.sys, "stdin", types.SimpleNamespace(read=lambda n: "x"))
    main.log(Adc(), types.SimpleNamespace(value=lambda v: None), Commands())
    monkeypatch.undo()

    log = f.parse(lines)
    assert log.rate == pytest.approx(320, rel=0.03)
    assert len(log.t) > 300 and log.missing == log.late == log.bad_lines == 0
    assert (np.diff(log.t) > 0).all() and log.t[-1] == pytest.approx(1.0, abs=0.03)
    assert 5 <= len(log.led_t) <= 15 and log.led_on[0] and (np.diff(log.led_on.astype(int)) != 0).all()
    assert (np.diff(log.led_t) >= 0.068).all()


def test_log_counts_gaps_late_and_broken_lines():
    lines = ["25,7,1", "I,NAU7802"] + [f"F,{i * 3125},{i},100" for i in range(20) if i not in (5, 6)]
    lines += [f"F,{20 * 3125},20,3000", "L,1000,1", "L,9000,0", "F,12"]
    log = f.parse(lines)
    assert (log.missing, log.late, log.bad_lines) == (2, 1, 2)
    assert len(log.t) == 18 and log.led_on.tolist() == [True, False]
    assert np.allclose(log.led_t, [0.001, 0.009])
    with pytest.raises(RuntimeError, match="calibration failed"):
        f.parse(["E,NAU7802: calibration failed"])
    with pytest.raises(ValueError):
        f.parse(["I,hello"])


def test_an_old_recording_is_never_overwritten(tmp_path, monkeypatch):
    class Port:
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=lambda *a, **k: Port()))
    old = tmp_path / "a.csv"
    old.write_text("keep")
    with pytest.raises(FileExistsError):
        f.record("COM0", old, 1)
    assert old.read_text() == "keep"


@pytest.mark.parametrize("seed", range(4))
def test_frames_are_counted_through_drops_and_late_stamps(seed):
    rng = np.random.default_rng(seed)
    rig = c.draw_rig(rng)
    frames = c.film(rig, 60, rng)
    n, period = c.frame_numbers(frames.stamps)
    true = np.rint((frames.true_mid - frames.true_mid[0]) / rig.period)
    assert np.mean(n == true) > 0.995 and period == pytest.approx(rig.period, rel=1e-4)


@pytest.mark.parametrize("seed", range(3))
def test_two_lights_give_the_time_of_every_row(seed):
    rng = np.random.default_rng(seed)
    rig = c.draw_rig(rng)
    frames, edges, on, bright = c.lights_run(rig, 10, rng)
    fit = c.fit_lights(frames.stamps, bright, edges, on)
    assert fit.ok
    for row in (0.0, 0.5, 1.0):
        assert np.median(np.abs(fit.at(row) - frames.true_mid - rig.readout * row)) < 5e-4


def test_lights_that_do_not_match_are_refused():
    rng = np.random.default_rng(0)
    rig = c.draw_rig(rng)
    frames, _, _, bright = c.lights_run(rig, 10, rng)
    assert not c.fit_lights(frames.stamps, bright, *c.blink_times(13, rng)).ok


@pytest.mark.parametrize("delay", [0.0, 0.004, 0.009])
def test_shaking_finds_the_filter_delay_despite_rubbing(delay):
    rng = np.random.default_rng(1)
    rig = c.Rig(1 / 30, 0.01, 0.02, 2.0, delay, 325.0, 0.5, drag=0.01, vibration=0.3)
    runs = []
    for hz in c.SHAKES:
        frames = c.film(rig, 20, rng)
        runs.append((hz, frames.true_mid + rig.readout * rig.row, *c.shake(rig, frames, hz, 20, rng)))
    assert c.shake_delay(runs) == pytest.approx(delay, abs=5e-4)
