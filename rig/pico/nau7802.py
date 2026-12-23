"""NAU7802 load cell amplifier at 320 readings a second (MicroPython; no Pico-only imports,
so `tests/test_rig.py` runs it against a fake chip).

Registers are from Nuvoton's data sheet, revision 1.7, sections 8.6 to 8.8 & 11.
"""

import time

ADDRESS = 0x2A
PU_CTRL, CTRL1, CTRL2, ADC_OUT, ADC, REVISION = 0x00, 0x01, 0x02, 0x12, 0x15, 0x1F
READY = 0x20            # PU_CTRL: a conversion is waiting
CALIBRATING = 0x04      # CTRL2: reads 1 until calibration is done
CALIBRATION_ERROR = 0x08
RATE_320 = 0x70
FLUSH = 6               # conversions to throw away after a reset or a change of rate


class NAU7802:
    def __init__(self, i2c):
        self.i2c = i2c
        self._buf = bytearray(3)

    def _get(self, reg):
        return self.i2c.readfrom_mem(ADDRESS, reg, 1)[0]

    def _set(self, reg, value):
        self.i2c.writeto_mem(ADDRESS, reg, bytes([value]))

    def _wait(self, reg, mask, value, what, ms=1000):
        for _ in range(ms):
            if self._get(reg) & mask == value:
                return
            time.sleep_ms(1)
        raise OSError("NAU7802: " + what)

    def start(self):
        self._set(PU_CTRL, 0x01)             # reset
        time.sleep_ms(10)
        self._set(PU_CTRL, 0x02)             # digital part on
        self._wait(PU_CTRL, 0x08, 0x08, "did not power up")
        if self._get(REVISION) & 0x0F != 0x0F:
            raise OSError("NAU7802: unexpected chip revision")
        self._set(CTRL1, (0b101 << 3) | 0b111)   # 3.0 V for the load cell, gain 128, DRDY high = ready
        self._set(PU_CTRL, 0x86)             # analog part on, fed by the chip's own regulator
        time.sleep_ms(600)
        self._set(ADC, self._get(ADC) | 0x30)    # chopper clock off, as Adafruit's driver does
        self._set(CTRL2, RATE_320)
        self._set(PU_CTRL, 0x96)             # start converting
        self._set(CTRL2, RATE_320 | CALIBRATING)  # the chip's own offset; needed after a change of rate
        self._wait(CTRL2, CALIBRATING, 0, "calibration did not finish")
        if self._get(CTRL2) & CALIBRATION_ERROR:
            raise OSError("NAU7802: calibration failed")
        for _ in range(FLUSH):
            self._wait(PU_CTRL, READY, READY, "no readings")
            self.read()

    def ready(self):
        return self._get(PU_CTRL) & READY != 0

    def read(self):
        """The latest conversion, a signed 24-bit count."""
        self.i2c.readfrom_mem_into(ADDRESS, ADC_OUT, self._buf)
        b = self._buf
        value = (b[0] << 16) | (b[1] << 8) | b[2]
        return value - 0x1000000 if value & 0x800000 else value
