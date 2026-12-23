"""Force logger & sync lights for the Pico 2 W. Copy this & nau7802.py to the Pico.

Send "s" over USB to start & "x" to stop (`rig/force_log.py` does). While running it prints

    F,<time us>,<raw count>,<lag us>   one reading: when it was ready, & how much later it was read
    L,<time us>,<0 or 1>               the lights switched
    I,<text>  E,<text>                 information, error

All times are the Pico's ticks_us, which wraps every 2^30 us (about 18 minutes).
"""

import random
import select
import sys
import time

from machine import I2C, Pin

from nau7802 import NAU7802

SDA, SCL = 4, 5      # I2C 0
DRDY = 6             # the amplifier's data-ready pin; None if the board does not bring it out
LEDS = 15            # both lights, each with its own resistor. Not the on-board LED: that one
                     # hangs off the wireless chip, so it switches late
BLINK_MS = (70, 170)  # random, so the pattern never repeats; over 2 frames at 30 a second

STUCK_US = 20000

ready_at = 0
n_ready = 0


def on_ready(pin):
    # A hard interrupt: it must not allocate, so only small integers.
    global ready_at, n_ready
    ready_at = time.ticks_us()
    n_ready = (n_ready + 1) & 0xFFFF


def log(adc, leds, commands):
    out = sys.stdout.write
    ticks, diff = time.ticks_us, time.ticks_diff
    seen = n_ready
    adc.read()  # clears a waiting reading, so that the next one raises the pin
    last = ticks()
    state = 0
    next_blink = time.ticks_ms()
    while True:
        if DRDY is None:
            fresh = adc.ready()
            stamp = ticks()
        else:
            count = n_ready
            fresh = count != seen
            stamp = ready_at
            seen = count
            if not fresh and diff(ticks(), last) > STUCK_US:
                adc.read()  # the pin was left high, so it cannot rise again; the host sees a gap
                last = ticks()
        if fresh:
            last = stamp
            lag = diff(ticks(), stamp)
            out("F,%d,%d,%d\n" % (stamp, adc.read(), lag))
        if diff(time.ticks_ms(), next_blink) >= 0:
            state ^= 1
            leds.value(state)
            t = ticks()
            out("L,%d,%d\n" % (t, state))
            next_blink = time.ticks_add(time.ticks_ms(), random.randint(*BLINK_MS))
        if commands.poll(0) and sys.stdin.read(1) == "x":
            leds.value(0)
            return


def main():
    leds = Pin(LEDS, Pin.OUT, value=0)
    commands = select.poll()
    commands.register(sys.stdin, select.POLLIN)
    adc = NAU7802(I2C(0, sda=Pin(SDA), scl=Pin(SCL), freq=400_000))
    if DRDY is not None:
        Pin(DRDY, Pin.IN).irq(on_ready, Pin.IRQ_RISING, hard=True)
    while True:
        if sys.stdin.read(1) != "s":
            continue
        try:
            adc.start()
            print("I,NAU7802 gain 128 rate 320 drdy", DRDY)
            log(adc, leds, commands)
            print("I,stopped")
        except OSError as error:
            print("E,%s" % error)


if __name__ == "__main__":
    main()
