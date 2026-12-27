"""A folder of recordings -> friction, mass & center of mass (tracker item A24). Tested on
synthetic recordings only (`rig/pretend.py`).

    uv run python -m rig.answers data/rig/box1             # the answers
    uv run python -m rig.answers data/rig/box1 --no-cma    # without the slow search (minutes)
    uv run python -m rig.answers delay data/rig/shakes     # the force clock's delay, from shaking

The folder holds `rig.toml` (`python -m rig.settings` prints an explained example), the videos,
force logs & the two calibration files. The answers come from A22's editors that read force 320 &
80 times a second, from CMA-ES & from the hand formula. The simulator behind the first three is
told the measured stiffness & pusher friction (A23). All start from the same first guess: the
middle of the ranges, or `guess = [friction, mass in kg]` under [box].

A push that cannot be used is named, with the reason, & left out. The editors were trained on 1 to
5 pushes, so fewer still work, less well; below MIN_PUSHES there is no answer.
Exit code: 0 all pushes used, 1 some left out, 2 no answer.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from payoff import a22_editor as ae
from payoff import gantry as g
from payoff.bench_a23 import Believed
from rig import assemble, newtons, settings as st

CKPT = "checkpoints/a22_{}.pt"
EDITORS = {"E320": 320, "E80": 80}
MIN_PUSHES = 3


def first_guess(s):
    guess = ae.MIDDLE.copy()
    if "guess" in s.raw["box"]:
        guess[:2] = s.raw["box"]["guess"]
    return ae.SPACE.clip(guess)


def answer(s, pushes, frames, ckpt=CKPT, cma=True, worlds=ae.CMA_WORLDS, timestep=g.TIMESTEP):
    """{name: (theta, misfit or None)}; theta is friction, mass (kg), center of mass (shares of the
    sides). Misfit: `a22_editor.loss_of` of that answer's simulation against the recording."""
    from editor.model import load_editor
    editors = {}
    for name in EDITORS:   # first, so that a missing file is noticed before any work
        path = Path(ckpt.format(name))
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: trained editors are not in git (--ckpt says where they are)")
        editors[name] = load_editor(path).eval()
    sim = g.Gantry(s.size, timestep)
    told = Believed(sim, g.Reality(pusher_friction=float(s.get("rig", "pusher_friction")),
                                   stiffness=float(s.get("rig", "stiffness"))))
    guess = first_guess(s)
    try:
        out = {name: ae.calibrate(model, EDITORS[name], told, pushes, frames, guess) for name, model in editors.items()}
        if cma:
            out["CMA-ES"] = ae.cma_es(told, pushes, frames, guess, 320, worlds=worlds)
        hand, steady, extra = ae.hand_formula(pushes, frames, 320)
        out["hand formula" if steady and extra else "hand formula (half blind: mass or friction is a guess)"] = hand
        return {name: (theta, ae.loss_of(ae.simulate(told, theta, pushes), frames, 320)) for name, theta in out.items()}
    finally:
        sim.close()


def table(answers, size):
    lines = [f"{'':14}friction   mass, g   center of mass, mm    misfit"]
    for name, (theta, misfit) in answers.items():
        head = name if len(name) <= 13 else f"{name}\n{'':13}"
        lines.append(f"{head:13} {theta[0]:8.3f} {1000 * theta[1]:9.1f}   {1000 * theta[2] * size[0]:+7.1f} {1000 * theta[3] * size[1]:+7.1f} {misfit:13.1f}")
    return "\n".join(lines)


def run(folder, ckpt=CKPT, cma=True, say=print):
    """Everything for one folder. Returns (exit code, pushes, answers or None)."""
    s = st.load(folder)
    cell = newtons.load(s.path(s.get("force", "calibration")))
    for w in s.outside_training():
        say(f"WARNING: {w}; the editors were not trained there")
    for w in newtons.worries(cell):
        say(f"WARNING: load cell: {w}")
    pushes = assemble.assemble_folder(s, cell)
    for i, p in enumerate(pushes):
        if p.problem:
            say(f"push {i + 1}: UNUSABLE: {p.problem}")
            continue
        say(f"push {i + 1}: ok; rod {1000 * p.offset:+.1f} mm from the box's center, box at {math.degrees(p.yaw):+.1f} degrees, "
            f"start found from the {next(iter(p.starts))}, force {p.touch:.2f} N before & up to {p.frames[:, g.FORCE[320]].max():.2f} N"
            + ("" if math.isnan(p.gap) else f", gap at the start {1000 * p.gap:+.2f} mm"))
        for note in p.notes:
            say(f"        note: {note}")
    good = sum(not p.problem for p in pushes)
    if good < MIN_PUSHES:
        say(f"\nNO ANSWER: only {good} of {len(pushes)} pushes are usable, at least {MIN_PUSHES} are needed")
        return 2, pushes, None
    if good > ae.N_PUSH:
        say(f"\nNO ANSWER: {good} pushes; the editors take at most {ae.N_PUSH}")
        return 2, pushes, None
    if good < len(pushes) or good < ae.N_PUSH:
        say(f"\nWARNING: from {good} pushes, not {ae.N_PUSH}: expect larger errors")
    answers = answer(s, *assemble.measured_pushes(s, pushes), ckpt, cma)
    say("\n" + table(answers, s.size))
    say("\ncenter of mass: from the middle, along the box's own x & y. misfit: how far the answer's simulation is from\n"
        "the recording, in squared noise per frame; about 4 or less is as close as the assumed noise allows")
    for name, (theta, _) in answers.items():
        unit = ae.SPACE.to_unit(np.asarray(theta))
        if ((unit[:2] < 0.005) | (unit[:2] > 0.995)).any() and "half blind" not in name:
            say(f"WARNING: {name} sits at the edge of its range: the true value may lie outside")
    return (0 if good == len(pushes) else 1), pushes, answers


def run_delay(folder, say=print):
    s = st.load(folder)
    delay, parts = assemble.shake_delay(s, newtons.load(s.path(s.get("force", "calibration"))))
    say(f"force_delay_ms = {1000 * delay:.2f}")
    if parts:
        say("leaving out one speed each: " + ", ".join(f"{1000 * p:.2f}" for p in parts) + " ms")
        if np.ptp([*parts, delay]) > 0.002:
            say("WARNING: these differ by over 2 ms (A23's limit): do not trust the delay. Rubbing cable, loose weight?")
    else:
        say("WARNING: from two speeds only, so nothing checks it")
    if not -0.001 < delay < 0.020:
        say("WARNING: that is not a delay an amplifier's filter would cause; is the cell's sign right?")
    return delay


def main():
    argv = sys.argv[1:]
    try:
        if argv[:1] == ["delay"]:
            p = argparse.ArgumentParser(prog="rig.answers delay")
            p.add_argument("folder")
            run_delay(p.parse_args(argv[1:]).folder)
            return 0
        p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        p.add_argument("folder")
        p.add_argument("--ckpt", default=CKPT, help="where the editors are, {} for E320 & E80")
        p.add_argument("--no-cma", action="store_true")
        p.add_argument("--json", help="also write the answers to this new file")
        a = p.parse_args(argv)
        code, _, answers = run(a.folder, a.ckpt, not a.no_cma)
        if a.json and answers:
            with open(a.json, "x", encoding="utf-8") as f:
                json.dump({k: {"theta": np.asarray(t).tolist(), "misfit": m} for k, (t, m) in answers.items()}, f, indent=1)
        return code
    except (OSError, ValueError, RuntimeError) as e:
        print(f"NO ANSWER: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
