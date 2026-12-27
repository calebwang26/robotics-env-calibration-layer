"""The engraver's moves & the settings file (A24). No machine is involved."""

import numpy as np
import pytest

from payoff import gantry as g
from rig import pretend, pushes as p, settings as st


def make(tmp_path, **change):
    text = pretend.settings_text(change.pop("pushes", pretend.DEMO), **change)
    (tmp_path / "rig.toml").write_text(text)
    return st.load(tmp_path)


def test_example_settings_load(tmp_path):
    (tmp_path / "rig.toml").write_text(st.EXAMPLE, encoding="utf-8")
    s = st.load(tmp_path / "rig.toml")
    assert s.size == pytest.approx([0.1, 0.1, 0.05]) and s.lines == pytest.approx([0.155]) and not s.outside_training()
    (tmp_path / "rig.toml").write_text("[box]\nsize_mm = [100, 100, 50]\n")
    with pytest.raises(ValueError, match=r"no \[push\]"):
        st.load(tmp_path)


def test_push_frame_is_turned_not_mirrored():
    xy = np.random.default_rng(0).uniform(size=(5, 2))
    for axis, forward, left in (("x", [1, 0], [0, 1]), ("y", [0, 1], [-1, 0])):
        assert st.to_machine(st.to_push(xy, axis), axis) == pytest.approx(xy)
        assert st.to_push(forward, axis).tolist() == [1, 0] and st.to_push(left, axis).tolist() == [0, 1]


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("misplaced", [-0.005, 0.0, 0.005])
def test_dry_run_pushes_10_cm_from_the_touch(tmp_path, axis, misplaced):
    s = make(tmp_path, axis=axis, accel=2.0)
    engraver = p.dry_run(s, misplaced)
    log, letter = engraver.log, axis.upper()
    assert log[0] == "$$" and log[1] == f"${p.ACCEL_SETTING[axis]}=2000.000" and log[2:4] == ["$1=255", "$$"]
    assert log[4] == "M5 S0" and log[-2:] == [f"${p.ACCEL_SETTING[axis]}=500.000", "$1=25"]
    long = [line for line in log if line.startswith(f"G1 {letter}100.000")]
    assert [float(line.split("F")[1]) for line in long] == [60000 * v for v, *_ in pretend.DEMO]
    assert not any("M3" in line or "M4" in line or "G0 " in line for line in log)
    # Park, line & back again: the rod ends where it started, behind the box.
    assert st.to_push(engraver.place, axis)[0] == pytest.approx(p.MARGIN)


def test_touch_is_found_to_one_fine_step(tmp_path):
    s = make(tmp_path)
    prog, engraver, places = p.program(s, 0), p.DryEngraver(), []
    prog = p.Program(prog.approach, (), prog.back, prog.touch, prog.line)
    face = prog.touch + 0.0031

    def force():
        places.append(engraver.place[0])
        return 5000 * max(places[-1] - face, 0) + 0.4     # 0.4 N: the cell's own zero
    p.run_push(engraver, force, prog, "x")
    assert 0 <= 5000 * (places[-1] - face) - p.TOUCH <= 5000 * p.FINE + 1e-9
    assert prog.touch == pytest.approx(0.130 + g.touching_x(s.size, 0.005, np.radians(10)))


@pytest.mark.parametrize("slips", [1, 99])
def test_a_touch_lost_while_standing_still_is_made_again(tmp_path, slips):
    """The box (or a loose belt) gives way by 0.05 mm in the pause after the creep."""
    prog, lost = p.program(make(tmp_path), 0), []

    class Slack(p.DryEngraver):
        def send(self, line):
            if line == f"G4 P{p.STILL:g}" and not self.relative and len(lost) < slips and prog.push[1] not in self.log:
                lost.append(1)
            return super().send(line)
    engraver = Slack()

    def force():
        return 5000 * max(engraver.place[0] - prog.touch - 0.05e-3 * len(lost), 0)
    if slips > 1:
        with pytest.raises(p.Unsafe, match="touch was lost 4 times"):
            p.run_push(engraver, force, prog, "x")
        assert prog.push[1] not in engraver.log
        return
    held = []
    p.run_push(engraver, lambda: held.append(force()) or held[-1], prog, "x")
    assert held[-1] >= p.HELD and prog.push[1] in engraver.log
    # From the last touch on, nothing but the push: no step back.
    last = max(i for i, line in enumerate(engraver.log) if line.startswith("$J="))
    assert engraver.log[last + 1:last + 4] == ["G4 P1", "G91", prog.push[1]] and "-" not in engraver.log[last].split("F")[0]


def test_no_touch_stops_everything(tmp_path):
    engraver, events = p.DryEngraver(), []
    prog = p.program(make(tmp_path), 0)
    with pytest.raises(p.Unsafe, match="no touch within 25.0 mm"):
        p.run_push(engraver, lambda: 0.0, prog, "x", lambda: events.append("start"))
    assert events == [] and prog.push[1] not in engraver.log


@pytest.mark.parametrize("change, why", [
    (dict(pushes=[(0.25, 0, 0)]), "over the engraver's"),
    (dict(pushes=[(0.2, 0, 0)], accel=0.3), "never reached"),
    (dict(size=(150, 150, 50)), "past the working area"),
    (dict(size=(250, 60, 50)), "no room"),
])
def test_unsafe_plans_are_refused(tmp_path, change, why):
    with pytest.raises(p.Unsafe, match=why):
        p.program(make(tmp_path, **change), 0)


@pytest.mark.parametrize("line", ["M3 S1000", "M4", "S500", "G0 X10", "G28", "G1 X10", "G1 X400 F600", "G1 X-1 F600",
                                  "G1 X100 F13000", "$32=0", "$H", "$J=G91 X1", "G20", "hello"])
def test_dry_engraver_refuses(line):
    with pytest.raises(p.Unsafe):
        p.DryEngraver().send(line)


def test_settings_are_read_set_and_read_again():
    class Deaf(p.DryEngraver):
        def send(self, line):
            return ["ok"] if line.startswith("$120=") else super().send(line)
    with pytest.raises(p.Unsafe, match="the engraver says 500"):
        p.prepare(Deaf(), 1.0, "x", [0.1])
    for wrong, why in (({13: 1}, "inches"), ({110: 3000}, "allows only 0.050")):
        with pytest.raises(p.Unsafe, match=why):
            p.prepare(p.DryEngraver(settings=wrong), 1.0, "x", [0.1])
    with pytest.raises(p.Unsafe, match="not standard GRBL"):
        p.parse_settings(["ok"])


def test_command_prints_every_push(tmp_path, monkeypatch, capsys):
    make(tmp_path)
    monkeypatch.setattr("sys.argv", ["pushes", str(tmp_path)])
    p.main()
    out = capsys.readouterr().out
    assert out.count("put the box's center at X130 Y150") == 5 and "dry run passed" in out and "$120=1000.000" in out and "$1=255" in out
