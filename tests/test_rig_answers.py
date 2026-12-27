"""The answers & the command line (A24). Untrained editors: nothing here is a result."""

import pytest
from test_rig_chain import ckpt  # noqa: F401  a fixture

from payoff import gantry as g
from payoff.editor import to_params
from rig import answers, pretend, settings


def test_every_rival_answers_and_the_search_gets_near(tmp_path, ckpt):
    """Frames straight from the simulator, told a softer spring; no pictures."""
    told = dict(stiffness=3000.0, pusher_friction=0.5)
    (tmp_path / "rig.toml").write_text(pretend.settings_text(pretend.DEMO[:3], accel=2.0, **told))
    s, truth = settings.load(tmp_path), pretend.DEMO_TRUTH
    sim = g.Gantry(s.size, 0.001)
    real = sim.record(to_params(truth, s.size), s.pushes, g.Reality(**told)).frames
    sim.close()
    got = answers.answer(s, s.pushes, real, ckpt, worlds=160, timestep=0.001)
    assert list(got)[:3] == ["E320", "E80", "CMA-ES"] and len(got) == 4
    theta, misfit = got["CMA-ES"]
    # A quarter of the usual search: the steady force is right, its split less so.
    assert theta[0] * theta[1] == pytest.approx(truth[0] * truth[1], rel=0.1)
    assert theta[:2] == pytest.approx(truth[:2], rel=0.25) and misfit < min(got["E320"][1], got["E80"][1])
    assert "CMA-ES" in answers.table(got, s.size)


def test_command_line_failures(tmp_path, monkeypatch, capsys):
    for argv in (["answers", str(tmp_path)], ["answers", "delay", str(tmp_path)]):
        monkeypatch.setattr("sys.argv", argv)
        assert answers.main() == 2
        assert "NO ANSWER" in capsys.readouterr().out
