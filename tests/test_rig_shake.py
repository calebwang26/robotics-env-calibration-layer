"""The force clock's delay from videos of a shaken weight (A24). SYNTHETIC."""

import pytest
from test_rig_chain import SMALL

from rig import answers, pretend


def test_delay_from_shaking(tmp_path):
    folder, said = tmp_path / "shakes", []
    pretend.make_folder(folder, seed=2, size=SMALL, pushes=(), shakes=(1.5, 2.0, 3.0),
                        faults=pretend.Faults(filter_delay=0.0083, vibration=0.1))
    assert answers.run_delay(folder, said.append) == pytest.approx(0.0083, abs=5e-4)
    assert said[0].startswith("force_delay_ms = 8.") and not any("WARNING" in line for line in said)
