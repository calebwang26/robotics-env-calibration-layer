"""From videos & force logs to answers (A24): simulated pushes, drawn & read back. SYNTHETIC."""

import numpy as np
import pytest

from payoff import a22_editor as ae
from payoff import gantry as g
from rig import answers, assemble, pretend

SMALL = (960, 540)
# What the chain must reach on these recordings. Tighter than A22's noise (1 mm, 1 degree) & A23's 2 ms.
START = 1.5e-3                                        # s, with a marker on the carriage
PLACE, ANGLE = 1.0e-3, np.radians(1.0)                # m & rad, worst frame
FORCE = 0.05                                          # N, rms over the push


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from editor.model import Editor, save_editor
    where = tmp_path_factory.mktemp("editors")
    for name in answers.EDITORS:
        save_editor(Editor(ae.SPACE, **ae.dims(ae.EDITORS[name])), where / f"{name}.pt")
    return str(where / "{}.pt")


def check(got, true, start):
    assert not got.problem
    assert got.start == pytest.approx(true["start"], abs=start)
    assert got.offset == pytest.approx(true["offset"], abs=5e-4)
    assert got.yaw == pytest.approx(true["yaw"], abs=np.radians(0.5))
    off = got.frames - true["frames"]
    assert np.abs(off[:, :2]).max() < PLACE and np.abs(off[:, 2]).max() < ANGLE
    for rate in (320, 80):
        assert np.sqrt(np.mean(off[:, g.FORCE[rate]] ** 2)) < FORCE
    assert np.isnan(got.frames[:, g.FORCE[1000]]).all()


def test_five_pushes_from_video_to_answers(tmp_path, ckpt):
    """Every calibration is made from its own synthetic recordings too."""
    folder, said = tmp_path / "box", []
    _, true = pretend.make_folder(folder, seed=1, size=SMALL, carriage=True, marker_at=(3, -2), marker_turn=5)
    code, pushes, got = answers.run(folder, ckpt, cma=False, say=said.append)
    for a, b in zip(pushes, true, strict=True):
        check(a, b, START)
        assert next(iter(a.starts)) == "carriage"
    # Untrained editors: only that they are run & reported.
    assert code == 0 and list(got)[:2] == ["E320", "E80"] and len(got) == 3
    assert all(np.isfinite(theta).all() and np.isfinite(misfit) for theta, misfit in got.values())
    assert all(a.touch > 0.03 and abs(a.gap) < assemble.GAP_NOTED for a in pushes)
    text = "\n".join(said)
    assert text.count(": ok; rod") == 5 and "hand formula" in text and "UNUSABLE" not in text
