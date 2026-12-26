"""Load cell counts to newtons (A24)."""

import numpy as np
import pytest

from rig import newtons as n
from rig import pretend as p


@pytest.mark.parametrize("slope", [91_000.0, -91_000.0])
def test_scale_zero_and_their_uncertainty(slope):
    rng, load, misses = np.random.default_rng(0), np.array([0, 1, 2, 5, 9.81, 0]), []
    for _ in range(300):
        fit = n.fit(40_000 + slope * load + rng.normal(0, 500, 6), load)
        misses.append([(1 / fit.per_count - slope) / (slope * fit.scale_error), (fit.zero - 40_000) / fit.zero_sd])
    # The stated uncertainty is about right: errors over it spread as Student's t with 4 degrees, sd 1.41.
    assert np.std(misses, axis=0) == pytest.approx([1.41, 1.41], rel=0.3)
    exact = n.fit(40_000 + slope * load, load)
    assert exact(40_000 + slope * 3.0) == pytest.approx(3.0)
    assert exact(np.array([slope]), zero=0.0) == pytest.approx([1.0])
    assert 0 < exact.scale_error < 1e-3         # never surer than the weighing


def test_refusals_and_worries():
    with pytest.raises(ValueError, match="3 different loads"):
        n.fit([1, 2, 3], [0, 0, 5])
    with pytest.raises(ValueError, match="do not change"):
        n.fit([7, 7, 7], [0, 1, 2])
    assert n.worries(n.fit([0, 1000, 2000, 5000], [0, 1, 2, 5])) == []
    assert len(n.worries(n.fit([0, 1200, 1900, 5000], [0, 1, 2, 5]))) == 2


def test_from_recordings(tmp_path, monkeypatch, capsys):
    faults, rng = p.Faults(), np.random.default_rng(1)
    lines = ["# grams, file"]
    for i, grams in enumerate((0, 200, 1000, -300, 0)):
        p.force_file(tmp_path / f"{i}.csv", lambda t: np.full(len(t), grams * 9.81e-3), 1.0, [], [], faults, rng)
        lines.append(f"{grams}, {i}.csv")
    (tmp_path / "loads.csv").write_text("\n".join(lines))
    monkeypatch.setattr("sys.argv", ["newtons", str(tmp_path / "loads.csv"), str(tmp_path / "force.json")])
    n.main()
    assert "counts a newton" in capsys.readouterr().out
    got = n.load(tmp_path / "force.json")
    assert 1 / got.per_count == pytest.approx(faults.counts, rel=0.002) and got.zero == pytest.approx(faults.zero, abs=300)
    assert got.heaviest == pytest.approx(9.81)
