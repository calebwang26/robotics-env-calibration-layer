"""Tests for the B39 friction comparison. Made-up numbers; no downloaded data needed."""

import csv
import math

import numpy as np

from eval.answer_keys import friction_b39 as b39
from physest import materials


def row(source, obj, surface, mu, go, gs, mo=None, ms=None):
    return b39.Row(source, obj, surface, "kinetic", math.log(mu), mo, ms, go, gs)


def test_names_file_uses_known_materials_and_groups():
    table = materials.default_table()
    with open(b39.NAMES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["source"], r["role"], r["name"]) for r in rows}) == len(rows)
    for r in rows:
        assert r["group"] and r["reason"]
        assert not r["material"] or table.lookup(r["material"]) is not None


def test_groups_regression_learns_grippy_and_slippery():
    train = []
    for s, level in (("yale", 1.0), ("idpp", 1.2)):
        for i in range(6):
            train.append(row(s, f"glass {i}", "table", 0.15 * level, "glass", "wood"))
            train.append(row(s, f"eraser {i}", "table", 0.60 * level, "rubber", "wood"))
    test = [row("nerf2physics", "jar", "table", 0.2, "glass", "wood"),
            row("nerf2physics", "stopper", "table", 0.5, "rubber", "wood"),
            row("nerf2physics", "thing", "table", 0.5, "never seen", "wood")]
    glass, rubber, unknown = np.exp(b39.m_groups(train, test))
    assert glass < 0.25 and rubber > 0.40
    assert glass < unknown < rubber


def test_a_large_source_does_not_outvote_a_small_one():
    train = ([row("yale", str(i), "t", 0.2, "glass", "wood") for i in range(50)]
             + [row("idpp", "a", "t", 0.8, "glass", "wood")])
    assert np.allclose(np.exp(b39.m_constant(train, train[:1])), 0.4)


def test_table_guess_leaves_an_unknown_side_out():
    known, swapped, neither = np.exp(b39.table_guess([
        row("yale", "cup", "t", 0.2, "glass", "wood", "glass", None),
        row("yale", "cup", "t", 0.2, "plastic", "glass", None, "glass"),
        row("yale", "cup", "t", 0.2, "plastic", "plastic")]))
    assert known == swapped
    default = materials.default_friction(state="kinetic")
    assert math.isclose(neither, default.mean / math.sqrt(1 + (default.std / default.mean) ** 2))
