"""Tests for the B16 comparison script (eval/answer_keys/friction_b16.py).

No dataset files are needed: these check that the script can rebuild the
table & mapping as they were before B16, which is what its "before" row
rests on. The scoring itself is covered by test_eval_answer_keys.py.
"""

from eval.answer_keys import friction_b16 as b16
from eval.answer_keys.mapping import load_mapping
from physest import materials


def test_old_rows_takes_out_everything_b16_added():
    table = materials.default_table()
    old = b16.old_rows(table)
    for name in b16.B16_ENTRIES:
        assert table.lookup(name) is not None and old.lookup(name) is None
    assert not any(p.source.key in b16.B16_SOURCES for p in old.pairs)
    assert not any(set(p.applies_to) & set(b16.B16_ENTRIES) for p in old.pairs)
    assert not any({p.material_a, p.material_b} & set(b16.B16_ENTRIES) for p in old.pairs)
    # The counts the B9 report was made on.
    assert len(old.materials) == 50 and len(old.pairs) == 199
    assert sum(1 for p in old.pairs if p.applies_to) == 129
    # Entries that existed before keep their published ranges (fabric alone
    # gained rows: the terry towels are also a fabric).
    for name in ("wood", "rubber", "steel", "cardboard"):
        before = materials.friction_lookup(name, state="combined", table=old)
        after = materials.friction_lookup(name, state="combined", table=table)
        assert (before.low, before.high) == (after.low, after.high), name
    # The spread is measured again on the old rows, not carried over.
    assert old.spread != table.spread


def test_old_rules_reproduce_the_old_answers():
    table = materials.default_table()
    old = b16.variants(table)["before (B9: old rules, old rows)"][0]
    r = materials.friction_lookup("cardboard", table=old)      # static rows, unconverted
    assert (round(r.estimate.mean, 3), round(r.estimate.std, 3)) == (0.515, 0.145)
    r = materials.friction_lookup("abs", against="fabric", table=old)
    assert (round(r.estimate.mean, 3), round(r.estimate.std, 3)) == (0.140, 0.042)


def test_old_mapping_unmaps_only_the_rows_b16_filled_in():
    mapping = load_mapping()
    old = b16.old_mapping(mapping)
    assert set(old) == set(mapping)
    for key in mapping:
        if key in b16.B16_MAPPED:
            assert mapping[key].mapped and not old[key].mapped
        else:
            assert old[key] == mapping[key]


def test_every_variant_answers():
    table = materials.default_table()
    for name, (t, _) in b16.variants(table).items():
        assert materials.friction_lookup("wood", against="paper", table=t).estimate.std > 0, name
