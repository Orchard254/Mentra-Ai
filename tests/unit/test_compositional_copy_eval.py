"""Focused tests for scripts/compositional_copy_eval.py. No model, no mocks."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))

from compositional_copy_eval import (  # noqa: E402
    ALL_FAMILIES, GATE_MIN_PER_PHRASING, build_heldout_eval, evaluate_compositional,
)


def test_gate_threshold_is_090():
    assert GATE_MIN_PER_PHRASING == 0.90


def test_all_families_present():
    assert 'as_is' in ALL_FAMILIES and 'exactly' in ALL_FAMILIES and 'please' in ALL_FAMILIES
    assert 'duplicated' in ALL_FAMILIES and len(ALL_FAMILIES) == 12


def test_build_heldout_eval_min_phrasings_and_dedup():
    rows = build_heldout_eval(['as_is', 'exactly', 'please', 'verbatim'],
                              strings_per_phrasing=8, min_phrasings=40, seed=42)
    keys = {r['template_key'] for r in rows}
    assert len(rows) >= 40
    # each template scored once per string occurrence; no duplicate (template_key,string,family) triple dups across families
    # template_key appears once per string; count consistent
    from collections import Counter
    c = Counter((r['template_key'], r['string'], r['family']) for r in rows)
    assert max(c.values()) == 1


def test_duplicated_excluded_unless_output_defined():
    rows_default = build_heldout_eval(['duplicated'], strings_per_phrasing=4, seed=42)
    assert rows_default == []  # ambiguous family not kept
    rows_def = build_heldout_eval(['duplicated'], strings_per_phrasing=4, seed=42,
                                  duplicated_output_defined=True, exclude_ambiguous=False)
    assert rows_def and all(r['family'] == 'duplicated' for r in rows_def)


def test_eval_leakage_check():
    train = ['Copy {w} as is.']
    try:
        build_heldout_eval(['as_is'], strings_per_phrasing=4,
                           training_template_strings=train, seed=42)
    except AssertionError:
        pass
    else:
        # if no collision occurred for this seed, at least builder must not silently inject training strings
        rows = build_heldout_eval(['as_is'], strings_per_phrasing=4,
                                  training_template_strings=train, seed=42)
        assert all(r['template_key'].strip() not in {t.strip() for t in train} for r in rows)
