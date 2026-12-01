"""Focused tests for scripts/compositional_phrasing.py. No model, no mocks."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))

from compositional_phrasing import (  # noqa: E402
    AMBIGUOUS_FAMILIES, StringPosition, TrailingWords, Verb,
    all_families, assert_no_leakage, generate_all_templates, generate_heldout_eval,
    generate_structure_family, generate_training_phrasings,
)


def test_generates_100_plus_unique_templates():
    templates = generate_all_templates()
    assert len(templates) >= 100
    keys = {t.format('{w}') for t in templates}
    assert len(keys) >= 100
    assert len(set(templates)) == len(templates)  # dataclass identity sanity


def test_part_composition():
    verbs = {t.verb for t in generate_all_templates()}
    positions = {t.string_position for t in generate_all_templates()}
    trailings = {t.trailing_words for t in generate_all_templates()}
    puncts = {t.punctuation for t in generate_all_templates()}
    assert len(verbs) >= 10 and len(positions) >= 6 and len(trailings) >= 6 and len(puncts) >= 4


def test_template_can_belong_to_two_families():
    # verb `write` + `quoted` + `as_is` -> belongs to BOTH `as_is` and `quoted`
    t = next(t for t in generate_all_templates()
             if t.verb == Verb.WRITE and t.string_position == StringPosition.QUOTED
             and t.trailing_words == TrailingWords.AS_IS)
    fams = all_families(t)
    assert 'as_is' in fams and 'quoted' in fams


def test_duplicated_is_ambiguous_family():
    assert 'duplicated' in AMBIGUOUS_FAMILIES
    dup = [t for t in generate_all_templates() if t.string_position == StringPosition.DUPLICATED]
    assert dup and all('duplicated' in all_families(t) for t in dup)


def test_training_excludes_heldout_family_membership_not_just_label():
    held = {'as_is'}
    training = generate_training_phrasings(n=120, seed=42, held_out_families=held)
    assert len(training) >= 100
    # no training template string asserts an `as is` structure
    for s in training:
        assert 'as is' not in s.lower()
    # and leakage assertion passes against held-out family + eval set
    train_templates = [t for t in generate_all_templates() if not (all_families(t) & held)]
    assert_no_leakage(train_templates, held, training_template_strings=training)


def test_leakage_assertion_catches_family_overlap():
    # a `quoted` template that also carries `as_is` must be caught when `as_is` held out
    t = next(t for t in generate_all_templates()
             if t.string_position == StringPosition.QUOTED and t.trailing_words == TrailingWords.AS_IS)
    with pytest.raises(AssertionError):
        assert_no_leakage([t], {'as_is'})


def test_leakage_assertion_catches_eval_string_in_training():
    t = generate_all_templates()[0]
    with pytest.raises(AssertionError):
        assert_no_leakage([t], set(), eval_templates=[t.format('{w}')],
                          training_template_strings=[t.format('{w}')])


def test_structure_family_holds_out_every_variant():
    as_is = generate_structure_family('as_is', 'test')
    assert as_is and all('as is' in s.lower() for s in as_is)


def test_heldout_eval_families_and_leakage():
    rows = generate_heldout_eval(['as_is'], strings_per_phrasing=2, seed=42)
    assert rows and all(r['family'] == 'as_is' for r in rows)
    assert all('as is' in r['phrasing'].lower() for r in rows)
