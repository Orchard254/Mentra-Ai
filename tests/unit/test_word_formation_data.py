"""Focused gates for the productive word-formation dataset."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import word_formation_data as wf
from src.mentra.data.documents import load_documents


def test_root_sets_are_fixed_and_disjoint():
    sets = [set(wf.TRAIN_ROOTS), set(wf.DEV_ROOTS), set(wf.HELDOUT_ROOTS),
            set(wf.INVENTED_ROOTS), set(wf.LIMIT_TRAIN_ROOTS), set(wf.LIMIT_HELDOUT_ROOTS)]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    assert wf.HELDOUT_ROOTS == ('build', 'explore', 'design')


def test_derivation_rule_handles_silent_e_and_limitation_roots():
    assert wf.derived('teach') == 'teacher'
    assert wf.derived('explore') == 'explorer'
    assert wf.derived('design') == 'designer'
    assert wf.derived('teach') == 'teacher'
    for root in wf.LIMIT_TRAIN_ROOTS + wf.LIMIT_HELDOUT_ROOTS:
        assert not wf.derived(root).endswith('er')


def test_all_answers_are_emittable_and_questions_have_no_answer_leak():
    for rows in wf.build_all().values():
        for row in rows:
            body, expected = row['text'].splitlines()
            assert expected in {'yes.', 'no.'}
            question = body.rsplit('?', 1)[0] + '?'
            assert expected.rstrip('.') not in question.casefold().split()


def test_negative_rows_state_their_negation():
    for rows in wf.build_all().values():
        for row in rows:
            if row['component'] == 'limits':
                continue
            body, expected = row['text'].splitlines()
            if expected == 'no.':
                assert 'not ' in body.casefold() or 'cannot' in body.casefold(), row['text']


def test_family_and_template_family_never_cross_splits():
    groups = {}
    for split, rows in wf.build_all().items():
        for row in rows:
            for field in ('family', 'template_family'):
                key = (field, row[field])
                if key in groups:
                    assert groups[key] == split
                else:
                    groups[key] = split


def test_generated_files_load_with_provenance_and_no_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(wf, 'OUT', tmp_path)
    counts = wf.write()
    total, seen = 0, set()
    for name in ('train', 'development', 'sealed'):
        rows = load_documents(tmp_path / f'{name}.jsonl')
        assert rows and len(rows) == counts[name]
        total += len(rows)
        for row in rows:
            assert row['license'] == 'owner-authorized' and row['approved'] is True
            key = ' '.join(row['text'].casefold().split())
            assert key not in seen
            seen.add(key)
    assert total == sum(counts.values())


def test_dataset_is_balanced_within_every_split():
    for split, rows in wf.build_all().items():
        yes = sum(row['text'].endswith('yes.') for row in rows)
        no = sum(row['text'].endswith('no.') for row in rows)
        assert yes == no == len(rows) // 2


def test_limitation_labels_match_their_claims():
    train = wf.build_all()['train']
    for row in train:
        if row['component'] != 'limits':
            continue
        body, answer = row['text'].splitlines()
        question = body.rsplit('?', 1)[0].split('.')[-1].strip().casefold()
        # LIMITS state true facts about non-productive roots; the false counterparts
        # are true negative claims. Both pairs use affirmative/negative question form.
        expected = 'yes.' if 'not ' in question or ' rather than ' in question else 'no.'
        if 'stay a doing word' in question or 'not take er' in question:
            expected = 'yes.'
        assert answer == expected, row['text']


def test_five_components_are_present_in_training():
    train = wf.build_all()['train']
    assert {row['component'] for row in train} == set(wf.COMPONENTS)
