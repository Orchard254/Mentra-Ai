"""Focused gates for the subject-disjoint read-only inspection."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_inspect_disjoint as insp
from category_relation_lesson import DEV_NONCE, TRAIN_NONCE


def test_fixed_protocol_and_disjoint_subject_pools():
    assert insp.EXAM_FORM == 'F1'
    assert insp.POSITIONS == ('subject', 'category', 'last')
    assert insp.CONTROL_BAR == 0.90
    assert insp.SELECTED == 'reptile' and insp.SELECTED not in insp.VERIFIED
    assert not set(TRAIN_NONCE) & set(DEV_NONCE)


def test_rows_are_balanced_and_limited_to_requested_subjects():
    subjects = ('blem', 'fip', 'zog', 'dap')
    rows = insp.build_rows(subjects, ('mammal', 'reptile'), ('trained', 'held'))
    assert len(set(Counter(row['label'] for row in rows).values())) == 1
    assert {row['subject'] for row in rows} <= set(subjects)
    for row in rows:
        statement = row['prompt'].split(' Is ')[0].split(' Does ')[0]
        assert row['label'] not in statement
        assert 'yes.' not in row['prompt'] and 'no.' not in row['prompt']


def test_capture_uses_final_token_and_cannot_edit():
    source = Path(insp.__file__).read_text()
    assert 'span[0] + span[1] - 1' in source
    for forbidden in ('torch.save', 'train_contrastive', 'record_decision'):
        assert forbidden not in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(insp, 'ROOT', tmp_path)
    first = insp.write_artifact({'stage': 'disjoint'})
    second = insp.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'disjoint'}
