"""Focused gates for the read-only weight-space inspection stage."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_inspect as insp
from category_relation_lesson import DEV_NONCE


def test_fixed_protocol_constants():
    assert insp.EXAM_FORM == 'F1'
    assert insp.SELECTED_CATEGORY == ('reptile',)
    assert 'mammal' in insp.VERIFIED and 'reptile' not in insp.VERIFIED
    assert insp.LAYERS == (0, 1, 2, 3)


def test_inspection_cases_are_balanced_and_hide_the_answer_from_the_statement():
    cases = insp.inspection_cases(('mammal', 'reptile'), ('trained', 'held'))
    assert cases
    counts = Counter(case['label'] for case in cases)
    assert len(set(counts.values())) == 1
    for case in cases:
        assert case['subject'] in DEV_NONCE
        statement = case['prompt'].split(' Is ')[0].split(' Does ')[0]
        assert case['label'] not in statement
        assert case['prompt'].endswith('\n')
        assert 'yes.' not in case['prompt'] and 'no.' not in case['prompt']


def test_inspection_uses_final_token_capture_and_cannot_edit():
    source = Path(insp.__file__).read_text()
    assert 'mp.capture_final' in source
    assert 'overlap_span' not in source
    for forbidden in ('torch.save', 'train_contrastive', 'record_decision'):
        assert forbidden not in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(insp, 'ROOT', tmp_path)
    first = insp.write_artifact({'stage': 'inspect'})
    second = insp.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'inspect'}
