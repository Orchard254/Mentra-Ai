"""Focused gates for the held, label-free inspection design."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_label_free_inspect as lab
from category_relation_lesson import DEV_NONCE, SUPERFAMILY, TRAIN_NONCE


def test_no_superfamily_word_ever_appears_in_a_prompt():
    for lexical in (False, True):
        rows = lab.build_rows(('blem', 'fip', 'zog'), lab.VERIFIED, lexical_control=lexical)
        assert rows
        for row in rows:
            for family in set(SUPERFAMILY.values()):
                assert family not in row['prompt']
            assert row['prompt'].endswith('Group:')
            assert row['prompt'].startswith('Subject: ')
        assert len(set(Counter(row['label'] for row in rows).values())) == 1


def test_lexical_control_replaces_the_category_word():
    real = lab.build_rows(('blem',), ('mammal',))
    control = lab.build_rows(('blem',), ('mammal',), lexical_control=True)
    assert 'mammal' in real[0]['prompt']
    assert 'mammal' not in control[0]['prompt']
    assert lab.NEUTRAL_CATEGORY in control[0]['prompt']
    assert real[0]['label'] == control[0]['label']


def test_subject_pools_are_disjoint_and_selected_is_excluded():
    assert not set(TRAIN_NONCE) & set(DEV_NONCE)
    assert lab.SELECTED not in lab.VERIFIED
    assert lab.POSITIVE_BAR == 0.90 and lab.CONTROL_BAR == 0.05


def test_design_cannot_edit_or_train():
    source = Path(lab.__file__).read_text()
    for forbidden in ('torch.save', 'train_contrastive', 'record_decision'):
        assert forbidden not in source
    assert 'assert label not in prompt' in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, 'ROOT', tmp_path)
    first = lab.write_artifact({'stage': 'label-free'})
    second = lab.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'label-free'}
