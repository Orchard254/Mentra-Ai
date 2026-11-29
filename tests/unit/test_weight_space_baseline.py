"""Focused gates for the read-only weight-space baseline stage."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_baseline as wsp
from category_relation_lesson import (DEV_NONCE, HELD_OUT_FORMS, SUPERFAMILY, TRAIN_FORMS)
import multisubject_probe as probe


def test_selected_mapping_is_fixed_and_not_receipt_verified():
    assert wsp.SELECTED == 'reptile'
    assert SUPERFAMILY[wsp.SELECTED] == 'animal'
    taxonomy = probe.verified_taxonomy(probe.audit.build_exposure())
    assert wsp.SELECTED not in taxonomy
    assert wsp.CONTROL in taxonomy


def test_mapping_rows_are_balanced_and_hold_out_the_answer_word():
    for forms in (TRAIN_FORMS, HELD_OUT_FORMS):
        rows = wsp.mapping_rows(wsp.SELECTED, forms, 'development')
        assert len(rows) == 2 * len(DEV_NONCE)
        assert sum(r['text'].endswith('yes.') for r in rows) == len(DEV_NONCE)
        assert sum(r['text'].endswith('no.') for r in rows) == len(DEV_NONCE)
        for row in rows:
            passage, answer = row['text'].splitlines()
            statement = passage.split(' Is ')[0]
            assert 'animal' not in statement
            assert ' Is ' in passage and ' group?' in passage
            assert answer in {'yes.', 'no.'}


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(wsp, 'ROOT', tmp_path)
    first = wsp.write_artifact({'stage': 'baseline'})
    second = wsp.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'baseline'}


def test_baseline_script_cannot_train():
    source = Path(wsp.__file__).read_text()
    assert 'train_contrastive' not in source
    assert 'torch.save' not in source
    assert 'record_decision' not in source
