"""Focused gates for the fixed-set exam calibration stage."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import weight_space_exam_calibration as cal
from category_relation_lesson import DEV_NONCE, SUPERFAMILY


def test_fixed_set_and_bars_are_preregistered():
    assert set(cal.FORMS) == {'F1', 'F2', 'F3', 'F4'}
    assert cal.CONTROL_BAR == 0.90 and cal.DIAGNOSTIC_BAR == 0.55
    assert cal.SELECTED == 'reptile' and SUPERFAMILY[cal.SELECTED] == 'animal'
    assert set(cal.DIAGNOSTICS) == {'fish', 'insect'}


def test_calibration_rows_are_balanced_and_do_not_leak_on_plain_forms():
    for name in ('F1', 'F2', 'F3'):
        for variant, template in cal.FORMS[name].items():
            rows = cal.calibration_rows('reptile', template, variant)
            assert len(rows) == 2 * len(DEV_NONCE)
            assert sum(r['text'].endswith('yes.') for r in rows) == len(DEV_NONCE)
            for row in rows:
                prompt, answer = row['text'].splitlines()
                assert prompt.count('animal') == (1 if answer == 'yes.' else 0)
                assert answer in {'yes.', 'no.'}


def test_fourth_form_states_answer_by_design():
    template = cal.FORMS['F4']['trained']
    rows = cal.calibration_rows('reptile', template, 'trained')
    assert all('animal' in row['text'].splitlines()[0] for row in rows)


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, 'ROOT', tmp_path)
    first = cal.write_artifact({'stage': 'calibration'})
    second = cal.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'calibration'}


def test_calibration_cannot_edit_weights():
    source = Path(cal.__file__).read_text()
    assert 'torch.save' not in source
    assert 'train_contrastive' not in source
    assert 'record_decision' not in source
