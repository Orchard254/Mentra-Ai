"""Focused gates for the read-only character assessment."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import character_assessment as ca


def test_assessment_cannot_train_or_edit():
    source = Path(ca.__file__).read_text()
    for forbidden in ('torch.save', 'record_decision', 'LanguageConfig.smoke'):
        assert forbidden not in source
    assert 'training=NOT_AUTHORIZED_assessment_only' in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(ca, 'ROOT', tmp_path)
    first = ca.write_artifact({'stage': 'assessment'})
    second = ca.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'assessment'}
