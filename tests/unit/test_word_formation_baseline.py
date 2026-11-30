"""Focused gates for the read-only word-formation baseline."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import word_formation_baseline as baseline


def test_baseline_cannot_train_or_edit():
    source = Path(baseline.__file__).read_text()
    for forbidden in ('torch.save', 'train_contrastive', 'record_decision', 'LanguageConfig.smoke'):
        assert forbidden not in source
    assert 'detailed_exam' in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, 'ROOT', tmp_path)
    first = baseline.write_artifact({'stage': 'baseline'})
    second = baseline.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'baseline'}
