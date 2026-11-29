"""Focused gates for the held novel-label bottleneck diagnostic."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import novel_label_bottleneck as diag


def test_emission_rows_use_novel_superfamily_as_the_answer():
    vocab = diag.novel_vocab()
    rows = diag.emission_rows(vocab, 12)
    assert len(rows) == 12
    for row in rows:
        prompt, answer = row['text'].splitlines()
        superfamily = answer.rstrip('.')
        assert superfamily in vocab.held
        assert superfamily in prompt
        assert prompt.endswith('?')


def test_shuffle_control_inverts_the_expected_answer():
    vocab = diag.novel_vocab()
    rows = diag.nl.build_fresh_rows(vocab, diag.TRAIN_THIRD, 'held', 4)
    swapped = diag.shuffled(rows)
    assert len(swapped) == len(rows)
    for original, changed in zip(rows, swapped):
        before = original['text'].splitlines()[-1]
        after = changed['text'].splitlines()[-1]
        assert {before, after} == {'yes.', 'no.'}
        assert changed['sha256'] != original['sha256']


def test_diagnostic_cannot_train_or_edit():
    source = Path(diag.__file__).read_text()
    for forbidden in ('torch.save', 'record_decision', 'train_contrastive'):
        assert forbidden not in source
    assert 'TRAINED_BAR' in source


def test_artifact_write_is_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(diag, 'OUT', tmp_path)
    first = diag.write_artifact({'stage': 'diagnostic'})
    second = diag.write_artifact({'stage': 'again'})
    assert first != second
    assert json.loads(first.read_text()) == {'stage': 'diagnostic'}
