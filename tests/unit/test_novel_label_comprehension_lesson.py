"""Focused gates for the preregistered novel-label comprehension lesson."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import novel_label_comprehension_lesson as lesson


def test_fixed_recipe_constants_and_vocabulary_isolation():
    assert lesson.SEEDS == (27182, 314159, 271831)
    assert lesson.STEPS == 900 and lesson.GATES['held'] == 0.90
    assert not lesson.n.FreshVocab(lesson.TRAIN_VOCAB_SEED).all_strings & \
        lesson.exam_vocab().all_strings


def test_novel_rows_are_balanced_and_use_train_pool():
    rows = lesson.novel_rows(lesson.TRAIN_VOCAB_SEED, 'train', 12, 27182)
    assert len(rows) == 24
    assert sum(r['text'].endswith('yes.') for r in rows) == 12
    assert sum(r['text'].endswith('no.') for r in rows) == 12
    vocab = lesson.n.FreshVocab(lesson.TRAIN_VOCAB_SEED)
    for row in rows:
        passage = row['text'].splitlines()[0]
        assert any(label in passage for label in vocab.train)
        assert not any(label in passage for label in vocab.held)


def test_provenance_satisfies_fixed_gate_evaluator():
    from mentra.artifacts.language import weights_digest, restore_model
    from pathlib import Path as P
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    state = lesson.load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    model = restore_model(state)
    fingerprint = {
        'parent_ledger_sha256': 'parent', 'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer', 'steps': lesson.STEPS, 'lam': 0.0,
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'records_by_seed': {'27182': {'sha256': 'records'}}}
    provenance = {
        'seed': 27182, 'arm': 'correct', 'parent_ledger_sha256': 'parent',
        'training_records_sha256': 'records', 'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer', 'steps': lesson.STEPS, 'lam': 0.0,
        'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0,
        'weights_sha256': weights_digest(model)}
    lesson.evaluator.verify_checkpoint_provenance({'provenance': provenance}, model,
                                                   fingerprint, 27182, 'correct')


def test_lesson_cannot_change_architecture_or_promote():
    source = Path(lesson.__file__).read_text()
    for forbidden in ('record_decision', 'LanguageConfig.smoke', 'weights_only=False'):
        assert forbidden not in source
    assert 'weights_only=True' in source
    assert 'promotion=NOT_PERMITTED' in source
