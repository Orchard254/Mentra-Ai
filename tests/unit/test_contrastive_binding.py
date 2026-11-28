"""Focused gates for the contrastive competing-facts binding research trainer."""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state

import auxiliary_binding_trainer as ab
import contrastive_binding_trainer as ct
import evaluate_auxiliary_candidates as ev
import novel_label_lesson as n


def _state():
    ledger_path = ROOT / 'output/academy/ledger/accepted.json'
    if not ledger_path.is_file():
        pytest.skip('protected accepted ledger/checkpoint not provisioned')
    ledger = json.loads(ledger_path.read_text())
    checkpoint = Path(ledger['checkpoint'])
    if not checkpoint.is_file():
        pytest.skip('protected accepted checkpoint not provisioned')
    return load(checkpoint, expected_sha256=ledger['checkpoint_sha256'])


def _tokenizer():
    return tokenizer_from_state(_state())


def _rows():
    return n.build_binding_rows(n.FreshVocab(n.EXAM_SEED), n.COMPLETE_TRAIN_FORMS,
                                'train', count=4, seed=27182)


def test_flip_answer_inverts_the_yes_no_reply():
    text = 'A is young. Is A in B group?\nyes.'
    assert ct.flip_answer(text).endswith('\nno.')
    assert ct.flip_answer(text).splitlines()[0] == text.splitlines()[0]
    assert ct.flip_answer(ct.flip_answer(text)) == text
    with pytest.raises(ValueError):
        ct.flip_answer('A is young. Is A in B group?\nmaybe.')


def test_contrastive_windows_are_matched_and_mask_only_answers():
    tok = _tokenizer()
    rows = _rows()
    good, bad = ct.contrastive_windows(rows, tok)
    assert good.inputs.shape == bad.inputs.shape
    assert len(good.document_ids) == len(rows)
    for index, row_id in enumerate(good.document_ids):
        assert row_id.endswith('-preferred')
        row = next(r for r in rows if r['id'] == row_id.removesuffix('-preferred'))
        decoded = tok.decode([int(v) for v in good.inputs[index] if int(v) != 0])
        # The 64-token window keeps the question tail and answer, not the whole passage.
        assert row['text'].splitlines()[0][-60:] in decoded
        labels = [int(v) for v in good.targets[index] if int(v) != 0]
        assert labels[-1] == 2
        assert tok.decode(labels[:-1]).strip().startswith(('yes', 'no'))


def test_control_label_mapping_differs_from_correct_arm():
    tok = _tokenizer()
    rows = n.build_binding_rows(n.FreshVocab(n.EXAM_SEED), n.COMPLETE_TRAIN_FORMS,
                                'train', count=32, seed=27182)
    good, _bad = ct.contrastive_windows(rows, tok, random_labels=False)
    control_good, _ = ct.contrastive_windows(rows, tok, random_labels=True)
    correct_answers = [tok.decode([int(v) for v in good.targets[i] if int(v) != 0][:-1]).strip()
                       for i in range(len(good.document_ids))]
    control_answers = [tok.decode([int(v) for v in control_good.targets[i] if int(v) != 0][:-1]).strip()
                       for i in range(len(control_good.document_ids))]
    assert correct_answers != control_answers


def test_contrastive_loss_hinge_value_with_uniform_logits():
    tok = _tokenizer()
    good, bad = ct.contrastive_windows(_rows(), tok)
    rows = torch.arange(len(good.document_ids))

    class _Uniform:
        def __call__(self, tokens, targets):
            logits = torch.zeros(tokens.shape[0], tokens.shape[1], tok.vocab_size)
            return logits, torch.tensor(0.0)

    loss = ct.contrastive_loss(_Uniform(), good, bad, rows)
    expected = torch.nn.functional.softplus(torch.tensor(ct.MARGIN))
    assert math.isclose(float(loss), float(expected), rel_tol=1e-4)


def test_contrastive_loss_has_gradient_on_real_model():
    tok = _tokenizer()
    good, bad = ct.contrastive_windows(_rows(), tok)
    rows = torch.arange(len(good.document_ids))
    model = restore_model(_state())
    loss = ct.contrastive_loss(model, good, bad, rows)
    assert loss.ndim == 0 and math.isfinite(float(loss.detach()))
    loss.backward()
    assert model.head.weight.grad is not None


def test_contrastive_windows_preserve_all_binding_premises():
    state = _state()
    tok = tokenizer_from_state(state)
    records = ab.build_training_records(state, ab.TRAIN_SEEDS[0])
    ct.verify_premises(records, tok)
    good, bad = ct.contrastive_windows(records, tok)
    assert ct.CONTEXT_LENGTH == 128
    assert good.inputs.shape[1] == bad.inputs.shape[1] == 128
    for index, row_id in enumerate(good.document_ids):
        row = next(r for r in records if r['id'] == row_id.removesuffix('-preferred'))
        decoded = tok.decode([int(v) for v in good.inputs[index] if int(v) != 0])
        assert row['text'].splitlines()[0] in decoded


def test_premise_preflight_rejects_truncating_window():
    state = _state()
    tok = tokenizer_from_state(state)
    records = ab.build_training_records(state, ab.TRAIN_SEEDS[0])
    with pytest.raises(ValueError):
        ct.verify_premises(records, tok, length=64)


def test_lesson_fingerprints_are_matched_and_immutable(tmp_path, monkeypatch):
    import run_contrastive_lesson as lesson
    monkeypatch.setattr(lesson, 'ROOT', tmp_path)
    monkeypatch.setattr(lesson, 'OUT', tmp_path / 'lesson')
    monkeypatch.setattr(lesson.trainer, 'build_training_records',
                        lambda state, seed: [{'id': f'row-{seed}', 'text': 'x'}])
    monkeypatch.setattr(lesson, 'ledger_sha', lambda: 'ledger')
    state = {'tokenizer_sha256': 'tokenizer'}
    correct = lesson.write_fingerprint(state, False)
    control = lesson.write_fingerprint(state, True)
    fingerprint = json.loads(correct.read_text())
    assert fingerprint['seeds'] == list(lesson.SEEDS)
    assert fingerprint['steps'] == lesson.STEPS and fingerprint['lam'] == lesson.LAM
    assert fingerprint['random_labels'] is False
    assert json.loads(control.read_text())['random_labels'] is True
    assert set(fingerprint['records_by_seed']) == {str(seed) for seed in lesson.SEEDS}
    with pytest.raises(FileExistsError):
        lesson.write_fingerprint(state, False)


def test_contrastive_provenance_satisfies_fixed_gate_evaluator():
    from mentra.artifacts.language import weights_digest
    model = restore_model(_state())
    fingerprint = {
        'parent_ledger_sha256': 'parent',
        'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer',
        'steps': 300,
        'lam': 0.5,
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'records_by_seed': {'27182': {'sha256': 'records'}},
    }
    checkpoint = {'provenance': {
        'seed': 27182, 'arm': 'correct', 'parent_ledger_sha256': 'parent',
        'training_records_sha256': 'records', 'trainer_sha256': 'trainer',
        'tokenizer_sha256': 'tokenizer', 'steps': 300, 'lam': 0.5,
        'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0,
        'weights_sha256': weights_digest(model),
    }}
    ev.verify_checkpoint_provenance(checkpoint, model, fingerprint, 27182, 'correct')
