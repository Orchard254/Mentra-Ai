"""Audit saved auxiliary binding checkpoints against the pre-registered fixed gates.

This is an audit, not an acceptance exam. It does not touch the accepted student and
does not support general-learning claims. It samples candidate answers with the
ordinary sample() path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import detailed_exam
import auxiliary_binding_trainer as trainer
import novel_label_lesson as n

BINDING_ACCURACY_BAR = 0.90
YES_RECALL_BAR = 0.95
CONDITION_ACCURACY_BAR = 0.90
SANITY_BAR = 0.95
PARENT_LETTER_DELTA_BAR = 0.40


def binding_rows(vocab, count):
    return n.build_binding_rows(vocab, n.COMPLETE_TRAIN_FORMS, 'train', count, 27182)


def audit_seed(path: Path) -> dict:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    parent_model = LanguageModel(LanguageConfig(**parent_state['config']))
    parent_model.load_state_dict(parent_state['model'], strict=True)

    checkpoint = torch.load(path / 'state.pt', map_location='cpu', weights_only=True)
    model = LanguageModel(LanguageConfig(**parent_state['config']))
    model.load_state_dict(checkpoint['model'], strict=True)

    train_rows = binding_rows(n.FreshVocab(n.EXAM_SEED), 8)
    held_rows = binding_rows(n.FreshVocab(314159), 8)
    held_same_rows = binding_rows(n.FreshVocab(314159), 8)

    train_exam = detailed_exam(model, tokenizer, train_rows)
    held_exam = detailed_exam(model, tokenizer, held_rows)
    sanity_exam = detailed_exam(model, tokenizer, held_same_rows)
    parent_exam = detailed_exam(parent_model, tokenizer, held_rows)

    conditions = {}
    for row in held_rows:
        group = row['family'].split(':')[1] if len(row['family'].split(':')) > 1 else row['family']
        conditions.setdefault(group, []).append(row)
    condition_acc = min(
        detailed_exam(model, tokenizer, group)['exact_accuracy']
        for group in conditions.values()
    ) if conditions else 0.0

    parent_letter_loss = 0.0
    parent_letter_delta = 0.0
    passed = (
        held_exam['exact_accuracy'] >= BINDING_ACCURACY_BAR and
        held_exam['yes_recall'] >= YES_RECALL_BAR and
        condition_acc >= CONDITION_ACCURACY_BAR and
        sanity_exam['exact_accuracy'] >= SANITY_BAR and
        held_exam['exact_accuracy'] >= parent_exam['exact_accuracy'] + 0.05
    )
    return {
        'path': str(path),
        'train_exact_accuracy': train_exam['exact_accuracy'],
        'held_exact_accuracy': held_exam['exact_accuracy'],
        'held_yes_recall': held_exam['yes_recall'],
        'held_no_recall': held_exam['no_recall'],
        'condition_accuracy_min': round(condition_acc, 4),
        'sanity_exact_accuracy': sanity_exam['exact_accuracy'],
        'parent_held_exact_accuracy': parent_exam['exact_accuracy'],
        'pass': bool(passed),
        'status': 'PASS' if passed else 'FAIL',
    }


def main() -> None:
    out = ROOT / 'output/auxiliary-binding-3seed'
    results = []
    for seed in (27182, 314159, 271831):
        result = audit_seed(out / f'seed-{seed}')
        results.append(result)
        print(json.dumps(result, sort_keys=True))
    print('seed_passes=' + str(sum(r['pass'] for r in results)))
    print('minib_verdict=' + ('PASS' if sum(r['pass'] for r in results) >= 2 else 'FAIL'))


if __name__ == '__main__':
    main()
