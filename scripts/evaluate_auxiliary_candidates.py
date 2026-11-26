"""Audit saved auxiliary binding checkpoints against the pre-registered fixed gates.

This is an audit, not an acceptance exam. It does not touch the accepted student and
does not support general-learning claims. It uses the ordinary sample() path and
reports one verdict per seed.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from mentra.artifacts.language import load, tokenizer_from_state
from mentra.evaluation.language import next_token_metrics
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.data.documents import windows
from category_relation_lesson import detailed_exam
from consolidate_lessons import load_prior_records
import auxiliary_binding_trainer as trainer
import novel_label_lesson as n

BINDING_ACCURACY_BAR = 0.90
YES_RECALL_BAR = 0.95
NO_RECALL_BAR = 0.95
CONDITION_ACCURACY_BAR = 0.90
SANITY_BAR = 0.95
SEALED_BAR = 0.95
PARENT_LETTER_DELTA_BAR = 0.40


def binding_rows(vocab, count, split='train'):
    return n.build_binding_rows(vocab, n.COMPLETE_TRAIN_FORMS, split, count, 27182)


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
    sanity_rows = binding_rows(n.FreshVocab(99991), 8, 'development')
    sealed_rows = binding_rows(n.FreshVocab(314159), 8, 'sealed')

    train_exam = detailed_exam(model, tokenizer, train_rows)
    held_exam = detailed_exam(model, tokenizer, held_rows)
    sanity_exam = detailed_exam(model, tokenizer, sanity_rows)
    sealed_exam = detailed_exam(model, tokenizer, sealed_rows)
    parent_exam = detailed_exam(parent_model, tokenizer, held_rows)

    conditions = defaultdict(list)
    for row in held_rows:
        parts = row['family'].split(':')
        condition = ':'.join(parts[2:5]) if len(parts) >= 5 else row['family']
        conditions[condition].append(row)
    condition_acc = min(
        detailed_exam(model, tokenizer, group)['exact_accuracy']
        for group in conditions.values()
    ) if conditions else 0.0

    prior_rows = load_prior_records(parent_state)
    prior_win = windows(prior_rows, tokenizer, 64, split='development')
    parent_letter = next_token_metrics(parent_model, prior_win)
    candidate_letter = next_token_metrics(model, prior_win)
    letter_delta = candidate_letter['loss'] - parent_letter['loss']

    # The plan requires all-prior retention ≥0.95. The full prior exam suite is
    # not available in this narrow research audit, so this gate fails closed.
    all_prior_retention_measured = False
    passed = (
        held_exam['exact_accuracy'] >= BINDING_ACCURACY_BAR and
        held_exam['yes_recall'] >= YES_RECALL_BAR and
        held_exam['no_recall'] >= NO_RECALL_BAR and
        condition_acc >= CONDITION_ACCURACY_BAR and
        sanity_exam['exact_accuracy'] >= SANITY_BAR and
        sealed_exam['exact_accuracy'] >= SEALED_BAR and
        all_prior_retention_measured and
        letter_delta <= PARENT_LETTER_DELTA_BAR
    )
    return {
        'path': str(path),
        'train_exact_accuracy': train_exam['exact_accuracy'],
        'held_exact_accuracy': held_exam['exact_accuracy'],
        'held_yes_recall': held_exam['yes_recall'],
        'held_no_recall': held_exam['no_recall'],
        'condition_accuracy_min': round(condition_acc, 4),
        'sanity_exact_accuracy': sanity_exam['exact_accuracy'],
        'sealed_exact_accuracy': sealed_exam['exact_accuracy'],
        'parent_held_exact_accuracy': parent_exam['exact_accuracy'],
        'parent_letter_loss': round(parent_letter['loss'], 4),
        'candidate_letter_loss': round(candidate_letter['loss'], 4),
        'letter_loss_delta': round(letter_delta, 4),
        'all_prior_retention_measured': all_prior_retention_measured,
        'pass': bool(passed),
        'status': 'PASS' if passed else 'FAIL',
        'gates': {
            'binding_accuracy>=0.90': held_exam['exact_accuracy'] >= BINDING_ACCURACY_BAR,
            'yes_recall>=0.95': held_exam['yes_recall'] >= YES_RECALL_BAR,
            'no_recall>=0.95': held_exam['no_recall'] >= NO_RECALL_BAR,
            'condition_accuracy>=0.90': condition_acc >= CONDITION_ACCURACY_BAR,
            'sanity>=0.95': sanity_exam['exact_accuracy'] >= SANITY_BAR,
            'sealed>=0.95': sealed_exam['exact_accuracy'] >= SEALED_BAR,
            'all_prior_retention>=0.95': all_prior_retention_measured,
            'letter_delta<=0.40': letter_delta <= PARENT_LETTER_DELTA_BAR,
        },
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='output/auxiliary-binding-3seed')
    args = parser.parse_args()
    out = ROOT / args.dir
    results = []
    for seed in (27182, 314159, 271831):
        result = audit_seed(out / f'seed-{seed}')
        results.append(result)
        print(json.dumps(result, sort_keys=True))
    print('seed_passes=' + str(sum(r['pass'] for r in results)))
    print('minib_verdict=' + ('PASS' if sum(r['pass'] for r in results) >= 2 else 'FAIL'))


if __name__ == '__main__':
    main()
