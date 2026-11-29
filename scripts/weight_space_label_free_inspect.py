"""Label-free relationship inspection for weight-space programming — HELD, NOT EXECUTED.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md (Corrected label-free design).
The superfamily word never appears in the prompt; the readout must infer it from the
subject's category. No edit, no training, no candidate checkpoint, no ledger write.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import DEV_NONCE, SUPERFAMILY, TRAIN_NONCE
from representation_probe import accuracy, majority_baseline, ridge_probe
from weight_space_inspect_disjoint import capture

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
LAYERS = (0, 1, 2, 3)
POSITIONS = ('subject', 'category', 'last')
VERIFIED = ('mammal', 'bird', 'amphibian', 'tree', 'flower', 'fruit', 'tool', 'garment')
SELECTED = 'reptile'
NEUTRAL_CATEGORY = 'zibble'
STATEMENTS = ('{s} is a {c}.', '{s} is classified as a {c}.', '{s} is a type of {c}.')
POSITIVE_BAR = 0.90
CONTROL_BAR = 0.05
VALIDATION_SUBJECTS = 12
SEED = 27182


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_rows(subjects, categories, lexical_control: bool = False) -> list[dict]:
    """Label-free prompts: the superfamily word never appears in the text."""
    by_label = defaultdict(list)
    for category in categories:
        label = SUPERFAMILY[category]
        for index, subject in enumerate(subjects):
            shown_category = NEUTRAL_CATEGORY if lexical_control else category
            statement = STATEMENTS[index % len(STATEMENTS)].format(s=subject, c=shown_category)
            prompt = f'Subject: {subject}. {statement}\nGroup:'
            assert label not in prompt
            by_label[label].append({'prompt': prompt, 'subject': subject,
                                    'category': shown_category, 'label': label})
    size = min(len(group) for group in by_label.values())
    return [row for label in sorted(by_label) for row in by_label[label][:size]]


def probe(model, tok, train, test, layer: int, position: str, trials: int = 0) -> dict:
    classes = sorted({row['label'] for row in train + test})
    index = {name: i for i, name in enumerate(classes)}
    labels = np.asarray([index[row['label']] for row in train])
    values = ([row['subject'] if position == 'subject' else
               row['category'] if position == 'category' else '' for row in train])
    train_x = capture(model, tok, [row['prompt'] for row in train], layer, values, position)
    test_values = ([row['subject'] if position == 'subject' else
                    row['category'] if position == 'category' else '' for row in test])
    test_x = capture(model, tok, [row['prompt'] for row in test], layer, test_values, position)
    onehot = np.eye(len(classes))[labels]
    target = np.asarray([index[row['label']] for row in test])
    logits = ridge_probe(train_x, onehot, test_x)
    result = {'accuracy': round(accuracy(logits, target), 4),
              'baseline': round(majority_baseline(test), 4), 'n': len(test)}
    if trials:
        shuffles = []
        for trial in range(trials):
            rng = np.random.default_rng(SEED + 100 * layer + trial)
            shuffles.append(round(accuracy(ridge_probe(train_x, onehot[rng.permutation(len(labels))],
                                                        test_x), target), 4))
        result['shuffle_accuracy'] = round(float(np.mean(shuffles)), 4)
    return result


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-label-free' / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    temporary = out / 'result.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    target = out / 'result.json'
    os.replace(temporary, target)
    return target


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS or file_sha256(path) != ledger['checkpoint_sha256']:
        raise AssertionError('accepted checkpoint mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    subjects = sorted(set(TRAIN_NONCE))
    random.Random(SEED).shuffle(subjects)
    train_subjects, validation_subjects = subjects[VALIDATION_SUBJECTS:], subjects[:VALIDATION_SUBJECTS]
    assert set(train_subjects).isdisjoint(validation_subjects)
    assert not set(TRAIN_NONCE) & set(DEV_NONCE)

    validation_train = build_rows(train_subjects, VERIFIED)
    validation_test = build_rows(validation_subjects, VERIFIED)
    candidates = []
    for layer in LAYERS:
        for position in POSITIONS:
            score = probe(model, tok, validation_train, validation_test, layer, position)['accuracy']
            candidates.append({'layer': layer, 'position': position, 'accuracy': score})
    qualified = [c for c in candidates if c['accuracy'] >= POSITIVE_BAR]
    chosen = max(qualified, key=lambda c: c['accuracy']) if qualified else None
    final = {}
    if chosen:
        all_train = build_rows(TRAIN_NONCE, VERIFIED + (SELECTED,))
        final = {
            'verified': probe(model, tok, all_train, build_rows(DEV_NONCE, VERIFIED),
                              chosen['layer'], chosen['position'], trials=4),
            'selected': probe(model, tok, all_train, build_rows(DEV_NONCE, (SELECTED,)),
                              chosen['layer'], chosen['position']),
            'lexical': probe(model, tok, all_train,
                             build_rows(DEV_NONCE, VERIFIED, lexical_control=True),
                             chosen['layer'], chosen['position']),
        }
    gates = {'positive': bool(final) and final['verified']['accuracy'] >= POSITIVE_BAR,
             'shuffle': bool(final) and final['verified'].get('shuffle_accuracy', 1) <=
             final['verified']['baseline'] + CONTROL_BAR,
             'lexical': bool(final) and final['lexical']['accuracy'] <=
             final['lexical']['baseline'] + CONTROL_BAR}
    result = {
        'schema': 'weight-space-label-free-v1', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tok.sha256,
        'subject_split': {'train': len(train_subjects), 'validation': len(validation_subjects),
                          'final_unseen': len(DEV_NONCE)},
        'verified_categories': list(VERIFIED), 'selected_category': SELECTED,
        'candidates': candidates, 'chosen': chosen, 'final': final, 'gates': gates,
        'verdict': 'PASS' if chosen and all(gates.values()) else 'FAIL',
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('weight_space_label_free_inspect', 'weight_space_inspect_disjoint',
                               'representation_probe')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f"verdict={result['verdict']}", flush=True)
    print('edit=NOT_PERMITTED_label_free_inspection_only', flush=True)


if __name__ == '__main__':
    main()
