"""Read-only ridge-probe diagnostic on the accepted student's hidden states.

Preregistered in research/REPRESENTATION_PROBE_PLAN.md. No training, no promotion,
no checkpoint modification.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows
import binding_exposure_audit as audit

SEED = 27182
LAYERS = (0, 1, 2, 3)
TRAIN_FRACTION = 0.8
ALPHA = 1.0
POSITIVE_BAR = 0.90
SHUFFLE_BAR = 0.40
DETECT_MARGIN = 0.10
NO_DETECT_MARGIN = 0.05
EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'


def load_rows() -> list[dict]:
    receipts = audit.build_exposure()['receipts']
    rows = []
    for row in build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', SEED, 3000):
        if receipts.get(row['id']) != row['sha256']:
            continue
        first, answer = row['text'].split('\n')
        if answer.strip().rstrip('.') != 'yes':
            continue
        passage = first.split(' Is ')[0]
        subject = passage.split(' is a young ')[0]
        third = re.search(r'(?:is in|belongs to|is a member of) the ([a-z]+) group\.$', passage)
        if third is None:
            continue
        superfamily = third.group(1)
        rows.append({'passage': passage, 'subject': subject, 'label': superfamily,
                     'id': row['id'], 'sha256': row['sha256']})
    return rows


def split_subjects(rows: list[dict]) -> tuple[set[str], set[str]]:
    subjects = sorted({row['subject'] for row in rows})
    random.Random(SEED).shuffle(subjects)
    cut = int(len(subjects) * TRAIN_FRACTION)
    return set(subjects[:cut]), set(subjects[cut:])


@torch.no_grad()
def capture(model, tok, passages: list[str], layer: int) -> np.ndarray:
    vectors = []
    for passage in passages:
        ids = [1, *tok.encode(passage)]
        tokens = torch.tensor([ids], dtype=torch.long)
        captured = {}

        def hook(module, inputs, output):
            captured['value'] = output[0, -1, :].detach().clone()

        handle = model.blocks[layer].register_forward_hook(hook)
        try:
            model(tokens)
        finally:
            handle.remove()
        vectors.append(captured['value'].cpu().numpy())
    return np.asarray(vectors)


def ridge_probe(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    features = train_x.shape[1]
    gram = train_x.T @ train_x + ALPHA * np.eye(features)
    weights = np.linalg.solve(gram, train_x.T @ train_y)
    return test_x @ weights


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(predictions.argmax(axis=1) == labels))


def evaluate(model, tok, train_rows: list[dict], test_rows: list[dict],
             layer: int, shuffle_labels: bool, label_field: str = 'label') -> float:
    classes = sorted({row[label_field] for row in train_rows + test_rows})
    index = {name: i for i, name in enumerate(classes)}

    def encode(rows):
        return np.eye(len(classes))[np.asarray([index[row[label_field]] for row in rows])]

    train_y = encode(train_rows)
    if shuffle_labels:
        shuffled = train_y.copy()
        random.Random(SEED + layer).shuffle(shuffled)
        train_y = shuffled
    train_x = capture(model, tok, [row['passage'] for row in train_rows], layer)
    test_x = capture(model, tok, [row['passage'] for row in test_rows], layer)
    return accuracy(ridge_probe(train_x, train_y, test_x), encode(test_rows))


def adjudicate(layers: dict) -> dict:
    positive_ok = any(v['identity_accuracy'] >= POSITIVE_BAR for v in layers.values())
    shuffle_ok = all(v['shuffle_accuracy'] <= SHUFFLE_BAR for v in layers.values())
    if not positive_ok or not shuffle_ok:
        return {'verdict': 'INSTRUMENT_INVALID'}
    best = max(layers.items(), key=lambda kv: kv[1]['relation_accuracy'])
    margin = best[1]['relation_accuracy'] - best[1]['shuffle_accuracy']
    if margin >= DETECT_MARGIN:
        verdict = 'RELATION_CODE_DETECTED'
    elif margin <= NO_DETECT_MARGIN:
        verdict = 'NO_GENERALIZING_RELATION_CODE'
    else:
        verdict = 'INCONCLUSIVE'
    return {'verdict': verdict, 'best_layer': best[0], 'margin': round(margin, 4)}


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS:
        raise AssertionError('ledger weights do not match the preregistered accepted student')
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    if hashlib.sha256(path.read_bytes()).hexdigest() != ledger['checkpoint_sha256']:
        raise AssertionError('checkpoint file SHA mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    rows = load_rows()
    train_subjects, test_subjects = split_subjects(rows)
    train = [row for row in rows if row['subject'] in train_subjects]
    test = [row for row in rows if row['subject'] in test_subjects]
    if not train or not test or train_subjects & test_subjects:
        raise AssertionError('subject-disjoint split failed')
    print(f'rows={len(rows)} train={len(train)} test={len(test)} '
          f'subjects={len(train_subjects)}/{len(test_subjects)}', flush=True)

    result = {'schema': 'representation-probe-v1', 'accepted_weights': ledger['weights_sha256'],
              'seed': SEED, 'alpha': ALPHA, 'train_fraction': TRAIN_FRACTION,
              'train_subjects': sorted(train_subjects), 'test_subjects': sorted(test_subjects),
              'layers': {}}
    for layer in LAYERS:
        relation = evaluate(model, tok, train, test, layer, shuffle_labels=False)
        shuffled = evaluate(model, tok, train, test, layer, shuffle_labels=True)
        # Positive control: row-random split over the SAME subjects, identity classes.
        identity_rows = train + test
        random.Random(SEED + 100 + layer).shuffle(identity_rows)
        cut = len(identity_rows) // 2
        identity = evaluate(model, tok, identity_rows[:cut], identity_rows[cut:],
                            layer, shuffle_labels=False, label_field='subject')
        result['layers'][str(layer)] = {'relation_accuracy': round(relation, 4),
                                        'shuffle_accuracy': round(shuffled, 4),
                                        'identity_accuracy': round(identity, 4)}
        print(f'L{layer} relation={relation:.4f} shuffle={shuffled:.4f} '
              f'identity={identity:.4f}', flush=True)

    result.update(adjudicate(result['layers']))
    out = ROOT / 'output/representation-probe'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f"verdict={result['verdict']}", flush=True)


if __name__ == '__main__':
    main()
