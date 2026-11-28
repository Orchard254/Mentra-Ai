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
from category_relation_lesson import (TRAIN_NONCE as CAT_NONCE, TRAIN_FORMS, SUPERFAMILY,
                                      build_category_rows)
from binding_pathway_scan import overlap_span
import binding_exposure_audit as audit

_FIRST_FACT = re.compile(r'^(?P<a>[a-z]+) (?:is a young |is a |belongs to the |is one of the |'
                         r'is a member of the |is an example of a )(?P<c>[a-z]+)(?: group)?\.$')
_QUERY_START = re.compile(r'^(.*?\.) (?:Is|Does) ')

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
    """Receipt-verified category rows, deduplicated by passage.

    Category lessons emit a yes/no pair with the SAME passage. Keeping both would leak an
    identical passage across probe partitions, so only the verified `yes` row is kept per passage.
    The label category appears only AFTER the queried subject in the full prompt, so probing the
    subject's second occurrence cannot trivially read the answer from a future token.
    """
    receipts = audit.build_exposure()['receipts']
    by_passage: dict[str, dict] = {}
    for row in build_category_rows(CAT_NONCE, TRAIN_FORMS, 'train', SEED, 1200):
        if receipts.get(row['id']) != row['sha256']:
            continue
        first, answer = row['text'].split('\n')
        if answer.strip().rstrip('.') != 'yes':
            continue
        query = _QUERY_START.match(first)
        fact = _FIRST_FACT.match(query.group(1)) if query else None
        if fact is None or fact['c'] not in SUPERFAMILY:
            continue
        passage = query.group(1)
        by_passage[passage] = {'passage': passage, 'prompt': first + '\n',
                               'subject': fact['a'], 'label': SUPERFAMILY[fact['c']],
                               'id': row['id'], 'sha256': row['sha256']}
    return list(by_passage.values())


def balance_rows(rows: list[dict]) -> list[dict]:
    """Downsample to the smallest class so the chance baseline is 1/n_classes."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row['label']].append(row)
    size = min(len(group) for group in by_label.values())
    balanced = []
    for label in sorted(by_label):
        group = by_label[label][:]
        random.Random(SEED + len(label)).shuffle(group)
        balanced.extend(group[:size])
    random.Random(SEED).shuffle(balanced)
    return balanced


def split_subjects(rows: list[dict]) -> tuple[set[str], set[str]]:
    subjects = sorted({row['subject'] for row in rows})
    random.Random(SEED).shuffle(subjects)
    cut = int(len(subjects) * TRAIN_FRACTION)
    return set(subjects[:cut]), set(subjects[cut:])


@torch.no_grad()
def capture(model, tok, prompts: list[str], layer: int, subjects: list[str] | None = None) -> np.ndarray:
    """Capture at the queried subject's SECOND occurrence, after the passage has been processed."""
    vectors = []
    for index, prompt in enumerate(prompts):
        ids = [1, *tok.encode(prompt)]
        tokens = torch.tensor([ids], dtype=torch.long)
        if subjects is None:
            position = len(ids) - 1
        else:
            span = overlap_span(tok, prompt, subjects[index], True)
            if span is None:
                raise AssertionError(f'second subject span not found: {subjects[index]}')
            position = span[0]
        captured = {}

        def hook(module, inputs, output):
            captured['value'] = output[0, position, :].detach().clone()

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


def per_class_recall(predictions: np.ndarray, labels: np.ndarray, classes: int) -> list[float]:
    """Recall: of the examples whose TRUE class is i, the fraction predicted as i."""
    return [float(np.mean(predictions[labels == i] == i)) if np.any(labels == i) else 0.0
            for i in range(classes)]


def evaluate(model, tok, train_rows: list[dict], test_rows: list[dict],
             layer: int, shuffle_labels: bool, label_field: str = 'label') -> dict:
    classes = sorted({row[label_field] for row in train_rows + test_rows})
    index = {name: i for i, name in enumerate(classes)}

    def indices(rows):
        return np.asarray([index[row[label_field]] for row in rows])

    train_indices = indices(train_rows)
    train_y = np.eye(len(classes))[train_indices]
    permutation = list(range(len(train_rows)))
    if shuffle_labels:
        random.Random(SEED + layer).shuffle(permutation)
        train_y = train_y[permutation]
    train_x = capture(model, tok, [row['prompt'] for row in train_rows], layer,
                      [row['subject'] for row in train_rows])
    test_x = capture(model, tok, [row['prompt'] for row in test_rows], layer,
                     [row['subject'] for row in test_rows])
    logits = ridge_probe(train_x, train_y, test_x)
    predictions = logits.argmax(axis=1)
    test_labels = indices(test_rows)
    return {'accuracy': round(accuracy(logits, test_labels), 4),
            'per_class_recall': [round(value, 4) for value in
                                 per_class_recall(predictions, test_labels, len(classes))],
            'shuffle_permutation': permutation if shuffle_labels else None,
            'prompts_sample': [row['passage'] for row in test_rows[:10]]}


def majority_baseline(test_rows: list[dict], label_field: str = 'label') -> float:
    counts: dict[str, int] = {}
    for row in test_rows:
        counts[row[label_field]] = counts.get(row[label_field], 0) + 1
    return round(max(counts.values()) / len(test_rows), 4) if test_rows else 1.0


def adjudicate(layers: dict, baseline: float) -> dict:
    positive_ok = any(v['identity_accuracy'] >= POSITIVE_BAR for v in layers.values())
    shuffle_ok = all(v['shuffle_accuracy'] <= min(SHUFFLE_BAR, baseline + 0.05)
                     for v in layers.values())
    if not positive_ok or not shuffle_ok:
        return {'verdict': 'INSTRUMENT_INVALID'}
    best = max(layers.items(), key=lambda kv: kv[1]['relation_accuracy'])
    margin = round(best[1]['relation_accuracy'] - max(baseline, best[1]['shuffle_accuracy']), 4)
    if margin > DETECT_MARGIN:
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

    rows = balance_rows(load_rows())
    train_subjects, test_subjects = split_subjects(rows)
    train = [row for row in rows if row['subject'] in train_subjects]
    test = [row for row in rows if row['subject'] in test_subjects]
    if not train or not test or train_subjects & test_subjects:
        raise AssertionError('subject-disjoint split failed')
    print(f'rows={len(rows)} train={len(train)} test={len(test)} '
          f'subjects={len(train_subjects)}/{len(test_subjects)}', flush=True)

    result = {'schema': 'representation-probe-v1', 'accepted_weights': ledger['weights_sha256'],
              'checkpoint_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'probe_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'data_source': 'category_relation_lesson TRAIN rows (amendment from three-hop)',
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
        result['layers'][str(layer)] = {
            'relation_accuracy': relation['accuracy'],
            'relation_per_class_recall': relation['per_class_recall'],
            'shuffle_accuracy': shuffled['accuracy'],
            'shuffle_permutation': shuffled['shuffle_permutation'],
            'identity_accuracy': identity['accuracy'],
            'identity_per_class_recall': identity['per_class_recall'],
            'test_prompts_sample': relation['prompts_sample'],
        }
        print(f'L{layer} relation={relation["accuracy"]:.4f} '
              f'shuffle={shuffled["accuracy"]:.4f} identity={identity["accuracy"]:.4f}',
              flush=True)

    baseline = majority_baseline(test)
    result['majority_baseline'] = baseline
    result.update(adjudicate(result['layers'], baseline))
    out = ROOT / 'output/representation-probe'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f"verdict={result['verdict']}", flush=True)


if __name__ == '__main__':
    main()
