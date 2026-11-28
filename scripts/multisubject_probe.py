"""Read-only multi-subject binding probe on the accepted student.

Preregistered in research/MULTISUBJECT_PROBE_PLAN.md. No training or promotion.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from representation_probe import (load_rows, capture, ridge_probe, accuracy,
                                   per_class_recall, majority_baseline)

SEED = 27182
LAYERS = (0, 1, 2, 3)
ALPHA = 1.0
POSITIVE_BAR = 0.90
PER_SUBJECT = 18
COMPETITORS_PER_FACT = 6
SHUFFLE_TRIALS = 8
EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'


def stratified_half(cases: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Split so every subject with >=2 cases appears in BOTH halves of the identity control."""
    by_subject: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        by_subject[case['subject']].append(index)
    rng = random.Random(seed)
    first, second = [], []
    for subject, indices in by_subject.items():
        if len(indices) < 2:
            continue
        indices = indices[:]
        rng.shuffle(indices)
        cut = len(indices) // 2
        first.extend(indices[:cut])
        second.extend(indices[cut:])
    rng.shuffle(first)
    rng.shuffle(second)
    return [cases[i] for i in first], [cases[i] for i in second]


def build_cases(facts: list[dict], balance: bool = True) -> list[dict]:
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for fact in facts:
        by_subject[fact['subject']].append(fact)
    subjects = sorted(by_subject)
    rng = random.Random(SEED)
    rng.shuffle(subjects)
    cut = int(len(subjects) * 0.8)
    train_subjects, test_subjects = set(subjects[:cut]), set(subjects[cut:])

    cases = []
    for subject in subjects:
        split = 'train' if subject in train_subjects else 'test'
        # Competitor facts come from the SAME split, so held-out passages never appear
        # as context in probe training cases.
        allowed = train_subjects if split == 'train' else test_subjects
        for fact in by_subject[subject][:PER_SUBJECT]:
            others = [row for row in facts
                      if row['subject'] in allowed and row['subject'] != subject
                      and row['label'] != fact['label']]
            if not others:
                continue
            start = rng.randrange(len(others))
            for offset in range(COMPETITORS_PER_FACT):
                competitor = others[(start + offset) % len(others)]
                for position, passages in (('first', (fact['passage'], competitor['passage'])),
                                           ('second', (competitor['passage'], fact['passage']))):
                    prompt = (f"{passages[0]} {passages[1]} "
                              f"Is {subject} in the {fact['label']} group?\n")
                    cases.append({'prompt': prompt, 'subject': subject, 'label': fact['label'],
                                  'competitor_label': competitor['label'], 'split': split,
                                  'position': position, 'fact_id': fact['id'],
                                  'competitor_id': competitor['id']})
    seen_prompts: set[str] = set()
    unique_cases = []
    for case in cases:
        if case['prompt'] in seen_prompts:
            continue
        seen_prompts.add(case['prompt'])
        unique_cases.append(case)
    cases = unique_cases
    if not balance:
        return cases
    balanced = []
    for split in ('train', 'test'):
        subset = [case for case in cases if case['split'] == split]
        # Balance by (position, superfamily): each order must be independently balanced,
        # otherwise a single-position effect could be averaged into a false positive.
        by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for case in subset:
            by_group[(case['position'], case['label'])].append(case)
        if len(by_group) < 2:
            continue
        size = min(len(group) for group in by_group.values())
        for key in sorted(by_group):
            group = by_group[key][:]
            random.Random(f'{SEED}:{key[0]}:{key[1]}').shuffle(group)
            balanced.extend(group[:size])
    return balanced


def probe(model, tok, train, test, layer: int, shuffle: bool = False,
          identity: bool = False, shuffle_seed: int | None = None) -> dict:
    field = 'subject' if identity else 'label'
    classes = sorted({row[field] for row in train + test})
    index = {name: i for i, name in enumerate(classes)}
    onehot = np.eye(len(classes))[np.asarray([index[row[field]] for row in train])]
    if shuffle:
        order = list(range(len(train)))
        random.Random(SEED + layer if shuffle_seed is None else shuffle_seed).shuffle(order)
        onehot = onehot[order]
    train_x = capture(model, tok, [row['prompt'] for row in train], layer,
                      [row['subject'] for row in train])
    test_x = capture(model, tok, [row['prompt'] for row in test], layer,
                     [row['subject'] for row in test])
    logits = ridge_probe(train_x, onehot, test_x)
    predictions = logits.argmax(axis=1)
    target = np.asarray([index[row[field]] for row in test])
    if identity:
        return {'accuracy': round(accuracy(logits, target), 4),
                'recall': [round(value, 4) for value in
                           per_class_recall(predictions, target, len(classes))],
                'competing_accuracy': None, 'prompts_sample': [row['prompt'] for row in test[:10]]}
    competing = np.asarray([index[row['competitor_label']] for row in test])
    return {'accuracy': round(accuracy(logits, target), 4),
            'recall': [round(value, 4) for value in per_class_recall(predictions, target, len(classes))],
            'competing_accuracy': round(float(np.mean(predictions == competing)), 4),
            'shuffle_order': order if shuffle else None,
            'prompts_sample': [row['prompt'] for row in test[:10]]}


def adjudicate(layers: dict, baseline: float) -> dict:
    if not any(value['identity_accuracy'] >= POSITIVE_BAR for value in layers.values()):
        return {'verdict': 'INSTRUMENT_INVALID'}
    if any(value['shuffle_accuracy'] > baseline + 0.05 for value in layers.values()):
        return {'verdict': 'INSTRUMENT_INVALID'}
    best = max(layers.items(), key=lambda kv: kv[1]['queried_accuracy'])
    margin = round(best[1]['queried_accuracy'] - baseline, 4)
    competing = best[1]['competing_accuracy']
    specific = competing is not None and competing <= baseline + 0.05
    if margin > 0.10 and specific:
        return {'verdict': 'SUBJECT_INDEXED_BINDING_DETECTED', 'best_layer': best[0],
                'margin': margin}
    if margin <= 0.05:
        return {'verdict': 'NO_SUBJECT_INDEXED_CODE', 'best_layer': best[0], 'margin': margin}
    return {'verdict': 'INCONCLUSIVE', 'best_layer': best[0], 'margin': margin}


def position_specific(layers: dict, baseline: float) -> bool:
    """Require the detected effect separately in queried-first and queried-second orders."""
    best = max(layers.items(), key=lambda kv: kv[1]['queried_accuracy'])
    per_position = best[1].get('per_position')
    if not isinstance(per_position, dict) or set(per_position) != {'first', 'second'}:
        return False
    for stats in per_position.values():
        if stats['queried_accuracy'] <= baseline + 0.10:
            return False
        if stats['competing_accuracy'] > baseline + 0.05:
            return False
    return True


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS:
        raise AssertionError('ledger weights mismatch')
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

    facts = load_rows()
    cases = build_cases(facts)  # balanced for the relation probe
    all_cases = build_cases(facts, balance=False)  # full pool for the identity control
    train = [case for case in cases if case['split'] == 'train']
    test = [case for case in cases if case['split'] == 'test']
    if not train or not test:
        raise AssertionError('empty split')
    if {(case['fact_id'], case['competitor_id']) for case in train} & \
       {(case['fact_id'], case['competitor_id']) for case in test}:
        raise AssertionError('fact pair crosses partitions')
    baseline = majority_baseline(test)
    print(f'cases={len(cases)} train={len(train)} test={len(test)} baseline={baseline}', flush=True)

    result = {'schema': 'multisubject-probe-v1', 'accepted_weights': ledger['weights_sha256'],
              'checkpoint_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'probe_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'data_source': 'category_relation_lesson TRAIN facts (receipt-verified)',
              'exposure_sha256': __import__('binding_exposure_audit').build_exposure()['exposure_sha256'],
              'seed': SEED, 'alpha': ALPHA, 'layers_tested': list(LAYERS),
              'case_counts': {'balanced': len(cases), 'train': len(train), 'test': len(test),
                              'full_pool': len(all_cases),
                              'test_by_position': {p: sum(1 for case in test
                                                          if case['position'] == p)
                                                   for p in ('first', 'second')}},
              'train_subjects': sorted({case['subject'] for case in train}),
              'test_subjects': sorted({case['subject'] for case in test}),
              'identity_half_split': len(all_cases) // 2,
              'baseline': baseline, 'layers': {}}
    for layer in LAYERS:
        queried = probe(model, tok, train, test, layer)
        shuffle_accuracies = [probe(model, tok, train, test, layer, shuffle=True,
                                    shuffle_seed=SEED + 1000 * layer + trial)['accuracy']
                              for trial in range(SHUFFLE_TRIALS)]
        shuffled = {'accuracy': round(float(np.mean(shuffle_accuracies)), 4),
                    'trials': shuffle_accuracies}
        identity_train, identity_test = stratified_half(all_cases, SEED + 100 + layer)
        identity = probe(model, tok, identity_train, identity_test, layer, identity=True)
        per_position = {}
        for position in ('first', 'second'):
            position_train = [case for case in train if case['position'] == position]
            position_test = [case for case in test if case['position'] == position]
            if not position_train or not position_test:
                raise AssertionError(f'missing positional subset: {position}')
            stats = probe(model, tok, position_train, position_test, layer)
            per_position[position] = {
                'queried_accuracy': stats['accuracy'], 'queried_recall': stats['recall'],
                'competing_accuracy': stats['competing_accuracy'], 'test_n': len(position_test)}
        result['layers'][str(layer)] = {
            'queried_accuracy': queried['accuracy'], 'queried_recall': queried['recall'],
            'competing_accuracy': queried['competing_accuracy'],
            'shuffle_accuracy': shuffled['accuracy'], 'identity_accuracy': identity['accuracy'],
            'identity_train_n': len(identity_train), 'identity_test_n': len(identity_test),
            'shuffle_trials': shuffled['trials'], 'shuffle_trial_count': SHUFFLE_TRIALS,
            'per_position': per_position, 'test_prompts_sample': queried['prompts_sample']}
        print(f'L{layer} queried={queried["accuracy"]} competing={queried["competing_accuracy"]} '
              f'shuffle={shuffled["accuracy"]} identity={identity["accuracy"]} '
              f'first={per_position["first"]["queried_accuracy"]} '
              f'second={per_position["second"]["queried_accuracy"]}', flush=True)
    positional_ok = position_specific(result['layers'], baseline)
    result['position_gate_passed'] = positional_ok
    result.update(adjudicate(result['layers'], baseline))
    if result['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED' and not positional_ok:
        result['verdict'] = 'POSITION_CONFOUNDED'
    out = ROOT / 'output/multisubject-probe'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f"verdict={result['verdict']}", flush=True)


if __name__ == '__main__':
    main()
