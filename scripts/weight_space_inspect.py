"""Read-only inspection for weight-space programming.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md (Read-only inspection stage).
Uses the corrected final-token capture from the multi-subject probe. No edit, no training,
no candidate weights and no ledger write.
"""
from __future__ import annotations

import hashlib
import json
import os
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
from representation_probe import accuracy, majority_baseline, per_class_recall, ridge_probe
import multisubject_probe as mp
import weight_space_exam_calibration as exam

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
EXAM_FORM = 'F1'
LAYERS = (0, 1, 2, 3)
VERIFIED = ('mammal', 'bird', 'amphibian', 'tree', 'tool')
SELECTED = 'reptile'
SELECTED_CATEGORY = (SELECTED,)
SHUFFLE_TRIALS = 4
SHUFFLE_BAR = 0.05


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspection_cases(categories: tuple[str, ...], variants: tuple[str, ...]) -> list[dict]:
    """Prompts with balanced true/wrong group questions; answer word absent from statement."""
    cases = []
    for category in categories:
        for variant in variants:
            template = exam.FORMS[EXAM_FORM][variant]
            for row in exam.calibration_rows(category, template, variant):
                prompt = '\n'.join(row['text'].splitlines()[:-1]) + '\n'
                question = prompt.splitlines()[-1]
                asked = question.split(' the ')[-1].rstrip(' group?')
                cases.append({'prompt': prompt, 'subject': row['text'].splitlines()[0].split(' is ')[0],
                              'label': asked, 'category': category, 'variant': variant})
    by_label = defaultdict(list)
    for case in cases:
        by_label[case['label']].append(case)
    size = min(len(group) for group in by_label.values())
    return [case for label in sorted(by_label) for case in by_label[label][:size]]


def probe_layer(model, tok, train, verified, selected, layer: int) -> dict:
    classes = sorted({case['label'] for case in train + verified + selected})
    index = {name: i for i, name in enumerate(classes)}
    labels = np.asarray([index[case['label']] for case in train])
    vectors, lengths = mp.capture_final(model, tok, [c['prompt'] for c in train], layer,
                                        [c['subject'] for c in train])
    result = {}
    for name, rows in (('verified', verified), ('selected', selected)):
        test_x, _ = mp.capture_final(model, tok, [c['prompt'] for c in rows], layer,
                                     [c['subject'] for c in rows])
        logits = ridge_probe(vectors, np.eye(len(classes))[labels], test_x)
        target = np.asarray([index[c['label']] for c in rows])
        predictions = logits.argmax(axis=1)
        result[name] = {'accuracy': round(accuracy(logits, target), 4),
                        'recall': [round(v, 4) for v in
                                   per_class_recall(predictions, target, len(classes))],
                        'n': len(rows), 'baseline': majority_baseline(rows)}
    shuffles = []
    for trial in range(SHUFFLE_TRIALS):
        rng = np.random.default_rng(27182 + 100 * layer + trial)
        shuffled = labels[rng.permutation(len(labels))]
        test_x, _ = mp.capture_final(model, tok, [c['prompt'] for c in verified], layer,
                                     [c['subject'] for c in verified])
        logits = ridge_probe(vectors, np.eye(len(classes))[shuffled], test_x)
        target = np.asarray([index[c['label']] for c in verified])
        shuffles.append(round(accuracy(logits, target), 4))
    result['shuffle_accuracy'] = round(float(np.mean(shuffles)), 4)
    result['shuffle_trials'] = shuffles
    result['classes'] = classes
    result['subject_token_lengths'] = sorted(set(lengths))
    return result


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-inspection' / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    temporary = out / 'result.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    target = out / 'result.json'
    os.replace(temporary, target)
    return target


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS:
        raise AssertionError('ledger weights mismatch')
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    if file_sha256(path) != ledger['checkpoint_sha256']:
        raise AssertionError('checkpoint file SHA mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    train_cases = inspection_cases(VERIFIED + SELECTED_CATEGORY, ('trained', 'held'))
    verified_test = inspection_cases(VERIFIED, ('held',))
    selected_test = inspection_cases(SELECTED_CATEGORY, ('trained', 'held'))
    mp._CAPTURE_CACHE.clear()
    layers = {}
    for layer in LAYERS:
        layers[str(layer)] = probe_layer(model, tokenizer, train_cases,
                                         verified_test, selected_test, layer)
        print(f"L{layer} verified={layers[str(layer)]['verified']['accuracy']} "
              f"selected={layers[str(layer)]['selected']['accuracy']} "
              f"shuffle={layers[str(layer)]['shuffle_accuracy']}", flush=True)
        mp._CAPTURE_CACHE.clear()

    instrument_ok = any(value['verified']['accuracy'] >= 0.90 for value in layers.values())
    selected_absent = all(value['selected']['accuracy'] <=
                          value['selected']['baseline'] + SHUFFLE_BAR for value in layers.values())
    controls_ok = all(value['shuffle_accuracy'] <=
                      value['verified']['baseline'] + 0.05 for value in layers.values())
    eligible = instrument_ok and selected_absent and controls_ok
    result = {
        'schema': 'weight-space-inspection-v1', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tokenizer.sha256,
        'exam_form': 'F1', 'verified_categories': list(VERIFIED),
        'selected_category': list(SELECTED_CATEGORY), 'layers': layers,
        'instrument_ok': instrument_ok, 'selected_absent': selected_absent,
        'controls_ok': controls_ok, 'edit_eligible': eligible,
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('weight_space_inspect', 'multisubject_probe',
                               'weight_space_exam_calibration', 'representation_probe')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f'instrument_ok={instrument_ok} selected_absent={selected_absent} '
          f'controls_ok={controls_ok} edit_eligible={eligible}', flush=True)
    print('edit=NOT_PERMITTED_inspection_only', flush=True)


if __name__ == '__main__':
    main()
