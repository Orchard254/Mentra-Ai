"""Subject-disjoint read-only inspection for weight-space programming.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md (Subject-disjoint inspection).
No edit, no training, no candidate weights and no ledger write.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from binding_pathway_scan import overlap_span
from category_relation_lesson import DEV_NONCE, SUPERFAMILY, TRAIN_NONCE
from representation_probe import accuracy, majority_baseline, ridge_probe
import weight_space_exam_calibration as exam

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
EXAM_FORM = 'F1'
LAYERS = (0, 1, 2, 3)
POSITIONS = ('subject', 'category', 'last')
VERIFIED = ('mammal', 'bird', 'amphibian', 'tree', 'tool')
SELECTED = 'reptile'
CONTROL = 'mammal'
CONTROL_BAR = 0.90
SHUFFLE_TRIALS = 4
SEED = 27182


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_rows(subjects, categories, variants=('trained', 'held')) -> list[dict]:
    """F1 prompts with balanced true/wrong group labels; no answer word in statement."""
    by_label = defaultdict(list)
    for category in categories:
        superfamily = SUPERFAMILY[category]
        alternatives = sorted(name for name in set(SUPERFAMILY.values()) if name != superfamily)
        for variant in variants:
            template = exam.FORMS[EXAM_FORM][variant]
            for index, subject in enumerate(subjects):
                for answer, asked in (('yes', superfamily),
                                      ('no', alternatives[index % len(alternatives)])):
                    prompt = template.format(s=subject, c=category, q=asked)
                    by_label[asked].append({'prompt': prompt, 'subject': subject,
                                            'category': category, 'label': asked})
    size = min(len(group) for group in by_label.values())
    return [row for label in sorted(by_label) for row in by_label[label][:size]]


def capture(model, tok, prompts, layer: int, values, position: str) -> np.ndarray:
    """Batched capture at the final token of the requested span, never its first token."""
    vectors = []
    for begin in range(0, len(prompts), 32):
        chunk, targets = prompts[begin:begin + 32], values[begin:begin + 32]
        sequences, positions = [], []
        for prompt, target in zip(chunk, targets):
            ids = [1, *tok.encode(prompt)]
            if position == 'subject':
                span = overlap_span(tok, prompt, target, True)
            elif position == 'category':
                span = overlap_span(tok, prompt, target, False)
            else:
                span = None
            positions.append(len(ids) - 1 if span is None else span[0] + span[1] - 1)
            sequences.append(ids)
        width = max(len(seq) for seq in sequences)
        rows = torch.tensor([seq + [0] * (width - len(seq)) for seq in sequences], dtype=torch.long)
        positions_tensor = torch.tensor(positions)
        box = {}
        def hook(module, inputs, output):
            box['value'] = output[torch.arange(len(sequences)), positions_tensor, :].detach().clone()
        handle = model.blocks[layer].register_forward_hook(hook)
        try: model(rows)
        finally: handle.remove()
        vectors.extend(box['value'].cpu().numpy())
    return np.asarray(vectors)


def fit_readout(model, tok, train, layer: int, position: str, test,
                trials: int = 0) -> dict:
    classes = sorted({row['label'] for row in train + test})
    index = {name: i for i, name in enumerate(classes)}
    labels = np.asarray([index[row['label']] for row in train])
    values = [row['subject'] if position == 'subject' else
              row['category'] if position == 'category' else '' for row in train]
    train_x = capture(model, tok, [row['prompt'] for row in train], layer, values, position)
    test_values = [row['subject'] if position == 'subject' else
                   row['category'] if position == 'category' else '' for row in test]
    test_x = capture(model, tok, [row['prompt'] for row in test], layer, test_values, position)
    onehot = np.eye(len(classes))[labels]
    target = np.asarray([index[row['label']] for row in test])
    logits = ridge_probe(train_x, onehot, test_x)
    result = {'accuracy': round(accuracy(logits, target), 4),
              'baseline': majority_baseline(test), 'n': len(test)}
    if trials:
        shuffles = []
        for trial in range(trials):
            rng = np.random.default_rng(SEED + 100 * layer + trial)
            permuted = onehot[rng.permutation(len(labels))]
            shuffles.append(round(accuracy(ridge_probe(train_x, permuted, test_x), target), 4))
        result['shuffle_accuracy'] = round(float(np.mean(shuffles)), 4)
        result['shuffle_trials'] = shuffles
    return result


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-inspection-disjoint' / f'{stamp}-{uuid.uuid4().hex[:12]}'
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
    tokenizer = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    subjects = sorted(set(TRAIN_NONCE))
    random.Random(SEED).shuffle(subjects)
    train_subjects, validation_subjects = subjects[:18], subjects[18:]
    assert not set(train_subjects) & set(validation_subjects)
    assert not set(TRAIN_NONCE) & set(DEV_NONCE)
    validation_train = build_rows(train_subjects, (CONTROL,))
    validation_test = build_rows(validation_subjects, (CONTROL,))

    candidates = []
    for position in POSITIONS:
        for layer in LAYERS:
            score = fit_readout(model, tokenizer, validation_train, layer, position,
                                validation_test)['accuracy']
            candidates.append({'position': position, 'layer': layer, 'accuracy': score})
    qualified = [candidate for candidate in candidates if candidate['accuracy'] >= CONTROL_BAR]
    chosen = max(qualified, key=lambda c: c['accuracy']) if qualified else None
    print('validation_best=' + json.dumps(max(candidates, key=lambda c: c['accuracy'])), flush=True)
    if chosen is None:
        print('instrument=NO_QUALIFYING_POSITION', flush=True)

    final = {}
    if chosen is not None:
        all_train = build_rows(TRAIN_NONCE, VERIFIED + (SELECTED,))
        verified_test = build_rows(DEV_NONCE, VERIFIED)
        selected_test = build_rows(DEV_NONCE, (SELECTED,))
        final['verified'] = fit_readout(model, tokenizer, all_train, chosen['layer'],
                                        chosen['position'], verified_test, SHUFFLE_TRIALS)
        final['selected'] = fit_readout(model, tokenizer, all_train, chosen['layer'],
                                        chosen['position'], selected_test)
        print(f"unseen_verified={final['verified']['accuracy']} "
              f"unseen_selected={final['selected']['accuracy']} "
              f"shuffle={final['verified'].get('shuffle_accuracy')}", flush=True)
    verified_ok = bool(final) and final['verified']['accuracy'] >= CONTROL_BAR
    selected_absent = bool(final) and final['selected']['accuracy'] <= final['selected']['baseline'] + 0.05
    controls_ok = bool(final) and final['verified'].get('shuffle_accuracy', 1) <= final['verified']['baseline'] + 0.05
    result = {
        'schema': 'weight-space-inspection-disjoint-v1',
        'accepted_weights': ledger['weights_sha256'], 'checkpoint_file_sha256': file_sha256(path),
        'tokenizer_sha256': tokenizer.sha256, 'exam_form': EXAM_FORM,
        'subject_split': {'train': len(train_subjects), 'validation': len(validation_subjects),
                          'final_unseen': len(DEV_NONCE)},
        'verified_categories': list(VERIFIED), 'selected_category': SELECTED,
        'candidates': candidates, 'chosen': chosen, 'final': final,
        'instrument_ok': verified_ok, 'selected_absent': selected_absent,
        'controls_ok': controls_ok, 'edit_eligible': verified_ok and selected_absent and controls_ok,
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('weight_space_inspect_disjoint', 'binding_pathway_scan',
                               'weight_space_exam_calibration', 'representation_probe')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f"edit_eligible={result['edit_eligible']}", flush=True)
    print('edit=NOT_PERMITTED_inspection_only', flush=True)


if __name__ == '__main__':
    main()
