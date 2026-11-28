"""Read-only multi-subject binding probe on the accepted student.

Preregistered in research/MULTISUBJECT_PROBE_PLAN.md (Amendments 1-3).
No training, promotion or checkpoint modification.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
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
from representation_probe import ridge_probe, accuracy, per_class_recall, majority_baseline
import binding_exposure_audit as audit
from three_hop_lesson import TRAIN_NONCE, TRAIN_THIRD, build_3hop_rows, build_3hop_broken

SEED = 27182
LAYERS = (0, 1, 2, 3)
ALPHA = 1.0
POSITIVE_BAR = 0.90
RELATION_POSITIVE_BAR = 0.90
PER_SUBJECT = 18
COMPETITORS_PER_FACT = 6
SHUFFLE_TRIALS = 8
SPLIT_SEEDS = (27182, 99001, 424242)
BOOTSTRAP = 600
EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
_CAPTURE_CACHE: dict = {}
CATEGORY = re.compile(r'^(?P<a>[a-z]+) (?:is a young |is a |belongs to the |is one of the |'
                      r'is a member of the |is an example of a )(?P<c>[a-z]+)(?: group)?\.$')
THIRD_FACT = re.compile(r'The ([a-z]+) (?:is in|belongs to|is a member of) the ([a-z]+) group\.')


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_taxonomy(exposure: dict) -> dict[str, str]:
    """Category->superfamily facts actually present in receipt-verified TRAIN rows."""
    rows = (build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', audit.LESSON_SEED, 3000)
            + build_3hop_broken(TRAIN_NONCE, 'train', audit.LESSON_SEED, 2000))
    receipts, mapping = exposure['receipts'], {}
    for row in rows:
        if receipts.get(row['id']) != row['sha256']: continue
        for category, superfamily in THIRD_FACT.findall(row['text']):
            if category in mapping and mapping[category] != superfamily: raise AssertionError('contradictory mapping')
            mapping[category] = superfamily
    if not mapping: raise AssertionError('no verified category->superfamily facts')
    return mapping


def load_facts(taxonomy: dict[str, str]) -> list[dict]:
    """Receipt-verified subject->category facts whose taxonomy mapping was taught."""
    from representation_probe import load_rows as raw_rows
    facts = []
    for row in raw_rows():
        category = CATEGORY.match(row['passage'])
        if category and category['c'] in taxonomy:
            facts.append({**row, 'category': category['c'], 'label': taxonomy[category['c']]})
    if not facts: raise AssertionError('no facts with a verified taxonomy mapping')
    return facts


def stratified_half(cases: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Every eligible subject appears in BOTH halves of the identity control."""
    by_subject: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        by_subject[case['subject']].append(index)
    rng = random.Random(seed)
    first, second = [], []
    for subject, indices in by_subject.items():
        if len(indices) < 2: continue
        indices = indices[:]
        rng.shuffle(indices)
        cut = len(indices) // 2
        first.extend(indices[:cut])
        second.extend(indices[cut:])
    rng.shuffle(first)
    rng.shuffle(second)
    return [cases[i] for i in first], [cases[i] for i in second]


def subject_halves(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Disjoint SUBJECT halves: whole subjects go to selection or evaluation."""
    subjects = sorted({row['subject'] for row in rows})
    random.Random(seed).shuffle(subjects)
    cut = len(subjects) // 2
    first, second = set(subjects[:cut]), set(subjects[cut:])
    return ([r for r in rows if r['subject'] in first], [r for r in rows if r['subject'] in second])


def build_cases(facts: list[dict], balance: bool = True, seed: int = SEED) -> list[dict]:
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for fact in facts:
        by_subject[fact['subject']].append(fact)
    subjects = sorted(by_subject)
    rng = random.Random(seed)
    rng.shuffle(subjects)
    cut = int(len(subjects) * 0.8)
    train_subjects, test_subjects = set(subjects[:cut]), set(subjects[cut:])
    cases = []
    for subject in subjects:
        split = 'train' if subject in train_subjects else 'test'
        allowed = train_subjects if split == 'train' else test_subjects
        for fact in by_subject[subject][:PER_SUBJECT]:
            others = [row for row in facts if row['subject'] in allowed
                      and row['subject'] != subject and row['label'] != fact['label']]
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
    seen, unique = set(), []
    for case in cases:
        if case['prompt'] in seen:
            continue
        seen.add(case['prompt'])
        unique.append(case)
    cases = unique
    if not balance:
        return cases
    balanced = []
    for split in ('train', 'test'):
        by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for case in (c for c in cases if c['split'] == split):
            by_group[(case['position'], case['label'])].append(case)
        if not by_group:
            continue
        size = min(len(group) for group in by_group.values())
        for key in sorted(by_group):
            group = by_group[key][:]
            random.Random(f'{seed}:{key[0]}:{key[1]}').shuffle(group)
            balanced.extend(group[:size])
    return balanced


def capture_final(model, tok, prompts: list[str], layer: int, subjects: list[str]):
    """Capture the FINAL token of the subject's second occurrence, cached and batched."""
    key = (layer, tuple(prompts), tuple(subjects))
    if key in _CAPTURE_CACHE: return _CAPTURE_CACHE[key]
    vectors, lengths = [], []
    for begin in range(0, len(prompts), 32):
        chunk = prompts[begin:begin + 32]
        spans, sequences = [], []
        for prompt, subject in zip(chunk, subjects[begin:begin + 32]):
            span = overlap_span(tok, prompt, subject, True)
            if span is None: raise AssertionError(f'second subject span not found: {subject}')
            spans.append(span); sequences.append([1, *tok.encode(prompt)])
        lengths.extend(span[1] for span in spans)
        positions = torch.tensor([span[0] + span[1] - 1 for span in spans])
        width = max(len(sequence) for sequence in sequences)
        rows = torch.tensor([s + [0] * (width - len(s)) for s in sequences], dtype=torch.long)
        captured = {}
        def hook(module, inputs, output):
            captured['value'] = output[torch.arange(len(spans)), positions, :].detach().clone()
        handle = model.blocks[layer].register_forward_hook(hook)
        try: model(rows)
        finally: handle.remove()
        vectors.extend(captured['value'].cpu().numpy())
    _CAPTURE_CACHE[key] = (np.asarray(vectors), lengths)
    return _CAPTURE_CACHE[key]


def probe(model, tok, train, test, layer: int, shuffle: bool = False,
          identity: bool = False, shuffle_seed: int | None = None) -> dict:
    field = 'subject' if identity else 'label'
    classes = sorted({row[field] for row in train + test})
    index = {name: i for i, name in enumerate(classes)}
    onehot = np.eye(len(classes))[np.asarray([index[row[field]] for row in train])]
    order = list(range(len(train)))
    if shuffle:
        random.Random(SEED + layer if shuffle_seed is None else shuffle_seed).shuffle(order)
        onehot = onehot[order]
    train_x, lengths = capture_final(model, tok, [r['prompt'] for r in train], layer, [r['subject'] for r in train])
    test_x, _ = capture_final(model, tok, [r['prompt'] for r in test], layer, [r['subject'] for r in test])
    logits = ridge_probe(train_x, onehot, test_x)
    predictions = logits.argmax(axis=1)
    target = np.asarray([index[row[field]] for row in test])
    result = {'accuracy': round(accuracy(logits, target), 4),
              'recall': [round(v, 4) for v in per_class_recall(predictions, target, len(classes))],
              'classes': classes, 'subject_token_lengths': sorted(set(lengths)),
              'predictions': [int(v) for v in predictions], 'competing_accuracy': None,
              'prompts_sample': [row['prompt'] for row in test[:4]]}
    if identity:
        return result
    competing = np.asarray([index[row['competitor_label']] for row in test])
    result['competing_accuracy'] = round(float(np.mean(predictions == competing)), 4)
    return result


def per_subject(rows: list[dict], predictions: list[int], classes: list[str]) -> dict[str, float]:
    by_subject: dict[str, list[bool]] = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        by_subject[row['subject']].append(classes[prediction] == row['label'])
    return {subject: round(float(np.mean(values)), 4) for subject, values in sorted(by_subject.items())}


def clustered_ci(values: list[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(BOOTSTRAP))
    return [round(means[int(BOOTSTRAP * .025)], 4), round(means[int(BOOTSTRAP * .975) - 1], 4)]


def relation_positive(model, tok, facts: list[dict], layer: int) -> dict:
    """Directly taught subject->category relation, same final-token readout."""
    labels = sorted({fact['category'] for fact in facts})
    rows = [{'prompt': f"{f['passage']} Is {f['subject']} a {f['category']}?\n",
             'subject': f['subject'], 'label': f['category'],
             'competitor_label': next((n for n in labels if n != f['category']), f['category']),
             'split': 'train'} for f in facts]
    train, test = stratified_half(rows, SEED + 500 + layer)
    result = probe(model, tok, train, test, layer)
    return {'accuracy': result['accuracy'], 'classes': result['classes'], 'n_train': len(train), 'n_test': len(test)}


def adjudicate(layers: dict, baseline: float) -> dict:
    if not any(value['identity_accuracy'] >= POSITIVE_BAR for value in layers.values()):
        return {'verdict': 'INSTRUMENT_INVALID'}
    if any(value['shuffle_accuracy'] > baseline + 0.05 for value in layers.values()):
        return {'verdict': 'INSTRUMENT_INVALID'}
    best = max(layers.items(), key=lambda kv: kv[1]['queried_accuracy'])
    margin = round(best[1]['queried_accuracy'] - baseline, 4)
    specific = best[1]['competing_accuracy'] is not None and best[1]['competing_accuracy'] <= baseline + 0.05
    if margin > 0.10 and specific:
        return {'verdict': 'SUBJECT_INDEXED_BINDING_DETECTED', 'best_layer': best[0], 'margin': margin}
    if margin <= 0.05: return {'verdict': 'NO_SUBJECT_INDEXED_CODE', 'best_layer': best[0], 'margin': margin}
    return {'verdict': 'INCONCLUSIVE', 'best_layer': best[0], 'margin': margin}


def position_specific(layers: dict, baseline: float) -> bool:
    best = max(layers.items(), key=lambda kv: kv[1]['queried_accuracy'])
    positions = best[1].get('per_position', {})
    if set(positions) != {'first', 'second'}: return False
    return all(stats['queried_accuracy'] > baseline + 0.10 and
               stats['competing_accuracy'] <= baseline + 0.05 for stats in positions.values())


def run_split(model, tok, facts: list[dict], seed: int) -> dict:
    _CAPTURE_CACHE.clear()
    cases = build_cases(facts, balance=True, seed=seed)
    all_cases = build_cases(facts, balance=False, seed=seed)
    train = [case for case in cases if case['split'] == 'train']
    test = [case for case in cases if case['split'] == 'test']
    if not train or not test:
        raise AssertionError('empty split')
    if {(c['fact_id'], c['competitor_id']) for c in train} & \
       {(c['fact_id'], c['competitor_id']) for c in test}:
        raise AssertionError('fact pair crosses partitions')
    baseline = majority_baseline(test)
    selection, evaluation = subject_halves(test, seed + 700)
    if not selection or not evaluation:
        raise AssertionError('layer-selection and evaluation subjects must both be non-empty')
    layers = {}
    for layer in LAYERS:
        queried = probe(model, tok, train, evaluation, layer)
        selected = probe(model, tok, train, selection, layer)['accuracy']
        shuffles = [probe(model, tok, train, evaluation, layer, shuffle=True,
                          shuffle_seed=seed + 1000 * layer + trial)['accuracy']
                    for trial in range(SHUFFLE_TRIALS)]
        identity_train, identity_test = stratified_half(all_cases, seed + 100 + layer)
        identity = probe(model, tok, identity_train, identity_test, layer, identity=True)
        positions = {}
        for position in ('first', 'second'):
            position_eval = [c for c in evaluation if c['position'] == position]
            stats = probe(model, tok, [c for c in train if c['position'] == position],
                          position_eval, layer)
            positions[position] = {'queried_accuracy': stats['accuracy'],
                                   'competing_accuracy': stats['competing_accuracy'],
                                   'test_n': len(position_eval)}
        cross = {}
        for source, target in (('first', 'second'), ('second', 'first')):
            cross[f'{source}_to_{target}'] = probe(
                model, tok, [c for c in train if c['position'] == source],
                [c for c in evaluation if c['position'] == target], layer)['accuracy']
        subjects = per_subject(evaluation, queried['predictions'], queried['classes'])
        layers[str(layer)] = {
            'queried_accuracy': queried['accuracy'],
            'selection_accuracy': selected,
            'competing_accuracy': queried['competing_accuracy'],
            'shuffle_accuracy': round(float(np.mean(shuffles)), 4), 'shuffle_trials': shuffles,
            'identity_accuracy': identity['accuracy'],
            'per_position': positions, 'cross_position': cross,
            'per_subject_accuracy': subjects,
            'subject_clustered_ci': clustered_ci(list(subjects.values()), seed + layer),
            'relation_positive': relation_positive(model, tok, facts, layer),
            'classes': queried['classes'],
            'subject_token_lengths': queried['subject_token_lengths']}
    best_layer = max(layers, key=lambda key: layers[key]['selection_accuracy'])
    selected = {best_layer: layers[best_layer]}
    verdict = adjudicate(selected, baseline)
    positional_ok = position_specific(selected, baseline)
    relation_ok = layers[best_layer]['relation_positive']['accuracy'] >= RELATION_POSITIVE_BAR
    if verdict['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED' and not positional_ok:
        verdict['verdict'] = 'POSITION_CONFOUNDED'
    if verdict['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED' and not relation_ok:
        verdict['verdict'] = 'INSTRUMENT_INVALID'
    return {'split_seed': seed, 'baseline': baseline, 'case_counts': {
                'balanced': len(cases), 'train': len(train), 'test': len(test),
                'selection': len(selection), 'evaluation': len(evaluation),
                'full_pool': len(all_cases),
                'test_by_position': {p: sum(c['position'] == p for c in test)
                                     for p in ('first', 'second')}},
            'layer_selected_on_validation': best_layer, 'layers': layers,
            'position_gate_passed': positional_ok, 'verdict': verdict['verdict']}


def write_artifact(result: dict) -> Path:
    """Immutable, unique, atomically written result directory."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/multisubject-probe' / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    target = out / 'result.json'
    temporary = out / 'result.json.tmp'
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, target)
    return target


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS:
        raise AssertionError('ledger weights mismatch')
    path = Path(ledger['checkpoint'])
    path = ROOT / path if not path.is_absolute() else path
    if file_sha256(path) != ledger['checkpoint_sha256']:
        raise AssertionError('checkpoint file SHA mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tok = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    exposure = audit.build_exposure()
    taxonomy = verified_taxonomy(exposure)
    facts = load_facts(taxonomy)
    dependencies = {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                    ('multisubject_probe', 'representation_probe', 'binding_pathway_scan',
                     'binding_exposure_audit', 'category_relation_lesson', 'three_hop_lesson')}
    result = {
        'schema': 'multisubject-probe-v3', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tok.sha256,
        'accepted_checkpoint_sha256': ledger['checkpoint_sha256'],
        'exposure_sha256': exposure['exposure_sha256'],
        'verified_taxonomy': taxonomy,
        'dependency_sha256': dependencies, 'seed': SEED, 'alpha': ALPHA,
        'layers_tested': list(LAYERS), 'split_seeds': list(SPLIT_SEEDS),
        'case_manifest_sha256': hashlib.sha256(json.dumps(
            sorted(build_cases(facts, balance=False), key=lambda c: c['prompt']),
            sort_keys=True).encode()).hexdigest(),
        'splits': {}}
    for seed in SPLIT_SEEDS:
        split = run_split(model, tok, facts, seed)
        result['splits'][str(seed)] = split
        print(f"split={seed} cases={split['case_counts']['balanced']} "
              f"test={split['case_counts']['test']} baseline={split['baseline']}", flush=True)
        for layer in LAYERS:
            stats = split['layers'][str(layer)]
            print(f"split={seed} L{layer} q={stats['queried_accuracy']} "
                  f"select={stats['selection_accuracy']} comp={stats['competing_accuracy']} "
                  f"shuffle={stats['shuffle_accuracy']} identity={stats['identity_accuracy']} "
                  f"first={stats['per_position']['first']['queried_accuracy']} "
                  f"second={stats['per_position']['second']['queried_accuracy']} "
                  f"cross={stats['cross_position']} relation={stats['relation_positive']['accuracy']}",
                  flush=True)
        print(f"split={seed} selected={split['layer_selected_on_validation']} "
              f"positional_ok={split['position_gate_passed']} verdict={split['verdict']}", flush=True)
    passed = sum(split['verdict'] == 'SUBJECT_INDEXED_BINDING_DETECTED'
                 for split in result['splits'].values())
    result['detected_splits'] = passed
    result['verdict'] = ('SUBJECT_INDEXED_BINDING_DETECTED' if passed == len(SPLIT_SEEDS)
                         else 'NOT_ESTABLISHED')
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f"verdict={result['verdict']} detected_splits={passed}/{len(SPLIT_SEEDS)}", flush=True)


if __name__ == '__main__':
    main()
