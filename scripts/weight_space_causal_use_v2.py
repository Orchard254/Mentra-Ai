"""Corrected read-only causal-use test with eligibility and candidate validation.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md (Corrected causal-use test).
No weight edit, no training, no candidate checkpoint, no ledger write.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from binding_pathway_scan import overlap_span
from category_relation_lesson import DEV_NONCE
from weight_space_inspect_disjoint import capture
import weight_space_causal_use as first

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
LAYERS = (0, 1, 2, 3)
POSITIONS = ('subject', 'category', 'last')
MIN_ELIGIBLE = 10
GATE = 0.90
CONTROL_GATE = 0.10
SPLIT = 8


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flip_stats(pairs: list[tuple[float, float]]) -> dict:
    eligible = sum(1 for before, _ in pairs if before <= 0)
    flips = sum(1 for before, after in pairs if before <= 0 and after > 0)
    rate = round(flips / eligible, 4) if eligible else 0.0
    mean_delta = round(sum(after - before for before, after in pairs) / len(pairs), 4) if pairs else 0.0
    return {'pairs': len(pairs), 'eligible': eligible, 'flips': flips,
            'flip_rate': rate, 'mean_delta': mean_delta}


def position_index(tok, prompt: str, value: str, position: str) -> int:
    ids = [1, *tok.encode(prompt)]
    if position == 'subject':
        span = overlap_span(tok, prompt, value, True)
    elif position == 'category':
        span = overlap_span(tok, prompt, value, False)
    else:
        span = None
    return len(ids) - 1 if span is None else span[0] + span[1] - 1


def answer_logits(model, tok, prompt: str, layer: int, position: str, value: str,
                  vector=None) -> torch.Tensor:
    ids = torch.tensor([[1, *tok.encode(prompt)]], dtype=torch.long)
    place = position_index(tok, prompt, value, position)
    if vector is None:
        with torch.no_grad():
            return model(ids)[0][0, -1]
    patched = torch.as_tensor(vector, dtype=next(model.parameters()).dtype)
    box = {}

    def hook(module, inputs, output):
        changed = output.clone()
        changed[0, place, :] = patched
        box['out'] = changed
        return changed

    handle = model.blocks[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(ids)[0][0, -1]
    finally:
        handle.remove()
    return logits


def evaluate(model, tok, yes: int, no: int, subjects, source_category: str,
             source_family: str, target_category: str, target_family: str,
             layer: int, position: str, shuffle: bool = False) -> dict:
    pairs = []
    for index, subject in enumerate(subjects):
        for variant in ('trained', 'held'):
            source_subject = subjects[(index + 3) % len(subjects)] if shuffle else subject
            source = first.prompt_for(source_subject, source_category, source_family, variant) + '\n'
            target = first.prompt_for(subject, target_category, target_family, variant) + '\n'
            source_value = (source_subject if position == 'subject' else
                            source_category if position == 'category' else '')
            target_value = (subject if position == 'subject' else
                            target_category if position == 'category' else '')
            vector = capture(model, tok, [source], layer, [source_value], position)[0]
            before = answer_logits(model, tok, target, layer, position, target_value)
            after = answer_logits(model, tok, target, layer, position, target_value, vector)
            pairs.append((float(before[yes] - before[no]), float(after[yes] - after[no])))
    return flip_stats(pairs)


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-causal-use-v2' / f'{stamp}-{uuid.uuid4().hex[:12]}'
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
    yes_id, no_id = tok.encode('yes.')[0], tok.encode('no.')[0]
    validation_subjects, final_subjects = list(DEV_NONCE[:SPLIT]), list(DEV_NONCE[SPLIT:])
    assert set(validation_subjects).isdisjoint(final_subjects)

    candidates = []
    for layer in LAYERS:
        for position in POSITIONS:
            stats = evaluate(model, tok, yes_id, no_id, validation_subjects,
                             'mammal', 'animal', 'tree', 'animal', layer, position)
            candidates.append({'layer': layer, 'position': position, **stats})
    eligible_candidates = [c for c in candidates if c['eligible'] >= MIN_ELIGIBLE]
    chosen = max(eligible_candidates, key=lambda c: c['flip_rate']) if eligible_candidates else None
    if chosen and chosen['flip_rate'] < GATE:
        chosen = None
    print('validation_candidates=' + json.dumps(candidates, sort_keys=True), flush=True)
    print('chosen=' + json.dumps(chosen, sort_keys=True), flush=True)

    final = {}
    if chosen:
        final = {
            'positive': evaluate(model, tok, yes_id, no_id, final_subjects,
                                 'mammal', 'animal', 'tree', 'animal',
                                 chosen['layer'], chosen['position']),
            'selected': evaluate(model, tok, yes_id, no_id, final_subjects,
                                 'reptile', 'animal', 'tree', 'animal',
                                 chosen['layer'], chosen['position']),
            'shuffle': evaluate(model, tok, yes_id, no_id, final_subjects,
                                'reptile', 'animal', 'tree', 'animal',
                                chosen['layer'], chosen['position'], shuffle=True),
            'random_mapping': evaluate(model, tok, yes_id, no_id, final_subjects,
                                       'reptile', 'plant', 'tree', 'plant',
                                       chosen['layer'], chosen['position']),
        }
        for name, stats in final.items():
            print(f'{name} ' + json.dumps(stats, sort_keys=True), flush=True)
    gates = {'positive': bool(final) and final['positive']['eligible'] >= MIN_ELIGIBLE and
             final['positive']['flip_rate'] >= GATE,
             'selected': bool(final) and final['selected']['eligible'] >= MIN_ELIGIBLE and
             final['selected']['flip_rate'] >= GATE,
             'shuffle': bool(final) and final['shuffle']['flip_rate'] <= CONTROL_GATE,
             'random_mapping': bool(final) and final['random_mapping']['flip_rate'] <= CONTROL_GATE}
    verdict = 'NO_VALIDATED_INTERVENTION' if chosen is None else (
        'SUPPORTS_USE' if all(gates.values()) else 'DOES_NOT_SUPPORT_USE')
    result = {
        'schema': 'weight-space-causal-use-v2', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tok.sha256,
        'subject_split': {'validation': len(validation_subjects), 'final': len(final_subjects)},
        'answer_tokens': {'yes': yes_id, 'no': no_id}, 'min_eligible': MIN_ELIGIBLE,
        'gate': GATE, 'control_gate': CONTROL_GATE, 'candidates': candidates, 'chosen': chosen,
        'final': final, 'gates': gates, 'verdict': verdict,
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('weight_space_causal_use_v2', 'weight_space_causal_use',
                               'weight_space_inspect_disjoint')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f'verdict={verdict}', flush=True)
    print('edit=NOT_PERMITTED_causal_test_only', flush=True)


if __name__ == '__main__':
    main()
