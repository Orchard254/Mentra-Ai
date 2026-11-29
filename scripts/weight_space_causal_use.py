"""Read-only causal-use test at L1 final prompt token.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md (Causal-use test).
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
from category_relation_lesson import DEV_NONCE
import weight_space_exam_calibration as exam

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
EXAM_FORM = 'F1'
LAYER = 1
TRUE_FAMILY = 'animal'
OTHER_FAMILY = 'plant'
SOURCE_SELECTED = 'reptile'
SOURCE_POSITIVE = 'mammal'
SOURCE_NEGATIVE = 'tree'
FLIP_BAR = 0.90
CONTROL_BAR = 0.10


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_for(subject: str, category: str, family: str, variant: str) -> str:
    return exam.FORMS[EXAM_FORM][variant].format(s=subject, c=category, q=family)


def encode(model, tok, prompt: str) -> torch.Tensor:
    return torch.tensor([[1, *tok.encode(prompt)]], dtype=torch.long)


def next_logits(model, tok, prompt: str, source=None) -> torch.Tensor:
    ids = encode(model, tok, prompt)
    position = ids.shape[1] - 1
    if source is None:
        with torch.no_grad():
            return model(ids)[0][0, -1]
    vector = source.to(next(model.parameters()).dtype)
    box = {}

    def hook(module, inputs, output):
        patched = output.clone()
        patched[0, position, :] = vector
        box['output'] = patched
        return patched

    handle = model.blocks[LAYER].register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(ids)[0][0, -1]
    finally:
        handle.remove()
    return logits


def capture(model, tok, prompt: str) -> torch.Tensor:
    ids = encode(model, tok, prompt)
    position = ids.shape[1] - 1
    box = {}

    def hook(module, inputs, output):
        box['vector'] = output[0, position, :].detach().clone()
        return output

    handle = model.blocks[LAYER].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(ids)
    finally:
        handle.remove()
    return box['vector']


def condition_stats(model, tok, yes_id: int, no_id: int, source_category: str,
                    source_family: str, target_category: str, target_family: str,
                    shuffle: bool = False) -> dict:
    flips, deltas = 0, []
    for index, subject in enumerate(DEV_NONCE):
        for variant in ('trained', 'held'):
            source_subject = DEV_NONCE[(index + 7) % len(DEV_NONCE)] if shuffle else subject
            source = prompt_for(source_subject, source_category, source_family, variant)
            target = prompt_for(subject, target_category, target_family, variant)
            vector = capture(model, tok, source)
            before = next_logits(model, tok, target)
            after = next_logits(model, tok, target, vector)
            before_diff = float(before[yes_id] - before[no_id])
            after_diff = float(after[yes_id] - after[no_id])
            deltas.append(round(after_diff - before_diff, 4))
            flips += int(after_diff > 0 and before_diff <= 0)
    count = len(deltas)
    return {'pairs': count, 'flips': flips, 'flip_rate': round(flips / count, 4),
            'mean_delta': round(sum(deltas) / count, 4)}


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-causal-use' / f'{stamp}-{uuid.uuid4().hex[:12]}'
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
    if yes_id == no_id:
        raise AssertionError('yes/no answer tokens are not distinct')

    conditions = {
        'positive': condition_stats(model, tok, yes_id, no_id, SOURCE_POSITIVE, TRUE_FAMILY,
                                    SOURCE_NEGATIVE, TRUE_FAMILY),
        'selected': condition_stats(model, tok, yes_id, no_id, SOURCE_SELECTED, TRUE_FAMILY,
                                    SOURCE_NEGATIVE, TRUE_FAMILY),
        'shuffle': condition_stats(model, tok, yes_id, no_id, SOURCE_SELECTED, TRUE_FAMILY,
                                   SOURCE_NEGATIVE, TRUE_FAMILY, shuffle=True),
        'random_mapping': condition_stats(model, tok, yes_id, no_id, SOURCE_SELECTED, OTHER_FAMILY,
                                          SOURCE_NEGATIVE, OTHER_FAMILY),
    }
    for name, stats in conditions.items():
        print(f'{name} flip_rate={stats["flip_rate"]} mean_delta={stats["mean_delta"]}', flush=True)
    gates = {'positive>=0.90': conditions['positive']['flip_rate'] >= FLIP_BAR,
             'selected>=0.90': conditions['selected']['flip_rate'] >= FLIP_BAR,
             'shuffle<=0.10': conditions['shuffle']['flip_rate'] <= CONTROL_BAR,
             'random_mapping<=0.10': conditions['random_mapping']['flip_rate'] <= CONTROL_BAR}
    result = {
        'schema': 'weight-space-causal-use-v1', 'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tok.sha256,
        'position': {'layer': LAYER, 'token': 'last_prompt'}, 'exam_form': EXAM_FORM,
        'answer_tokens': {'yes': yes_id, 'no': no_id}, 'conditions': conditions, 'gates': gates,
        'verdict': 'SUPPORTS_USE' if all(gates.values()) else 'DOES_NOT_SUPPORT_USE',
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('weight_space_causal_use', 'weight_space_exam_calibration')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f"verdict={result['verdict']}", flush=True)
    print('edit=NOT_PERMITTED_causal_test_only', flush=True)


if __name__ == '__main__':
    main()
