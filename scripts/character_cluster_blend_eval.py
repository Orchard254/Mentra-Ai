"""Evaluate the Mentra 2.3 cluster & digraph blending pilot.

Measures:
1. Training reproduction: Can Mentra blend clusters/digraphs with rimes?
2. Transfer: Can Mentra respond to unseen phrasings (new clusters/rimes/reversed)?
3. Character retention: Can Mentra still generate all 26 lowercase letters?

No training, no checkpoint change. Read-only evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.tokenization.byte_level import ByteLevelTokenizer, sample_bytes


ACCEPTED_WEIGHTS = 'cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4'
DATA = ROOT / 'datasets/curricula/character_cluster_blend'
CHAR_ALPHA_DATA = ROOT / 'datasets/curricula/character_alpha'


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def exact_match_single(model, tokenizer, prompt: str, expected: str) -> bool:
    out = sample_bytes(model, tokenizer, prompt, max_new_tokens=8, greedy=True)
    got = tokenizer.decode(out['token_ids'], errors='replace')
    got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
    return got.strip() == expected.strip()


def evaluate_exact_match(model, tokenizer, rows: list[dict]) -> dict:
    hits = 0
    total = 0
    per_answer = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        hit = exact_match_single(model, tokenizer, prompt, expected)
        hits += int(hit)
        total += 1
        entry = per_answer.setdefault(expected, {'hits': 0, 'total': 0})
        entry['hits'] += int(hit)
        entry['total'] += 1

    per_answer_summary = {}
    all_pass = True
    for a, data in per_answer.items():
        acc = data['hits'] / max(data['total'], 1)
        per_answer_summary[a] = {
            'accuracy': round(acc, 4),
            'hits': data['hits'],
            'total': data['total'],
            'all_pass': data['hits'] == data['total'],
        }
        if data['hits'] != data['total']:
            all_pass = False

    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'all_pass': hits == total,
        'per_answer': per_answer_summary,
        'all_answers_pass': all_pass,
    }


def evaluate_retention(model, tokenizer, rows: list[dict]) -> dict:
    hits = 0
    total = 0
    per_char = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        hit = exact_match_single(model, tokenizer, prompt, expected)
        entry = per_char.setdefault(ch, {'hits': 0, 'total': 0, 'results': []})
        entry['results'].append(hit)
        entry['hits'] += int(hit)
        entry['total'] += 1
        hits += int(hit)
        total += 1

    per_char_pass = {}
    all_chars_pass = True
    for ch, data in per_char.items():
        char_acc = data['hits'] / max(data['total'], 1)
        per_char_pass[ch] = {
            'accuracy': round(char_acc, 4),
            'hits': data['hits'],
            'total': data['total'],
            'all_pass': data['hits'] == data['total'],
        }
        if data['hits'] != data['total']:
            all_chars_pass = False
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'per_char': per_char_pass,
        'per_char_pass': all_chars_pass,
        'missing': [ch for ch, data in per_char.items() if data['hits'] != data['total']],
    }


def verify_checkpoint_lineage(state: dict) -> dict:
    current_sha = state['weights_sha256']
    visited = set()
    current_state = state
    found_accepted = False
    chain_length = 0
    parent_chain = []

    while current_state and current_sha not in visited:
        visited.add(current_sha)
        chain_length += 1

        if current_state.get('weights_sha256') != current_sha:
            raise ValueError(
                f'Checkpoint weight hash mismatch at chain position {chain_length}: '
                f'declared {current_sha}, actual {current_state.get("weights_sha256")}'
            )

        parent_chain.append({
            'weights_sha256': current_sha,
            'lesson_id': current_state.get('lesson_id', 'unknown'),
        })

        if current_sha == ACCEPTED_WEIGHTS:
            found_accepted = True
            break

        parent = current_state.get('parent', {})
        parent_sha = parent.get('weights_sha256', '')
        if not parent_sha:
            break

        try:
            parent_path = Path(parent.get('path', ''))
            if not parent_path.is_absolute():
                parent_path = ROOT / parent_path
            parent_state = load(parent_path)
        except Exception as exc:
            raise ValueError(
                f'Cannot load parent checkpoint at {parent_path}: {exc}'
            ) from exc

        if parent_state.get('weights_sha256') != parent_sha:
            raise ValueError(
                f'Parent weight hash mismatch: child declared {parent_sha}, '
                f'parent actual {parent_state.get("weights_sha256")}'
            )

        current_sha = parent_sha
        current_state = parent_state

    if not found_accepted:
        raise ValueError(
            f'Checkpoint lineage does not trace to accepted weights {ACCEPTED_WEIGHTS}. '
            f'Chain length: {chain_length}'
        )

    return {
        'accepted_weights': ACCEPTED_WEIGHTS,
        'checkpoint_weights': state['weights_sha256'],
        'lineage_verified': True,
        'chain_length': chain_length,
        'parent_chain': parent_chain,
        'lesson_id': state.get('lesson_id', 'unknown'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True, help='Path to trained checkpoint .pt file')
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt

    state = load(ckpt)
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(state))
    model = restore_model(state)

    checkpoint_verification = verify_checkpoint_lineage(state)

    train_rows = load_rows(DATA / 'train.jsonl')
    dev_rows = load_rows(DATA / 'development.jsonl')
    retention_rows = (load_rows(CHAR_ALPHA_DATA / 'train.jsonl') +
                      load_rows(CHAR_ALPHA_DATA / 'development.jsonl'))

    training = evaluate_exact_match(model, tokenizer, train_rows)
    transfer = evaluate_exact_match(model, tokenizer, dev_rows)
    retention = evaluate_retention(model, tokenizer, retention_rows)

    completion_gate = {
        'training_reproduction': training['accuracy'] >= 0.90,
        'transfer': transfer['accuracy'] >= 0.90,
        'retention': retention['accuracy'] >= 0.90 and retention['per_char_pass'],
    }
    completion_gate['all_passed'] = all(completion_gate.values())

    result = {
        'lesson_id': 'V1/character-cluster-blend',
        'checkpoint_file': str(ckpt),
        'checkpoint_verification': checkpoint_verification,
        'training_reproduction': training,
        'transfer': transfer,
        'retention': retention,
        'completion_gate': completion_gate,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()