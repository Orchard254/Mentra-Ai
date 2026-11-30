"""Evaluate the V1 character-sequence pilot.

Measures:
1. Exact-match accuracy: Is the entire output correct?
2. Order accuracy: Are characters in the requested positions?
3. Length accuracy: Does output contain exactly the requested number of characters?
4. Repetition accuracy: Are repeated characters preserved?
5. Held-out sequence transfer: Can Mentra reproduce sequences not in training?
6. Prompt transfer: Can Mentra respond to unseen instruction phrasings?
7. Character retention: Does Mentra still generate all 26 lowercase characters?

No training, no checkpoint change. Read-only evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.data.documents import load_documents
from mentra.tokenization.bpe import ByteBPE
from mentra.tokenization.byte_level import ByteLevelTokenizer, sample_bytes


ACCEPTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
DATA = ROOT / 'datasets/curricula/character_sequences'
CHAR_ALPHA_DATA = ROOT / 'datasets/curricula/character_alpha'


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def exact_match_single(model, tokenizer, prompt: str, expected: str) -> bool:
    """Run sample_bytes on a prompt and check if generated text matches expected exactly."""
    out = sample_bytes(model, tokenizer, prompt, max_new_tokens=10, greedy=True)
    got = tokenizer.decode(out['token_ids'], errors='replace')
    got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
    return got == expected


def evaluate_exact_match(model, tokenizer, rows: list[dict]) -> dict:
    """Evaluate exact-match accuracy on character-sequence rows."""
    hits = 0
    total = 0
    per_seq = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        seq = expected.strip()
        hit = exact_match_single(model, tokenizer, prompt, expected)
        hits += int(hit)
        total += 1
        per_seq.setdefault(seq, []).append(hit)

    all_seqs_pass = all(all(hits_list) for hits_list in per_seq.values())
    failing = [
        {'seq': seq, 'results': results}
        for seq, results in per_seq.items()
        if not all(results)
    ]

    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'all_seqs_pass': all_seqs_pass,
        'per_seq': {seq: {'all_pass': all(h), 'results': h} for seq, h in per_seq.items()},
        'failing_examples': failing,
    }


def evaluate_order_accuracy(model, tokenizer, rows: list[dict]) -> dict:
    """Evaluate order accuracy: characters in correct positions."""
    hits = 0
    total = 0
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=10, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
        # Compare character by character up to min length
        match_count = sum(1 for a, b in zip(got, expected) if a == b)
        total += len(expected)
        hits += match_count
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
    }


def evaluate_length_accuracy(model, tokenizer, rows: list[dict]) -> dict:
    """Evaluate length accuracy: output length matches expected length."""
    hits = 0
    total = 0
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=10, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
        if len(got) == len(expected):
            hits += 1
        total += 1
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
    }


def evaluate_repetition_accuracy(model, tokenizer, rows: list[dict]) -> dict:
    """Evaluate repetition accuracy: repeated characters preserved."""
    hits = 0
    total = 0
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        # Only evaluate rows with repeated characters
        if len(set(expected.strip())) == len(expected.strip()):
            continue  # No repeats in this sequence
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=10, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
        # Check each character count matches
        from collections import Counter
        expected_counts = Counter(expected.strip())
        got_counts = Counter(got.strip())
        if expected_counts == got_counts:
            hits += 1
        total += 1
    if total == 0:
        return {'accuracy': 1.0, 'hits': 0, 'total': 0, 'note': 'no repeated-char rows'}
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
    }


def evaluate_retention(model, tokenizer, rows: list[dict]) -> dict:
    """Test character retention: can Mentra still generate all 26 lowercase characters?

    Uses character-alpha training and development rows to check for regression
    after sequence training. Each character is evaluated on every example it appears
    in - not just the last example per character.
    """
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
    """Verify checkpoint derives from accepted c91a3c2d… weights."""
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

    # Verify checkpoint lineage
    checkpoint_verification = verify_checkpoint_lineage(state)

    # Load data
    train_rows = load_rows(DATA / 'train.jsonl')
    dev_rows = load_rows(DATA / 'development.jsonl')
    retention_rows = load_rows(CHAR_ALPHA_DATA / 'train.jsonl') + load_rows(CHAR_ALPHA_DATA / 'development.jsonl')

    # 1. Exact-match accuracy on training sequences
    exact_match = evaluate_exact_match(model, tokenizer, train_rows)

    # 2. Held-out sequence transfer
    heldout_transfer = evaluate_exact_match(model, tokenizer, dev_rows[:40])  # First 40 are sequences

    # 3. Prompt transfer (unseen instruction templates)
    prompt_transfer = evaluate_exact_match(model, tokenizer, dev_rows[40:])  # Last 20 are prompt transfer

    # 4. Order accuracy
    order_acc = evaluate_order_accuracy(model, tokenizer, dev_rows[:40])

    # 5. Length accuracy
    length_acc = evaluate_length_accuracy(model, tokenizer, dev_rows[:40])

    # 6. Repetition accuracy
    repetition_acc = evaluate_repetition_accuracy(model, tokenizer, dev_rows[:40])

    # 7. Character retention
    retention = evaluate_retention(model, tokenizer, retention_rows)

    # Completion gate
    completion_gate = {
        'training_exact_match': exact_match['accuracy'] >= 0.90,
        'heldout_transfer': heldout_transfer['accuracy'] >= 0.90,
        'prompt_transfer': prompt_transfer['accuracy'] >= 0.90,
        'order_accuracy': order_acc['accuracy'] >= 0.90,
        'length_accuracy': length_acc['accuracy'] >= 0.95,
        'repetition_accuracy': repetition_acc['accuracy'] >= 0.90,
        'character_retention': retention['accuracy'] >= 0.90 and retention['per_char_pass'],
        'real_beats_control': None,  # Filled when control arm evaluated
    }
    completion_gate['all_passed'] = all(
        v for v in completion_gate.values() if v is not None
    )

    result = {
        'lesson_id': 'V1/character-sequences',
        'checkpoint_file': str(ckpt),
        'checkpoint_verification': checkpoint_verification,
        'exact_match': exact_match,
        'sequence_transfer': heldout_transfer,
        'prompt_transfer': prompt_transfer,
        'order_accuracy': order_acc,
        'length_accuracy': length_acc,
        'repetition_accuracy': repetition_acc,
        'retention': retention,
        'completion_gate': completion_gate,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
