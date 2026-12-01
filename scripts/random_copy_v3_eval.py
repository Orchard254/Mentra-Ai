"""Evaluate the random-string copy test v3.

Measures:
1. Training reproduction (sample of train rows).
2. Transfer Type A: unseen strings, held-out phrasing.
3. Transfer Type B: longer strings (6-8), held-out phrasing.
4. Transfer Type C: seen strings, held-out phrasing (phrasing generalization).
5. Character retention.

No training, no checkpoint change. Read-only evaluation only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

DATA = ROOT / 'datasets/curricula/random_copy_v3'

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.tokenization.byte_level import ByteLevelTokenizer, sample_bytes


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def exact_match_single(model, tokenizer, prompt: str, expected: str) -> tuple[bool, str]:
    out = sample_bytes(model, tokenizer, prompt, max_new_tokens=12, greedy=True)
    got = tokenizer.decode(out['token_ids'], errors='replace')
    got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
    return got.strip() == expected.strip(), got.strip()


def extract_phrasing_key(prompt: str, expected: str) -> str:
    """Extract a normalized phrasing key from the prompt."""
    # Remove the expected string from the prompt to get the template
    key = prompt.replace(expected, '{w}').strip()
    return key


def evaluate_rows(model, tokenizer, rows: list[dict]) -> dict:
    hits = 0
    total = 0
    per_phrasing = defaultdict(lambda: {'hits': 0, 'total': 0})
    error_analysis = defaultdict(lambda: {'single_char': 0, 'multi_char': 0, 'positions': defaultdict(int)})
    
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        hit, got = exact_match_single(model, tokenizer, prompt, expected)
        
        phrasing_key = extract_phrasing_key(prompt, expected)
        
        per_phrasing[phrasing_key]['hits'] += int(hit)
        per_phrasing[phrasing_key]['total'] += 1
        hits += int(hit)
        total += 1
        
        if not hit:
            # Error analysis: count character differences
            if len(got) == len(expected):
                diffs = sum(1 for a, b in zip(got, expected) if a != b)
                if diffs == 1:
                    error_analysis[phrasing_key]['single_char'] += 1
                    # Find position of the single error
                    for i, (a, b) in enumerate(zip(got, expected)):
                        if a != b:
                            error_analysis[phrasing_key]['positions'][i] += 1
                            break
                else:
                    error_analysis[phrasing_key]['multi_char'] += 1
            else:
                error_analysis[phrasing_key]['multi_char'] += 1
    
    # Build per-phrasing summary
    phrasing_results = {}
    for key, data in sorted(per_phrasing.items()):
        phrasing_results[key] = {
            'accuracy': round(data['hits'] / max(data['total'], 1), 4),
            'hits': data['hits'],
            'total': data['total'],
        }
    
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'per_phrasing': phrasing_results,
        'error_analysis': {
            k: {
                'single_char': v['single_char'],
                'multi_char': v['multi_char'],
                'positions': dict(v['positions']),
            }
            for k, v in error_analysis.items()
        },
    }


def evaluate_retention(model, tokenizer, rows: list[dict]) -> dict:
    hits = 0
    total = 0
    per_char = {}
    failed_items = []
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        hit, got = exact_match_single(model, tokenizer, prompt, expected)
        entry = per_char.setdefault(ch, {'hits': 0, 'total': 0})
        entry['hits'] += int(hit)
        entry['total'] += 1
        hits += int(hit)
        total += 1
        if not hit:
            failed_items.append({
                'prompt': prompt.strip(),
                'expected': expected.strip(),
                'got': got,
            })
    all_pass = all(d['hits'] == d['total'] for d in per_char.values())
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'per_char_pass': all_pass,
        'failed_items': failed_items,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt

    state = load(ckpt)
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(state))
    model = restore_model(state)

    dev_rows = load_rows(DATA / 'development.jsonl')
    # Categorize by family_id prefix
    type_a = [r for r in dev_rows if 'unseen' in r.get('family_id', '')]
    type_b = [r for r in dev_rows if 'longer' in r.get('family_id', '')]
    type_c = [r for r in dev_rows if 'seenhp' in r.get('family_id', '')]

    # Sample 200 train rows for reproduction check
    train_rows = load_rows(DATA / 'train.jsonl')
    random.seed(42)
    sample_train = random.sample(train_rows, 200)

    result = {
        'checkpoint': str(ckpt),
        'weights': state['weights_sha256'],
        'train_reproduction (200 sample)': evaluate_rows(model, tokenizer, sample_train),
        'transfer_type_a (unseen strings, held-out phrasing)': evaluate_rows(model, tokenizer, type_a),
        'transfer_type_b (longer strings, held-out phrasing)': evaluate_rows(model, tokenizer, type_b),
        'transfer_type_c (seen strings, held-out phrasing)': evaluate_rows(model, tokenizer, type_c),
    }

    # Retention
    char_alpha = load_rows(ROOT / 'datasets/curricula/character_alpha/train.jsonl') + \
                 load_rows(ROOT / 'datasets/curricula/character_alpha/development.jsonl')
    result['retention'] = evaluate_retention(model, tokenizer, char_alpha)

    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()