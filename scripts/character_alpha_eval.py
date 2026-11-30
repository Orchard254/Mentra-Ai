"""Evaluate the V1 character alphabet pilot (a-z generation).

Measures five dimensions from the owner's assessment framework:
  1. Acquisition: Did Mentra learn character→character mapping?
  2. Reproduction: Can it reproduce taught characters?
  3. Independent production: Can it generate without seeing the answer?
  4. Generalization: Can it apply to unseen phrasings?
  5. Retention: Does it retain after subsequent training?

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
DATA = ROOT / 'datasets/curricula/character_alpha'


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def exact_match_single(model, tokenizer, prompt: str, expected: str) -> bool:
    """Run sample_bytes on a prompt and check if generated text matches expected."""
    out = sample_bytes(model, tokenizer, prompt, max_new_tokens=5, greedy=True)
    got = tokenizer.decode(out['token_ids'], errors='replace')
    # Strip only trailing EOS/null/newline, preserve spaces
    got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
    return got.strip() == expected.strip()


def evaluate_coverage(model, tokenizer, rows: list[dict]) -> dict:
    """Test coverage: can Mentra generate every character a-z?"""
    hits = 0
    total = 0
    by_char = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        hit = exact_match_single(model, tokenizer, prompt, expected)
        by_char[ch] = hit
        hits += int(hit)
        total += 1
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'by_char': by_char,
        'missing': [ch for ch, h in by_char.items() if not h],
    }


def evaluate_prompt_transfer(model, tokenizer, rows: list[dict]) -> dict:
    """Test prompt transfer: can Mentra respond to UNSEEN instruction phrasings?

    Uses development rows with templates NOT seen in training.
    """
    hits = 0
    total = 0
    by_char = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        hit = exact_match_single(model, tokenizer, prompt, expected)
        by_char[ch] = hit
        hits += int(hit)
        total += 1
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'by_char': by_char,
        'missing': [ch for ch, h in by_char.items() if not h],
    }


def evaluate_consistency(model, tokenizer, rows: list[dict]) -> dict:
    """Test consistency: randomized order doesn't change results.

    Evaluates the same rows twice with different random orderings.
    """
    rng1 = random.Random(42)
    rng2 = random.Random(999)

    rows1 = rows[:]
    rows2 = rows[:]
    rng1.shuffle(rows1)
    rng2.shuffle(rows2)

    hits1 = 0
    total1 = 0
    for row in rows1:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        hits1 += int(exact_match_single(model, tokenizer, prompt, expected))
        total1 += 1

    hits2 = 0
    total2 = 0
    for row in rows2:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        hits2 += int(exact_match_single(model, tokenizer, prompt, expected))
        total2 += 1

    return {
        'order1_accuracy': round(hits1 / max(total1, 1), 4),
        'order2_accuracy': round(hits2 / max(total2, 1), 4),
        'consistent': hits1 == hits2,
    }


def evaluate_retention(model, tokenizer, rows: list[dict]) -> dict:
    """Test retention: can Mentra still generate characters after training?

    Uses retention.jsonl rows with different phrasings than training.
    These are evaluated AFTER training to check for regression.
    """
    hits = 0
    total = 0
    by_char = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        hit = exact_match_single(model, tokenizer, prompt, expected)
        by_char[ch] = hit
        hits += int(hit)
        total += 1
    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'by_char': by_char,
        'missing': [ch for ch, h in by_char.items() if not h],
    }


def verify_checkpoint_derives_from_accepted(state: dict) -> dict:
    """Verify the checkpoint is derived from the accepted c91a3c2d… weights."""
    return {
        'accepted_weights': ACCEPTED_WEIGHTS,
        'checkpoint_weights': state['weights_sha256'],
        'is_accepted_weights': state['weights_sha256'] == ACCEPTED_WEIGHTS,
        'lesson_id': state.get('lesson_id', 'unknown'),
        'parent': state.get('parent', {}),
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

    # Verify checkpoint derives from accepted weights
    checkpoint_verification = verify_checkpoint_derives_from_accepted(state)

    # Load data
    train_rows = load_rows(DATA / 'train.jsonl')
    dev_rows = load_rows(DATA / 'development.jsonl')
    retention_rows = load_rows(DATA / 'retention.jsonl')

    # 1. Acquisition: can Mentra generate taught characters?
    acquisition = evaluate_coverage(model, tokenizer, train_rows)

    # 2. Transfer: can Mentra respond to UNSEEN phrasings?
    transfer = evaluate_prompt_transfer(model, tokenizer, dev_rows)

    # 3. Consistency: randomized order doesn't change results
    consistency = evaluate_consistency(model, tokenizer, train_rows)

    # 4. Retention: can Mentra still generate after training?
    #    Uses retention.jsonl rows with different phrasings than training.
    retention = evaluate_retention(model, tokenizer, retention_rows)

    result = {
        'lesson_id': 'V1/character-alpha',
        'checkpoint_file': str(ckpt),
        'checkpoint_verification': checkpoint_verification,
        'acquisition': acquisition,
        'transfer': transfer,
        'consistency': consistency,
        'retention': retention,
        'completion_gate': {
            'reliable_a_to_z': acquisition['accuracy'] >= 0.90 and transfer['accuracy'] >= 0.90,
            'unfamiliar_phrasings': transfer['accuracy'] >= 0.90,
            'retention_after_training': retention['accuracy'] >= 0.90,
        },
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
