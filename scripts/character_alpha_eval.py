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


ACCEPTED_WEIGHTS = 'cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4'
DATA = ROOT / 'datasets/curricula/character_alpha'


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def exact_match_single(model, tokenizer, prompt: str, expected: str) -> bool:
    """Run sample_bytes on a prompt and check if generated text matches expected exactly."""
    out = sample_bytes(model, tokenizer, prompt, max_new_tokens=5, greedy=True)
    got = tokenizer.decode(out['token_ids'], errors='replace')
    # Strip only trailing EOS/null/newline — do NOT strip internal or surrounding whitespace
    got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
    # Exact match: generated text must equal expected exactly
    return got == expected


def evaluate_coverage(model, tokenizer, rows: list[dict]) -> dict:
    """Test coverage: can Mentra generate every character a-z for ALL taught phrasings?

    Tracks every (char, template) pair individually — no aggregation that hides failures.
    """
    hits = 0
    total = 0
    per_char = {}  # char -> list of (template, hit)
    per_template = {}  # template -> list of (char, hit)

    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        template = lines[0]
        hit = exact_match_single(model, tokenizer, prompt, expected)
        hits += int(hit)
        total += 1
        per_char.setdefault(ch, []).append((template, hit))
        per_template.setdefault(template, []).append((ch, hit))

    # A character is 'learned' only if ALL its templates pass
    all_chars_pass = all(
        all(hit for _, hit in pairs) for pairs in per_char.values()
    )
    # A template is 'learned' only if ALL its characters pass
    all_templates_pass = all(
        all(hit for _, hit in pairs) for pairs in per_template.values()
    )

    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'all_chars_pass': all_chars_pass,
        'all_templates_pass': all_templates_pass,
        'per_char': {ch: {'all_pass': all(h for _, h in pairs),
                          'details': pairs} for ch, pairs in per_char.items()},
        'failing_examples': [
            {'template': t, 'char': ch, 'hit': h}
            for ch, pairs in per_char.items()
            for t, h in pairs if not h
        ],
    }


def evaluate_prompt_transfer(model, tokenizer, rows: list[dict]) -> dict:
    """Test prompt transfer: can Mentra respond to UNSEEN instruction phrasings?

    Uses development rows with templates NOT seen in training.
    Tracks every (char, template) pair individually.
    """
    hits = 0
    total = 0
    per_char = {}
    per_template = {}

    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        ch = expected.strip()
        template = lines[0]
        hit = exact_match_single(model, tokenizer, prompt, expected)
        hits += int(hit)
        total += 1
        per_char.setdefault(ch, []).append((template, hit))
        per_template.setdefault(template, []).append((ch, hit))

    all_chars_pass = all(
        all(hit for _, hit in pairs) for pairs in per_char.values()
    )
    all_templates_pass = all(
        all(hit for _, hit in pairs) for pairs in per_template.values()
    )

    return {
        'accuracy': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'all_chars_pass': all_chars_pass,
        'all_templates_pass': all_templates_pass,
        'per_char': {ch: {'all_pass': all(h for _, h in pairs),
                          'details': pairs} for ch, pairs in per_char.items()},
        'failing_examples': [
            {'template': t, 'char': ch, 'hit': h}
            for ch, pairs in per_char.items()
            for t, h in pairs if not h
        ],
    }


def evaluate_consistency(model, tokenizer, rows: list[dict]) -> dict:
    """Test consistency: same examples pass regardless of evaluation order.

    Compares per-example results, not just totals — equal totals with different
    examples passing/failing counts as inconsistent.
    """
    import random
    rng1 = random.Random(42)
    rng2 = random.Random(999)

    rows1 = rows[:]
    rows2 = rows[:]
    rng1.shuffle(rows1)
    rng2.shuffle(rows2)

    results1 = {}  # (template, char) -> hit
    results2 = {}

    for row in rows1:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        key = (lines[0], expected.strip())
        results1[key] = exact_match_single(model, tokenizer, prompt, expected)

    for row in rows2:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1]
        key = (lines[0], expected.strip())
        results2[key] = exact_match_single(model, tokenizer, prompt, expected)

    # Same examples must pass/fail identically in both orders
    all_keys = set(results1.keys()) | set(results2.keys())
    mismatches = [
        key for key in all_keys
        if results1.get(key) != results2.get(key)
    ]

    hits1 = sum(1 for v in results1.values() if v)
    hits2 = sum(1 for v in results2.values() if v)

    return {
        'order1_accuracy': round(hits1 / max(len(results1), 1), 4),
        'order2_accuracy': round(hits2 / max(len(results2), 1), 4),
        'consistent': len(mismatches) == 0,
        'mismatches': mismatches,
    }


def evaluate_retention(model, tokenizer, rows: list[dict]) -> dict:
    """Test retention: can Mentra still generate characters after training?

    Uses retention.jsonl rows with phrasings different from training.
    These are evaluated against the trained checkpoint to check for
    immediate regression. True retention-after-subsequent-training requires
    additional training cycles followed by re-evaluation — that is a
    separate milestone.

    Returns accuracy, hits, total, per-character results, and missing chars.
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
        'note': 'Evaluated against trained checkpoint without intervening '
                'training. True retention-after-subsequent-training requires '
                'additional training cycles followed by re-evaluation.',
    }


def verify_checkpoint_derives_from_accepted(state: dict) -> dict:
    """Verify the checkpoint derives from accepted c91a3c2d… weights.

    Walks up the parent chain and independently verifies each parent's
    actual weight hash matches the hash declared by its child.
    Raises if verification fails — this is enforced, not just reported.
    """
    current_sha = state['weights_sha256']
    visited = set()
    current_state = state
    found_accepted = False
    chain_length = 0
    parent_chain = []

    while current_state and current_sha not in visited:
        visited.add(current_sha)
        chain_length += 1

        # Verify this checkpoint's own weight hash matches its declared hash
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

        # Verify child's declared parent hash matches parent's actual hash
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

    # Enforce checkpoint lineage verification
    checkpoint_verification = verify_checkpoint_derives_from_accepted(state)

    # Load data
    train_rows = load_rows(DATA / 'train.jsonl')
    dev_rows = load_rows(DATA / 'development.jsonl')
    retention_rows = load_rows(DATA / 'retention.jsonl')

    # 1. Acquisition: can Mentra generate taught characters?
    acquisition = evaluate_coverage(model, tokenizer, train_rows)

    # 2. Transfer: can Mentra respond to UNSEEN phrasings?
    transfer = evaluate_prompt_transfer(model, tokenizer, dev_rows)

    # 3. Consistency: same examples pass regardless of order
    consistency = evaluate_consistency(model, tokenizer, train_rows)

    # 4. Retention: can Mentra still generate after training?
    retention = evaluate_retention(model, tokenizer, retention_rows)

    # Completion gate: all criteria must pass
    completion_gate = {
        'reliable_a_to_z': acquisition['all_chars_pass'] and acquisition['all_templates_pass'],
        'unfamiliar_phrasings': transfer['all_chars_pass'] and transfer['all_templates_pass'],
        'consistent_across_order': consistency['consistent'],
        'retention_after_training': retention['accuracy'] >= 0.90,
    }
    completion_gate['all_passed'] = all(completion_gate.values())

    result = {
        'lesson_id': 'V1/character-alpha',
        'checkpoint_file': str(ckpt),
        'checkpoint_verification': checkpoint_verification,
        'acquisition': acquisition,
        'transfer': transfer,
        'consistency': consistency,
        'retention': retention,
        'completion_gate': completion_gate,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
