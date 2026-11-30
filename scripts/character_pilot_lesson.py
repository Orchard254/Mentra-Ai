"""Preregistered V1 character pilot: Phases 1+2 (character foundations + composition).

Canonical new-lesson continuation from the frozen accepted parent.
Byte-level encoding (no BPE merges). No promotion, no ledger write.
Design: research/V1_CHARACTER_PILOT_PLAN.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import load_documents
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.tokenization.byte_level import ByteLevelTokenizer
from mentra.training.language import LanguageOptions, train

from mentra.data.documents import windows, answer_windows

DATA = ROOT / 'datasets/curricula/character_pilot'
LEDGER = ROOT / 'output/academy/ledger'
ACCEPTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
PARENT_CHECKPOINT_DEFAULT = None


def exact_match(model, tokenizer, rows, max_new_tokens=20):
    """Evaluate exact-match generation on character-level rows."""
    hits = 0
    total = 0
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = '\n'.join(lines[:-1]) + '\n'
        expected = lines[-1].strip()
        from mentra.inference.language import sample
        out = sample(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace').strip()
        # Remove trailing EOS
        got = got.rstrip('\x00').strip()
        if got == expected:
            hits += 1
        total += 1
    return hits / max(total, 1), hits, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--parent-checkpoint', required=True)
    ap.add_argument('--out-base', required=True)
    ap.add_argument('--no-ledger', action='store_true')
    args = ap.parse_args()

    # Load parent
    est = load(Path(args.parent_checkpoint))
    if est['weights_sha256'] != ACCEPTED_WEIGHTS:
        raise SystemExit('parent is not the canonical accepted student')

    tok = ByteBPE.load(ROOT / 'runs/fresh-academy-v2/tokenizer.json')
    wrapper = ByteLevelTokenizer(tok)

    # Load data
    train_rows = load_documents(DATA / 'train.jsonl')
    dev_rows = load_documents(DATA / 'development.jsonl')

    records = list(train_rows) + list(dev_rows)

    training_ids = tuple(r['id'] for r in train_rows)
    dev_ids = tuple(r['id'] for r in dev_rows)

    origin = {**est, 'replay_ids': (), 'retention_ids': (),
              'parent': {'sha256': est.get('parent', {}).get('sha256', ''),
                         'weights_sha256': est['weights_sha256'],
                         'lesson_id': est['lesson_id'],
                         'path': args.parent_checkpoint}}

    steps = 50 if args.smoke else args.steps
    out = Path(args.out_base) / ('smoke' if args.smoke else f'seed-{args.seed}')
    if (out / 'eval_results.json').exists():
        raise SystemExit(f'refusing to overwrite: {out}')

    opts = LanguageOptions(
        total_steps=steps, sequence_length=64, batch_size=8,
        learning_rate=3e-4, eval_every=max(100, steps // 5),
        profile='foundation', stages=('letters',),
        lesson_id='V1/character-pilot',
        training_ids=training_ids, development_ids=dev_ids,
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=600.0,
    )

    t0 = time.time()
    report = train(records, wrapper, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)

    state = load(report['checkpoint'])
    model = restore_model(state)
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(state))

    # Evaluate
    train_acc, train_hits, train_total = exact_match(model, tokenizer, train_rows)
    dev_acc, dev_hits, dev_total = exact_match(model, tokenizer, dev_rows)

    result = {
        'lesson_id': 'V1/character-pilot',
        'seed': args.seed,
        'steps': steps,
        'wall_time_sec': wall,
        'train_reproduction': {'acc': round(train_acc, 4), 'hits': train_hits, 'total': train_total},
        'dev_transfer': {'acc': round(dev_acc, 4), 'hits': dev_hits, 'total': dev_total},
        'weights': state['weights_sha256'],
        'checkpoint': str(report['checkpoint']),
    }
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'train_reproduction={train_acc:.4f} ({train_hits}/{train_total})')
    print(f'dev_transfer={dev_acc:.4f} ({dev_hits}/{dev_total})')
    print(f'checkpoint={report["checkpoint"]}')


if __name__ == '__main__':
    main()
