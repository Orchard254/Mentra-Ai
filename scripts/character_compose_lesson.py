"""Thin composition lesson runner: teaches Mentra to construct character sequences.

Uses the existing train() engine with no new architecture or model expansion.
Evaluation is independent of training and uses held-out development rows.

No training runs on import. Run with --steps to execute.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.data.documents import load_documents
from mentra.tokenization.bpe import ByteBPE
from mentra.tokenization.byte_level import ByteLevelTokenizer, sample_bytes
from mentra.training.language import LanguageOptions, train

DATA = ROOT / 'datasets/curricula/character_compose'
TOKENIZER_PATH = ROOT / 'runs/fresh-academy-v2/tokenizer.json'


def exact_match_compose(model, tokenizer, rows, max_new_tokens=10) -> tuple[float, int, int]:
    """Exact-match evaluation for character composition: supplied letters -> sequence.

    Each row's text is 'instruction\\nanswer'. The prompt is the instruction,
    the expected output is the answer line (no spaces between letters).
    """
    hits = 0
    total = 0
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1].strip()
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r').strip()
        if got == expected:
            hits += 1
        total += 1
    return hits / max(total, 1), hits, total


def main():
    ap = argparse.ArgumentParser(description='Train character composition lesson')
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true', help='50-step smoke test')
    ap.add_argument('--parent-checkpoint', required=True,
                    help='Path to authorized parent checkpoint .pt file')
    ap.add_argument('--out-base', required=True,
                    help='Base output directory for run artifacts')
    ap.add_argument('--data-dir', type=str, default=None,
                    help='Dataset directory (default: datasets/curricula/character_compose)')
    ap.add_argument('--profile', type=str, default='foundation',
                    choices=['target', 'smoke', 'foundation'])
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seq-len', type=int, default=64)
    ap.add_argument('--eval-every', type=int, default=None)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--min-delta', type=float, default=0.001)
    ap.add_argument('--max-runtime', type=float, default=600.0)
    args = ap.parse_args()

    if args.seed != 42:
        raise SystemExit('LanguageOptions requires seed=42; --seed must be 42')

    # Load parent checkpoint
    est = load(Path(args.parent_checkpoint))

    tok = ByteBPE.load(TOKENIZER_PATH)
    wrapper = ByteLevelTokenizer(tok)

    # Load data
    data_dir = Path(args.data_dir) if args.data_dir else DATA
    train_rows = load_documents(data_dir / 'train.jsonl')
    dev_rows = load_documents(data_dir / 'development.jsonl')

    # Combine train + dev for record tracking (train_ids and dev_ids tracked separately)
    records = list(train_rows) + list(dev_rows)

    training_ids = tuple(r['id'] for r in train_rows)
    dev_ids = tuple(r['id'] for r in dev_rows)

    origin = {**est, 'replay_ids': (), 'retention_ids': (),
              'parent': {'sha256': est.get('parent', {}).get('sha256', ''),
                         'weights_sha256': est['weights_sha256'],
                         'lesson_id': est.get('lesson_id', 'unknown'),
                         'path': args.parent_checkpoint}}

    steps = 50 if args.smoke else args.steps
    eval_every = args.eval_every if args.eval_every is not None else max(50, steps // 10)
    out = Path(args.out_base) / ('smoke' if args.smoke else f'seed-{args.seed}')
    if (out / 'eval_results.json').exists():
        raise SystemExit(f'refusing to overwrite: {out}')

    opts = LanguageOptions(
        total_steps=steps, sequence_length=args.seq_len, batch_size=args.batch_size,
        learning_rate=args.lr, eval_every=eval_every,
        profile=args.profile, stages=('letters',),
        lesson_id='V1/character-compose',
        training_ids=training_ids, development_ids=dev_ids,
        answer_masked=True,
        allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=args.max_runtime,
        early_stopping_patience=args.patience,
        early_stopping_min_delta=args.min_delta,
    )

    t0 = time.time()
    report = train(records, wrapper, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)

    state = load(report['checkpoint'])
    model = restore_model(state)
    tokenizer = ByteLevelTokenizer(tokenizer_from_state(state))

    # Independent evaluation on held-out development rows
    train_acc, train_hits, train_total = exact_match_compose(model, tokenizer, train_rows)
    dev_acc, dev_hits, dev_total = exact_match_compose(model, tokenizer, dev_rows)

    result = {
        'lesson_id': 'V1/character-compose',
        'seed': 42,
        'requested_seed': args.seed,
        'steps': steps,
        'wall_time_sec': wall,
        'train_reproduction': {'acc': round(train_acc, 4), 'hits': train_hits, 'total': train_total},
        'dev_transfer': {'acc': round(dev_acc, 4), 'hits': dev_hits, 'total': dev_total},
        'weights': state['weights_sha256'],
        'checkpoint': str(report['checkpoint']),
        'parent_weights': est['weights_sha256'],
        'parent_path': args.parent_checkpoint,
    }
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'train_reproduction={train_acc:.4f} ({train_hits}/{train_total})')
    print(f'dev_transfer={dev_acc:.4f} ({dev_hits}/{dev_total})')
    print(f'checkpoint={report["checkpoint"]}')


if __name__ == '__main__':
    main()
