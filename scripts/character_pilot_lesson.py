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
ACCEPTED_WEIGHTS = 'cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4'
CHAR_ALPHA_WEIGHTS = 'da8fb88d24ad9d2e116c1655b145de8aa5c4f3f3c3b473b0e346907f8963d285'
CHAR_WORD_WEIGHTS = '493d6845789c5f435206f648f19cb7cb10c2a9cd0eb07f3d9e3b86474bd49125'
CHAR_CASE_WEIGHTS = '853e312c5f0d028a628ada43dea650025974f190af4f9c0faf0c6d1e01d1b961'
CHAR_COMPOSITION_WEIGHTS = '5b74840701a7685b072bf07af0fcb652ac9555b7e36c3a75b1aebd6a9cca3588'
CHAR_POSITION_WEIGHTS = 'eed6b455f1e80f9135d8af8dc1caf7513446293e9bb94626fd4894e0d5e14be5'
CHAR_FILL_SINGLE_WEIGHTS = '845362ea4f7e3dfcecc1979a61c5475029df78428efb2db07eee4fe5bab780f7'
CHAR_CASE_CONVERT_WEIGHTS = '0178cefc6e629e77555ef8aaf636e24fef14eb1ef15aef475e95b3b2c3e520ab'
CHAR_CASE_PAIR_WEIGHTS = 'ad8fd2634d7ada9173c26343a3a20266dabb2964e5e0a081cef0766658840bdf'
CHAR_CASE_CONCAT_WEIGHTS = 'b1e371e3b28f5975bdd1f975dd27d894c9b17045101227990d6762836507add1'
CHAR_CASE_CONVERT_FULL_WEIGHTS = '651ad51b8a430c688f416bf9478e2eaa2dcb98826f9d750fbbc90887d2250280'
CHAR_BLEND_VC_CV_WEIGHTS = '2365c1ca1fd54ff1158d3062c43c9594c4481022779a5c92cb17c3579de875c7'
CHAR_CVC_ASSEMBLY_WEIGHTS = 'cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4'
VALID_PARENT_WEIGHTS = [ACCEPTED_WEIGHTS, CHAR_ALPHA_WEIGHTS, CHAR_WORD_WEIGHTS, CHAR_CASE_WEIGHTS, CHAR_COMPOSITION_WEIGHTS, CHAR_POSITION_WEIGHTS, CHAR_FILL_SINGLE_WEIGHTS, CHAR_CASE_CONVERT_WEIGHTS, CHAR_CASE_PAIR_WEIGHTS, CHAR_CASE_CONCAT_WEIGHTS, CHAR_CASE_CONVERT_FULL_WEIGHTS,
CHAR_BLEND_VC_CV_WEIGHTS, CHAR_CVC_ASSEMBLY_WEIGHTS]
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
        expected = lines[-1]
        from mentra.tokenization.byte_level import sample_bytes
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r')
        # Preserve spaces: do not strip. Compare exact generated text to expected.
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
    ap.add_argument('--control', action='store_true', help='Run control arm (swapped answers)')
    ap.add_argument('--data-dir', type=str, default=None, help='Override data directory')
    ap.add_argument('--replay-data-dir', type=str, default=None, help='Override replay data directory for character-alpha rehearsal')
    ap.add_argument('--replay-percent', type=int, default=15, help='Rehearsal replay percentage (default 15)')
    ap.add_argument('--early-stopping-patience', type=int, default=3, help='Early stopping patience (default 3; set high to disable)')
    args = ap.parse_args()

    # Enforce seed=42: LanguageOptions locks the optimizer seed to 42.
    # Reject any other value to prevent misleading metadata.
    if args.seed != 42:
        raise SystemExit('LanguageOptions requires seed=42; --seed must be 42')

    # Load parent
    est = load(Path(args.parent_checkpoint))
    if est['weights_sha256'] not in VALID_PARENT_WEIGHTS:
        raise SystemExit(f'parent is not a valid accepted student (weights_sha256: {est["weights_sha256"]})')

    tok = ByteBPE.load(ROOT / 'runs/fresh-academy-v2/tokenizer.json')
    wrapper = ByteLevelTokenizer(tok)

    # Load data
    if args.data_dir:
        data_dir = Path(args.data_dir)
    elif args.control:
        data_dir = ROOT / 'datasets/curricula/character_pilot_control'
    else:
        data_dir = DATA

    train_rows = load_documents(data_dir / 'train.jsonl')
    # Development rows always from the real dataset (for evaluation)
    real_dev = load_documents(DATA / 'development.jsonl')
    if (data_dir / 'development.jsonl').exists():
        dev_rows = load_documents(data_dir / 'development.jsonl')
    else:
        dev_rows = real_dev

    # Replay data for character-alpha rehearsal
    replay_ids = ()
    replay_rows = []
    if args.replay_data_dir:
        replay_rows = load_documents(Path(args.replay_data_dir) / 'train.jsonl')
        replay_ids = tuple(r['id'] for r in replay_rows)
    elif data_dir != DATA:
        # Default: load character-alpha training data for replay
        alpha_data_dir = ROOT / 'datasets/curricula/character_alpha'
        if (alpha_data_dir / 'train.jsonl').exists():
            replay_rows = load_documents(alpha_data_dir / 'train.jsonl')
            replay_ids = tuple(r['id'] for r in replay_rows)

    # Include replay rows in training data so they can be used for rehearsal
    records = list(train_rows) + list(replay_rows) + list(dev_rows)

    training_ids = tuple(r['id'] for r in train_rows)
    dev_ids = tuple(r['id'] for r in dev_rows)

    # Parent checkpoint file sha (not the grandparent's). Required for ledger
    # parent verification (review_candidate; no ledger write here).
    from mentra.artifacts.checkpoints import file_sha256 as _fsha
    origin = {**est, 'replay_ids': replay_ids, 'retention_ids': (),
              'parent': {'sha256': _fsha(args.parent_checkpoint),
                         'weights_sha256': est['weights_sha256'],
                         'lesson_id': est['lesson_id'],
                         'path': args.parent_checkpoint}}

    steps = 50 if args.smoke else args.steps
    out = Path(args.out_base) / ('smoke' if args.smoke else f'seed-{args.seed}')
    if (out / 'eval_results.json').exists():
        raise SystemExit(f'refusing to overwrite: {out}')

    opts = LanguageOptions(
        total_steps=steps, sequence_length=64, batch_size=8,
        learning_rate=3e-4, eval_every=max(50, steps // 10),
        profile='foundation', stages=('letters',),
        lesson_id='V1/character-pilot' + ('-control' if args.control else ''),
        training_ids=training_ids, development_ids=dev_ids,
        answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
        max_runtime_seconds=600.0,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=0.001,
        replay_percent=args.replay_percent,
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
        'lesson_id': 'V1/character-sequences' + ('-control' if args.control else ''),
        'arm': 'control' if args.control else 'correct',
        'seed': 42,  # actual optimizer seed (LanguageOptions locked to 42)
        'requested_seed': args.seed,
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
