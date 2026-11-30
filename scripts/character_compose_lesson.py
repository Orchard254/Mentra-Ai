"""Thin composition lesson runner: teaches Mentra to construct character sequences.

Uses the existing train() engine with no new architecture or model expansion.
Evaluation is independent of training and reports five isolated capability
groups plus retention and control comparison.

Control mode runs a character-alpha continuation control (same parent,
comparable budget, no composition examples), not a replay experiment.

No training runs on import. Run with --steps to execute.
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
from mentra.data.documents import load_documents
from mentra.tokenization.bpe import ByteBPE
from mentra.tokenization.byte_level import ByteLevelTokenizer, sample_bytes
from mentra.training.language import LanguageOptions, train

DATA = ROOT / 'datasets/curricula/character_compose'
RETENTION_DATA = ROOT / 'datasets/curricula/character_alpha'
TOKENIZER_PATH = ROOT / 'runs/fresh-academy-v2/tokenizer.json'


def _element_position_acc(got: str, expected: str) -> dict[str, float]:
    """Element-level (with multiplicity), position-level, and length accuracy.

    Element accuracy uses multiset intersection: counts how many of each
    expected character appear in the generated output, capped at the expected
    count. This correctly penalizes under-generation of repeated characters
    (e.g. expected aaaaa, generated a → 20% element accuracy).
    """
    from collections import Counter

    exp_chars = list(expected.strip())
    got_chars = list(got.strip())
    if not exp_chars:
        return {
            'element_acc': 0.0,
            'position_acc': 0.0,
            'length_acc': 0.0,
            'excess_chars': 0,
        }
    exp_counter = Counter(exp_chars)
    got_counter = Counter(got_chars)
    # Element accuracy: sum of min(expected_count, got_count) per character,
    # divided by total expected characters.
    found = sum(min(exp_counter[c], got_counter[c]) for c in exp_counter)
    element_acc = found / len(exp_chars)
    # Position accuracy: fraction of positions where character matches exactly.
    pos_matches = sum(1 for i, c in enumerate(exp_chars) if i < len(got_chars) and got_chars[i] == c)
    position_acc = pos_matches / len(exp_chars)
    # Length accuracy: 1.0 if generated length equals expected length, else
    # ratio of shorter to longer (penalizes both under- and over-generation).
    len_acc = min(len(exp_chars), len(got_chars)) / max(len(exp_chars), len(got_chars))
    # Excess characters: generated characters beyond expected length.
    excess_chars = max(0, len(got_chars) - len(exp_chars))
    return {
        'element_acc': element_acc,
        'position_acc': position_acc,
        'length_acc': len_acc,
        'excess_chars': excess_chars,
    }


def evaluate_group(model, tokenizer, rows: list[dict], max_new_tokens: int = 10,
                   label: str = 'group') -> dict:
    """Evaluate one development group with independent metrics.

    Returns per-group exact match plus element, position, and length breakdown.
    """
    hits = 0
    total = 0
    element_sum = 0.0
    position_sum = 0.0
    length_sum = 0.0
    excess_total = 0
    failing = []

    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1].strip()
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r').strip()
        exact = got == expected
        hits += int(exact)
        total += 1
        if not exact:
            failing.append({'prompt': prompt.strip(), 'expected': expected, 'got': got})
        metrics = _element_position_acc(got, expected)
        element_sum += metrics['element_acc']
        position_sum += metrics['position_acc']
        length_sum += metrics['length_acc']
        excess_total += metrics['excess_chars']

    return {
        'group': label,
        'exact_acc': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'element_acc': round(element_sum / max(total, 1), 4),
        'position_acc': round(position_sum / max(total, 1), 4),
        'length_acc': round(length_sum / max(total, 1), 4),
        'excess_chars_avg': round(excess_total / max(total, 1), 4),
        'failing': failing[:10],  # cap for readability
    }


def evaluate_retention(model, tokenizer, rows: list[dict], max_new_tokens: int = 5) -> dict:
    """Evaluate character retention on character-alpha rows (individual letter generation)."""
    hits = 0
    total = 0
    per_char = {}
    for row in rows:
        lines = row['text'].split('\n')
        if len(lines) < 2:
            continue
        prompt = lines[0] + '\n'
        expected = lines[1].strip()
        ch = expected.lower()
        out = sample_bytes(model, tokenizer, prompt, max_new_tokens=max_new_tokens, greedy=True)
        got = tokenizer.decode(out['token_ids'], errors='replace')
        got = got.rstrip('\x00').rstrip('\n').rstrip('\r').strip()
        exact = got == expected
        hits += int(exact)
        total += 1
        entry = per_char.setdefault(ch, {'hits': 0, 'total': 0})
        entry['hits'] += int(exact)
        entry['total'] += 1

    per_char_summary = {}
    for ch, data in sorted(per_char.items()):
        per_char_summary[ch] = {
            'acc': round(data['hits'] / max(data['total'], 1), 4),
            'hits': data['hits'],
            'total': data['total'],
            'all_pass': data['hits'] == data['total'],
        }

    return {
        'retention_acc': round(hits / max(total, 1), 4),
        'hits': hits,
        'total': total,
        'per_char': per_char_summary,
        'all_chars_pass': all(d['hits'] == d['total'] for d in per_char.values()),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_fingerprint(directory: Path) -> dict[str, str]:
    files = {name: _file_sha256(directory / name)
             for name in ('train.jsonl', 'development.jsonl')}
    combined = hashlib.sha256()
    for name, digest in sorted(files.items()):
        combined.update(name.encode('utf-8'))
        combined.update(digest.encode('ascii'))
    return {'files': files, 'sha256': combined.hexdigest()}


_COMPARISON_SHARED_FIELDS = (
    'parent_weights_sha256', 'requested_steps', 'batch_size', 'learning_rate',
    'sequence_length', 'profile', 'eval_every', 'early_stopping_patience',
    'early_stopping_min_delta', 'max_runtime_seconds', 'answer_masked',
    'stages', 'seed', 'composition_dataset_sha256',
    'continuation_dataset_sha256', 'retention_dataset_sha256',
    'tokenizer_sha256',
)


def compare_results(path_a: str, path_b: str) -> dict:
    """Validate composition/control metadata and compare shared run conditions."""
    with open(path_a, encoding='utf-8') as fa:
        ra = json.load(fa)
    with open(path_b, encoding='utf-8') as fb:
        rb = json.load(fb)
    differences = []
    metadata = []
    for result, expected_arm in ((ra, 'composition'), (rb, 'control')):
        meta = result.get('comparison_metadata')
        if not isinstance(meta, dict):
            differences.append({'field': 'comparison_metadata',
                                'expected': 'complete object',
                                'actual': type(meta).__name__})
            metadata.append({})
            continue
        metadata.append(meta)
        if result.get('arm') != expected_arm or meta.get('arm') != expected_arm:
            differences.append({'field': 'arm', 'expected': expected_arm,
                                'actual': result.get('arm'),
                                'metadata_arm': meta.get('arm')})
        required = (*_COMPARISON_SHARED_FIELDS, 'completed_steps',
                    'checkpoint_global_step', 'training_dataset_sha256')
        for key in required:
            if key not in meta or meta[key] in (None, ''):
                differences.append({'field': key,
                                    'expected': 'present and non-empty',
                                    'actual': meta.get(key)})
        parent_hash = meta.get('parent_weights_sha256')
        if (not isinstance(parent_hash, str) or len(parent_hash) != 64 or
                any(char not in '0123456789abcdef' for char in parent_hash)):
            differences.append({'field': 'parent_weights_sha256',
                                'expected': '64-character lowercase SHA-256',
                                'actual': parent_hash})
        for key in ('completed_steps', 'checkpoint_global_step'):
            if type(meta.get(key)) is not int or meta[key] < 1:
                differences.append({'field': key,
                                    'expected': 'positive integer',
                                    'actual': meta.get(key)})
        for key in ('training_dataset_sha256', 'composition_dataset_sha256',
                    'continuation_dataset_sha256', 'retention_dataset_sha256',
                    'tokenizer_sha256'):
            value = meta.get(key)
            if (not isinstance(value, str) or len(value) != 64 or
                    any(char not in '0123456789abcdef' for char in value)):
                differences.append({'field': key,
                                    'expected': '64-character lowercase SHA-256',
                                    'actual': value})
    if len(metadata) == 2 and all(metadata):
        for key in _COMPARISON_SHARED_FIELDS:
            if metadata[0].get(key) != metadata[1].get(key):
                differences.append({'field': key,
                                    'composition': metadata[0].get(key),
                                    'control': metadata[1].get(key)})
    return {
        'match': not differences,
        'differences': differences,
        'completed_steps': {
            'composition': metadata[0].get('completed_steps'),
            'control': metadata[1].get('completed_steps'),
        },
        'files': [path_a, path_b],
    }


def main():
    ap = argparse.ArgumentParser(description='Train character composition lesson')
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true', help='50-step smoke test')
    ap.add_argument('--parent-checkpoint', required=False,
                    help='Path to authorized parent checkpoint .pt file')
    ap.add_argument('--out-base', required=False,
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
    ap.add_argument('--control', action='store_true',
                    help='Run matched control: same parent, comparable budget, '
                         'character-alpha continuation training without composition examples')
    ap.add_argument('--replay-data-dir', type=str, default=None,
                    help='Continuation data directory for control (default: character_alpha)')
    ap.add_argument('--compare-results', type=str, nargs=2, metavar=('FILE_A', 'FILE_B'),
                    help='Compare comparison_metadata between two result JSONs for '
                         'control-vs-composition verification, then exit')
    args = ap.parse_args()

    if args.compare_results:
        result = compare_results(args.compare_results[0], args.compare_results[1])
        print(json.dumps(result, indent=2))
        if not result['match']:
            raise SystemExit(1)
        return

    if not args.parent_checkpoint or not args.out_base:
        ap.error('--parent-checkpoint and --out-base are required unless --compare-results is used')

    if args.seed != 42:
        raise SystemExit('LanguageOptions requires seed=42; --seed must be 42')

    # Load parent checkpoint
    est = load(Path(args.parent_checkpoint))

    tok = ByteBPE.load(TOKENIZER_PATH)
    wrapper = ByteLevelTokenizer(tok)

    # Determine training data based on control vs composition arm
    if args.control:
        data_dir = Path(args.replay_data_dir) if args.replay_data_dir else RETENTION_DATA
        lesson_id = 'V1/character-compose-control'
        # Control: character-alpha continuation training only.
        # Train on alpha train rows, evaluate on alpha dev rows.
        # No replay: replay_ids is empty (this is a continuation control,
        # not a replay experiment).
        alpha_train_rows = load_documents(data_dir / 'train.jsonl')
        alpha_dev_rows = load_documents(data_dir / 'development.jsonl')
        records = list(alpha_train_rows) + list(alpha_dev_rows)
        training_ids = tuple(r['id'] for r in alpha_train_rows)
        dev_ids = tuple(r['id'] for r in alpha_dev_rows)
        replay_rows = []
    else:
        data_dir = Path(args.data_dir) if args.data_dir else DATA
        lesson_id = 'V1/character-compose'
        # Composition: training on composition dataset
        train_rows = load_documents(data_dir / 'train.jsonl')
        dev_rows = load_documents(data_dir / 'development.jsonl')
        records = list(train_rows) + list(dev_rows)
        training_ids = tuple(r['id'] for r in train_rows)
        dev_ids = tuple(r['id'] for r in dev_rows)
        replay_rows = []

    origin = {**est, 'replay_ids': tuple(r['id'] for r in replay_rows) if args.control else (),
              'retention_ids': (),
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
        lesson_id=lesson_id,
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

    completed_steps = int(report['step'])
    checkpoint_global_step = int(state['global_step'])
    composition_data_dir = Path(args.data_dir) if args.data_dir else DATA
    continuation_data_dir = (Path(args.replay_data_dir)
                             if args.control and args.replay_data_dir else RETENTION_DATA)
    result = {
        'lesson_id': lesson_id,
        'arm': 'control' if args.control else 'composition',
        'seed': 42,
        'requested_seed': args.seed,
        'steps': steps,
        'completed_steps': completed_steps,
        'checkpoint_global_step': checkpoint_global_step,
        'wall_time_sec': wall,
        'train_reproduction': None,
        'dev_transfer': None,
        'weights': state['weights_sha256'],
        'checkpoint': str(report['checkpoint']),
        'parent_weights': est['weights_sha256'],
        'parent_path': args.parent_checkpoint,
        'comparison_metadata': {
            'arm': 'control' if args.control else 'composition',
            'parent_weights_sha256': est['weights_sha256'],
            'requested_steps': steps,
            'completed_steps': completed_steps,
            'checkpoint_global_step': checkpoint_global_step,
            'training_dataset_sha256': _dataset_fingerprint(data_dir)['sha256'],
            'composition_dataset_sha256': _dataset_fingerprint(composition_data_dir)['sha256'],
            'continuation_dataset_sha256': _dataset_fingerprint(continuation_data_dir)['sha256'],
            'retention_dataset_sha256': _dataset_fingerprint(RETENTION_DATA)['sha256'],
            'tokenizer_sha256': _file_sha256(TOKENIZER_PATH),
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'sequence_length': args.seq_len,
            'profile': args.profile,
            'eval_every': eval_every,
            'early_stopping_patience': args.patience,
            'early_stopping_min_delta': args.min_delta,
            'max_runtime_seconds': args.max_runtime,
            'answer_masked': True,
            'stages': ('letters',),
            'seed': 42,
        },
    }

    if not args.control:
        # Independent evaluation on the five development groups
        dev_rows_by_group = {}
        for row in dev_rows:
            gid = row['id'].split('-')[3]  # extract group letter from id
            dev_rows_by_group.setdefault(gid, []).append(row)

        group_results = {}
        for gid in sorted(dev_rows_by_group.keys()):
            group_results[gid] = evaluate_group(
                model, tokenizer, dev_rows_by_group[gid],
                label=f'Group {gid}')

        # Overall dev transfer (aggregate)
        dev_acc, dev_hits, dev_total = 0, 0, 0
        for gid, gres in group_results.items():
            dev_acc += gres['hits']
            dev_hits += gres['hits']
            dev_total += gres['total']
        dev_acc = round(dev_acc / max(dev_total, 1), 4)

        # Training reproduction
        train_result = evaluate_group(
            model, tokenizer, train_rows, label='train')
        train_acc = train_result['exact_acc']
        train_hits = train_result['hits']
        train_total = train_result['total']

        # Character retention on character-alpha data
        alpha_train = load_documents(RETENTION_DATA / 'train.jsonl')
        alpha_dev = load_documents(RETENTION_DATA / 'development.jsonl')
        retention = evaluate_retention(model, tokenizer, alpha_train + alpha_dev)

        result.update({
            'train_reproduction': {
                'acc': round(train_acc, 4), 'hits': train_hits, 'total': train_total,
            },
            'dev_transfer': {
                'acc': dev_acc, 'hits': dev_hits, 'total': dev_total,
            },
            'dev_groups': group_results,
            'retention': retention,
        })
    else:
        # Control arm: evaluate retention AND all five composition groups,
        # using the same group separation as the composition arm for direct
        # comparison.
        alpha_train = load_documents(RETENTION_DATA / 'train.jsonl')
        alpha_dev = load_documents(RETENTION_DATA / 'development.jsonl')
        retention = evaluate_retention(model, tokenizer, alpha_train + alpha_dev)

        # Evaluate on composition dev from the same data directory as the
        # composition arm, split into the same five groups.
        comp_dev_data_dir = Path(args.data_dir) if args.data_dir else DATA
        comp_dev_rows = load_documents(comp_dev_data_dir / 'development.jsonl')
        comp_dev_by_group = {}
        for row in comp_dev_rows:
            gid = row['id'].split('-')[3]
            comp_dev_by_group.setdefault(gid, []).append(row)

        comp_group_results = {}
        for gid in sorted(comp_dev_by_group.keys()):
            comp_group_results[gid] = evaluate_group(
                model, tokenizer, comp_dev_by_group[gid],
                label=f'control-Group {gid}')

        # Aggregate composition dev transfer for control.
        comp_dev_acc = 0
        comp_dev_hits = 0
        comp_dev_total = 0
        for gid, gres in comp_group_results.items():
            comp_dev_acc += gres['hits']
            comp_dev_hits += gres['hits']
            comp_dev_total += gres['total']
        comp_dev_acc = round(comp_dev_acc / max(comp_dev_total, 1), 4)

        result.update({
            'train_reproduction': None,
            'dev_transfer': {
                'acc': comp_dev_acc, 'hits': comp_dev_hits, 'total': comp_dev_total,
            },
            'dev_groups': comp_group_results,
            'retention': retention,
        })

    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'arm={result["arm"]}')
    if result['train_reproduction']:
        print(f'train_reproduction={result["train_reproduction"]["acc"]:.4f} '
              f'({result["train_reproduction"]["hits"]}/{result["train_reproduction"]["total"]})')
    print(f'dev_transfer={result["dev_transfer"]["acc"]:.4f} '
          f'({result["dev_transfer"]["hits"]}/{result["dev_transfer"]["total"]})')
    print(f'retention={result["retention"]["retention_acc"]:.4f} '
          f'({result["retention"]["hits"]}/{result["retention"]["total"]})')
    print(f'checkpoint={report["checkpoint"]}')


if __name__ == '__main__':
    main()
