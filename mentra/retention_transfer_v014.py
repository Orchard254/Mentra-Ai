"""V0.14: fresh structural transfer, balanced vs first-actor-tilted rehearsal.

The only treatment difference is allocation of previous-order rehearsal roles.
All new sentences, semantic targets, old-skill rehearsal proportions, optimizer
updates, random seeds and source weights are matched. Frozen independent final
families are evaluated only after both candidates have been selected.

Official V0.3 is untouched. Research models cannot be promoted by this CLI.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

from .contrastive_curriculum import fresh_vocab_10
from .copy_curriculum import ALPHABET
from .order_curriculum import NEW_SKILLS, TRAIN_FORMATS as V09_TRAIN
from .order_curriculum import VALIDATION_FORMATS as V09_VAL, TEST_FORMATS as V09_FINAL
from .qa_data import examples as old_examples
from .rehearsal_policy import ROLE_DROP_LIMITS, rehearsal_coverage
from .rehearsal_study import replay_data
from .structure_benchmark import FAMILIES as V11_FAMILIES
from .transfer_curriculum import (
    TRAIN_FORMATS as V12_TRAIN, VALIDATION as V12_VAL, FINAL as V12_FINAL,
    available_lexicons as v12_lexicons, make_pairs, qa_samples,
    score_families, train_arm, rank,
)
from .contrastive_curriculum import VALIDATION_FORMATS as V10_VAL, FINAL_FORMATS as V10_FINAL
from .tokenizer import ByteTokenizer
from .workflow import digest

VERSION = 'mentra-v0.14-role-retention-fresh-transfer-v1'
PILOT_SEED = 1410
SEEDS = (1412, 1413)
SOURCES = {
    1410: 'checkpoints/seed1012/mentra-v0.10-contrastive.pt',
    1412: 'checkpoints/seed1012/mentra-v0.10-contrastive.pt',
    1413: 'checkpoints/seed1013/mentra-v0.10-contrastive.pt',
}
TRAIN = (
    'Seq {a1} {b1}; {a2} {b2}.',
    '{a1} did {b1}, next {a2} did {b2}.',
    '[{a1}/{b1}] then [{a2}/{b2}].',
    'One {a1}:{b1}; two {a2}:{b2}.',
    '{a1}-{b1} => {a2}-{b2}.',
    '1st {a1} {b1}; 2nd {a2} {b2}.',
)
VALIDATION = {
    'markers': 'I: {a1} {b1}; II: {a2} {b2}.',
    'arrow': '{a1}/{b1} -> {a2}/{b2}.',
    'prose': 'Early: {a1} {b1}; late: {a2} {b2}.',
}
FINAL = {
    'markers': 'X: {a1} {b1}; Y: {a2} {b2}.',
    'arrow': '({a1},{b1}) >>> ({a2},{b2}).',
    'prose': '{a1} {b1}, followed next by {a2} {b2}.',
}
TRAIN_TERMS = 96
EVAL_TERMS = 12
TRAIN_PAIRS = 160
LEARNING_RATE = 0.00012
BATCH_SIZE = 16
STEPS = 240
EVAL_EVERY = 80
PILOT_STEPS = 40
POLICIES = ('balanced', 'first_actor_tilt')
RETAIN = {'qa': 0.10, 'copy': 0.10, 'grammar': 0.20,
          'order': 0.15, 'language': 0.15}
MIN_SELECTED_COMPLETE_VALIDATION = 2


def check_formats():
    current = [*TRAIN, *VALIDATION.values(), *FINAL.values()]
    historical = set([*V09_TRAIN, *V09_VAL, *V09_FINAL, *V10_VAL, *V10_FINAL,
                      *V12_TRAIN, *V12_VAL.values(), *V12_FINAL.values()])
    historical.update(s for stage in V11_FAMILIES.values() for s in stage.values())
    assert len(current) == len(set(current)) and not set(current) & historical
    assert set(VALIDATION) == set(FINAL)
    for sentence in current:
        assert all(sentence.count('{' + r + '}') == 1 for r in ('a1', 'a2', 'b1', 'b2'))
        assert len((qa_samples(sentence, 'abcde', 'efghi', 'cdefg', 'fghia')
                    ['first_action'].prompt + 'fghia\n').encode()) <= 65


def lexicons():
    """Never re-use V0.12/13 five-letter words; global pilot/seed disjointness."""
    previous = v12_lexicons((1210, 1212, 1213))
    reserved = {w for parts in previous.values() for stage in parts.values()
                for words in stage.values() for w in words}
    # Eliminate five-letter natural or template fragments to avoid inadvertent
    # semantic labels becoming actor/action pseudo-words.
    sentences = '\n'.join([*TRAIN, *VALIDATION.values(), *FINAL.values(),
                           *V12_TRAIN, *V12_VAL.values(), *V12_FINAL.values()])
    reserved.update(re.findall(r'\b[a-i]{5}\b', sentences.lower()))
    pool = [''.join(c) for c in itertools.product(ALPHABET, repeat=5)]
    pool = [x for x in pool if x not in reserved]
    random.Random(140014).shuffle(pool)
    per_seed = 2 * (TRAIN_TERMS + 2 * EVAL_TERMS)
    if len(pool) < 3 * per_seed:
        raise ValueError('Insufficient unused lexemes')
    out = {}
    for idx, seed in enumerate((PILOT_SEED, *SEEDS)):
        segment = pool[idx * per_seed:(idx + 1) * per_seed]
        offset = 0
        parts = {}
        for stage, count in (('train', TRAIN_TERMS), ('val', EVAL_TERMS), ('test', EVAL_TERMS)):
            parts[stage] = {'actors': tuple(segment[offset:offset+count]),
                            'actions': tuple(segment[offset+count:offset+2*count])}
            offset += count * 2
        out[seed] = parts
    return out


def examples_for_step(rng, words, pairs, step, mode):
    """Identical new-task samples for both rehearsal policies."""
    if mode != 'diverse':
        raise ValueError('V0.14 must use the same diverse curriculum in both arms')
    rows = []
    for i in range(BATCH_SIZE):
        a1, a2, b1, b2 = pairs[rng.randrange(len(pairs))]
        if rng.randrange(2):
            a1, a2, b1, b2 = a2, a1, b2, b1
        fmt = TRAIN[rng.randrange(len(TRAIN))]
        role = NEW_SKILLS[(step+i) % len(NEW_SKILLS)]
        rows.append(qa_samples(fmt, a1, a2, b1, b2)[role])
    return rows


def family_cases(words, seed, stage):
    if stage not in ('val', 'test'):
        raise ValueError('No training examples may be used as evaluation')
    forms = VALIDATION if stage == 'val' else FINAL
    pairs = make_pairs(words[stage], seed=seed, stage=stage, train_pairs=TRAIN_PAIRS)
    result = {name: {role: [] for role in NEW_SKILLS} for name in forms}
    for pair in pairs:
        a1, a2, b1, b2 = pair
        for values in (pair, (a2, a1, b2, b1)):
            for family, template in forms.items():
                samples = qa_samples(template, *values)
                for role in NEW_SKILLS:
                    result[family][role].append(samples[role])
    return result


def hash_json(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def protocol():
    check_formats()
    words = lexicons()
    hashes = {str(seed): {
        stage: hashlib.sha256('\n'.join(w['actors'] + w['actions']).encode()).hexdigest()
        for stage, w in parts.items()} for seed, parts in words.items()}
    paths = {str(seed): {'path': path, 'sha256': digest(Path(path))}
             for seed, path in SOURCES.items()}
    payload = {
        'version': VERSION, 'source_checkpoints': paths,
        'pilot_seed': PILOT_SEED, 'corrected_seeds': SEEDS,
        'rehearsal_policies': POLICIES,
        'treatment': 'prior-order role schedule only; all other examples and optimizers matched',
        'train_forms': TRAIN, 'validation_forms': VALIDATION, 'final_forms': FINAL,
        'lexical_length': 5, 'train_terms': TRAIN_TERMS,
        'validation_terms': EVAL_TERMS, 'test_terms': EVAL_TERMS,
        'train_sentence_pairs': TRAIN_PAIRS, 'split_sha256': hashes,
        'pilot_updates': PILOT_STEPS, 'corrected_updates': STEPS,
        'validation_every_updates': EVAL_EVERY, 'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE, 'threads': 2,
        'role_regression_limits': ROLE_DROP_LIMITS,
        'copy_and_language_limits': {'copy': RETAIN['copy'], 'language': RETAIN['language']},
        'selection': 'retention-safe: worst-family complete, overall complete, weakest role',
        'new_checkpoint_minimum_complete_validation': MIN_SELECTED_COMPLETE_VALIDATION,
        'final_read_once_after_all_checkpoint_selection': True,
        'pilot_final_test_access': False,
        'decision': 'research only; no official model promotion without additional evidence',
        'source_data': 'V0.14 new train/validation; V0.10 earlier training-only retention and older validation regression gates',
        'limitations': '5-letter pseudo-words, tiny model, correlated two-event counterfactuals, step budgets not equal token budgets',
        'replay_coverage': {mode: rehearsal_coverage('v0.12', STEPS, mode) for mode in POLICIES},
    }
    # Freeze JSON-native primitives: tuples become lists on disk.
    payload = json.loads(json.dumps(payload))
    payload['protocol_sha256'] = hash_json(payload)
    return payload


def verify_protocol(frozen):
    if frozen != protocol():
        raise ValueError('Protocol tampered or source checkpoint changed')


def run(*, frozen: dict, seed: int, pilot: bool, report: Path, output_dir: Path):
    verify_protocol(frozen)
    if seed != PILOT_SEED and seed not in SEEDS:
        raise ValueError('Unregistered seed')
    if pilot != (seed == PILOT_SEED):
        raise ValueError('Pilot may not evaluate corrected seed or final data')
    if report.exists():
        raise FileExistsError('Historical research report must not be overwritten')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError('Refusing to overwrite model outputs')
    torch.set_num_threads(frozen['threads'])
    original = SOURCES[seed]
    source_sha = digest(Path(original))
    parts = lexicons()[seed]
    pairs = make_pairs(parts['train'], seed=seed, stage='train', train_pairs=TRAIN_PAIRS)
    validation = family_cases(parts, seed, 'val')
    replay = replay_data(1212 if seed in (PILOT_SEED, 1412) else 1213)
    args = SimpleNamespace(seed=seed, init_from=original, lr=LEARNING_RATE,
        steps=PILOT_STEPS if pilot else STEPS, eval_every=PILOT_STEPS if pilot else EVAL_EVERY,
        batch_size=BATCH_SIZE, qa_regression=RETAIN['qa'],
        copy_regression=RETAIN['copy'], grammar_regression=RETAIN['grammar'],
        order_regression=RETAIN['order'], language_regression=RETAIN['language'])
    token = ByteTokenizer()
    start = time.monotonic()
    selected = {}; arms = {}
    for policy in POLICIES:
        selected[policy], arms[policy] = train_arm(
            args, 'diverse', pairs, parts['train'], validation, replay,
            replay_policy=policy, sample_fn=examples_for_step, strict_roles=True)
        arm = arms[policy]
        arm['selected_role_safe'] = not any(
            h['role_regression_failures'] for h in arm['history'] if h['selected'])
        arm['new_checkpoint_qualified'] = (
            arm['best_step'] > 0 and arm['selected_validation']['aggregate']
            ['complete_sentences']['correct'] >= MIN_SELECTED_COMPLETE_VALIDATION)
        print(seed, policy, 'best', arm['best_step'], 'eligible?',
              arm['new_checkpoint_qualified'], flush=True)
    if not pilot:
        # Do not generate, tokenize, or score the final split until BOTH
        # schedules have completed all validation-only checkpoint selection.
        final = family_cases(parts, seed, 'test')
        for policy in POLICIES:
            arms[policy]['final_test'] = score_families(selected[policy], final, token)
            if arms[policy]['new_checkpoint_qualified']:
                output_dir.mkdir(parents=True, exist_ok=True)
                filename = output_dir / f'mentra-v0.14-{policy}.pt'
                if filename.exists():
                    raise FileExistsError(filename)
                torch.save({'model': selected[policy].state_dict(),
                    'config': asdict(selected[policy].cfg), 'tokenizer': 'utf8-bytes-v1',
                    'source_sha256': source_sha, 'replay_policy': policy,
                    'best_step': arms[policy]['best_step']}, filename)
                arms[policy]['checkpoint'] = str(filename)
                arms[policy]['checkpoint_sha256'] = digest(filename)
    if digest(Path(original)) != source_sha:
        raise RuntimeError('Original V0.10 source weights changed during run')
    result = {'version': VERSION, 'seed': seed, 'pilot': pilot,
              'protocol_sha256': frozen['protocol_sha256'], 'source_sha256': source_sha,
              'training_updates_per_policy': args.steps,
              'diagnostic_only': pilot, 'arms': arms,
              'wall_seconds': round(time.monotonic()-start,3),
              'decision': 'No promotion; V0.3 remains the official stable checkpoint'}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true', help='Write preregistered protocol and exit')
    parser.add_argument('--protocol', default='BENCHMARK_V0.14_PROTOCOL.json')
    parser.add_argument('--seed', type=int, default=1410)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--report', default='reports/retention_transfer_v0.14_pilot.json')
    parser.add_argument('--output-dir', default='checkpoints/seed1412')
    args = parser.parse_args()
    if args.freeze:
        path=Path(args.protocol)
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(protocol(), indent=2)+'\n')
        print('Frozen protocol:', path, protocol()['protocol_sha256'])
        return
    result = run(frozen=json.loads(Path(args.protocol).read_text()), seed=args.seed,
                 pilot=args.pilot, report=Path(args.report), output_dir=Path(args.output_dir))
    for policy, arm in result['arms'].items():
        print(args.seed,policy,'validation all4',
            arm['selected_validation']['aggregate']['complete_sentences']['correct'],
            'final all4',arm.get('final_test',{}).get('aggregate',{})
                .get('complete_sentences',{}).get('correct','not read'),flush=True)


if __name__ == '__main__':
    main()
