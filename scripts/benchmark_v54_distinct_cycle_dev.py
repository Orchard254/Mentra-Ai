"""V54 offline-first benchmark using authentic V51 development-only modules.

No Actions, no sealed 64801-64805 evaluation, no native source weight updates.
"""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import torch
from mentra.discovered_binding_v51 import development_paid_pools, discover
from mentra.active_cycle_v53 import plan_cycle_queries
from mentra.distinct_cycle_v54 import (plan_distinct_cycle_queries,
                                       distinct_verified_discover, CyclePlanError)
from mentra.native_verifier_feedback_v46 import DEV_SEEDS, examples, allowed, state
from mentra.context_binding_v50 import encode_observation
from scripts.benchmark_v51_discovery_dev import evaluate


def fresh_oracle_answers(plan, seed, mapping):
    lookup = {}
    for row in examples(seed, 'train'):
        if not allowed(row):
            continue
        token = tuple(mapping[v] for v in encode_observation(row.tokens(), seed, 'train'))
        value = state(row)
        if token in lookup and lookup[token] != value:
            raise AssertionError('TRAIN_ORACLE_AMBIGUOUS')
        lookup[token] = value
    answers = []
    for a, b, j in plan.queries:
        if a not in lookup or b not in lookup:
            raise AssertionError('NONTRAIN_ORACLE_QUERY')
        answers.append((a, b, j, int(lookup[a][j] == lookup[b][j])))
    return tuple(answers)


def run_calibration(seed, book):
    if type(seed) is not int or seed not in DEV_SEEDS or book not in ('A', 'B'):
        raise ValueError('PROTECTED_OR_UNKNOWN_CALIBRATION')
    transitions, feedback, mapping = development_paid_pools(
        seed, action_count=256, verifier_count=64, namespace=book)
    plan = plan_distinct_cycle_queries(transitions, feedback)
    old = plan_cycle_queries(transitions, feedback)
    if len(plan.queries) != len(old.queries):
        raise AssertionError('PAID_QUERY_COST_INCREASED')
    extra = fresh_oracle_answers(plan, seed, mapping)
    parser, cost = distinct_verified_discover(transitions, feedback, extra)
    original = discover(transitions, feedback, require_full_budget=False)
    rows = {part: examples(seed, part) for part in ('train', 'test')}
    score = evaluate(parser, mapping, rows, seed)
    if (score['new_correct'] != 640 or score['new_covered'] != 640
            or not score['complete_chain']):
        raise AssertionError('CLEAN_SIX_SKILL_CHAIN_FAILED')
    for part in ('train', 'test'):
        for row in rows[part]:
            obs = tuple(mapping[v] for v in encode_observation(row.tokens(), seed, part))
            if parser.infer(obs) != original.infer(obs):
                raise AssertionError('PARSER_FACTORS_CHANGED')
    caught_original = 0
    for i, (a, b, j, bit) in enumerate(feedback):
        bad = list(feedback)
        bad[i] = (a, b, j, 1-bit)
        try:
            distinct_verified_discover(transitions, bad, extra)
        except CyclePlanError:
            caught_original += 1
    caught_additional = 0
    for i, (a, b, j, bit) in enumerate(extra):
        bad = list(extra)
        bad[i] = (a, b, j, 1-bit)
        try:
            distinct_verified_discover(transitions, feedback, bad)
        except CyclePlanError:
            caught_additional += 1
    if caught_original != 64 or caught_additional != len(extra):
        raise AssertionError('SINGLE_VERIFIER_CORRUPTION_NOT_DETECTED')
    return {
        'seed': seed, 'codebook': book,
        'initial_verifier_bits': len(feedback),
        'additional_verifier_bits': len(extra),
        'old_original_claim_repeats': old.original_claim_repeats,
        'new_original_claim_repeats': plan.original_claim_repeats,
        'new_extra_duplicate_signatures': plan.repeated_extra_query_signatures,
        'swapped_pairs': plan.swapped_query_pairs,
        'caught_original_single_bit_errors': caught_original,
        'caught_added_single_bit_errors': caught_additional,
        'complete_chain': score['complete_chain'],
        'new_correct': score['new_correct'],
        'new_covered': score['new_covered'],
        'cost': cost}


def study(seeds=DEV_SEEDS, books=('A', 'B')):
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(x) is not int or x not in DEV_SEEDS for x in seeds)):
        raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    if (not books or len(set(books)) != len(books)
            or any(book not in ('A', 'B') for book in books)):
        raise ValueError('UNKNOWN_CODEBOOK')
    records = [run_calibration(seed, book) for seed in seeds for book in books]
    keys = ('initial_verifier_bits', 'additional_verifier_bits',
            'old_original_claim_repeats', 'new_original_claim_repeats',
            'new_extra_duplicate_signatures', 'swapped_pairs',
            'caught_original_single_bit_errors', 'caught_added_single_bit_errors',
            'new_correct', 'new_covered', 'complete_chain')
    summary = {key: sum(row[key] for row in records) for key in keys}
    summary['calibrations'] = len(records)
    summary['total_verifier_bits'] = (summary['initial_verifier_bits']
                                      + summary['additional_verifier_bits'])
    return {
        'experiment': 'V54_DISTINCT_CROSSLINKS_DEVELOPMENT_ONLY',
        'environment': {'python': platform.python_version(),
                        'torch': torch.__version__},
        'seeds': list(seeds), 'codebooks': list(books),
        'records': records, 'summary': summary,
        'limitations': [
            'Same three repeatedly used historical development seeds',
            'Codebooks A/B are recodings, not independent samples',
            'Synthetic deterministic training oracle, not real independent reviewers',
            'Error detection/refusal, not error repair',
            'One wrong verifier answer per trial; multi-error attacks may cancel',
            'No real-world correlated error guarantee',
            'Hand-engineered 12-token four-pair grammar and GF(2) solver remain',
            'No pretrained advantage, shared-weight learning, or cheaper total skill acquisition',
            'GitHub Actions unavailable because account out of credit']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = study()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result['summary'], sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
