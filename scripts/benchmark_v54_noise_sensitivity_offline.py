"""V54 DEV-ONLY offline noise/retry economics. NO GitHub Actions required.

Requires authentic checked-out repo and PyTorch. Not run on protected seeds.
Models independent verifier-bit flips; no real oracle independence implied.
"""
from __future__ import annotations
import argparse, json, platform, random
from collections import Counter
from pathlib import Path
import torch
from mentra.discovered_binding_v51 import development_paid_pools
from mentra.native_verifier_feedback_v46 import DEV_SEEDS, examples, allowed, state
from mentra.context_binding_v50 import encode_observation
from mentra.active_cycle_v53 import plan_cycle_queries
from mentra.distinct_cycle_v54 import plan_distinct_cycle_queries
from mentra.verifier_graph_v47 import ParityUnionFind, ContradictoryFeedback


RATES = (0.0, 0.001, 0.005, 0.01, 0.02)


def graph_consistent(actions, feedback):
    graphs = [ParityUnionFind() for _ in range(4)]
    try:
        for a, b, c, action in actions:
            if c != a:
                raise AssertionError('BROKEN_ACTION_RECORD')
            for channel in range(4):
                graphs[channel].connect(a, b, int(action == channel))
        for a, b, channel, same in feedback:
            graphs[channel].connect(a, b, 1-same)
        return True
    except ContradictoryFeedback:
        return False


def oracle_answers(plan, seed, mapping):
    lookup = {}
    for row in examples(seed, 'train'):
        if not allowed(row):
            continue
        observed = tuple(mapping[k] for k in
                         encode_observation(row.tokens(), seed, 'train'))
        true = state(row)
        if observed in lookup and lookup[observed] != true:
            raise AssertionError('TRAIN_OBSERVATION_AMBIGUOUS')
        lookup[observed] = true
    return tuple((a, b, j, int(lookup[a][j] == lookup[b][j]))
                 for a, b, j in plan.queries)


def noisy(record, error_rate, rng):
    a, b, channel, same = record
    return (a, b, channel, same ^ int(rng.random() < error_rate))


def attempt_v54(actions, clean_initial, clean_extra, p, rng):
    original = tuple(noisy(e, p, rng) for e in clean_initial)
    extra = tuple(noisy(e, p, rng) for e in clean_extra)
    passes = graph_consistent(actions, original + extra)
    clean = original == clean_initial and extra == clean_extra
    return 'clean' if passes and clean else ('silent_wrong_evidence' if passes
                                             else 'refused')


def attempt_v52(actions, clean_initial, v53_plan, p, rng):
    original = [noisy(e, p, rng) for e in clean_initial]
    for index in v53_plan.bridge_indices:
        a, b, j, truth = clean_initial[index]
        confirm_1 = truth ^ int(rng.random() < p)
        confirm_2 = truth ^ int(rng.random() < p)
        if confirm_1 != confirm_2:
            return 'refused'
        original[index] = (a, b, j, confirm_1)
    if not graph_consistent(actions, original):
        return 'refused'
    return 'clean' if tuple(original) == clean_initial else 'silent_wrong_evidence'


def study(trials=100, seeds=DEV_SEEDS, rates=RATES):
    if type(trials) is not int or not 1 <= trials <= 10000:
        raise ValueError('BAD_TRIAL_COUNT')
    if not seeds or len(set(seeds)) != len(seeds) or any(
            type(seed) is not int or seed not in DEV_SEEDS for seed in seeds):
        raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    results = []
    for seed in seeds:
        actions, original, mapping = development_paid_pools(
            seed, action_count=256, verifier_count=64, namespace='A')
        v53 = plan_cycle_queries(actions, original)
        v54 = plan_distinct_cycle_queries(actions, original)
        extra = oracle_answers(v54, seed, mapping)
        if not graph_consistent(actions, original + extra):
            raise AssertionError('CLEAN_EVIDENCE_CONTRADICTION')
        for p in rates:
            for mode in ('v52', 'v54'):
                rng = random.Random(f'V54_NOISE|{seed}|{p}|{mode}')
                counter = Counter()
                for _ in range(trials):
                    result = (attempt_v52(actions, original, v53, p, rng)
                              if mode == 'v52'
                              else attempt_v54(actions, original, extra, p, rng))
                    counter[result] += 1
                budget = len(original) + (2*len(v53.bridge_indices)
                                          if mode == 'v52' else len(extra))
                # The no-error probability is a conservative lower bound for
                # clean V54, while V52 can repair bad initial bridge answers.
                lower = ((1-p)**(2*len(v53.bridge_indices)+len(v53.cycle_indices))
                         if mode == 'v52' else (1-p)**budget)
                results.append({
                    'seed': seed, 'codebook': 'A',
                    'bit_error_probability': p, 'mode': mode,
                    'trials': trials, 'paid_bits_per_attempt': budget,
                    'counts': {k: counter[k] for k in
                               ('clean', 'refused', 'silent_wrong_evidence')},
                    'clean_probability_lower_bound': lower,
                    'idealized_retry_cost_upper_bound_from_clean_lower_bound': budget/lower,
                })
    return {
        'experiment': 'V54_OFFLINE_VERIFIER_NOISE_RETRY_SENSITIVITY',
        'status': 'development_only_not_production',
        'environment': {'python': platform.python_version(), 'torch': torch.__version__},
        'seeds': list(seeds), 'codebooks': ['A only; B recodes same tasks'],
        'rates': list(rates), 'trials': trials, 'records': results,
        'limitations': [
            'Independent simulated bit noise on same deterministic synthetic oracle',
            'No real-world noisy reviewer evidence, no correlated-error guarantee',
            'V52 recovery modeled from documented V52 algorithm, not via original V52 function',
            'Graph consistency only; accepted malformed evidence may not alter heldout predictions',
            'Retry estimate assumes all-clean target, full restart, no partial corrective queries',
            'No source-weight learning, no full-chain task_laws, no protected seeds',
            'V54 can accept multiple coordinated wrong bits; one-bit guarantee does not extend',
        ]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = study(trials=args.trials)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'mode': 'development-only',
        'trials': args.trials,
        'cells': [{k: record[k] for k in
                   ('seed', 'bit_error_probability', 'mode', 'counts')}
                  for record in output['records']]
    }, sort_keys=True))


if __name__ == '__main__':
    main()
