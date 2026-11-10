"""V25 native MentraLM study: evidence-triggered composed-rule backoff.

Study cases and hidden teacher rules are isolated here, not learner modules.
All arms receive exactly the same 12 ordinary plus 20 witness labels and
teacher-independent partitions. No previews of the 12 requested heldout states.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, learn_source, source_accuracy, digest_module
from .neural_capacity_reuse import TinyOperator, operator_inputs, train_expert, correct, fingerprint
from .blind_partitions import blind_partition
from .blind_reuse import CLAUSES, STATES
from .blind_reuse_study import CASES, teacher_label
from .rule_patch import OnlineRulePatch
from .shadow_adequacy import ShadowAdequacyPatch, ShadowBackoffPatch, SHADOW_COUNT

DEV_SEEDS = (53501, 53502, 53503)
FRESH_SEEDS = (53601, 53602, 53603, 53604, 53605)
REPLICATES = 6
POLICIES = ('v24_active', 'shadow_strict_active', 'backoff_active', 'backoff_fixed')
TRIPLES = tuple(c for c in CLAUSES if c[0].bit_count() == 3)


def guards(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    return tuple(random.Random(f'MENTRA_V25|{seed}|GUARDS').sample(range(len(TRIPLES)), REPLICATES))


def split(seed, replicate):
    if (seed not in DEV_SEEDS + FRESH_SEEDS or type(replicate) is not int or
            replicate not in range(REPLICATES)):
        raise ValueError('INVALID_PARTITION')
    # Independent of teacher guard, condition and actual labels.
    return blind_partition(seed * 100 + replicate)


def train_native(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    shuffled = list(STATES)
    random.Random(seed + 701).shuffle(shuffled)
    source = MentraLM(CFG)
    source_cost = learn_source(source, shuffled[:48], steps=80, seed=seed)
    source_digest = digest_module(source)
    features = feature_bank(source, expose_concept=True)
    torch.manual_seed(seed + 333)
    expert = TinyOperator()
    expert_cost = train_expert(expert, features, shuffled[:40], shuffled[40:48],
                              'xor_bit2', seed, cap=160)
    expert.eval()
    for parameter in expert.parameters():
        parameter.requires_grad_(False)
    expert_digest = fingerprint(expert)
    with torch.no_grad():
        bank = tuple(int(x) for x in expert(operator_inputs(features, 'xor_bit2')).argmax(-1))
    return {'source':source, 'expert':expert, 'bank':bank,
            'source_sha256':source_digest, 'expert_sha256':expert_digest,
            'source_accuracy':source_accuracy(source, STATES)[0],
            'expert_accuracy':correct(expert, features, STATES, 'xor_bit2')[0],
            'source_cost':source_cost, 'expert_cost':expert_cost}


def _gate(policy, bank, ordinary, witnesses, query_seed):
    if policy == 'v24_active':
        return OnlineRulePatch(bank, ordinary, witnesses, policy='patch_active', seed=query_seed)
    if policy == 'shadow_strict_active':
        return ShadowAdequacyPatch(bank, ordinary, witnesses, policy='patch_active', seed=query_seed)
    if policy == 'backoff_active':
        return ShadowBackoffPatch(bank, ordinary, witnesses, policy='patch_active', seed=query_seed)
    if policy == 'backoff_fixed':
        return ShadowBackoffPatch(bank, ordinary, witnesses, policy='patch_fixed', seed=query_seed)
    raise ValueError('UNKNOWN_POLICY')


def trial(seed, replicate, case, policy, frozen):
    if (seed not in DEV_SEEDS + FRESH_SEEDS or replicate not in range(REPLICATES) or
            case not in CASES or policy not in POLICIES):
        raise ValueError('UNREGISTERED_TRIAL')
    part = split(seed, replicate)
    guard = guards(seed)[replicate]
    bank = frozen['bank']
    ordinary = tuple((s, teacher_label(bank, s, case, guard, 'ordinary'))
                     for s in part['ordinary_states'])
    query_seed = seed * 1000 + replicate
    started = time.process_time_ns()
    learner = _gate(policy, bank, ordinary, part['witness_states'], query_seed)
    queried = []
    for index in range(20):
        state = learner.next_query()
        queried.append(state)
        learner.observe(state, teacher_label(bank, state, case, guard, 'witness', index))
    predictions = tuple(learner.predict(s) for s in part['future_request_states'])
    cpu_ns = time.process_time_ns() - started
    targets = tuple(teacher_label(bank, s, case, guard, 'evaluation')
                    for s in part['future_request_states'])
    answered = sum(pred is not None for pred in predictions)
    correct_count = sum(pred is not None and pred == truth
                        for pred, truth in zip(predictions, targets))
    report = learner.report()
    return {'seed':seed, 'replicate':replicate, 'case':case, 'policy':policy,
            'partition_sha256':part['permutation_sha256'],
            'query_sequence':queried, 'queried_count':len(queried),
            'ordinary_labels':12, 'witness_labels':20,
            'possible':12, 'answered':answered, 'correct':correct_count,
            'wrong':answered-correct_count, 'abstained':12-answered,
            'changed_request_truth':sum(bank[s] != y for s, y in zip(part['future_request_states'], targets)),
            'old_family_consistent':int(learner.survivors != 0),
            'old_family_disagreements':learner.confirmed_disagreements,
            'shadow_family_consistent':int(getattr(learner, 'shadow_survivors', 0) != 0),
            'structural_gap_supported':int(report.get('structural_gap_supported', False)),
            'old_weights_unchanged':digest_module(frozen['source']) == frozen['source_sha256'] and
                                   fingerprint(frozen['expert']) == frozen['expert_sha256'],
            'cpu_process_ns':cpu_ns,
            'report':report}


def run(seeds):
    if (type(seeds) not in (tuple, list) or not seeds or
            len(set(seeds)) != len(seeds) or any(s not in DEV_SEEDS + FRESH_SEEDS for s in seeds)):
        raise ValueError('INVALID_SEEDS')
    rows, training = [], []
    for seed in seeds:
        frozen = train_native(seed)
        training.append({'seed':seed, **{key:frozen[key] for key in (
            'source_sha256', 'expert_sha256', 'source_accuracy', 'expert_accuracy',
            'source_cost', 'expert_cost')}})
        for replicate in range(REPLICATES):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(trial(seed, replicate, case, policy, frozen))
    metrics = ('possible', 'answered', 'correct', 'wrong', 'abstained',
               'changed_request_truth', 'structural_gap_supported', 'ordinary_labels',
               'witness_labels', 'cpu_process_ns')
    summary = {}
    for case in CASES:
        summary[case] = {}
        for policy in POLICIES:
            selected = [r for r in rows if r['case'] == case and r['policy'] == policy]
            summary[case][policy] = {k:sum(r[k] for r in selected) for k in metrics}
            summary[case][policy]['trials'] = len(selected)
    source_presentations = sum(t['source_cost']['source_example_presentations'] for t in training)
    expert_presentations = sum(t['expert_cost']['label_presentations'] for t in training)
    return {'study':'MENTRA_V25_SHADOW_COMPOSITION', 'seeds':list(seeds),
            'cases':list(CASES), 'policies':list(POLICIES),
            'shadow_candidate_count':SHADOW_COUNT,
            'records':rows, 'training':training, 'summary':summary,
            'known_label_presentations':source_presentations + expert_presentations + 32 * len(rows),
            'source_training_presentations':source_presentations,
            'expert_training_presentations':expert_presentations,
            'environment':{'python':platform.python_version(), 'torch':torch.__version__,
                           'cpu_threads':torch.get_num_threads()},
            'limitations':[
                'Finite six-bit teacher with engineered 3/4/5 conjunctive and two-3-clause-OR rule families.',
                'No autonomous feature/rule grammar discovery, human meaning or neural weight adaptation on target tasks.',
                'Only five independently trained native models in fresh phase, guard trials correlated.',
                'No truthful certificate for unmodeled rules, coherent dishonest feedback or later drift.',
                'Shadow uses more CPU and memory; teacher-label-budget parity is not equal compute.',
                'No original full-repository CI run in this isolated workspace.',
            ]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=('development', 'fresh'), required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    result = run(DEV_SEEDS if args.phase == 'development' else FRESH_SEEDS)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'phase':args.phase, 'seeds':result['seeds'],
                      'summary':result['summary'],
                      'known_label_presentations':result['known_label_presentations']},
                     sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
