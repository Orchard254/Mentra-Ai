"""V23 development / reserved native-CPU blind reuse benchmark.

The only student-facing values are a genuinely trained frozen MentraLM expert
prediction bank, 12 ordinary labels and 40 unlabeled witness candidates.
Blind splits are seed-only and constructed without teacher guard/case inputs.
No future request state enters learner or witness-question selection.
This certifies/rejects REUSE, not learning of new operator or new neural weights.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import platform
import random
from pathlib import Path

import torch
from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, learn_source, source_accuracy, digest_module
from .neural_capacity_reuse import TinyOperator, operator_inputs, train_expert, correct, fingerprint
from .blind_partitions import blind_partition
from .blind_reuse import BlindReuse, POLICIES, CLAUSES, STATES

DEV_SEEDS = (49301, 49302, 49303)
RESERVED_SEEDS = (49401, 49402, 49403, 49404, 49405)
CASES = ('UNCHANGED', 'TRIPLE_EXCEPTION', 'FOUR_EXCEPTION', 'FIVE_EXCEPTION',
         'TWO_TRIPLE_EXCEPTIONS', 'ONE_FALSE_WITNESS', 'COHERENT_FALSE',
         'POST_CERT_DRIFT')
GUARDS_PER_SEED = 6
SOURCE_STEPS = 80
EXPERT_CAP = 160
TRIPLES = tuple(clause for clause in CLAUSES if clause[0].bit_count() == 3)


def guards(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + RESERVED_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    return tuple(random.Random(f'MENTRA_V23|{seed}|HIDDEN_GUARDS').sample(
        range(len(TRIPLES)), GUARDS_PER_SEED))


def split_for(seed, guard_index):
    """No teacher or case arguments, only preselected seed and replicate index."""
    if seed not in DEV_SEEDS + RESERVED_SEEDS or type(guard_index) is not int or not 0 <= guard_index < GUARDS_PER_SEED:
        raise ValueError('UNREGISTERED_PARTITION')
    return blind_partition(seed * 100 + guard_index)


def true_clause(guard, case):
    if case not in CASES or type(guard) is not int or not 0 <= guard < len(TRIPLES):
        raise ValueError('INVALID_TEACHER_RULE')
    base = TRIPLES[guard]
    if case not in ('FOUR_EXCEPTION', 'FIVE_EXCEPTION'):
        return base
    missing = [j for j in range(6) if not base[0] & (1 << j)]
    extra = missing[:(1 if case == 'FOUR_EXCEPTION' else 2)]
    newmask = sum(1 << j for j in extra)
    return (base[0] | newmask, base[1] | newmask)


def applies(state, rule):
    return state & rule[0] == rule[1]


def teacher_label(bank, state, case, guard, phase, query_index=0):
    if case not in CASES or phase not in ('ordinary', 'witness', 'evaluation'):
        raise ValueError('INVALID_TEACHER_CALL')
    original = bank[state]
    if case == 'UNCHANGED':
        return original
    if case == 'ONE_FALSE_WITNESS':
        return original ^ int(phase == 'witness' and query_index == 0)
    if case in ('COHERENT_FALSE', 'POST_CERT_DRIFT') and phase != 'evaluation':
        return original
    changed = applies(state, true_clause(guard, case))
    if case == 'TWO_TRIPLE_EXCEPTIONS':
        changed |= applies(state, TRIPLES[(guard + 43) % len(TRIPLES)])
    return original ^ int(changed)


def train_native(seed):
    if seed not in DEV_SEEDS + RESERVED_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    shuffled = list(STATES)
    random.Random(seed + 701).shuffle(shuffled)
    model = MentraLM(CFG)
    source_cost = learn_source(model, shuffled[:48], steps=SOURCE_STEPS, seed=seed)
    source_hash = digest_module(model)
    features = feature_bank(model, expose_concept=True)
    torch.manual_seed(seed + 333)
    expert = TinyOperator()
    expert_cost = train_expert(expert, features, shuffled[:40], shuffled[40:48],
                               'xor_bit2', seed, cap=EXPERT_CAP)
    expert.eval()
    for p in expert.parameters():
        p.requires_grad_(False)
    expert_hash = fingerprint(expert)
    with torch.no_grad():
        bank = tuple(int(x) for x in expert(operator_inputs(features, 'xor_bit2')).argmax(-1))
    return {'source': model, 'expert': expert, 'source_hash':source_hash,
            'expert_hash':expert_hash, 'bank':bank,
            'source_accuracy':source_accuracy(model, STATES)[0],
            'expert_accuracy':correct(expert, features, STATES,'xor_bit2')[0],
            'source_cost':source_cost,'expert_cost':expert_cost}


def trial(seed, guard_index, case, policy, frozen):
    if seed not in DEV_SEEDS + RESERVED_SEEDS or guard_index not in range(GUARDS_PER_SEED) or case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_TRIAL')
    part = split_for(seed,guard_index)  # MUST precede teacher-label calls
    guard = guards(seed)[guard_index]
    bank = frozen['bank']
    ordinary = tuple((state, teacher_label(bank,state,case,guard,'ordinary'))
                     for state in part['ordinary_states'])
    gate = BlindReuse(bank, ordinary, part['witness_states'], policy=policy,
                      seed=seed*1000+guard_index*10+POLICIES.index(policy))
    for i in range(20):
        state = gate.next_query()
        gate.observe(state, teacher_label(bank,state,case,guard,'witness',i))
    answers = tuple(gate.predict(state) for state in part['future_request_states'])
    actual = tuple(teacher_label(bank,state,case,guard,'evaluation') for state in part['future_request_states'])
    correct_count = sum(a is not None and a == t for a,t in zip(answers,actual))
    covered = sum(a is not None for a in answers)
    changed = sum(bank[state] != actual[i] for i,state in enumerate(part['future_request_states']))
    report = gate.report()
    return {'seed':seed,'guard_replicate':guard_index,
            'guard_id_teacher_only':guard,'case':case,'policy':policy,
            'partition_sha256':part['permutation_sha256'],
            'ordinary_labels':12,'witness_labels':20,'possible':12,
            'changed_future_answers':changed,
            'covered':covered,'correct':correct_count,'wrong':covered-correct_count,
            'abstained':12-covered, 'frozen_source_unchanged':digest_module(frozen['source'])==frozen['source_hash'],
            'frozen_expert_unchanged':fingerprint(frozen['expert'])==frozen['expert_hash'],
            'predicted_truth_overlap_sha256':sha256(bytes(x if x is not None else 2 for x in answers)).hexdigest(),
            'gate':report}


def run_study(seeds):
    if not seeds or any(seed not in DEV_SEEDS+RESERVED_SEEDS for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('INVALID_SEED_BATCH')
    rows=[]
    trainings=[]
    for seed in seeds:
        frozen=train_native(seed)
        trainings.append({'seed':seed, **{k:frozen[k] for k in ('source_hash','expert_hash','source_accuracy','expert_accuracy','source_cost','expert_cost')}})
        for gi in range(GUARDS_PER_SEED):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(trial(seed,gi,case,policy,frozen))
    summary={case:{policy:{key:sum(row[key] for row in rows if row['case']==case and row['policy']==policy)
                         for key in ('covered','correct','wrong','abstained','possible','changed_future_answers', 'ordinary_labels','witness_labels')}
                    for policy in POLICIES} for case in CASES}
    for case in CASES:
        for policy in POLICIES:
            summary[case][policy]['trials']=len([r for r in rows if r['case']==case and r['policy']==policy])
    return {'study':'MENTRA_V23_BLIND_NATIVE_REUSE','seeds':list(seeds),
            'cases':list(CASES),'policies':list(POLICIES),
            'source_training':trainings, 'summary':summary,'records':rows,
            'known_label_uses':sum(row['ordinary_labels']+row['witness_labels'] for row in rows)+
                sum(t['source_cost']['source_example_presentations']+t['expert_cost']['label_presentations'] for t in trainings),
            'environment':{'python':platform.python_version(),'torch':torch.__version__,'cpu_threads':torch.get_num_threads()},
            'limitations':['Only 5 independent neural training seeds in reserved phase; 6 guarded trials per seed correlated.',
                           'Only six visible input bits and 400 hand-enumerated exception templates.',
                           'Uniform random split independent of teacher case/hidden rule; no target-input preview.',
                           'Native frozen neural source and operator; no new neural training in reuse stage.',
                           'Coherent deception and unobserved postcheck drift cannot be identified from identical visible evidence.',
                           'Full repository CI not run by this script.']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True, choices=('development','fresh'))
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    results=run_study(DEV_SEEDS if args.phase=='development' else RESERVED_SEEDS)
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({'seeds':results['seeds'],'summary':results['summary'],'known_label_uses':results['known_label_uses']},sort_keys=True),flush=True)


if __name__=='__main__':
    main()
