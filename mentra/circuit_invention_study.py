"""V26 CPU-native study of new Boolean structure synthesis vs V25 fixed library.

The grammar is generic but deliberately bounded: input literals and AND/OR/XOR
with at most three binary gates. All task choices, target labels and future
requests remain outside learner code. Four arms share exactly 12+20 labels.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import platform
import random
import time
from pathlib import Path
import torch
from .blind_partitions import blind_partition
from .blind_reuse import CLAUSES, STATES
from .blind_reuse_study import teacher_label as v23_teacher_label
from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, learn_source, source_accuracy, digest_module
from .neural_capacity_reuse import TinyOperator, operator_inputs, train_expert, correct, fingerprint
from .shadow_adequacy import ShadowBackoffPatch
from .circuit_invention import CircuitInventionPatch, enumerate_circuits

DEV_SEEDS = (53701, 53702, 53703)
FRESH_SEEDS = (53801, 53802, 53803, 53804, 53805)
REPLICATES = 6
POLICIES = ('v25_fixed', 'synth_fixed', 'v25_active', 'synth_active')
CASES = ('UNCHANGED', 'TRIPLE_EXCEPTION', 'TWO_TRIPLE_EXCEPTIONS',
         'PARITY3', 'PARITY4', 'XOR_PAIR_AND',
         'PARITY5', 'HASHED_RANDOM', 'FIVE_EXCEPTION',
         'ONE_FALSE_WITNESS', 'COHERENT_FALSE', 'POST_CERT_DRIFT')
TRIPLES = tuple(c for c in CLAUSES if c[0].bit_count()==3)


def split(seed, replicate):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS or type(replicate) is not int or replicate not in range(REPLICATES):
        raise ValueError('INVALID_PARTITION')
    return blind_partition(seed * 100 + replicate)


def hidden_choices(seed, replicate):
    if seed not in DEV_SEEDS+FRESH_SEEDS or replicate not in range(REPLICATES):
        raise ValueError('INVALID_HIDDEN_CHOICES')
    bits = tuple(random.Random(f'MENTRA_V26|BIT_CHOICE|{seed}|{replicate}').sample(range(6), 5))
    guard = random.Random(f'MENTRA_V26|RULE_CHOICE|{seed}|{replicate}').randrange(len(TRIPLES))
    return bits, guard


def label(bank, state, case, *, seed, replicate, phase, query_index=0):
    if (type(state) is not int or state not in STATES or case not in CASES or
            phase not in ('ordinary', 'witness', 'evaluation') or
            seed not in DEV_SEEDS + FRESH_SEEDS or replicate not in range(REPLICATES)):
        raise ValueError('INVALID_LABEL_REQUEST')
    bits, guard = hidden_choices(seed,replicate)
    if case in ('UNCHANGED','TRIPLE_EXCEPTION','TWO_TRIPLE_EXCEPTIONS',
                'FIVE_EXCEPTION','ONE_FALSE_WITNESS',
                'COHERENT_FALSE','POST_CERT_DRIFT'):
        return v23_teacher_label(bank, state, case, guard, phase, query_index)
    b = lambda i: (state >> bits[i]) & 1
    if case == 'PARITY3':
        delta = b(0) ^ b(1) ^ b(2)
    elif case == 'PARITY4':
        delta = b(0) ^ b(1) ^ b(2) ^ b(3)
    elif case == 'XOR_PAIR_AND':
        delta = (b(0) & b(1)) ^ (b(2) & b(3))
    elif case == 'PARITY5':
        delta = b(0) ^ b(1) ^ b(2) ^ b(3) ^ b(4)
    elif case == 'HASHED_RANDOM':
        material = f'MENTRA_V26_RANDOM_TEACHER|{seed}|{replicate}|{state}'.encode()
        delta = sha256(material).digest()[0] & 1
    else:
        raise ValueError('INVALID_CASE')
    return bank[state] ^ delta


def train_native(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_TRAIN_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    shuffled = list(STATES)
    random.Random(seed + 701).shuffle(shuffled)
    source = MentraLM(CFG)
    source_cost = learn_source(source, shuffled[:48], steps=80, seed=seed)
    features = feature_bank(source, expose_concept=True)
    source_sha = digest_module(source)
    torch.manual_seed(seed + 333)
    expert = TinyOperator()
    expert_cost = train_expert(expert, features, shuffled[:40], shuffled[40:48],
                              'xor_bit2', seed, cap=160)
    expert.eval()
    for p in expert.parameters(): p.requires_grad_(False)
    expert_sha = fingerprint(expert)
    with torch.no_grad():
        bank = tuple(int(v) for v in expert(operator_inputs(features,'xor_bit2')).argmax(-1))
    return {'source':source,'expert':expert,'bank':bank,
            'source_sha':source_sha,'expert_sha':expert_sha,
            'source_accuracy':source_accuracy(source,STATES)[0],
            'expert_accuracy':correct(expert,features,STATES,'xor_bit2')[0],
            'source_cost':source_cost,'expert_cost':expert_cost}


def make_learner(policy,bank,ordinary,witness,seed,replicate):
    if policy not in POLICIES:
        raise ValueError('INVALID_POLICY')
    cls = CircuitInventionPatch if policy.startswith('synth') else ShadowBackoffPatch
    schedule = 'patch_active' if policy.endswith('active') else 'patch_fixed'
    return cls(bank,ordinary,witness,policy=schedule,seed=seed*1000+replicate)


def trial(seed,replicate,case,policy,frozen):
    if seed not in DEV_SEEDS+FRESH_SEEDS or replicate not in range(REPLICATES) or case not in CASES or policy not in POLICIES:
        raise ValueError('INVALID_TRIAL')
    part=split(seed,replicate)  # independent of hidden teacher choice
    bank=frozen['bank']
    ordinary=tuple((s,label(bank,s,case,seed=seed,replicate=replicate,phase='ordinary'))
                   for s in part['ordinary_states'])
    started=time.process_time_ns()
    learner=make_learner(policy,bank,ordinary,part['witness_states'],seed,replicate)
    queries=[]
    for i in range(20):
        q=learner.next_query()
        queries.append(q)
        learner.observe(q,label(bank,q,case,seed=seed,replicate=replicate,
                                phase='witness',query_index=i))
    prediction=tuple(learner.predict(s) for s in part['future_request_states'])
    report=learner.report()
    cpu_ns=time.process_time_ns()-started
    truth=tuple(label(bank,s,case,seed=seed,replicate=replicate,phase='evaluation')
                for s in part['future_request_states'])
    answered=sum(y is not None for y in prediction)
    correct_count=sum(y is not None and y==t for y,t in zip(prediction,truth))
    return {'seed':seed,'replicate':replicate,'case':case,'policy':policy,
            'partition_sha256':part['permutation_sha256'],
            'query_sequence':queries,'future_prediction':prediction,
            'correct':correct_count,'answered':answered,'wrong':answered-correct_count,
            'possible':12,'abstained':12-answered,
            'changed_future_truth':sum(bank[s]!=t for s,t in zip(part['future_request_states'],truth)),
            'ordinary_labels':12,'witness_labels':20,'cpu_process_ns':cpu_ns,
            'induced_gate_cost':report.get('induced_gate_cost'),
            'induced_program':report.get('induced_program'),
            'induction_status':report.get('induction_status'),
            'min_cost_consistent_program_count':report.get('min_cost_consistent_program_count'),
            'source_expert_frozen':digest_module(frozen['source'])==frozen['source_sha'] and
                                   fingerprint(frozen['expert'])==frozen['expert_sha'],
            'structural_gap_supported':report.get('structural_gap_supported',False)}


def run(seeds):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    rows=[];pretraining=[]
    for seed in seeds:
        frozen=train_native(seed)
        pretraining.append({'seed':seed,**{k:frozen[k] for k in
            ('source_sha','expert_sha','source_accuracy','expert_accuracy','source_cost','expert_cost')}})
        for replicate in range(REPLICATES):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(trial(seed,replicate,case,policy,frozen))
    summ={}
    for case in CASES:
        summ[case]={}
        for policy in POLICIES:
            rr=[r for r in rows if r['case']==case and r['policy']==policy]
            summ[case][policy]={k:sum(row[k] for row in rr) for k in
                 ('correct','answered','wrong','possible','abstained','changed_future_truth','cpu_process_ns')}
            summ[case][policy]['induced_trials']=sum(row['induction_status']=='MIN_COST_PROGRAMS' for row in rr)
            summ[case][policy]['trial_count']=len(rr)
    return {'study':'MENTRA_V26_INDUCTIVE_CIRCUIT_INVENTION', 'seeds':list(seeds),
            'cases':list(CASES),'policies':list(POLICIES),
            'candidate_counts_by_gate':[len(v) for v in enumerate_circuits()],
            'summary':summ,'rows':rows,'pretraining':pretraining,
            'source_label_presentations':sum(r['source_cost']['source_example_presentations'] for r in pretraining),
            'expert_label_presentations':sum(r['expert_cost']['label_presentations'] for r in pretraining),
            'current_task_label_uses':32*len(rows),
            'environment':{'torch':torch.__version__,'python':platform.python_version(),
                           'cpu_threads':torch.get_num_threads()},
            'limitations':['Six raw bits and a pre-selected Boolean operator grammar; no new primitive invented.',
                'No shared-trainable-neural-weight learning, old operator kept frozen.',
                'Finite hypothesis selection, not guaranteed truth for out-of-family patterns.',
                'Synthesis CPU and memory exceed fixed-library baseline; equal teacher labels do not equal compute.',
                'Teacher deception and post-check drift are unobservable from identical visible evidence.',
                'Within-seed cases correlated; five independent native neural runs in fresh phase.']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('development','fresh'),required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    data=run(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'seeds':data['seeds'],'summary':data['summary'],
                      'candidate_counts_by_gate':data['candidate_counts_by_gate']},
                      sort_keys=True),flush=True)


if __name__=='__main__':
    main()
