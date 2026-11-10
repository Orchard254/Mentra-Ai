"""V27 CPU-native comparison of old query scheduling vs program disagreement.

Teacher and test partition code lives here and never enters the learner. Full
matched current-task label budget: 12 ordinary + 20 witness, 12 future unseen.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path
import torch
from .blind_partitions import blind_partition
from .blind_reuse import CLAUSES, STATES
from .blind_reuse_study import teacher_label as old_teacher
from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, learn_source, source_accuracy, digest_module
from .neural_capacity_reuse import TinyOperator, operator_inputs, train_expert, correct, fingerprint
from .circuit_invention import CircuitInventionPatch
from .program_disagreement import ProgramDisagreementPatch

DEV_SEEDS = (53901, 53902, 53903)
FRESH_SEEDS = (54001, 54002, 54003, 54004, 54005)
REPLICATES = 6
POLICIES = ('v26_active', 'v27_active', 'v26_fixed', 'v27_fixed')
CASES = ('UNCHANGED', 'TRIPLE_EXCEPTION', 'TWO_TRIPLE_EXCEPTIONS',
         'PARITY3', 'PARITY4', 'XOR_PAIR_AND', 'PARITY5', 'HASHED_RANDOM',
         'FIVE_EXCEPTION', 'ONE_FALSE_WITNESS', 'COHERENT_FALSE', 'POST_CERT_DRIFT')
TRIPLES = tuple(c for c in CLAUSES if c[0].bit_count() == 3)


def split(seed, replicate):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS or type(replicate) is not int or replicate not in range(REPLICATES):
        raise ValueError('INVALID_PARTITION')
    return blind_partition(seed*100+replicate)


def hidden_choices(seed, replicate):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or type(replicate) is not int or replicate not in range(REPLICATES):
        raise ValueError('INVALID_TEACHER_CHOICE')
    bits = tuple(random.Random(f'MENTRA_V27|BIT_CHOICE|{seed}|{replicate}').sample(range(6), 5))
    guard = random.Random(f'MENTRA_V27|RULE_CHOICE|{seed}|{replicate}').randrange(len(TRIPLES))
    return bits, guard


def label(bank, state, case, *, seed, replicate, phase, query_index=0):
    if case not in CASES or phase not in ('ordinary','witness','evaluation') or state not in STATES:
        raise ValueError('INVALID_LABEL_REQUEST')
    bits, guard = hidden_choices(seed,replicate)
    if case in ('UNCHANGED','TRIPLE_EXCEPTION','TWO_TRIPLE_EXCEPTIONS','FIVE_EXCEPTION',
                'ONE_FALSE_WITNESS','COHERENT_FALSE','POST_CERT_DRIFT'):
        return old_teacher(bank, state, case, guard, phase, query_index)
    a = lambda i: (state >> bits[i]) & 1
    if case == 'PARITY3':delta=a(0)^a(1)^a(2)
    elif case == 'PARITY4':delta=a(0)^a(1)^a(2)^a(3)
    elif case == 'XOR_PAIR_AND':delta=(a(0)&a(1))^(a(2)&a(3))
    elif case == 'PARITY5':delta=a(0)^a(1)^a(2)^a(3)^a(4)
    elif case == 'HASHED_RANDOM':
        delta=hashlib.sha256(f'MENTRA_V27_RANDOM|{seed}|{replicate}|{state}'.encode()).digest()[0]&1
    else:raise ValueError('UNREACHABLE_CASE')
    return bank[state]^delta


def train_native(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    perm=list(STATES)
    random.Random(seed+701).shuffle(perm)
    model=MentraLM(CFG)
    source_cost=learn_source(model,perm[:48],steps=80,seed=seed)
    features=feature_bank(model,expose_concept=True)
    source_hash=digest_module(model)
    torch.manual_seed(seed+333)
    expert=TinyOperator()
    expert_cost=train_expert(expert,features,perm[:40],perm[40:48],'xor_bit2',seed,cap=160)
    expert.eval()
    for p in expert.parameters():p.requires_grad_(False)
    expert_hash=fingerprint(expert)
    with torch.no_grad():bank=tuple(int(v) for v in expert(operator_inputs(features,'xor_bit2')).argmax(-1))
    return {'source':model,'expert':expert,'bank':bank,
            'source_hash':source_hash,'expert_hash':expert_hash,
            'source_cost':source_cost,'expert_cost':expert_cost,
            'source_accuracy':source_accuracy(model,STATES)[0],
            'expert_accuracy':correct(expert,features,STATES,'xor_bit2')[0]}


def make_learner(policy,bank,ordinary,pool,seed,replicate):
    if policy not in POLICIES:raise ValueError('UNKNOWN_POLICY')
    cls=ProgramDisagreementPatch if policy.startswith('v27') else CircuitInventionPatch
    query_policy='patch_active' if policy.endswith('active') else 'patch_fixed'
    return cls(bank,ordinary,pool,policy=query_policy,seed=seed*1000+replicate)


def trial(seed,replicate,case,policy,frozen):
    if seed not in DEV_SEEDS+FRESH_SEEDS or replicate not in range(REPLICATES) or case not in CASES or policy not in POLICIES:
        raise ValueError('INVALID_TRIAL')
    part=split(seed,replicate)
    bank=frozen['bank']
    ordinary=tuple((s,label(bank,s,case,seed=seed,replicate=replicate,phase='ordinary'))
                   for s in part['ordinary_states'])
    started=time.process_time_ns()
    learner=make_learner(policy,bank,ordinary,part['witness_states'],seed,replicate)
    queries=[]
    for index in range(20):
        q=learner.next_query()
        queries.append(q)
        learner.observe(q,label(bank,q,case,seed=seed,replicate=replicate,phase='witness',query_index=index))
    predictions=tuple(learner.predict(s) for s in part['future_request_states'])
    report=learner.report()
    process_ns=time.process_time_ns()-started
    true_labels=tuple(label(bank,s,case,seed=seed,replicate=replicate,phase='evaluation')
                      for s in part['future_request_states'])
    answered=sum(p is not None for p in predictions)
    correct_count=sum(p is not None and p==t for p,t in zip(predictions,true_labels))
    return {'seed':seed,'replicate':replicate,'case':case,'policy':policy,
            'partition_sha256':part['permutation_sha256'],
            'query_sequence':queries,'future_prediction':predictions,
            'possible':12,'answered':answered,'correct':correct_count,
            'wrong':answered-correct_count,'abstained':12-answered,
            'old_expert_truth_changes':sum(bank[s]!=t for s,t in zip(part['future_request_states'],true_labels)),
            'ordinary_labels':12,'witness_labels':20,'cpu_process_ns':process_ns,
            'program_queries':report.get('program_query_count',0),
            'min_cost_programs':report.get('min_cost_consistent_program_count'),
            'program_status':report.get('induction_status'),
            'synthesized_expression':report.get('induced_program'),
            'neural_frozen':digest_module(frozen['source'])==frozen['source_hash'] and fingerprint(frozen['expert'])==frozen['expert_hash']}


def run(seeds):
    if type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):raise ValueError('INVALID_SEED_SET')
    rows=[];trained=[]
    for seed in seeds:
        net=train_native(seed)
        trained.append({'seed':seed,**{k:net[k] for k in ('source_hash','expert_hash','source_cost','expert_cost','source_accuracy','expert_accuracy')}})
        for replica in range(REPLICATES):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(trial(seed,replica,case,policy,net))
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            grp=[r for r in rows if r['case']==case and r['policy']==policy]
            summary[case][policy]={k:sum(r[k] for r in grp) for k in
                ('possible','answered','correct','wrong','abstained','program_queries','cpu_process_ns')}
            summary[case][policy]['trials']=len(grp)
    return {'study':'MENTRA_V27_PROGRAM_DISAGREEMENT','seeds':list(seeds),
            'cases':list(CASES),'policies':list(POLICIES),
            'summary':summary,'rows':rows,'trained':trained,
            'source_label_presentations':sum(r['source_cost']['source_example_presentations'] for r in trained),
            'expert_label_presentations':sum(r['expert_cost']['label_presentations'] for r in trained),
            'current_label_uses':32*len(rows),
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                            'cpu_threads':torch.get_num_threads()},
            'limitations':['Fixed six-bit Boolean operator grammar, not general language understanding.',
                'No neural weight update or new fundamental operators during relation learning.',
                'Matched teacher labels do not imply matched CPU or hypothesis search cost.',
                'Teacher dishonesty, concept drift and unknown rule families remain possible.',
                'Five independent trained neural models in fresh study; replications correlated.']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    data=run(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(json.dumps({'seeds':data['seeds'],'summary':data['summary']},sort_keys=True))
if __name__=='__main__':main()
