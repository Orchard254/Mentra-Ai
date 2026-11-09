"""V22 teacher-only matched-budget selective reuse with native MentraLM.

All policies see the SAME 12 unlabeled deployment request inputs, 40 candidate
witness inputs, 12 ordinary target labels, and 20 witness labels. A teacher
holds their labels, rare guard identities, and post-verification transitions.
Each seed trains one source/expert pair shared among correlated guard trials.
"""
from __future__ import annotations
import argparse, json, platform, random
from pathlib import Path
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG, feature_bank, learn_source, source_accuracy, digest_module
from .neural_capacity_reuse import TinyOperator, operator_inputs, train_expert, correct, fingerprint
from .selective_uncertainty import SelectiveUncertainty, POLICIES, CLAUSES, STATES
from .progressive_hypothesis import applies, generate_clauses

DEV_SEEDS = (48301, 48302, 48303)
FRESH_SEEDS = (48401, 48402, 48403, 48404, 48405)
CASES = ('UNCHANGED','TRIPLE_EXCEPTION','FOUR_EXCEPTION','FIVE_EXCEPTION',
         'TWO_TRIPLE_EXCEPTIONS','ONE_FALSE_WITNESS','COHERENT_FALSE','POST_CERT_DRIFT')
TRIPLES=generate_clauses((3,))
GUARDS_PER_SEED=6
BUDGET=20

def selected_guards(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    return tuple(random.Random(f'V22|{seed}|GUARDS').sample(range(len(TRIPLES)),GUARDS_PER_SEED))

def physical_clause(guard, case):
    initial=TRIPLES[guard]
    if case not in ('FOUR_EXCEPTION','FIVE_EXCEPTION'):return initial
    remaining=[b for b in range(6) if not initial[0] & (1 << b)]
    added=remaining[:(1 if case=='FOUR_EXCEPTION' else 2)]
    bits=sum(1 << b for b in added)
    return initial[0] | bits, initial[1] | bits

def split(seed, guard, case):
    if (seed not in DEV_SEEDS+FRESH_SEEDS or guard not in selected_guards(seed)
            or case not in CASES):
        raise ValueError('UNREGISTERED_PARTITION')
    clause=physical_clause(guard,case)
    positives=[s for s in STATES if applies(s,clause)]
    negatives=[s for s in STATES if s not in positives]
    rng=random.Random(f'V22|{seed}|{guard}|{case}|PARTITION')
    for attempt in range(2000):
        rng.shuffle(positives);rng.shuffle(negatives)
        ordinary=tuple(negatives[:12])
        held=tuple(positives[:len(positives)//2]+negatives[12:12+12-len(positives)//2])
        witness=tuple(sorted(set(STATES)-set(ordinary)-set(held)))
        if len(witness)!=40:raise RuntimeError('INVALID_PARTITION')
        # Match the V21 teacher-aware pool constraint. This is a strong
        # simulation advantage supplied to ALL arms, not learned by controller.
        if all(any(applies(s,c) for s in witness) for c in CLAUSES):
            held=list(held);witness=list(witness)
            rng.shuffle(held);rng.shuffle(witness)
            return {'ordinary':ordinary,'requests':tuple(held),'witness':tuple(witness),
                    'partition_attempts':attempt+1}
    raise RuntimeError('UNREPRESENTATIVE_POOL')

def label(bank,s,case,guard,phase,idx=0):
    if phase not in ('ordinary','witness','evaluation') or case not in CASES:
        raise ValueError('INVALID_TEACHER_QUERY')
    v=bank[s]
    if case=='UNCHANGED':return v
    if case=='ONE_FALSE_WITNESS':return v ^ int(phase=='witness' and idx==0)
    if case in ('COHERENT_FALSE','POST_CERT_DRIFT') and phase!='evaluation':return v
    change=applies(s,physical_clause(guard,case))
    if case=='TWO_TRIPLE_EXCEPTIONS':change |= applies(s,TRIPLES[(guard+43)%len(TRIPLES)])
    return v^int(change)

def train_native(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2);torch.manual_seed(seed)
    shuffled=list(STATES);random.Random(seed+701).shuffle(shuffled)
    source=MentraLM(CFG)
    source_cost=learn_source(source,shuffled[:48],steps=80,seed=seed)
    source_hash=digest_module(source)
    bank=feature_bank(source,expose_concept=True)
    torch.manual_seed(seed+333)
    expert=TinyOperator()
    expert_cost=train_expert(expert,bank,shuffled[:40],shuffled[40:48],'xor_bit2',seed,cap=160)
    expert.eval()
    for p in expert.parameters():p.requires_grad_(False)
    expert_hash=fingerprint(expert)
    with torch.no_grad():predictions=tuple(int(x) for x in expert(operator_inputs(bank,'xor_bit2')).argmax(-1))
    return {'source':source,'expert':expert,'source_hash':source_hash,
            'expert_hash':expert_hash,'predictions':predictions,
            'source_accuracy':source_accuracy(source,STATES)[0],
            'expert_accuracy':correct(expert,bank,STATES,'xor_bit2')[0],
            'source_cost':source_cost,'expert_cost':expert_cost}

def trial(seed,guard,case,policy,frozen):
    if case not in CASES or policy not in POLICIES or guard not in selected_guards(seed):
        raise ValueError('UNREGISTERED_TRIAL')
    part=split(seed,guard,case)
    bank=frozen['predictions']
    ordinary_matches=all(label(bank,s,case,guard,'ordinary')==bank[s] for s in part['ordinary'])
    gate=SelectiveUncertainty(bank,part['witness'],part['requests'],policy=policy,
                              seed=seed*100000+guard*100+CASES.index(case)*10+POLICIES.index(policy))
    for i in range(BUDGET):
        query=gate.next_query()
        gate.observe(query,label(bank,query,case,guard,'witness',i))
    report=gate.report(ordinary_matches)
    predictions=[gate.predict(s,ordinary_matches) for s in part['requests']]
    covered=sum(x is not None for x in predictions)
    correct=sum(x is not None and x==label(bank,s,case,guard,'evaluation')
                for s,x in zip(part['requests'],predictions))
    changed=any(bank[s]!=label(bank,s,case,guard,'evaluation') for s in STATES)
    return {'seed':seed,'guard_teacher_only':guard,'case':case,'policy':policy,
            'partition_attempts':part['partition_attempts'],
            'ordinary_labels':12,'witness_labels':BUDGET,
            'correct':correct,'covered':covered,'wrong':covered-correct,'possible':12,
            'false_global':bool(report['global_reuse_certified'] and changed),
            'false_request_local':bool(report['request_local_certified'] and
                                       any(bank[s]!=label(bank,s,case,guard,'evaluation')
                                           for s in part['requests'])),
            'global_certified':report['global_reuse_certified'],
            'request_local_certified':report['request_local_certified'],
            'source_unchanged':digest_module(frozen['source'])==frozen['source_hash'],
            'expert_unchanged':fingerprint(frozen['expert'])==frozen['expert_hash'],
            'gate':report}

def run_study(seeds):
    rows=[];training=[]
    for seed in seeds:
        frozen=train_native(seed)
        training.append({'seed':seed,**{k:frozen[k] for k in
                     ('source_hash','expert_hash','source_accuracy','expert_accuracy','source_cost','expert_cost')}})
        for guard in selected_guards(seed):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(trial(seed,guard,case,policy,frozen))
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            group=[r for r in rows if r['case']==case and r['policy']==policy]
            summary[case][policy]={k:sum(r[k] for r in group) for k in
               ('correct','covered','wrong','possible','global_certified','request_local_certified',
                'false_global','false_request_local','ordinary_labels','witness_labels')}
            summary[case][policy]['trials']=len(group)
    return {'study':'MENTRA_V22_TRANSDUCTIVE_SELECTIVE_UNCERTAINTY',
            'seeds':list(seeds),'cases':list(CASES),'policies':list(POLICIES),
            'guards_per_seed':GUARDS_PER_SEED,'summary':summary,
            'training':training,'records':rows,
            'environment':{'python':platform.python_version(),
                           'torch':torch.__version__,'cpu_threads':torch.get_num_threads()},
            'limitations':['Known unlabeled evaluation input states (transductive); no access to their labels.',
                'Finite six-bit simulator, predefined 3/4-clause exception library.',
                'Teacher-aware partition guarantees potential exception witnesses for all modeled clauses.',
                'Seed-level frozen neural source/expert reused across correlated guard trials.',
                'Certification only; no new neural weights learned and no unlimited rule discovery.',
                'No authenticated teacher evidence or protection from post-certification drift.',
                'Original full-repository CI not run by this script.']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    result=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
