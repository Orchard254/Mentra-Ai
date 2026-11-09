"""Teacher-only V21: new rule-family expansion versus matched question budgets.

Native MentraLM frozen neural features; target labels only answer selected probes.
The teacher owns hidden rules, partitions, and final heldout labels. Candidate
arity cap and raw six-bit coordinates are supplied by research design.
"""
from __future__ import annotations
import argparse,json,random,platform
from hashlib import sha256
from pathlib import Path
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG,feature_bank,learn_source,source_accuracy,digest_module
from .neural_capacity_reuse import TinyOperator,operator_inputs,train_expert,correct,fingerprint
from .progressive_hypothesis import ProgressiveCertifier,generate_clauses,STATES,POLICIES,applies

DEV_SEEDS=(47101,47102,47103)
FRESH_SEEDS=(47201,47202,47203,47204,47205)
CASES=('UNCHANGED','TRIPLE_EXCEPTION','FOUR_EXCEPTION','FIVE_EXCEPTION',
       'TWO_TRIPLE_EXCEPTIONS','ONE_FALSE_WITNESS','COHERENT_FALSE','POST_CERT_DRIFT')
GUARDS_PER_SEED=6
WITNESS_BUDGET=20
TRIPLES=generate_clauses((3,))

def selected_guards(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    return tuple(random.Random(f'V21|{seed}|GUARDS').sample(range(len(TRIPLES)),GUARDS_PER_SEED))

def actual_clause(guard,case):
    base=TRIPLES[guard]
    if case not in ('FOUR_EXCEPTION','FIVE_EXCEPTION'):return base
    extra=[b for b in range(6) if not base[0]&(1<<b)]
    arity=4 if case=='FOUR_EXCEPTION' else 5
    bits=extra[:arity-3]
    additional=sum(1<<b for b in bits)
    return base[0]|additional,base[1]|additional

def split(seed,guard,case):
    if seed not in DEV_SEEDS+FRESH_SEEDS or guard not in selected_guards(seed) or case not in CASES:
        raise ValueError('UNREGISTERED_PARTITION')
    clause=actual_clause(guard,case)
    positives=[s for s in STATES if applies(s,clause)]
    negative=[s for s in STATES if s not in positives]
    rng=random.Random(f'V21|{seed}|{guard}|{case}|PARTITION')
    # One or more guaranteed hidden positives in both heldout and witness;
    # experimental stratification is teacher-only but a significant advantage.
    for attempt in range(2000):
        rng.shuffle(positives);rng.shuffle(negative)
        ordinary=tuple(negative[:12]);held=tuple(positives[:len(positives)//2]+negative[12:12+12-len(positives)//2])
        remaining=set(STATES)-set(ordinary)-set(held)
        witness=tuple(sorted(remaining))
        if len(witness)!=40:raise RuntimeError('INVALID_PARTITION_LENGTH')
        # For honest cases, protect existence of at least one witness state for
        # every triple or quadruple rule; still only 20 can be queried.
        if all(any(applies(s,clause) for s in witness) for clause in generate_clauses((3,4))):
            held=list(held);witness=list(witness)
            rng.shuffle(held);rng.shuffle(witness)
            return {'ordinary':ordinary,'heldout':tuple(held),'witness':tuple(witness),'attempts':attempt+1}
    raise RuntimeError('NO_REPRESENTATIVE_WITNESS_POOL')

def target_label(bank,s,case,guard,stage,query_idx=0):
    if case not in CASES or stage not in ('ordinary','witness','evaluation'):raise ValueError('INVALID_TEACHER_CALL')
    v=bank[s]
    if case=='UNCHANGED':return v
    if case=='ONE_FALSE_WITNESS':return v^int(stage=='witness' and query_idx==0)
    if case in ('COHERENT_FALSE','POST_CERT_DRIFT') and stage!='evaluation':return v
    changed=applies(s,actual_clause(guard,case))
    if case=='TWO_TRIPLE_EXCEPTIONS':changed |= applies(s,TRIPLES[(guard+43)%len(TRIPLES)])
    return v^int(changed)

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
    expert_cost=train_expert(expert,bank,shuffled[:40],shuffled[40:48],'xor_bit2',seed,cap=120)
    expert.eval()
    for p in expert.parameters():p.requires_grad_(False)
    expert_hash=fingerprint(expert)
    with torch.no_grad():predictions=tuple(int(x) for x in expert(operator_inputs(bank,'xor_bit2')).argmax(-1))
    return {'source':source,'expert':expert,'source_hash':source_hash,'expert_hash':expert_hash,
            'predictions':predictions,'source_accuracy':source_accuracy(source,STATES)[0],
            'expert_accuracy':correct(expert,bank,STATES,'xor_bit2')[0],
            'source_cost':source_cost,'expert_cost':expert_cost}

def trial(seed,guard,case,policy,frozen):
    part=split(seed,guard,case)
    bank=frozen['predictions']
    # All four methods receive same 12 ordinary labels, same 40-state witness pool,
    # 20 witness labels; no teacher hidden clause supplied to student.
    ordinary_matches=all(target_label(bank,s,case,guard,'ordinary')==bank[s] for s in part['ordinary'])
    gate=ProgressiveCertifier(bank,part['witness'],policy=policy,
        seed=seed*100000+guard*100+CASES.index(case)*10+POLICIES.index(policy))
    for i in range(WITNESS_BUDGET):
        s=gate.next_query()
        gate.observe(s,target_label(bank,s,case,guard,'witness',i))
    verdict=gate.evaluate(ordinary_matches)
    correct=covered=wrong=0
    for s in part['heldout']:
        value=gate.predict(s,ordinary_matches)
        if value is not None:
            covered+=1
            yes=value==target_label(bank,s,case,guard,'evaluation')
            correct+=int(yes);wrong+=int(not yes)
    truth_has_shift=any(bank[s]!=target_label(bank,s,case,guard,'evaluation') for s in STATES)
    return {'seed':seed,'guard_index_teacher_only':guard,'case':case,'policy':policy,
            'partition_attempts':part['attempts'],'ordinary_labels':12,'witness_labels':20,
            'correct':correct,'covered':covered,'wrong':wrong,'possible':12,
            'global_certified':verdict['globally_certified'],
            'false_global':verdict['globally_certified'] and truth_has_shift,
            'weak_false':verdict['empirical_acceptance'] and truth_has_shift,
            'frozen_source_unchanged':digest_module(frozen['source'])==frozen['source_hash'],
            'frozen_expert_unchanged':fingerprint(frozen['expert'])==frozen['expert_hash'],
            'hidden_guard_provided_to_student':False,'gate':verdict}

def run_study(seeds):
    records=[];training=[]
    for seed in seeds:
        frozen=train_native(seed)
        training.append({'seed':seed,**{k:frozen[k] for k in ('source_hash','expert_hash','source_accuracy','expert_accuracy','source_cost','expert_cost')}})
        for guard in selected_guards(seed):
            for case in CASES:
                for policy in POLICIES:records.append(trial(seed,guard,case,policy,frozen))
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            rows=[r for r in records if r['case']==case and r['policy']==policy]
            summary[case][policy]={k:sum(r[k] for r in rows) for k in ('global_certified','false_global','weak_false','correct','covered','wrong','possible','witness_labels','ordinary_labels')}
            summary[case][policy]['trials']=len(rows)
    return {'study':'MENTRA_V21_PROGRESSIVE_HYPOTHESIS','seeds':list(seeds),'cases':list(CASES),
            'policies':list(POLICIES),'guards_per_seed':GUARDS_PER_SEED,'summary':summary,
            'training':training,'records':records,
            'environment':{'python':platform.python_version(),'torch':torch.__version__,'cpu_threads':torch.get_num_threads()},
            'limitations':['Six given bits, predesigned conjunction grammar capped at four literals.',
              'Candidate generation extends arity in advance, not learned new feature discovery.',
              'Teacher-aware partitions guarantee some rare positives in witness and heldout, without revealing positions.',
              'All independent models share seed-level expert; repeated guards are correlated.',
              'No truth against coordinated dishonest teacher or post-cert drift.',
              'No neural updates during certification, and full repo CI not run.']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=('development','fresh'))
    p.add_argument('--output',required=True);a=p.parse_args()
    result=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
