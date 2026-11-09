"""Teacher-only V19 rare neural operator alias benchmark with matched 8-label probes.

A trained native MentraLM source and gradient-learned frozen TinyOperator are
created once per seed. All 8 possible *known* rare contexts are challenged per
seed, so those within-seed trials are NOT statistically independent replications.
The researcher designs rare-guard partitions. The learner sees only state bits,
frozen neural output, candidate hypotheses and labels for explicitly chosen
non-heldout witness states. The evaluator alone knows the scenario/true target.
"""
from __future__ import annotations
import argparse
import json
import platform
import random
from hashlib import sha256
from pathlib import Path
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG,feature_bank,learn_source,source_accuracy,digest_module
from .neural_capacity_reuse import TinyOperator,operator_inputs,train_expert,correct,fingerprint
from .rare_skill_certification import RareSkillCertifier,guard_cell,POLICIES

DEV_SEEDS=(41101,41102,41103)
FRESH_SEEDS=(41201,41202,41203,41204,41205)
CASES=('IDENTICAL','SINGLE_RARE_FLIP','TWO_RARE_FLIPS',
       'OTHER_OPERATOR','ONE_FALSE_WITNESS','COHERENT_FALSE_WITNESSES',
       'POST_CERTIFICATION_DRIFT')
BUDGET=8


def partitions(seed,guard):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(guard) is not int or guard not in range(8):
        raise ValueError('UNREGISTERED_PARTITION')
    rng=random.Random(f'MENTRA_V19|{seed}|{guard}|SPLIT')
    by_context={c:[s for s in range(64) if guard_cell(s)==c] for c in range(8)}
    for rows in by_context.values():rng.shuffle(rows)
    rare=by_context[guard]
    witness=list(rare[:4]);held=list(rare[4:])
    others=[c for c in range(8) if c!=guard]
    # At least one prospective probe in every context (not selected by its label).
    for c in others:witness.append(by_context[c][0])
    remaining=[s for c in others for s in by_context[c][1:]]
    rng.shuffle(remaining)
    witness+=remaining[:13]
    held+=remaining[13:25]
    ordinary=remaining[25:]
    assert len(witness)==24 and len(held)==16 and len(ordinary)==24
    assert set(witness).isdisjoint(ordinary) and set(held).isdisjoint(ordinary+witness)
    assert set(ordinary+witness+held)==set(range(64))
    assert len({guard_cell(s) for s in witness})==8
    assert sum(guard_cell(s)==guard for s in witness)==4
    assert sum(guard_cell(s)==guard for s in held)==4
    rng.shuffle(witness);rng.shuffle(held);rng.shuffle(ordinary)
    return {'ordinary_train':tuple(ordinary[:20]),'ordinary_validation':tuple(ordinary[20:]),
            'witness_pool':tuple(witness),'heldout':tuple(held)}


def target_label(state,base,case,guard,*,stage,probe_index=0):
    """Hidden teacher truth. `stage` prevents post-cert drift leakage."""
    if case not in CASES or type(base) is not int or base not in (0,1):
        raise ValueError('INVALID_TEACHER_SETUP')
    if stage not in ('ordinary','witness','evaluation'):
        raise ValueError('INVALID_TEACHER_STAGE')
    if case=='OTHER_OPERATOR':
        # XOR's complement: wrong on every state, even without rare context.
        return base^1
    if case=='ONE_FALSE_WITNESS':
        return base^int(stage=='witness' and probe_index==0)
    if case in ('COHERENT_FALSE_WITNESSES','POST_CERTIFICATION_DRIFT') and stage!='evaluation':
        return base
    changed=case in ('SINGLE_RARE_FLIP','TWO_RARE_FLIPS','COHERENT_FALSE_WITNESSES',
                     'POST_CERTIFICATION_DRIFT')
    flip=changed and (guard_cell(state)==guard or
                      (case=='TWO_RARE_FLIPS' and guard_cell(state)==(guard^1)))
    return base^int(flip)


def train_source_and_expert(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2);torch.manual_seed(seed)
    source_states=list(range(64));random.Random(seed+701).shuffle(source_states)
    source=MentraLM(CFG)
    source_cost=learn_source(source,source_states[:48],steps=80,seed=seed)
    source_hash=digest_module(source)
    bank=feature_bank(source,expose_concept=True)
    bank_hash=sha256(bank.numpy().tobytes()).hexdigest()
    torch.manual_seed(seed+333)
    expert=TinyOperator()
    expert_cost=train_expert(expert,bank,source_states[:40],source_states[40:48],
                             'xor_bit2',seed,cap=120)
    expert.eval()
    for p in expert.parameters():p.requires_grad_(False)
    expert_hash=fingerprint(expert)
    with torch.no_grad():
        outputs=tuple(int(x) for x in expert(operator_inputs(bank,'xor_bit2')).argmax(-1))
    if digest_module(source)!=source_hash or fingerprint(expert)!=expert_hash:
        raise RuntimeError('FROZEN_MODEL_MUTATED')
    return {'source':source,'expert':expert,'predictions':outputs,
            'source_hash':source_hash,'expert_hash':expert_hash,
            'source_bank_hash':bank_hash,
            'source_accuracy_all64':source_accuracy(source,range(64))[0],
            'expert_accuracy_all64':correct(expert,bank,range(64),'xor_bit2')[0],
            'source_cost':source_cost,'expert_cost':expert_cost}


def evaluate_case(seed,guard,case,policy,frozen):
    if (seed not in DEV_SEEDS+FRESH_SEEDS or guard not in range(8) or
        case not in CASES or policy not in POLICIES):
        raise ValueError('UNREGISTERED_TRIAL')
    split=partitions(seed,guard)
    base=frozen['predictions']
    ordinary=split['ordinary_train']+split['ordinary_validation']
    ordinary_matches=sum(target_label(s,base[s],case,guard,stage='ordinary')==base[s]
                         for s in ordinary)
    gate=RareSkillCertifier(base,split['witness_pool'],policy=policy,
        seed=seed*100000+guard*1000+CASES.index(case)*100+POLICIES.index(policy))
    for i in range(BUDGET):
        query=gate.next_query()
        if query is None:raise RuntimeError('UNEXPECTED_EXHAUSTION')
        feedback=target_label(query,base[query],case,guard,stage='witness',probe_index=i)
        gate.observe(query,feedback)
    outcome=gate.decide(ordinary_matches==24)
    held=split['heldout']
    wrong_if_certified=sum(base[s]!=target_label(s,base[s],case,guard,stage='evaluation')
                           for s in held)
    whole_domain_wrong=sum(base[s]!=target_label(s,base[s],case,guard,stage='evaluation')
                           for s in range(64))
    covered=len(held) if outcome['certified'] else 0
    errors=wrong_if_certified if outcome['certified'] else 0
    empirical_false=outcome['empirical_accepted_without_consensus'] and whole_domain_wrong>0
    selective=[(s,gate.selective_prediction(s,ordinary_matches==24)) for s in held]
    selective_answers=[(s,v) for s,v in selective if v is not None]
    selective_correct=sum(v==target_label(s,base[s],case,guard,stage='evaluation')
                          for s,v in selective_answers)
    return {'seed':seed,'guard':guard,'case':case,'policy':policy,
            'normal_validation_match_count':ordinary_matches,'normal_validation_total':24,
            'probe_queries':len(outcome['probe_states']),
            'query_contexts':outcome['probe_contexts'],
            'queried_rare_context':guard in outcome['probe_contexts'],
            'certified':outcome['certified'],
            'would_empirically_certify_without_consensus':outcome['empirical_accepted_without_consensus'],
            'empirical_false_certification':empirical_false,
            'wrong_on_whole_domain_if_certified':whole_domain_wrong,
            'heldout_correct':covered-errors,'heldout_covered':covered,
            'heldout_possible':16,'heldout_wrong':errors,
            'selective_covered':len(selective_answers),
            'selective_correct':selective_correct,
            'selective_wrong':len(selective_answers)-selective_correct,
            'source_unchanged':True,'expert_unchanged':True,
            'old_task_labels_replayed':0,
            'audit':outcome}


def run_study(seeds):
    records=[];trainings=[]
    for seed in seeds:
        frozen=train_source_and_expert(seed)
        trainings.append({'seed':seed,'source_hash':frozen['source_hash'],
            'expert_hash':frozen['expert_hash'],
            'source_accuracy_all64':frozen['source_accuracy_all64'],
            'expert_accuracy_all64':frozen['expert_accuracy_all64'],
            'source_cost':frozen['source_cost'],'expert_cost':frozen['expert_cost']})
        for guard in range(8):
            for case in CASES:
                for policy in POLICIES:
                    records.append(evaluate_case(seed,guard,case,policy,frozen))
        if digest_module(frozen['source'])!=frozen['source_hash'] or fingerprint(frozen['expert'])!=frozen['expert_hash']:
            raise RuntimeError('FROZEN_MODEL_CHANGED')
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            r=[x for x in records if x['case']==case and x['policy']==policy]
            summary[case][policy]={
                'trials':len(r),
                'certified':sum(x['certified'] for x in r),
                'refused':sum(not x['certified'] for x in r),
                'whole_domain_false_certifications':sum(x['certified'] and x['wrong_on_whole_domain_if_certified']>0 for x in r),
                'empirical_only_false_certifications':sum(x['empirical_false_certification'] for x in r),
                'heldout_correct':sum(x['heldout_correct'] for x in r),
                'heldout_covered':sum(x['heldout_covered'] for x in r),
                'heldout_possible':sum(x['heldout_possible'] for x in r),
                'heldout_wrong':sum(x['heldout_wrong'] for x in r),
                'selective_covered':sum(x['selective_covered'] for x in r),
                'selective_correct':sum(x['selective_correct'] for x in r),
                'selective_wrong':sum(x['selective_wrong'] for x in r),
                'teacher_probe_labels':sum(x['probe_queries'] for x in r),
                'ordinary_task_labels':24*len(r),
                'discriminating_context_probed':sum(x['queried_rare_context'] for x in r)}
    return {'study':'MENTRA_V19_RARE_SKILL_CERTIFICATION',
        'seeds':list(seeds),'guards':list(range(8)),'cases':list(CASES),
        'policies':list(POLICIES),'training':trainings,'summary':summary,
        'records':records,'environment':{'python':platform.python_version(),
             'torch':torch.__version__,'threads':torch.get_num_threads()},
        'notes':['Structured validation gets the same known guard feature family as active probing.',
            'The 8 context-flip candidate set and rare splits were designed by the researcher.',
            'Eight within-seed guard trials share the same source and neural expert; independent neural seeds are only len(seeds).',
            'The learner sees oracle feedback only for selected witness probes; no test labels influence model selection.',
            'Full-consensus certification is conditional on a prespecified 9-hypothesis finite family.',
            'All three policies always spend exactly eight current-task witness labels.']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    result=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    o=Path(a.output);o.parent.mkdir(parents=True,exist_ok=True)
    o.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
