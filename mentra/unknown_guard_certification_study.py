"""Teacher-only V20 unknown-position triple conjunction evaluation.

The teacher generates a hidden feature mask/assignment. The neural student
receives raw six-bit states, frozen expert predictions and labels of selected
queries, never the chosen mask, target value, or true future outcomes.

The 3-literal family is RESEARCHER ENGINEERED; only the guard's bit positions and
signs are hidden. No new sensory features or open-domain operators are invented.
"""
from __future__ import annotations
import argparse,json,random,platform
from hashlib import sha256
from pathlib import Path
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG,feature_bank,learn_source,source_accuracy,digest_module
from .neural_capacity_reuse import TinyOperator,operator_inputs,train_expert,correct,fingerprint
from .unknown_guard_certification import CLAUSES,STATES,UnknownGuardCertifier,POLICIES,matches

DEV_SEEDS=(45101,45102,45103)
FRESH_SEEDS=(45201,45202,45203,45204,45205)
CASES=('IDENTICAL','HIDDEN_TRIPLE','DOUBLE_TRIPLE','FOUR_LITERAL',
       'ONE_FALSE_WITNESS','COHERENT_FALSE','POST_CERT_DRIFT')
GUARDS_PER_SEED=8
WITNESS_BUDGET=20


def hidden_guards(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    rng=random.Random(f'V20|{seed}|HIDDEN')
    return tuple(rng.sample(range(len(CLAUSES)),GUARDS_PER_SEED))


def _coverable(pool):
    # The set of candidate states must enable a full 3-literal covering design.
    return all(any(matches(s,c) for s in pool) for c in CLAUSES)


def partition(seed,hidden_index):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(hidden_index) is not int or not 0<=hidden_index<160:
        raise ValueError('INVALID_PARTITION')
    rng=random.Random(f'V20|{seed}|{hidden_index}|PARTITION')
    rare=[s for s in STATES if matches(s,CLAUSES[hidden_index])]
    normal=[s for s in STATES if s not in rare]
    for attempt in range(1000):
        rng.shuffle(rare);rng.shuffle(normal)
        ordinary=tuple(normal[:12]);held=tuple(rare[:4]+normal[12:20])
        witness=tuple(rare[4:]+normal[20:])
        assert len(ordinary)==12 and len(held)==12 and len(witness)==40
        if _coverable(witness):
            rng.shuffle(witness_list:=list(witness)); rng.shuffle(held_list:=list(held))
            return {'ordinary':ordinary,'heldout':tuple(held_list),
                    'witness':tuple(witness_list),'design_attempt':attempt+1}
    raise RuntimeError('NO_COVERABLE_PARTITION')


def train_native(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2);torch.manual_seed(seed)
    states=list(STATES);random.Random(seed+701).shuffle(states)
    source=MentraLM(CFG)
    source_cost=learn_source(source,states[:48],steps=80,seed=seed)
    source_hash=digest_module(source)
    bank=feature_bank(source,expose_concept=True)
    torch.manual_seed(seed+333)
    expert=TinyOperator()
    expert_cost=train_expert(expert,bank,states[:40],states[40:48],
                            'xor_bit2',seed,cap=120)
    expert.eval()
    for p in expert.parameters():p.requires_grad_(False)
    expert_hash=fingerprint(expert)
    with torch.no_grad():
        predictions=tuple(int(x) for x in expert(operator_inputs(bank,'xor_bit2')).argmax(-1))
    if source_hash!=digest_module(source) or expert_hash!=fingerprint(expert):
        raise RuntimeError('TRAINED_NEURAL_WEIGHTS_NOT_FROZEN')
    return {'source':source,'expert':expert,'source_hash':source_hash,
        'expert_hash':expert_hash,'predictions':predictions,
        'source_accuracy_all64':source_accuracy(source,STATES)[0],
        'expert_accuracy_all64':correct(expert,bank,STATES,'xor_bit2')[0],
        'source_cost':source_cost,'expert_cost':expert_cost}


def teacher_label(state,base,case,hidden_index,stage,probe_idx=0):
    if case not in CASES or stage not in ('ordinary','witness','evaluation'):
        raise ValueError('INVALID_TEACHER_CASE_OR_STAGE')
    if type(base) is not int or base not in (0,1):raise ValueError('INVALID_BASE')
    target=matches(state,CLAUSES[hidden_index])
    if case=='IDENTICAL':return base
    if case=='ONE_FALSE_WITNESS':return base^int(stage=='witness' and probe_idx==0)
    if case in ('COHERENT_FALSE','POST_CERT_DRIFT') and stage!='evaluation':return base
    if case=='DOUBLE_TRIPLE':
        second=(hidden_index+37)%160
        target=target or matches(state,CLAUSES[second])
    if case=='FOUR_LITERAL':
        mask,_=CLAUSES[hidden_index]
        extra=next(bit for bit in range(6) if not mask&(1<<bit))
        target=target and bool(state&(1<<extra))
    return base^int(target)


def evaluate(seed,hidden_index,case,policy,frozen):
    if (seed not in DEV_SEEDS+FRESH_SEEDS or hidden_index not in hidden_guards(seed)
            or case not in CASES or policy not in POLICIES):
        raise ValueError('UNREGISTERED_TRIAL')
    part=partition(seed,hidden_index)
    bank=frozen['predictions']
    ordinary_agree=all(teacher_label(s,bank[s],case,hidden_index,'ordinary')==bank[s] for s in part['ordinary'])
    gate=UnknownGuardCertifier(bank,part['witness'],policy=policy,
        seed=seed*100000+hidden_index*100+CASES.index(case)*10+POLICIES.index(policy),budget=WITNESS_BUDGET)
    for idx in range(WITNESS_BUDGET):
        s=gate.next_query()
        gate.observe(s,teacher_label(s,bank[s],case,hidden_index,'witness',idx))
    decision=gate.decision(ordinary_agree)
    covered=correct=wrong=0
    for s in part['heldout']:
        prediction=gate.selective(s,ordinary_agree)
        if prediction is not None:
            covered+=1
            yes=prediction==teacher_label(s,bank[s],case,hidden_index,'evaluation')
            correct+=int(yes);wrong+=int(not yes)
    true_wrong=sum(bank[s]!=teacher_label(s,bank[s],case,hidden_index,'evaluation') for s in STATES)
    return {'seed':seed,'hidden_guard_id_teacher_only':hidden_index,'case':case,'policy':policy,
        'ordinary_match':ordinary_agree,'ordinary_labels':len(part['ordinary']),
        'witness_labels':WITNESS_BUDGET,'heldout_possible':len(part['heldout']),
        'heldout_correct':correct,'heldout_covered':covered,'heldout_wrong':wrong,
        'globally_certified':decision['certified'],
        'false_global_certification':decision['certified'] and true_wrong>0,
        'weak_empirical_false_acceptance':decision['empirical_only_acceptance'] and true_wrong>0,
        'teacher_hidden_guard_seen_by_student':False,
        'frozen_source_unchanged':digest_module(frozen['source'])==frozen['source_hash'],
        'frozen_expert_unchanged':fingerprint(frozen['expert'])==frozen['expert_hash'],
        'partition_attempts':part['design_attempt'],
        'gate':decision}


def run_study(seeds):
    records=[];trainings=[]
    for seed in seeds:
        frozen=train_native(seed)
        trainings.append({k:frozen[k] for k in ('source_hash','expert_hash','source_accuracy_all64',
                                               'expert_accuracy_all64','source_cost','expert_cost')}|{'seed':seed})
        for guard in hidden_guards(seed):
            for case in CASES:
                for policy in POLICIES:
                    records.append(evaluate(seed,guard,case,policy,frozen))
        if digest_module(frozen['source'])!=frozen['source_hash'] or fingerprint(frozen['expert'])!=frozen['expert_hash']:
            raise RuntimeError('SOURCE_OR_EXPERT_MUTATED')
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            group=[r for r in records if r['case']==case and r['policy']==policy]
            summary[case][policy]={
                'trials':len(group),'certified':sum(r['globally_certified'] for r in group),
                'false_global':sum(r['false_global_certification'] for r in group),
                'weak_empirical_false':sum(r['weak_empirical_false_acceptance'] for r in group),
                'correct':sum(r['heldout_correct'] for r in group),
                'covered':sum(r['heldout_covered'] for r in group),
                'wrong':sum(r['heldout_wrong'] for r in group),
                'possible':sum(r['heldout_possible'] for r in group),
                'witness_labels':sum(r['witness_labels'] for r in group),
                'ordinary_labels':sum(r['ordinary_labels'] for r in group)}
    return {'study':'MENTRA_V20_UNSUPPLIED_FEATURE_POSITIONS','seeds':list(seeds),
        'guards_per_seed':GUARDS_PER_SEED,'cases':list(CASES),'policies':list(POLICIES),
        'frozen_neural_models':trainings,'records':records,'summary':summary,
        'environment':{'python':platform.python_version(),'torch':torch.__version__,
                       'threads':torch.get_num_threads()},
        'caveats':['Guard position unknown to learner, but 160-clause grammar is hand engineered.',
                   'Within-seed guards share one frozen neural model and are not independent seeds.',
                   'Observer has exact raw six-bit states; no unknown latent features learned.',
                   'Pool construction excludes hidden-rare states from ordinary training and ensures known-clause coverability.',
                   'Twenty new teacher labels per trial, plus 12 ordinary labels; full source pretraining billed separately.',
                   'A dishonest teacher or post-audit change can cause confident false certification.']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    data=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(data['summary'],sort_keys=True),flush=True)

if __name__=='__main__':main()
