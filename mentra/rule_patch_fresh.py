"""V24 fresh native CPU learner/verification comparison; lock before reserved seeds.

Four equal-label arms, independent seed-only test partitions. All target labels
stay in teacher-only code. Native model and expert learn source/old operator;
revised concepts live in compact symbolic states, not neural parameter updates.
"""
from __future__ import annotations
import argparse,json,platform,random
from pathlib import Path
import torch
from .model import MentraLM
from .neural_concept_bridge import CFG,feature_bank,learn_source,source_accuracy,digest_module
from .neural_capacity_reuse import TinyOperator,operator_inputs,train_expert,correct,fingerprint
from .blind_partitions import blind_partition
from .blind_reuse import BlindReuse,CLAUSES,STATES
from .blind_reuse_study import CASES,teacher_label
from .rule_patch import OnlineRulePatch

DEV_SEEDS=(49701,49702,49703)
FRESH_SEEDS=(49801,49802,49803,49804,49805)
POLICIES=('patch_active','patch_fixed','patch_random','verify_only')
GUARDS_PER_SEED=6
TRIPLES=tuple(c for c in CLAUSES if c[0].bit_count()==3)


def selected_guards(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    return tuple(random.Random(f'MENTRA_V24|{seed}|TEACHER_GUARDS').sample(range(len(TRIPLES)),6))


def split(seed,replicate):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(replicate) is not int or replicate not in range(6):
        raise ValueError('INVALID_REPLICATE')
    return blind_partition(seed*100+replicate)


def train_native(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    shuffled=list(STATES)
    random.Random(seed+701).shuffle(shuffled)
    source=MentraLM(CFG)
    source_cost=learn_source(source,shuffled[:48],steps=80,seed=seed)
    source_hash=digest_module(source)
    features=feature_bank(source,expose_concept=True)
    torch.manual_seed(seed+333)
    expert=TinyOperator()
    expert_cost=train_expert(expert,features,shuffled[:40],shuffled[40:48],'xor_bit2',seed,cap=160)
    expert.eval()
    for param in expert.parameters():param.requires_grad_(False)
    expert_hash=fingerprint(expert)
    with torch.no_grad():bank=tuple(int(v) for v in expert(operator_inputs(features,'xor_bit2')).argmax(-1))
    return {'source':source,'expert':expert,'bank':bank,'source_hash':source_hash,
            'expert_hash':expert_hash,'source_cost':source_cost,'expert_cost':expert_cost,
            'source_accuracy':source_accuracy(source,STATES)[0],
            'expert_accuracy':correct(expert,features,STATES,'xor_bit2')[0]}


def trial(seed,replicate,case,policy,frozen):
    if seed not in DEV_SEEDS+FRESH_SEEDS or replicate not in range(6) or case not in CASES or policy not in POLICIES:
        raise ValueError('INVALID_TRIAL')
    part=split(seed,replicate)  # teacher-independent, no rule/labels/request preview
    guard=selected_guards(seed)[replicate]
    bank=frozen['bank']
    ordinary=tuple((s,teacher_label(bank,s,case,guard,'ordinary')) for s in part['ordinary_states'])
    if policy=='verify_only':
        gate=BlindReuse(bank,ordinary,part['witness_states'],policy='blind_fixed',seed=seed*1000+replicate)
    else:
        gate=OnlineRulePatch(bank,ordinary,part['witness_states'],policy=policy,
                             seed=seed*1000+replicate*10+POLICIES.index(policy))
    for i in range(20):
        q=gate.next_query();gate.observe(q,teacher_label(bank,q,case,guard,'witness',i))
    requested=part['future_request_states']
    prediction=tuple(gate.predict(s) for s in requested)
    truth=tuple(teacher_label(bank,s,case,guard,'evaluation') for s in requested)
    covered=sum(p is not None for p in prediction)
    correct=sum(p is not None and p==t for p,t in zip(prediction,truth))
    report=gate.report()
    return {'seed':seed,'guard_replicate':replicate,'case':case,'policy':policy,
            'partition_sha256':part['permutation_sha256'],
            'answered':covered,'correct':correct,'wrong':covered-correct,
            'possible':12,'abstained':12-covered,
            'changed_truth':sum(bank[s]!=t for s,t in zip(requested,truth)),
            'ordinary_labels':12,'witness_labels':20,
            'actionable_revision':int(report.get('actionable_revised_concept',False)),
            'unique_revision':int(report.get('unique_revised_concept',False)),
            'counterexamples':report.get('distinct_counterexamples',None),
            'neural_fingerprints_unchanged':digest_module(frozen['source'])==frozen['source_hash'] and
                fingerprint(frozen['expert'])==frozen['expert_hash'],
            'evidence_digest':report.get('evidence_sha256',report.get('evidence_trace_sha256'))}


def run(seeds):
    if type(seeds) not in (list,tuple) or not seeds or len(set(seeds))!=len(seeds) or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    rows=[];training=[]
    for seed in seeds:
        frozen=train_native(seed)
        training.append({'seed':seed,**{k:frozen[k] for k in
                     ('source_hash','expert_hash','source_accuracy','expert_accuracy','source_cost','expert_cost')}})
        for gi in range(GUARDS_PER_SEED):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(trial(seed,gi,case,policy,frozen))
    summary={case:{policy:{key:sum(r[key] for r in rows if r['case']==case and r['policy']==policy)
                           for key in ('answered','correct','wrong','possible','abstained','changed_truth',
                                       'ordinary_labels','witness_labels','actionable_revision','unique_revision')}
                   for policy in POLICIES} for case in CASES}
    for case in CASES:
        for policy in POLICIES:
            summary[case][policy]['trials']=sum(r['case']==case and r['policy']==policy for r in rows)
    return {'study':'MENTRA_V24_PROSPECTIVE_COMPACT_CORRECTION','seeds':list(seeds),'policies':list(POLICIES),
            'cases':list(CASES),'records':rows,'training':training,'summary':summary,
            'label_uses_total':sum(t['source_cost']['source_example_presentations']+
                t['expert_cost']['label_presentations'] for t in training)+len(rows)*32,
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                           'cpu_threads':torch.get_num_threads()},
            'limitations':['Finite 401-hypothesis grammar; external six-bit feature labels.',
                'No neural weight updating on the new rule, only a frozen neural base and symbolic patch.',
                'Cannot identify coherent teacher deception, drift, or arbitrary out-of-class rules.',
                'Matched teacher-label budgets do not imply matched candidate-search CPU time.',
                'Within-seed guarded experiments are correlated; only 5 independent native models in fresh phase.',
                'Original full repository CI not run by this script.']}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=('development','fresh'),required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    data=run(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(json.dumps(data['summary'],sort_keys=True))

if __name__=='__main__':main()
