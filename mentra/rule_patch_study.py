"""V24 DEVELOPMENT ONLY: native-neural frozen expert plus compact rule correction.

No future sealed seeds, no saved raw training examples or updated neural weights.
The supervision remains an artificial teacher over six pre-supplied binary bits.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .blind_reuse_study import DEV_SEEDS, CASES, guards, split_for, train_native, teacher_label
from .rule_patch import OnlineRulePatch, POLICIES
from .neural_concept_bridge import digest_module
from .neural_capacity_reuse import fingerprint


def run_development():
    records=[]; training=[]
    for seed in DEV_SEEDS:
        source=train_native(seed)
        training.append({'seed':seed,'source_accuracy':source['source_accuracy'],
                         'expert_accuracy':source['expert_accuracy'],
                         'source_cost':source['source_cost'], 'expert_cost':source['expert_cost'],
                         'source_hash':source['source_hash'],'expert_hash':source['expert_hash']})
        bank=source['bank']
        for replicate in range(6):
            partition=split_for(seed,replicate)
            guard=guards(seed)[replicate]
            for case in CASES:
                ordinary=tuple((s,teacher_label(bank,s,case,guard,'ordinary'))
                               for s in partition['ordinary_states'])
                for policy in POLICIES:
                    gate=OnlineRulePatch(bank,ordinary,partition['witness_states'],policy=policy,
                                         seed=seed*1000+replicate*10+POLICIES.index(policy))
                    for i in range(20):
                        q=gate.next_query()
                        gate.observe(q,teacher_label(bank,q,case,guard,'witness',i))
                    future=partition['future_request_states']
                    predictions=tuple(gate.predict(s) for s in future)
                    labels=tuple(teacher_label(bank,s,case,guard,'evaluation') for s in future)
                    answered=sum(v is not None for v in predictions)
                    correct=sum(v is not None and v==t for v,t in zip(predictions,labels))
                    report=gate.report()
                    records.append({'seed':seed,'guard_replicate':replicate,
                                    'case':case,'policy':policy,
                                    'partition_sha256':partition['permutation_sha256'],
                                    'possible':12,'correct':correct,'answered':answered,
                                    'wrong':answered-correct,'abstained':12-answered,
                                    'changed_request_truth':sum(t!=bank[s] for s,t in zip(future,labels)),
                                    'source_frozen':digest_module(source['source'])==source['source_hash'],
                                    'expert_frozen':fingerprint(source['expert'])==source['expert_hash'],
                                    'evidence_sha256':report['evidence_sha256'],
                                    'distinct_counterexamples':report['distinct_counterexamples'],
                                    'unique_revised_concept':report['unique_revised_concept'],
                                    'actionable_revised_concept':report['actionable_revised_concept'],
                                    'hypotheses_left':report['remaining_hypotheses']})
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            grp=[x for x in records if x['case']==case and x['policy']==policy]
            summary[case][policy]={key:sum(x[key] for x in grp) for key in
                ('possible','answered','correct','wrong','abstained','changed_request_truth',
                 'unique_revised_concept','actionable_revised_concept')}
            summary[case][policy]['trials']=len(grp)
    return {'study':'MENTRA_V24_COMPACT_RULE_PATCH_DEVELOPMENT_ONLY',
            'seeds':list(DEV_SEEDS),'cases':list(CASES),'policies':list(POLICIES),
            'records':records,'summary':summary,'training':training,
            'label_uses_total':sum(t['source_cost']['source_example_presentations']+
                                   t['expert_cost']['label_presentations'] for t in training)+
                               len(records)*32,
            'limitations':['Only developmental seeds; no prospective V24 validation or full repo CI.',
                'All 401 candidate relations were engineered; new rule structures cannot be invented.',
                'Two-valued teacher labels; cannot distinguish coherent lies or future drift.',
                'Three distinct mismatches required before a revised rule is actionable.',
                'Fixed old native neural model plus bounded symbolic patch, not neural continual learning.']}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=('development',),required=True)
    ap.add_argument('--output',required=True)
    opts=ap.parse_args()
    result=run_development()
    out=Path(opts.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(result['summary'],sort_keys=True))


if __name__=='__main__':
    main()
