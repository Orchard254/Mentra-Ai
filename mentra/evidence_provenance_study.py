"""Evaluator-only provenance DAG and common-mode sensor threat model.

All target concept laws, sensor corruptions and disclosed/hidden ancestors are
created here. No hidden laws are imported by the student module.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import json

from mentra.causal_evidence import PAIRS, READS, MeasurementChannel, SourceClaim, SensorReadout, _strict_bits
from mentra.evidence_provenance import DependencyNode, ProvenanceGraph, RootAwareCausalRepair
from mentra.concept_composition import EvolvingConcept
from mentra.concept_graph import ConceptGraph, FrozenDerived
from mentra.concept_reuse import FrozenSource
from mentra.intervention_grounding_study import FEATURES, source_teacher, target_teacher

VERSION = 'MENTRA_UPSTREAM_PROVENANCE_AUDIT_20261109_V2'
DEV_SEEDS=(15001,15002,15003)
FRESH_SEEDS=(15101,15102,15103,15104,15105)
CASES=('HONEST_INDEPENDENT','COPIED_NEWSFEED_LIE',
       'DECLARED_SHARED_UPSTREAM_ATTACK','HIDDEN_SHARED_UPSTREAM_ATTACK',
       'HONEST_SHARED_UPSTREAM','INDEPENDENT_PHYSICAL_CONFLICT')


def _all_states(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_PROVENANCE_SEED')
    return tuple(sorted(product((False,True),repeat=8),key=lambda x:sha256(
        (f'{VERSION}|partition|{seed}|'+''.join(str(int(v)) for v in x)).encode()).digest()))


def _portfolio(seed):
    rows=_all_states(seed)
    learner=EvolvingConcept('learned_parent',FEATURES)
    for row in rows[:80]:learner.observe(row,source_teacher(row))
    parent=FrozenSource(learner)
    previous=ConceptGraph('old_target',(parent,))
    for row in rows[80:144]:previous.observe(row,target_teacher(row))
    previous=FrozenDerived(previous)
    if any(parent.predict(x)!=source_teacher(x) or previous.predict(x)!=target_teacher(x) for x in rows):
        raise AssertionError('PRIOR_NOT_LEARNED')
    remaining=list(rows[144:]);probe={};audit={}
    for a,b in PAIRS:
        key=(a,b)
        probe[key]=next(x for x in remaining if source_teacher(x)==a and x[3]==b and not x[4]);remaining.remove(probe[key])
        audit[key]=next(x for x in remaining if source_teacher(x)==a and x[3]==b and x[4]);remaining.remove(audit[key])
    if len(remaining)!=104 or len(set(rows[:144]+tuple(probe.values())+tuple(audit.values())+tuple(remaining)))!=256:
        raise AssertionError('V2_PARTITION_LEAKAGE')
    old=tuple(previous.predict(probe[p]) for p in PAIRS)
    return parent,previous,(parent.fingerprint,previous.fingerprint),old,probe,audit,tuple(remaining)


def _world_target(pair,case):
    if case=='COPIED_NEWSFEED_LIE':return bool(pair[0] or pair[1])
    return bool(pair[0]!=pair[1])


def _noise(seed,case,phase,ch,pair,repeat):
    t=f'{VERSION}|{seed}|{case}|{phase}|{ch}|{int(pair[0])}{int(pair[1])}|{repeat}'
    return int.from_bytes(sha256(t.encode()).digest()[:8],'big')/2**64 < .04


def _read(seed,case,phase,ch,pair,truth,attack=False):
    def batch(tag):
        return tuple((not truth if attack else truth) ^ _noise(seed,case,tag,ch,pair,i)
                     for i in range(READS))
    first=batch(phase)
    retry=batch(phase+'_retry') if _strict_bits(first) is None else None
    return SensorReadout(first,retry)


def _manifest(case):
    shared = case in ('DECLARED_SHARED_UPSTREAM_ATTACK','HONEST_SHARED_UPSTREAM')
    copied = case=='COPIED_NEWSFEED_LIE'
    nodes=[DependencyNode('device_A',()),DependencyNode('device_B',()),
           DependencyNode('firmware_shared',()),DependencyNode('sensor_A',
              ('device_A','firmware_shared') if shared else ('device_A',)),
           DependencyNode('sensor_B',
              ('device_B','firmware_shared') if shared else ('device_B',)),
           DependencyNode('newsfeed_shared',()),DependencyNode('teacher_root_A',()),
           DependencyNode('teacher_root_B',()),
           DependencyNode('teacher_A',('newsfeed_shared',) if copied else ('teacher_root_A',)),
           DependencyNode('teacher_B',('newsfeed_shared',) if copied else ('teacher_root_B',))]
    return ProvenanceGraph(tuple(nodes))


def run_trial(seed,case,portfolio=None):
    if case not in CASES:
        raise ValueError('UNKNOWN_PROVENANCE_CONDITION')
    parent,previous,fingerprints,old,probe,audit,heldout = portfolio or _portfolio(seed)
    graph=_manifest(case)
    learner=RootAwareCausalRepair((MeasurementChannel('sensor_A','physical_A'),
                                   MeasurementChannel('sensor_B','physical_B')),
                                  graph,('teacher_A','teacher_B'),old_signature=old)
    calibration={ch:(_read(seed,case,'calibration_off',ch,(False,False),False).first,
                     _read(seed,case,'calibration_on',ch,(True,True),True).first)
                 for ch in ('sensor_A','sensor_B')}
    grounded=learner.calibrate(calibration)
    function=tuple(_world_target(p,case) for p in PAIRS)
    claim=tuple(not v for v in function) if case=='COPIED_NEWSFEED_LIE' else function
    if grounded:
        for src in ('teacher_A','teacher_B'):
            learner.add_claim(SourceClaim(src,f'claimed_independent_{src}',claim))
        while (pair:=learner.next_probe()) is not None:
            stage='audit' if learner.report()['physical_action_probes']>=4 else 'probe'
            row=audit[pair] if stage=='audit' else probe[pair]
            target=_world_target((parent.predict(row),bool(row[3])),case)
            attack=case in ('DECLARED_SHARED_UPSTREAM_ATTACK','HIDDEN_SHARED_UPSTREAM_ATTACK')
            readings={ch:_read(seed,case,stage,ch,pair,target,
                               attack=(attack or case=='INDEPENDENT_PHYSICAL_CONFLICT' and
                                       ch=='sensor_B' and pair==(True,True)))
                      for ch in ('sensor_A','sensor_B')}
            if not learner.observe(pair,readings):break
    ys=tuple(_world_target((source_teacher(x),bool(x[3])),case) for x in heldout)
    preds=tuple(learner.predict((parent.predict(x),bool(x[3]))) for x in heldout)
    covered=sum(type(x) is bool for x in preds)
    correct=sum(p==y for p,y in zip(preds,ys) if type(p) is bool)
    retained=sum(parent.predict(x)==source_teacher(x) and previous.predict(x)==target_teacher(x)
                 for x in heldout)
    parent.verify_unchanged();previous.verify_unchanged()
    if fingerprints!=(parent.fingerprint,previous.fingerprint):raise AssertionError('FROZEN_SOURCE_MUTATED')
    r=learner.report()
    return {'seed':seed,'case':case,'status':learner.status,
            'correct':correct,'covered':covered,'n':len(ys),'mastered':covered==correct==len(ys),
            'retained_prior':retained,'frozen_sources_unchanged':True,
            'physical_root_overlap':r['physical_upstream_overlap'],
            'physical_action_probes':r['physical_action_probes'],
            'physical_sensor_bits':r['physical_sensor_bits'],
            'calibration_bits':r['physical_calibration_bits'],
            'physical_retry_batches':r['physical_retry_batches'],
            'source_upstream_groups':r['source_upstream_groups'],
            'source_lineages_distinct':r['independent_claim_lineages'],
            'claim_messages':r['claim_messages'],
            'claim_verdicts':r['source_verdicts'],
            'provenance_sha256':r['provenance_graph_sha256'],
            'old_concept_retained':r['verified_definition']['old_concept_retained'] if r['verified_definition'] else None,
            'actual_source_learning_labels_if_amortized':144,
            'new_teacher_target_labels':0}


def run_study(seeds):
    trials=[]
    for seed in seeds:
        portfolio=_portfolio(seed)
        for case in CASES:trials.append(run_trial(seed,case,portfolio))
    return {'version':VERSION,'seeds':list(seeds),'trials':trials,
            'summary':{'by_case':{case:{'correct':sum(x['correct'] for x in trials if x['case']==case),
                'covered':sum(x['covered'] for x in trials if x['case']==case),
                'mastered':sum(x['mastered'] for x in trials if x['case']==case),
                'n':sum(x['n'] for x in trials if x['case']==case)} for case in CASES},
                'source_pretraining_labels_amortized':144*len(seeds),
                'source_pretraining_if_separately_retrained_per_case':144*len(trials),
                'physical_bits':sum(x['physical_sensor_bits']+x['calibration_bits'] for x in trials),
                'source_claim_message_bits':4*sum(x['claim_messages'] for x in trials)}}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('development','fresh'),required=True)
    ap.add_argument('--output',required=True);args=ap.parse_args()
    data=run_study(DEV_SEEDS if args.phase=='development' else FRESH_SEEDS)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(data['summary'],sort_keys=True))

if __name__=='__main__':main()
