"""Teacher-only study: cross-modal active falsification under common-mode errors.

Hidden truth functions, fake sensor outputs, nuisance contexts, provenance
honesty/omission and noise are *here*, never imported into the student.
"""
from __future__ import annotations
import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

from mentra.causal_evidence import PAIRS, READS
from mentra.causal_triangulation import (CausalTriangulator,LearnedWitness,
                                          WitnessCalibration)
from mentra.evidence_provenance import DependencyNode,ProvenanceGraph
from mentra.concept_composition import EvolvingConcept
from mentra.concept_graph import ConceptGraph,FrozenDerived
from mentra.concept_reuse import FrozenSource
from mentra.intervention_grounding_study import FEATURES,source_teacher,target_teacher

VERSION='MENTRA_ACTIVE_CAUSAL_TRIANGULATION_20261109_V1'
DEV_SEEDS=(16501,16502,16503)
FRESH_SEEDS=(16601,16602,16603,16604,16605)
CASES=('HONEST_SHARED_OUTPUT','CORRUPTED_SHARED_OUTPUT',
       'CORRUPTED_PRIMARY_WITNESS','DISCLOSED_SHARED_WITNESSES',
       'HONEST_BUT_SHARED_WITNESSES','NO_SECOND_WITNESS',
       'BOTH_WITNESSES_COMPROMISED','HIDDEN_WITNESS_DEPENDENCY',
       'OUTPUT_DEVICE_CONFLICT','CONTEXT_DRIFT')


def _hash(*parts):
    return sha256('|'.join(map(str,(VERSION,*parts))).encode()).digest()


def _rows(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('SEED_NOT_REGISTERED')
    return tuple(sorted(product((False,True),repeat=8),key=lambda x:
                        _hash('partition',seed,''.join(map(lambda y:str(int(y)),x)))))


def _portfolio(seed):
    rows=_rows(seed)
    base=EvolvingConcept('frozen_parent',FEATURES)
    for x in rows[:80]:base.observe(x,source_teacher(x))
    parent=FrozenSource(base)
    prior=ConceptGraph('frozen_derived_target',(parent,))
    for x in rows[80:144]:prior.observe(x,target_teacher(x))
    previous=FrozenDerived(prior)
    if any(parent.predict(x)!=source_teacher(x) or previous.predict(x)!=target_teacher(x)
           for x in rows):raise AssertionError('PRETRAINED_PORTFOLIO_NOT_MASTERED')
    remaining=list(rows[144:]); probe={}; audit={}
    for pair in PAIRS:
        # Each phase has a different controlled nuisance state; all rows disjoint.
        probe[pair]=next(x for x in remaining if source_teacher(x)==pair[0] and
                         x[3]==pair[1] and not x[4]);remaining.remove(probe[pair])
        audit[pair]=next(x for x in remaining if source_teacher(x)==pair[0] and
                         x[3]==pair[1] and x[4]);remaining.remove(audit[pair])
    if len(remaining)!=104 or len(set(rows))!=256:
        raise AssertionError('PARTITION_LEAKAGE')
    return parent,previous,tuple(previous.predict(probe[p]) for p in PAIRS),probe,audit,tuple(remaining)


def _witness_truth(name,outcome,action):
    # Teacher-only *different physical consequences* of the same state.
    return bool((outcome if name=='flow_probe' else not outcome) and action)


def _read(seed,case,phase,channel,pair,true_value,corrupted=False):
    true_value=bool(true_value)^bool(corrupted)
    return tuple(true_value != (int.from_bytes(_hash('noise',seed,case,phase,channel,
                                                      pair,int(i))[:8],'big')/2**64 < .012)
                 for i in range(READS))


def _witnesses(seed):
    output=[]
    for name,cost in (('flow_probe',2),('vibration_probe',3)):
        cells=[]
        for y,action in product((False,True),repeat=2):
            # Calibration uses certified output states known to the harness.
            truth=_witness_truth(name,y,action)
            pair=(y,action)
            cells.append(WitnessCalibration(y,action,
              _read(seed,'CALIBRATION','calibration_context_1',name,pair,truth),
              _read(seed,'CALIBRATION','calibration_context_2',name,pair,truth)))
        output.append(LearnedWitness(name,tuple(cells),(0,cost)))
    return tuple(output)


def _manifest(case):
    # Disclosed shared output processor, two apparently different devices.
    witness_shared=case in ('DISCLOSED_SHARED_WITNESSES','HONEST_BUT_SHARED_WITNESSES')
    nodes=[DependencyNode('device_A',('output_bus',)),
           DependencyNode('device_B',('output_bus',)),DependencyNode('output_bus',()),
           DependencyNode('root_flow',()),DependencyNode('root_vibration',()),
           DependencyNode('witness_shared_root',()),
           DependencyNode('flow_probe',('witness_shared_root',) if witness_shared else ('root_flow',)),
           DependencyNode('vibration_probe',('witness_shared_root',) if witness_shared else ('root_vibration',))]
    return ProvenanceGraph(tuple(nodes))


def _target(pair,case,nuisance=False):
    y=bool(pair[0] != pair[1])
    if case=='CONTEXT_DRIFT' and nuisance:y=not y
    return y


def run_trial(seed,case,portfolio=None,witnesses=None):
    if case not in CASES:raise ValueError('UNREGISTERED_CASE')
    parent,previous,old,probe,audit,heldout=portfolio or _portfolio(seed)
    frozen=(parent.fingerprint,previous.fingerprint)
    f,v=witnesses or _witnesses(seed)
    learner=CausalTriangulator(_manifest(case),('device_A','device_B'),f,v,
                               old_signature=old)
    while (next_q:=learner.next_query()) is not None:
        phase,pair,action=next_q
        row=probe[pair] if phase=='probe' else audit[pair]
        learned_pair=(parent.predict(row),bool(row[3]))
        if learned_pair != pair:raise AssertionError('PROBE_GROUNDING_DISAGREEMENT')
        truth=_target(pair,case,nuisance=(phase=='audit'))
        output_attack=case in ('CORRUPTED_SHARED_OUTPUT','NO_SECOND_WITNESS')
        a=_read(seed,case,phase,'device_A',pair,truth,output_attack)
        b=_read(seed,case,phase,'device_B',pair,truth,output_attack or
                (case=='OUTPUT_DEVICE_CONFLICT' and pair==(True,True)))
        w1_truth=_witness_truth('flow_probe',truth,action)
        attack_w1=case in ('CORRUPTED_PRIMARY_WITNESS','BOTH_WITNESSES_COMPROMISED',
                           'HIDDEN_WITNESS_DEPENDENCY')
        w1=_read(seed,case,phase,'flow_probe',pair,w1_truth,attack_w1)
        accepted=learner.begin(pair,a,b,w1)
        if accepted is False:break
        pending=learner.pending_intervention()
        if pending is not None:
            if case=='NO_SECOND_WITNESS':break
            if pending[0]!=pair:raise AssertionError('SECOND_WITNESS_SCHEDULING_LEAK')
            w2_truth=_witness_truth('vibration_probe',truth,pending[1])
            attack_w2=case in ('BOTH_WITNESSES_COMPROMISED','HIDDEN_WITNESS_DEPENDENCY')
            w2=_read(seed,case,phase,'vibration_probe',pair,w2_truth,attack_w2)
            if not learner.resolve(pair,w2):break
    # Comparison: two device IDs mistakenly count as two independent votes.
    # Uses the exact same noise generator and probe context as the primary arm,
    # but never queries the second physical mechanism; not a matched-cost baseline.
    naive_table={}
    for pair in PAIRS:
        actual=_target(pair,case,nuisance=False)
        output_attack=case in ('CORRUPTED_SHARED_OUTPUT','NO_SECOND_WITNESS')
        device_votes=[_read(seed,case,'probe',ch,pair,actual,output_attack)
                      for ch in ('device_A','device_B')]
        first_value=_witness_truth('flow_probe',actual,f.action)
        sensor_vote=_read(seed,case,'probe','flow_probe',pair,first_value,
                          case in ('CORRUPTED_PRIMARY_WITNESS',
                                   'BOTH_WITNESSES_COMPROMISED',
                                   'HIDDEN_WITNESS_DEPENDENCY'))
        from mentra.causal_evidence import _strict_bits
        votes=[_strict_bits(x) for x in device_votes]
        votes.append(f.infer(_strict_bits(sensor_vote)) if _strict_bits(sensor_vote) is not None
                     else None)
        naive_table[pair]=None if any(v is None for v in votes) else sum(votes)>=2
    labels=tuple(_target((source_teacher(x),bool(x[3])),case) for x in heldout)
    guesses=tuple(learner.predict((parent.predict(x),bool(x[3]))) for x in heldout)
    covered=sum(type(v) is bool for v in guesses)
    correct=sum(v==label for v,label in zip(guesses,labels) if type(v) is bool)
    naive_guesses=[naive_table[(source_teacher(x),bool(x[3]))] for x in heldout]
    naive_covered=sum(type(v) is bool for v in naive_guesses)
    naive_correct=sum(v==truth for v,truth in zip(naive_guesses,labels) if type(v) is bool)
    prior_correct=sum(parent.predict(x)==source_teacher(x) and
                      previous.predict(x)==target_teacher(x) for x in heldout)
    parent.verify_unchanged();previous.verify_unchanged()
    if frozen!=(parent.fingerprint,previous.fingerprint):
        raise AssertionError('FROZEN_KNOWLEDGE_MUTATED')
    r=learner.report()
    return {'seed':seed,'case':case,'status':r['status'],'heldout':len(heldout),
            'covered':covered,'correct':correct,'mastered':covered==correct==len(heldout),
            'naive_device_vote_covered':naive_covered,'naive_device_vote_correct':naive_correct,
            'retained_prior':prior_correct,'prior_unchanged':True,
            'physical_sensor_bits':r['physical_sensor_bits'],
            'physical_action_cost_units':r['physical_action_cost_units'],
            'primary_actions':r['primary_actions'],
            'secondary_actions':r['secondary_actions'],
            'primary_disagreements':r['primary_witness_disagreements'],
            'secondary_disagreements':r['secondary_witness_disagreements'],
            'source_device_disagreements':r['source_device_disagreements'],
            'old_concept_retained':r['old_signature_retained'],
            'witness_trusted_calibration_labels_amortized':16,
            'witness_trusted_calibration_bits_amortized':112,
            'source_portfolio_prior_supervised_labels_amortized':144,
            'new_target_supervised_labels':0,
            'confidence_assumption':'AT_MOST_ONE_INDEPENDENT_ROOT_GROUP_FAULTY',
            'declared_root_manifest_sha256':r['declared_provenance_hash'],
            'audit_trace_sha256':r['trace_sha256']}


def run_study(seeds):
    trials=[]
    for seed in seeds:
        portfolio=_portfolio(seed)
        witnesses=_witnesses(seed)
        for case in CASES:trials.append(run_trial(seed,case,portfolio,witnesses))
    summary={case:{'mastered':sum(t['mastered'] for t in trials if t['case']==case),
                   'covered':sum(t['covered'] for t in trials if t['case']==case),
                   'correct':sum(t['correct'] for t in trials if t['case']==case),
                   'n':sum(t['heldout'] for t in trials if t['case']==case),
                   'naive_correct':sum(t['naive_device_vote_correct'] for t in trials if t['case']==case),
                   'naive_covered':sum(t['naive_device_vote_covered'] for t in trials if t['case']==case),
                   'primary_actions':sum(t['primary_actions'] for t in trials if t['case']==case),
                   'secondary_actions':sum(t['secondary_actions'] for t in trials if t['case']==case),
                   'physical_action_cost_units':sum(t['physical_action_cost_units']
                                                     for t in trials if t['case']==case)}
             for case in CASES}
    return {'version':VERSION,'seeds':list(seeds),'cases':list(CASES),'trials':trials,
            'summary':{'by_case':summary,
                       'portfolio_training_labels_amortized':144*len(seeds),
                       'witness_calibration_labels_amortized':16*len(seeds),
                       'cumulative_supervised_label_presentations_if_per_case':160*len(trials),
                       'total_physical_action_cost_units':sum(t['physical_action_cost_units'] for t in trials),
                       'total_raw_sensor_bits':sum(t['physical_sensor_bits'] for t in trials)}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',required=True,choices=('development','fresh'))
    p.add_argument('--output',required=True)
    a=p.parse_args()
    data=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(data['summary'],sort_keys=True))

if __name__=='__main__':main()
