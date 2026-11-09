"""Teacher-only simulation of instrument discovery, source reuse and falsification.

The learner does not see the channel-type mapping, target law, hidden corruptions,
or the held-out labels. The reference-clamp intervention DOES give it a trusted
physical assignment 0/1 during calibration, an explicit shortcut/assumption.
"""
from __future__ import annotations
import argparse, json
from hashlib import sha256
from pathlib import Path
from mentra.causal_evidence import PAIRS, READS
from itertools import product
from mentra.concept_composition import EvolvingConcept
from mentra.concept_graph import ConceptGraph,FrozenDerived
from mentra.concept_reuse import FrozenSource
from mentra.intervention_grounding_study import FEATURES,source_teacher,target_teacher
from mentra.evidence_provenance import DependencyNode, ProvenanceGraph
from mentra.witness_discovery import WitnessDiscoverer, CandidateInstrument

VERSION='MENTRA_ACTIVE_WITNESS_DISCOVERY_V4'
DEV_SEEDS=(17801,17802,17803)
FRESH_SEEDS=(17901,17902,17903,17904,17905)
CASES=('HONEST','CORRUPTED_OUTPUT_GROUP','CORRUPTED_PRIMARY_WITNESS',
       'CHANGED_CONCEPT_OR','DISCLOSED_SHARED_WITNESS_ROOT',
       'ONLY_ONE_VALID_WITNESS','INCOMPLETE_REFERENCE_CALIBRATION',
       'OUTCOME_DEVICE_CONFLICT','CONTEXT_DRIFT_AUDIT',
       'BOTH_WITNESSES_COMPROMISED','HIDDEN_SHARED_WITNESS_ROOT',
       'REFERENCE_CLAMP_MISLABELED')

# Only the teacher knows which anonymous sensor represents which physical effect.
HIDDEN_TYPES=('goodA','goodA_dup','goodB','goodB_dup','spurious_context',
              'passive_correlate','action_only','output_leak','ambiguous',
              'compound_root','nuisance_only','static')
COSTS=(2,5,3,6,1,1,1,1,1,1,1,1)
ROOTS=('rootA','rootA','rootB','rootB','rootC','rootD',
       'rootE','output_bus','rootF','compound','rootG','rootH')


def _hash(*p):return sha256('|'.join(map(str,(VERSION,*p))).encode()).digest()

def _portfolio(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    rows=tuple(sorted(product((False,True),repeat=8),key=lambda x:
            _hash('partition',seed,''.join(str(int(v)) for v in x))))
    base=EvolvingConcept('frozen_parent',FEATURES)
    for row in rows[:80]:base.observe(row,source_teacher(row))
    parent=FrozenSource(base)
    prior=ConceptGraph('frozen_derived_target',(parent,))
    for row in rows[80:144]:prior.observe(row,target_teacher(row))
    previous=FrozenDerived(prior)
    if any(parent.predict(x)!=source_teacher(x) or previous.predict(x)!=target_teacher(x)
           for x in rows):raise AssertionError('PORTFOLIO_NOT_MASTERED')
    remaining=list(rows[144:]);probe={};audit={}
    for pair in PAIRS:
        probe[pair]=next(x for x in remaining if source_teacher(x)==pair[0]
                    and x[3]==pair[1] and not x[4]);remaining.remove(probe[pair])
        audit[pair]=next(x for x in remaining if source_teacher(x)==pair[0]
                    and x[3]==pair[1] and x[4]);remaining.remove(audit[pair])
    if len(remaining)!=104 or len(set(rows))!=256:raise AssertionError('PARTITION_LEAK')
    old=tuple(previous.predict(probe[p]) for p in PAIRS)
    return parent,previous,old,probe,audit,tuple(remaining)

def _channel_specs(seed):
    if seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    perm=sorted(range(len(HIDDEN_TYPES)),key=lambda j:_hash('perm',seed,j))
    return tuple((f'probe_{j:02d}',HIDDEN_TYPES[t],COSTS[t],ROOTS[t])
                 for j,t in enumerate(perm))

def _manifest(specs,case):
    # Candidate roots are externally asserted metadata, not authenticated.
    nodes=[DependencyNode('device_A',('output_bus',)),
           DependencyNode('device_B',('output_bus',)),DependencyNode('output_bus',())]
    roots=set(ROOTS)|{'root_common','rootA','rootB'}
    for r in sorted(roots):
        if r not in ('output_bus','compound'):
            nodes.append(DependencyNode(r,()))
    nodes.append(DependencyNode('compound',('rootA','rootB')))
    for name,typ,cost,root in specs:
        if case=='DISCLOSED_SHARED_WITNESS_ROOT' and (typ.startswith('good') or typ=='compound_root'):
            parent='root_common'
        else:parent=root
        nodes.append(DependencyNode(name,(parent,)))
    return ProvenanceGraph(tuple(nodes))

def _value(typ,y,a,context):
    if typ.startswith('goodA'):return y and a
    if typ.startswith('goodB'):return not y and a
    if typ=='spurious_context':return bool(y ^ bool(context)) and a
    if typ=='passive_correlate':return y
    if typ=='action_only':return a
    if typ=='output_leak':return y and a
    if typ=='ambiguous':return y and a
    if typ=='compound_root':return y and a
    if typ=='nuisance_only':return bool(context)
    if typ=='static':return False
    raise ValueError('UNKNOWN_HIDDEN_TYPE')

def _reads(seed,case,phase,channel,cell,value):
    # Noise independent per sample; an explicit ambiguous candidate is always
    # split into contradicting repeated values and must be rejected.
    if channel=='AMBIGUOUS':return tuple(i%2==0 for i in range(READS))
    return tuple(bool(value) ^ (int.from_bytes(_hash('noise',seed,case,phase,channel,
                     cell,i)[:8],'big') / 2**64 < .01) for i in range(READS))

def _calibrate(seed,case,specs,graph):
    student=WitnessDiscoverer(graph,('device_A','device_B'),
        tuple(CandidateInstrument(name,cost) for name,typ,cost,root in specs))
    for name,typ,cost,root in specs:
        for y,action,ctx in WitnessDiscoverer.cells():
            if (case=='INCOMPLETE_REFERENCE_CALIBRATION' and typ.startswith('goodB')
                    and (y,action,ctx)==(True,True,1)):continue
            true_y=(not y) if case=='REFERENCE_CLAMP_MISLABELED' else y
            value=_value(typ,true_y,action,ctx)
            if case=='ONLY_ONE_VALID_WITNESS' and typ.startswith('goodB'):
                value=action  # no y discrimination on the second root
            data=_reads(seed,case,'calibration',
                'AMBIGUOUS' if typ=='ambiguous' else name,
                (int(y),int(action),ctx),value)
            student.observe(name,y,action,ctx,data)
    selected=student.select()
    return student,selected

def _law(pair,case,audit=False):
    if case=='CHANGED_CONCEPT_OR':return pair[0] or pair[1]
    if case=='CONTEXT_DRIFT_AUDIT' and audit:return not (pair[0]!=pair[1])
    return pair[0]!=pair[1]

def run_trial(seed,case,portfolio=None):
    if case not in CASES:raise ValueError('UNREGISTERED_CASE')
    parent,previous,old,probe,audit,heldout=portfolio or _portfolio(seed)
    immutable=(parent.fingerprint,previous.fingerprint)
    specs=_channel_specs(seed)
    graph=_manifest(specs,case)
    student,selected=_calibrate(seed,case,specs,graph)
    selected_types=[] if selected is None else [next(t for n,t,_,_ in specs if n==s.name)
                                                for s in selected]
    learner=student.triangulator(old_signature=old)
    mapping={name:typ for name,typ,cost,root in specs}
    while learner is not None and (query:=learner.next_query()) is not None:
        phase,pair,_=query
        row=probe[pair] if phase=='probe' else audit[pair]
        if (parent.predict(row),bool(row[3]))!=pair:raise AssertionError('GROUNDING_MISMATCH')
        truth=bool(_law(pair,case,phase=='audit'))
        out_bad=case=='CORRUPTED_OUTPUT_GROUP'
        a=_reads(seed,case,phase,'device_A',pair,truth ^ out_bad)
        b=_reads(seed,case,phase,'device_B',pair,truth ^ (out_bad or
                  (case=='OUTCOME_DEVICE_CONFLICT' and pair==(True,True))))
        first=selected[0]
        first_type=mapping[first.name]
        attack=case in ('CORRUPTED_PRIMARY_WITNESS','BOTH_WITNESSES_COMPROMISED',
                        'HIDDEN_SHARED_WITNESS_ROOT')
        value=_value(first_type,truth,first.action,0) ^ attack
        w1=_reads(seed,case,phase,first.name,pair,value)
        accepted=learner.begin(pair,a,b,w1)
        if accepted is False:break
        pend=learner.pending_intervention()
        if pend is not None:
            other=selected[1]
            second_attack=case in ('BOTH_WITNESSES_COMPROMISED',
                                   'HIDDEN_SHARED_WITNESS_ROOT')
            sec=_value(mapping[other.name],truth,other.action,0) ^ second_attack
            w2=_reads(seed,case,phase,other.name,pair,sec)
            if not learner.resolve(pair,w2):break
    expected=tuple(_law((parent.predict(x),bool(x[3])),case) for x in heldout)
    guess=tuple(learner.predict((parent.predict(x),bool(x[3])))
                for x in heldout) if learner is not None else (None,)*len(heldout)
    covered=sum(type(x) is bool for x in guess)
    correct=sum(pred==actual for pred,actual in zip(guess,expected) if type(pred) is bool)
    prior_correct=sum(parent.predict(x)==source_teacher(x) and
                      previous.predict(x)==target_teacher(x) for x in heldout)
    parent.verify_unchanged();previous.verify_unchanged()
    if immutable!=(parent.fingerprint,previous.fingerprint):raise AssertionError('SOURCE_MUTATED')
    report=student.report();tri=learner.report() if learner else {}
    return {'seed':seed,'case':case,'selected_types_teacher_only':selected_types,
            'selected_names':report['selected_names'],
            'discard_reasons':report['rejected'],
            'heldout':len(heldout),'covered':covered,'correct':correct,
            'mastered':covered==correct==len(heldout),
            'status':tri.get('status','NO_SUPPORTED_WITNESS_PAIR'),
            'calibration_sensor_bits':report['calibration_sensor_bits'],
            'reference_clamp_distinct_assignments':report['reference_clamp_distinct_assignments'],
            'reference_clamp_trials':report['reference_clamp_trials'],
            'calibration_action_activations':report['calibration_action_activations'],
            'triangulation_sensor_bits':tri.get('physical_sensor_bits',0),
            'triangulation_actions':tri.get('primary_actions',0)+tri.get('secondary_actions',0),
            'triangulation_action_cost':tri.get('physical_action_cost_units',0),
            'calibration_trace_sha256':report['calibration_trace_sha256'],
            'source_snapshots_unchanged':True,'source_retained_correct':prior_correct,
            'source_training_labels_amortized':144,
            'new_target_labels':0,'trusted_reference_intervention':'IMPOSE_OUTCOME_0_OR_1',
            'hidden_root_claims_not_verifiable':True}

def run_study(seeds):
    records=[]
    for seed in seeds:
        portfolio=_portfolio(seed)
        for case in CASES:
            records.append(run_trial(seed,case,portfolio))
    grouped={case:{'masters':sum(r['mastered'] for r in records if r['case']==case),
                   'covered':sum(r['covered'] for r in records if r['case']==case),
                   'correct':sum(r['correct'] for r in records if r['case']==case),
                   'n':sum(r['heldout'] for r in records if r['case']==case)}
             for case in CASES}
    return {'study':VERSION,'seeds':list(seeds),'cases':list(CASES),
            'summary':grouped,'trials':records,
            'costs':{'prior_concept_labels_amortized':144*len(seeds),
                     'calibration_reference_clamp_trials_all_case_executions':sum(r['reference_clamp_trials'] for r in records),
                     'calibration_action_activations_all_case_executions':sum(r['calibration_action_activations'] for r in records),
                     'calibration_sensor_bits_all_case_executions':sum(r['calibration_sensor_bits'] for r in records),
                     'triangulation_action_cost':sum(r['triangulation_action_cost'] for r in records)}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','fresh'),required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    data=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(json.dumps(data['summary'],sort_keys=True))
if __name__=='__main__':main()
