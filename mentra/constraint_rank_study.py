"""Teacher-only V11 rank versus redundancy study; never sends hidden truth to learner.

Trusted physical parity laws, independent meter roots and state preparation are
assumptions, not things learned from this test. Per-case oracle truth is held
only in the teacher/evaluator. A full-rank parity bank supplies all 3 truth bits.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from mentra.active_system_id import ACTIONS, STATES, apply_law
from mentra.active_system_id_study import fit_source
from mentra.online_concept_revision import OnlineConceptRevision
from mentra.constraint_rank import MASKS, ConstraintRankGate, parity_mask

DEV_SEEDS = (24101,24102,24103)
FRESH_SEEDS = (24201,24202,24203,24204,24205)
CASES = ('HONEST_CHANGE', 'ONE_BIT_STATE_LIE', 'TWO_BIT_STATE_LIE',
         'COMPLEMENT_STATE_LIE', 'FALSE_CONSTRAINT_BANK',
         'FULL_COLLUSION', 'AFTER_LAST_CHECK_DRIFT')
POLICIES = ('one','two','redundant_three','three')


def laws(seed):
    if seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    choices = list(range(3))
    random.Random(seed+42).shuffle(choices)
    return ((choices[0],-1,-1),(choices[1],choices[0],seed%2),
            (choices[2],choices[1],(seed//2)%2))


def changed(old):
    out=list(old)
    target,ctrl,v=out[1]
    out[1]=(target,ctrl,1-v)
    return tuple(out)


def truth(old, action, state, case, phase):
    if case=='AFTER_LAST_CHECK_DRIFT' and phase!='evaluation':
        source=old
    else:
        source=changed(old)
    return apply_law(source[ACTIONS.index(action)],state)


def raw_evidence(gate, old, case, action, state, phase):
    real=truth(old,action,state,case,phase)
    raw=real
    if action=='action_B':
        if case=='ONE_BIT_STATE_LIE':raw^=0b001
        if case=='TWO_BIT_STATE_LIE':raw^=0b011
        if case=='COMPLEMENT_STATE_LIE':raw^=0b111
        if case=='FULL_COLLUSION':raw=apply_law(old[1],state)
    states={name:raw for name in gate.state_q.selected_names}
    rows=[]
    for k,(mask, quorum) in enumerate(zip(gate.masks,gate.check_q)):
        physically_measured = raw if case=='FULL_COLLUSION' else real
        bit=parity_mask(physically_measured,mask)
        if case=='FALSE_CONSTRAINT_BANK' and action=='action_B' and k==0:
            bit^=1
        rows.append({name:bit for name in quorum.selected_names})
    return states,tuple(rows),real


def drive(student, gate, old, case):
    blocked=False
    wrong_decodes=0
    total_readouts=0
    def read(action,state,phase):
        nonlocal wrong_decodes,total_readouts
        readings,checks,actual=raw_evidence(gate,old,case,action,state,phase)
        guess=gate.read(readings,checks)
        total_readouts+=1
        if guess is not None and guess!=actual:wrong_decodes+=1
        return guess
    for _ in range(24):
        if student.phase!='MONITORING':break
        q=student.monitoring_query()
        if q is None:break
        answer=read(q[0],q[1],'monitor')
        if answer is None:blocked=True;break
        student.observe_monitor(q[0],q[1],answer)
        for get,feed,stage in (
            (student.confirmation_query,student.observe_confirmation,'confirm'),
            (student.revalidation_query,student.observe_revalidation,'revalidate'),
            (student.revision_query,student.observe_revision,'revision')):
            while (q:=get()) is not None:
                answer=read(q[0],q[1],stage)
                if answer is None:blocked=True;break
                feed(q[0],q[1],answer)
            if blocked:break
        if blocked:break
        if student.ready_to_audit():
            while (q:=student.audit_query()) is not None:
                answer=read(q[0],q[1],'audit')
                if answer is None:blocked=True;break
                student.observe_audit(q[0],q[1],answer)
        if blocked:break
    return blocked,wrong_decodes,total_readouts


def run_trial(seed,case,policy):
    if seed not in DEV_SEEDS+FRESH_SEEDS or case not in CASES or policy not in POLICIES:
        raise ValueError('UNREGISTERED_TRIAL')
    old=laws(seed)
    trained,frozen=fit_source(old)
    fingerprint=frozen.fingerprint
    student=OnlineConceptRevision(frozen,seed=seed,strategy='active')
    gate=ConstraintRankGate(policy)
    blocked,wrong_decodes,total_readouts=drive(student,gate,old,case)
    one_correct=one_covered=two_correct=two_covered=0
    for act in ACTIONS:
        for state in STATES:
            guess=None if blocked else student.predict(act,state)
            if guess is not None:
                one_covered+=1
                one_correct+=int(guess==truth(old,act,state,case,'evaluation'))
    for first in ACTIONS:
        for second in ACTIONS:
            for state in STATES:
                guess=None if blocked else student.predict_sequence((first,second),state)
                if guess is not None:
                    after=truth(old,first,state,case,'evaluation')
                    after=truth(old,second,after,case,'evaluation')
                    two_covered+=1
                    two_correct+=int(guess==after)
    return {'seed':seed,'case':case,'policy':policy,'independent_constraint_rank':gate.rank,
            'remaining_states_from_constraints_only':1<<(3-gate.rank),
            'source_unchanged':frozen.fingerprint==fingerprint,
            'old_examples_replayed':0,'source_activations':trained.interventions,
            'source_action_cost':trained.action_cost,
            'globally_blocked':blocked,'phase':student.phase,
            'one_correct':one_correct,'one_covered':one_covered,
            'two_correct':two_correct,'two_covered':two_covered,
            'two_wrong':two_covered-two_correct,
            'wrong_physical_decodes':wrong_decodes,
            'physical_gate_calls':total_readouts,
            'gate':gate.report()}


def run_study(seeds):
    records=[run_trial(s,c,p) for s in seeds for c in CASES for p in POLICIES]
    summary={}
    for case in CASES:
        summary[case]={}
        for policy in POLICIES:
            r=[v for v in records if v['case']==case and v['policy']==policy]
            summary[case][policy]={k:sum(v[k] for v in r) for k in
                ('one_correct','one_covered','two_correct','two_covered','two_wrong',
                 'wrong_physical_decodes','physical_gate_calls','source_activations')}
            summary[case][policy]['sensor_cost']=sum(v['gate']['sensor_read_cost'] for v in r)
            summary[case][policy]['blocked_cases']=sum(v['globally_blocked'] for v in r)
    return {'study':'MENTRA_V11_CONSTRAINT_RANK', 'seeds':list(seeds),
            'cases':list(CASES),'policies':list(POLICIES),'summary':summary,'records':records}


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=('development','fresh'))
    p.add_argument('--output',required=True);a=p.parse_args()
    result=run_study(DEV_SEEDS if a.phase=='development' else FRESH_SEEDS)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))

if __name__=='__main__':main()
