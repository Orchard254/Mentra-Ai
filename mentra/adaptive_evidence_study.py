"""Teacher-only adaptive-vote experiment; V1 failed gate stays historically frozen.

Uses a new seed split, identical old concepts, sensor data and first nine-label
streams per arm. The *only* new treatment is one extra nine-response batch
requested on ambiguous votes. Teacher function is absent from student module.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from mentra.adaptive_evidence import AdaptiveEvidenceDiagnosis,VoteEvidence
from mentra.joint_fault_diagnosis import JointFaultDiagnosis,reliable_vote
from mentra.joint_fault_study import _measure,_calibrate,_score
from mentra.concept_revision import DOMAIN
from mentra.concept_revision_study import anchor_cases,new_teacher,sibling_teacher,dependent_teacher
from mentra.concept_composition import EvolvingConcept
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph,FrozenDerived
from mentra.intervention_grounding_study import HiddenSensorWorld, FEATURES, source_teacher,target_teacher

VERSION='MENTRA_ADAPTIVE_TEACHER_EVIDENCE_V2_20261109'
DEV_SEEDS=(13781,13782,13783)
FRESH_SEEDS=(13801,13802,13803,13804,13805)
CONDITIONS=('BOTH','NOISE_ONLY','CLEAN')
ARMS=('fixed9','adaptive9plus9')


def partition(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_ADAPTIVE_SEED')
    anchors=anchor_cases()
    ordered=sorted((x for x in DOMAIN if x not in anchors),
        key=lambda x:sha256((f'{VERSION}|split|{seed}|'+''.join(str(int(z)) for z in x)).encode()).digest())
    a,b,q,audit,heldout=tuple(ordered[:80]),tuple(ordered[80:144]),tuple(ordered[144:192]),tuple(ordered[192:194]),tuple(ordered[194:])
    if (len(anchors),len(a),len(b),len(q),len(audit),len(heldout))!=(8,80,64,48,2,54) or len(set(anchors+a+b+q+audit+heldout))!=256:
        raise AssertionError('ADAPTIVE_SPLIT_LEAKAGE')
    return anchors,a,b,q,audit,heldout


def prior_portfolio(seed):
    anchors,a,b,q,audits,test=partition(seed)
    base=EvolvingConcept('learned_parent',FEATURES)
    for x in a:base.observe(x,source_teacher(x))
    parent=FrozenSource(base)
    old_graph=ConceptGraph('stale_target',(parent,))
    sibling_graph=ConceptGraph('unaffected_sibling',(parent,))
    for x in b:
        old_graph.observe(x,target_teacher(x))
        sibling_graph.observe(x,sibling_teacher(x))
    if old_graph.define()['status']!='SUPPORTED_COMPOSITE' or sibling_graph.define()['status']!='SUPPORTED_COMPOSITE':raise RuntimeError('PRIOR_CONCEPT_NOT_LEARNED')
    old=FrozenDerived(old_graph);sibling=FrozenDerived(sibling_graph)
    descendant=ConceptGraph('stale_descendant',(old,))
    for x in b:descendant.observe(x,dependent_teacher(x))
    if descendant.define()['status']!='SUPPORTED_COMPOSITE':raise RuntimeError('PRIOR_DESCENDANT_NOT_LEARNED')
    child=FrozenDerived(descendant)
    if any(parent.predict(x)!=source_teacher(x) or old.predict(x)!=target_teacher(x) or sibling.predict(x)!=sibling_teacher(x) or child.predict(x)!=dependent_teacher(x) for x in DOMAIN):
        raise RuntimeError('OLD_KNOWLEDGE_INCONSISTENT')
    return (parent,sibling,old,child),(anchors,a,b,q,audits,test)


def _truth(x,mode):return new_teacher(x,'OR') if mode=='BOTH' else target_teacher(x)


def _coin(seed,mode,purpose,state,repeat):
    b=sha256((f'{VERSION}|teacher|{seed}|{mode}|{purpose}|'+''.join(str(int(v)) for v in state)+f'|{repeat}').encode()).digest()
    return int.from_bytes(b[:8],'big')/2**64


def teacher_packet(seed,mode,purpose,state,truth,arm):
    if arm not in ARMS or mode not in CONDITIONS:raise ValueError('UNKNOWN_ARM_OR_CONDITION')
    rate=0.0 if mode=='CLEAN' else .15
    # An INDEPENDENT audit teacher uses a different source and p=0 here.
    if purpose.startswith('independent_audit'):
        rate=0.0
    first=tuple(truth ^ (_coin(seed,mode,purpose,state,r)<rate) for r in range(9))
    if arm=='fixed9':return first
    if reliable_vote(first).value is not None:return VoteEvidence(first)
    additional=tuple(truth ^ (_coin(seed,mode,purpose,state,r)<rate) for r in range(9,18))
    return VoteEvidence(first,additional)


def run_pair(seed,mode):
    if mode not in CONDITIONS or seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('NOT_REGISTERED')
    start=perf_counter()
    (parent,sibling,old,child),(anchors,a,b,q,audit,test)=prior_portfolio(seed)
    fps=tuple(z.fingerprint for z in (parent,sibling,old,child))
    ref=HiddenSensorWorld(seed,'adaptive_ref')
    site=HiddenSensorWorld(seed,'adaptive_rewired' if mode=='BOTH' else 'adaptive_ref')
    old_grounder=_calibrate(ref);old_grounder.finish()
    new_transitions=tuple((action,)+site.transition(action,j) for action in range(8) for j in range(32))
    arms={}
    for arm in ARMS:
        cls=AdaptiveEvidenceDiagnosis if arm=='adaptive9plus9' else JointFaultDiagnosis
        unit=cls(old_grounder,(parent,sibling),old,(child,),
            {parent.name:(),sibling.name:(parent.name,),old.name:(parent.name,),child.name:(old.name,)},q,audit)
        for action,before,after in new_transitions:unit.observe_calibration(action,before,after)
        if not unit.finish_calibration():raise RuntimeError('NEW_SENSOR_CALIBRATION_FAILED')
        anchor_frames=tuple(_measure(site,x,('adaptive_anchor',i)) for i,x in enumerate(anchors))
        source_votes=tuple((teacher_packet(seed,mode,'parent',x,source_teacher(x),arm),
                            teacher_packet(seed,mode,'sibling',x,sibling_teacher(x),arm)) for x in anchors)
        source_ok=unit.verify_sources(anchors,anchor_frames,source_votes)
        if source_ok:
            for step in range(24):
                question=unit.next_question()
                if question is None:break
                x=question.state
                packet=teacher_packet(seed,mode,'target_query',x,_truth(x,mode),arm)
                if not unit.observe_target(question,_measure(site,x,('adaptive_question',step)),packet):break
            if unit.next_question() is None and not unit._fault and unit.revision.report()['remaining_functional_explanations']==1 and unit.revision.report()['new_target_query_labels']>=4:
                for i,x in enumerate(audit):
                    packet=teacher_packet(seed,mode,'independent_audit',x,_truth(x,mode),arm)
                    if not unit.audit_target(x,_measure(site,x,('adaptive_audit',i)),packet):break
        outcomes=[];parents=[];siblings=[];desc=[]
        for i,x in enumerate(test):
            frames=_measure(site,x,('adaptive_eval',i))
            outcomes.append(unit.predict(old.name,frames));parents.append(unit.predict(parent.name,frames))
            siblings.append(unit.predict(sibling.name,frames));desc.append(unit.predict(child.name,frames))
        arms[arm]={'status':unit.status(),'target':_score(outcomes,tuple(_truth(x,mode) for x in test)),
                   'parent':_score(parents,tuple(source_teacher(x) for x in test)),
                   'sibling':_score(siblings,tuple(sibling_teacher(x) for x in test)),
                   'descendant_exposed':sum(type(v) is bool for v in desc),
                   'diagnosis':unit.report()}
    if fps!=tuple(z.fingerprint for z in (parent,sibling,old,child)):
        raise AssertionError('FROZEN_KNOWLEDGE_MUTATION')
    return {'seed':seed,'condition':mode,'arms':arms,
            'matched_first_nine_responses':True,
            'frozen_old_knowledge_unchanged':True,
            'common_old_portfolio_supervised_labels':272,
            'common_reference_unlabelled_pairs':256,
            'common_new_room_unlabelled_pairs':256,
            'no_test_labels_used_for_training':True,
            'test_rows_per_arm':54,
            'elapsed_s':round(perf_counter()-start,3)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--output',required=True)
    args=p.parse_args();result={'version':VERSION,'seeds':args.seeds,'conditions':CONDITIONS,'arms':ARMS,'results':[]}
    for seed in args.seeds:
      for mode in CONDITIONS:
        try:r=run_pair(seed,mode)
        except Exception as e:r={'seed':seed,'condition':mode,'status':'RUN_FAILED','error_type':type(e).__name__,'error':str(e)}
        result['results'].append(r)
        Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        print('PAIR',seed,mode,[(a,r.get('arms',{}).get(a,{}).get('target',{}).get('correct'),r.get('arms',{}).get(a,{}).get('status'),r.get('arms',{}).get(a,{}).get('diagnosis',{}).get('additional_nine_response_rounds')) for a in ARMS],flush=True)
    result['failed_pairs']=sum('error' in row for row in result['results'])
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    if result['failed_pairs']:raise SystemExit(1)


if __name__=='__main__':main()
