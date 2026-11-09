"""Teacher-only experiment for sensor vs relation vs noisy-feedback diagnosis.

The learner receives only raw sensor transitions, sensor frames, repeated
teacher Boolean responses, and frozen concept objects. Latent laws and actual
physical states stay in this evaluator, not in joint_fault_diagnosis.py.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from mentra.concept_composition import EvolvingConcept
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph, FrozenDerived
from mentra.concept_revision import DOMAIN
from mentra.concept_revision_study import anchor_cases, new_teacher, sibling_teacher, dependent_teacher
from mentra.intervention_grounding_study import HiddenSensorWorld, FEATURES, source_teacher, target_teacher
from mentra.intervention_grounding import InterventionGrounder
from mentra.joint_fault_diagnosis import JointFaultDiagnosis, VOTES_PER_QUESTION

VERSION='MENTRA_JOINT_GROUNDING_CONCEPT_FEEDBACK_DIAGNOSIS_20261109_V1'
DEV_SEEDS=(13501,13502,13503)
FRESH_SEEDS=(13601,13602,13603,13604,13605)
CONDITIONS=('SENSOR_ONLY','RULE_ONLY','BOTH','NOISE_ONLY','CLEAN')


def partition(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_FAULT_DIAGNOSIS_SEED')
    anchors=anchor_cases()
    ordered=sorted((x for x in DOMAIN if x not in anchors),
        key=lambda x:sha256((f'{VERSION}|partition|{seed}|'+''.join(str(int(z)) for z in x)).encode()).digest())
    old_source=tuple(ordered[:80]);old_others=tuple(ordered[80:144]);questions=tuple(ordered[144:192]);audits=tuple(ordered[192:194]);heldout=tuple(ordered[194:])
    if len(heldout)!=54 or len(set(anchors+old_source+old_others+questions+audits+heldout))!=256:
        raise AssertionError('STATE_PARTITION_LEAKAGE')
    return anchors,old_source,old_others,questions,audits,heldout


def prior_portfolio(seed):
    anchors,base_rows,other_rows,questions,audits,heldout=partition(seed)
    parent_base=EvolvingConcept('learned_parent',FEATURES)
    for x in base_rows:parent_base.observe(x,source_teacher(x))
    parent=FrozenSource(parent_base)
    old_graph=ConceptGraph('stale_target',(parent,))
    sibling_graph=ConceptGraph('unaffected_sibling',(parent,))
    for x in other_rows:
        old_graph.observe(x,target_teacher(x))
        sibling_graph.observe(x,sibling_teacher(x))
    if old_graph.define()['status']!='SUPPORTED_COMPOSITE' or sibling_graph.define()['status']!='SUPPORTED_COMPOSITE':
        raise RuntimeError('OLD_TARGET_OR_SIBLING_NOT_LEARNED')
    old=FrozenDerived(old_graph)
    sibling=FrozenDerived(sibling_graph)
    child_graph=ConceptGraph('stale_descendant',(old,))
    for x in other_rows:child_graph.observe(x,dependent_teacher(x))
    if child_graph.define()['status']!='SUPPORTED_COMPOSITE':
        raise RuntimeError('OLD_DESCENDANT_NOT_LEARNED')
    child=FrozenDerived(child_graph)
    if any(parent.predict(x)!=source_teacher(x) or sibling.predict(x)!=sibling_teacher(x) or old.predict(x)!=target_teacher(x) or child.predict(x)!=dependent_teacher(x) for x in DOMAIN):
        raise RuntimeError('OLD_KNOWLEDGE_NOT_MASTERED')
    return (parent,sibling,old,child),(anchors,base_rows,other_rows,questions,audits,heldout)


def _hash_sample(seed,condition,purpose,x,repeat):
    key=f'{VERSION}|noise|{seed}|{condition}|{purpose}|'+''.join(str(int(v)) for v in x)+f'|{repeat}'
    return int.from_bytes(sha256(key.encode()).digest()[:8],'big')/2**64


def teacher_votes(seed,condition,purpose,x,truth,*,correlated=False):
    if type(truth) is not bool:raise ValueError('NON_BOOLEAN_TEACHER_LABEL')
    rate=.09 if condition=='NOISE_ONLY' else .06
    if condition=='CLEAN':rate=0.0
    if correlated:return tuple(not truth for _ in range(VOTES_PER_QUESTION))
    return tuple(truth ^ (_hash_sample(seed,condition,purpose,x,i)<rate)
                 for i in range(VOTES_PER_QUESTION))


def _target(x,condition,poison=False):
    if condition in ('RULE_ONLY','BOTH'):return new_teacher(x,'OR')
    return target_teacher(x)


def _score(preds,ys):
    count=sum(type(x) is bool for x in preds)
    correct=sum(x==y for x,y in zip(preds,ys) if type(x) is bool)
    return {'correct':correct,'covered':count,'n':len(ys),'mastered':count==correct==len(ys)}


def _measure(world,x,tag):return world.measure(x,tag)


def _calibrate(world,*,scramble=False,limit=32):
    model=InterventionGrounder()
    for action in range(8):
        for trial in range(limit):
            before,after=world.transition(action,trial)
            model.observe_transition((action+1)%8 if scramble else action,before,after)
    return model


def run_seed(seed,condition,*,correlated=False,scramble=False,short_calibration=False,independent_audit=True):
    if condition not in CONDITIONS or type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_TRIAL')
    start=perf_counter()
    (parent,sibling,old,child),(anchors,base_rows,other_rows,pool,audits,heldout)=prior_portfolio(seed)
    original_fps=tuple(c.fingerprint for c in (parent,sibling,old,child))
    reference_room=HiddenSensorWorld(seed,'joint_reference')
    destination='joint_reference' if condition in ('RULE_ONLY','NOISE_ONLY','CLEAN') else 'joint_rewired_'+condition
    new_room=HiddenSensorWorld(seed,destination)
    reference_grounder=_calibrate(reference_room)
    reference_grounder.finish()
    learner=JointFaultDiagnosis(reference_grounder,(parent,sibling),old,(child,),
        {parent.name:(),sibling.name:(parent.name,),old.name:(parent.name,),child.name:(old.name,)},pool,audits)
    for action in range(8):
        for trial in range(8 if short_calibration else 32):
            before,after=new_room.transition(action,trial)
            learner.observe_calibration((action+1)%8 if scramble else action,before,after)
    grounded=learner.finish_calibration()
    label_count=0
    if grounded:
        frames=tuple(_measure(new_room,x,('anchor',i)) for i,x in enumerate(anchors))
        pairs=[]
        for x in anchors:
            pairs.append((teacher_votes(seed,condition,'parent',x,source_teacher(x)),
                          teacher_votes(seed,condition,'sibling',x,sibling_teacher(x))))
        source_ok=learner.verify_sources(anchors,frames,tuple(pairs))
        label_count+=learner.report()['teacher_responses']
    else:source_ok=False
    trace=[]
    if source_ok:
        for i in range(24):
            question=learner.next_question()
            if question is None:break
            x=question.state
            votes=teacher_votes(seed,condition,'target_q',x,_target(x,condition),correlated=correlated)
            ok=learner.observe_target(question,_measure(new_room,x,('question',i)),votes)
            trace.append({'action_mask':sum(int(b)<<(7-j) for j,b in enumerate(x)),
                          'yes_votes':sum(votes),'remaining':learner.revision.report()['remaining_functional_explanations']})
            if not ok:break
        if learner.next_question() is None and not learner._fault and learner.revision.report()['remaining_functional_explanations']==1 and len(trace)>=4:
            for i,x in enumerate(audits):
                votes=teacher_votes(seed,condition,'independent_target_audit' if independent_audit else 'target_audit',x,
                    _target(x,condition),correlated=correlated and not independent_audit)
                if not learner.audit_target(x,_measure(new_room,x,('audit',i)),votes):break
    predictions=[];stale=[];sources=[];siblings=[];children=[]
    ys=tuple(_target(x,condition) for x in heldout)
    for i,x in enumerate(heldout):
        frames=_measure(new_room,x,('eval',i))
        predictions.append(learner.predict(old.name,frames))
        siblings.append(learner.predict(sibling.name,frames))
        sources.append(learner.predict(parent.name,frames))
        children.append(learner.predict(child.name,frames))
        # Old learner WITHOUT new-room grounding and rule revision.
        stale.append(old.predict(reference_grounder.decode(frames)))
    if original_fps!=tuple(c.fingerprint for c in (parent,sibling,old,child)):
        raise AssertionError('OLD_KNOWLEDGE_WAS_MUTATED')
    result={
        'seed':seed,'condition':condition,'stress_correlated_teacher':correlated,
        'stress_scrambled_action_names':scramble,'stress_insufficient_calibration':short_calibration,
        'independent_audit_teacher_assumed':independent_audit,
        'diagnosis':learner.report(), 'grounder_calibrated':grounded,'source_anchors_passed':source_ok,
        'target':_score(predictions,ys),'blind_old_knowledge':_score(stale,ys),
        'source_retention':_score(sources,tuple(source_teacher(x) for x in heldout)),
        'sibling_retention':_score(siblings,tuple(sibling_teacher(x) for x in heldout)),
        'descendant_predictions_exposed':sum(type(x) is bool for x in children),
        'immutable_old_model_snapshots':True,
        'actual_costs':{'previous_source_and_concepts_labels':272,
            'reference_unlabelled_transition_pairs':256,
            'new_room_unlabelled_transition_pairs':8*(8 if short_calibration else 32),
            'new_room_teacher_response_bits':learner.report()['teacher_responses'],
            'new_room_distinct_concept_questions':learner.report()['teacher_questions'],
            'new_room_sensor_frames_in_queries_and_anchors':learner.report()['physical_sensor_frames_read'],
            'new_room_active_probe_action_activations':learner.report()['physical_probe_action_activations'],
            'new_room_sensor_frames_for_evaluation':54*5,
            'source_and_target_labels_from_heldout_used_for_training':0},
        'query_summary':{'target_probes':len(trace),'label_vote_disagreements':learner.report()['contradictory_teacher_votes']},
        'seconds':round(perf_counter()-start,3),
    }
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--output',required=True)
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    args=p.parse_args();results={'version':VERSION,'seeds':args.seeds,'conditions':args.conditions,'results':[]}
    for seed in args.seeds:
        for mode in args.conditions:
            try:r=run_seed(seed,mode)
            except Exception as exc:r={'seed':seed,'condition':mode,'error_type':type(exc).__name__,'error':str(exc),'status':'RUN_FAILED'}
            results['results'].append(r)
            Path(args.output).write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
            print('RUN',seed,mode,r.get('diagnosis',{}).get('status',r.get('error')),r.get('target',{}).get('correct'),flush=True)
    results['failed_trials']=sum('error' in r for r in results['results'])
    Path(args.output).write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    if results['failed_trials']:raise SystemExit(1)


if __name__=='__main__':main()
