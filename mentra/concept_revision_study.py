"""Teacher-only concept revision trial. Grounded feature identities STAY STABLE here.

Old target is learned correctly in an earlier world, then the teacher law
changes XOR -> OR. The learner never imports the new teacher formula, seed
split, or test answers. Anchors confirm parent/sibling have not drifted.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from mentra.concept_revision import ConceptRevision, SafeConceptRegistry, DOMAIN
from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph, FrozenDerived
from mentra.intervention_grounding_study import FEATURES, source_teacher, target_teacher

VERSION='MENTRA_COUNTEREXAMPLE_CONCEPT_REVISION_V1_20261109'
DEV_SEEDS=(12601,12602,12603)
FRESH_SEEDS=(12701,12702,12703,12704,12705)


def new_teacher(x, mode='OR'):
    parent, feature=source_teacher(x),x[3]
    if mode=='OR':return bool(parent or feature)
    if mode=='AND':return bool(parent and feature)
    if mode=='IMPLIES':return bool(not parent or feature)
    if mode=='UNCHANGED':return bool(parent != feature)
    raise ValueError('UNKNOWN_EXPERIMENT_DRIFT')


def sibling_teacher(x):
    return bool(source_teacher(x) != x[4])


def dependent_teacher(x):
    return bool(target_teacher(x) != x[5])


def anchor_cases():
    index_lists=((),(0,),(1,),(2,),(3,),(4,),(0,1),(1,2))
    return tuple(tuple(i in group for i in range(8)) for group in index_lists)


def split(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_REVISION_SEED')
    anchors=anchor_cases()
    ordered=sorted((x for x in DOMAIN if x not in anchors),
        key=lambda x: sha256((f'{VERSION}|partition|{seed}|'+''.join(str(int(z)) for z in x)).encode()).digest())
    old_source=tuple(ordered[:80])
    old_other=tuple(ordered[80:144])
    active=tuple(ordered[144:192])
    audit=tuple(ordered[192:194])
    heldout=tuple(ordered[194:])
    if (len(anchors),len(old_source),len(old_other),len(active),len(audit),len(heldout))!=(8,80,64,48,2,54):
        raise AssertionError('BAD_SPLIT')
    if len(set(anchors+old_source+old_other+active+audit+heldout))!=256:
        raise AssertionError('REPEATED_STATE_OR_TEST_LEAKAGE')
    return anchors,old_source,old_other,active,audit,heldout


def _score(predictions, labels):
    covered=sum(type(v) is bool for v in predictions)
    correct=sum(p==y for p,y in zip(predictions,labels) if type(p) is bool)
    return {'correct':correct,'covered':covered,'n':len(labels),'mastered':correct==covered==len(labels)}


def train_prior(seed):
    anchors,a,b,active,audit,test=split(seed)
    base=EvolvingConcept('learned_parent',FEATURES)
    for x in a:base.observe(x,source_teacher(x))
    frozen=FrozenSource(base)
    stale_graph=ConceptGraph('stale_target',(frozen,))
    sibling_graph=ConceptGraph('unaffected_sibling',(frozen,))
    for x in b:
        stale_graph.observe(x,target_teacher(x))
        sibling_graph.observe(x,sibling_teacher(x))
    if stale_graph.define()['status']!='SUPPORTED_COMPOSITE' or sibling_graph.define()['status']!='SUPPORTED_COMPOSITE':
        raise RuntimeError('PREVIOUS_CONCEPT_NOT_MASTERED')
    old=FrozenDerived(stale_graph)
    sibling=FrozenDerived(sibling_graph)
    descendant_graph=ConceptGraph('stale_descendant',(old,))
    for x in b:descendant_graph.observe(x,dependent_teacher(x))
    if descendant_graph.define()['status']!='SUPPORTED_COMPOSITE':
        raise RuntimeError('PREVIOUS_DESCENDANT_NOT_MASTERED')
    descendant=FrozenDerived(descendant_graph)
    # Verification is on the entire represented synthetic world; no new
    # drift-world labels used to select or train any previous model.
    if (any(frozen.predict(x)!=source_teacher(x) or
            old.predict(x)!=target_teacher(x) or
            sibling.predict(x)!=sibling_teacher(x) or
            descendant.predict(x)!=dependent_teacher(x) for x in DOMAIN)):
        raise RuntimeError('PRIOR_MODEL_NOT_VALID_IN_OLD_WORLD')
    return (frozen,sibling,old,descendant), (anchors,a,b,active,audit,test)


def run_seed(seed, mode='OR'):
    t0=perf_counter()
    (parent,sibling,stale,descendant),(anchors,a,b,active,audit,test)=train_prior(seed)
    frozen=(parent.fingerprint,sibling.fingerprint,stale.fingerprint,descendant.fingerprint)
    repair=ConceptRevision((parent,sibling),stale,(descendant.name,),active,audit)
    good_anchor_labels=tuple((source_teacher(x),sibling_teacher(x)) for x in anchors)
    registry=SafeConceptRegistry(repair,(descendant,),{parent.name:(),sibling.name:(parent.name,),stale.name:(parent.name,),descendant.name:(stale.name,)})
    anchors_passed=repair.verify_anchors(good_anchor_labels, anchors)
    if not anchors_passed:raise RuntimeError('VALID_OLD_SOURCES_FALSELY_REJECTED')
    scratch=StreamingConceptComposer('raw_4_factor_scratch',FEATURES,max_arity=4,min_context_support=2,min_observations=24)
    query_trace=[]
    for _ in range(24):
        question=repair.question()
        if question is None:break
        answer=new_teacher(question.state,mode)
        repair.observe(question,answer)
        scratch.observe(question.state,answer)
        query_trace.append({'state_mask':sum(int(b)<<(7-i) for i,b in enumerate(question.state)),
                            'label':answer,'physical_activations':question.action_cost,
                            'remaining':repair.report()['remaining_functional_explanations']})
    if repair.report()['remaining_functional_explanations']==1 and len(query_trace)>=4:
        for x in audit:repair.audit(x,new_teacher(x,mode))
    y=tuple(new_teacher(x,mode) for x in test)
    fixed=_score(tuple(registry.predict(stale.name,x) for x in test),y)
    blind=_score(tuple(stale.predict(x) for x in test),y)
    raw=_score(tuple(scratch.predict(x) for x in test),y)
    parent_retention=_score(tuple(parent.predict(x) for x in test),tuple(source_teacher(x) for x in test))
    sibling_retention=_score(tuple(sibling.predict(x) for x in test),tuple(sibling_teacher(x) for x in test))
    original_unchanged=frozen==tuple(x.fingerprint for x in (parent,sibling,stale,descendant))
    # Source contamination must NOT trigger spurious target-only repair.
    poison=ConceptRevision((parent,sibling),stale,(descendant.name,),active,audit)
    poisoned_labels=tuple((bool(source_teacher(x) or x[0] or x[1]),sibling_teacher(x)) for x in anchors)
    poisoned_blocked=not poison.verify_anchors(poisoned_labels,anchors)
    if not poisoned_blocked:raise AssertionError('KNOWN_BAD_PARENT_WAS_TRUSTED')
    if not original_unchanged:raise AssertionError('SOURCE_OR_STALE_VERSION_MUTATED')
    result={'seed':seed,'mode':mode,'repair':fixed,'blind_stale_target':blind,'same_label_raw_arity4_scratch':raw,
            'parent_retention':parent_retention,'sibling_retention':sibling_retention,
            'quarantine':repair.definition(),'knowledge_registry':registry.report(),'guard':repair.report(),
            'parent_poison_rejected':poisoned_blocked,
            'all_old_knowledge_unchanged':original_unchanged,
            'trace':query_trace,
            'physical_costs':{'source_train_labels':80,'old_target_train_labels':64,
                'old_sibling_train_labels':64,'old_descendant_train_labels':64,
                'new_anchor_verification_labels':16,
                'new_repair_labels':len(query_trace),'new_repair_audit_labels':repair.report()['audit_supervised_labels'],
                'physical_anchor_activations':sum(sum(x) for x in anchors),
                'physical_active_query_activations':repair.report()['new_target_probe_action_activations'],
                'physical_audit_activations':repair.report()['audit_action_activations'],
                'new_world_test_labels_used_for_training':0,
                'raw_scratch_has_same_target_labels_as_revision':True},
            'seconds':round(perf_counter()-t0,3)}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',required=True,type=int);p.add_argument('--output',required=True);p.add_argument('--modes',nargs='+',default=['OR','AND','IMPLIES','UNCHANGED'],choices=['OR','AND','IMPLIES','UNCHANGED'])
    args=p.parse_args()
    results={'study':VERSION,'seeds':args.seeds,'modes':args.modes,'results':[]}
    for seed in args.seeds:
     for mode in args.modes:
        try:r=run_seed(seed,mode)
        except Exception as exc:
            r={'seed':seed,'mode':mode,'error_type':type(exc).__name__,'error':str(exc),'status':'RUN_FAILED'}
        results['results'].append(r)
        Path(args.output).write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
        print('SEED',seed,mode,r.get('guard',{}).get('status',r.get('error')),
              r.get('repair',{}).get('correct'),r.get('guard',{}).get('new_target_query_labels'),flush=True)
    results['failed_seeds']=sum('error' in x for x in results['results'])
    Path(args.output).write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    if results['failed_seeds']:raise SystemExit(1)

if __name__=='__main__':main()
