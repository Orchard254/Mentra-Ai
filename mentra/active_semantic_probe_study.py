"""Teacher-only study for choosing semantic repair questions by information gain.

Hidden action permutation, concept formula labels and evaluation answers are
HERE, not available to the learner. Probe pool is separated from source,
target, and evaluation states *after* teacher-only room permutation.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter

from mentra.active_semantic_probes import (ActiveSemanticProbeRepair, bits,
    public_probe_pool, MAX_LABELS)
from mentra.intervention_drift_study import TimedHiddenWorld,calibrate,_score
from mentra.intervention_grounding_study import FEATURES,source_teacher,target_teacher
from mentra.concept_composition import EvolvingConcept
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph,FrozenDerived

VERSION='MENTRA_ACTIVE_SEMANTIC_PROBES_V1_20261109'
DEV_SEEDS=(11601,11602,11603)
FRESH_SEEDS=(11701,11702,11703,11704,11705)


def rng(*args):
    return Random(int.from_bytes(sha256('|'.join(map(str,(VERSION,*args))).encode()).digest(),'big'))


class FullyPermutedWorld(TimedHiddenWorld):
    """Teacher-only arbitrary action-ID permutation; sensor channels rewired."""
    def __init__(self,seed,room,**kwargs):
        super().__init__(seed,room,**kwargs)
        mapping=list(range(8))
        rng('new_actions',seed,room).shuffle(mapping)
        self._hidden_mapping=tuple(mapping)

    @property
    def observed_to_physical(self):
        return self._hidden_mapping


def latent_from_observed(mask:int, hidden_map:tuple[int,...]) -> tuple[bool,...]:
    observed=bits(mask)
    physical=[False]*8
    for i,k in enumerate(hidden_map):
        physical[k]=observed[i]
    return tuple(physical)


def split(seed:int, hidden_map:tuple[int,...]):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_ACTIVE_SEED')
    if (not isinstance(hidden_map,tuple) or sorted(hidden_map)!=list(range(8))):
        raise ValueError('INVALID_TEACHER_MAPPING')
    pool={latent_from_observed(mask,hidden_map) for mask in public_probe_pool()}
    rest=[x for x in product((False,True),repeat=8) if x not in pool]
    ordered=sorted(rest,key=lambda x:sha256((f'{VERSION}|split|{seed}|'+''.join(str(int(v)) for v in x)).encode()).hexdigest())
    source,target,heldout=tuple(ordered[:80]),tuple(ordered[80:144]),tuple(ordered[144:])
    if (len(pool),len(source),len(target),len(heldout))!=(48,80,64,64):
        raise AssertionError('BAD_ACTIVE_PROBE_DISJOINT_SPLIT')
    if len(set(source+target+heldout)|pool)!=256:
        raise AssertionError('PROBES_OVERLAP_TRAIN_OR_TEST')
    return source,target,heldout


def actual_answer(world, mask, concept_index):
    physical=latent_from_observed(mask,world.observed_to_physical)
    return source_teacher(physical) if concept_index==0 else target_teacher(physical)


def run_policy(models,world,mode,seed):
    """Adaptive or predetermined probes; only receives teacher Boolean answers."""
    align=ActiveSemanticProbeRepair(models)
    pool=public_probe_pool()
    transcript=[]
    if mode=='active':
        while not align.verified() and len(transcript)<MAX_LABELS:
            question=align.next_question()
            if question is None:break
            answer=actual_answer(world,question.mask,question.concept_index)
            align.observe(question,answer)
            transcript.append((question.mask,question.concept_index,int(answer)))
    elif mode=='passive16':
        # The *existing* 16-probe protocol; no adaptivity, fixed cost.
        from mentra.semantic_anchor_repair import FunctionalAnchorRepair
        old=FunctionalAnchorRepair(models)
        trusted=tuple(tuple(actual_answer(world,1<<(7-i),c) for c in range(len(models)))
                      for i in range(8))
        verdict=old.calibrate(trusted)
        return old,{'status':verdict.status,'labels':16,'interventions':16,
                    'candidate_count':verdict.compatible_mappings,'transcript_sha256':sha256(str(trusted).encode()).hexdigest()}
    elif mode in ('random8','random16'):
        schedule=[(m,c) for m in pool for c in range(len(models))]
        rng('random_policy',seed).shuffle(schedule)
        # Use same candidate filtering; the active chooser chooses its *next*
        # question, so this baseline uses independent consistency filtering.
        # It must not cheat by reusing active's chosen probe sequence.
        import numpy as np
        remaining=np.arange(len(align._perms),dtype=np.int32)
        for mask,c in schedule[:(8 if mode=='random8' else MAX_LABELS)]:
            idx=align._queries.index((mask,c))
            y=actual_answer(world,mask,c)
            remaining=remaining[align._precomputed[idx,remaining]==y]
            transcript.append((mask,c,int(y)))
        align._version=remaining
        align._seen={(m,c) for m,c,y in transcript}
    else:
        raise ValueError('UNREGISTERED_QUERY_POLICY')
    # Two independent held-out challenge questions, paid separately.
    audited=[]
    if mode=='active' and align.verified():
        for mask,c in align.audit_questions():
            truth=actual_answer(world,mask,c)
            ok=align.audit_observe(mask,c,truth)
            audited.append((mask,c,int(truth),ok))
            if not ok:break
    report=align.report()
    return align,{'status':report['status'],'labels':len(transcript)+len(audited),
                  'selection_labels':len(transcript),
                  'audit_labels':len(audited),
                  'audit_passed':report['independent_audit_passed'] if mode=='active' else None,
                  'interventions':sum(m.bit_count() for m,_,_ in transcript)
                                  +sum(m.bit_count() for m,_,_,_ in audited),
                  'selection_interventions':sum(m.bit_count() for m,_,_ in transcript),
                  'audit_interventions':sum(m.bit_count() for m,_,_,_ in audited),
                  'candidate_count':report['remaining_action_mappings'],
                  'whole_domain_equivalent':report['whole_domain_functionally_equivalent'],
                  'transcript_sha256':sha256(json.dumps(transcript).encode()).hexdigest(),
                  'probe_trace':transcript,'audit_trace':audited}


def run_seed(seed:int):
    t0=perf_counter()
    if seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_ACTIVE_SEED')
    source_room=TimedHiddenWorld(seed,'active_source')
    target_room=TimedHiddenWorld(seed,'active_target')
    new_room=FullyPermutedWorld(seed,'active_new',latency_mode='independent_shift')
    a,b,heldout=split(seed,new_room.observed_to_physical)
    s_ground=calibrate(source_room)
    t_ground=calibrate(target_room)
    new_ground=calibrate(new_room)
    source=EvolvingConcept('source_parity',FEATURES)
    for i,x in enumerate(a):
        source.observe(s_ground.decode(source_room.measure(x,('active_source',i))),source_teacher(x))
    frozen=FrozenSource(source)
    target=ConceptGraph('reused_target',(frozen,))
    for i,x in enumerate(b):
        target.observe(t_ground.decode(target_room.measure(x,('active_target',i))),target_teacher(x))
    derived=FrozenDerived(target)
    before=(frozen.fingerprint,derived.fingerprint)
    models=(frozen,derived)
    adaptive,adaptive_meta=run_policy(models,new_room,'active',seed)
    passive,passive_meta=run_policy(models,new_room,'passive16',seed)
    random_model,random_meta=run_policy(models,new_room,'random8',seed)
    random16_model,random16_meta=run_policy(models,new_room,'random16',seed)
    ground_data=tuple(new_ground.decode(new_room.measure(x,('active_eval',j)))
                      for j,x in enumerate(heldout))
    truth_target=tuple(target_teacher(x) for x in heldout)
    truth_source=tuple(source_teacher(x) for x in heldout)
    metrics={}
    for name,model in (('active',adaptive),('passive16',passive),('random8',random_model),('random16',random16_model)):
        metrics[name]={'target':_score(tuple(model.predict(x,1) for x in ground_data),truth_target),
                       'retained_source':_score(tuple(model.predict(x,0) for x in ground_data),truth_source)}
    if (frozen.fingerprint,derived.fingerprint)!=before:
        raise AssertionError('SOURCE_OR_TARGET_FINGERPRINT_DRIFTED')
    return {'seed':seed,'status':'COMPLETE',
            'results':metrics,
            'query_costs':{'active':adaptive_meta,'passive16':passive_meta,'random8':random_meta,'random16':random16_meta},
            'frozen_knowledge_unchanged':True,
            'training_costs':{'source_labels':80,'target_labels':64,'new_room_labels_active':adaptive_meta['labels'],
                             'new_room_labels_passive':16,'new_room_labels_random8':8,'new_room_labels_random16':16,
                             'new_room_unlabelled_transition_pairs':3*8*32,
                             'new_room_heldout_rows':64},
            'elapsed_seconds':round(perf_counter()-t0,4)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--output',required=True);opt=p.parse_args()
    report={'study':VERSION,'seeds':opt.seeds,'results':[]}
    errors=0
    for seed in opt.seeds:
        try:
            row=run_seed(seed)
            print('SEED',seed,'active labels',row['query_costs']['active']['labels'],
                  'certified',row['query_costs']['active']['whole_domain_equivalent'],
                  'target',row['results']['active']['target'],flush=True)
        except Exception as exc:
            row={'seed':seed,'status':'RUN_FAILED','error':str(exc),'type':type(exc).__name__}
            errors+=1;print('SEED_FAILED',seed,repr(exc),flush=True)
        report['results'].append(row)
        Path(opt.output).write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    report['failed_seeds']=errors
    Path(opt.output).write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
