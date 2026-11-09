"""Teacher-only negative-control experiment for functional semantic drift repair.

The trusted probe answers are an explicit, costly form of *new supervision*.
The student never reads hidden physical-ID mappings or teacher formulas.
One-hot probe configurations are excluded from all training and evaluation.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from mentra.semantic_anchor_repair import FunctionalAnchorRepair
from mentra.intervention_drift import SemanticDriftRepair
from mentra.intervention_drift_study import (
    TimedHiddenWorld,calibrate,learn_temporal_profile,_score,DEV_SEEDS,FRESH_SEEDS
)
from mentra.intervention_grounding_study import (
    FEATURES,source_teacher,target_teacher,
)
from mentra.concept_composition import EvolvingConcept
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph,FrozenDerived

VERSION = 'MENTRA_FUNCTIONAL_SEMANTIC_ANCHOR_V1_20261109'


def split(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:
        raise ValueError('UNREGISTERED_ANCHOR_SEED')
    probes={tuple(i==k for i in range(8)) for k in range(8)}
    rem=[x for x in product((False,True),repeat=8) if x not in probes]
    ordered=sorted(rem,key=lambda x:sha256((f'{VERSION}|split|{seed}|'+''.join(str(int(b)) for b in x)).encode()).hexdigest())
    a,b,test=tuple(ordered[:80]),tuple(ordered[80:144]),tuple(ordered[144:])
    if len(test)!=104 or (set(a)&set(test)) or (set(b)&set(test)) or (set(a)&set(b)):
        raise AssertionError('ANCHOR_LABEL_LEAKAGE')
    return a,b,test


def run_seed(seed):
    begin=perf_counter()
    a,b,test=split(seed)
    source_world=TimedHiddenWorld(seed,'source')
    target_world=TimedHiddenWorld(seed,'target')
    s_ground=calibrate(source_world)
    t_ground=calibrate(target_world)
    reference=learn_temporal_profile(source_world,s_ground)
    source=EvolvingConcept('source_parity',FEATURES)
    for i,latent in enumerate(a):
        source.observe(s_ground.decode(source_world.measure(latent,('anchor_source_train',i))),source_teacher(latent))
    frozen=FrozenSource(source)
    target=ConceptGraph('new_rule',(frozen,))
    for i,latent in enumerate(b):
        target.observe(t_ground.decode(target_world.measure(latent,('anchor_target_train',i))),target_teacher(latent))
    derived=FrozenDerived(target)
    source_fp,target_fp=frozen.fingerprint,derived.fingerprint
    drift_world=TimedHiddenWorld(seed,'drifting_site',shift=(seed%7)+1,latency_mode='independent_shift')
    drift_grounder=calibrate(drift_world)
    drift_signatures=learn_temporal_profile(drift_world,drift_grounder)
    temporal=SemanticDriftRepair(reference)
    temporal_verdict=temporal.repair(drift_grounder,drift_signatures)
    # The teacher knows the physical action effects. The student receives only
    # the *answers* of two frozen concepts for each isolated action; the
    # physical factor ID is never passed through the learner API.
    probes=[]
    for observed_action in range(8):
        canonical=drift_world.observed_to_physical[observed_action]
        latent=tuple(k==canonical for k in range(8))
        probes.append((source_teacher(latent),target_teacher(latent)))
    anchor=FunctionalAnchorRepair((frozen,derived))
    verdict=anchor.calibrate(tuple(probes))
    states=tuple(drift_grounder.decode(drift_world.measure(x,('anchor_eval',j))) for j,x in enumerate(test))
    grounded=tuple(anchor.predict(x,1) for x in states)
    source_preds=tuple(anchor.predict(x,0) for x in states)
    no_repair=tuple(derived.predict(x) for x in states)
    timing=tuple(derived.predict(temporal.decode(drift_world.measure(x,('anchor_eval',j))))
                 if temporal_verdict.supported else None for j,x in enumerate(test))
    good=_score(grounded,tuple(target_teacher(x) for x in test))
    source_retention=_score(source_preds,tuple(source_teacher(x) for x in test))
    unaligned=_score(no_repair,tuple(target_teacher(x) for x in test))
    misguided=_score(timing,tuple(target_teacher(x) for x in test))
    # Incomplete trusted probe set is fail-closed, never silently repaired.
    missing=FunctionalAnchorRepair((frozen,derived))
    try:
        missing.calibrate(tuple(probes[:7]))
        missing_rejected=False
    except ValueError:
        missing_rejected=True
    if frozen.fingerprint!=source_fp or derived.fingerprint!=target_fp:
        raise AssertionError('SEMANTIC_ANCHOR_ALTERED_FROZEN_KNOWLEDGE')
    return {'seed':seed,'anchor_verdict':anchor.audit(),
            'target':good,'source_retention':source_retention,
            'no_repair':unaligned,'misleading_temporal_signature':misguided,
            'temporal_status':temporal_verdict.status,
            'wrong_timing_mapping':temporal_verdict.observed_to_reference!=drift_world.observed_to_physical,
            'trusted_probe_labels':16,'missing_probe_rejected':missing_rejected,
            'source_frozen':frozen.fingerprint==source_fp,
            'target_frozen':derived.fingerprint==target_fp,
            'real_costs':{'source_concept_labels':80,'target_concept_labels':64,
                          'new_room_anchor_labels':16,'new_room_concept_training_labels':0,
                          'new_room_evaluation_rows':104,
                          'unlabelled_intervention_before_after_pairs':3*8*32,
                          'unlabelled_temporal_trials':2*8*12,
                          'sensor_frames_per_temporal_trial':9*5},
            'elapsed_s':round(perf_counter()-begin,3)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--output',required=True)
    opts=p.parse_args()
    report={'version':VERSION,'seeds':opts.seeds,'results':[]};failures=0
    for seed in opts.seeds:
        try:
            result=run_seed(seed)
            print('SEED',seed,'verified',result['target']['correct'],'unanchored',result['misleading_temporal_signature']['correct'],flush=True)
        except Exception as e:
            result={'seed':seed,'status':'RUN_FAILED','error_type':type(e).__name__,'error':str(e)};failures+=1
            print('FAILED',seed,repr(e),flush=True)
        report['results'].append(result)
        Path(opts.output).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    report['failed_seeds']=failures
    Path(opts.output).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
