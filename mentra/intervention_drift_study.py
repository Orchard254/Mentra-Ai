"""Teacher-only synthetic test of action-ID semantic drift and active repair.

Hidden physical factor mapping, concept labels and response timing live here,
NEVER in the student drift alignment implementation. Sensors are rewired and
polarity inverted independently across rooms. The *action IDs* are also
permuted in the new room, and permuted again after a mid-session drift.

Latencies are stable unique physical cues in the main experiment. A separate
adversarial control permutes physical latencies independently and demonstrates
that a single fingerprint modality can produce confidently wrong repair.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter

from mentra.intervention_grounding import InterventionGrounder
from mentra.intervention_drift import TemporalSignatures, SemanticDriftRepair
from mentra.intervention_grounding_study import (
    HiddenSensorWorld, FEATURES, source_teacher, target_teacher,
    SOURCE_ROWS, TARGET_ROWS, HOLDOUT_ROWS, READS,
)
from mentra.concept_composition import EvolvingConcept
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph, FrozenDerived

VERSION = 'MENTRA_CAUSAL_TIMING_DRIFT_V1_20261109'
DEV_SEEDS = (10111, 10112, 10113)
FRESH_SEEDS = (10201, 10202, 10203, 10204, 10205)
TEMPORAL_TRIALS = 12
PHASES = 9
CALIBRATION_PAIRS = 32


def _rng(*keys):
    return Random(int.from_bytes(sha256('|'.join(map(str, (VERSION,*keys))).encode()).digest(), 'big'))


def split(seed: int):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('UNREGISTERED_DRIFT_SEED')
    universe = tuple(product((False, True), repeat=8))
    ordered = sorted(universe, key=lambda x: sha256((f'{VERSION}|heldout|{seed}|'+''.join(map(str,map(int,x)))).encode()).hexdigest())
    a,b,c = tuple(ordered[:80]), tuple(ordered[80:144]), tuple(ordered[144:])
    if len(set(a+b+c))!=256 or len(c)!=112:
        raise AssertionError('LEAKY_SPLIT')
    return a,b,c


class TimedHiddenWorld(HiddenSensorWorld):
    """Controlled environment, not imported by the student learner."""
    def __init__(self, seed: int, room: str, *, shift: int = 0,
                 latency_mode: str = 'stable'):
        super().__init__(seed, room)
        if type(shift) is not int or not 0 <= shift < 8:
            raise ValueError('SHIFT_OUT_OF_DOMAIN')
        if latency_mode not in ('stable', 'aliased', 'independent_shift'):
            raise ValueError('BAD_LATENCY_MODE')
        self.shift=shift
        self.latency_mode=latency_mode

    @property
    def observed_to_physical(self):
        return tuple((a + self.shift)%8 for a in range(8))

    def transition(self, action, index):
        if type(action) is not int or not 0 <= action < 8:
            raise ValueError('BAD_ACTION')
        physical=self.observed_to_physical[action]
        r=_rng('transition',self.seed,self.room,self.shift,action,index)
        state=tuple(bool(r.getrandbits(1)) if i!=physical else False for i in range(8))
        after=list(state);after[physical]=True
        return self.sense(state,('drift_before',self.shift,action,index)),self.sense(tuple(after),('drift_after',self.shift,action,index))

    def latency(self, physical):
        if self.latency_mode=='aliased':return 4
        if self.latency_mode=='independent_shift':return ((physical+2)%8)+1
        return physical+1

    def trajectory(self, action, trial, phase):
        if type(phase) is not int or not 0 <= phase < PHASES:
            raise ValueError('UNKNOWN_TEMPORAL_PHASE')
        physical=self.observed_to_physical[action]
        r=_rng('trajectory_initial',self.seed,self.room,self.shift,action,trial)
        state=[bool(r.getrandbits(1)) if i!=physical else False for i in range(8)]
        if phase >= self.latency(physical):state[physical]=True
        return tuple(self.sense(tuple(state),('phase',self.shift,action,trial,phase,reading))
                     for reading in range(READS))


def calibrate(world):
    grounder=InterventionGrounder()
    for action in range(8):
        for i in range(CALIBRATION_PAIRS):
            before,after=world.transition(action,i)
            grounder.observe_transition(action,before,after)
    grounder.finish()
    return grounder


def learn_temporal_profile(world,grounder):
    profile=TemporalSignatures()
    for action in range(8):
        for trial in range(TEMPORAL_TRIALS):
            observed=tuple(grounder.decode(world.trajectory(action,trial,phase))[action]
                           for phase in range(PHASES))
            profile.observe(action,observed)
    return profile.seal()


def _score(preds, labels):
    if len(preds)!=len(labels):raise AssertionError('MISSING_EVALUATION_ROWS')
    covered=sum(type(x) is bool for x in preds)
    correct=sum(x==y for x,y in zip(preds,labels) if type(x) is bool)
    return {'correct':correct,'covered':covered,'n':len(labels),'mastered':correct==covered==len(labels)}


def run_seed(seed: int):
    t0=perf_counter()
    train_a,train_b,test_states=split(seed)
    old=TimedHiddenWorld(seed,'source')
    second=TimedHiddenWorld(seed,'target')
    g0,g1=calibrate(old),calibrate(second)
    reference=learn_temporal_profile(old,g0)
    reference_sha=reference.snapshot()['sha256']
    source=EvolvingConcept('source_parity',FEATURES)
    for i,x in enumerate(train_a):
        source.observe(g0.decode(old.measure(x,('source',i))),source_teacher(x))
    frozen=FrozenSource(source)
    new_concept=ConceptGraph('new_rule',(frozen,))
    for i,x in enumerate(train_b):
        new_concept.observe(g1.decode(second.measure(x,('target',i))),target_teacher(x))
    new_frozen=FrozenDerived(new_concept)
    original_source_fp=frozen.fingerprint
    original_target_fp=new_frozen.fingerprint
    s1=_rng('first_shift',seed).randint(1,7)
    s2=((s1+_rng('next_shift',seed).randint(1,6)-1)%7)+1
    if s2==s1:s2=s1%7+1
    controller=SemanticDriftRepair(reference)
    stages=[]
    for index, shift in enumerate((s1,s2)):
        room=TimedHiddenWorld(seed,'drifting_site',shift=shift)
        grounder=calibrate(room)
        profile=learn_temporal_profile(room,grounder)
        audit=controller.repair(grounder,profile)
        if audit.supported:
            actual=tuple(controller.decode(room.measure(x,('stage',index,j))) for j,x in enumerate(test_states))
        else:
            actual=tuple(None for _ in test_states)
        uncorrected=tuple(grounder.decode(room.measure(x,('stage',index,j))) for j,x in enumerate(test_states))
        true_target=tuple(target_teacher(x) for x in test_states)
        true_source=tuple(source_teacher(x) for x in test_states)
        fixed_source=_score(tuple(frozen.predict(x) if x is not None else None for x in actual),true_source)
        fixed_target=_score(tuple(new_frozen.predict(x) if x is not None else None for x in actual),true_target)
        no_repair=_score(tuple(new_frozen.predict(x) for x in uncorrected),true_target)
        stages.append({'stage':index+1,'shift':shift,
                       'drift_verdict':controller.audit(),
                       'target':fixed_target,'source_retention':fixed_source,
                       'no_identity_repair':no_repair,
                       'actual_mapping':list(room.observed_to_physical),
                       'mapping_recovered':audit.observed_to_reference == room.observed_to_physical})
        if frozen.fingerprint!=original_source_fp or new_frozen.fingerprint!=original_target_fp:
            raise AssertionError('LEARNED_CONCEPT_WEIGHTS_CHANGED_AFTER_REPAIR')
        if reference.snapshot()['sha256']!=reference_sha:
            raise AssertionError('SOURCE_CAUSAL_SEMANTICS_MUTATED')
    # Identifiability audit: if all eight physical effects share the same
    # response trajectory, the learner must refuse to guess which was which.
    ambiguous_world=TimedHiddenWorld(seed,'drifting_site',shift=s2,latency_mode='aliased')
    ambiguous_grounder=calibrate(ambiguous_world)
    ambiguous_profile=learn_temporal_profile(ambiguous_world,ambiguous_grounder)
    ambiguous=controller.repair(ambiguous_grounder,ambiguous_profile)
    refusal=controller.decode(ambiguous_world.measure(test_states[0],('ambiguous',0)))
    # Failure-mode control: timing itself changes independently of physical
    # meaning. Matching a single signature may confidently map the WRONG factor.
    deceptive_world=TimedHiddenWorld(seed,'drifting_site',shift=s2,latency_mode='independent_shift')
    deceptive_grounder=calibrate(deceptive_world)
    deceptive_profile=learn_temporal_profile(deceptive_world,deceptive_grounder)
    deceptive=controller.repair(deceptive_grounder,deceptive_profile)
    deceptive_preds=tuple(new_frozen.predict(controller.decode(deceptive_world.measure(x,('deceptive',j))))
                           if deceptive.supported else None
                           for j,x in enumerate(test_states))
    deceived=_score(deceptive_preds,tuple(target_teacher(x) for x in test_states))
    return {'seed':seed,'stages':stages,'model_status':{'source':source.define()['status'],
             'target':new_concept.define()['status']},
            'ambiguous_fingerprint':{'status':ambiguous.status,'reason':ambiguous.reason,
                                     'abstained':refusal is None},
            'adversarial_physical_timing_changed':{'alignment_status':deceptive.status,
                                                  'transfer':deceived},
            'frozen_source_intact':frozen.fingerprint==original_source_fp,
            'frozen_target_intact':new_frozen.fingerprint==original_target_fp,
            'real_label_cost':{'old_source_labels':SOURCE_ROWS,'old_target_labels':TARGET_ROWS,
                               'drift_room_concept_labels':0},
            'intervention_cost':{'per_room_before_after_pairs':256,
              'main_rooms_calibrated':4,'other_controls_calibrated':2,
              'temporal_probe_trials_per_action':TEMPORAL_TRIALS,
              'temporal_probe_phases_per_trial':PHASES,
              'frames_per_probe_phase':READS,
              'temporal_rooms_observed':5},
            'elapsed_s':round(perf_counter()-t0,3)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--output',required=True)
    opts=p.parse_args()
    report={'version':VERSION,'seeds':opts.seeds,'results':[]}
    failures=0
    for seed in opts.seeds:
        try:
            row=run_seed(seed)
            print('SEED',seed,'stages',[(s['target']['correct'],s['drift_verdict']['status']) for s in row['stages']],flush=True)
        except Exception as e:
            row={'seed':seed,'status':'RUN_FAILED','error_type':type(e).__name__,'error':str(e)}
            print('FAILED',seed,type(e).__name__,str(e),flush=True)
            failures+=1
        report['results'].append(row)
        Path(opts.output).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    report['failed_seeds']=failures
    Path(opts.output).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
