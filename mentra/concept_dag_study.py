"""Teacher-only pilot of deduplicated reusable concepts (synthetic Boolean)."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from random import Random
from time import perf_counter
import json

from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_dag import ConceptRegistry, DAGConceptLearner
from mentra.concept_graph import ConceptGraph, FrozenDerived
from mentra.concept_reuse import FrozenSource

FEATURES=tuple('abcdefgh')
STUDY='MENTRA_DEDUPLICATED_CONCEPT_DAG_V1_20261109'
DEVELOPMENT_SEEDS=(8051,8052)
FRESH_SEEDS=(8141,8142,8143,8144,8145)
CHECKPOINTS=(24,32,40)


def perm(seed):
    if type(seed) is not int or seed not in DEVELOPMENT_SEEDS+FRESH_SEEDS:raise ValueError('UNKNOWN_SEED')
    a=list(range(8));Random(int.from_bytes(sha256(f'{STUDY}|features|{seed}'.encode()).digest(),'big')).shuffle(a)
    return tuple(a)


def tasks(seed):
    p=perm(seed)
    source=(('source_one',lambda x:bool(x[p[0]]^x[p[1]]^x[p[2]])),
            ('source_two',lambda x:bool(x[p[4]]^x[p[5]]^x[p[6]])),
            ('source_three',lambda x:bool(x[p[1]]^x[p[4]]^x[p[7]])))
    first=lambda x:source[0][1](x)!=source[1][1](x)
    second=lambda x:first(x) and x[p[3]]
    third=lambda x:second(x)!=source[2][1](x)
    return source,(('concept_first',first),('concept_second',second),('concept_third',third))


def split(seed):
    perm(seed)
    x=list(product((False,True),repeat=8))
    x.sort(key=lambda row:sha256((f'{STUDY}|inputs|{seed}|'+''.join(str(int(v)) for v in row)).encode()).hexdigest())
    parts=(tuple(x[:80]),tuple(x[80:120]),tuple(x[120:160]),tuple(x[160:200]),tuple(x[200:]))
    if len(set(sum((list(part) for part in parts), [])))!=256:raise AssertionError('SPLIT_OVERLAP')
    if [len(part) for part in parts]!=[80,40,40,40,56]:raise AssertionError('BAD_SPLIT')
    return parts


def metric(model,rows,teacher):
    answers=[model.predict(x) for x in rows]
    covered=sum(type(v) is bool for v in answers)
    correct=sum(v==bool(teacher(x)) for v,x in zip(answers,rows) if type(v) is bool)
    return {'covered':covered,'correct':correct,'n':len(rows),'mastered':covered==correct==len(rows)}


def run(seed):
    t=perf_counter();source_rows,t1,t2,t3,test=split(seed)
    base,target=tasks(seed)
    registry=ConceptRegistry(FEATURES)
    source_models=[]
    for name,fn in base:
        model=EvolvingConcept(name,FEATURES)
        for x in source_rows:model.observe(x,fn(x))
        registry.add_source(model)
        source_models.append(model)
    old_hashes=dict((name,registry.sha(name)) for name in registry.names())
    checkpoints=[]
    legacy_derived=[]
    legacy_priors=tuple(FrozenSource(model) for model in source_models)
    legacy_sizes=[]
    for stage,((name,fn),examples) in enumerate(zip(target,(t1,t2,t3))):
        learner=DAGConceptLearner(name,registry)
        # Ablation retains only components not needed to recover this stage.
        missing=ConceptRegistry(FEATURES)
        remaining=source_models if stage else (source_models[0],source_models[2])
        for model in remaining:missing.add_source(model)
        if stage==2:
            # Including the first derived concept cannot substitute for
            # the immediately previous second derived concept.
            snapshot=registry.export_snapshot()
            firstrecord=next(x for x in snapshot['nodes'] if x['data']['name']=='concept_first')
            reduced=missing.export_snapshot()
            reduced['nodes'].append(firstrecord)
            missing=ConceptRegistry.from_snapshot(reduced)
        ablation=DAGConceptLearner(name+'_ablation',missing)
        scratch=StreamingConceptComposer(name+'_scratch',FEATURES,max_arity=4,
                                          min_context_support=2,min_observations=24)
        report=[]
        for count,x in enumerate(examples,1):
            y=bool(fn(x));learner.observe(x,y);ablation.observe(x,y);scratch.observe(x,y)
            if count in CHECKPOINTS:
                report.append({'n':count,'reuse':metric(learner,test,fn),
                               'ablation':metric(ablation,test,fn),
                               'scratch':metric(scratch,test,fn)})
        if learner.define()['status']!='SUPPORTED_RELATION':
            return {'seed':seed,'status':'NO_GO_UNSUPPORTED_STAGE','stage':stage+1,
                    'checkpoints':checkpoints+[report]}
        chosen=learner.define()['inputs']
        registry.add_composite(learner)
        before=registry.export_snapshot()
        reloaded=ConceptRegistry.from_snapshot(before)
        if before!=reloaded.export_snapshot() or any(
                reloaded.predict(name,x)!=fn(x) for x in test):
            raise AssertionError('COMPACT_CONCEPT_RESTORE_FAILURE')
        # Matched legacy graph audit: same source feature representations,
        # same target examples, old recursive snapshots copied per stage.
        old=ConceptGraph(name,legacy_priors+tuple(legacy_derived))
        for x in examples:old.observe(x,bool(fn(x)))
        if old.define()['status']!='SUPPORTED_COMPOSITE':
            raise AssertionError('LEGACY_COMPARISON_FAILED')
        legacy_sizes.append(len(json.dumps(old.export_state(),sort_keys=True)))
        legacy_derived.append(FrozenDerived(old))
        for original,sha in old_hashes.items():
            if registry.sha(original)!=sha:raise AssertionError('FROZEN_PRIOR_DRIFT')
        old_hashes[name]=registry.sha(name)
        checkpoints.append({'target':name,'selected_inputs':chosen,'checkpoints':report,
                            'record_json_bytes':len(json.dumps(before,sort_keys=True)),
                            'node_count':len(registry.names())})
    total_legacy=sum(legacy_sizes)
    final=registry.summary()
    return {'seed':seed,'status':'THREE_HOP_DAG_COMPLETE',
            'feature_permutation':perm(seed),
            'targets':checkpoints,
            'cumulative_labels':80*3+40*3,
            'source_training_labels':240,'target_learning_labels':120,
            'heldout_n_per_target':56,'prior_states_unchanged':True,
            'registry_snapshot_json_bytes':final['total_json_bytes'],
            'recursive_legacy_derived_snapshot_sum_bytes':total_legacy,
            'registry_to_legacy_byte_ratio':final['total_json_bytes']/total_legacy,
            'no_raw_observation_rows_in_state':True,
            'source_anatomy_deduplicated':True,
            'no_optimizer_steps':True,
            'wall_seconds':round(perf_counter()-t,3)}


def audit(seeds=DEVELOPMENT_SEEDS):
    if not isinstance(seeds,tuple) or len(set(seeds))!=len(seeds) or not seeds or any(type(v) is not int or v not in DEVELOPMENT_SEEDS+FRESH_SEEDS for v in seeds):
        raise ValueError('BAD_SEED_GROUP')
    return {'study':STUDY,'seeds':list(seeds),'results':[run(s) for s in seeds],
            'real_language_semantics':False,'sealed_terminal':False,
            'store_raw_examples':False,'teacher_supplied_features_and_labels':True}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--replication',action='store_true');a=p.parse_args()
    print(json.dumps(audit(FRESH_SEEDS if a.replication else DEVELOPMENT_SEEDS),indent=2))
