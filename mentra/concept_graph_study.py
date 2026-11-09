"""Synthetic teacher-only developmental protocol for two-source composition.

No model code imports the teacher functions. Boolean features are not grounded
in language or the physical world. Public developmental seeds are not sealed.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from time import perf_counter
import json

from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph, FrozenDerived

FEATURES=tuple('abcdefgh')
DEV_SEEDS=(7801,7802,7803)
REPLICATION_SEEDS=(7901,7902,7903,7904,7905)
CHECKPOINTS=(24,32,40,48,56)
TAG='MENTRA_CONCEPT_GRAPH_TRANSFER_V1'


def source_tasks():
    return (
        ('parity_abc', lambda x: x[0]^x[1]^x[2]),
        ('parity_efg', lambda x: x[4]^x[5]^x[6]),
        ('parity_beh', lambda x: x[1]^x[4]^x[7]),
    )


def target_tasks():
    src=source_tasks()
    first=lambda x: bool(src[0][1](x) ^ src[1][1](x))
    second=lambda x: bool(first(x) and x[3])
    return (('combined_prior_xor', first),('reuse_learned_target_and',second))


def split(seed):
    if type(seed) is not int or seed not in DEV_SEEDS+REPLICATION_SEEDS:
        raise ValueError('UNREGISTERED_SEED')
    vals=tuple(product((False,True),repeat=8))
    ordered=tuple(sorted(vals,key=lambda x:sha256((f'{TAG}|{seed}|'+''.join(map(lambda z:str(int(z)),x))).encode()).hexdigest()))
    a,b,c,d=ordered[:80],ordered[80:136],ordered[136:192],ordered[192:]
    if len(set(a+b+c+d))!=256 or any(len(z)!=n for z,n in zip((a,b,c,d),(80,56,56,64))):
        raise AssertionError('LEAKED_OR_INCOMPLETE_SPLITS')
    return a,b,c,d


def sources_for(examples):
    nodes=[]
    for name,teacher in source_tasks():
        source=EvolvingConcept(name,FEATURES)
        for x in examples:
            source.observe(x,bool(teacher(x)))
        nodes.append(FrozenSource(source))
    return tuple(nodes)


def score(model, examples, truth):
    results=[model.predict(x) for x in examples]
    covered=sum(type(z) is bool for z in results)
    correct=sum(z == bool(truth(x)) for z,x in zip(results,examples) if type(z) is bool)
    return {'correct':correct,'covered':covered,'n':len(examples),
            'full':correct==len(examples) and covered==len(examples)}


def attempt(seed:int):
    t0=perf_counter();src_data,first_data,second_data,heldout=split(seed)
    learned=sources_for(src_data)
    source_hashes=tuple(s.fingerprint for s in learned)
    targets=target_tasks()
    first=ConceptGraph(targets[0][0],learned)
    unrelated=ConceptGraph(targets[0][0]+'_wrong',(learned[-1],))
    scratch=StreamingConceptComposer('graph_scratch',FEATURES,max_arity=4,
                                      min_context_support=2,min_observations=24)
    checkpoints=[]
    for n,x in enumerate(first_data,1):
        y=bool(targets[0][1](x))
        first.observe(x,y); unrelated.observe(x,y);scratch.observe(x,y)
        if n in CHECKPOINTS:
            checkpoints.append({'n':n,'correct':score(first,heldout,targets[0][1]),
                                'unrelated':score(unrelated,heldout,targets[0][1]),
                                'scratch':score(scratch,heldout,targets[0][1]),
                                'definition':first.define()})
    first_result=score(first,heldout,targets[0][1]); first_definition=first.define()
    first_snapshot=first.export_state()
    first_restore=ConceptGraph.from_state(first_snapshot)
    if first_restore.define()!=first_definition or score(first_restore,heldout,targets[0][1]) != first_result:
        raise AssertionError('RELOAD_LOST_LEARNED_CONCEPT')
    second_checkpoint=[]
    second_result=None
    if first_result['full']:
        first_frozen=FrozenDerived(first)
        # Three base sources are available: no hand-selected 'relevant' priors.
        second=ConceptGraph(targets[1][0],learned+(first_frozen,))
        wrong_second=ConceptGraph(targets[1][0]+'_wrong',learned)
        raw_second=StreamingConceptComposer('raw_second_scratch',FEATURES,max_arity=4,
                                            min_context_support=2,min_observations=24)
        for n,x in enumerate(second_data,1):
            y=bool(targets[1][1](x));second.observe(x,y);wrong_second.observe(x,y);raw_second.observe(x,y)
            if n in CHECKPOINTS:
                second_checkpoint.append({'n':n,'correct':score(second,heldout,targets[1][1]),
                                          'missing_prior':score(wrong_second,heldout,targets[1][1]),
                                          'scratch':score(raw_second,heldout,targets[1][1]),
                                          'definition':second.define()})
        second_result=score(second,heldout,targets[1][1])
        if FrozenDerived(second).predict(heldout[0])!=bool(targets[1][1](heldout[0])):
            raise AssertionError('FREEZING_SECOND_LOST_PREDICTION')
        if (first.export_state()!=first_snapshot or
                tuple(s.fingerprint for s in learned)!=source_hashes):
            raise AssertionError('OLD_LEARNED_CONCEPT_CHANGED')
    return {'seed':seed,'source_label_presentations':3*len(src_data),
            'new_target_presentations':len(first_data)+len(second_data),
            'cumulative_labels':3*len(src_data)+len(first_data)+len(second_data),
            'heldout_n_per_target':len(heldout),'first':first_result,'first_definition':first_definition,
            'second':second_result,'first_checkpoints':checkpoints,'second_checkpoints':second_checkpoint,
            'source_retained':tuple(s.fingerprint for s in learned)==source_hashes,
            'first_target_retained':first.export_state()==first_snapshot,
            'stored_raw_training_examples':0,
            'time_seconds':round(perf_counter()-t0,3)}


def main(seeds=DEV_SEEDS):
    return {'study':TAG,'seeds':list(seeds),'results':[attempt(seed) for seed in seeds],
            'status':'PUBLIC_SYNTHETIC_DEVELOPMENT_NOT_SEALED'}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--replication',action='store_true');a=p.parse_args()
    print(json.dumps(main(REPLICATION_SEEDS if a.replication else DEV_SEEDS),indent=2))
