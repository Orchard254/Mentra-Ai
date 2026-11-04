"""ONLY frozen checkpoint T1: repeat2/cycle3 held-out symbol combinations.

Five independent deterministic sampling seeds. No weight updates. Two scoring
views: unconstrained argmax over 256 and constrained argmax over 5 symbols.
Memorizer: exact rule+unordered-symbol-set lookup; unseen key falls back to a
uniform five-symbol predictive distribution (expected accuracy 1/5). This
simple memorizer cannot rule out short n-gram rule-learning, which may generalize.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter,defaultdict
from pathlib import Path
import torch
from mentra.compositional_curriculum import load_model
from .sequence_rule_ambiguity_preflight import (ALPHABET,MIN_PREFIX_LENGTH,PERIOD,
    audit,generate,validate_t1_split)

SEEDS=(4101,4102,4103,4104,4105)
RULES=('repeat2','cycle3')
LENGTHS={'repeat2':(4,6,8,10,12,14,16,18,20),
         'cycle3':(6,9,12,15,18,21)}


def split(seed,rule):
    width={'repeat2':2,'cycle3':3}[rule]
    all_combos=list(itertools.combinations(ALPHABET,width))
    for attempt in range(500):
        rng=random.Random(seed*101 + (2 if rule=='repeat2' else 3)*1007 + attempt)
        combos=all_combos.copy();rng.shuffle(combos)
        tr,te=combos[3:],combos[:3]
        if all(sum(sym in c for c in tr)>=2 for combo in te for sym in combo):
            return tr,te,attempt
    raise RuntimeError(f'Could not find symbol-balanced split for {rule} seed {seed}')


def prepare():
    """Build only T1 test samples after publication of the pre-written protocol."""
    all_runs={}
    for seed in SEEDS:
        all_runs[str(seed)]={}
        for rule in RULES:
            train,test,attempt=split(seed,rule)
            kept=[]; discards=defaultdict(int)
            for combo in test:
                for perm in itertools.permutations(combo):
                    symbols=''.join(perm)
                    for length in LENGTHS[rule]:
                        full=generate(rule,symbols,length+1)
                        prefix,expected=full[:-1],full[-1]
                        verdict=audit(prefix,rule,expected)
                        if verdict['decision']=='KEPT':
                            kept.append({'prefix':prefix,'answer':expected,'symbol_set':''.join(combo),
                                         'length':length})
                        else:
                            for reason in verdict['reasons']:discards[reason]+=1
            all_runs[str(seed)][rule]={'train_symbol_sets':[''.join(x) for x in train],
                                       'test_symbol_sets':[''.join(x) for x in test],
                                       'split_resampling_attempt':attempt,
                                       'samples':kept,'discard_counts':dict(discards)}
        validate_t1_split(
            {r:[tuple(x) for x in all_runs[str(seed)][r]['train_symbol_sets']] for r in RULES},
            {r:[tuple(x) for x in all_runs[str(seed)][r]['test_symbol_sets']] for r in RULES})
    return all_runs


def evaluate(paths:dict[str,str],output:Path):
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(2)
    data=prepare()
    indices=torch.tensor([ord(c) for c in ALPHABET])
    # Rule+symbol-set memorizer is trained on known sets, then asked about new
    # keys. Report actual hard-prediction accuracy alongside 20% expected
    # uniform fallback; the sample estimate can fluctuate around chance.
    memorizer_scores={}
    for seed in SEEDS:
        memorizer_scores[str(seed)]={}
        for rule in RULES:
            entry=data[str(seed)][rule]
            known=defaultdict(Counter)
            for letters in entry['train_symbol_sets']:
                for perm in itertools.permutations(letters):
                    symbol_string=''.join(perm)
                    for length in LENGTHS[rule]:
                        full=generate(rule,symbol_string,length+1)
                        known[letters][full[-1]]+=1
            rng=random.Random(seed*999 + (2 if rule=='repeat2' else 3))
            fallback_count=0;hits=0
            for example in entry['samples']:
                key=example['symbol_set']
                if key in known:
                    prediction=known[key].most_common(1)[0][0]
                else:
                    prediction=rng.choice(ALPHABET)
                    fallback_count+=1
                hits+=prediction==example['answer']
            assert fallback_count==len(entry['samples'])
            memorizer_scores[str(seed)][rule]={
                'correct':int(hits),'n':len(entry['samples']),
                'hard_accuracy':hits/len(entry['samples']),
                'unseen_lookup_keys':fallback_count,
                'gate_le_20_percent':hits/len(entry['samples'])<=0.20}
    summary={}
    for label,path in paths.items():
        m=load_model(path,'cpu');m.eval()
        summary[label]={}
        for seed in SEEDS:
            summary[label][str(seed)]={}
            for rule in RULES:
                entry=data[str(seed)][rule]
                cases=entry['samples']
                totals={'unrestricted':0,'restricted':0,'valid':0,'n':len(cases)}
                lengths={}
                with torch.inference_mode():
                    for length in LENGTHS[rule]:
                        subset=[e for e in cases if e['length']==length]
                        x=torch.tensor([list(e['prefix'].encode('ascii')) for e in subset],dtype=torch.long)
                        logits,_=m(x)
                        logits=logits[:,-1,:]
                        top=logits.argmax(-1)
                        top5=indices[logits.index_select(-1,indices).argmax(-1)]
                        gold=torch.tensor([ord(e['answer']) for e in subset])
                        n=len(subset)
                        a=int((top==gold).sum());b=int((top5==gold).sum());v=int(torch.isin(top,indices).sum())
                        lengths[str(length)]={'n':n,'unrestricted_correct':a,'restricted_correct':b,'valid':v}
                        totals['unrestricted']+=a;totals['restricted']+=b;totals['valid']+=v
                summary[label][str(seed)][rule]={'totals':totals,'by_prefix_length':lengths}
                print('FROZEN',label,seed,rule,totals,flush=True)
    record={'version':'frozen-T1-5symbol-v1','seeds':list(SEEDS),'rules':list(RULES),
            'alphabet':ALPHABET,'checkpoint_sha256':{name:hashlib.sha256(Path(path).read_bytes()).hexdigest() for name,path in paths.items()},
            'checkpoint_scores':summary,'split_audit':{
                seed:{rule:{k:v for k,v in e.items() if k!='samples'}|{'kept_count':len(e['samples'])}
                      for rule,e in cells.items()} for seed,cells in data.items()},
            'memorizer':{'type':'exact keyed (rule, unordered symbol-set) lookup with uniform fallback',
                'heldout_keys_seen_in_training':0,'expected_fallback_accuracy':1/len(ALPHABET),
                'per_seed_per_rule':memorizer_scores,
                'baseline_limit':'This baseline does not represent capable n-gram models which can implement repeat/cycle rules.'},
            'chance':{'unrestricted_uniform_256':1/256,'restricted_uniform_5':1/len(ALPHABET)},
            'all_weights_frozen':True,'no_finetuning':True,'T2':'N/A','T3':'N/A',
            'test_status':'exploratory zero-shot; existing frozen model not trained on declared rule curriculum'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(record,indent=2)+'\n')
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--v03',required=True);p.add_argument('--v036a',required=True);p.add_argument('--v036b',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    evaluate({'V0.3':a.v03,'V0.36-3601':a.v036a,'V0.36-3602':a.v036b},Path(a.output))
