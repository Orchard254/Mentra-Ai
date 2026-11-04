"""V0.40 repeat-only and constant-control rule definitions; deterministic held-out combinations.

No imports of checkpoints and no training on import. All symbols are one ASCII byte.
The five-symbol ring/composites from V0.39 remain untouched and out of scope.
"""
from __future__ import annotations
import itertools
import json
import random
from pathlib import Path

ALPHABET='abcdefghijkl'
SPLIT_SEED_PAIRS=4110
SPLIT_SEED_TRIPLES=4111
RULES=('constant','repeat2','cycle3')
TRAIN_TOTAL_LENGTHS=range(4,25)
T1_TOTAL_LENGTHS=range(5,25)
T2_TOTAL_LENGTHS=range(48,65)


def splits():
    unordered_pairs=list(itertools.combinations(ALPHABET,2))
    unordered_triples=list(itertools.combinations(ALPHABET,3))
    ho_pairs=set(random.Random(SPLIT_SEED_PAIRS).sample(unordered_pairs,17))
    ho_triples=set(random.Random(SPLIT_SEED_TRIPLES).sample(unordered_triples,55))
    def ordered(src,n):
        return sorted(''.join(p) for group in src for p in itertools.permutations(group,n))
    result={
      'train_repeat':ordered([p for p in unordered_pairs if p not in ho_pairs],2),
      'heldout_repeat':ordered(ho_pairs,2),
      'train_cycle3':ordered([p for p in unordered_triples if p not in ho_triples],3),
      'heldout_cycle3':ordered(ho_triples,3),
      'heldout_unordered_pairs':[''.join(p) for p in sorted(ho_pairs)],
      'heldout_unordered_triples':[''.join(p) for p in sorted(ho_triples)]
    }
    validate_splits(result)
    return result


def validate_splits(s):
    assert len(ALPHABET)==12 and len(set(ALPHABET))==12 and all(ord(c)<128 for c in ALPHABET)
    assert len(s['train_repeat'])==98 and len(s['heldout_repeat'])==34
    assert len(s['train_cycle3'])==990 and len(s['heldout_cycle3'])==330
    assert len(s['heldout_unordered_pairs'])==17 and len(s['heldout_unordered_triples'])==55
    for name,n in [('repeat',2),('cycle3',3)]:
        tr=s['train_'+name];te=s['heldout_'+name]
        assert set(tr).isdisjoint(te)
        assert set(tr)|set(te)=={''.join(x) for x in itertools.permutations(ALPHABET,n)}
        assert len(set(tr))==len(tr) and len(set(te))==len(te)
        # Do not admit cyclic rotations/reverse orientations of held-out sets.
        train_sets={frozenset(x) for x in tr};test_sets={frozenset(x) for x in te}
        assert train_sets.isdisjoint(test_sets)
        assert {c for x in tr for c in x}==set(ALPHABET)
        for c in ALPHABET:
            contexts={frozenset(x) for x in tr if c in x}
            assert len(contexts)>=2,(name,c,len(contexts))
        for x in te:
            for c in x:
                assert sum(c in y for y in tr)>=2,(name,x,c)
    return True


def generate(rule:str,symbols:str,total:int)->str:
    assert total>=1 and all(c in ALPHABET for c in symbols)
    if rule=='constant':
        assert len(symbols)==1;return symbols*total
    if rule=='repeat2':
        assert len(symbols)==2 and len(set(symbols))==2
    elif rule=='cycle3':
        assert len(symbols)==3 and len(set(symbols))==3
    else: raise ValueError(rule)
    return ''.join(symbols[i%len(symbols)] for i in range(total))


def next_candidates(prefix:str)->dict[str,str]:
    if not prefix or any(c not in ALPHABET for c in prefix): return {}
    out={};n=len(prefix)
    if len(set(prefix))==1:out['constant']=prefix[-1]
    if n>=2 and prefix[0]!=prefix[1] and all(prefix[i]==prefix[i%2] for i in range(n)):
        out['repeat2']=prefix[n%2]
    if n>=3 and len(set(prefix[:3]))==3 and all(prefix[i]==prefix[i%3] for i in range(n)):
        out['cycle3']=prefix[n%3]
    return out


def audit(rule:str,prefix:str,answer:str)->dict:
    pred=next_candidates(prefix)
    period={'constant':1,'repeat2':2,'cycle3':3}[rule]
    reasons=[]
    if rule not in pred: reasons.append('incompatible')
    if len(prefix)<2*period:reasons.append('less_than_two_periods')
    if len(set(pred.values()))!=1:reasons.append('ambiguous_next_token')
    if answer not in set(pred.values()):reasons.append('answer_mismatch')
    if len(prefix)+1>64:reasons.append('context_exceeded')
    return {'decision':'KEPT' if not reasons else 'DISCARDED','reasons':reasons,'candidates':pred}


def t2_train_pair_subset(s,limit:int=24)->list[str]:
    """Deterministically choose seen ordered pairs with all 12 symbols represented."""
    eligible=s['train_repeat'];picked=[]
    for c in ALPHABET:
        options=[x for x in eligible if x[0]==c]
        assert len(options)>=2
        picked.extend(sorted(options)[:2])
    assert len(picked)==limit and len(set(picked))==limit
    assert {c for x in picked for c in x}==set(ALPHABET)
    assert not (set(picked)&set(s['heldout_repeat']))
    return picked


def print_and_save_split(path:Path):
    s=splits();s['t2_seen_repeat_pairs']=t2_train_pair_subset(s)
    s['meta']={'alphabet':ALPHABET,'pair_holdout_ordered_fraction':34/132,
               'triple_holdout_ordered_fraction':330/1320,
               'pair_split_seed':SPLIT_SEED_PAIRS,'triple_split_seed':SPLIT_SEED_TRIPLES,
               'all_heldout_symbols_present_in_at_least_2_other_training_sets':True}
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(s,indent=2)+'\n')
    print('ALPHABET',ALPHABET)
    print('HELDOUT_UNORDERED_PAIRS', ' '.join(s['heldout_unordered_pairs']))
    print('HELDOUT_UNORDERED_TRIPLES', ' '.join(s['heldout_unordered_triples']))
    print('HELDOUT_ORDERED_PAIRS', ' '.join(s['heldout_repeat']))
    print('HELDOUT_ORDERED_TRIPLES', ' '.join(s['heldout_cycle3']))
    print('COUNTS',len(s['heldout_repeat']),'/',len(s['heldout_repeat'])+len(s['train_repeat']),
          len(s['heldout_cycle3']),'/',len(s['heldout_cycle3'])+len(s['train_cycle3']))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--split-output',type=Path,required=True)
    a=p.parse_args();print_and_save_split(a.split_output)
