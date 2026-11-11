"""V53 exploratory DEV: run authentic V51/V52 calibration pools, never sealed seeds.

Compares V53 detect/refuse query cost against V52 repeat/repair cost. A/B
codebooks share latent seeds, so are NOT six independent replications.
"""
from __future__ import annotations
import argparse,json,platform
from collections import Counter
from pathlib import Path
import torch
from mentra.active_cycle_v53 import plan_cycle_queries,cycle_verified_discover,CyclePlanError
from mentra.discovered_binding_v51 import development_paid_pools
from mentra.native_verifier_feedback_v46 import DEV_SEEDS,examples,allowed,state
from mentra.context_binding_v50 import encode_observation
from scripts.benchmark_v51_discovery_dev import evaluate

def request_new_answers(plan,seed,mapping):
    """Simulator-only teacher: query same TRAIN observation pool, charging each bit."""
    lookup={}
    for row in examples(seed,'train'):
        if not allowed(row):continue
        token=tuple(mapping[v] for v in encode_observation(row.tokens(),seed,'train'))
        truth=state(row)
        if token in lookup and lookup[token]!=truth:
            raise AssertionError('AMBIGUOUS_TRAIN_TOKEN')
        lookup[token]=truth
    answers=[]
    for a,b,j in plan.queries:
        if a not in lookup or b not in lookup:
            raise AssertionError('UNQUERYABLE_CHALLENGE_ENDPOINT')
        answers.append((a,b,j,int(lookup[a][j]==lookup[b][j])))
    if len(answers)!=plan.extra_verifier_bits_required:
        raise AssertionError('EXTRA_QUERY_ACCOUNTING_MISMATCH')
    return tuple(answers)

def one(seed,namespace='A'):
    if type(seed) is not int or seed not in DEV_SEEDS or namespace not in ('A','B'):
        raise ValueError('PROTECTED_OR_UNKNOWN_SEED_OR_CODEBOOK')
    t,f,mapping=development_paid_pools(seed,action_count=256,verifier_count=64,namespace=namespace)
    plan=plan_cycle_queries(t,f)
    extra=request_new_answers(plan,seed,mapping)
    parser,cost=cycle_verified_discover(t,f,extra)
    rows={p:examples(seed,p) for p in ('train','test')}
    score=evaluate(parser,mapping,rows,seed)
    if not score['complete_chain'] or score['new_correct']!=640 or score['new_covered']!=640:
        raise AssertionError('CLEAN_CYCLE_VERIFICATION_FAILED')
    flip_outcomes=Counter()
    for i,(a,b,j,e) in enumerate(f):
        wrong=list(f);wrong[i]=(a,b,j,1-e)
        try:
            cycle_verified_discover(t,wrong,extra)
        except CyclePlanError:
            flip_outcomes['refused_original_corruption']+=1
        else:
            flip_outcomes['silently_accepted_original_corruption']+=1
    for i,(a,b,j,e) in enumerate(extra):
        wrong=list(extra);wrong[i]=(a,b,j,1-e)
        try:
            cycle_verified_discover(t,f,wrong)
        except CyclePlanError:
            flip_outcomes['refused_new_query_corruption']+=1
        else:
            flip_outcomes['silently_accepted_new_query_corruption']+=1
    if flip_outcomes['silently_accepted_original_corruption'] or flip_outcomes['silently_accepted_new_query_corruption']:
        raise AssertionError('V53_SILENT_CORRUPTION_ACCEPTANCE')
    if flip_outcomes['refused_original_corruption']!=len(f) or flip_outcomes['refused_new_query_corruption']!=len(extra):
        raise AssertionError('SINGLE_CORRUPTION_AUDIT_INCOMPLETE')
    return {'seed':seed,'codebook':namespace,'actions_paid':len(t),
        'initial_verifier_bits':len(f),'extra_verifier_bits':len(extra),
        'total_verifier_bits':len(f)+len(extra),
        'v52_comparator_extra_bits':2*len(plan.bridge_indices),
        'bridge_count':len(plan.bridge_indices),'original_claim_repeats':plan.original_claim_repeats,
        'cycle_supported_original_queries':len(plan.cycle_indices),
        'clean':{'score':score,'cost':cost},'single_bit_flip_audit':dict(flip_outcomes)}

def study(seeds=DEV_SEEDS,codebooks=('A','B')):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in DEV_SEEDS for s in seeds):
        raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    if not codebooks or len(set(codebooks))!=len(codebooks) or any(c not in ('A','B') for c in codebooks):
        raise ValueError('BAD_CODEBOOKS')
    records=[one(seed,book) for seed in seeds for book in codebooks]
    sm={'runs':len(records),'complete_chains':sum(r['clean']['score']['complete_chain'] for r in records),
        'new_correct':sum(r['clean']['score']['new_correct'] for r in records),
        'new_covered':sum(r['clean']['score']['new_covered'] for r in records),
        'initial_verifier_bits':sum(r['initial_verifier_bits'] for r in records),
        'v53_extra_bits':sum(r['extra_verifier_bits'] for r in records),
        'v52_extra_bits_for_same_pools':sum(r['v52_comparator_extra_bits'] for r in records),
        'original_claim_repeats':sum(r['original_claim_repeats'] for r in records),
        'corruption_audit':dict(sum((Counter(r['single_bit_flip_audit']) for r in records),Counter()))}
    sm['total_verifier_bits']=sm['initial_verifier_bits']+sm['v53_extra_bits']
    return {'experiment':'V53_EXPLORATORY_CYCLE_COVER_DETECT_AND_REFUSE',
       'seeds':list(seeds),'codebooks':list(codebooks),'records':records,'summary':sm,
       'environment':{'python':platform.python_version(),'torch':torch.__version__},
       'limitations':['Development-only reused V46 seeds; protected seeds never used',
          'A/B codebooks are recodings, not independent seeds',
          'New bits from deterministic same-source simulator, not independent external judges',
          'Detect-and-refuse rather than V52 repair; noise increases abstention/retry costs',
          'Only one wrong verifier bit in whole calibration; not multiple/correlated errors',
          'Planned queries can repeat an original claim; repeats are reported',
          'Fixed synthetic swap grammar; no new neural learning or shared-weight retention']}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(DEV_SEEDS))
    p.add_argument('--codebooks',nargs='+',choices=['A','B'],default=['A','B'])
    p.add_argument('--output',required=True)
    a=p.parse_args()
    result=study(tuple(a.seeds),tuple(a.codebooks))
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['summary'],indent=2,sort_keys=True))

if __name__=='__main__':main()
