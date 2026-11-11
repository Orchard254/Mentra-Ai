"""V52: development-only corroboration cost and exhaustive single-bit audit.

The simulator supplies TWO additional fresh verifier replies for each bridge.
For corrupted-original simulations, these replies come from the uncorrupted
synthetic oracle and are charged separately; no target heldout labels are used.
"""
from __future__ import annotations
import argparse,json,platform,torch
from pathlib import Path
from collections import Counter
from mentra.discovered_binding_v51 import development_paid_pools, discover, UnsupportedGrammar
from mentra.feedback_integrity_v52 import (plan_challenges,verified_discover,UncorroboratedFeedback)
from mentra.verifier_graph_v47 import ContradictoryFeedback
from mentra.native_verifier_feedback_v46 import DEV_SEEDS, examples, state, allowed
from mentra.context_binding_v50 import encode_observation
from scripts.benchmark_v51_discovery_dev import evaluate

def _replies(plan, clean_feedback, seed, mapping):
    """Simulate fresh, separately charged teacher calls using TRAIN rows only.

    Reconstruct query endpoints from permitted observations, then request the
    underlying truth anew; never read the pre-recorded original equality bit.
    These repeat calls have identical deterministic answers and hence do not
    establish independent noisy-oracle reliability in real-world settings.
    """
    lookup={}
    for row in examples(seed,'train'):
        if not allowed(row):continue
        observed=tuple(mapping[v] for v in encode_observation(row.tokens(),seed,'train'))
        if observed in lookup and lookup[observed]!=state(row):
            raise AssertionError('SIMULATOR_AMBIGUOUS_OBSERVATION')
        lookup[observed]=state(row)
    requests=0
    replies={}
    for i in plan.bridge_indices:
        left,right,channel,_=clean_feedback[i]
        if left not in lookup or right not in lookup:
            raise AssertionError('SIMULATED_VERIFIER_USED_NONTRAIN_ENDPOINT')
        def ask():
            nonlocal requests
            requests+=1
            return int(lookup[left][channel]==lookup[right][channel])
        replies[i]=(ask(),ask())
    if requests!=plan.extra_verifier_bits_required:
        raise AssertionError('UNPAID_CONFIRMATION')
    return replies


def run_seed(seed,namespace='A'):
    if type(seed) is not int or seed not in DEV_SEEDS:raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    if namespace not in ('A','B'):raise ValueError('BAD_NAMESPACE')
    transitions,feedback,mapping=development_paid_pools(seed,action_count=256,verifier_count=64,namespace=namespace)
    plan=plan_challenges(transitions,feedback)
    fresh_replies=_replies(plan,feedback,seed,mapping)
    parser,clean_audit=verified_discover(transitions,feedback,fresh_replies)
    rows={part:examples(seed,part) for part in ('train','test')}
    score=evaluate(parser,mapping,rows,seed)
    if score['new_correct']!=640 or score['new_covered']!=640:
        raise AssertionError('CLEAN_RECORROBORATED_MODEL_NOT_MASTERED')
    checks=Counter();first={}
    for i,(left,right,channel,answer) in enumerate(feedback):
        altered=list(feedback);altered[i]=(left,right,channel,1-answer)
        try:
            altered_parser,meta=verified_discover(transitions,altered,fresh_replies)
            recovered=(i in meta['repaired_bridge_indices'])
            # Test for exact same behavior on all heldout rows (not merely
            # up-to-sign scores), and no false belief at any training row.
            for part in ('train','test'):
                for row in rows[part]:
                    token=tuple(mapping[t] for t in encode_observation(row.tokens(),seed,part))
                    if altered_parser.infer(token)!=parser.infer(token):
                        raise AssertionError('WRONG_ACCEPTED_MODEL')
            category='repaired_bridge' if recovered else 'accepted_unchanged'
        except UncorroboratedFeedback:
            category='refused_cycle_contradiction'
        checks[category]+=1
        first.setdefault(category,i)
    if checks['accepted_unchanged'] or checks['repaired_bridge']!=len(plan.bridge_indices) or checks['refused_cycle_contradiction']!=len(plan.cycle_indices):
        raise AssertionError('SINGLE_FLIP_INTEGRITY_AUDIT_FAILED')
    return {'seed':seed,'namespace':namespace,'actions_paid':len(transitions),
            'initial_verifier_bits_paid':len(feedback),
            'plan':{'bridge_indices':list(plan.bridge_indices),'cycle_indices':list(plan.cycle_indices),
                    'extra_verifier_bits_required':plan.extra_verifier_bits_required},
            'clean':{'verification':{**clean_audit,'repaired_bridge_indices':list(clean_audit['repaired_bridge_indices'])},
                     'test':score},
            'single_bit_flip_audit':{'scenarios':len(feedback),'outcomes':dict(checks),'first_example':first,
                'silently_wrong_accepted':checks['accepted_unchanged'],
                'all_corruptions_rejected_or_repaired':True}}


def study(seeds=DEV_SEEDS,namespaces=('A','B')):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in DEV_SEEDS for s in seeds):
        raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    if not namespaces or len(set(namespaces))!=len(namespaces) or any(x not in ('A','B') for x in namespaces):
        raise ValueError('BAD_NAMESPACE')
    data=[run_seed(s,n) for s in seeds for n in namespaces]
    total=Counter()
    for r in data:
        total.update(r['single_bit_flip_audit']['outcomes'])
    return {'experiment':'V52_DEV_GRAPH_BRIDGE_INDEPENDENT_CONFIRMATION','seeds':list(seeds),'namespaces':list(namespaces),
        'records':data,'summary':{'calibration_runs':len(data),'complete_chains':sum(r['clean']['test']['complete_chain'] for r in data),
           'new_correct':sum(r['clean']['test']['new_correct'] for r in data),
           'new_covered':sum(r['clean']['test']['new_covered'] for r in data),
           'new_possible':640*len(data),
           'base_verifier_bits':sum(r['initial_verifier_bits_paid'] for r in data),
           'additional_verifier_bits':sum(r['plan']['extra_verifier_bits_required'] for r in data),
           'total_verifier_bits':sum(r['clean']['verification']['total_paid_verifier_bits'] for r in data),
           'total_action_triplets':sum(r['actions_paid'] for r in data),
           'single_corruption_counterfactuals':sum(r['single_bit_flip_audit']['scenarios'] for r in data),
           'flip_outcomes':dict(total),'silent_wrong_acceptances':sum(r['single_bit_flip_audit']['silently_wrong_accepted'] for r in data)},
        'environment':{'python':platform.python_version(),'torch':torch.__version__},
        'limitations':['Symbolic ordered-key grammar and named swap actions remain researcher specified',
          'Independent verifier repeats are SIMULATED from the same deterministic teacher: not actual independent oracle reliability',
          'Assumes at most one wrong bit in a triple of independent reports for each challenged bridge',
          'No protection against colluding/correlated verifier errors or erroneous action IDs',
          'Cycle contradictions refuse entire inference rather than correcting erroneous cyclic bit',
          'Costs two further queries for each structurally unsupported bridge; zero new neural parameters not zero cost',
          'All reported single-bit flips are counterfactual injected scenarios, not extra real user query costs',
          'Historical reused development seeds only; no protected seed evaluation',
          'No pretrained neural transfer or mutable shared-weight continual learning']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(DEV_SEEDS));p.add_argument('--namespaces',nargs='+',default=['A','B']);p.add_argument('--output',required=True)
    a=p.parse_args();result=study(a.seeds,tuple(a.namespaces));dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result['summary'],sort_keys=True))
if __name__=='__main__':main()
