"""V51 DEV ONLY: deliberately corrupt each received verifier bit exactly once.

An undetected but currently harmless corrupted bridge is still UNDETECTED.
This negative control must not be described as universal noise robustness.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from collections import Counter
from mentra import native_verifier_feedback_v46 as v46
from mentra.context_binding_v50 import encode_observation
from mentra.discovered_binding_v51 import discover, development_paid_pools, UnsupportedGrammar,ContradictoryFeedback


def study(seeds=v46.DEV_SEEDS):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in v46.DEV_SEEDS for s in seeds):
        raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
    records=[]
    for seed in seeds:
        actions,feedback,mapping=development_paid_pools(seed,action_count=256,verifier_count=64)
        test=v46.examples(seed,'test')
        encoded=[tuple(mapping[v] for v in encode_observation(row.tokens(),seed,'test')) for row in test]
        truth=[(row.voice,row.verb%2,row.negative,row.past) for row in test]
        counter=Counter()
        first_example={}
        for i,(a,b,j,equal) in enumerate(feedback):
            perturbed=list(feedback);perturbed[i]=(a,b,j,1-equal)
            try:
                parsed=discover(actions,perturbed,require_full_budget=False)
                predicted=[parsed.infer(row) for row in encoded]
                recovered=[max(sum(x[k]==y[k] for x,y in zip(predicted,truth)),
                               sum(x[k]!=y[k] for x,y in zip(predicted,truth))) for k in range(4)]
                category='undetected_but_recovery_unchanged' if min(recovered)==128 else 'undetected_and_recovery_wrong'
            except (UnsupportedGrammar,ContradictoryFeedback) as exc:
                category='refused_after_corruption'
            counter[category]+=1
            first_example.setdefault(category,{'flipped_query_index':i,'semantic_factor':j})
        records.append({'seed':seed,'paid_verifier_bits':64,'one_bit_flips_tested':64,
                        'counts':dict(counter),'first_example':first_example})
    return {'experiment':'V51_DEV_ONE_VERIFIER_BIT_FLIP_AUDIT',
            'records':records,'aggregate':dict(sum((Counter(r['counts']) for r in records),Counter())),
            'limitation':'Single corrupted feedback answers may be accepted without detection even when current heldout recovery is unchanged; not evidence of robust inference under adversarial noise.'}


def main():
    a=argparse.ArgumentParser();a.add_argument('--output',required=True)
    args=a.parse_args();r=study()
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print(json.dumps(r['aggregate'],sort_keys=True))
if __name__=='__main__':main()
