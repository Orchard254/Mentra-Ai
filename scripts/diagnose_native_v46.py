"""Read-only telemetry around locked V46 development training; no fresh seeds."""
from __future__ import annotations
import argparse
import json
import platform
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.preflight_native_v46_local import verify_locks
from mentra import native_lora_factors as lora
from mentra import native_verifier_feedback_v46 as v46


def pool_accounting(transitions,feedback,seed,steps):
    """Distinguish sampled records, distinct requests, and actually visited requests.

    Direction is retained in request identity; reversing a pair counts separately.
    Reconstruct only the published index RNG, never regenerate or change training.
    """
    gen=torch.Generator().manual_seed(seed*101+46)
    visited=set()
    for _ in range(steps):
        visited.update(torch.randint(len(transitions),(v46.BATCH,),generator=gen).tolist())
    return {'action_records':len(transitions),'distinct_action_requests':len(set(transitions)),
        'feedback_records':len(feedback),'distinct_feedback_requests':len(set(feedback)),
        'visited_record_indices':len(visited),
        'distinct_action_requests_visited':len({transitions[i] for i in visited}),
        'distinct_feedback_requests_visited':len({feedback[i] for i in visited}),
        'verb_feedback_cross_family_records':sum(j==1 and (a[3]-24)//2!=(b[3]-24)//2 for a,b,j,e in feedback)}


@torch.no_grad()
def telemetry(model,rows):
    z=model(torch.tensor([r.tokens() for r in rows],dtype=torch.long))
    return {'std_by_channel':z.std(0,unbiased=False).tolist(),
        'mean_abs_by_channel':z.abs().mean(0).tolist(),
        'fraction_abs_below_0_05':(z.abs()<.05).float().mean(0).tolist(),
        'distinct_sign_states':len(torch.unique(z>0,dim=0))}


def diagnose_seed(seed,source_steps=200,factor_steps=300):
    if type(seed) is not int or seed not in v46.DEV_SEEDS:
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    if type(source_steps) is not int or not 1<=source_steps<=200 or type(factor_steps) is not int or not 1<=factor_steps<=300:
        raise ValueError('INVALID_BUDGET')
    captured=[]
    original=lora.NativeAttentionLoRAFactors
    class Captured(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);captured.append(self)
    # No altered forward, initialization, random draws, optimizer, or objective.
    lora.NativeAttentionLoRAFactors=Captured
    try:
        result=v46.study_seed(seed,source_steps,factor_steps)
    finally:
        lora.NativeAttentionLoRAFactors=original
    assert len(captured)==len(v46.ARMS)
    rows={p:v46.examples(seed,p) for p in ('train','test')}
    transitions=v46.action_triplets(seed,rows['train'])
    feedback=v46.verifier_pairs(seed,rows['train'])
    audit=pool_accounting(transitions,feedback,seed,factor_steps)
    for arm,model in zip(v46.ARMS,captured):
        record=result['runs'][arm]
        record['diagnostic_telemetry']={p:telemetry(model,rs) for p,rs in rows.items()}
        # Preserve locked historical fields; these explicit supplemental fields correct interpretation.
        used=v46.scramble_feedback(feedback,seed) if arm=='source_scrambled_feedback' else feedback
        counts=pool_accounting(transitions,used,seed,factor_steps)
        counts['distinct_feedback_requests_used']=0 if arm.endswith('action_only') else counts['distinct_feedback_requests_visited']
        record['audited_pool_accounting']=counts
    result['diagnostic_pool_audit']=audit
    result['diagnostic_scope']='development only; original V46 fields preserved, supplemental cost fields authoritative for distinct/used counts'
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='artifacts/v46_native_development_diagnostic.json')
    args=parser.parse_args()
    locks=verify_locks(ROOT)
    records=[]
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    for seed in v46.DEV_SEEDS:
        record=diagnose_seed(seed);records.append(record)
        out.with_name(out.stem+f'_{seed}.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps({'seed':seed,'qualified':record['source_qualified'],
            'scores':{a:[r['new_correct'],r['new_covered']] for a,r in record['runs'].items()}}),flush=True)
    result={'scope':'native V46 development diagnostic; not fresh confirmation',
        'fresh_seed_execution':False,'locked_git_blobs':locks,'records':records,
        'environment':{'python':platform.python_version(),'torch':torch.__version__},
        'summary':{a:{'correct':sum(r['runs'][a]['new_correct'] for r in records),
                      'covered':sum(r['runs'][a]['new_covered'] for r in records),'possible':640*len(records),
                      'chains':sum(r['runs'][a]['complete_chain'] for r in records)} for a in v46.ARMS}}
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['summary'],indent=2))

if __name__=='__main__':main()
