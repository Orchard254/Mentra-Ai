"""Development-only V36: passive correlation and off-grammar stress controls.

Usage from repository root:
 PYTHONPATH=. python scripts/benchmark_causal_world_v36.py --output /tmp/v36_controls.json
This script refuses all V36 protected seeds; keep them sealed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from mentra.causal_world_v36 import (DEV_SEEDS,N_ROOTS,N_NODES,
    run_passive_observation,out_of_family_probe)

OUTSIDE_GRAMMAR={'parity3':0x96,'majority3':0xe8,'and3':0x80,'nand3':0x7f}


def run_controls(seeds=DEV_SEEDS):
    if not seeds or len(seeds)!=len(set(seeds)) or any(seed not in DEV_SEEDS for seed in seeds):
        raise ValueError('PROTECTED_OR_DUPLICATE_DEVELOPMENT_SEEDS')
    passive=[run_passive_observation(seed,episodes=24) for seed in seeds]
    out=[]
    for name,mask in OUTSIDE_GRAMMAR.items():
        for node in range(N_ROOTS,N_NODES):
            for seed in seeds:
                baseline=out_of_family_probe(seed,node,mask,'reuse_active')
                verifier=out_of_family_probe(seed,node,mask,'reuse_falsify')
                out.append({'seed':seed,'out_of_class_name':name,'node':node,
                            'active_verdict':baseline['verdict'],
                            'falsify_verdict':verifier['verdict'],
                            'active_queries':baseline['teacher_query_count'],
                            'falsify_queries':verifier['teacher_query_count'],
                            'falsify_heldout_correct':verifier['heldout_correct'],
                            'falsify_heldout_total':verifier['heldout_total']})
    rejection={name:{str(node):{
            'ordinary_rejected':sum(r['active_verdict']=='out_of_family' for r in out
                                     if r['out_of_class_name']==name and r['node']==node),
            'falsifier_rejected':sum(r['falsify_verdict']=='out_of_family' for r in out
                                     if r['out_of_class_name']==name and r['node']==node),
            'trials':len(seeds)} for node in range(N_ROOTS,N_NODES)} for name in OUTSIDE_GRAMMAR}
    passive_summary={'intervention_correct':sum(r['intervention_correct'] for r in passive),
                     'intervention_total':sum(r['intervention_total'] for r in passive),
                     'exact_nodes':sum(r['exact_nodes'] for r in passive),
                     'teacher_observation_episodes':sum(r['total_teacher_queries'] for r in passive),
                     'all_node_values_seen':sum(stage['all_variable_values_observed']
                                                for r in passive for stage in r['stages'])}
    return {'phase':'development_only','seeds':list(seeds),
            'passive':passive,'passive_summary':passive_summary,
            'out_of_family':out,'out_of_family_summary':rejection,
            'note':'Falsifier probes are current-world queries, costed separately; not a sound out-of-grammar rejection guarantee.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    args=p.parse_args()
    result=run_controls()
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({'passive_summary':result['passive_summary'],
                      'out_of_family_summary':result['out_of_family_summary']},sort_keys=True))

if __name__=='__main__':main()
