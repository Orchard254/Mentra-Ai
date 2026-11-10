"""V33 bounded native compositional-language study runner.

Development seeds are not confirmation. Fresh seeds are a separate locked
five-seed prospective phase after code/prereg hashes are verified remotely.
Each run writes full stage evidence; no label budgets omitted or model retries
counted as independent seeds.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import time
import torch
from . import compositional_language as g
from . import role_pointer as p

ARMS=('routed_naive','routed_ewc','routed_frozen','routed_independent',
      'adapter_shared','adapter_frozen')
ROUTED_STRENGTH=10.0
STEPS=240

def run(seeds):
    if (type(seeds) not in (tuple,list) or not seeds or len(set(seeds))!=len(seeds) or
            any(seed not in g.DEV_SEEDS+g.FRESH_SEEDS for seed in seeds)):
        raise ValueError('UNREGISTERED_SEEDS')
    evidence=[]
    start=time.process_time()
    for seed in seeds:
        tr=g.generate_examples(seed,'train',g.TRAIN_SENTENCES)
        val=g.generate_examples(seed,'val',g.VAL_SENTENCES)
        test=g.generate_examples(seed,'test',g.TEST_SENTENCES)
        part=g.split(seed)
        for arm in ARMS:
            if arm.startswith('adapter'):
                row=p.train_adapter(seed,arm,tr,val,test,steps=STEPS)
            else:
                row=p.train_routed(seed,arm,tr,val,test,steps=STEPS,strength=ROUTED_STRENGTH)
            row['pair_partition_digests']={k:part[k+'_pair_digest'] for k in ('train','val','test')}
            row['train_unique_sentences']=len(tr)
            row['validation_unique_sentences']=len(val)
            row['heldout_unique_sentences']=len(test)
            row['source_code_scope']='native PyTorch MentraLM transformer from mentra/model.py'
            evidence.append(row)
    totals={}
    for arm in ARMS:
        subset=[r for r in evidence if r['arm']==arm]
        totals[arm]={
            'acquisition_correct':sum(r['acquisition_correct'] for r in subset),
            'final_correct':sum(r['final_correct'] for r in subset),
            'net_forgetting':sum(r['acquisition_correct']-r['final_correct'] for r in subset),
            'possible':sum(r['final_possible'] for r in subset),
            'by_seed_final':[r['final_correct'] for r in subset],
            'by_seed_acquired':[r['acquisition_correct'] for r in subset],
            'optimizer_steps':sum(r.get('steps_total',r.get('total_steps')) for r in subset),
            'label_presentations':sum(r.get('label_presentations_total',r.get('total_label_presentations')) for r in subset),
            'instantiated_params_per_seed':subset[0].get('total_allocated_params',subset[0].get('total_instantiated_params',subset[0].get('total_model_parameter_slots'))),
            'importance_memory_floats_per_seed':subset[0].get('stored_importance_floats',subset[0].get('consolidation_floats',0)),
            'mastery_step_by_seed':[[s['first_mastery_step'] for s in r['stages']] for r in subset]}
    return {'study':'MENTRA_V33_NATIVE_COMPOSITIONAL_LANGUAGE',
            'seeds':list(seeds),'arms':list(ARMS),
            'skills':list(g.SKILLS),'native_arch':str(g.CFG),
            'train_samples_per_skill':g.TRAIN_SENTENCES,
            'validation_samples_per_skill':g.VAL_SENTENCES,
            'heldout_samples_per_skill':g.TEST_SENTENCES,
            'train_pairs':32,'validation_pairs':8,'heldout_pairs':16,
            'optimizer_steps_per_skill':STEPS,'batch_size':g.BATCH,
            'routed_ewc_strength':ROUTED_STRENGTH,
            'predeclared_fresh_seeds':list(g.FRESH_SEEDS),
            'per_trial_results':evidence,'summary':totals,
            'total_cpu_process_seconds':time.process_time()-start,
            'runtime':{'torch':torch.__version__,'python':platform.python_version(),
                       'cpu_threads':torch.get_num_threads()},
            'limitations':[
                'Tiny fully synthetic grammar, not natural language or production text understanding.',
                'Explicit skill routes and hard-wired copy from one of five input positions.',
                'All individual noun and verb symbols have been seen in train; only ordered noun pairs held out.',
                'Teacher labels can be generated from provided grammar, not discovered independently.',
                'Frozen adapters gain retention by not modifying shared Transformer after skill one.',
                'All arms paid a fixed equal optimizer-step budget; mastery timing is observational only.',
                'Prior labels are used for evaluation only after each stage; not replayed in later optimization.',
                'Small independent trained-model seed count; within-seed skill results are correlated.',
                'Full GitHub repo CI is not run in reconstructed local source directory.',
            ]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('development','fresh'),required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--seed',type=int,default=None)
    args=parser.parse_args()
    allowed=g.DEV_SEEDS if args.phase=='development' else g.FRESH_SEEDS
    if args.seed is not None and args.seed not in allowed:
        parser.error('SEED_NOT_REGISTERED_FOR_PHASE')
    if args.phase=='fresh':
        # Local sentinel is NOT evidence of a remote preregistration.
        # Research operator independently verifies remote GitHub commit and
        # exact source blob hashes before using the reserved seeds.
        prereg=Path('docs/research/NATIVE_COMPOSITIONAL_LANGUAGE_V33_PREREG_2026-11-10.md')
        if not prereg.is_file():raise RuntimeError('MISSING_LOCAL_FRESH_PREREG')
    seeds=[args.seed] if args.seed is not None else list(allowed)
    data=run(seeds)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(json.dumps({'seeds':data['seeds'],'summary':data['summary']},sort_keys=True),flush=True)

if __name__=='__main__':main()
