"""Development-only exact parameter-matched first-skill ablation on exposed seeds."""
import argparse, json, platform, torch
from pathlib import Path
from scripts.benchmark_continual_transfer_dev import dataset,source_lm
from mentra.continual import ContinualMentra,train_current

ALLOWED=(722,723)
def run(seed):
 if type(seed) is not int or seed not in ALLOWED:raise ValueError('REGISTERED_DEV_SEED_ONLY')
 groups=dataset(seed)
 base,src=source_lm(groups['train'],seed,source_steps=500)
 torch.manual_seed(seed*23)
 # Plain rank24 = causal attention rank8 + plain rank8, exactly 14,336 weights
 model=ContinualMentra(base,rank=24,readout_rank=32,attention_rank=0,reuse=True)
 model.add_skill('actor')
 count=sum(p.numel() for p in model.current_parameters('actor'))
 if count!=14336:raise AssertionError(f'NOT_PARAM_MATCHED: {count}')
 stats=train_current(model,'actor',tuple(r['actor'] for r in groups['train']),
        tuple(r['actor'] for r in groups['val']),steps=700,batch_size=16,lr=.015,
        eval_every=50,seed=seed*19,mastery_threshold=.9)
 print('CONTROL',seed,'qualified',stats['qualified'],'updates',stats['optimizer_steps'],
       'val',stats['val_free_generation']['right'],'/',stats['val_free_generation']['total'],flush=True)
 return {'seed':seed,'source':src,'control_parameters':count,'control':stats}
def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(ALLOWED));p.add_argument('--output',required=True);a=p.parse_args()
 if not a.seeds or len(set(a.seeds))!=len(a.seeds) or any(s not in ALLOWED for s in a.seeds):raise ValueError('PROTECTED_OR_UNKNOWN_SEED')
 torch.set_num_threads(2)
 results={'status':'EXPOSED_DEV_ONLY','experiment':'native-actor-param-matched-attention-vs-plain',
 'parameters_per_skill':14336,'source_steps':500,'max_actor_steps':700,'batch_size':16,
 'seed_records':[run(s) for s in a.seeds],
 'limits':['Val repeatedly inspected; not independent replication','No protected seeds','Same train-only source data and actor labels','Cannot establish learning transfer from first-skill result']}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
