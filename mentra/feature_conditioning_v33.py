"""V33 development only: representation conditioning under global heldout.

Direct raw bits are supplied; output is a bounded feature-conditioning
ablation, not autonomous rule discovery or native-Transformer adaptation.
All normalization statistics fit on UNLABELED nonheldout 48-state pool.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch
from . import decision_consolidation_v32 as d
from .neural_concept_bridge import MentraLM,CFG,feature_bank

DEV_SEEDS=d.EXTENSION_DEV_SEEDS
ARMS=('pretrained','raw_only','random_native','hidden_zscore','hidden_whiten','hidden_pca8',
      'hidden_scale_0_3','source_token_boost','concept_only')

def transform(b:torch.Tensor,seed:int,arm:str):
    if seed not in DEV_SEEDS or arm not in ARMS or tuple(b.shape)!=(64,31):
        raise ValueError('INVALID_V33_SEED_ARM_OR_FEATURES')
    pool=d.partitions(seed)['source_non_test_pool']
    train=torch.tensor(pool,dtype=torch.long)
    mean=b[train,:24].mean(0)
    x=b.clone()
    if arm=='pretrained':return x
    if arm=='raw_only':
        x[:,:24]=0.;x[:,24]=.5
    elif arm=='concept_only':
        x[:,:24]=0.
    elif arm=='hidden_zscore':
        std=b[train,:24].std(dim=0).clamp_min(.05)
        x[:,:24]=(b[:,:24]-mean)/std
    elif arm=='hidden_whiten':
        dev=b[train,:24]-mean
        cov=dev.T@dev/(len(train)-1)
        eig,vec=torch.linalg.eigh(cov)
        transform=(vec*(eig.clamp_min(.08).rsqrt())[None,:])@vec.T
        x[:,:24]=(b[:,:24]-mean)@transform
    elif arm=='hidden_pca8':
        dev=b[train,:24]-mean
        _,_,v=torch.linalg.svd(dev,full_matrices=False)
        basis=v[:8].T
        x[:,:24]=((b[:,:24]-mean)@basis)@basis.T
    elif arm=='hidden_scale_0_3':
        x[:,:24]=b[:,:24]*.3
    elif arm=='source_token_boost':
        x[:,24]=(b[:,24]-.5)*3.
    elif arm=='random_native':
        torch.manual_seed(seed)
        source=MentraLM(CFG)
        x=feature_bank(source,expose_concept=True)
    assert tuple(x.shape)==(64,31)
    assert torch.isfinite(x).all()
    return x.detach()


def run_dev(seeds=DEV_SEEDS,arms=ARMS,budgets=(16,)):
    if not seeds or len(set(seeds))!=len(seeds) or any(seed not in DEV_SEEDS for seed in seeds):
        raise ValueError('V33_DEV_SEEDS_ONLY')
    records=[];src=[]
    for seed in seeds:
        bank,meta=d.source_bank(seed)
        src.append({'seed':seed,**meta})
        for budget in budgets:
            for arm in arms:
                b=transform(bank,seed,arm)
                r=d.run_arm(seed,'logit_ewc',b,budget)
                r['feature_arm']=arm
                records.append(r)
    summary={str(b):{arm:{'final':sum(r['final'] for r in records if r['feature_arm']==arm and r['target_train_count']==b),
                      'acquired':sum(r['acquired'] for r in records if r['feature_arm']==arm and r['target_train_count']==b),
                      'net_forgetting':sum(r['net_forgetting'] for r in records if r['feature_arm']==arm and r['target_train_count']==b),
                      'max_cell_loss':max(r['max_cell_forgetting'] for r in records if r['feature_arm']==arm and r['target_train_count']==b),
                      'cpu_seconds':sum(r['total_training_cpu_seconds'] for r in records if r['feature_arm']==arm and r['target_train_count']==b)} for arm in arms} for b in budgets}
    return {'study':'MENTRA_V33_INPUT_CONDITIONING_DEV','status':'development_only','seeds':list(seeds),
            'arms':list(arms),'budgets':list(budgets),'source':src,'records':records,'summary':summary,
            'feature_conditioning_fit_only_on_nonheldout_input_states':True,
            'limitations':['Teacher-specified task families and source OR','Native Transformer frozen','Unlabeled pool available','Development not sealed']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='*',type=int,default=list(DEV_SEEDS));p.add_argument('--budgets',nargs='*',type=int,default=[16]);args=p.parse_args()
    result=run_dev(tuple(args.seeds),budgets=tuple(args.budgets))
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(result['summary'],sort_keys=True),flush=True)
