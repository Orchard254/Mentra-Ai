"""Development-only V46 checkpoint and gradient-access diagnostics.

Read-only investigation of the locked V46 protocol. No reserved fresh seeds.
Teacher factor states are used ONLY for a supervised diagnostic linear probe,
not as inputs to Mentra or the V46 factor training objective.
"""
from __future__ import annotations
import argparse
import json
import platform
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CHECKPOINTS=(0,20,80,200)
PROBE_STEPS=20


def ridge_readability(train_x, train_y, test_x, test_y, heldout_mask, alpha=8.0):
    """Fit a fixed-strength ridge probe only on allowed training examples."""
    if train_x.ndim!=2 or test_x.ndim!=2 or train_x.shape[1]!=test_x.shape[1]:
        raise ValueError('INVALID_PROBE_FEATURES')
    if train_y.shape!=(len(train_x),4) or test_y.shape!=(len(test_x),4):
        raise ValueError('INVALID_PROBE_TARGETS')
    if heldout_mask.shape!=(len(test_x),) or heldout_mask.dtype!=torch.bool:
        raise ValueError('INVALID_HELDOUT_MASK')
    if alpha<=0:
        raise ValueError('INVALID_RIDGE_STRENGTH')
    mu=train_x.mean(0)
    scale=train_x.std(0,unbiased=False).clamp_min(.01)
    x=torch.cat(((train_x-mu)/scale,torch.ones((len(train_x),1))),dim=1).double()
    z=torch.cat(((test_x-mu)/scale,torch.ones((len(test_x),1))),dim=1).double()
    target=train_y.double()*2-1
    reg=torch.eye(x.shape[1],dtype=torch.double)*alpha
    reg[-1,-1]=0
    w=torch.linalg.solve(x.T@x+reg,x.T@target)
    train_pred=(x@w>0).long()
    test_pred=(z@w>0).long()
    return {'train_correct_by_factor':(train_pred==train_y).sum(0).tolist(),
            'train_total':len(train_x),
            'test_correct_by_factor':(test_pred==test_y).sum(0).tolist(),
            'test_total':len(test_x),
            'heldout_correct_by_factor':(test_pred[heldout_mask]==test_y[heldout_mask]).sum(0).tolist(),
            'heldout_total':int(heldout_mask.sum())}


@torch.no_grad()
def read_native_layers(native,rows):
    x=torch.tensor([r.tokens() for r in rows],dtype=torch.long)
    x[:,-1]=0
    native.eval()
    initial=native.token_embedding(x)+native.position_embedding(torch.arange(8))[None]
    block=native.blocks(initial)
    final=native.final_norm(block)
    return {'embedding':initial[:,:7].flatten(1).detach(),
            'block':block[:,:7].flatten(1).detach(),
            'final_norm':final[:,:7].flatten(1).detach()}


def gradient_sample(model,action,feedback,idx):
    """Measure locked V46 action + truthful equivalence gradients; no step."""
    from mentra.native_intervention_factors import factor_loss
    from mentra.native_verifier_feedback_v46 import equivalence_loss
    a,b,c,ids=action
    x,y,channel,same=feedback
    loss_action=factor_loss(model,a[idx],b[idx],c[idx],ids[idx])
    loss_feedback=equivalence_loss(model,x[idx],y[idx],channel[idx],same[idx])
    model.zero_grad(set_to_none=True)
    (loss_action+loss_feedback).backward()
    norms={name:(float(p.grad.detach().norm()) if p.grad is not None else None)
           for name,p in model.named_parameters() if p.requires_grad}
    return {'action_loss':float(loss_action.detach()),
            'feedback_loss':float(loss_feedback.detach()),
            'gradient_norms':norms}


def diagnose_seed(seed,checkpoints=CHECKPOINTS,factor_steps=PROBE_STEPS):
    from mentra.native_relational_chain import RoutedMentra,learn,correct,tensors,digest
    from mentra.native_lora_factors import NativeAttentionLoRAFactors
    from mentra import native_verifier_feedback_v46 as v46
    if type(seed) is not int or seed not in v46.DEV_SEEDS:
        raise ValueError('DEVELOPMENT_SEEDS_ONLY')
    if tuple(checkpoints)!=CHECKPOINTS:
        raise ValueError('CHECKPOINTS_LOCKED_FOR_DIAGNOSTIC')
    if type(factor_steps) is not int or not 1<=factor_steps<=PROBE_STEPS:
        raise ValueError('INVALID_DIAGNOSTIC_STEPS')
    torch.set_num_threads(2)
    rows={p:v46.examples(seed,p) for p in ('train','val','test')}
    train=tuple(row for row in rows['train'] if v46.allowed(row))
    test=rows['test']
    truth_train=torch.tensor([v46.state(r) for r in train],dtype=torch.long)
    truth_test=torch.tensor([v46.state(r) for r in test],dtype=torch.long)
    heldout=torch.tensor([not v46.allowed(r) for r in test],dtype=torch.bool)
    assert all(v46.allowed(r) for r in train)
    transitions=v46.action_triplets(seed,rows['train'])
    feedback=v46.verifier_pairs(seed,rows['train'])
    v46.validate_feedback(feedback,rows['train'])
    actions=tuple(torch.tensor([r[i] for r in transitions],dtype=torch.long) for i in range(4))
    pairs=tuple(torch.tensor([r[i] for r in feedback],dtype=torch.long) for i in range(4))
    old={p:tensors(rows[p],0) for p in ('train','val','test')}
    records=[]
    for steps in checkpoints:
        # Exact seeded replay from initialization: no optimizer reset within a checkpoint.
        source=RoutedMentra(seed)
        source.add_route(seed,0)
        if steps:
            learn(source,0,old['train'],old['val'],seed,0,steps,True)
        native_hash=digest(source.native.parameters())
        route_hash=digest(source.route_params(0))
        feat_train=read_native_layers(source.native,train)
        feat_test=read_native_layers(source.native,test)
        probes={name:ridge_readability(features,truth_train,feat_test[name],truth_test,heldout)
                for name,features in feat_train.items()}
        factor_model=NativeAttentionLoRAFactors(source,seed,rank=4)
        factor_model.support=frozenset(int(t) for r in transitions for seq in r[:3] for t in seq)
        rng=torch.Generator().manual_seed(seed*101+46)
        opt=torch.optim.AdamW([p for p in factor_model.parameters() if p.requires_grad],
                              lr=.012,weight_decay=0)
        first_idx=torch.randint(len(transitions),(v46.BATCH,),generator=rng)
        snapshots={'initial':gradient_sample(factor_model,actions,pairs,first_idx)}
        for step in range(1,factor_steps+1):
            idx=first_idx if step==1 else torch.randint(len(transitions),(v46.BATCH,),generator=rng)
            if step>1:
                gradient_sample(factor_model,actions,pairs,idx)
            opt.step()
            if step==1:
                # Down.gradient == 0 at init is expected when up is initialized to zero.
                next_idx=torch.randint(len(transitions),(v46.BATCH,),generator=rng)
                snapshots['after_one_update']=gradient_sample(factor_model,actions,pairs,next_idx)
                # The observation does not consume an optimizer batch or advance training RNG.
                rng=torch.Generator().manual_seed(seed*101+46)
                torch.randint(len(transitions),(v46.BATCH,),generator=rng)
        with torch.no_grad():
            output=factor_model(torch.tensor([r.tokens() for r in test],dtype=torch.long))
        records.append({'source_steps':steps,
                        'old_validation_correct':correct(source,old['val'],0),
                        'old_test_correct':correct(source,old['test'],0),
                        'native_source_sha256':native_hash,
                        'old_route_sha256':route_hash,
                        'native_layers_supervised_readability':probes,
                        'factor_gradient':snapshots,
                        'factor_test_std_by_channel':output.std(0,unbiased=False).tolist(),
                        'factor_probe_steps':factor_steps,
                        'old_native_unchanged':digest(source.native.parameters())==native_hash,
                        'old_route_unchanged':digest(source.route_params(0))==route_hash})
    return {'seed':seed,'scope':'development diagnostics only',
            'fresh_seed_execution':False,
            'heldout_factor_states_excluded_from_probe_fit':True,
            'probe_train_size':len(train),'probe_test_size':len(test),
            'checkpoint_records':records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='artifacts/v46_native_checkpoint_gradient_dev.json')
    p.add_argument('--factor-steps',type=int,default=PROBE_STEPS)
    args=p.parse_args()
    from scripts.preflight_native_v46_local import verify_locks
    locks=verify_locks(ROOT)
    from mentra.native_verifier_feedback_v46 import DEV_SEEDS
    records=[diagnose_seed(seed,factor_steps=args.factor_steps) for seed in DEV_SEEDS]
    report={'study':'V46_SOURCE_CHECKPOINT_GRADIENT_ACCESS_DIAGNOSTIC',
            'fresh_seed_execution':False,'locked_git_blobs':locks,'records':records,
            'environment':{'python':platform.python_version(),'torch':torch.__version__}}
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'development_seeds':[r['seed'] for r in records],
                      'checkpoints':list(CHECKPOINTS),'fresh_seed_execution':False}))


if __name__=='__main__':
    main()
