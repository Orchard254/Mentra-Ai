"""E131: E129 authentic same-head retention-aware supervised feedback comparison.

Runs from frozen E129 parents; earlier research weights never changed. Synthetic
oracle audit: not online unsupervised causal discovery or official Academy training.
See pre-training GitHub experiments/e131/PROTOCOL.md commit ddac82e9.
"""
from __future__ import annotations
import sys, os, copy, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = Path(os.environ.get('E131_PARENT_DIR', HERE.parent / 'parent')).resolve()
sys.path.insert(0, str(PARENT / 'e130'))
import e130_authentic as B

SEEDS = (1301, 1302, 1303)
NTRAIN, NDEV, NTEST, NRET, NMEM = 24, 12, 24, 24, 14
AUDIT_P = .30
REPLAY_RATIO = .20
EWC_LAMBDA = 20.0
LR = .0003
METHODS = ('static','full','replay','fisher','selective','logistic')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cases(seed, old, split):
    off={'train':19,'dev':43,'test':107}[split]
    n={'train':NTRAIN,'dev':NDEV,'test':NTEST}[split]
    for i,mode in enumerate(B.MODES):
        rng=np.random.default_rng(731000+seed*1000+i*971+off)
        for _ in range(n):
            world=B.CHALLENGE.challenge(rng,mode)
            x,y,counts,ps=B.candidate(world,old)
            yield x,y,counts,ps,mode


def old_cases(seed, old, split):
    off={'memory':17,'retention':223}[split]
    n=NMEM if split=='memory' else NRET
    for i,mode in enumerate(B.SEALED.MODES):
        rng=np.random.default_rng(992000+seed*1000+i*271+off)
        for _ in range(n):
            x,y,counts,ps=B.candidate(B.SEALED.world(rng,mode),old)
            yield x,y,counts,ps,mode


def stack(records):
    rs=list(records)
    assert all(x.shape==(20,38) and len(y)==20 for x,y,_,_,_ in rs)
    return {'X':np.concatenate([r[0] for r in rs]),'y':np.concatenate([r[1] for r in rs]),
            'modes':np.array([r[4] for r in rs for _ in range(20)]),
            'counts':np.concatenate([r[2] for r in rs]),
            'ps':np.concatenate([r[3] for r in rs]),
            'n_net':len(rs)}


def get_fisher(parent,mem,seed):
    """Empirical diagonal Fisher from older TRAIN memory only; no heldout labels."""
    est=B.clone_neural(parent)
    est.train();
    fisher={name:torch.zeros_like(param) for name,param in est.named_parameters()}
    rng=np.random.default_rng(seed*73+11)
    X=mem['X'];Y=mem['y']
    for _ in range(20):
        idx=rng.choice(len(Y),64,replace=False)
        x=torch.from_numpy(X[idx]);y=torch.from_numpy(Y[idx].astype(np.float32))
        out=est(x);loss=F.binary_cross_entropy_with_logits(out,y)
        est.zero_grad(set_to_none=True);loss.backward()
        for name,p in est.named_parameters():
            fisher[name].add_(p.grad.detach().square()/20)
    return fisher


def train(seed,parent,old,ck):
    torch.manual_seed(seed+131000)
    data=list(cases(seed,old,'train'))
    mem=stack(old_cases(seed,old,'memory'))
    fisher=get_fisher(parent,mem,seed)
    anchor={k:v.detach().clone() for k,v in parent.named_parameters()}
    neural={name:B.clone_neural(parent) for name in ('full','replay','fisher','selective')}
    for name,p in neural['selective'].named_parameters():p.requires_grad_(name.startswith('net.4.'))
    opts={k:torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=LR,weight_decay=.0001) for k,m in neural.items()}
    rng=np.random.default_rng(seed*991+42131)
    audit_n=0;audit_pos=0;steps=0;replay_labels=0;current_labels={k:0 for k in neural}
    inherited=float(ck['thresholds']['e129_neural']['threshold'])
    for x,y,_,_,_ in data:
        before=B.predict(parent,x)
        flagged=before>=inherited
        audit=flagged | (rng.random(len(y)) < AUDIT_P)
        if not audit.any():continue
        xa=x[audit];ya=y[audit];audit_n+=len(ya);audit_pos+=int(ya.sum());steps+=1
        for name,m in neural.items():
            opt=opts[name]
            if name=='replay':
                k=min(len(ya)-1,max(1,int(round(len(ya)*REPLAY_RATIO)))) if len(ya)>1 else 0
                keep=rng.permutation(len(ya))[:len(ya)-k]
                mem_idx=rng.integers(0,len(mem['y']),size=k)
                X=np.concatenate([xa[keep],mem['X'][mem_idx]])
                Y=np.concatenate([ya[keep],mem['y'][mem_idx]])
                replay_labels+=k;current_labels[name]+=len(keep)
            else:X,Y=xa,ya;current_labels[name]+=len(ya)
            X=torch.from_numpy(X);Y=torch.from_numpy(Y.astype(np.float32))
            m.train();logits=m(X)
            with torch.no_grad():conf=torch.sigmoid(logits)
            w=torch.where(Y>0,5.,1.+3.*conf)
            loss=(F.binary_cross_entropy_with_logits(logits,Y,reduction='none')*w).mean()
            if name=='fisher':
                penalty=sum((fisher[k]*(p-anchor[k]).square()).sum() for k,p in m.named_parameters())
                loss=loss+EWC_LAMBDA*penalty
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_((p for p in m.parameters() if p.requires_grad),2.)
            opt.step();m.eval()
    assert all(B.E129.fingerprint(m)!=B.E129.fingerprint(parent) for m in neural.values())
    return neural, {'train_networks':len(data),'audited_current_pairs':audit_n,'audited_positive_pairs':audit_pos,
                    'same_audits_for_all':True,'updates_per_arm':steps,'replay_old_labels':replay_labels,
                    'actual_current_labels':current_labels,'memory_networks':mem['n_net'],
                    'fisher_positive_parameter_mean':float(np.mean([v.mean().item() for v in fisher.values()])),
                    'trainable_params':{k:sum(p.numel() for p in m.parameters() if p.requires_grad) for k,m in neural.items()}}


def model_preds(parent,ck,other,ds):
    models={'static':parent,**other,'logistic':B.clone_logistic(ck)}
    return {name:B.predict(m,ds['X']) for name,m in models.items()}


def score(ds,probs,thresholds,old_threshold):
    out={}
    for name,p in probs.items():
        cut=thresholds[name]
        pcal=p>=cut
        pfix=p>=old_threshold if name!='logistic' else pcal
        out[name]={'dev_gate':B.metric(ds['y'],pcal,ds['modes']),
                   'fixed_parent_gate':B.metric(ds['y'],pfix,ds['modes'])}
        for mode in sorted(set(ds['modes'])):
            mask=ds['modes']==mode
            out[name].setdefault('by_mode',{})[mode]=B.metric(ds['y'][mask],pcal[mask],ds['modes'][mask])
    return out


def boot(raw,seed=7131,n=1000):
    y=raw['y'].reshape(-1,20).astype(bool)
    root=raw['static'].reshape(-1,20).astype(bool)
    def u(p):return ((y&p).sum(1)-3*((~y)&p).sum(1)+.1*(~p).sum(1))/20
    diffs={}
    for name in ('full','replay','fisher','selective','logistic'):
        p=raw[name].reshape(-1,20).astype(bool)
        diff=u(p)-u(root)
        rng=np.random.default_rng(seed+len(name))
        idx=rng.integers(0,len(diff),size=(n,len(diff)))
        lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
        diffs[name]={'mean_delta':round(float(diff.mean()),7),'ci95_conditional':[round(float(lo),7),round(float(hi),7)]}
    return diffs


def run():
    torch.set_num_threads(1)
    HERE.joinpath('results').mkdir(parents=True,exist_ok=True)
    start=time.time();manifest_n=B.verify_archive()
    allseeds=[]; pooled={split:{'y':[],'modes':[],**{name:[] for name in METHODS}} for split in ('shifted','retention')}
    for seed in SEEDS:
        parent,ck,old,h=B.load_parent(seed)
        parent_sha=h['e129_sha'];old_sha=h['e128_sha'];original=B.E129.fingerprint(parent)
        arms,audit=train(seed,parent,old,ck)
        dev=stack(cases(seed,old,'dev'))
        tes=stack(cases(seed,old,'test'))
        ret=stack(old_cases(seed,old,'retention'))
        pd=model_preds(parent,ck,arms,dev)
        thresholds={name:float(B.choose_threshold(p,dev,name)) for name,p in pd.items()}
        tr=float(ck['thresholds']['e129_neural']['threshold'])
        per_split={}
        for split,ds in [('shifted',tes),('retention',ret)]:
            ps=model_preds(parent,ck,arms,ds)
            per_split[split]=score(ds,ps,thresholds,tr)
            pooled[split]['y'].append(ds['y']);pooled[split]['modes'].append(ds['modes'])
            for name in METHODS:pooled[split][name].append(ps[name]>=thresholds[name])
        assert B.E129.fingerprint(parent)==original
        assert sha(B.ROOT/'mentra_e129'/'results'/f'seed_{seed}_calibrator.pt')==parent_sha
        assert sha(B.ROOT/'mentra_e128'/'results'/f'seed_{seed}_intervention.pt')==old_sha
        c={'seed':seed,'source':'authentic E129 seed','parent_e129_sha256':parent_sha,'parent_e128_sha256':old_sha,
           'original_fingerprint':original,'child_fingerprints':{name:B.E129.fingerprint(m) for name,m in arms.items()},
           'models':{name:m.state_dict() for name,m in arms.items()},'audits':audit,'thresholds':thresholds,
           'old_threshold':tr,'protocol_git_commit':'ddac82e91368b87834d9bb6ed29580d8920d6b53'}
        path=HERE/'results'/f'seed_{seed}_arms.pt';torch.save(c,path)
        rec={'seed':seed,'parent_sha256':parent_sha,'child_sha256':sha(path),'original_fingerprint':original,
             'audits':audit,'thresholds':thresholds,'results':per_split}
        (HERE/'results'/f'seed_{seed}.json').write_text(json.dumps(rec,indent=2))
        allseeds.append(rec)
        print('SEED',seed,'AUDITED',audit['audited_current_pairs'],'SHIFTED', {name:(per_split['shifted'][name]['dev_gate']['tp'],per_split['shifted'][name]['dev_gate']['fp']) for name in METHODS},flush=True)
    agg={}
    for split in ('shifted','retention'):
        ds=pooled[split]
        y=np.concatenate(ds['y']);modes=np.concatenate(ds['modes'])
        pr={name:np.concatenate(ds[name]) for name in METHODS}
        agg[split]={'networks':len(y)//20,'pairs':len(y),'positive_links':int(y.sum()),
                    'methods':{name:B.metric(y,pr[name],modes) for name in METHODS},
                    'false_in_null_or_leak':{name:{mo:B.metric(y[modes==mo],pr[name][modes==mo],modes[modes==mo])['fp'] for mo in ['no_copy','broadcast_contamination'] if mo in set(modes)} for name in METHODS}}
        if split=='shifted':agg[split]['bootstrap_vs_static']=boot({'y':y,**pr})
    frozen=agg['shifted']['methods']['static'];r_frozen=agg['retention']['methods']['static'];logit=agg['shifted']['methods']['logistic']
    gates={}
    for method in ('full','replay','fisher','selective'):
        h=agg['shifted']['methods'][method];r=agg['retention']['methods'][method]
        lo=agg['shifted']['bootstrap_vs_static'][method]['ci95_conditional'][0]
        gates[method]={'delta_shifted':round(h['utility']-frozen['utility'],7),
                       'delta_retention':round(r['utility']-r_frozen['utility'],7),
                       'delta_retention_fp':r['fp']-r_frozen['fp'],
                       'passed':(lo>0 and r['utility']>=r_frozen['utility']-.001 and r['fp']<=r_frozen['fp'] and h['utility']>logit['utility'] and agg['shifted']['false_in_null_or_leak'][method]['no_copy']<=agg['shifted']['false_in_null_or_leak']['static']['no_copy'])}
    results={'study':'E131 genuine E129 retention-aware feedback experiment','preregistered_commit':'ddac82e91368b87834d9bb6ed29580d8920d6b53','inherited_e129_manifest_files_checked':manifest_n,
             'config':{'seeds':SEEDS,'train_per_mode':NTRAIN,'dev_per_mode':NDEV,'test_per_mode':NTEST,'retention_per_mode':NRET,'old_memory_per_mode':NMEM,'audit_prob':AUDIT_P,'replay_ratio':REPLAY_RATIO,'fisher_lambda':EWC_LAMBDA,'lr':LR},
             'aggregate':agg,'acceptance_gates':gates,'seeds':allseeds,
             'caveats':['Research E106 surrogate, NOT official Academy F1','Earlier synthetic world families reused with fresh RNG, not blind external simulation','Oracle direct copy edge feedback supervised','DEV threshold recalibration influences retention, fixed parent threshold can be scored per seed','No hosted CI or full repository tests']}
    (HERE/'results'/'RESULTS.json').write_text(json.dumps(results,indent=2))
    print('AGGREGATE',json.dumps({'shifted':agg['shifted']['methods'],'retention':agg['retention']['methods'],'gates':gates},indent=2),flush=True)
    print('SECONDS',round(time.time()-start,1),flush=True)
    return results

if __name__=='__main__':run()