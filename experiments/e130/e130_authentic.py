"""E130: Genuine E129 weight plasticity with audited consequence feedback.

DO NOT accept as Academy progress. Executed against user-provided, SHA-verified
E129 archive. All previously trained models and source artifacts are read-only.
All results are synthetic, with simulated perfectly verified feedback; not self-supervision.
"""
from __future__ import annotations
import copy, hashlib, json, os, sys, time, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import binom

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'work'
sys.path[:0]=[str(ROOT/'mentra_e129'),str(ROOT/'mentra_e128')]
import e129_calibration as E129
import e129_sealed_world as SEALED
import e128_challenge_world as CHALLENGE
import e128_intervention as E128

SEEDS=(1301,1302,1303)
MODES=CHALLENGE.CONDITIONS
NTRAIN=30; NDEV=20; NTEST=30; NRET=20
AUDIT_PROB=.30
LR=.0003
POSWEIGHT=5.
PAIR_COUNT=20
BOOTSTRAPS=1000


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metric(y, pred, groups=None):
    y=np.asarray(y,bool);p=np.asarray(pred,bool);neg=~y
    tp=int(np.count_nonzero(y&p));fp=int(np.count_nonzero(neg&p));fn=int(np.count_nonzero(y&~p))
    n=len(y);abst=n-tp-fp
    assert n>0 and tp+fp+abst==n
    util=(tp-3*fp+.1*abst)/n
    out={'n_pairs':n,'true_links':int(y.sum()),'tp':tp,'fp':fp,'fn':fn,'abstained':abst,'recall':round(tp/max(int(y.sum()),1),6),'fp_rate':round(fp/max(int(neg.sum()),1),6),'utility':round(util,7)}
    if groups is not None:
        assert len(groups)==n and n%20==0
        out['exact_networks']=int(sum(np.array_equal(y[k:k+20],p[k:k+20]) for k in range(0,n,20)))
        out['any_false_networks']=int(sum(bool((~y[k:k+20]&p[k:k+20]).any()) for k in range(0,n,20)))
        out['null_networks_falsely_accused']=int(sum(bool((~y[k:k+20]&p[k:k+20]).any()) and not y[k:k+20].any() for k in range(0,n,20)))
    return out


def verify_archive():
    m=json.loads((ROOT/'E129_SHA256_MANIFEST.json').read_text())
    assert m['n_files']==len(m['files'])==581
    for path,digest in m['files'].items():
        assert sha(ROOT/path)==digest, 'Archive content digest mismatch: '+path
    return len(m['files'])


def load_parent(seed):
    m, ck = E129.load(seed)
    old, oldck = E128.load(seed)
    assert ck['fingerprint']==E129.fingerprint(m)
    assert ck['old_e128_fingerprint']==E129.fingerprint(old)
    orig=ROOT/'mentra_e129'/'results'/f'seed_{seed}_calibrator.pt'
    oldpath=ROOT/'mentra_e128'/'results'/f'seed_{seed}_intervention.pt'
    assert sha(oldpath)==ck['old_e128_sha256']
    m.eval().requires_grad_(False)
    old.eval().requires_grad_(False)
    return m,ck,old,{'e129_sha':sha(orig),'e128_sha':sha(oldpath),'e129_fingerprint':ck['fingerprint'],'e128_fingerprint':ck['old_e128_fingerprint']}


def clone_neural(parent):
    m=E129.EvidenceGate()
    m.load_state_dict(copy.deepcopy(parent.state_dict()))
    return m


def clone_logistic(ck):
    l=nn.Linear(E129.FEAT,1)
    with torch.no_grad():
        l.weight.copy_(torch.tensor(ck['logistic_coef'],dtype=torch.float32))
        l.bias.copy_(torch.tensor(ck['logistic_intercept'],dtype=torch.float32))
    return l


def predict(m, x):
    m.eval()
    with torch.no_grad():return torch.sigmoid(m(torch.from_numpy(x)).reshape(-1)).numpy()


def candidate(c,old):
    pairs,X,n,p,_=E129.extract(c,old)
    y=np.asarray([int(c.parents[b]==a) for a,b in pairs],np.int8)
    return X,y,n,p


def make_case(seed,mode,i,split,old):
    """Fixed RNG seeds; split offsets disjoint. Parent/edge labels for score only."""
    off={'train':11,'dev':37,'test':89}[split]
    rng=np.random.default_rng(430000+seed*1000+i*101+off)
    for _ in range({'train':NTRAIN,'dev':NDEV,'test':NTEST}[split]):
        yield candidate(CHALLENGE.challenge(rng,mode),old)


def make_dataset(seed,old,split):
    X=[];Y=[];C=[];P=[];M=[]
    for i,mode in enumerate(MODES):
        for x,y,n,p in make_case(seed,mode,i,split,old):
            X.append(x);Y.append(y);C.append(n);P.append(p);M.extend([mode]*20)
    return {'X':np.concatenate(X),'y':np.concatenate(Y),'counts':np.concatenate(C),'ps':np.concatenate(P),'modes':np.array(M),'n_net':len(M)//20}


def retention_dataset(seed,old):
    X=[];Y=[];C=[];P=[];M=[]
    for i,mode in enumerate(SEALED.MODES):
        rng=np.random.default_rng(920000+seed*1000+i*101)
        for _ in range(NRET):
            x,y,n,p=candidate(SEALED.world(rng,mode),old)
            X.append(x);Y.append(y);C.append(n);P.append(p);M.extend([mode]*20)
    return {'X':np.concatenate(X),'y':np.concatenate(Y),'counts':np.concatenate(C),'ps':np.concatenate(P),'modes':np.array(M),'n_net':len(M)//20}


def update_one(model,opt,x,y):
    model.train()
    logits=model(torch.from_numpy(x)).reshape(-1)
    target=torch.from_numpy(y.astype(np.float32))
    pred=torch.sigmoid(logits.detach())
    # All losses use exactly the same observed labels and consequence weights.
    w=torch.where(target>0,POSWEIGHT,1.+3.*pred)
    loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*w).mean()
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True);loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),2.0)
    opt.step()
    model.eval()
    return float(loss.detach())


def train_feedback(seed,parent,ck,old):
    rng=np.random.default_rng(seed*999+130007)
    neural=clone_neural(parent); shuffled=clone_neural(parent); linear=clone_logistic(ck)
    models=(neural,shuffled,linear)
    opts=[torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.0001) for m in models]
    thresholds=ck['thresholds']['e129_neural']['threshold']
    audits=0;audited_pos=0;audited_neg=0;assertions=0;updates=0;change=[]
    for i,mode in enumerate(MODES):
        for X,y,_,_ in make_case(seed,mode,i,'train',old):
            before=predict(neural,X)
            claimed=before>=thresholds
            audit=claimed | (rng.random(len(y))<AUDIT_PROB)
            assert len(y)==20
            assertions+=int(claimed.sum()); audits+=int(audit.sum());audited_pos+=int(y[audit].sum());audited_neg+=int((1-y[audit]).sum())
            if audit.any():
                Xa=X[audit];ya=y[audit]
                shuffled_y=ya[rng.permutation(len(ya))]  # Satisfy same batch count, shuffled edge associations.
                for m,opt,z in zip(models,opts,(ya,shuffled_y,ya)):
                    update_one(m,opt,Xa,z)
                updates+=1
    assert updates>0
    return {'neural':neural,'shuffled':shuffled,'logistic':linear}, {'audited_pairs':audits,'positive_feedback':audited_pos,'negative_feedback':audited_neg,'asserted_before_audit':assertions,'updates_per_model':updates,'train_networks':len(MODES)*NTRAIN,'train_model_fingerprints':{'neural':E129.fingerprint(neural),'shuffled':E129.fingerprint(shuffled),'logistic':E129.fingerprint(linear)},'parent_fingerprint_unchanged':E129.fingerprint(parent)==ck['fingerprint']}


def choose_threshold(scores,dev, name):
    # Same E129 study's specific development-only gate; no TEST truth used.
    normalized=dict(dev)
    normalized['modes']=np.asarray(['independent' if x=='no_copy' else 'broadcast' if x=='broadcast_contamination' else x for x in dev['modes']])
    return E129.choose_threshold(scores,normalized,name)['threshold']


def evaluate(parent,ck,models,dev,test,ret):
    thresholds={}
    frozen_logistic=clone_logistic(ck);frozen_logistic.eval().requires_grad_(False)
    actors={'static_e129':parent,'feedback_neural':models['neural'],'shuffled_feedback':models['shuffled'],'original_logistic':frozen_logistic,'feedback_logistic':models['logistic']}
    for name,m in actors.items():
        thresholds[name]=float(choose_threshold(predict(m,dev['X']),dev,name))
    t_orig=float(ck['thresholds']['e129_neural']['threshold'])
    fixed_exact=.05/(20*3)
    def single(ds):
        p={n:predict(m,ds['X']) for n,m in actors.items()}
        pred={n:array>=thresholds[n] for n,array in p.items()}
        pred['e129_fixed_threshold'] = p['static_e129']>=t_orig
        pred['feedback_fixed_threshold'] = p['feedback_neural']>=t_orig
        minp=ds['ps'].min(axis=1)
        counts=ds['counts'][np.arange(len(minp)),ds['ps'].argmin(axis=1)]
        exact=minp<fixed_exact
        pred['exact_binomial']=exact
        pred['frozen_e129_strict']=pred['e129_fixed_threshold'] & exact & (counts>=5)
        pred['feedback_strict']=pred['feedback_neural'] & exact & (counts>=5)
        result={'n_networks':ds['n_net'],'overall':{},'by_mode':{}}
        for name,yhat in pred.items():
            result['overall'][name]=metric(ds['y'],yhat,ds['modes'])
            for mode in sorted(set(ds['modes'])):
                idx=ds['modes']==mode
                result['by_mode'].setdefault(mode,{})[name]=metric(ds['y'][idx],yhat[idx],ds['modes'][idx])
        return result,pred
    results={}; raw={}
    for name,ds in [('dev',dev),('heldout_challenge',test),('retention_e129_family',ret)]:
        results[name],raw[name]=single(ds)
    return thresholds,results,raw


def paired_bootstrap(test,raw,which='feedback_neural',against='static_e129',seed=499,rep=BOOTSTRAPS):
    y=test['y'].reshape(-1,20).astype(bool)
    def utility(pred):
        p=pred.reshape(-1,20).astype(bool)
        return (y&p).sum(axis=1)-3*((~y)&p).sum(axis=1)+0.1*(~p).sum(axis=1)
    dif=(utility(raw[which])-utility(raw[against]))/20
    rng=np.random.default_rng(seed)
    b=np.mean(dif[rng.integers(0,len(dif),size=(rep,len(dif)))],axis=1)
    return {'method':which,'comparator':against,'mean_utility_difference':round(float(dif.mean()),7),'network_bootstrap_95pct':[round(float(x),7) for x in np.quantile(b,[.025,.975])],'networks':len(dif),'bootstraps':rep,'note':'conditional on saved three parent lineages, local synthetic simulator and dev-selected thresholds; not independent study'}


def run():
    torch.set_num_threads(1)
    start=time.time();n=verify_archive()
    HERE.joinpath('results').mkdir(exist_ok=True)
    results=[]; raw_all={'heldout_challenge':{},'retention_e129_family':{}}
    for seed in SEEDS:
        parent,ck,old,old_hash=load_parent(seed)
        original=copy.deepcopy(parent.state_dict())
        models,audit=train_feedback(seed,parent,ck,old)
        assert E129.fingerprint(parent)==ck['fingerprint']
        dev=make_dataset(seed,old,'dev')
        test=make_dataset(seed,old,'test')
        ret=retention_dataset(seed,old)
        thresholds,ev,raw=evaluate(parent,ck,models,dev,test,ret)
        original_file=ROOT/'mentra_e129'/'results'/f'seed_{seed}_calibrator.pt'
        old_file=ROOT/'mentra_e128'/'results'/f'seed_{seed}_intervention.pt'
        assert sha(original_file)==old_hash['e129_sha']
        assert sha(old_file)==old_hash['e128_sha']
        assert E129.fingerprint(old)==old_hash['e128_fingerprint']
        assert all(torch.equal(original[k],parent.state_dict()[k]) for k in original)
        assert audit['train_model_fingerprints']['neural']!=old_hash['e129_fingerprint']
        ckpt={'seed':seed,'experiment':'E130_REAL_E129_WEIGHT_CONTINUATION',
             'parent_checkpoint_sha256':old_hash['e129_sha'],'parent_fingerprint':old_hash['e129_fingerprint'],
             'old_e128_sha256':old_hash['e128_sha'],'old_e128_fingerprint':old_hash['e128_fingerprint'],
             'models':{k:v.state_dict() for k,v in models.items()},'model_fingerprints':audit['train_model_fingerprints'],
             'audit':audit,'dev_chosen_thresholds':thresholds,'parent_inherited_threshold':ck['thresholds']['e129_neural']['threshold'],
             'source_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.md')}
        torch.save(ckpt,HERE/'results'/f'seed_{seed}_feedback.pt')
        record={'seed':seed,'old_checkpoint_hashes':old_hash,'audit':audit,'thresholds':thresholds,'results':ev,'checkpoint_sha256':sha(HERE/'results'/f'seed_{seed}_feedback.pt')}
        (HERE/'results'/f'seed_{seed}_results.json').write_text(json.dumps(record,indent=2))
        results.append(record)
        for split in raw_all:
            raw_all[split][seed]={'gold':(test if split=='heldout_challenge' else ret)['y'].tolist(),'pred':{k:v.tolist() for k,v in raw[split].items()},'modes':(test if split=='heldout_challenge' else ret)['modes'].tolist()}
        print('SEED',seed,'audit',audit['audited_pairs'],'feedback_updates',audit['updates_per_model'],'test', {k:(v['tp'],v['fp']) for k,v in ev['heldout_challenge']['overall'].items()},flush=True)
    names=sorted(results[0]['results']['heldout_challenge']['overall'])
    aggregate={}
    for split in ['heldout_challenge','retention_e129_family']:
        ys=np.concatenate([np.asarray(raw_all[split][s]['gold'],bool) for s in SEEDS]); modes=np.concatenate([np.asarray(raw_all[split][s]['modes']) for s in SEEDS])
        pre={k:np.concatenate([np.asarray(raw_all[split][s]['pred'][k],bool) for s in SEEDS]) for k in names}
        aggregate[split]={'n_networks':int(len(ys)//20),'n_pairs':int(len(ys)),'methods':{k:metric(ys,p,modes) for k,p in pre.items()}}
        if split=='heldout_challenge':
            ds={'y':ys}
            aggregate[split]['paired_bootstrap_neural_vs_static']=paired_bootstrap(ds,pre)
            aggregate[split]['paired_bootstrap_neural_vs_logistic']=paired_bootstrap(ds,pre,against='feedback_logistic',seed=500)
            aggregate[split]['paired_bootstrap_neural_vs_shuffled']=paired_bootstrap(ds,pre,against='shuffled_feedback',seed=501)
    result={'experiment':'E130_REAL_E129_FEEDBACK','validated_parent_sha256_count':n,'seed_lineages':list(SEEDS),'config':{'train_per_mode':NTRAIN,'dev_per_mode':NDEV,'test_per_mode':NTEST,'retention_per_mode':NRET,'audit_probability':AUDIT_PROB,'lr':LR,'positive_weight':POSWEIGHT,'modes':list(MODES),'model_type':'actual E129 EvidenceGate fine-tuned only using audited direct link labels'},
            'aggregate':aggregate,'seeds':results,'limits':['Not the Academy accepted student; E106 surrogate lineage','Local model-authored generators, not independently sealed external tests','Oracle feedback gives ground truth edges, not inferred by learner','Test reports some previously tested synthetic simulator families','Retained E128 ancestors are frozen, so this is same-E129-head plasticity, not full network continual learning','Hosted Actions/full repo CI not run']}
    (HERE/'results'/'RESULTS.json').write_text(json.dumps(result,indent=2))
    print('AGGREGATE',json.dumps(aggregate,indent=2),flush=True)
    print('ELAPSED_SECONDS',round(time.time()-start,1),flush=True)
    return result

if __name__=='__main__':run()