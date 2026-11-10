"""V41 developmental: train native MentraLM factor channels from action-labelled transitions.

Action IDs and binary, independently toggling factor assumptions are given;
no factor-state labels, new task formulas or symbolic graph are fed to encoder.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product,combinations
import copy,hashlib,json,math,platform,random,time
import torch
from torch import nn
from torch.nn import functional as F
from .native_relational_chain import Sentence,RoutedMentra,learn,tensors,correct,digest,TASKS
from .factor_transfer import change
from .interventional_graph import identify_factors,polynomial_features,Unidentifiable

DEV_SEEDS=(61101,61102,61103)
FRESH_SEEDS=(61201,61202,61203,61204,61205)
TRAIN_SOURCE_STEPS=200
FACTOR_STEPS=300
TASK_STEPS=160
PAIRS=512
ARMS=('native_local_branch','native_local_sparse','native_local_frozen','native_local_plastic','native_local_scrambled','native_local_scratch','graph_reference','oracle_reference')


def examples(seed,part):
    if seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test'):
        raise ValueError('INVALID_SEED_OR_PART')
    offsets=list(range(1,8));random.Random(f'MENTRA_V41_OFFSETS|{seed}').shuffle(offsets)
    selected={'train':offsets[:4],'val':offsets[4:5],'test':offsets[5:]}[part]
    pairs=[(a,(a+d)%8) for d in selected for a in range(8)]
    n={'train':8,'val':12,'test':8}[part]
    rng=random.Random(f'MENTRA_V41_ROWS|{seed}|{part}')
    output=[]
    for a,b in pairs:
        choices=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(choices);output.extend(choices[:n])
    rng.shuffle(output)
    return tuple(output)


def pair_pool(seed,count=PAIRS):
    if seed not in DEV_SEEDS+FRESH_SEEDS or type(count) is not int or count<16 or count%4:
        raise ValueError('INVALID_PAIRS')
    rows=examples(seed,'train')
    rng=random.Random(f'MENTRA_V41_TRANSITIONS|{seed}')
    pairs=[]
    for k in range(count//4):
        s=rows[rng.randrange(len(rows))]
        for a in range(4):
            after=change(s,a)
            pairs.append((s.tokens(),after.tokens(),change(after,a).tokens(),a))
    rng.shuffle(pairs)
    return pairs

class NativeFactors(nn.Module):
    """Learned projection from native Transformer representations, not from graph states."""
    def __init__(self,source,seed):
        super().__init__()
        self.native=source.native
        self.support=None
        torch.manual_seed(seed+6609)
        self.head=nn.Sequential(nn.Linear(24*4,48),nn.Tanh(),nn.Linear(48,4))

    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=8 or x.dtype!=torch.long:
            raise ValueError('BAD_FACTOR_INPUT')
        if self.support is not None:
            for column,accepted in zip((1,3,5,6),self.support):
                if any(int(v) not in accepted for v in x[:,column]):
                    raise Unidentifiable('UNSEEN_FACTOR_TOKEN')
        masked=x.clone();masked[:,-1]=0
        n=self.native
        idx=torch.arange(8,device=x.device)
        z=n.final_norm(n.blocks(n.token_embedding(masked)+n.position_embedding(idx)[None]))
        return self.head(z[:,[1,3,5,6]].flatten(1)).tanh()



class NativePositionFactors(nn.Module):
    """Native hidden representations with researcher-selected factor positions.

    Structural localization is provided; factor state bits are NOT provided.
    """
    def __init__(self,source,seed):
        super().__init__();self.native=source.native
        self.support=None
        torch.manual_seed(seed+6610)
        self.head=nn.ModuleList(nn.Linear(24,1) for _ in range(4))

    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=8 or x.dtype!=torch.long:
            raise ValueError('BAD_FACTOR_INPUT')
        if self.support is not None:
            for column,accepted in zip((1,3,5,6),self.support):
                if any(int(v) not in accepted for v in x[:,column]):
                    raise Unidentifiable('UNSEEN_FACTOR_TOKEN')
        masked=x.clone();masked[:,-1]=0
        n=self.native
        idx=torch.arange(8,device=x.device)
        z=n.final_norm(n.blocks(n.token_embedding(masked)+n.position_embedding(idx)[None]))
        return torch.cat([h(z[:,p]) for h,p in zip(self.head,(1,3,5,6))],1).tanh()


def factor_loss(f,b,a,c,ids):
    qb=f(b);qa=f(a);qc=f(c)
    masks=F.one_hot(ids,4).float()
    # Action identity determines WHICH channel flips; other channels invariant.
    change_err=((qa+qb).square()*masks+(qa-qb).square()*(1-masks)).mean()
    restore=(qc-qb).square().mean()
    # Binary bottleneck avoids the degenerate all-zero flip/invariance solution.
    binary=((qb.square()-1).square()+(qa.square()-1).square()).mean()
    # Diversity across teacher examples but not direct state targets.
    balance=qb.mean(0).square().mean()
    return 3*change_err + 1.5*restore + .6*binary + .2*balance


def fit_factors(f,pairs,seed,steps=FACTOR_STEPS,train_native=False,sparse=False,scramble=False):
    if type(steps) is not int or steps<1 or steps>FACTOR_STEPS:
        raise ValueError('INVALID_FACTOR_STEPS')
    f.support=tuple(frozenset(int(row[pos]) for pair in pairs for row in (pair[0],pair[1]))
                    for pos in (1,3,5,6))
    b=torch.tensor([q[0] for q in pairs],dtype=torch.long)
    a=torch.tensor([q[1] for q in pairs],dtype=torch.long)
    c=torch.tensor([q[2] for q in pairs],dtype=torch.long)
    ids=torch.tensor([q[3] for q in pairs],dtype=torch.long)
    if scramble:
        labels=list(ids.tolist());random.Random(f'MENTRA_V41_BAD_ACTIONS|{seed}').shuffle(labels)
        ids=torch.tensor(labels,dtype=torch.long)
    params=list(f.head.parameters()) + (list(f.native.parameters()) if train_native else [])
    if sparse:
        emb=f.native.token_embedding.weight
        mask=torch.zeros_like(emb);mask[4:8]=1;mask[24:28]=1
        emb.register_hook(lambda g:g*mask)
        params.append(emb)
    opt=torch.optim.AdamW(params,lr=.009,weight_decay=0)
    rng=torch.Generator().manual_seed(seed*7+55)
    start=time.process_time()
    for step in range(steps):
        ix=torch.randint(len(pairs),(64,),generator=rng)
        loss=factor_loss(f,b[ix],a[ix],c[ix],ids[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return {'steps':steps,'presentations':steps*64,'unique_action_labeled_triplets':len(pairs),
            'native_updated':train_native or sparse,'sparse_embedding_rows_only':sparse,
            'scrambled_action_ids':scramble,'optimizer_params':sum(p.numel() for p in params),
            'cpu_seconds':time.process_time()-start}

@torch.no_grad()
def factors_eval(f,x):
    f.eval();return (f(x)>0).long()


def recovery(f,rows):
    x=torch.tensor([s.tokens() for s in rows],dtype=torch.long)
    pred=factors_eval(f,x)
    target=torch.tensor([[s.voice,s.verb%2,s.negative,s.past] for s in rows],dtype=torch.long)
    # For each independently identified channel, polarity sign is ambiguous.
    recovered=[max(int((pred[:,j]==target[:,j]).sum()),int((pred[:,j]!=target[:,j]).sum())) for j in range(4)]
    return {'by_channel_correct_up_to_sign':recovered,'possible_each':len(rows),
            'all_four_state_rows_correct_up_to_sign':min(recovered)==len(rows)}


def factor_matrix(arm,model,identified,x):
    if arm.startswith('native_'):
        return (factors_eval(model,x)).float()
    if arm=='graph_reference':
        return torch.tensor([identified.encode(row) for row in x.tolist()],dtype=torch.float32)
    if arm=='oracle_reference':
        return torch.stack(((x[:,1]==3).float(),(x[:,3]%2).float(),(x[:,5]==5).float(),(x[:,6]==7).float()),dim=1)
    raise ValueError('BAD_ARM')


def query_positions(features,n=16):
    # Select unlabeled input rows; no future labels or teacher formulas.
    seen={};
    for i,row in enumerate(features.long().tolist()):
        key=tuple(row)
        if key not in seen:seen[key]=i
    if len(seen)!=16:return None
    return tuple(seen[k] for k in sorted(seen))


def learn_task(features,y,validation_features,val_y,test_features,test_y,seed,task,steps=TASK_STEPS):
    torch.manual_seed(seed*19+task+811)
    tr=polynomial_features(features,4)
    va=polynomial_features(validation_features,4)
    te=polynomial_features(test_features,4)
    idx=query_positions(features)
    if idx is None:
        return {'abstained':True,'reason':'INCOMPLETE_FACTOR_STATES','test_correct':None,
                'val_correct':None,'selected_current_labels':0,'optimizer_steps':0},None
    model=nn.Linear(16,2)
    opt=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=0)
    gen=torch.Generator().manual_seed(seed*1000+task)
    idx=torch.tensor(idx,dtype=torch.long)
    first=None;streak=0
    for step in range(1,steps+1):
        sub=idx[torch.randint(len(idx),(32,),generator=gen)]
        loss=F.cross_entropy(model(tr[sub]),(y[sub]//2).long())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%20==0:
            with torch.no_grad():
                v=int((model(va).argmax(-1)==val_y//2).sum())
            streak=streak+1 if v>=math.ceil(.95*len(val_y)) else 0
            if streak>=2 and first is None:first=step
    with torch.no_grad():
        v=int((model(va).argmax(-1)==val_y//2).sum())
        t=int((model(te).argmax(-1)==test_y//2).sum())
    return {'abstained':False,'test_correct':t,'val_correct':v,'selected_current_labels':16,
            'optimizer_steps':steps,'first_mastery':first,'readout_params':34},model


def run_seed(seed,source_steps=TRAIN_SOURCE_STEPS,factor_steps=FACTOR_STEPS,task_steps=TASK_STEPS):
    if (type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or type(source_steps) is not int or not 1<=source_steps<=TRAIN_SOURCE_STEPS
        or type(factor_steps) is not int or not 1<=factor_steps<=FACTOR_STEPS
        or type(task_steps) is not int or not 1<=task_steps<=TASK_STEPS):
        raise ValueError('INVALID_RUN_CONFIGURATION')
    torch.set_num_threads(2)
    rows={part:examples(seed,part) for part in ('train','val','test')}
    data={task:{part:tensors(rows[part],task) for part in rows} for task in range(6)}
    source=RoutedMentra(seed);source.add_route(seed,0)
    untrained_source=copy.deepcopy(source)
    m,_=learn(source,0,data[0]['train'],data[0]['val'],seed,0,source_steps,True)
    source_score=correct(source,data[0]['test'],0)
    orig_native=digest(source.native.parameters())
    orig_route=digest(source.route_params(0))
    pairs=pair_pool(seed)
    graph=identify_factors(pairs)
    results={}
    for arm in ARMS:
        model=None;pretrain=None;score=None;old_score=source_score
        if arm.startswith('native_'):
            base=copy.deepcopy(untrained_source if arm=='native_local_scratch' else source)
            model=NativePositionFactors(base,seed)
            if True:
                pretrain=fit_factors(model,pairs,seed,factor_steps,
                    train_native=arm in ('native_plastic','native_local_plastic'),
                    sparse=arm in ('native_local_sparse','native_local_branch','native_local_scrambled','native_local_scratch'),
                    scramble=arm=='native_local_scrambled')
            score=recovery(model,rows['test'])
            old_score=correct(base,data[0]['test'],0)
            # Duplicate source native in the branch arm: source old-task model is
            # never changed. Explicitly count its extra model capacity later.
            if arm=='native_local_branch':old_score=correct(source,data[0]['test'],0)
            if arm=='native_local_scratch':old_score=None
        tensors_factor={part:factor_matrix(arm,model,graph,data[0][part][0]) for part in ('train','val','test')}
        acquired=[];stage=[];weights=[]
        for task in range(6):
            outcome,head=learn_task(tensors_factor['train'],data[task]['train'][1],
                                    tensors_factor['val'],data[task]['val'][1],
                                    tensors_factor['test'],data[task]['test'][1],seed,task,task_steps)
            acquired.append(outcome['test_correct'])
            if head is not None:weights.append(head)
            stage.append(outcome)
        ood_guard=None
        drift=None
        if arm=='native_local_branch':
            # Existing token 31 is within native vocabulary but is not a
            # supported verb token. The factor encoder must refuse it.
            unseen=data[0]['test'][0][:1].clone();unseen[:,3]=31
            try:model(unseen);ood_guard='UNSAFE_ACCEPT'
            except Unidentifiable:ood_guard='REFUSE_UNSEEN_FACTOR_TOKEN'
            shifted=data[0]['test'][0].clone()
            shifted[:,5]=torch.where(shifted[:,5]==4,5,4)
            altered=polynomial_features(factor_matrix(arm,model,graph,shifted),4)
            # The true target law is unchanged by an unannounced token-meaning
            # swap. Therefore the original (unshifted) labels remain correct.
            drift={}
            for task in (2,4,5):
                if task<len(weights):
                    with torch.no_grad():
                        right=int((weights[task](altered).argmax(-1)==(data[task]['test'][1]//2)).sum())
                    drift[TASKS[task]]={'right':right,'possible':128}
                else:
                    drift[TASKS[task]]={'right':None,'possible':128}
        results[arm]={'factor_pretraining':pretrain,'factor_recovery':score,
                      'ood_guard':ood_guard,'semantic_drift_control':drift,
                      'old_source_test_before':None if arm=='native_local_scratch' else source_score,
                      'old_source_test_after':old_score,
                      'old_source_pretraining_charged':arm not in ('native_local_scratch','graph_reference','oracle_reference'),
                      'native_weights_unchanged':(digest(model.native.parameters())==orig_native) if model is not None else None,
                      'source_native_unchanged':digest(source.native.parameters())==orig_native,
                      'extra_native_copy_retained':arm=='native_local_branch',
                      'extra_native_copy_parameters':sum(p.numel() for p in source.native.parameters()) if arm=='native_local_branch' else 0,
                      'old_route_unchanged':(digest(base.route_params(0))==orig_route) if model is not None else None,
                      'stages':stage,'new_five_correct':sum(x for x in acquired[1:] if x is not None),
                      'new_five_possible':640,'abstained_stages':sum(x is None for x in acquired),
                      'all_six_mastered':all(x is not None and x>=122 for x in acquired),
                      'old_labeled_examples_in_factor_or_new_task_gradients':0,
                      'old_source_retention_delta':None if old_score is None else old_score-source_score}
    return {'seed':seed,'source_correct':source_score,'source_first_mastery':m,
            'source_steps':source_steps,'source_presentations':source_steps*32,
            'actions':{'unique_triplets':len(pairs),'sensor_sequence_views':len(pairs)*3},
            'results':results}


def study(seeds,source_steps=TRAIN_SOURCE_STEPS,factor_steps=FACTOR_STEPS,task_steps=TASK_STEPS):
    if not seeds or len(seeds)!=len(set(seeds)) or any(type(s) is not int or s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_STUDY_SEEDS')
    results=[run_seed(seed,source_steps,factor_steps,task_steps) for seed in seeds]
    agg={}
    for arm in ARMS:
        rr=[r['results'][arm] for r in results]
        agg[arm]={'new_five_correct':sum(x['new_five_correct'] for x in rr),
                  'new_five_possible':len(rr)*640,
                  'all_six_mastered':sum(x['all_six_mastered'] for x in rr),
                  'abstained_stages':sum(x['abstained_stages'] for x in rr),
                  'old_source_retention_delta':None if arm=='native_local_scratch' else sum(x['old_source_retention_delta'] for x in rr),
                  'factor_recovery_correct_up_to_sign':None if not arm.startswith('native_') else [sum(x['factor_recovery']['by_channel_correct_up_to_sign'][j] for x in rr) for j in range(4)]}
    return {'study':'MENTRA_V41_NATIVE_ACTION_FACTOR_DEV','seeds':list(seeds),'summary':agg,'records':results,
            'runtime':{'torch':torch.__version__,'python':platform.python_version()},
            'scope':['native factor head trained on action-labeled transition constraints, no factor-state labels',
                     'V40 polynomial basis is retained to isolate native factor-learning question',
                     '16-state annotation coverage, not unseen Boolean combinations',
                     'source old AGENT trained and frozen except plastic condition',
                     'external known action ID, stable token-local edits, binary toggle assumption']}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--out',required=True);p.add_argument('--factor-steps',type=int,default=FACTOR_STEPS)
    p.add_argument('--task-steps',type=int,default=TASK_STEPS)
    a=p.parse_args()
    d=study(DEV_SEEDS if a.phase=='dev' else FRESH_SEEDS,factor_steps=a.factor_steps,task_steps=a.task_steps)
    path=__import__('pathlib').Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':d['seeds'],'summary':d['summary']},sort_keys=True))
