"""V42 development: discover intervention factors with a small residual sidecar.

No factor token position supplied to the learner; action IDs *are* provided.
Affiine-GF2 rule family is intentionally engineered; this is not language understanding.
The previously trained native Transformer is kept frozen and not duplicated.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import hashlib, json, math, platform, random, time
import torch
from torch import nn
from torch.nn import functional as F
from .native_relational_chain import Sentence,RoutedMentra,learn,tensors,correct,digest,TASKS
from .factor_transfer import change
from .native_intervention_factors import factor_loss

DEV_SEEDS=(62101,62102,62103)
FRESH_SEEDS=(62201,62202,62203,62204,62205)
FACTOR_STEPS=300
SOURCE_STEPS=200
PAIRS=512
ARMS=('pretrained_sidecar','scratch_sidecar','frozen_head_only','scrambled_actions','oracle_features')


def examples(seed,part):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test'):
        raise ValueError('INVALID_SEED_OR_PART')
    ds=list(range(1,8));random.Random(f'MENTRA_V42_PAIRS|{seed}').shuffle(ds)
    offsets={'train':ds[:4],'val':ds[4:5],'test':ds[5:]}[part]
    directed=[(a,(a+d)%8) for d in offsets for a in range(8)]
    per={'train':8,'val':12,'test':8}[part]
    rng=random.Random(f'MENTRA_V42_EXAMPLES|{seed}|{part}')
    arr=[]
    for a,b in directed:
        options=[Sentence(a,b,v,voice,neg,past) for v,voice,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(options);arr.extend(options[:per])
    rng.shuffle(arr)
    return tuple(arr)


def transitions(seed,count=PAIRS):
    if type(count) is not int or count<16 or count%4:raise ValueError('INVALID_PAIR_COUNT')
    train=examples(seed,'train')
    rng=random.Random(f'MENTRA_V42_ACTION_PAIRS|{seed}')
    pairs=[]
    for _ in range(count//4):
        s=train[rng.randrange(len(train))]
        for action in range(4):
            a=change(s,action)
            pairs.append((s.tokens(),a.tokens(),change(a,action).tokens(),action))
    rng.shuffle(pairs)
    return pairs


class FactorSidecar(nn.Module):
    """One frozen shared native base plus small trainable residual token features.

    Attention over ALL seven input positions; no per-factor position supplied.
    Reusing the source.native reference does not allocate another Transformer.
    """
    def __init__(self,source,seed,residual=True):
        super().__init__()
        self.native=source.native
        for p in self.native.parameters():p.requires_grad_(False)
        torch.manual_seed(seed+4401)
        self.delta=nn.Embedding(32,24)
        nn.init.zeros_(self.delta.weight)
        self.delta.weight.requires_grad_(residual)
        self.position_logits=nn.Parameter(torch.zeros(4,7))
        self.proj=nn.Parameter(torch.empty(4,24).normal_(0,.02))
        self.bias=nn.Parameter(torch.zeros(4))
        # A tiny semantic bypass learns from token identities at any position,
        # rather than copying the full native Transformer. If the old native
        # representation has discarded a factor, the bypass can still learn it.
        self.skip_embedding=nn.Embedding(32,8)
        nn.init.normal_(self.skip_embedding.weight,0,.04)
        self.skip_position_logits=nn.Parameter(torch.zeros(4,7))
        self.skip_projection=nn.Parameter(torch.empty(4,8).normal_(0,.1))
        self.native_gain=nn.Parameter(torch.tensor(0.0))
        self.support=None

    def forward(self,x):
        if x.dtype!=torch.long or x.ndim!=2 or x.shape[1]!=8:
            raise ValueError('EXPECTED_EIGHT_TOKEN_INPUT')
        if self.support is not None and any(int(t) not in self.support for t in x.flatten()):
            raise ValueError('UNSUPPORTED_TOKEN')
        token=x.clone();token[:,-1]=0
        n=self.native
        idx=torch.arange(8,device=x.device)
        embed=n.token_embedding(token)+self.delta(token)+n.position_embedding(idx)[None]
        z=n.final_norm(n.blocks(embed))[:,:7]
        weights=self.position_logits.softmax(-1)
        pooled=torch.einsum('cp,bpd->bcd',weights,z)
        native_logits=(pooled*self.proj[None]).sum(-1)
        skip=self.skip_embedding(token[:,:7])
        skip_pooled=torch.einsum('cp,bpd->bcd',self.skip_position_logits.softmax(-1),skip)
        skip_logits=(skip_pooled*self.skip_projection[None]).sum(-1)
        return (self.native_gain*native_logits + skip_logits + self.bias).tanh()

    def new_parameter_count(self):
        return sum(p.numel() for p in
                   (self.delta.weight,self.position_logits,self.proj,self.bias,
                    self.skip_embedding.weight,self.skip_position_logits,self.skip_projection,
                    self.native_gain))


def fit_sidecar(f,pairs,seed,steps=FACTOR_STEPS,scramble=False):
    if not 1<=steps<=FACTOR_STEPS:raise ValueError('INVALID_FACTOR_STEPS')
    f.support=frozenset(int(v) for p in pairs for row in p[:3] for v in row)
    before=torch.tensor([p[0] for p in pairs],dtype=torch.long)
    after=torch.tensor([p[1] for p in pairs],dtype=torch.long)
    twice=torch.tensor([p[2] for p in pairs],dtype=torch.long)
    ids=torch.tensor([p[3] for p in pairs],dtype=torch.long)
    if scramble:
        z=list(ids.tolist());random.Random(f'MENTRA_V42_SCRAMBLE|{seed}').shuffle(z)
        ids=torch.tensor(z,dtype=torch.long)
    # Delta table is separate from native weights; old native/AGENT outputs unaffected.
    params=[p for p in (f.delta.weight,f.position_logits,f.proj,f.bias,
                          f.skip_embedding.weight,f.skip_position_logits,
                          f.skip_projection,f.native_gain) if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.01,weight_decay=0)
    rng=torch.Generator().manual_seed(seed*11+94)
    start=time.process_time()
    for step in range(steps):
        idx=torch.randint(len(pairs),(64,),generator=rng)
        loss=factor_loss(f,before[idx],after[idx],twice[idx],ids[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return {'steps':steps,'presentations':steps*64,'unique_action_id_triplets':len(pairs),
            'native_trainable_values':0,'sidecar_optimizer_values':sum(p.numel() for p in params),
            'cpu_process_seconds':time.process_time()-start,'action_ids_scrambled':scramble}


@torch.no_grad()
def predicted_factors(f,rows):
    f.eval();return (f(rows)>0).long()


def oracle_features(rows):
    return torch.stack(((rows[:,1]==3).long(),(rows[:,3]%2).long(),
                        (rows[:,5]==5).long(),(rows[:,6]==7).long()),-1)


def factor_accuracy(f,rows):
    x=torch.tensor([s.tokens() for s in rows],dtype=torch.long)
    pred=predicted_factors(f,x)
    true=oracle_features(x)
    result=[max(int((pred[:,j]==true[:,j]).sum()),int((pred[:,j]!=true[:,j]).sum())) for j in range(4)]
    return {'individual_correct_up_to_sign':result,'possible_each':len(rows),
            'joint_full_state':all(v==len(rows) for v in result)}


def row_mask(f):
    v=[1]+[int(t) for t in f]
    return sum(t<<i for i,t in enumerate(v))


def independent_rows(rows):
    """Select at most 8 distinct factor states and rank 5 augmented GF(2)."""
    by_state={}
    for i,r in enumerate(rows):by_state.setdefault(tuple(int(t) for t in r),i)
    if len(by_state)<8:return None
    chosen=[];basis={}
    def reduce_mask(v):
        for pivot in sorted(basis,reverse=True):
            if (v>>pivot)&1:v^=basis[pivot]
        return v
    for key in sorted(by_state):
        v=row_mask(key)
        w=reduce_mask(v)
        if w:
            pivot=w.bit_length()-1
            basis[pivot]=w
            chosen.append(by_state[key])
        if len(chosen)==5:break
    if len(chosen)!=5:return None
    for key in sorted(by_state):
        idx=by_state[key]
        if idx not in chosen:
            chosen.append(idx)
        if len(chosen)==8:break
    return tuple(chosen)


def fit_affine_gf2(factors,labels,indices):
    """Learn which of 32 possible affine GF(2) laws fits current teacher labels.

    No task-law coefficients are passed in. This is a symbolic learner using an
    engineered parity-family hypothesis class (NOT a neural rule learner).
    """
    if indices is None:return None
    possibilities=[]
    for coefficients in range(32):
        if all((row_mask(factors[i])&coefficients).bit_count()%2==int(labels[i]) for i in indices):
            possibilities.append(coefficients)
    return possibilities[0] if len(possibilities)==1 else None


def predict_law(factors,coefficient):
    return torch.tensor([((row_mask(r)&coefficient).bit_count()%2) for r in factors],dtype=torch.long)


def task_laws(factors,sets,seed):
    """Train from only 8 selected current-task labels; score heldout separately."""
    idx=independent_rows(factors['train'])
    outcomes=[];laws=[]
    for task in range(6):
        y=torch.tensor([s.pointer(task)//2 for s in sets['train']],dtype=torch.long)
        coeff=fit_affine_gf2(factors['train'],y,idx)
        if coeff is None:
            outcomes.append({'task':TASKS[task],'coverage':0,'right':0,'possible':len(sets['test']),
                             'selected_teacher_labels':0 if idx is None else len(idx),'coefficient':None})
            laws.append(None)
            continue
        truth=torch.tensor([s.pointer(task)//2 for s in sets['test']],dtype=torch.long)
        pred=predict_law(factors['test'],coeff)
        right=int((truth==pred).sum())
        # Strict exact-factor-state lookup comparator with the SAME 8 labels:
        # it cannot answer configurations whose target labels were withheld.
        lookup={tuple(factors['train'][i].tolist()):int(y[i]) for i in idx}
        seen=[i for i,row in enumerate(factors['test']) if tuple(row.tolist()) in lookup]
        memory_right=sum(lookup[tuple(factors['test'][i].tolist())]==int(truth[i]) for i in seen)
        outcomes.append({'task':TASKS[task],'coverage':len(truth),'right':right,'possible':len(truth),
                         'selected_teacher_labels':len(idx),'coefficient':coeff,
                         'memorizer_coverage':len(seen),'memorizer_right':memory_right,
                         'distinct_labelled_factor_states':len(lookup),
                         'distinct_heldout_unlabelled_states':len({
                             tuple(r.tolist()) for r in factors['test']
                             if tuple(r.tolist()) not in lookup})})
        laws.append(coeff)
    return outcomes,laws,idx


def infer_one_bit_drift(shifted_factors,laws,probes):
    """Re-ground using trusted task feedback: find a unique single-factor flip.

    probes=(task, feature-row, trusted pointer class). Never use any heldout
    target for calibration. On no evidence/ambiguous evidence, abstain.
    """
    candidates=[]
    for factor in range(4):
        ok=True
        for task,vec,y in probes:
            if laws[task] is None:raise ValueError('UNMASTERED_SENTINEL_TASK')
            altered=list(vec);altered[factor]^=1
            pred=(row_mask(altered)&laws[task]).bit_count()%2
            if pred!=y:ok=False;break
        if ok:candidates.append(factor)
    return candidates[0] if len(candidates)==1 else None


def study_seed(seed,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('INVALID_STUDY_SEED')
    torch.set_num_threads(2)
    rows={part:examples(seed,part) for part in ('train','val','test')}
    torchsets={i:{p:tensors(rows[p],i) for p in rows} for i in range(6)}
    source=RoutedMentra(seed);source.add_route(seed,0)
    master,_=learn(source,0,torchsets[0]['train'],torchsets[0]['val'],seed,0,source_steps,True)
    old_before=correct(source,torchsets[0]['test'],0)
    old_native=digest(source.native.parameters());old_route=digest(source.route_params(0))
    triplets=transitions(seed)
    results={}
    # Scratch initialization must not reuse a previously trained source; old source
    # costs are still charged for all comparisons where it was computed.
    scratch=RoutedMentra(seed);scratch.add_route(seed,0)
    for arm in ARMS:
        f=None;stats=None;recover=None
        if arm=='oracle_features':
            features={p:oracle_features(torchsets[0][p][0]) for p in rows}
        else:
            f=FactorSidecar(scratch if arm=='scratch_sidecar' else source,seed,residual=arm!='frozen_head_only')
            if arm=='frozen_head_only':
                # Genuine V41-style frozen-representation control: no bypass,
                # no new token delta, only a projection and position attention.
                f.native_gain.data.fill_(1.0)
                for p in (f.skip_embedding.weight,f.skip_position_logits,
                          f.skip_projection,f.native_gain):p.requires_grad_(False)
            stats=fit_sidecar(f,triplets,seed,factor_steps,scramble=arm=='scrambled_actions')
            features={p:predicted_factors(f,torchsets[0][p][0]) for p in rows}
            recover=factor_accuracy(f,rows['test'])
        stages,laws,idx=task_laws(features,rows,seed)
        # OUT-OF-FAMILY teacher-only negative: logical AND is non-affine in
        # the factor states. It must not be advertised as learned composition.
        and_truth=(features['train'][:,2]*features['train'][:,3]).long()
        and_fit=fit_affine_gf2(features['train'],and_truth,idx)
        old_after=correct(source,torchsets[0]['test'],0)
        flipped=torchsets[0]['test'][0].clone();flipped[:,5]=torch.where(flipped[:,5]==4,5,4)
        drift={}
        if arm=='pretrained_sidecar' and all(v is not None for v in laws):
            shifted=predicted_factors(f,flipped)
            # Heldout truth is used ONLY to evaluate, not for calibration.
            drift['no_new_feedback']={TASKS[t]:int((predict_law(shifted,laws[t])==torchsets[t]['test'][1]//2).sum()) for t in (2,4,5)}
            # The *only* new trusted target probes: two source role and two
            # direct negation-switch labels, disjoint from test rows.
            candidates=rows['val'][:2]
            v=torch.tensor([s.tokens() for s in candidates],dtype=torch.long)
            v[:,5]=torch.where(v[:,5]==4,5,4)
            bits=predicted_factors(f,v)
            probes=[]
            for t in (0,2):
                for j,s in enumerate(candidates):
                    probes.append((t,bits[j].tolist(),s.pointer(t)//2))
            factor=infer_one_bit_drift(bits,laws,probes)
            drift['inferred_factor_to_flip']=factor
            drift['new_trusted_probe_labels']=len(probes)
            if factor is not None:
                shifted[:,factor]=1-shifted[:,factor]
                drift['after_new_feedback']={TASKS[t]:int((predict_law(shifted,laws[t])==torchsets[t]['test'][1]//2).sum()) for t in (2,4,5)}
            else:drift['after_new_feedback']=None
            # Protect unsupported tokens as abstention, not inferred safety.
            unknown=torchsets[0]['test'][0][:1].clone();unknown[:,3]=31
            try:f(unknown);drift['unknown_guard']='UNSAFE_ACCEPT'
            except ValueError:drift['unknown_guard']='ABSTAIN_UNSEEN_TOKEN'
        results[arm]={
            'factor_fit':stats,'factor_recovery':recover,'stages':stages,
            'all_six_mastered':all(s['coverage']==128 and s['right']>=122 for s in stages),
            'new_five_correct':sum(s['right'] for s in stages[1:]),
            'new_five_covered':sum(s['coverage'] for s in stages[1:]),
            'old_source_correct_before':old_before,'old_source_correct_after':old_after,
            'old_native_unchanged':digest(source.native.parameters())==old_native,
            'old_route_unchanged':digest(source.route_params(0))==old_route,
            'extra_native_copies':0,'extra_sidecar_parameters':f.new_parameter_count() if f is not None else 0,
            'drift':drift,'train_labels_per_task':0 if idx is None else len(idx),
            'out_of_family_and_refused':and_fit is None,
            'out_of_family_and_false_accept':and_fit is not None,
            'supervised_action_triplets':0 if stats is None else stats['unique_action_id_triplets'],
            'old_labels_replayed':0,
        }
    return {'seed':seed,'old_source_correct':old_before,'old_source_steps':source_steps,
            'old_source_mastery':master,'results':results}


def study(seeds,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    records=[study_seed(s,source_steps,factor_steps) for s in seeds]
    out={}
    for arm in ARMS:
        rr=[r['results'][arm] for r in records]
        out[arm]={
            'complete_chains':sum(x['all_six_mastered'] for x in rr),
            'new_five_right':sum(x['new_five_correct'] for x in rr),
            'new_five_covered':sum(x['new_five_covered'] for x in rr),
            'old_correct_lost':sum(x['old_source_correct_before']-x['old_source_correct_after'] for x in rr),
            'factor_joint_recovery_seeds':None if arm=='oracle_features' else sum(bool(x['factor_recovery']['joint_full_state']) for x in rr)
        }
    return {'study':'MENTRA_V42_POSITION_AGNOSTIC_SIDECAR_AND_AFFINE_COMPOSITION',
            'seeds':list(seeds),'summary':out,'records':records,
            'environment':{'python':platform.python_version(),'torch':torch.__version__},
            'limitations':['Synthetic stable action IDs and binary toggle assumptions supplied',
                           'Affine-GF2 class engineered; not native neural rule learning',
                           '8 hand-selected current labels per skill, with all factor states available as unlabeled rows',
                           'Previously trained AGENT and frozen trunk retained; sidecar new params allocated',
                           'Only heldout noun-pair combinations, not unseen four-factor configurations, are evaluated',
                           'Drift repair uses four new trusted labels; silent drift stays unsafe']}

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--source-steps',type=int,default=SOURCE_STEPS)
    p.add_argument('--factor-steps',type=int,default=FACTOR_STEPS)
    a=p.parse_args()
    d=study(DEV_SEEDS if a.phase=='dev' else FRESH_SEEDS,a.source_steps,a.factor_steps)
    o=Path(a.output);o.parent.mkdir(exist_ok=True,parents=True)
    o.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'seeds':d['seeds'],'summary':d['summary']},sort_keys=True))
