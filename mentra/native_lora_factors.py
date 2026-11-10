"""V44 developmental CPU experiment: factor learning through native attention LoRA.

No new token embedding lookup, per-token residual, factor-position hints or
fixed teacher factor bits in optimizer. Source native weights are frozen.
A small trainable low-rank delta modifies the QKV *only for factor queries*;
old source-task inference stays on the unchanged native path. Therefore old
retention by structural routing is not proof of shared-plasticity learning.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import hashlib,json,math,platform,random,time
import torch
from torch import nn
from torch.nn import functional as F
from .native_relational_chain import Sentence,RoutedMentra,learn,correct,tensors,digest,TASKS
from .native_intervention_factors import factor_loss
from .native_factor_sidecar import predicted_factors, factor_accuracy, task_laws

DEV_SEEDS=(63301,63302,63303)
FRESH_SEEDS=(63401,63402,63403,63404,63405)
ARMS=('pretrained_lora','pretrained_head_only','scratch_lora','scrambled_lora')
SOURCE_STEPS=200
FACTOR_STEPS=300
INTERVENTIONS=512
BATCH=64
RANK=4


def examples(seed,part):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test'):
        raise ValueError('INVALID_SPLIT')
    offs=list(range(1,8));random.Random(f'V44_PAIRS|{seed}').shuffle(offs)
    chosen={'train':offs[:4],'val':offs[4:5],'test':offs[5:]}[part]
    directed=[(a,(a+d)%8) for d in chosen for a in range(8)]
    count={'train':8,'val':12,'test':8}[part]
    rng=random.Random(f'V44_ROWS|{seed}|{part}')
    out=[]
    for a,b in directed:
        options=[Sentence(a,b,v,vo,neg,past) for v,vo,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(options);out.extend(options[:count])
    rng.shuffle(out)
    return tuple(out)


def toggle_involution(s,action):
    """Four independent binary toggles; unlike V40 verb+1, action1 restores in two applications."""
    if action==0:return Sentence(s.agent,s.patient,s.verb,1-s.voice,s.negative,s.past)
    if action==1:return Sentence(s.agent,s.patient,s.verb^1,s.voice,s.negative,s.past)
    if action==2:return Sentence(s.agent,s.patient,s.verb,s.voice,1-s.negative,s.past)
    if action==3:return Sentence(s.agent,s.patient,s.verb,s.voice,s.negative,1-s.past)
    raise ValueError('UNKNOWN_ACTION')

def triplets(seed,train_rows,count=INTERVENTIONS):
    if count%4 or count<16:raise ValueError('INVALID_INTERVENTION_COUNT')
    rng=random.Random(f'V44_INTERVENTIONS|{seed}')
    out=[]
    for _ in range(count//4):
        s=train_rows[rng.randrange(len(train_rows))]
        for action in range(4):
            changed=toggle_involution(s,action)
            restored=toggle_involution(changed,action)
            if restored!=s:raise AssertionError('NON_INVOLUTIVE_INTERVENTION')
            out.append((s.tokens(),changed.tokens(),restored.tokens(),action))
    rng.shuffle(out)
    return tuple(out)

class NativeAttentionLoRAFactors(nn.Module):
    """Position-free factor readout via native hidden states; QKV rank<=4 delta.

    The original native model is shared by reference but left untouched.
    Its source task always calls original unadapted forward. No direct path
    from integer token IDs to factor prediction exists beyond frozen embeddings.
    """
    def __init__(self,source,seed,rank=RANK):
        super().__init__()
        if rank not in (0,1,2,4,8):raise ValueError('UNSUPPORTED_RANK')
        self.native=source.native
        for p in self.native.parameters():p.requires_grad_(False)
        self.rank=rank
        torch.manual_seed(seed+4909)
        d=self.native.cfg.d_model
        # Initialize the head identically across all rank arms (fair control).
        self.position_logits=nn.Parameter(torch.zeros(4,7))
        self.factor_queries=nn.Parameter(torch.randn(4,d)*.03)
        self.factor_bias=nn.Parameter(torch.zeros(4))
        if rank:
            torch.manual_seed(seed+4910)
            self.down=nn.Parameter(torch.randn(rank,d)*.02)
            self.up=nn.Parameter(torch.zeros(3*d,rank))
        else:
            self.register_parameter('down',None);self.register_parameter('up',None)
        self.support=None

    def forward(self,tokens):
        if tokens.ndim!=2 or tokens.shape[1]!=8 or tokens.dtype!=torch.long:
            raise ValueError('INVALID_EIGHT_TOKEN_INPUT')
        if self.support is not None and any(int(k) not in self.support for k in tokens.flatten()):
            raise ValueError('UNSUPPORTED_TOKEN')
        x=tokens.clone();x[:,-1]=0
        n=self.native;block=n.blocks[0]
        pos=torch.arange(8,device=x.device)
        z=n.token_embedding(x)+n.position_embedding(pos)[None]
        # Exact 1-block native architecture with only QKV matrix adapted.
        att=block.attn
        weight=att.qkv.weight
        if self.rank:weight=weight+(self.up@self.down)/self.rank
        q,k,v=F.linear(block.ln1(z),weight,att.qkv.bias).chunk(3,-1)
        b,s,d=q.shape;nh=att.n_heads;hd=att.head_dim
        q,k,v=(v0.view(b,s,nh,hd).transpose(1,2) for v0 in (q,k,v))
        attended=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0)
        attended=attended.transpose(1,2).contiguous().view(b,s,d)
        z=z+block.dropout(att.output(attended))
        z=z+block.dropout(block.mlp(block.ln2(z)))
        z=n.final_norm(z)[:,:7]
        pool=torch.einsum('cp,bpd->bcd',self.position_logits.softmax(-1),z)
        return (pool*self.factor_queries[None]).sum(-1).add(self.factor_bias).tanh()

    def trainable_values(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def fit_factor(model,items,seed,steps=FACTOR_STEPS,scramble=False):
    if type(steps) is not int or not 1<=steps<=FACTOR_STEPS:raise ValueError('INVALID_STEPS')
    model.support=frozenset(int(tok) for a,b,c,_ in items for row in (a,b,c) for tok in row)
    before=torch.tensor([row[0] for row in items],dtype=torch.long)
    after=torch.tensor([row[1] for row in items],dtype=torch.long)
    twice=torch.tensor([row[2] for row in items],dtype=torch.long)
    actions=[row[3] for row in items]
    if scramble:random.Random(f'V44_WRONG_ACTION|{seed}').shuffle(actions)
    action=torch.tensor(actions,dtype=torch.long)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.012,weight_decay=0)
    generator=torch.Generator().manual_seed(seed*19+44)
    t=time.process_time()
    for step in range(steps):
        idx=torch.randint(len(items),(BATCH,),generator=generator)
        loss=factor_loss(model,before[idx],after[idx],twice[idx],action[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward();optimizer.step()
    return {'steps':steps,'factor_label_presentations':steps*BATCH,
            'distinct_action_labelled_triplets':len(items),'optimizer_parameter_slots':sum(p.numel() for p in params),
            'cpu_process_seconds':time.process_time()-t,'scrambled':scramble}


def run_seed(seed,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS):
    if type(seed) is not int or seed not in DEV_SEEDS+FRESH_SEEDS:raise ValueError('UNREGISTERED_SEED')
    if not (type(source_steps) is int and 1<=source_steps<=SOURCE_STEPS and type(factor_steps) is int and 1<=factor_steps<=FACTOR_STEPS):
        raise ValueError('INVALID_BUDGET')
    torch.set_num_threads(2)
    rows={p:examples(seed,p) for p in ('train','val','test')}
    old={p:tensors(rows[p],0) for p in rows}
    source=RoutedMentra(seed);source.add_route(seed,0)
    t=time.process_time()
    stable,_=learn(source,0,old['train'],old['val'],seed,0,source_steps,True)
    source_time=time.process_time()-t
    val_correct=correct(source,old['val'],0)
    source_qualified=val_correct>=92 and stable is not None
    source_test=correct(source,old['test'],0)
    native_before=digest(source.native.parameters());route_before=digest(source.route_params(0))
    transitions=triplets(seed,rows['train'])
    answers={}
    for arm in ARMS:
        scratch=arm=='scratch_lora'
        base=RoutedMentra(seed) if scratch else source
        if scratch:base.add_route(seed,0)
        factor=NativeAttentionLoRAFactors(base,seed,0 if arm=='pretrained_head_only' else RANK)
        fit=fit_factor(factor,transitions,seed,factor_steps,arm=='scrambled_lora')
        datasets={p:predicted_factors(factor,torch.tensor([s.tokens() for s in rs],dtype=torch.long)) for p,rs in rows.items()}
        stages,laws,indices=task_laws(datasets,rows,seed)
        retest=correct(source,old['test'],0)
        if retest!=source_test or digest(source.native.parameters())!=native_before or digest(source.route_params(0))!=route_before:
            raise AssertionError('FROZEN_SOURCE_CHANGED')
        answers[arm]={'complete_chain':all(s['coverage']==128 and s['right']>=122 for s in stages),
                      'new_correct':sum(s['right'] for s in stages[1:]),'new_covered':sum(s['coverage'] for s in stages[1:]),
                      'possible_new':640,'factor_accuracy_up_to_global_sign':factor_accuracy(factor,rows['test']),
                      'stages':stages,'factor_cost':fit,'rank':factor.rank,
                      'new_trainable_values':factor.trainable_values(),
                      'old_correct_before':source_test,'old_correct_after':retest,
                      'old_native_frozen':True,'old_route_frozen':True,'no_past_labels_used_in_factor_gradients':True,
                      'native_model_copied':False,'learned_token_embeddings':False,'explicit_factor_positions':False,
                      'task_teacher_labels':sum(s['selected_teacher_labels'] for s in stages)}
    return {'seed':seed,'source_stable_val_mastery':stable,'source_val_correct':val_correct,
            'source_qualified':source_qualified,'source_test_correct_audit':source_test,
            'source_pretrain_steps':source_steps,'source_pretrain_presentations':source_steps*32,
            'source_cpu_seconds':source_time,'arms':answers}


def study(seeds,source_steps=SOURCE_STEPS,factor_steps=FACTOR_STEPS):
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in DEV_SEEDS+FRESH_SEEDS for s in seeds):
        raise ValueError('INVALID_SEEDS')
    all_runs=[run_seed(s,source_steps,factor_steps) for s in seeds]
    return {'study':'V44_NATIVE_QKV_LORA_FACTOR_REPRESENTATION',
            'seeds':list(seeds),'records':all_runs,
            'summary':{a:{'chains':sum(int(r['arms'][a]['complete_chain']) for r in all_runs),
                          'new_correct':sum(r['arms'][a]['new_correct'] for r in all_runs),
                          'new_covered':sum(r['arms'][a]['new_covered'] for r in all_runs),
                          'possible':len(seeds)*640,
                          'factor_optimizer_steps':len(seeds)*factor_steps}
                      for a in ARMS},
            'source_qualified':sum(int(r['source_qualified']) for r in all_runs),
            'environment':{'python':platform.python_version(),'torch':torch.__version__},
            'limitations':['Intervention IDs supervised','Affine task solver externally engineered',
                           'No raw-token bypass, but input still uses frozen token embeddings',
                           'LoRA active only for new factors; old retention by path isolation',
                           'Scratch does not pay for old source pretraining; all costs reported']}


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True);p.add_argument('--source-steps',type=int,default=SOURCE_STEPS)
    p.add_argument('--factor-steps',type=int,default=FACTOR_STEPS)
    args=p.parse_args()
    o=study(DEV_SEEDS if args.phase=='dev' else FRESH_SEEDS,args.source_steps,args.factor_steps)
    fn=Path(args.output);fn.parent.mkdir(exist_ok=True,parents=True);fn.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
    print(json.dumps(o['summary'],sort_keys=True))
if __name__=='__main__':main()
