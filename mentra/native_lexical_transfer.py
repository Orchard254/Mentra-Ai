"""V38: native MentraLM learning on freshly introduced noun and syntax IDs.

The grammar and task labels are researcher-supplied. No pretrained language,
unsupervised vocabulary discovery, or open-world semantic competence claimed.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import copy, hashlib, json, math, platform, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .model import MentraLM, ModelConfig

DEV_SEEDS=(58101,58102,58103)
FRESH_SEEDS=(58201,58202,58203,58204,58205)
ARMS=('frozen_new_rows','plastic_no_replay','scratch','zero_shot')
OLD_CFG=ModelConfig(vocab_size=32,context_size=8,n_layers=1,n_heads=2,d_model=24,dropout=0)
NEW_CFG=ModelConfig(vocab_size=42,context_size=8,n_layers=1,n_heads=2,d_model=24,dropout=0)
OLD_STEPS=240
NEW_STEPS=240
BATCH=32
LR=.012
VALIDATE_EVERY=20

@dataclass(frozen=True)
class Case:
    actor:int
    patient:int
    verb:int
    voice:int
    negative:int
    past:int
    def tokens(self,syntax):
        if self.actor==self.patient or not 0<=self.actor<8 or not 0<=self.patient<8:raise ValueError('bad distinct nouns')
        first,second=(self.actor,self.patient) if self.voice==0 else (self.patient,self.actor)
        if syntax=='old':
            return (1,2+self.voice,16+first,24+self.verb,16+second,4+self.negative,6+self.past,8)
        if syntax=='new':
            # Novel noun IDs, novel voice marker IDs, and verb/voice positions swapped.
            return (1,24+self.verb,32+first,40+self.voice,32+second,4+self.negative,6+self.past,8)
        raise ValueError('bad syntax')
    def answer(self):return 0 if self.voice==0 else 2

def make_split(seed,part,syntax):
    if seed not in DEV_SEEDS+FRESH_SEEDS or part not in ('train','val','test') or syntax not in ('old','new'):
        raise ValueError('invalid seed/split/syntax')
    ds=list(range(1,8));random.Random(f'MENTRA_V38_PAIRS|{seed}|{syntax}').shuffle(ds)
    offsets={'train':ds[:4],'val':ds[4:5],'test':ds[5:]}[part]
    pairs=[(a,(a+d)%8) for d in offsets for a in range(8)]
    need={'train':256,'val':96,'test':128}[part]//len(pairs)
    rng=random.Random(f'MENTRA_V38_ROWS|{seed}|{syntax}|{part}')
    out=[]
    for a,b in pairs:
        options=[Case(a,b,v,voice,neg,past) for v,voice,neg,past in product(range(4),range(2),range(2),range(2))]
        rng.shuffle(options);out.extend(options[:need])
    rng.shuffle(out)
    return tuple(out)

def to_tensors(rows,syntax):
    return (torch.tensor([r.tokens(syntax) for r in rows],dtype=torch.long),
            torch.tensor([r.answer() for r in rows],dtype=torch.long))

class NativePointer(nn.Module):
    """Same native MentraLM hidden stack and five-position readout as V34-V36."""
    def __init__(self,cfg,seed):
        super().__init__();torch.manual_seed(seed+721)
        self.language_model=MentraLM(cfg)
        self.adapters=nn.ModuleList();self.queries=nn.ParameterList()
    def add_route(self,seed,tag):
        torch.manual_seed(seed*101+tag+3000)
        d=self.language_model.cfg.d_model
        self.adapters.append(nn.Linear(d,d))
        self.queries.append(nn.Parameter(torch.empty(d).normal_(0,.02)))
        return len(self.adapters)-1
    def route_params(self,route):return tuple(self.adapters[route].parameters())+(self.queries[route],)
    def forward(self,x,route):
        if x.ndim!=2 or x.shape[1]!=8 or x.dtype!=torch.long:raise ValueError('bad input')
        if route not in range(len(self.adapters)):raise ValueError('bad route')
        tokens=x.clone();tokens[:,-1]=0  # No task marker shortcut.
        positions=torch.arange(8,device=x.device)
        native=self.language_model
        hidden=native.final_norm(native.blocks(native.token_embedding(tokens)+native.position_embedding(positions)[None]))
        keys=self.adapters[route](hidden[:,2:7,:])
        return (keys*self.queries[route].reshape(1,1,-1)).sum(-1)/math.sqrt(native.cfg.d_model)

@torch.no_grad()
def accuracy(model,ds,route):
    x,y=ds;model.eval()
    return int((model(x,route).argmax(-1)==y).sum().item())

def digest(params):
    h=hashlib.sha256()
    for p in params:h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def train(model,route,ds,val,seed,tag,steps,params,gradient_hook=None):
    opt=torch.optim.AdamW(list(params),lr=LR,weight_decay=0)
    rng=torch.Generator().manual_seed(seed*1000+tag)
    x,y=ds
    first_mastery=None;streak=0
    for step in range(1,steps+1):
        model.train();idx=torch.randint(len(y),(BATCH,),generator=rng)
        loss=F.cross_entropy(model(x[idx],route),y[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%VALIDATE_EVERY==0:
            correct=accuracy(model,val,route)
            streak=(streak+1) if correct>=math.ceil(.95*len(val[1])) else 0
            if streak>=2 and first_mastery is None:first_mastery=step
    return first_mastery

def expand_source(base,seed):
    torch.manual_seed(seed+12003)
    target=NativePointer(NEW_CFG,seed)
    target.add_route(seed,0)
    src=base.language_model;dst=target.language_model
    with torch.no_grad():
        dst.token_embedding.weight[:OLD_CFG.vocab_size].copy_(src.token_embedding.weight)
        dst.position_embedding.weight.copy_(src.position_embedding.weight)
        dst.blocks.load_state_dict(src.blocks.state_dict())
        dst.final_norm.load_state_dict(src.final_norm.state_dict())
        target.adapters[0].load_state_dict(base.adapters[0].state_dict())
        target.queries[0].copy_(base.queries[0])
    return target

def run_seed(seed,old_steps=OLD_STEPS,new_steps=NEW_STEPS):
    if seed not in DEV_SEEDS+FRESH_SEEDS or not (1<=old_steps<=OLD_STEPS and 1<=new_steps<=NEW_STEPS):
        raise ValueError('invalid run parameters')
    torch.set_num_threads(2)
    datasets={s:{p:to_tensors(make_split(seed,p,s),s) for p in ('train','val','test')} for s in ('old','new')}
    initial=NativePointer(OLD_CFG,seed);initial.add_route(seed,0)
    source_trainparams=list(initial.language_model.parameters())+list(initial.route_params(0))
    t0=time.process_time()
    old_mastery=train(initial,0,datasets['old']['train'],datasets['old']['val'],seed,0,old_steps,source_trainparams)
    source_cpu=time.process_time()-t0
    old_test=accuracy(initial,datasets['old']['test'],0)
    source_digest=digest(initial.language_model.parameters())
    old_route_digest=digest(initial.route_params(0))
    outcomes={}
    for arm in ARMS:
        if arm=='scratch':
            model=NativePointer(NEW_CFG,seed);r=model.add_route(seed,1)
            # Match new-token initialization and new-route initialization with transfer arms.
            source_expanded=expand_source(initial,seed)
            with torch.no_grad():
                model.language_model.token_embedding.weight[32:].copy_(source_expanded.language_model.token_embedding.weight[32:])
        else:
            model=expand_source(initial,seed)
            r=0 if arm=='zero_shot' else model.add_route(seed,1)
        if arm=='zero_shot':
            params=[]
        elif arm=='frozen_new_rows':
            for p in model.language_model.parameters():p.requires_grad_(False)
            emb=model.language_model.token_embedding.weight
            emb.requires_grad_(True)
            # Old 32 learned rows NEVER change. New-token rows are trainable.
            emb.register_hook(lambda grad:torch.cat((torch.zeros_like(grad[:32]),grad[32:]),dim=0))
            params=list(model.route_params(r))+[emb]
        elif arm=='plastic_no_replay':
            params=list(model.language_model.parameters())+list(model.route_params(r))
        else:
            params=list(model.language_model.parameters())+list(model.route_params(r))
        old_before=accuracy(model,datasets['old']['test'],0) if arm!='scratch' else None
        old_native=digest(model.language_model.token_embedding.weight[:32]) if arm!='scratch' else None
        before_old_route=digest(model.route_params(0)) if arm!='scratch' else None
        t1=time.process_time()
        mastery=None if arm=='zero_shot' else train(model,r,datasets['new']['train'],datasets['new']['val'],seed,1,new_steps,params)
        cpu=time.process_time()-t1
        new_train=accuracy(model,datasets['new']['train'],r)
        new_val=accuracy(model,datasets['new']['val'],r)
        new_test=accuracy(model,datasets['new']['test'],r)
        old_after=accuracy(model,datasets['old']['test'],0) if arm!='scratch' else None
        new_rows_changed=(digest(model.language_model.token_embedding.weight[32:])!=
                          digest(expand_source(initial,seed).language_model.token_embedding.weight[32:]))
        outcomes[arm]={'new_train_correct':new_train,'new_val_correct':new_val,'new_test_correct':new_test,
                       'new_test_possible':128,'new_mastery_step':mastery,'new_steps':0 if arm=='zero_shot' else new_steps,
                       'new_presentations':0 if arm=='zero_shot' else BATCH*new_steps,
                       'new_unique_train_labels':0 if arm=='zero_shot' else 256,
                       'old_test_before':old_before,'old_test_after':old_after,
                       'old_retention_delta':old_after-old_before if old_after is not None else None,
                       'old_route_frozen':(digest(model.route_params(0))==before_old_route) if arm!='scratch' else None,
                       'old_embedding_rows_frozen':(digest(model.language_model.token_embedding.weight[:32])==old_native) if arm!='scratch' else None,
                       'new_vocab_rows_updated':new_rows_changed,
                       'total_parameters':sum(p.numel() for p in model.parameters()),
                       'new_trainable_parameter_slots':sum(p.numel() for p in params) if arm!='zero_shot' else 0,
                       'effective_frozen_new_row_trainable_slots':(10*24+624 if arm=='frozen_new_rows' else None),
                       'process_cpu_seconds':cpu,
                       'old_examples_in_new_optimizers':0,'future_targets_in_gradients':0}
    return {'seed':seed,'source_old_train_steps':old_steps,'source_old_presentations':BATCH*old_steps,
            'source_old_train_unique':256,'source_old_test_correct':old_test,'source_old_test_possible':128,
            'source_old_mastery_step':old_mastery,'source_native_digest':source_digest,
            'source_route_digest':old_route_digest,'source_cpu_seconds':source_cpu,
            'arms':outcomes}

def study(seeds,old_steps=OLD_STEPS,new_steps=NEW_STEPS):
    if not seeds or any(s not in DEV_SEEDS+FRESH_SEEDS for s in seeds) or len(set(seeds))!=len(seeds):raise ValueError('bad seeds')
    results=[run_seed(seed,old_steps,new_steps) for seed in seeds]
    summary={arm:{'new_test_correct':sum(r['arms'][arm]['new_test_correct'] for r in results),
                  'new_test_possible':128*len(results),
                  'new_mastered':sum(r['arms'][arm]['new_test_correct']>=math.ceil(.95*128) for r in results),
                  'old_retention_delta':None if arm=='scratch' else sum(r['arms'][arm]['old_retention_delta'] for r in results),
                  'new_steps':sum(r['arms'][arm]['new_steps'] for r in results),
                  'new_presentations':sum(r['arms'][arm]['new_presentations'] for r in results)} for arm in ARMS}
    return {'study':'MENTRA_V38_NATIVE_LEXICAL_SYNTAX_TRANSFER','seeds':list(seeds),'summary':summary,
            'records':results,'environment':{'torch':torch.__version__,'python':platform.python_version()},
            'scope':['Synthetic taught new noun ids and new voice-marker ids; verb/voice tokens swap positions',
                     'Native MentraLM hidden stack with 5-way pointer task head, not free-form generation',
                     'New training sees only new-language task examples; no replay',
                     'Old native source is pretrained for each transfer arm and charged in total compute',
                     'Source grammar and teacher pointer labels predefined by experimenter']}

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','fresh'),required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--old-steps',type=int,default=OLD_STEPS)
    p.add_argument('--new-steps',type=int,default=NEW_STEPS)
    a=p.parse_args()
    result=study(DEV_SEEDS if a.phase=='dev' else FRESH_SEEDS,a.old_steps,a.new_steps)
    path=Path(a.output);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'seeds':result['seeds'],'summary':result['summary']},sort_keys=True))
if __name__=='__main__':main()
