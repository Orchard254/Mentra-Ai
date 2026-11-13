"""Mentra E93: staged, frozen symbol recognition -> labeled relational learning -> reuse.

This is a bounded synthetic study. An attention/pointer inductive bias is provided,
not the JOIN rule or operation label. No autonomous rule search or neuron creation.
Stage 1 learns/fixes 26 letter embeddings. Stage 2 learns a two-source composition
from labeled *outputs* only; its weights are frozen. Stage 3 explores transfer to
joining 2-letter chunks with a small new residual adapter, versus a scratch model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
N = len(ABC)
PAD = N
MAX_LEN = 4

def digest(model):
    h=hashlib.sha256()
    for name,p in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Symbols(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(N+1,16,padding_idx=PAD)
        self.readout=nn.Linear(16,N)
    def forward(self, ids):
        return self.readout(self.embedding(ids))

def learn_symbols(seed):
    torch.manual_seed(seed)
    model=Symbols()
    optim=torch.optim.Adam(model.parameters(),lr=.035)
    letters=torch.arange(N)
    for epoch in range(160):
        optim.zero_grad(); loss=F.cross_entropy(model(letters), letters); loss.backward(); optim.step()
    acc=(model(letters).argmax(-1)==letters).float().mean().item()
    assert acc == 1.0, f'symbol training incomplete: {acc}'
    for p in model.parameters():p.requires_grad_(False)
    return model

# Slots: [left[0],left[1],right[0],right[1]]. Output positions are NOT mapped
# to source slots by any handcoded rule. A learned neural pointer makes the choice.
# Inference is given left/right lengths; the sum supplies output length, a major
# inductive bias that must NOT be mistaken for learned length induction.

def make_case(left: str, right: str, result: str | None = None):
    assert 1<=len(left)<=2 and 1<=len(right)<=2
    x=[PAD]*4
    for i,c in enumerate(left):x[i]=ABC.index(c)
    for i,c in enumerate(right):x[i+2]=ABC.index(c)
    if result is None:result=left+right
    assert len(result)==len(left)+len(right)
    target=[ABC.index(c) for c in result]+[PAD]*(4-len(left)-len(right))
    return x, len(left),len(right),target

def batch(cases):
    z=[make_case(*case) for case in cases]
    x=torch.tensor([a for a,_,_,_ in z],dtype=torch.long)
    lengths=torch.tensor([[a,b] for _,a,b,_ in z],dtype=torch.float32)
    y=torch.tensor([c for _,_,_,c in z],dtype=torch.long)
    return x,lengths,y

class Pointer(nn.Module):
    """Neural content-blind-ish learned pointer to letters in two segments.

    It sees relative/absolute indices, segment id, segment length, and the frozen
    symbol embedding. There is no direct JOIN logic, no operator labels and no
    target source-index label. Teacher only supplies the correct output string.
    """
    def __init__(self, frozen_symbol_model):
        super().__init__()
        self.symbols=frozen_symbol_model
        # 8 numeric position/length features + 16 learned symbol features
        self.scorer=nn.Sequential(nn.Linear(24,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,1))

    def features(self, x, lengths):
        b=x.shape[0]
        t=torch.arange(4,dtype=torch.float32).view(1,4,1).expand(b,4,4)
        j=torch.arange(4,dtype=torch.float32).view(1,1,4).expand(b,4,4)
        segment=(j>=2).float()
        local=torch.remainder(j,2)
        llen=lengths[:,0].view(-1,1,1).expand(-1,4,4)
        rlen=lengths[:,1].view(-1,1,1).expand(-1,4,4)
        nums=torch.stack((t/4,j/4,(t-j)/4,segment,local,llen/2,rlen/2,(t-llen)/4),dim=-1)
        emb=self.symbols.embedding(x).detach().unsqueeze(1).expand(-1,4,-1,-1)
        return torch.cat((nums,emb),dim=-1)

    def scores(self,x,lengths):
        scores=self.scorer(self.features(x,lengths)).squeeze(-1)
        active=(x!=PAD).unsqueeze(1)
        return scores.masked_fill(~active,-1e5)

    def forward(self,x,lengths):
        attn=torch.softmax(self.scores(x,lengths),dim=-1)
        token_prob=torch.zeros(x.shape[0],4,N,device=x.device)
        ids=x.clamp(max=N-1).unsqueeze(1).expand(-1,4,-1)
        token_prob.scatter_add_(2,ids,attn)
        return token_prob.clamp_min(1e-12)

class FrozenBasePlusAdapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base
        for p in base.parameters():p.requires_grad_(False)
        self.adapter=nn.Sequential(nn.Linear(24,28),nn.Tanh(),nn.Linear(28,1))
        # New adapter starts with almost zero effect: initial output continuity.
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self,x,lengths):
        feats=self.base.features(x,lengths)
        with torch.no_grad():s=self.base.scores(x,lengths)
        scores=s+self.adapter(feats).squeeze(-1)
        active=(x!=PAD).unsqueeze(1)
        attn=torch.softmax(scores.masked_fill(~active,-1e5),dim=-1)
        token_prob=torch.zeros(x.shape[0],4,N,device=x.device)
        ids=x.clamp(max=N-1).unsqueeze(1).expand(-1,4,-1)
        token_prob.scatter_add_(2,ids,attn)
        return token_prob.clamp_min(1e-12)

def loss_for(probs,y):
    valid=(y!=PAD)
    y_safe=y.clamp(max=N-1)
    token_likelihood=probs.gather(2,y_safe.unsqueeze(-1)).squeeze(-1)
    return -(token_likelihood[valid].log()).mean()

def exact_accuracy(model,cases):
    x,lens,y=batch(cases)
    with torch.no_grad():pred=model(x,lens).argmax(-1)
    valid=(y!=PAD)
    correct=((pred==y)|~valid).all(dim=-1)
    return float(correct.float().mean()),int(correct.sum()),len(cases)

def train_model(model, cases, *, steps, lr, seed):
    learnable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(learnable,lr=lr)
    x,lengths,y=batch(cases)
    gen=torch.Generator().manual_seed(seed)
    checkpoints=[]
    batch_size=min(64,len(cases))
    for step in range(steps):
        idx=torch.randperm(len(cases),generator=gen)[:batch_size]
        optimizer.zero_grad()
        loss=loss_for(model(x[idx],lengths[idx]),y[idx])
        loss.backward()
        optimizer.step()
        if step in (0,9,24,49,99,149,199,299,399):
            checkpoints.append({'step':step+1,'train_exact':exact_accuracy(model,cases)[0]})
    return checkpoints

def make_pairs(seed):
    combos=[(a,b) for a in ABC for b in ABC]
    random.Random(seed+51).shuffle(combos)
    # Exact pair combinations unseen in training, but all symbols seen in stage 1.
    return combos[:460],combos[460:560],combos[560:]

def make_quads(seed,pair_holdout):
    # Ensure every 2-letter chunk can be formed from stage-2 pairs; these
    # are new *combinations of chunks*, disjoint across stage-3 train/test.
    rng=random.Random(seed+913)
    pool=[a+b for a,b in pair_holdout]
    # Stage3 tests evaluate new four-letter strings (not just different symbols).
    allc=[(a,b) for a in pool for b in pool if (a,b)!=('MA','MA')]
    rng.shuffle(allc)
    train=allc[:72]; test=allc[72:272]
    # Separate fixed scientifically useful cases; possible stage2 base may
    # have never seen these as direct output pairs.
    probes=[('MA','MA'),('AM','MA'),('BR','OW'),('AB','CD')]
    return train,test,probes

def pred_string(model,left,right):
    x,lens,_=batch([(left,right)])
    with torch.no_grad():pred=model(x,lens).argmax(-1)[0][:len(left)+len(right)].tolist()
    return ''.join(ABC[p] for p in pred)

def count_trainable(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run(seed, *, phase2_steps=250,phase3_steps=350):
    torch.set_num_threads(1)
    started=time.perf_counter()
    symbols=learn_symbols(seed)
    before_symbols=digest(symbols)
    train,dev,test=make_pairs(seed)
    base=Pointer(symbols)
    stage2_curve=train_model(base,train,steps=phase2_steps,lr=.018,seed=seed+1)
    stage2_train=exact_accuracy(base,train)
    stage2_dev=exact_accuracy(base,dev)
    stage2_test=exact_accuracy(base,test)
    stage2_weight_sig=digest(base.scorer)
    stage2_param_count=count_trainable(base.scorer)
    for p in base.parameters():p.requires_grad_(False)
    stage3_train,stage3_test,probes=make_quads(seed,test)
    zero_shot=exact_accuracy(base,stage3_test)
    zero_shot_probes={f'{a}+{b}':pred_string(base,a,b) for a,b in probes}

    transfer=FrozenBasePlusAdapter(base)
    transfer_before=count_trainable(transfer)
    transfer_curve=train_model(transfer,stage3_train,steps=phase3_steps,lr=.018,seed=seed+3)
    transfer_train=exact_accuracy(transfer,stage3_train)
    transfer_test=exact_accuracy(transfer,stage3_test)
    transfer_probes={f'{a}+{b}':pred_string(transfer,a,b) for a,b in probes}
    stage3_accepted=(transfer_test[0]>=.95)
    adapter_sig=digest(transfer.adapter)
    if stage3_accepted:
        for p in transfer.adapter.parameters():p.requires_grad_(False)
    assert digest(transfer.adapter)==adapter_sig

    # Baseline has the same pretrained frozen symbol inventory but NO JOIN.
    scratch=Pointer(symbols)
    scratch_count=count_trainable(scratch)
    scratch_curve=train_model(scratch,stage3_train,steps=phase3_steps,lr=.018,seed=seed+3)
    scratch_train=exact_accuracy(scratch,stage3_train)
    scratch_test=exact_accuracy(scratch,stage3_test)
    scratch_probes={f'{a}+{b}':pred_string(scratch,a,b) for a,b in probes}

    assert digest(symbols)==before_symbols,'stage 1 symbols modified'
    assert digest(base.scorer)==stage2_weight_sig,'stage 2 JOIN module modified'
    # no rehearsal of stage2 labeled pairs during stage3 training
    return {'seed':seed,'stage1_letters_accuracy':1.0,'stage1_unchanged':True,
            'stage2_train_exact':stage2_train[0],'stage2_dev_exact':stage2_dev[0],
            'stage2_heldout_pair_exact':stage2_test[0],
            'stage2_pair_test_n':stage2_test[2],
            'stage2_weights_unchanged_at_stage3':True,
            'stage3_zero_shot_four_letter_exact':zero_shot[0],
            'stage3_transfer_train_exact':transfer_train[0],
            'stage3_transfer_test_exact':transfer_test[0],
            'stage3_adapter_frozen_after_validation':stage3_accepted,
            'stage3_scratch_train_exact':scratch_train[0],
            'stage3_scratch_test_exact':scratch_test[0],
            'stage3_test_n':len(stage3_test),
            'train_cases':{'stage1_symbols':26,'stage2_pairs':len(train),'stage3_quads':len(stage3_train)},
            'new_trainable_parameters_stage2':stage2_param_count,
            'new_trainable_parameters_stage3_adapter':transfer_before,
            'new_trainable_parameters_stage3_scratch':scratch_count,
            'sample_predictions':{'no_stage3_training':zero_shot_probes,
                                  'frozen_join_plus_adapter':transfer_probes,
                                  'scratch_stage3':scratch_probes},
            'curves':{'stage2':stage2_curve,'transfer':transfer_curve,'scratch':scratch_curve},
            'seconds':round(time.perf_counter()-started,2)}

def experiment(seeds, *, phase2_steps=250,phase3_steps=350):
    results=[]
    for seed in seeds:
        r=run(seed,phase2_steps=phase2_steps,phase3_steps=phase3_steps)
        print(f'Seed {seed}: pairs={r["stage2_heldout_pair_exact"]:.3f}, '
              f'zero_shot4={r["stage3_zero_shot_four_letter_exact"]:.3f}, '
              f'adapter4={r["stage3_transfer_test_exact"]:.3f}, '
              f'scratch4={r["stage3_scratch_test_exact"]:.3f}, '
              f'seconds={r["seconds"]}',flush=True)
        results.append(r)
    measures=('stage2_heldout_pair_exact','stage3_zero_shot_four_letter_exact',
              'stage3_transfer_test_exact','stage3_scratch_test_exact')
    means={k:sum(r[k] for r in results)/len(results) for k in measures}
    return {'experiment':'E93_emergent_composition_staged_freezing',
            'status':'experimental, do not merge into official learning core',
            'seeds':seeds,'results':results,'means':means,
            'protocol':{'alphabet_symbols':26,'stage2_train_pairs':460,'stage2_dev_pairs':100,
                        'stage2_heldout_pairs':116,'stage3_train_quads':72,
                        'stage3_heldout_quads':200,'max_plan_length':2,
                        'stage2_steps':phase2_steps,'stage3_steps':phase3_steps,
                        'operation_name_labels_supplied':False,
                        'output_pairs_labeled':True,'candidate_search':'none',
                        'heldout_test_used_for_model_selection':False,
                        'architecture_inductive_bias':'pointer/copy mechanism and provided output length'},
            'gates':{'stage2_pair_heldout_per_seed_min':.95,
                     'stage3_recursive_zero_shot_per_seed_min':.95,
                     'stage3_adapter_reuse_more_sample_efficient_than_scratch':'evaluation, not assumed',
                     'stage1_stage2_parameter_retention':'exact hashes'},
            'limitations':['Supervised input/output examples; no independent causal explanation discovered',
                           'Pointer architecture exposes a copy inductive bias and exact output length',
                           'Stage3 adapter is extra learnable capacity, not zero-shot reuse',
                           'Performance on synthetic letter strings is not language understanding',
                           'Four-letter strings share frozen alphabet and some 2-letter fragments',
                           'No autonomous neuron creation, training-budget scheduling or unbounded search',
                           'Does not run the official F1/CODE to F2/COPY gated protocol']}

def run_reverse_control(seed, *, steps=250):
    """Negative orientation control: can identical architecture learn B+A?"""
    torch.set_num_threads(1)
    symbols=learn_symbols(seed)
    before=digest(symbols)
    train,dev,test=make_pairs(seed)
    flipped_train=[(a,b,b+a) for a,b in train]
    flipped_test=[(a,b,b+a) for a,b in test]
    model=Pointer(symbols)
    train_model(model,flipped_train,steps=steps,lr=.018,seed=seed+1)
    score=exact_accuracy(model,flipped_test)
    assert digest(symbols)==before
    return {'seed':seed,'heldout_reverse_pair_exact':score[0],
            'heldout_pairs':score[2],
            'rule_label_provided':False,'training_output_labels_flipped':True}

def run_budget_probe(seed, sizes=(4,8,16,32,72), *, steps=120):
    """Matched labeled examples and optimization steps; compare new params too."""
    torch.set_num_threads(1)
    symbols=learn_symbols(seed)
    initial_hash=digest(symbols)
    train,dev,test=make_pairs(seed)
    base=Pointer(symbols)
    train_model(base,train,steps=250,lr=.018,seed=seed+1)
    frozen_hash=digest(base.scorer)
    for p in base.parameters():p.requires_grad_(False)
    quad_train,quad_test,_=make_quads(seed,test)
    output=[]
    for n in sizes:
        subset=quad_train[:n]
        transfer=FrozenBasePlusAdapter(base)
        train_model(transfer,subset,steps=steps,lr=.018,seed=seed+3)
        tr=exact_accuracy(transfer,quad_test)[0]
        scratch=Pointer(symbols)
        train_model(scratch,subset,steps=steps,lr=.018,seed=seed+3)
        sc=exact_accuracy(scratch,quad_test)[0]
        output.append({'examples':n,'updates':steps,
                       'transfer_heldout_exact':tr,'scratch_heldout_exact':sc,
                       'transfer_trainable_parameters':count_trainable(transfer),
                       'scratch_trainable_parameters':count_trainable(scratch)})
    assert digest(symbols)==initial_hash and digest(base.scorer)==frozen_hash
    return {'seed':seed,'sample_efficiency':output,'old_weights_unchanged':True}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[20261113,20261114,20261115,20261116,20261117])
    p.add_argument('--stage2-steps',type=int,default=250)
    p.add_argument('--stage3-steps',type=int,default=350)
    p.add_argument('--output',default='experiments/e93_five_seed_results.json')
    p.add_argument('--extra-controls',action='store_true')
    args=p.parse_args()
    r=experiment(args.seeds,phase2_steps=args.stage2_steps,phase3_steps=args.stage3_steps)
    o=Path(args.output);o.parent.mkdir(parents=True,exist_ok=True)
    o.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print('MEANS:',json.dumps(r['means'],sort_keys=True))
    print('Saved:',str(o))
    if args.extra_controls:
        extra={'reverse_orientation_controls':[], 'matched_budget_probes':[]}
        for seed in args.seeds:
            rev=run_reverse_control(seed)
            probe=run_budget_probe(seed)
            extra['reverse_orientation_controls'].append(rev)
            extra['matched_budget_probes'].append(probe)
            print(f'Controls seed {seed}: reversed={rev["heldout_reverse_pair_exact"]:.3f}; '
                  f'budgets='+','.join(f'{p["examples"]}:transfer={p["transfer_heldout_exact"]:.2f}/scratch={p["scratch_heldout_exact"]:.2f}' for p in probe['sample_efficiency']),flush=True)
        extra_path=o.with_name('e93_extra_controls.json')
        extra_path.write_text(json.dumps(extra,indent=2,sort_keys=True)+'\n')
        print('Saved controls:',extra_path)
