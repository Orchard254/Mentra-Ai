"""E94: staged symbol recognition -> learned string transduction -> frozen recursion.

TRAINING supplies labeled input/output strings but no name for the operation.
A deliberately strong *monotone copy/blank* transducer architecture is supplied.
It encodes two inputs separated by a token, interleaving gap frames; CTC learns
what to emit at each position solely from labeled output strings. The output
sequence can be fed back as input to the same frozen module, with no retraining.
This is proof of bounded reusable computation, NOT general operator discovery.
"""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ALPHABET='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
N=len(ALPHABET)
SEP=N
GAP=N+1
BLANK=N


def hash_parameters(model):
    h=hashlib.sha256()
    for key,p in sorted(model.state_dict().items()):
        h.update(key.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class SymbolFoundation(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.embedding=nn.Embedding(N,dim)
        self.label_head=nn.Linear(dim,N)
    def forward(self,ids):return self.label_head(self.embedding(ids))


def learn_alphabet(seed,steps=160):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    foundation=SymbolFoundation()
    optim=torch.optim.Adam(foundation.parameters(),lr=.035)
    x=torch.arange(N)
    for i in range(steps):
        optim.zero_grad();loss=F.cross_entropy(foundation(x),x);loss.backward();optim.step()
    score=float((foundation(x).argmax(-1)==x).float().mean())
    assert score==1.0, score
    for p in foundation.parameters():p.requires_grad_(False)
    return foundation


def encode(left,right):
    """Generic serialization of two token sequences, not a JOIN implementation."""
    assert left and right and all(ch in ALPHABET for ch in left+right)
    frame=[]
    for ch in left:
        frame.extend([ALPHABET.index(ch),GAP])
    frame.extend([SEP,GAP])
    for ch in right:
        frame.extend([ALPHABET.index(ch),GAP])
    return frame


class SharedNeuralTransducer(nn.Module):
    """Shared per-frame neural emissions, decoded with CTC greedy collapse.

    No token-order rule, action labels, output length, or target source indices
    are supplied to the neural model. The architecture is limited to monotone
    input transformations and has built-in frame copy/gap inductive biases.
    """
    def __init__(self,foundation):
        super().__init__()
        self.foundation=foundation
        for p in self.foundation.parameters():p.requires_grad_(False)
        self.meta=nn.Embedding(2,16)   # SEP and GAP are newly learned
        self.emit=nn.Linear(16,N+1)    # letters + blank
    def forward(self, frames):
        emb=self.foundation.embedding(frames.clamp(max=N-1)).detach()
        meta_ids=(frames-N).clamp(min=0,max=1)
        special=self.meta(meta_ids)
        emb=torch.where((frames>=N).unsqueeze(-1),special,emb)
        return self.emit(emb)


def collate(records):
    streams=[encode(a,b) for a,b,_ in records]
    lengths=torch.tensor([len(s) for s in streams],dtype=torch.long)
    max_length=max(lengths)
    xs=torch.full((len(streams),max_length),GAP,dtype=torch.long)
    for i,s in enumerate(streams):xs[i,:len(s)]=torch.tensor(s,dtype=torch.long)
    targets=torch.tensor([ALPHABET.index(ch) for _,_,s in records for ch in s],dtype=torch.long)
    target_lens=torch.tensor([len(s) for _,_,s in records],dtype=torch.long)
    return xs,lengths,targets,target_lens


def objective(network, data):
    xs,lens,targets,target_lens=data
    emissions=F.log_softmax(network(xs),dim=-1).transpose(0,1)
    return F.ctc_loss(emissions,targets,lens,target_lens,blank=BLANK,zero_infinity=True)


def decode_ids(logits):
    chosen=logits.argmax(-1).tolist()
    out=[];previous=BLANK
    for i in chosen:
        if i!=BLANK and (i!=previous):out.append(ALPHABET[i])
        previous=i
    return ''.join(out)


def predict(network,left,right):
    # No target, target length, or ground-truth result enters inference.
    encoded=encode(left,right)
    xs=torch.tensor([encoded],dtype=torch.long)
    with torch.no_grad():pred=network(xs)
    return decode_ids(pred[0,:len(encoded)])


def evaluate(network,cases):
    with torch.no_grad():
        correct=0
        errors=[]
        for left,right,truth in cases:
            out=predict(network,left,right)
            correct+=int(out==truth)
            if out!=truth and len(errors)<6:
                errors.append({'left':left,'right':right,'expected':truth,'observed':out})
    return {'correct':correct,'total':len(cases),'accuracy':correct/len(cases),'errors':errors}


def fit_transducer(network,records,seed,steps=260):
    torch.manual_seed(seed+801)
    learnable=[p for p in network.parameters() if p.requires_grad]
    opt=torch.optim.Adam(learnable,lr=.022)
    rng=torch.Generator().manual_seed(seed+17)
    data=collate(records)
    x,lens,targets,target_lengths=data
    # One labeled output per 1+1 record. All targets have length 2.
    assert len(records)>0 and torch.all(target_lengths==2)
    losses=[]
    for step in range(steps):
        opt.zero_grad()
        idx=torch.randperm(len(records),generator=rng)[:min(64,len(records))]
        xx=x[idx];l=lens[idx]
        yy=torch.stack([targets[i*2:i*2+2] for i in idx.tolist()]).flatten()
        t=torch.full((len(idx),),2,dtype=torch.long)
        emission=F.log_softmax(network(xx),dim=-1).transpose(0,1)
        loss=F.ctc_loss(emission,yy,l,t,blank=BLANK,zero_infinity=True)
        loss.backward();opt.step()
        if step in (0,9,49,99,steps-1):losses.append({'step':step+1,'ctc_loss':float(loss.detach())})
    return losses


def pairs(seed):
    rng=random.Random(seed+404)
    data=[(a,b) for a in ALPHABET for b in ALPHABET]
    rng.shuffle(data)
    train=data[:156]
    dev=data[156:236]
    test=data[236:]
    assert len(train)+len(dev)+len(test)==676
    assert not (set(train)&set(dev) or set(train)&set(test) or set(dev)&set(test))
    assert set(ALPHABET)<=set(c for p in train for c in p)
    return train,dev,test


def to_labeled(rows,reverse=False):
    return [(a,b,b+a if reverse else a+b) for a,b in rows]


def evaluation_workloads(seed,heldout):
    """Balanced unseen outputs; no 2+2 or longer examples used for training."""
    rng=random.Random(seed+788)
    # 2-letter components from held-out pairs, no train pair inputs at this stage
    pool=[a+b for a,b in heldout]
    workloads={}
    for size in (2,4,8,16):
        cases=[]
        for _ in range(70):
            l=''.join(rng.choice(pool) for _ in range(size//2))
            r=''.join(rng.choice(pool) for _ in range(size//2))
            cases.append((l,r,l+r))
        workloads[f'{size}+{size}']=cases
    # Explicit duplicate stress cases: CTC requires blank frames to keep AA
    workloads['repeats']=[('A','A','AA'),('AA','AA','AAAA'),('AAAA','AAAA','AAAAAAAA'),
                          ('MAMA','MAMA','MAMAMAMA'),('AAAAAA','AAAAAA','AAAAAAAAAAAA')]
    return workloads


def recursive_chains(network,seed,n=80):
    """Use ONLY model outputs from prior steps as later input representations."""
    rng=random.Random(seed+791)
    stats={2:0,4:0,8:0,16:0}
    traces=[]
    for index in range(n):
        a,b,c,d=[rng.choice(ALPHABET) for _ in range(4)]
        # Phase 1 produces a new type-compatible representation from primitives.
        l=predict(network,a,b);r=predict(network,c,d)
        if l==a+b and r==c+d:stats[2]+=1
        if not l or not r:continue
        # Phase 2 consumes model-generated sequences, no target supplied.
        y4=predict(network,l,r)
        if y4==a+b+c+d:stats[4]+=1
        if not y4:continue
        y8=predict(network,y4,y4)
        if y8==(a+b+c+d)*2:stats[8]+=1
        if not y8:continue
        y16=predict(network,y8,y8)
        if y16==(a+b+c+d)*4:stats[16]+=1
        if index<5:traces.append({'inputs':[a,b,c,d],'2_left':l,'2_right':r,'4':y4,'8':y8,'16':y16})
    return {'chains':n,'accuracy_by_length':{str(k):v/n for k,v in stats.items()},
            'successful_chains_by_length':{str(k):v for k,v in stats.items()},'sample_traces':traces}


def shuffled_label_control(seed,train,heldout,foundation,steps):
    # Assignment is scrambled; labels have the same length and vocabulary.
    true=[a+b for a,b in train]
    rng=random.Random(seed+901)
    rng.shuffle(true)
    broken=[(a,b,wrong) for (a,b),wrong in zip(train,true)]
    torch.manual_seed(seed+902)
    model=SharedNeuralTransducer(foundation)
    fit_transducer(model,broken,seed+903,steps=steps)
    return evaluate(model,to_labeled(heldout))


def reverse_control(seed,train,heldout,foundation,steps):
    torch.manual_seed(seed+904)
    model=SharedNeuralTransducer(foundation)
    fit_transducer(model,to_labeled(train,reverse=True),seed+905,steps=steps)
    return evaluate(model,to_labeled(heldout,reverse=True))


def trainable_size(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run(seed,steps=260,controls=True):
    torch.set_num_threads(1)
    t0=time.perf_counter()
    foundation=learn_alphabet(seed)
    symbols_before=hash_parameters(foundation)
    train,dev,heldout=pairs(seed)
    torch.manual_seed(seed+500)
    model=SharedNeuralTransducer(foundation)
    new_parameters=trainable_size(model)
    history=fit_transducer(model,to_labeled(train),seed,steps=steps)
    dev_score=evaluate(model,to_labeled(dev))
    pair_score=evaluate(model,to_labeled(heldout))
    weights_before=hash_parameters(model)
    for p in model.parameters():p.requires_grad_(False)
    workload=evaluation_workloads(seed,heldout)
    longer={name:evaluate(model,cases) for name,cases in workload.items()}
    chains=recursive_chains(model,seed)
    assert hash_parameters(foundation)==symbols_before
    assert hash_parameters(model)==weights_before
    result={'seed':seed,'foundation_label_accuracy':1,'frozen_foundation_unchanged':True,
            'stage2_parameters':new_parameters,'stage2_dev':dev_score,
            'stage2_heldout_pairs':pair_score,'stage2_train_curve':history,
            'frozen_stage2_unchanged':True,'length_tests':longer,
            'model_output_reused_as_input':chains,
            'controls':{}, 'seconds':round(time.perf_counter()-t0,2)}
    if controls:
        result['controls']['shuffled_targets']=shuffled_label_control(seed,train,heldout,foundation,steps)
        result['controls']['reversed_targets']=reverse_control(seed,train,heldout,foundation,steps)
        assert hash_parameters(foundation)==symbols_before
        assert hash_parameters(model)==weights_before
    return result


def experiment(seeds,steps=260,controls=True):
    results=[run(seed,steps,controls) for seed in seeds]
    return {'experiment':'E94_same_type_recursive_composition',
            'experiment_version':'1.0',
            'seeds':seeds,'results':results,
            'protocol':{'training_pairs':156,'development_pairs':80,'heldout_pairs':440,
                'alphabet':26,'test_cases_per_length':70,'chain_count':80,
                'update_steps':steps,'operation_name_labels':False,
                'labeled_input_output':True,'stage1_frozen':True,
                'stage2_frozen_during_all_recursion':True,
                'output_length_supplied_to_model':False,
                'new_trainable_modules_during_recursion':0,
                'strong_architecture_bias':'monotone framewise neural emitter, gap frames, CTC collapse',
                'nonjoin_operations_in_hypothesis_class':'no',
                'true_emergent_unrestricted_operation_discovery':'no'},
            'criteria':{'pair_heldout_per_seed':.95,'recursive_2+2_and_4+4_and_8+8_per_seed':.95,
                'repeated_letter_exacts':1,'negative_control_expected_worse_than_true':True}}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261114,20261115,20261116,20261117])
    parser.add_argument('--steps',type=int,default=260)
    parser.add_argument('--no-controls',action='store_true')
    parser.add_argument('--output',default='e94_results.json')
    args=parser.parse_args()
    report=experiment(args.seeds,args.steps,controls=not args.no_controls)
    for r in report['results']:
        print('SEED',r['seed'],'heldout=',r['stage2_heldout_pairs']['accuracy'],
             'length=',{k:v['accuracy'] for k,v in r['length_tests'].items()},
             'chain=',r['model_output_reused_as_input']['accuracy_by_length'],
             'controls=',{k:v['accuracy'] for k,v in r['controls'].items()},
             'seconds=',r['seconds'],flush=True)
    Path(args.output).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print('WROTE',args.output)
