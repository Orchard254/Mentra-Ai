"""E138: self-supervised same-event sentence representation, not language understanding.
No latent relation IDs are read by gradient optimizer; IDs are only used by synthetic
world generation and evaluator. Event provenance is given to learner.
"""
from __future__ import annotations
import json, random, re, hashlib, argparse, math, collections
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
HERE=Path(__file__).resolve().parent
REL={
'admire':['{x} admires {y}','{y} is admired by {x}','{x} looks up to {y}','{y} earns admiration from {x}'],
'follow':['{x} follows {y}','{y} is followed by {x}','{x} walks behind {y}','{y} leads {x}'],
'protect':['{x} protects {y}','{y} is protected by {x}','{x} keeps {y} safe','{y} is guarded by {x}'],
'own':['{x} owns {y}','{y} belongs to {x}','{x} possesses {y}','{y} is the property of {x}'],
'help':['{x} helps {y}','{y} is helped by {x}','{x} assists {y}','{y} receives support from {x}'],
'avoid':['{x} avoids {y}','{y} is avoided by {x}','{x} stays away from {y}','{y} is kept at a distance by {x}'],
}
REL_KEYS=list(REL)
WRAPPERS=['in the report, {s}', 'one witness noted that {s}', 'the record states that {s}', 'apparently, {s}']
HELD_PHRASES={
'admire':'{x} thinks highly of {y}', 'follow':'{x} goes after {y}',
'protect':'{x} shields {y} from harm', 'own':'{x} has {y} in its possession',
'help':'{x} lends a hand to {y}', 'avoid':'{x} steers clear of {y}'
}

def nonce(rng,used):
    while True:
        s=''.join(rng.choice('bcdfghjklmnpqrstvwxyz') for _ in range(7))
        if s not in used: used.add(s);return s

def replace_names(s,x,y):
    # entity normalization is programmed scaffolding: lexical identity, not roles
    a,b=sorted([x,y]); s=s.lower()
    for n,mark in ((a,'enta'),(b,'entb')):s=re.sub(r'\b'+re.escape(n)+r'\b', mark,s)
    return s

def swap_names(s):
    return s.replace('enta','TEMP').replace('entb','enta').replace('TEMP','entb')

def make_events(seed,n_per_rel,used=None):
    rng=random.Random(seed);used=used if used is not None else set();events=[]
    for ri,k in enumerate(REL_KEYS):
        for _ in range(n_per_rel):
            x,y=nonce(rng,used),nonce(rng,used)
            forms=[replace_names(t.format(x=x,y=y),x,y) for t in REL[k]]
            views=rng.sample(range(4),3)
            events.append({'rel':ri,'key':k,'direction':int(x<y),'forms':forms,'views':[forms[i] for i in views], 'names':[x,y]})
    rng.shuffle(events)
    return events

def lex(s):return re.findall(r"[a-z]+",s.lower())

class Encoder(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.emb=nn.Embedding(len(vocab),48,padding_idx=0)
        self.gru=nn.GRU(48,64,batch_first=True,bidirectional=True)
        self.proj=nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Linear(128,64))
    def forward(self,seq):
        h,_=self.gru(self.emb(seq)); m=(seq!=0).float()
        mean=(h*m[...,None]).sum(1)/m.sum(1).clamp(min=1)[...,None]
        maximum=h.masked_fill(~(seq!=0)[...,None],-1e4).max(1).values
        return nn.functional.normalize(self.proj(torch.cat([mean,maximum],dim=-1)),dim=-1)

class BatchEncoder:
    def __init__(self,vocab):self.vocab=vocab
    def encode(self,ss,maxlen=22):
        ids=[[self.vocab.get(x,1) for x in lex(s)][:maxlen] for s in ss]
        return torch.tensor([x+[0]*(maxlen-len(x)) for x in ids],dtype=torch.long)

def train(seed,events,steps=800):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);torch.set_num_threads(2)
    vocab={'<pad>':0,'<unk>':1}
    for ev in events:
        for s in ev['forms']:
            for t in lex(s):
                if t not in vocab:vocab[t]=len(vocab)
    prep=BatchEncoder(vocab);model=Encoder(vocab)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=.001)
    rng=random.Random(3_001+seed)
    train_idx=list(range(len(events)))
    initial=None;last=None
    for step in range(steps):
        A=[];B=[];Ys=[]
        for _ in range(32):
            e=events[rng.choice(train_idx)]
            a,b=rng.sample(e['views'],2);A.append(a);B.append(b);Ys.append(1.)
        for _ in range(16):
            e1,e2=rng.sample(train_idx,2)
            A.append(rng.choice(events[e1]['views']));B.append(rng.choice(events[e2]['views']));Ys.append(0.)
        for _ in range(16):
            e=events[rng.choice(train_idx)]
            a,b=rng.sample(e['views'],2);A.append(a);B.append(swap_names(b));Ys.append(0.)
        x=prep.encode(A+B);out=model(x)
        sim=(out[:64]*out[64:]).sum(-1)
        logits=sim*7.-1.
        loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(Ys))
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if step==0:initial=float(loss.item())
        last=float(loss.item())
    return model,vocab,{'initial_loss':initial,'last_loss':last,'steps':steps}

def encode_many(model,preparer,ss,bs=256):
    model.eval();m={}
    with torch.no_grad():
        for start in range(0,len(ss),bs):
            chunk=ss[start:start+bs]
            z=model(preparer.encode(chunk)).numpy()
            m.update({s:z[i] for i,s in enumerate(chunk)})
    return m

def assemble_trials(events,seed=9935,n=3000,stress=False,held=False):
    rng=random.Random(seed);by=collections.defaultdict(list)
    for e in events:by[(e['rel'],e['direction'])].append(e)
    trials=[]
    for _ in range(n):
        query_e=rng.choice(events); rel=query_e['rel'];direction=query_e['direction']
        same_pool=[x for x in by[(rel,direction)] if x is not query_e]
        right_e=rng.choice(same_pool)
        qi=rng.randrange(4)
        if held:
            x,y=query_e['names'];q=replace_names(HELD_PHRASES[query_e['key']].format(x=x,y=y),x,y)
        else:q=query_e['forms'][qi]
        if stress:q=WRAPPERS[rng.randrange(4)].format(s=q)
        ri=rng.choice([i for i in range(4) if i!=qi])
        positives=right_e['forms'][ri]
        if stress:positives=WRAPPERS[rng.randrange(4)].format(s=positives)
        negs=[]
        for other_rel in range(6):
            if other_rel==rel:continue
            direction2=direction if rng.random()<.5 else 1-direction
            e=rng.choice(by[(other_rel,direction2)])
            negs.append(rng.choice(e['forms']))
        options=[positives]+negs;rng.shuffle(options)
        trials.append({'query':q,'options':options,'target':options.index(positives),'rel':query_e['key'],'direction':direction})
    return trials

def other_trials(events,seed=1991,n=1200,negative_kind='swap'):
    rng=random.Random(seed);by=collections.defaultdict(list)
    for e in events:by[(e['rel'],e['direction'])].append(e)
    out=[]
    for _ in range(n):
        e=rng.choice(events);a,b=rng.sample(range(4),2)
        # Positive from distinct unseen entity pair same rel+direction
        pos=rng.choice([v for v in by[(e['rel'],e['direction'])] if v is not e])['forms'][b]
        if negative_kind=='swap':neg=swap_names(pos)
        else:
            # place 'not' before the first finite verb; synthetic diagnostic only
            tokens=lex(pos)
            # systematic contradiction cue, not always idiomatic: use simple active relation form
            x,y=e['names'];negative=replace_names(REL[e['key']][0].format(x=x,y=y),x,y)
            tokens=lex(negative)
            neg=' '.join(tokens[:1]+['does','not']+tokens[1:])
        out.append({'query':e['forms'][a],'positive':pos,'negative':neg,'rel':e['key']})
    return out

def sim_cos(a,b):return float(np.dot(a,b)/(max(1e-9,np.linalg.norm(a)*np.linalg.norm(b))))

def eval6(trials,emb):
    correct=0;examples=[]
    for t in trials:
        scores=[sim_cos(emb[t['query']],emb[s]) for s in t['options']]
        p=int(np.argmax(scores));ok=p==t['target'];correct+=ok
        if not ok and len(examples)<12:
            examples.append({'query':t['query'],'prediction':t['options'][p],'correct_option':t['options'][t['target']],'scores':[round(float(x),3) for x in scores],'relation':t['rel']})
    return {'correct':correct,'total':len(trials),'accuracy':round(correct/len(trials),5),'failures':examples}

def eval_pairs(trials,emb):
    correct=0;fail=[]
    for t in trials:
        a=sim_cos(emb[t['query']],emb[t['positive']]);b=sim_cos(emb[t['query']],emb[t['negative']]);ok=a>b;correct+=ok
        if not ok and len(fail)<6:fail.append({'query':t['query'],'positive':t['positive'],'negative':t['negative'],'score_positive':round(a,3),'score_negative':round(b,3)})
    return {'correct':correct,'total':len(trials),'accuracy':round(correct/len(trials),5),'failures':fail}

def all_strings(trial_sets):
    s=set()
    for t in trial_sets['novel']+trial_sets['wrapper']+trial_sets['held']:
        s.add(t['query']);s.update(t['options'])
    for name in ('swap','negation'):
        for t in trial_sets[name]:s.update([t['query'],t['positive'],t['negative']])
    return sorted(s)

def lexical_vectors(train_events,ss,mode='uni'):
    from sklearn.feature_extraction.text import TfidfVectorizer
    n=(1,1) if mode=='uni' else (2,3)
    corpus=[s for e in train_events for s in e['views']]
    tf=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=n)
    tf.fit(corpus)
    raw=tf.transform(ss).astype(np.float32)
    # sparse to dense for same evaluate interfaces; shape ~2k vocab
    return dict(zip(ss,raw.toarray()))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=800);p.add_argument('--seeds',type=int,nargs='+',default=[17,29,41]);p.add_argument('--out',type=Path,default=HERE);args=p.parse_args()
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    train_events=make_events(9001,90);test_events=make_events(21102,24)
    tr={'novel':assemble_trials(test_events,1234,3000),'wrapper':assemble_trials(test_events,4321,1200,stress=True),'held':assemble_trials(test_events,9876,1200,held=True),'swap':other_trials(test_events,632,1200,'swap'),'negation':other_trials(test_events,824,1200,'negation')}
    ss=all_strings(tr);results={'experiment':'E138','train_events':len(train_events),'train_sentences':sum(len(e['views']) for e in train_events),'test_events':len(test_events),'n_distinct_test_strings':len(ss),'models':{}}
    for mode in ('uni','ngram'):
        emb=lexical_vectors(train_events,ss,mode)
        results['models']['tfidf_'+mode]={k:(eval6(tr[k],emb) if k in ['novel','wrapper','held'] else eval_pairs(tr[k],emb)) for k in tr}
        print('Baseline',mode,{k:v['accuracy'] for k,v in results['models']['tfidf_'+mode].items()},flush=True)
    for seed in args.seeds:
        model,vocab,logs=train(seed,train_events,steps=args.steps)
        prep=BatchEncoder(vocab)
        emb=encode_many(model,prep,ss)
        modelname='neural_'+str(seed)
        ckpt=out/f'{modelname}.pt';torch.save({'state_dict':model.state_dict(),'vocab':vocab,'seed':seed,'steps':args.steps},ckpt)
        results['models'][modelname]={'training':logs,'checkpoint_sha256':sha(ckpt),'params':sum(x.numel() for x in model.parameters()),**{k:(eval6(tr[k],emb) if k in ('novel','wrapper','held') else eval_pairs(tr[k],emb)) for k in tr}}
        print('Trained',seed,{k:results['models'][modelname][k]['accuracy'] for k in tr},'loss',logs,flush=True)
    (out/'RESULTS.json').write_text(json.dumps(results,indent=2))
    summary={k:{t:round(v[t]['accuracy'],5) for t in tr} for k,v in results['models'].items()}
    summary['qualifies']=all(results['models']['neural_'+str(seed)]['novel']['accuracy']>=.75 and results['models']['neural_'+str(seed)]['wrapper']['accuracy']>=.65 and results['models']['neural_'+str(seed)]['swap']['accuracy']>=.65 and results['models']['neural_'+str(seed)]['negation']['accuracy']>=.70 and results['models']['neural_'+str(seed)]['novel']['accuracy']>=max(results['models']['tfidf_uni']['novel']['accuracy'],results['models']['tfidf_ngram']['novel']['accuracy'])+.05 for seed in args.seeds)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()