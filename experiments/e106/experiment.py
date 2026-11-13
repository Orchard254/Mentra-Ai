"""E106 local SURROGATE: frozen lexical encoder followed by new word recognizer.

NOT a continuation of E105: exact E105 checkpoints were not available.
Research-only, independent from official Mentra training stages.
"""
from __future__ import annotations
import argparse, hashlib, json, random, time, platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

WORDS = '''apple angle animal answer arrow autumn basket banana beach beauty bedroom believe bicycle blanket bottle branch bridge brother button camera candle carrot castle circle citizen cloud coffee colour computer corner country cousin crystal dancer danger daughter desert dinner doctor dragon drawing dream driver earth energy engine escape evening family father feather flower forest freedom friend fruit future garden gentle global golden guitar hammer handle health hello history holiday hospital house human island jacket jungle kettle kitchen ladder laptop lawyer leader letter library little machine market memory message mirror mobile moment monkey mother mountain music nature needle number office orange orchard paint paper parent pencil people person pillow planet pocket poetry police potato power prayer problem promise purple rabbit radio random reason record river rocket rubber school science screen season search shadow signal sister soccer sound speaker spirit spring square station street summer symbol system table teacher telephone temple theory thunder ticket timber tomato tongue train travel tunnel turtle uncle valley velvet village vision visitor voice wallet water window winner winter woman wonder worker world yellow zebra calculate capture challenge combine command compare correct decision develop discover explain generate identity improve include inspect install involve language learning meaning measure monitor network object observe operation output pattern predict preserve recognize recover reflect relationship remember repeat reverse running separate sentence sequence service silence simple solution source special storage student support system testing training transform understand useful validate version virtual walking writing'''.split()
ALPHABET='abcdefghijklmnopqrstuvwxyz'; MAX_LEN=12; UNKNOWN=-1

def tokenize(s):
    s=s.lower()
    if any(c not in ALPHABET for c in s): raise ValueError(f'not simple alphabetic: {s}')
    if len(s)>MAX_LEN: raise ValueError(s)
    return [ALPHABET.index(c)+1 for c in s]+[0]*(MAX_LEN-len(s))

def fingerprint(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Encoder(nn.Module):
    def __init__(self,dim=64):
        super().__init__()
        self.chars=nn.Embedding(27,16,padding_idx=0)
        self.dense=nn.Sequential(nn.Linear(MAX_LEN*16,128),nn.ReLU(),nn.Linear(128,dim),nn.Tanh())
    def forward(self,x): return self.dense(self.chars(x).flatten(1))

class LexicalStage(nn.Module):
    def __init__(self,n):
        super().__init__();self.encoder=Encoder();self.classifier=nn.Linear(64,n)
    def forward(self,x):return self.classifier(self.encoder(x))

class RecognitionHead(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,n+1))
    def forward(self,features):return self.net(features)

def corrupt(word,kind,rng):
    if kind=='clean':return word
    if kind=='missing':
        if len(word)<2: return word
        return word[:(i:=rng.randrange(len(word)))]+word[i+1:]
    if kind=='wrong':
        i=rng.randrange(len(word)); old=word[i]
        new=rng.choice([c for c in ALPHABET if c!=old]);return word[:i]+new+word[i+1:]
    if kind=='swap':
        i=rng.randrange(len(word)-1)
        return word[:i]+word[i+1]+word[i]+word[i+2:]
    if kind=='reverse':return word[::-1]
    if kind=='upper':return word.upper().lower()
    raise ValueError(kind)

def corpus(seed):
    words=list(dict.fromkeys(w.lower() for w in WORDS if w.isalpha() and 4<=len(w)<=MAX_LEN))
    rng=random.Random(12345);rng.shuffle(words)
    known=words[:110];unk_train=words[110:145];unk_dev=words[145:170];unk_test=words[170:]
    assert len(unk_test)>20 and not(set(known)&set(unk_train) or set(known)&set(unk_test) or set(unk_dev)&set(unk_test))
    return known,unk_train,unk_dev,unk_test

def tensors(words):return torch.tensor([tokenize(w) for w in words],dtype=torch.long)

def fit_stage1(words,seed,steps=400):
    torch.manual_seed(seed);net=LexicalStage(len(words));opt=torch.optim.Adam(net.parameters(),lr=.004)
    clean=tensors(words);labels=torch.arange(len(words))
    for step in range(steps):
        logits=net(clean);loss=F.cross_entropy(logits,labels)
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():score=(net(clean).argmax(1)==labels).float().mean().item()
    for p in net.parameters():p.requires_grad_(False)
    net.eval();return net,score

def examples(known,unknown,rng,step,train=True):
    inputs=[];labels=[]
    for _ in range(140):
        if rng.random()<.26:
            w=rng.choice(unknown);kind=rng.choice(['clean','missing','wrong','swap'])
            inputs.append(corrupt(w,kind,rng));labels.append(len(known))
        else:
            id=rng.randrange(len(known));w=known[id]
            kind=rng.choice(['clean','missing','wrong','swap'])
            inputs.append(corrupt(w,kind,rng));labels.append(id)
    return tensors(inputs),torch.tensor(labels)

def fit_stage2(net,known,unknown,seed,steps=400):
    torch.manual_seed(seed+1000);rng=random.Random(seed*17+1)
    head=RecognitionHead(len(known));opt=torch.optim.Adam(head.parameters(),lr=.003)
    source_hash=fingerprint(net)
    for step in range(steps):
        x,y=examples(known,unknown,rng,step)
        with torch.no_grad():features=net.encoder(x)
        loss=F.cross_entropy(head(features),y)
        opt.zero_grad();loss.backward();opt.step()
    assert fingerprint(net)==source_hash,'FROZEN FOUNDATION CHANGED'
    assert all(not p.requires_grad for p in net.parameters())
    for p in head.parameters():p.requires_grad_(False)
    head.eval();return head,source_hash

def exam(net,head,known,unknown,seed):
    rng=random.Random(seed+33000);results={};per_examples={}
    conditions=['clean','missing','wrong','swap','reverse']
    for kind in conditions:
        x=[];gold=[];sample=[]
        for i,w in enumerate(known):
            s=corrupt(w,kind,rng)
            x.append(s);gold.append(i);sample.append([s,w])
        with torch.no_grad():p=head(net.encoder(tensors(x))).argmax(1).tolist()
        correct=sum(a==b for a,b in zip(p,gold));results[kind]={'correct':correct,'total':len(gold),'accuracy':round(correct/len(gold),4)}
        per_examples[kind]=[]
        for (s,w),prediction,target in zip(sample,p,gold):
            if prediction!=target and len(per_examples[kind])<5:per_examples[kind].append({'input':s,'target':w,'predicted':known[prediction] if prediction<len(known) else '<UNKNOWN>'})
    all_unknown=unknown
    x=tensors(all_unknown)
    with torch.no_grad():out=head(net.encoder(x)).argmax(1).tolist()
    count=sum(j==len(known) for j in out)
    results['unseen_real_words_rejected']={'correct':count,'total':len(all_unknown),'accuracy':round(count/len(all_unknown),4)}
    per_examples['unknown_misclassified']=[{'input':w,'predicted':known[p] if p<len(known) else '<UNKNOWN>'} for w,p in zip(all_unknown,out) if p!=len(known)][:5]
    return results,per_examples

def baseline(known,unknown,seed):
    """Classify by minimal edit distance; exact ties/OOV ambiguous, threshold=1 preregistered."""
    def ed(a,b):
        dp=list(range(len(b)+1))
        for i,ch in enumerate(a,1):
            nxt=[i]+[0]*len(b)
            for j,c in enumerate(b,1):nxt[j]=min(nxt[j-1]+1,dp[j]+1,dp[j-1]+(ch!=c))
            dp=nxt
        return dp[-1]
    rng=random.Random(seed+33000); d={}
    for kind in ['clean','missing','wrong','swap','reverse']:
        samples=[corrupt(w,kind,rng) for w in known]
        predictions=[]
        for s in samples:
            ds=[ed(s,w) for w in known];m=min(ds)
            predictions.append(ds.index(m) if m<=1 and ds.count(m)==1 else len(known))
        correct=sum(a==i for i,a in enumerate(predictions))
        d[kind]={'correct':correct,'total':len(known),'accuracy':round(correct/len(known),4)}
    d['unseen_real_words_rejected']={'correct':sum(min(ed(w,k) for k in known)>1 for w in unknown),'total':len(unknown)}
    d['unseen_real_words_rejected']['accuracy']=round(d['unseen_real_words_rejected']['correct']/len(unknown),4)
    return d

def run(seed,root,stage1_steps=400,stage2_steps=400):
    st=time.time();known,unknown_train,unknown_dev,unknown_test=corpus(seed)
    net,score=fit_stage1(known,seed,stage1_steps)
    original=fingerprint(net)
    head,source_hash=fit_stage2(net,known,unknown_train,seed,stage2_steps)
    assert original==source_hash==fingerprint(net)
    result,errors=exam(net,head,known,unknown_test,seed)
    base=baseline(known,unknown_test,seed)
    out=root/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':net.state_dict(),'vocab':known,'seed':seed,'frozen_source_sha256':source_hash,'scope':'surrogate NOT E105'},out/'frozen_source.pt')
    torch.save({'state_dict':head.state_dict(),'seed':seed,'source_sha256':source_hash,'scope':'surrogate NOT E105'},out/'frozen_head.pt')
    # Rehydrate checkpoints and recompute exact hash.
    payload=torch.load(out/'frozen_source.pt',weights_only=True)
    restored=LexicalStage(len(payload['vocab']));restored.load_state_dict(payload['state_dict'],strict=True)
    assert fingerprint(restored)==source_hash
    payload2=torch.load(out/'frozen_head.pt',weights_only=True)
    restored_head=RecognitionHead(len(known));restored_head.load_state_dict(payload2['state_dict'],strict=True)
    restored_results,_=exam(restored,restored_head,known,unknown_test,seed)
    assert restored_results==result
    rec={'seed':seed,'source_frozen_unchanged':True,'stage1_clean_recall':round(score,4),'stage1_steps':stage1_steps,'stage2_steps':stage2_steps,'new_head_parameters':sum(p.numel() for p in head.parameters()),'source_parameters':sum(p.numel() for p in net.parameters()),'known_words':len(known),'train_unknown':len(unknown_train),'test_unknown':len(unknown_test),'source_sha256':source_hash,'neural':result,'edit_distance_baseline':base,'wrong_examples':errors,'seconds':round(time.time()-st,2)}
    (out/'results.json').write_text(json.dumps(rec,indent=2))
    return rec

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='output/e106_surrogate');p.add_argument('--seeds',nargs='+',type=int,default=[1301,1302,1303]);p.add_argument('--stage1-steps',type=int,default=400);p.add_argument('--stage2-steps',type=int,default=400)
    a=p.parse_args();torch.set_num_threads(1);root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    results=[run(seed,root,a.stage1_steps,a.stage2_steps) for seed in a.seeds]
    summary={'status':'SURROGATE ONLY — NOT CONTINUATION OF E105','python':platform.python_version(),'torch':torch.__version__,'seeds':a.seeds,'results':results,'note':'Requires missing E105 archive before genuine frozen-E105 experiment can be claimed. No accepted Mentra checkpoint altered.'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    for x in results:print('seed',x['seed'],'stage1',x['stage1_clean_recall'],'neural',x['neural'],'baseline',x['edit_distance_baseline'],'s',x['seconds'])
if __name__=='__main__':main()