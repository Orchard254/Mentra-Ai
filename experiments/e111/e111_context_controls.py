"""E111 controls: new trainable lexical context head vs frozen E106 fusion.
All vocabulary extraction fits *training sentences only*, never heldout prompts.
No prior model weights are optimized; fusion observes read-only word vectors.
"""
import json, random, copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from e111_missing_word import (TRAIN,DEV,TEST,WORDS,load_e110_parent,tokenize_sentence,tokenize_word,
                                fingerprint,sha_file,targets)

HERE=Path(__file__).resolve().parent
DATA={'train':TRAIN,'dev':DEV,'test':TEST}

def fit_lexical_vectorizer():
    vect=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    x=vect.fit_transform([s.replace('[MASK]','') for s,w in TRAIN])
    feats={'train':torch.tensor(x.toarray(),dtype=torch.float32)}
    for name in ('dev','test'):
        feats[name]=torch.tensor(vect.transform([s.replace('[MASK]','') for s,w in DATA[name]]).toarray(),dtype=torch.float32)
    return vect,feats


def frozen_context(source,rows):
    texts=[tokenize_sentence(s) for s,_ in rows]
    toks=[[z for z in line if z!='[MASK]'] for line in texts]
    x=[tokenize_word(s) for line in toks for s in line]
    with torch.no_grad():
        reps=source.encoder(torch.tensor(x,dtype=torch.long))
    means=[];offset=0
    for line in toks:
        means.append(reps[offset:offset+len(line)].mean(0));offset+=len(line)
    assert offset==len(x)
    return torch.stack(means)


class FusionHead(nn.Module):
    def __init__(self,vocab_size,use_old):
        super().__init__()
        self.lex=nn.Linear(vocab_size,len(WORDS))
        self.use_old=use_old
        if use_old: self.old=nn.Linear(64,len(WORDS),bias=False)
    def forward(self,tf,old):
        x=self.lex(tf)
        if self.use_old: x=x+self.old(old)
        return x


def train_one(seed,source,features,use_old,steps=950):
    torch.manual_seed(seed+30000+(7 if use_old else 0));rng=random.Random(seed+998)
    head=FusionHead(features['train'][0].shape[1],use_old)
    opt=torch.optim.AdamW(head.parameters(),lr=.02,weight_decay=.02)
    train,old=features['train'];dev,devold=features['dev'];target=targets(TRAIN);dt=targets(DEV)
    best=-1;best_state=None;step_selected=0;before=fingerprint(head)
    for step in range(steps):
        picks=torch.tensor([rng.randrange(len(target)) for _ in range(64)])
        head.train();out=head(train[picks],old[picks]);loss=F.cross_entropy(out,target[picks])
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%25==0:
            head.eval()
            with torch.no_grad():score=int((head(dev,devold).argmax(-1)==dt).sum())
            if score>best:
                best=score;best_state=copy.deepcopy(head.state_dict());step_selected=step+1
    assert fingerprint(head)!=before
    head.load_state_dict(best_state);head.eval();head.requires_grad_(False)
    return head,{'best_dev':best,'step':step_selected,'steps':steps,'param_count':sum(p.numel() for p in head.parameters())}


def exam(head,features,part):
    x,old=features[part]
    with torch.no_grad():ids=head(x,old).argmax(-1).tolist()
    preds=[WORDS[i] for i in ids];data=DATA[part]
    return {'correct':sum(a==y for a,(_,y) in zip(preds,data)),'total':len(data),
            'mistakes':[{'sentence':s,'expected':y,'predicted':p} for (s,y),p in zip(data,preds) if y!=p]}


def run(seed,output_dir=None):
    torch.set_num_threads(1)
    parents,hashes,files,known=load_e110_parent(seed);source=parents[0]
    before={k:fingerprint(p) for k,p in zip(['source','recognizer','pos','reverse','router'],parents)}
    vec,tfs=fit_lexical_vectorizer()
    features={}
    for k,rows in DATA.items():features[k]=(tfs[k],frozen_context(source,rows))
    arms={};heads={}
    for use_old in (False,True):
        name='lexical_plus_frozen_e106' if use_old else 'lexical_only'
        head,stats=train_one(seed,source,features,use_old)
        heads[name]=head
        arms[name]={'training':stats,**{part:exam(head,features,part) for part in DATA},'head_hash':fingerprint(head)}
    assert before=={k:fingerprint(p) for k,p in zip(['source','recognizer','pos','reverse','router'],parents)}
    assert all(not p.requires_grad for m in parents for p in m.parameters())
    d=Path(output_dir or HERE/'results')/f'seed_{seed}';d.mkdir(exist_ok=True,parents=True)
    for name,head in heads.items():
        torch.save({'scope':'E111 control; native frozen E110 source','seed':seed,'parent_hashes':hashes,
                    'head_hash':fingerprint(head),'vectorizer_vocabulary':vec.vocabulary_,
                    'vectorizer_idf':list(map(float,vec.idf_)),
                    'state_dict':head.state_dict(),'use_old':name!='lexical_only'},d/f'{name}.pt')
    return arms

if __name__=='__main__':
 for seed in (1301,1302,1303):
    d=run(seed);print(json.dumps({'seed':seed,'arms':{k:{s:v[s]['correct'] for s in ('train','dev','test')} for k,v in d.items()}},indent=2))
    Path(HERE/'results'/f'seed_{seed}'/'context_controls.json').write_text(json.dumps(d,indent=2))