"""E138 post-result controls, frozen in POSTHOC_AUDIT_PLAN.md before execution.
This file DOES NOT tune or replace primary experiment checkpoint models.
"""
import collections, json, random, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import e138
HERE=Path(__file__).resolve().parent

def graph_baseline(train_events,trials):
    parent={}
    def root(x):
        if x not in parent:parent[x]=x
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):
        ra,rb=root(a),root(b)
        if ra!=rb:parent[rb]=ra
    for e in train_events:
        vv=e['views'];join(vv[0],vv[1]);join(vv[0],vv[2]);join(vv[1],vv[2])
    components={root(x) for x in list(parent)}
    good=unknown=ambiguous=0
    for t in trials:
        query=t['query'];opts=t['options']
        if query not in parent:unknown+=1;continue
        hits=[i for i,s in enumerate(opts) if s in parent and root(s)==root(query)]
        if len(hits)!=1:ambiguous+=1;continue
        good+=int(hits[0]==t['target'])
    return {'correct':good,'total':len(trials),'accuracy':good/len(trials),'unknown_queries':unknown,'ambiguous':ambiguous,'connected_components':len(components),'template_nodes':len(parent)}

def grammatical_negations(events,n=1200,seed=133):
    rng=random.Random(seed);by=collections.defaultdict(list)
    for e in events:by[(e['rel'],e['direction'])].append(e)
    items=[]
    for _ in range(n):
        e=rng.choice(events)
        buddy=rng.choice([z for z in by[(e['rel'],e['direction'])] if z is not e])
        query=rng.choice(e['forms']);positive=rng.choice(buddy['forms'])
        # Quote and negate an independent grammatical declarative; do not alter verb morphology.
        negative='it is not true that '+positive
        items.append({'query':query,'positive':positive,'negative':negative,'relation':e['key']})
    return items

def shuffled_train(seed,events,steps=800):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);torch.set_num_threads(2)
    vocab={'<pad>':0,'<unk>':1}
    for ev in events:
        for s in ev['forms']:
            for t in e138.lex(s):
                if t not in vocab:vocab[t]=len(vocab)
    prep=e138.BatchEncoder(vocab);model=e138.Encoder(vocab)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    rng=random.Random(3_001+seed);idx=list(range(len(events)))
    first=last=None
    for step in range(steps):
        a=[];b=[];y=[]
        for _ in range(32):
            i,j=rng.sample(idx,2)
            a.append(rng.choice(events[i]['views']));b.append(rng.choice(events[j]['views']));y.append(1.)
        for _ in range(16):
            i,j=rng.sample(idx,2)
            a.append(rng.choice(events[i]['views']));b.append(rng.choice(events[j]['views']));y.append(0.)
        for _ in range(16):
            e=events[rng.choice(idx)];p,q=rng.sample(e['views'],2)
            a.append(p);b.append(e138.swap_names(q));y.append(0.)
        z=model(prep.encode(a+b))
        loss=nn.functional.binary_cross_entropy_with_logits((z[:64]*z[64:]).sum(-1)*7-1,torch.tensor(y))
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
        if step==0:first=float(loss)
        last=float(loss)
    return model,vocab,{'first_loss':first,'last_loss':last}

def load_model(path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    model=e138.Encoder(obj['vocab']);model.load_state_dict(obj['state_dict']);return model,e138.BatchEncoder(obj['vocab'])

def main():
    train=e138.make_events(9001,90);test=e138.make_events(21102,24)
    original=e138.assemble_trials(test,1234,3000)
    graph=graph_baseline(train,original)
    st={w for e in train for w in e['views']}
    ids1=set(n for e in train for n in e['names']);ids2=set(n for e in test for n in e['names'])
    neg=grammatical_negations(test)
    audit={'non_neural_graph':graph,'primary_test_normalized_queries_seen_in_train':sum(x['query'] in st for x in original),'primary_test_questions':len(original),'train_test_identifier_overlap':len(ids1&ids2),'negation':{},'shuffled':{}}
    for seed in (17,29,41):
        model,prep=load_model(HERE/f'neural_{seed}.pt')
        strings=sorted({x for t in neg for x in (t['query'],t['positive'],t['negative'])})
        emb=e138.encode_many(model,prep,strings)
        audit['negation'][str(seed)]=e138.eval_pairs(neg,emb)
        print('correct negation',seed,audit['negation'][str(seed)]['accuracy'],flush=True)
    model,vocab,log=shuffled_train(17,train)
    p=HERE/'neural_shuffled_17.pt'
    torch.save({'state_dict':model.state_dict(),'vocab':vocab,'seed':17,'steps':800,'control':'shuffled-co-view'},p)
    prep=e138.BatchEncoder(vocab)
    ss=sorted({x for t in original for x in [t['query'],*t['options']]})
    emb=e138.encode_many(model,prep,ss)
    audit['shuffled']={'training':log,'model_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'main_test':e138.eval6(original,emb)}
    (HERE/'AUDIT.json').write_text(json.dumps(audit,indent=2))
    print('graph',graph,'shuffled',audit['shuffled']['main_test']['accuracy'],'overlap',audit['primary_test_normalized_queries_seen_in_train'],'/',len(original),flush=True)

if __name__=='__main__':main()