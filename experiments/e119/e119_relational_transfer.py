"""E119: teach entity->action/part, freeze, transfer to missing-word prompts.

Two new learnable modules; older E118 model fully frozen. Narrow experiment:
relational retrieval for taught entity-relation pairs, not discovering semantics.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from e119_data import (ENTITIES, VALUES, FACT_MAP, RELATIONS, UNKNOWN_EDGES, FACTS,
                       train_facts, rows, sanity, fingerprint_data, PROMPT_TEST,
                       PROMPT_TRAIN, PROMPT_DEV)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mentra_e118'))
from e118_contextual_cloze import load_full_lineage, ContextReranker, fingerprint, signature, old_snapshot, assert_equal_snapshots
SEEDS=(1301,1302,1303)
EIDX={x:i for i,x in enumerate(ENTITIES)}
VIDX={x:i for i,x in enumerate(VALUES)}
RIDX={'action':0,'part':1}
KNOWN_FACTS=frozenset((e,r) for e,r,_ in train_facts())

class RelationshipMemory(nn.Module):
    def __init__(self):
        super().__init__();self.entities=nn.Embedding(len(ENTITIES),48)
        self.relations=nn.Embedding(2,16)
        self.decoder=nn.Sequential(nn.Linear(64,128),nn.Tanh(),nn.Linear(128,len(VALUES)))
    def forward(self,entity_index,relation_index):
        h=torch.cat([self.entities(entity_index),self.relations(relation_index)],-1)
        return self.decoder(h)

class CueHead(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,48),nn.Tanh(),nn.Linear(48,2))
    def forward(self,x):return self.net(x)


def facts_tensors(facts):
    return (torch.tensor([EIDX[e] for e,r,v in facts]),
            torch.tensor([RIDX[r] for e,r,v in facts]),
            torch.tensor([VIDX[v] for e,r,v in facts]))


def train_memory(seed,steps=650):
    torch.set_num_threads(1);torch.manual_seed(seed+11900)
    facts=train_facts();t=facts_tensors(facts)
    model=RelationshipMemory();opt=torch.optim.AdamW(model.parameters(),lr=.026,weight_decay=.0005)
    best=0;best_step=0
    for step in range(1,steps+1):
        ids=torch.randperm(len(facts))[:64];logits=model(t[0][ids],t[1][ids]);loss=F.cross_entropy(logits,t[2][ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%25==0:
            with torch.no_grad():hit=int((model(t[0],t[1]).argmax(-1)==t[2]).sum())
            if hit>best:best=hit;best_step=step
    model.eval().requires_grad_(False)
    with torch.no_grad():
        predictions=model(t[0],t[1]).argmax(-1);hit=int((predictions==t[2]).sum())
        held=[(e,r,FACT_MAP[(e,r)]) for e,r in sorted(UNKNOWN_EDGES)]
        a,b,c=facts_tensors(held);unseen_preds=model(a,b).argmax(-1)
        wrong_raw=[dict(entity=e,relation=r,expected=v,predicted=VALUES[int(ix)]) for (e,r,v),ix in zip(held,unseen_preds)]
    return model,dict(train_correct=hit,train_total=len(facts),unseen_relation_edges_correct=sum(x['expected']==x['predicted'] for x in wrong_raw),
                      unseen_relation_edges_total=len(wrong_raw),unseen_relation_predictions=wrong_raw,best_step=best_step,
                      trainable_parameters=sum(x.numel() for x in model.parameters()))


def retrieve(mem,entities,relation):
    """Read-only retrieval from model, NOT a direct dictionary lookup."""
    ent=torch.tensor([EIDX[e] for e in entities]);rel=torch.tensor([RIDX[relation]]*len(entities))
    with torch.no_grad():return [VALUES[i] for i in mem(ent,rel).argmax(-1).tolist()]


def remove_entity(prompt,entity):
    # Entity extracted by an exact known-word parser; remove it from context
    # so heldout entity spellings cannot become cue shortcuts.
    pat=r'\b'+re.escape(entity)+r'\b'
    s,n=re.subn(pat,' SUBJECT ',prompt,flags=re.IGNORECASE)
    if n!=1:raise ValueError(('subject mention count',prompt,entity,n))
    return s.replace('[MASK]',' MISSING ').lower()


def vec_fit(rows_train):
    vec=TfidfVectorizer(ngram_range=(1,2),lowercase=True,sublinear_tf=True,
                        token_pattern=r'(?u)\b[a-z]{2,}\b')
    vec.fit([remove_entity(r['prompt'],r['entity']) for r in rows_train]);return vec


def features(vec,items):
    return torch.from_numpy(vec.transform([remove_entity(r['prompt'],r['entity']) for r in items]).toarray().astype(np.float32))


def train_cue(seed,vec,train_items,dev_items,steps=350):
    torch.manual_seed(seed+22019);random.seed(seed+22119)
    x=features(vec,train_items);y=torch.tensor([RIDX[r['relation']] for r in train_items]);
    dx=features(vec,dev_items);dy=torch.tensor([RIDX[r['relation']] for r in dev_items]);
    head=CueHead(x.shape[1]);opt=torch.optim.AdamW(head.parameters(),lr=.015,weight_decay=.005)
    best=-1;state=None;stepbest=None
    for step in range(1,steps+1):
        head.train();ix=torch.randint(0,len(train_items),(48,));loss=F.cross_entropy(head(x[ix]),y[ix]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%20==0:
            head.eval()
            with torch.no_grad():n=int((head(dx).argmax(-1)==dy).sum())
            if n>best:best=n;state=copy.deepcopy(head.state_dict());stepbest=step
    head.load_state_dict(state);head.eval().requires_grad_(False)
    return head,dict(best_dev=best,selected_step=stepbest,trainable_parameters=sum(p.numel() for p in head.parameters()))


def eval_transfer(memory,head,vec,items,shuffle_memory=False):
    x=features(vec,items)
    with torch.no_grad():pred=head(x).argmax(-1).tolist()
    out=[]
    for i,(r,j) in enumerate(zip(items,pred)):
        entity=r['entity'];relation=RELATIONS[j]
        # The optional shuffle is a causal check: same cue predictions, WRONG
        # entity identity in the frozen relationship retrieval stage.
        source_entity=(ENTITIES[(EIDX[entity]+11)%len(ENTITIES)] if shuffle_memory else entity)
        key=(source_entity,relation)
        if key not in KNOWN_FACTS:
            predicted=None
        else:
            predicted=retrieve(memory,[source_entity],relation)[0]
        out.append(dict(prompt=r['prompt'],entity=entity,selected_relation=relation,
                        expected_relation=r['relation'],expected=r['answer'],predicted=predicted,
                        correct=predicted==r['answer'],relation_correct=(relation==r['relation'])))
    return dict(correct=sum(r['correct'] for r in out),total=len(out),
                relation_correct=sum(r['relation_correct'] for r in out),
                predictions=out)


def baseline_tfidf(vec,train,items,mem):
    baseline=LogisticRegression(C=5,max_iter=1000,random_state=119)
    baseline.fit(vec.transform([remove_entity(r['prompt'],r['entity']) for r in train]),[r['relation'] for r in train]);
    pred=baseline.predict(vec.transform([remove_entity(r['prompt'],r['entity']) for r in items]))
    ans=[retrieve(mem,[r['entity']],rel)[0] if (r['entity'],rel) in KNOWN_FACTS else None for r,rel in zip(items,pred)]
    return dict(correct=sum(v==r['answer'] for v,r in zip(ans,items)),total=len(items),
                relation_correct=sum(v==r['relation'] for v,r in zip(pred,items)))


def baseline_direct_text(vec,train,test):
    # Comparison: train a text-to-answer classifier using the SAME Stage-B
    # teaching sentences, with no access to frozen relational memory.
    lr=LogisticRegression(C=3,max_iter=1000,random_state=119)
    lr.fit(vec.transform([remove_entity(r['prompt'],r['entity']) for r in train]),[r['answer'] for r in train]);
    predicted=lr.predict(vec.transform([remove_entity(r['prompt'],r['entity']) for r in test]))
    return dict(correct=sum(p==r['answer'] for p,r in zip(predicted,test)),total=len(test))


def load_frozen_e118(seed):
    parents,modules,bank,known=load_full_lineage(seed)
    ckpt=torch.load(ROOT/'mentra_e118'/'results'/f'seed_{seed}'/'context_only.pt',weights_only=True,map_location='cpu')
    model=ContextReranker(ckpt['state_dict']['semantic.0.weight'].shape[1],False)
    model.load_state_dict(ckpt['state_dict'],strict=True)
    if fingerprint(model)!=ckpt['model_fingerprint']:raise ValueError('E118 contextual head changed')
    model.eval().requires_grad_(False)
    modules['e118_context_head']=model
    return parents,modules,known


def train_seed(seed,steps_memory=650,steps_cue=350):
    torch.set_num_threads(1)
    parents,old,known=load_frozen_e118(seed)
    old_hash=signature(old);before=old_snapshot(parents,known)
    memory,stageA=train_memory(seed,steps_memory)
    assert stageA['train_correct']==stageA['train_total'],stageA
    frozen_mem_hash=fingerprint(memory)
    train=rows('train');dev=rows('dev');para=rows('paraphrase');new=rows('novel_cue')
    vec=vec_fit(train)
    cue,stageB=train_cue(seed,vec,train,dev,steps_cue)
    assert fingerprint(memory)==frozen_mem_hash
    ret={split:eval_transfer(memory,cue,vec,items) for split,items in [('train',train),('dev',dev),('paraphrase',para),('novel_cue',new)]}
    ret['relation_shuffled_paraphrase']=eval_transfer(memory,cue,vec,para,True)
    baselines={
      'tfidf_relation':{x:baseline_tfidf(vec,train,items,memory) for x,items in [('paraphrase',para),('novel_cue',new)]},
      'direct_context_no_memory':{x:baseline_direct_text(vec,train,items) for x,items in [('paraphrase',para),('novel_cue',new)]},
      'majority_action':{x:{'correct':sum(r['relation']=='action' and retrieve(memory,[r['entity']],'action')[0]==r['answer'] for r in items),'total':len(items)} for x,items in [('paraphrase',para),('novel_cue',new)]},
      'explicit_relation_lexicon_oracle':{x:{'correct':sum((r['entity'],r['relation']) in KNOWN_FACTS and FACT_MAP[(r['entity'],r['relation'])]==r['answer'] for r in items),'total':len(items)} for x,items in [('paraphrase',para),('novel_cue',new)]}
    }
    after=signature(old);assert old_hash==after
    assert_equal_snapshots(before,old_snapshot(parents,known))
    assert all(not p.requires_grad for m in old.values() for p in m.parameters())
    assert all(not p.requires_grad for p in memory.parameters())
    out=HERE/'results'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    import pickle
    with (out/'cue_vectorizer.pkl').open('wb') as f:pickle.dump(vec,f)
    for name,model in [('relationship_memory',memory),('cue_head',cue)]:
        ck={'experiment':'E119_RESEARCH_ONLY','seed':seed,'name':name,'fingerprint':fingerprint(model),
            'dataset_sha256':fingerprint_data(),'old_signatures':old_hash,'state_dict':model.state_dict()}
        torch.save(ck,out/f'{name}.pt')
        check=torch.load(out/f'{name}.pt',weights_only=True)
        assert check['fingerprint']==fingerprint(model)
    stats=dict(seed=seed,old_params=sum(p.numel() for m in old.values() for p in m.parameters()),
               old_fingerprints_unchanged=True,old_outputs_unchanged=True,
               old_fingerprints=old_hash,stageA=stageA,stageB=stageB,
               memory_fingerprint=fingerprint(memory),cue_fingerprint=fingerprint(cue),
               evaluation=ret,baselines=baselines)
    (out/'report.json').write_text(json.dumps(stats,indent=2))
    return stats


def run(steps_memory=650,steps_cue=350):
    sanity();start=time.time();result={}
    for seed in SEEDS:
        z=train_seed(seed,steps_memory,steps_cue);result[str(seed)]=z
        print('seed',seed,'facts',z['stageA']['train_correct'],'withheld facts',z['stageA']['unseen_relation_edges_correct'],
              'new templates',z['evaluation']['paraphrase']['correct'],'new cues',z['evaluation']['novel_cue']['correct'],
              'tfidf',z['baselines']['tfidf_relation']['novel_cue']['correct'],flush=True)
    aggregate={name:{part:{'correct':sum(result[str(s)]['evaluation'][part]['correct'] for s in SEEDS),
                            'total':sum(result[str(s)]['evaluation'][part]['total'] for s in SEEDS)} for part in ('train','dev','paraphrase','novel_cue','relation_shuffled_paraphrase')} for name in ['learned_transfer']}
    aggregate['tfidf_baseline']={part:{'correct':sum(result[str(s)]['baselines']['tfidf_relation'][part]['correct'] for s in SEEDS),
                                         'total':sum(result[str(s)]['baselines']['tfidf_relation'][part]['total'] for s in SEEDS)} for part in ('paraphrase','novel_cue')}
    aggregate['context_only_baseline']={part:{'correct':sum(result[str(s)]['baselines']['direct_context_no_memory'][part]['correct'] for s in SEEDS),
                                         'total':sum(result[str(s)]['baselines']['direct_context_no_memory'][part]['total'] for s in SEEDS)} for part in ('paraphrase','novel_cue')}
    summary={'experiment':'E119_RELATIONSHIP_TRANSFER_RESEARCH_ONLY','data_sha256':fingerprint_data(),
             'dataset_counts':sanity(),'training_facts':len(train_facts()),'unlearned_edges':len(UNKNOWN_EDGES),
             'unique_test_sentences':len(rows('paraphrase'))+len(rows('novel_cue')),
             'aggregate':aggregate,'stageA':{str(s):result[str(s)]['stageA'] for s in SEEDS},
             'stageB':{str(s):result[str(s)]['stageB'] for s in SEEDS},
             'old_parameters':{str(s):result[str(s)]['old_params'] for s in SEEDS},
             'duration_seconds':round(time.time()-start,2),
             'limitations':'All downstream test relation facts were explicitly taught to memory in stage A; no novel facts or real-world understanding demonstrated. Manual prompts and controls. Repeated same 56 test sentences across three seeds, not 168 independent items.'}
    (HERE/'results'/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({'aggregate':aggregate,'seconds':summary['duration_seconds']},indent=2));return summary

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--steps-memory',type=int,default=650);a.add_argument('--steps-cue',type=int,default=350)
    v=a.parse_args();run(v.steps_memory,v.steps_cue)