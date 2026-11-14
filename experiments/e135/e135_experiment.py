"""E135: explicit evidence selection and context pruning with transparent, synthetic premises.

This is an independent supervised toy model; it is not the official Mentra Academy model.
See PROTOCOL.md for limitations and preregistered comparisons.
"""
from __future__ import annotations
import collections, hashlib, json, random, re, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent

POS=[
 'the {e} is a type of {c}',
 '{e} belongs to the {c} category',
 'the category of {e} is {c}',
 '{e} is classified as {c}',
 'a {e} is one of the {c}',
 'the {c} group includes {e}',
]
POS_HELD=[
 '{e} is a member of the {c} family',
 'the {c} family contains the {e}',
]
NEG=[
 'the {e} is not a type of {c}',
 'the {c} is a type of {e}',
 'the {e} is next to the {c} category',
 'a sign for {c} stands near {e}',
 'someone wrote {c} next to {e}',
 'the {e} looks like {c}',
 'the {e} is a type of {other}',
 'the {e} belongs to the {other} category',
 'the {other} group includes {e}',
 'the {e} is not classified as {c}',
]
FILLERS=[('', ''),('today', ''),('in the report', ''),('according to the notes', ''),('', 'in this document'),('', 'as recorded'),('yesterday', 'as recorded'),('in our records', 'at present')]
OTHER=[
 'the {e} is near the {c} poster',
 'the word {c} appeared beside the name {e}',
 'a photograph of {c} was next to {e}',
 '{e} can be found near the {c} sign',
 'somebody mentioned {c} and {e} together',
]
WORD_RE=re.compile(r'[a-z]+')

def tok(s):return WORD_RE.findall(s.lower())
def stable_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def invented(rng,used):
 while True:
  s=''.join(rng.choice('abcdefghijklmnpqrstuvwxyz') for _ in range(7))
  if s not in used:used.add(s);return s

def wrap(rng,s):
 a,b=rng.choice(FILLERS)
 return ' '.join(x for x in (a,s,b) if x)

def grammar_vocab():
 words={'<pad>','<unk>','<name>'}
 for template in POS+NEG+OTHER+POS_HELD+[x for pair in FILLERS for x in pair]:
  words.update(t for t in tok(template) if t not in {'e','c','other'})
 v=['<pad>','<unk>','<name>']+sorted(words-{'<pad>','<unk>','<name>'})
 return {w:i for i,w in enumerate(v)}
VOCAB=grammar_vocab()
MAXLEN=24

def encode(sentence,entity,category):
 t=tok(sentence)[:MAXLEN]
 wids=[];flags=[]
 for w in t:
  role=1 if w==entity else (2 if w==category else 0)
  wids.append(VOCAB.get(w,VOCAB['<name>']) if role or w not in VOCAB else VOCAB[w]);flags.append(role)
 # unused unknown names get generic <name> (also for query counterpart)
 return wids,flags

def collate(rows):
 n=len(rows);a=torch.zeros((n,MAXLEN),dtype=torch.long);r=torch.zeros((n,MAXLEN),dtype=torch.long);m=torch.zeros((n,MAXLEN),dtype=torch.bool)
 for i,(sentence,e,c,*_) in enumerate(rows):
  ids,roles=encode(sentence,e,c); L=len(ids)
  a[i,:L]=torch.tensor(ids);r[i,:L]=torch.tensor(roles);m[i,:L]=1
 return a,r,m

def make_training_pool(seed=701,n=16000):
 rng=random.Random(seed);used=set()
 entities=[invented(rng,used) for _ in range(600)]
 cats=[invented(rng,used) for _ in range(130)]
 rows=[]
 for j in range(n):
  e=rng.choice(entities);c=rng.choice(cats);other=rng.choice(cats)
  while other==c:other=rng.choice(cats)
  truth=rng.random() <0.50
  if truth:
   s=rng.choice(POS).format(e=e,c=c,other=other)
   # Purposely create wrong-identity examples with otherwise grammatical positive evidence.
   if rng.random()<.35:
    if rng.random()<.5:
     qe=rng.choice(entities)
     while qe==e:qe=rng.choice(entities)
     qc=c
    else:qe=e;qc=other
    y=0
   else:qe=e;qc=c;y=1
  else:
   s=rng.choice(NEG).format(e=e,c=c,other=other)
   qe=e;qc=c;y=0
  rows.append((wrap(rng,s),qe,qc,y))
 return rows

class EvidenceNet(nn.Module):
 def __init__(self,ordered=True,emb=24,hidden=32):
  super().__init__();self.ordered=ordered
  self.words=nn.Embedding(len(VOCAB),emb,padding_idx=0)
  self.roles=nn.Embedding(3,8,padding_idx=0)
  if ordered:
   self.encoder=nn.GRU(emb+8,hidden,batch_first=True,bidirectional=True)
   input_dim=hidden*2
  else:input_dim=emb+8
  self.out=nn.Sequential(nn.Linear(input_dim,48),nn.ReLU(),nn.Linear(48,1))
 def forward(self,ids,roles,mask):
  z=torch.cat([self.words(ids),self.roles(roles)],-1)
  if self.ordered:
   lengths=mask.sum(1).cpu()
   packed=nn.utils.rnn.pack_padded_sequence(z,lengths,batch_first=True,enforce_sorted=False)
   _,h=self.encoder(packed)
   pooled=torch.cat([h[-2],h[-1]],-1)
  else:
   pooled=(z*mask[:,:,None]).sum(1)/mask.sum(1)[:,None].clamp(min=1)
  return self.out(pooled).squeeze(-1)

def train(seed,ordered,pool,steps=1600,batch_size=96):
 torch.manual_seed(seed);torch.set_num_threads(2)
 rng=np.random.default_rng(seed*197+88)
 model=EvidenceNet(ordered)
 opt=torch.optim.Adam(model.parameters(),lr=.002)
 hist=[]
 start=time.monotonic()
 for step in range(steps):
  inds=rng.integers(len(pool),size=batch_size)
  batch=[pool[i] for i in inds]
  x,r,m=collate(batch)
  logits=model(x,r,m)
  y=torch.tensor([row[3] for row in batch],dtype=torch.float32)
  loss=F.binary_cross_entropy_with_logits(logits,y)
  opt.zero_grad();loss.backward();opt.step()
  if (step+1)%400==0:hist.append({'step':step+1,'loss':round(float(loss.item()),5),'elapsed_sec':round(time.monotonic()-start,1)})
 return model,hist

@torch.no_grad()
def score(model,rows,batch_size=256):
 model.eval();out=[]
 for start in range(0,len(rows),batch_size):
  xs=collate(rows[start:start+batch_size]);p=torch.sigmoid(model(*xs)).numpy();out.extend(p.tolist())
 return np.array(out)

# Original entities and classes in each test world are novel and held out from the training pool.
def world(seed,held=False):
 rng=random.Random(seed);used=set();es=[invented(rng,used) for _ in range(9)];cs=[invented(rng,used) for _ in range(3)]
 truth={e:cs[i%3] for i,e in enumerate(es)}
 rows=[];positive_sources={};support_template={}
 for e in es:
  c=truth[e]
  temp=rng.choice(POS_HELD if held else POS)
  sp=wrap(rng,temp.format(e=e,c=c));positive_sources[e]=sp;support_template[e]=temp
  rows.append({'text':sp,'origin':'positive','entity':e,'category':c})
  others=[x for x in cs if x!=c]
  for wrong in others:
   neg=rng.choice(['the {e} is not a type of {c}','the {e} is next to the {c} category','a sign for {c} stands near {e}','the {c} is a type of {e}','the {e} is not classified as {c}']).format(e=e,c=wrong)
   rows.append({'text':wrap(rng,neg),'origin':'negative','entity':e,'category':wrong})
  for _ in range(2):
   wrong=rng.choice(others)
   d=rng.choice(OTHER).format(e=e,c=wrong)
   rows.append({'text':wrap(rng,d),'origin':'distractor','entity':e,'category':wrong})
  # Add an unrelated 'animal-type' style filler for known/unknown entity from another name
  oe=rng.choice([x for x in es if x!=e]); oc=rng.choice(cs)
  rows.append({'text':wrap(rng,rng.choice(OTHER).format(e=oe,c=oc)),'origin':'distractor','entity':oe,'category':oc})
 rng.shuffle(rows)
 return {'entities':es,'categories':cs,'truth':truth,'sentences':rows,'support':positive_sources,'seed':seed,'held':held,'support_template':support_template}

def pair_set(seed=19001,n=4500,held=False):
 """Held-out invented names, direct evidence labels; isolated from train pool."""
 rng=random.Random(seed);used=set();es=[invented(rng,used) for _ in range(450)];cs=[invented(rng,used) for _ in range(90)]
 rows=[]
 for _ in range(n):
  e=rng.choice(es);c=rng.choice(cs);other=rng.choice(cs)
  while other==c:other=rng.choice(cs)
  yes=rng.random()<.5
  if yes:
   template=rng.choice(POS_HELD if held else POS)
   s=template.format(e=e,c=c,other=other)
   if rng.random()<.25:
    if rng.random()<.5:qe=rng.choice(es);qc=c
    else:qe=e;qc=other
    y=int(qe==e and qc==c)
   else:qe=e;qc=c;y=1
  else:
   s=rng.choice(NEG).format(e=e,c=c,other=other);qe=e;qc=c;y=0
  rows.append((wrap(rng,s),qe,qc,y))
 return rows

def conf(y,p,threshold):
 y=np.asarray(y,dtype=bool);pred=np.asarray(p)>=threshold
 tp=int(np.sum(pred&y));fp=int(np.sum(pred&~y));fn=int(np.sum(~pred&y));tn=int(np.sum(~pred&~y))
 pr=tp/max(1,tp+fp);rec=tp/max(1,tp+fn)
 return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':round(pr,4),'recall':round(rec,4),'f1':round(2*pr*rec/max(1e-9,pr+rec),4),'accuracy':round((tp+tn)/len(y),4)}

def best_threshold(labels,prob):
 out=[]
 for threshold in np.arange(.20,.991,.02):
  m=conf(labels,prob,threshold);out.append((m['f1'],-m['fp'],float(threshold)))
 return round(max(out)[2],2)

def lexical_score(sentence,e,c):
 words=set(tok(sentence))
 return float(e in words and c in words)

def rules_score(sentence,e,c):
 """Explicit supervised grammar baseline, only known positive templates, no negation handling from learning."""
 s=' '.join(tok(sentence))
 # Only exact positive substrings (safe from 'not a type' after actual e)
 base=[f'{e} is a type of {c}',f'{e} belongs to the {c} category',f'the category of {e} is {c}',f'{e} is classified as {c}',f'a {e} is one of the {c}',f'the {c} group includes {e}']
 return float(any(f in s for f in base))

def world_eval(model,worlds,threshold,method='neural'):
 all_queries=[];evidence=[];labels=[];top_meta=[];n_relevant_top=0;retrieval_count=0
 # include query-matched and non-matched evidence, infer members for each category
 for w in worlds:
  for c in w['categories']:
   for e in w['entities']:
    labels.append(int(w['truth'][e]==c))
    evidence.extend((r['text'],e,c,0) for r in w['sentences'])
    all_queries.append((w['seed'],e,c,len(w['sentences']),w))
 if method=='neural':
  scores=score(model,evidence)
 elif method=='lexical':scores=np.array([lexical_score(s,e,c) for s,e,c,_ in evidence])
 elif method=='rules':scores=np.array([rules_score(s,e,c) for s,e,c,_ in evidence])
 else:raise ValueError(method)
 preds=[];start=0;errors=[];success=[]
 for seed,e,c,n,w in all_queries:
  sub=scores[start:start+n];start+=n
  ix=int(np.argmax(sub));p=float(sub[ix]);best=w['sentences'][ix]
  expected=int(w['truth'][e]==c); pred=int(p>=threshold)
  preds.append(p)
  if expected:
   retrieval_count+=1;n_relevant_top+=int(best['text']==w['support'][e])
  rec={'world_seed':seed,'entity':e,'category':c,'actual':expected,'predicted':pred,'score':round(p,5),'top_evidence':best['text'],'top_origin':best['origin'],'gold_evidence':w['support'][e] if expected else None,'top_three':[{'sentence':w['sentences'][int(i)]['text'],'score':round(float(sub[int(i)]),4),'origin':w['sentences'][int(i)]['origin']} for i in np.argsort(sub)[-3:][::-1]]}
  if pred!=expected:
   if len(errors)<150:errors.append(rec)
  elif len(success)<35:success.append(rec)
 m=conf(labels,preds,threshold)
 m['top_evidence_recall']=round(n_relevant_top/max(1,retrieval_count),4)
 m['num_worlds']=len(worlds);m['num_queries']=len(all_queries)
 return m,errors,success

def counterfactual(model,seed=991):
 rng=random.Random(seed);used=set();e=invented(rng,used);c=invented(rng,used)
 pairs=[('support',f'the {e} is a type of {c}'),('negated',f'the {e} is not a type of {c}'),('reversed',f'the {c} is a type of {e}'),('irrelevant_prefix',f'according to the notes the {e} is a type of {c}'),('same_words_unrelated',f'the {e} is next to the {c} category'),('unseen_paraphrase',f'{e} is a member of the {c} family')]
 rows=[(s,e,c,0) for name,s in pairs];p=score(model,rows)
 return [{'probe':name,'sentence':s,'probability':round(float(x),5)} for (name,s),x in zip(pairs,p)]

def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=1600);parser.add_argument('--seeds',type=str,default='41,42,43');args=parser.parse_args()
 pool=make_training_pool();validation=pair_set(18001,1500,False)
 known=pair_set(19001,3000,False);ood=pair_set(19002,3000,True)
 valy=[r[3] for r in validation];knowny=[r[3] for r in known];oody=[r[3] for r in ood]
 worlds=[world(38000+i,False) for i in range(18)];heldworlds=[world(39000+i,True) for i in range(18)]
 results={'protocol':{'steps':args.steps,'seeds':args.seeds,'train_pool_size':len(pool),'train_templates':POS,'heldout_templates':POS_HELD,'worlds':len(worlds),'heldout_worlds':len(heldworlds),'test_name_overlap':False},'runs':{}}
 # Confirm train/test name separation because train random invented names; collision check
 train_names={t for r in pool for t in tok(r[0]) if len(t)==7};test_names={t for w in worlds+heldworlds for t in w['entities']+w['categories']}
 assert not (train_names & test_names), 'name leakage'
 for seed in [int(s) for s in args.seeds.split(',')]:
  results['runs'][str(seed)]={}
  for ordered in [True,False]:
   name='ordered_neural' if ordered else 'bag_neural'
   print('TRAIN',seed,name,flush=True); start=time.monotonic()
   model,hist=train(seed,ordered,pool,args.steps)
   validation_prob=score(model,validation);threshold=best_threshold(valy,validation_prob)
   k=score(model,known);o=score(model,ood)
   knownworld,errors,success=world_eval(model,worlds,threshold)
   oodworld,ood_errors,ood_success=world_eval(model,heldworlds,threshold)
   counter=counterfactual(model)
   torch.save(model.state_dict(),HERE/f'{name}_seed{seed}.pt')
   results['runs'][str(seed)][name]={
    'threshold':threshold,'validation':conf(valy,validation_prob,threshold),
    'heldout_names_known_templates':conf(knowny,k,threshold),
    'heldout_names_UNSEEN_templates':conf(oody,o,threshold),
    'world_list_known_templates':knownworld,'world_list_UNSEEN_templates':oodworld,
    'counterfactual':counter,'failures':errors[:16],'successes':success[:5],
    'ood_failures':ood_errors[:8],'history':hist,'checkpoint_sha256':stable_sha(HERE/f'{name}_seed{seed}.pt'),'train_seconds':round(time.monotonic()-start,1)
   }
   print('RESULT',seed,name,'known',knownworld,'unseen',oodworld,flush=True)
   (HERE/'RESULTS.json').write_text(json.dumps(results,indent=2))
 # nonneural methods plus oracle on same held worlds
 for met in ['lexical','rules']:
  for label,ws in [('known',worlds),('unseen',heldworlds)]:
   metrics,errors,success=world_eval(None,ws,.5,met)
   results.setdefault('nonneural',{}).setdefault(met,{})[label]={'metrics':metrics,'failures':errors[:12],'successes':success[:5]}
 (HERE/'RESULTS.json').write_text(json.dumps(results,indent=2))
 print('DONE',flush=True)

if __name__=='__main__':main()