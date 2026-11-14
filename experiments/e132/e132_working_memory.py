"""E132 diagnostic: neural read-only working memory using *learned* context vectors.

This completes the originally protocol-described learned-embedding retrieval arm.
No training, label fitting, or threshold tuning performed on heldout data.
The initial run (RESULTS_A0.json) is retained unmodified as a preregistered ablation.
"""
from __future__ import annotations
import collections,json,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import e132_foundation as E
HERE=Path(__file__).resolve().parent

@torch.no_grad()
def repr_batch(model,x,length,at):
 batch,seq=x.shape
 pos=torch.arange(seq,device=x.device)[None,:].expand(batch,-1)
 h=model.embedding(x)+model.position(pos)
 q=model.query(h[torch.arange(batch,device=x.device),at]);score=torch.einsum('bd,bld->bl',q,model.key(h))*model.scale
 valid=(pos<length[:,None])&(pos!=at[:,None]);score=score.masked_fill(~valid,-1e8)
 a=F.softmax(score,dim=-1)
 v=torch.einsum('bl,bld->bd',a,model.value(h))
 return F.normalize(torch.cat([q,v],dim=1),p=2,dim=1)

class NeuralWorkingMemory:
 def __init__(self,model,lex,observations):
  self.model=model;self.lex=lex
  pairs=[]
  for sentence in observations:
   t=E.tokenize(sentence)
   for i,w in enumerate(t):
    if lex.ids.get(w,lex.unk)<3:continue
    a=lex.encode_words(t);a[i]=lex.mask
    pairs.append((a,i,w))
  arr=[];answers=[]
  for st in range(0,len(pairs),96):
   batch=pairs[st:st+96];ll=[len(a) for a,_,_ in batch];L=max(ll)
   aa=np.full((len(batch),L),lex.pad,np.int64)
   for j,(x,_,_) in enumerate(batch):aa[j,:len(x)]=x
   x=torch.from_numpy(aa);at=torch.tensor([m for _,m,_ in batch]);length=torch.tensor(ll)
   arr.append(repr_batch(model,x,length,at).numpy())
   answers.extend(w for _,_,w in batch)
  self.mem=np.concatenate(arr).astype(np.float32)
  self.answers=np.asarray(answers)
 @torch.no_grad()
 def predict(self,r):
  a=self.lex.encode_words(r['tokens']);a[r['mask']]=self.lex.mask
  x=torch.tensor([a],dtype=torch.long)
  q=repr_batch(self.model,x,torch.tensor([len(a)]),torch.tensor([r['mask']])).numpy()[0]
  score=self.mem@q
  top=np.argpartition(score,-min(32,len(score)))[-min(32,len(score)):]
  ranked=collections.defaultdict(float)
  for i in top:
   ranked[str(self.answers[i])]+=float(np.exp((score[i]-1)/.10))
  pred=max(ranked,key=ranked.get)
  return pred,sorted(ranked.items(),key=lambda x:-x[1])[:5]

def main():
 observations=E.build_observations();lex=E.Lexicon(observations);facts,cats=E.split_evaluation()
 E.assert_holdouts(observations,facts,cats)
 outputs=[]
 for seed in [1301,1302,1303]:
  ck=torch.load(HERE/f'seed_{seed}_neural.pt',weights_only=True)
  model=E.AttentionCloze(len(lex.words));model.load_state_dict(ck['weights']);model.eval()
  before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
  assert before==ck['fingerprint']
  mem=NeuralWorkingMemory(model,lex,observations)
  data=[]
  for r in facts+cats:
   p,_=E.score_one(model,lex,r);neural=lex.words[int(np.argmax(p))]
   wm,candidates=mem.predict(r)
   # Fusion fixed 60% neural posterior +40% closest-context vote (exploratory).
   mass=sum(v for _,v in candidates)
   voted={w:v/mass for w,v in candidates}
   combined=p.copy()*.60
   for w,v in voted.items():
    if w in lex.ids:combined[lex.ids[w]]+=.40*v
   fused=lex.words[int(np.argmax(combined))]
   data.append({'type':r['type'],'answer':r['answer'],'entity':r['entity'],
                'neural':neural,'learned_memory':wm,'fusion':fused,
                'candidate_evidence':candidates[:3] if r['type']=='category' else None})
  out={k:{t:sum(z['type']==k and z[t]==z['answer'] for z in data) for t in ['neural','learned_memory','fusion']}|{'total':sum(z['type']==k for z in data)} for k in ['fact','category']}
  assert before==hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
  outputs.append({'seed':seed,'summary':out,'category_samples':[r for r in data if r['type']=='category'],'memory_entries':len(mem.answers),'frozen_model_fingerprint':before})
  print('NEURAL MEMORY',seed,out,flush=True)
 document={'note':'Post-run diagnostic implementing the protocol-described learned embedding read-only retrieval. The original failure summary is preserved separately. Fusion 0.60/0.40 is exploratory, not qualified.',
           'outputs':outputs}
 (HERE/'RESULTS_MEMORY.json').write_text(json.dumps(document,indent=2))
if __name__=='__main__':main()