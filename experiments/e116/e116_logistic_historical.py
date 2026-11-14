"""Check classical control on independent historical E113 errors and nonce words."""
from e116_run_cached import *
from e114_help_router import generated_decodes
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

def run():
 torch.set_num_threads(1)
 split,*_=read_data();train,dev,test=[split[x] for x in ('train','dev','test')]
 positive=[r for r in train if r['error']];negative=[r for r in train if not r['error']];rng=random.Random(116120+1301)
 sample=positive+rng.sample(negative,len(positive)*35);rng.shuffle(sample)
 X,Y=pack(sample)
 m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=116,solver='lbfgs',class_weight={0:1,1:5}))
 m.fit(X.numpy(),Y.numpy())
 score=lambda data:m.predict_proba(pack(data)[0].numpy())[:,1]
 t,devmetrics=tune_threshold(score(dev),dev,.001)
 historical=[];nonce_summary={}
 for seed in SEEDS:
  old,_,_,known=load_parents(seed)
  source,reverse=old[0],old[3]
  _,memory,bank=load_memory(seed)
  rows=generated_decodes(['exasperation','expensively'],source,reverse,seed,aug_known=0,aug_oov=0,bank=set(bank))
  add_memory_proposals(rows,source,memory,bank)
  for r in rows:
   r['feat']=feature_from_prob(torch.tensor(r['token_probs']),r['observed']);r['error']=int(r['observed']!=r['gold'])
  for r,v in zip(rows,score(rows)):
   accepts=bool(v>=t and r['candidate'] is not None)
   historical.append({'seed':seed,'word':r['gold'],'old_answer':r['observed'],'candidate':r['candidate'],'risk':float(v),'flagged':bool(v>=t),'answer':r['candidate'] if accepts else r['observed']})
  rng=random.Random(116311);nonce=[];seen=set()
  while len(nonce)<1200:
   w=''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=rng.randint(4,12)))
   if w not in seen:nonce.append(w);seen.add(w)
  nrows=collect(seed,nonce,source,reverse)
  nonce_summary[str(seed)]=metrics_at(score(nrows),nrows,t)
  print('HIST',seed,historical[-2:],'NONCE',nonce_summary[str(seed)],flush=True)
 out=ROOT_OUT/'results'
 joblib.dump({'model':m,'threshold':t,'dev':devmetrics},out/'logistic_control.joblib')
 result={'historical':historical,'nonce':nonce_summary,'threshold':t,'dev':devmetrics,'test':metrics_at(score(test),test,t)}
 (out/'logistic_confirmation.json').write_text(json.dumps(result,indent=2))
 return result
if __name__=='__main__':run()