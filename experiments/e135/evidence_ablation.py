"""Post-primary intervention: remove supporting versus irrelevant memory records without updating weights."""
import json
import numpy as np
import torch
from e135_experiment import HERE,EvidenceNet,world,score

def study(model,worlds,threshold):
 cases=[]
 for w in worlds:
  mem=[x['text'] for x in w['sentences']]
  for e in w['entities']:
   c=w['truth'][e]
   p=score(model,[(s,e,c,0) for s in mem])
   support=int(mem.index(w['support'][e]))
   irr=next(i for i,rec in enumerate(w['sentences']) if rec['origin']!='positive' and i!=support)
   full=float(np.max(p))
   no_gold=float(np.max(np.delete(p,support)))
   no_irrel=float(np.max(np.delete(p,irr)))
   cases.append({'world':w['seed'],'entity':e,'category':c,'gold':mem[support],'max':round(full,6),'no_support':round(no_gold,6),'no_irrelevant':round(no_irrel,6),
                 'top_is_gold':int(np.argmax(p)==support),'full_accept':int(full>=threshold),'flips_without_gold':int(full>=threshold and no_gold<threshold),
                 'irrelevant_changes_decision':int((full>=threshold)!=(no_irrel>=threshold))})
 n=len(cases)
 return {'count':n,'gold_top_rate':round(sum(x['top_is_gold'] for x in cases)/n,4),'full_accept_rate':round(sum(x['full_accept'] for x in cases)/n,4),
         'removed_support_flip_rate':round(sum(x['flips_without_gold'] for x in cases)/n,4),
         'removed_irrelevant_flip_rate':round(sum(x['irrelevant_changes_decision'] for x in cases)/n,4),
         'examples':cases[:5],'errors':[x for x in cases if not x['top_is_gold']][:6]}

def main():
 results=json.loads((HERE/'RESULTS.json').read_text())
 d={'note':'Post-primary causal memory removal, no training. Baseline threshold fixed on validation, no changes.'}
 for seed in [41,42,43]:
  m=EvidenceNet(True);m.load_state_dict(torch.load(HERE/f'ordered_neural_seed{seed}.pt',weights_only=True));m.eval()
  t=results['runs'][str(seed)]['ordered_neural']['threshold']
  d[str(seed)]={
    'known':study(m,[world(38000+i,False) for i in range(18)],t),
    'unseen':study(m,[world(39000+i,True) for i in range(18)],t)
  }
 (HERE/'ABLATION.json').write_text(json.dumps(d,indent=2))
 for seed in [41,42,43]:
  for k in ['known','unseen']:
   row=d[str(seed)][k]
   print(seed,k,{kk:vv for kk,vv in row.items() if kk not in ['examples','errors']})

if __name__=='__main__':main()