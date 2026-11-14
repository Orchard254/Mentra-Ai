"""Post-hoc comparison: same fresh graphs for multi-hop-trained and one-hop-only.
Results are not an independent sealed exam. Dataset aliases are held out
from E121 *training* but learned by E119 before E121 began.
"""
import json,torch
from e121_multihop import SharedHop,prepare_source,make_batch,HERE,TEST_ALIASES,HOLDOUT_IN_FAMILY,fingerprint
from e121_controls import symbolic_exact

def get_models(seed):
 source,old,pr=prepare_source(seed)
 out=[]
 for suffix in ('','_onehop'):
  ck=torch.load(HERE/'results'/f'seed_{seed}{suffix}.pt',weights_only=True,map_location='cpu')
  mod=SharedHop();mod.load_state_dict(ck['state_dict']);assert fingerprint(mod)==ck['fingerprint']
  out.append(mod.eval().requires_grad_(False))
 return source,out

def compare_seed(seed,depths=(2,3,4,5,8,10),nodes=(12,24,48),bs=48,batches=6):
 source,(multi,single)=get_models(seed)
 results=[]
 for n in nodes:
  for d in depths:
   cm=cs=correct_guide=0
   for j in range(batches):
    c=make_batch(source,TEST_ALIASES,seed*99241+n*103+d*1009+j*13,bs,d,n=n)
    assert torch.equal(symbolic_exact(c),c['target'])
    with torch.no_grad():
     pm,_=multi(c);ps,_=single(c)
    cm+=int((pm.argmax(-1)==c['target']).sum())
    cs+=int((ps.argmax(-1)==c['target']).sum())
   results.append(dict(seed=seed,nodes=n,depth=d,graph_examples=bs*batches,
                       multi_hop_correct=cm,single_hop_correct=cs,symbolic_correct=bs*batches))
 return results

if __name__=='__main__':
 torch.set_num_threads(1)
 results=sum((compare_seed(s) for s in (1301,1302,1303)),[])
 (HERE/'results'/'matched.json').write_text(json.dumps({'disclosure':'Post-hoc repeated randomized graphs and E119 known lexical anchors, not independent world facts','cases':results},indent=2))
 for n in (12,24,48):
  for d in (4,5,8,10):
   q=[x for x in results if x['nodes']==n and x['depth']==d]
   print('N=',n,'D=',d,'multihop=',sum(x['multi_hop_correct'] for x in q),'/',sum(x['graph_examples'] for x in q),'singlehop=',sum(x['single_hop_correct'] for x in q),flush=True)