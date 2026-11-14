"""Strong control: repeated applications of the *frozen E120* matcher, without E121 training.
It handles only E120's existing two relation types; E121's expanded four-type
battery is beyond this old scorer's representation.
"""
import json,torch
from e121_two_rel_prototype import make_batch as mk2
from e121_multihop import prepare_source,TEST_ALIASES,HOLDOUT_IN_FAMILY,HERE,DIM
from e121_controls import symbolic_exact

def compare(seed,depth=5,n=12,batches=6,bs=48):
 source,prior,pr=prepare_source(seed)
 cor=total=0
 for j in range(batches):
  c=mk2(source,TEST_ALIASES,seed*19+depth*777+j*31,bs,depth,n=n)
  assert torch.all(symbolic_exact(c)==c['target'])
  q=c['query'];k=c['nodevec'].gather(1,c['src'][:,:,None].expand(-1,-1,DIM))
  val=c['nodevec'].gather(1,c['dst'][:,:,None].expand(-1,-1,DIM))
  with torch.no_grad():
   for h in range(depth):
    w=prior(q,c['request'][:,h],k,c['rel']).softmax(-1)
    q=torch.nn.functional.normalize((w[:,:,None]*val).sum(1),dim=-1)
   probs=torch.zeros((bs,n)).scatter_add(1,c['dst'],w)
  cor+=int((probs.argmax(-1)==c['target']).sum());total+=bs
 return dict(seed=seed,depth=depth,nodes=n,correct=cor,total=total)

if __name__=='__main__':
 torch.set_num_threads(1)
 rows=[compare(seed,d,n) for seed in (1301,1302,1303) for n in (12,24,48) for d in (2,3,4,5,8)]
 (HERE/'results'/'legacy_e120_control.json').write_text(json.dumps({'disclosure':'frozen E120 scorer iterated using explicitly supplied loop; same two predicates as E120; not a trained E121 gate','cases':rows},indent=2))
 for n in (12,24,48):
  for d in (2,3,4,5,8):
   rs=[x for x in rows if x['depth']==d and x['nodes']==n]
   print(n,d,sum(x['correct'] for x in rs),'/',sum(x['total'] for x in rs))