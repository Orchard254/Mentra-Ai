"""Save representative individual predictions with true synthetic graph paths.
Gold path is computed for audit ONLY; it is not fed into the neural model.
"""
import json,torch
from e121_multihop import (HERE,SharedHop,prepare_source,make_batch,TEST_ALIASES,
                            HOLDOUT_IN_FAMILY,REL_NAMES,fingerprint)
from e121_controls import symbolic_exact

def rows_for(seed,depth,n,bs=40):
 s,_,pro=prepare_source(seed)
 ck=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True)
 m=SharedHop();m.load_state_dict(ck['state_dict']);assert fingerprint(m)==ck['fingerprint']
 c=make_batch(s,TEST_ALIASES,seed*3921+depth*41+n,bs,depth,n=n)
 with torch.no_grad():probs,_=m(c)
 predictions=probs.argmax(-1)
 assert torch.equal(symbolic_exact(c),c['target'])
 result=[]
 for i in range(bs):
  edges={(int(c['src'][i,j]),int(c['rel'][i,j])):int(c['dst'][i,j]) for j in range(n*4)}
  node=0;path=[node]
  for rel in c['request'][i].tolist():
   node=edges[(node,int(rel))];path.append(node)
  result.append(dict(seed=seed,alias=c['alias'][i],graph_nodes=n,relation_names=[REL_NAMES[int(x)] for x in c['request'][i]],
                     path_node_indices=path,expected=int(c['target'][i]),predicted=int(predictions[i]),
                     correct=bool(predictions[i]==c['target'][i]), confidence=float(probs[i,predictions[i]]),
                     all_edges_shuffled=[dict(from_node=int(c['src'][i,j]),relation=REL_NAMES[int(c['rel'][i,j])],to_node=int(c['dst'][i,j])) for j in range(n*4)]))
 return result
if __name__=='__main__':
 torch.set_num_threads(1)
 rows=[x for seed in (1301,1302,1303) for d,n in [(4,12),(5,24),(10,48)] for x in rows_for(seed,d,n,20)]
 out=dict(disclaimer='Synthetic graph examples; entity names anchor E119 frozen vectors only, synthetic graph edges are not real-world facts.',rows=rows)
 (HERE/'results'/'case_audit.json').write_text(json.dumps(out,indent=2))
 print('cases',len(rows),'correct',sum(x['correct'] for x in rows))