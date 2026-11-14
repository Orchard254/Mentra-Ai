"""Run saved E121 on a reproducible SYNTHETIC four-relation graph.
Do not mistake generated graph edges for facts about the real-world aliases.
"""
import argparse,sys,torch
from pathlib import Path
from e121_multihop import HERE,REL_NAMES,SharedHop,prepare_source,make_batch,ALIAS_LIST,fingerprint
from e121_controls import symbolic_exact

def predict(alias,relations,seed=1301,graph_seed=42,nodes=12):
 source,prior,prov=prepare_source(seed)
 ck=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True,map_location='cpu')
 assert ck['provenance']==prov
 model=SharedHop();model.load_state_dict(ck['state_dict'])
 assert fingerprint(model)==ck['fingerprint'];model.eval().requires_grad_(False)
 seq=[REL_NAMES.index(r) for r in relations]
 if not (1<=len(seq)<=10):raise ValueError('relation chain length 1..10')
 if alias not in ALIAS_LIST:raise ValueError('Unknown E119 anchor alias: '+alias)
 c=make_batch(source,[alias],graph_seed,1,len(seq),n=nodes,relseq=seq)
 with torch.no_grad():p,_=model(c)
 prediction=int(p.argmax(-1).item());expected=int(c['target'].item())
 return dict(alias=alias,source_parent='(E119 learned source embedding)',relations=relations,
             synthetic_graph_seed=graph_seed,nodes=nodes,
             predicted_synthetic_node=f'node_{prediction:02}',expected_synthetic_node=f'node_{expected:02}',
             correct=prediction==expected,symbolic_checks=bool(torch.equal(symbolic_exact(c),c['target'])))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('alias');ap.add_argument('relations',nargs='+',choices=REL_NAMES)
 ap.add_argument('--seed',type=int,choices=[1301,1302,1303],default=1301)
 ap.add_argument('--graph-seed',type=int,default=42);ap.add_argument('--nodes',type=int,choices=[12,24,48],default=24)
 args=ap.parse_args();print(predict(args.alias,args.relations,args.seed,args.graph_seed,args.nodes))