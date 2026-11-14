"""E122 inference on a reproducible synthetic graph (not real-world world knowledge)."""
import argparse,json,torch,numpy as np
from e122_unknown_stop import load_frozen,StopPolicy,new_graph,predict,exact_symbolic,NAMES,HERE,TEST_ALIASES,fingerprint

def run(alias=None,mode='answer',depth=5,nodes=24,graph_seed=7822,parent_seed=1301):
    source,old,_=load_frozen(parent_seed)
    ck=torch.load(HERE/'results'/f'seed_{parent_seed}_stop.pt',weights_only=True)
    gate=StopPolicy();gate.load_state_dict(ck['state_dict'])
    assert fingerprint(gate)==ck['fingerprint']
    gate.eval().requires_grad_(False)
    aliases=(alias,) if alias else TEST_ALIASES
    graph,gold=new_graph(source,aliases,graph_seed,depth=depth,n=nodes,mode=mode)
    p=predict(graph,old,gate)
    sym=exact_symbolic(graph)
    return dict(requested_alias=graph.alias,synthetic=True,hidden_graph_hops=gold.steps,expected_status=NAMES[gold.status],predicted_status=NAMES[p['status']] if p['status']>=0 else 'LIMIT',expected_node=gold.answer,predicted_node=p['answer'],correct=p['status']==gold.status and (mode!='answer' or p['answer']==gold.answer),symbolic_correct=sym[:2]==(gold.status,gold.answer),neural_trace=p['trace'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--alias',default=None);ap.add_argument('--mode',choices=['answer','missing','ambiguous'],default='answer');ap.add_argument('--depth',type=int,default=5);ap.add_argument('--nodes',type=int,default=24);ap.add_argument('--graph-seed',type=int,default=7822);ap.add_argument('--parent-seed',type=int,default=1301);a=ap.parse_args()
    print(json.dumps(run(a.alias,a.mode,a.depth,a.nodes,a.graph_seed,a.parent_seed),indent=2,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)))