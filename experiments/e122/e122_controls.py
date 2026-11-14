"""E122 post-hoc, separately seeded controls. Not an independently sealed benchmark."""
import collections,json,torch, numpy as np
from pathlib import Path
from e122_unknown_stop import (HERE,load_frozen,StopPolicy,new_graph,exact_symbolic,
 fixed_heuristic,predict,evidence,fingerprint,TEST_ALIASES,NAMES,ANSWER,MISSING,AMBIGUOUS)

@torch.no_grad()
def override_predict(graph,old,pol,ablate='none',max_steps=12):
    cur=0
    for hop in range(max_steps+1):
        feat,row,nextnode,_=evidence(graph,cur,old)
        feat=feat.clone()
        if ablate=='remove_terminal':feat[0]=0.
        if ablate=='remove_old_score':feat[[1,2,3,8,9,10]]=0.
        if ablate=='remove_relation':feat[[6,7]]=0.
        pred=int(pol(feat.view(1,-1)).argmax())
        if pred==ANSWER:return pred,cur,hop
        if pred in (MISSING,AMBIGUOUS):return pred,None,hop
        if hop==max_steps:return -1,None,hop
        cur=nextnode
    raise AssertionError('unreachable')

def run():
    torch.set_num_threads(1)
    out=[]
    for seed in (1301,1302,1303):
        source,old,provenance=load_frozen(seed)
        obj=torch.load(HERE/'results'/f'seed_{seed}_stop.pt',weights_only=True)
        pol=StopPolicy();pol.load_state_dict(obj['state_dict']);assert fingerprint(pol)==obj['fingerprint']
        pol.eval().requires_grad_(False)
        torch.manual_seed(seed+2222)
        untrained=StopPolicy();untrained.eval().requires_grad_(False)
        datasets={}
        for ds,n,depth,per_mode in [('independent_24nodes_6hops',24,6,36),('independent_96nodes_10hops',96,10,36)]:
            result=collections.Counter();confusion=collections.Counter();examples=[]
            for m,mode in enumerate(('answer','missing','ambiguous')):
                for i in range(per_mode):
                    graph,gold=new_graph(source,TEST_ALIASES,7777000+seed*3001+n*100+i*139+m*99109,depth=depth,n=n,mode=mode)
                    methods={
                        'learned':override_predict(graph,old,pol),
                        'untrained':override_predict(graph,old,untrained),
                        'no_terminal_feature':override_predict(graph,old,pol,'remove_terminal'),
                        'no_E121_score_features':override_predict(graph,old,pol,'remove_old_score'),
                        'no_relation_features':override_predict(graph,old,pol,'remove_relation'),
                        'fixed_heuristic':fixed_heuristic(graph,old),
                        'symbolic':exact_symbolic(graph)}
                    for key,(status,answer,_) in methods.items():
                        result[key+'_correct']+=int(status==gold.status and (gold.status!=ANSWER or answer==gold.answer))
                    result['total']+=1
                    got=methods['learned'][0]
                    confusion[(NAMES[gold.status],NAMES[got] if got>=0 else 'LIMIT')]+=1
                    if methods['learned'][0]!=gold.status or (gold.status==ANSWER and methods['learned'][1]!=gold.answer):
                        if len(examples)<8:examples.append(dict(mode=mode,expected=NAMES[gold.status],predicted=NAMES[got] if got>=0 else 'LIMIT',depth=depth,node=gold.answer,got_node=methods['learned'][1]))
            datasets[ds]=dict(methods=dict(result),confusion={f'{a}->{b}':n for (a,b),n in confusion.items()},failures=examples)
            print('seed',seed,ds,'=',dict(result),flush=True)
        out.append(dict(seed=seed,datasets=datasets,frozen_parent_fingerprint=provenance['E121_fingerprint']))
    result={'experiment':'E122_posthoc_independent_OOD_controls','protocol':'Additional distinct RNG seed; no retraining or threshold tuning after primary evaluation','runs':out}
    (HERE/'results'/'controls.json').write_text(json.dumps(result,indent=2,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)))
    return result
if __name__=='__main__':run()