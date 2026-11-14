"""Examine *all* E116 heldout word identities directly against E117 candidate
and the equal-size no-hard-errors control. Does NOT invoke E116 detection gate.
"""
from e117_open_vocabulary_repair import *

def run():
    torch.set_num_threads(1)
    words,splits,states=build_split();held=[words[i] for i in splits['test']]
    results={}
    for seed in SEEDS:
        parents,_,_,_=load_parents(seed);source=parents[0]
        focused=load_new(seed)
        payload=torch.load(OUT/f'ablation_{seed}.pt',weights_only=True,map_location='cpu')
        control=ReversalPointer();control.load_state_dict(payload['state_dict']);control.eval().requires_grad_(False)
        f=inspect_candidates(focused,source,held)
        c=inspect_candidates(control,source,held)
        assert len(f)==len(c)==len(held)
        results[str(seed)]={'total':len(held),'old_correct':len(held)-int(states[str(seed)]['labels'][splits['test']].sum()),
                            'failure_focused_correct':sum(a==b for a,b in zip(f,held)),
                            'no_genuine_errors_control_correct':sum(a==b for a,b in zip(c,held)),
                            'failure_focused_errors':[{'input':w[::-1],'gold':w,'output':p} for w,p in zip(held,f) if p!=w][:60],
                            'ablation_errors':[{'input':w[::-1],'gold':w,'output':p} for w,p in zip(held,c) if p!=w][:60]}
        print(seed,{k:v for k,v in results[str(seed)].items() if not isinstance(v,list)},flush=True)
    (OUT/'raw_heldout_full.json').write_text(json.dumps(results,indent=2))
    return results
if __name__=='__main__':run()