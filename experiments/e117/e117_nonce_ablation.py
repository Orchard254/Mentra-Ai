"""Independent (not word-dictionary) nonce forms to compare new candidate and ablation.
All are previously unseen randomly generated spellings within supported lengths.
"""
from e117_open_vocabulary_repair import *

def run():
    vocab,_,_=build_split()
    rng=random.Random(117391);seen=set(vocab);nonce=[]
    while len(nonce)<900:
        w=''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=rng.randint(4,12)))
        if w not in seen:nonce.append(w);seen.add(w)
    res={}
    for seed in SEEDS:
        a=load_new(seed);d=torch.load(OUT/f'ablation_{seed}.pt',weights_only=True);b=ReversalPointer();b.load_state_dict(d['state_dict']);b.eval().requires_grad_(False)
        parents,_,_,_=load_parents(seed);source=parents[0];old=parents[3]
        old_out=predict_words(old,source,[w[::-1] for w in nonce]);a_out=inspect_candidates(a,source,nonce);b_out=inspect_candidates(b,source,nonce)
        res[str(seed)]={'total':len(nonce),'old':sum(x==y for x,y in zip(old_out,nonce)),
                        'failure_focused':sum(x==y for x,y in zip(a_out,nonce)),
                        'no_hard_error_ablation':sum(x==y for x,y in zip(b_out,nonce)),
                        'baseline_direct_reverse':len(nonce)}
        print('nonce',seed,res[str(seed)],flush=True)
    (OUT/'nonce_ablation.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':run()