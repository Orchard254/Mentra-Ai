"""Save every E120 held-out counterfactual prediction, not just aggregates."""
from __future__ import annotations
import hashlib,json,torch,numpy as np
from e120_learned_join import (HERE,SEEDS,ALIAS_LIST,TEST_ALIASES,HOLDOUT_IN_FAMILY,
                RELATIONS,VALUES,PARENTS,ROW_PARENT,parents_for,LearnedJoin,make_batch,
                output_probabilities,fingerprint)

def cases(seed,aliases,rng_seed,repeats=20):
    src=parents_for(seed)
    ck=torch.load(HERE/'results'/f'seed_{seed}'/'learned_composer.pt',weights_only=True,map_location='cpu')
    m=LearnedJoin();m.load_state_dict(ck['state_dict']);m.eval().requires_grad_(False)
    assert fingerprint(m)==ck['fingerprint']
    labels=[a for a in aliases for _ in range(repeats) for k in (0,1)]
    asks=[k for a in aliases for _ in range(repeats) for k in (0,1)]
    rng=np.random.default_rng(rng_seed)
    outcome=[]
    for start in range(0,len(labels),64):
        l=labels[start:start+64];req=asks[start:start+64]
        b=make_batch(src,l,rng,len(l),nrows=26,rewire=1.,forced_aliases=l,forced_req=req)
        with torch.no_grad():probs,rowlogit=output_probabilities(m,b['q'],b['req'],b['key'],b['row_rel'],b['value'])
        guess=probs.argmax(-1);rows=rowlogit.argmax(-1)
        # Fingerprint of the entire *shuffled* candidate table is enough to
        # identify which counterfactual was used without copying every vector.
        for i,a in enumerate(l):
            ix=int(rows[i]);g=int(guess[i]);answer=int(b['answer'][i]);row=int(b['correct_rows'][i]);
            table_digest=hashlib.sha256(torch.stack([b['row_rel'][i],b['value'][i]]).numpy().tobytes()+
                                        b['key'][i].numpy().tobytes()).hexdigest()
            outcome.append(dict(alias=a,requested=RELATIONS[req[i]],expected=VALUES[answer],
                   predicted=VALUES[g],correct=g==answer,selected_row=ix,expected_row=row,
                   row_correct=ix==row,selected_parent=PARENTS[int((b["key"][i,ix][None,:]*src["key"]).sum(-1).argmax())],
                   confidence=round(float(probs[i,g]),7),table_sha256=table_digest))
    return outcome

if __name__=='__main__':
    p=HERE/'results'/'case_audit.jsonl'
    score={'heldout_alias':0,'heldout_parent':0}
    with p.open('w') as f:
        for s in SEEDS:
            for group,aliases,add in [('heldout_alias',HOLDOUT_IN_FAMILY,603),('heldout_parent',TEST_ALIASES,605)]:
                v=cases(s,aliases,add+s)
                score[group]+=sum(x['correct'] for x in v)
                for x in v:
                    x.update(seed=s,group=group)
                    f.write(json.dumps(x,sort_keys=True)+'\n')
    assert score=={'heldout_alias':960,'heldout_parent':720},score
    print(json.dumps(dict(count=sum(1 for _ in p.open()),correct=score,sha256=hashlib.sha256(p.read_bytes()).hexdigest()),indent=2))