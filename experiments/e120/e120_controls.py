"""Post-training controls (reported as retrospective) for E120 learned join.

All controls use identical held-out, counterfactually rewired E119 tables.
The gold answer is prepared before perturbing the *inference* input.
"""
from __future__ import annotations
import json, torch, numpy as np
from e120_learned_join import (HERE,SEEDS,LearnedJoin,parents_for,make_batch,
                               TEST_ALIASES,HOLDOUT_IN_FAMILY,
                               output_probabilities,baseline_nearest,symbolic_join,
                               fingerprint)

def evaluate(seed,group='heldout_parent',repeats=40):
    src=parents_for(seed)
    ck=torch.load(HERE/'results'/f'seed_{seed}'/'learned_composer.pt',weights_only=True)
    head=LearnedJoin();head.load_state_dict(ck['state_dict']);head.eval().requires_grad_(False)
    assert fingerprint(head)==ck['fingerprint']
    torch.manual_seed(92000+seed)
    random_head=LearnedJoin().eval().requires_grad_(False)
    aliases=TEST_ALIASES if group=='heldout_parent' else HOLDOUT_IN_FAMILY
    rng=np.random.default_rng(120202+seed)
    total={k:0 for k in ('examples','normal','symbolic','nearest_without_relation',
                         'untrained_neural','no_query','wrong_relation_request',
                         'wrong_parent_keys','wrong_relation_labels','no_table_copy_prior')}
    cases=[a for a in aliases for _ in range(repeats) for k in (0,1)]
    requests=[k for a in aliases for _ in range(repeats) for k in (0,1)]
    with torch.no_grad():
        for i in range(0,len(cases),60):
            labels=cases[i:i+60]
            b=make_batch(src,labels,rng,len(labels),nrows=26,rewire=1.,
                         forced_aliases=labels,forced_req=requests[i:i+60])
            n=len(b['answer']);total['examples']+=n
            def accuracy(model,query,req,keys,rels):
                probs,_=output_probabilities(model,query,req,keys,rels,b['value'])
                return int((probs.argmax(-1)==b['answer']).sum())
            total['normal']+=accuracy(head,b['q'],b['req'],b['key'],b['row_rel'])
            total['symbolic']+=symbolic_join(b)
            total['nearest_without_relation']+=baseline_nearest(b)
            total['untrained_neural']+=accuracy(random_head,b['q'],b['req'],b['key'],b['row_rel'])
            total['no_query']+=accuracy(head,torch.zeros_like(b['q']),b['req'],b['key'],b['row_rel'])
            total['wrong_relation_request']+=accuracy(head,b['q'],1-b['req'],b['key'],b['row_rel'])
            perm=torch.randperm(b['key'].shape[1])
            total['wrong_parent_keys']+=accuracy(head,b['q'],b['req'],b['key'][:,perm,:],b['row_rel'])
            total['wrong_relation_labels']+=accuracy(head,b['q'],b['req'],b['key'],1-b['row_rel'])
            # Fixed E119 answer shortcut doesn't inspect counterfactually rewired
            # candidate values. It is the prior model's old answer without E120.
            actual_src_query=b['q'];score=(actual_src_query[:,None,:]*src['key']).sum(-1)
            parent=score.argmax(-1)
            fixed_ids=src['values'][parent*2+b['req']]
            total['no_table_copy_prior']+=int((fixed_ids==b['answer']).sum())
    return dict(seed=seed,group=group,**total)

if __name__=='__main__':
    all={str(s):{g:evaluate(s,g) for g in ('heldout_alias','heldout_parent')} for s in SEEDS}
    agg={g:{name:sum(all[str(s)][g][name] for s in SEEDS) for name in all[str(SEEDS[0])][g] if isinstance(all[str(SEEDS[0])][g][name],int)} for g in ('heldout_alias','heldout_parent')}
    out=dict(experiment='E120_POST_HOC_ABLATIONS',seeds=all,aggregate=agg,
             caveat='Ablations performed after seeing high validation scores. Query, edge keys, and edge relation inputs are separate structured fields, not text. Random head is not a trained control. The fixed E119 shortcut is given the prior full trained fact mapping. Symbolic join is optimal and unlearned.')
    (HERE/'results'/'ablations.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(agg,indent=2))