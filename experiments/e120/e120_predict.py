"""Use E120 trained composer on frozen E119 facts; no hard-coded inference join."""
import argparse,json,torch
from pathlib import Path
from e120_learned_join import (HERE, ALIAS_LIST, PARENTS, ROW_PARENT, ROW_REL,
    VALUES, RELATIONS, N_ROWS, LearnedJoin, parents_for, fingerprint, output_probabilities)

def predict(alias,relation='part',seed=1301,replace_parent=None,replace_relation=None,replace_value=None):
    if alias not in ALIAS_LIST:
        return dict(answer=None,reason='ALIAS_NOT_TAUGHT_TO_FROZEN_E119',alias=alias)
    if relation not in RELATIONS:
        return dict(answer=None,reason='RELATION_NOT_TAUGHT',relation=relation)
    src=parents_for(seed)
    ck=torch.load(HERE/'results'/f'seed_{seed}'/'learned_composer.pt',weights_only=True,map_location='cpu')
    model=LearnedJoin();model.load_state_dict(ck['state_dict']);model.eval().requires_grad_(False)
    if fingerprint(model)!=ck['fingerprint']:raise ValueError('E120 checkpoint fingerprint mismatch')
    vals=src['values'].clone()
    if any(x is not None for x in (replace_parent,replace_relation,replace_value)):
        if not all(x is not None for x in (replace_parent,replace_relation,replace_value)):
            raise ValueError('replacement requires --replace-parent, --replace-relation and --replace-value')
        if replace_parent not in PARENTS or replace_relation not in RELATIONS or replace_value not in VALUES:
            raise ValueError('replacement item not in frozen E119 vocabulary')
        ix=2*PARENTS.index(replace_parent)+RELATIONS.index(replace_relation)
        vals[ix]=VALUES.index(replace_value)
    with torch.no_grad():
        prob,row_scores=output_probabilities(model,
            src['q'][[ALIAS_LIST.index(alias)]],torch.tensor([RELATIONS.index(relation)]),
            src['key'][ROW_PARENT][None,:,:],ROW_REL[None,:],vals[None,:])
        i=int(row_scores.argmax(-1)[0]);answer=VALUES[int(prob.argmax(-1)[0])]
    return dict(alias=alias,relation=relation,answer=answer,confidence=round(float(prob.max()),5),
                selected_row=dict(parent=PARENTS[int(ROW_PARENT[i])],relation=RELATIONS[int(ROW_REL[i])],value=VALUES[int(vals[i])]),
                source='E119 frozen type+relationship heads -> E120 learned composition',
                replacement_counterfactual=replace_parent is not None,
                seed=seed)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('alias');p.add_argument('relation',nargs='?',default='part',choices=('part','action'))
    p.add_argument('--seed',type=int,choices=(1301,1302,1303),default=1301)
    p.add_argument('--replace-parent');p.add_argument('--replace-relation',choices=('part','action'))
    p.add_argument('--replace-value')
    a=p.parse_args();print(json.dumps(predict(a.alias,a.relation,a.seed,a.replace_parent,a.replace_relation,a.replace_value),indent=2))