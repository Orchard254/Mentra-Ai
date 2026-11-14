"""Run E119 stored relationship and two-hop type inference (local trusted checkpoint)."""
from __future__ import annotations
import argparse, json
import torch
from e119_data import ENTITIES, RELATIONS, FACT_MAP, UNKNOWN_EDGES, rows
from e119_relational_transfer import HERE, RelationshipMemory, CueHead, fingerprint, KNOWN_FACTS, retrieve, vec_fit, features
from e119_composition import TypeLinkLearner, ALIAS_LIST, PARENTS

def load_models(seed):
    folder=HERE/'results'/f'seed_{seed}'
    models={}
    for typ,cls in [('relationship_memory',RelationshipMemory),('cue_head',None),('type_links',TypeLinkLearner)]:
        saved=torch.load(folder/f'{typ}.pt',map_location='cpu',weights_only=True)
        if typ=='cue_head':
            from e119_relational_transfer import vec_fit
            cls=lambda: CueHead(len(vec_fit(rows('train')).vocabulary_))
        obj=cls();obj.load_state_dict(saved['state_dict'],strict=True);obj.eval().requires_grad_(False)
        if fingerprint(obj)!=saved['fingerprint']:raise ValueError('Saved model fingerprint mismatch')
        models[typ]=obj
    return models

def predict(entity,relation,seed=1301):
    if relation not in RELATIONS:raise ValueError('Unknown relation')
    models=load_models(seed)
    if entity in ALIAS_LIST:
        ids=torch.tensor([ALIAS_LIST.index(entity)])
        with torch.no_grad():idx=int(models['type_links'](ids).argmax(-1)[0])
        parent=PARENTS[idx]
    elif entity in ENTITIES:
        parent=entity
    else:
        return dict(entity=entity,relation=relation,answer=None,abstained=True,reason='ENTITY_NOT_TAUGHT')
    if (parent,relation) not in KNOWN_FACTS:
        return dict(entity=entity,relation=relation,parent=parent,answer=None,abstained=True,reason='RELATION_NOT_TAUGHT')
    ans=retrieve(models['relationship_memory'],[parent],relation)[0]
    return dict(entity=entity,relation=relation,parent=parent,answer=ans,abstained=False,reason='TWO_HOP' if entity!=parent else 'ONE_HOP')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--entity',required=True);p.add_argument('--relation',choices=RELATIONS,required=True);p.add_argument('--seed',type=int,choices=(1301,1302,1303),default=1301)
    a=p.parse_args();print(json.dumps(predict(a.entity.lower(),a.relation,a.seed),indent=2))