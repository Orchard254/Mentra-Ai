"""E119 extension: learn new IS-A links then compose with frozen known part facts.

No alias->part answers are provided during training. The two-hop chaining
operation is programmed; only each link mapping is learned by neural modules.
"""
from __future__ import annotations
import json, sys, torch
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from e119_data import FACT_MAP, ENTITIES, UNKNOWN_EDGES, fingerprint_data
from e119_relational_transfer import RelationshipMemory, retrieve, fingerprint, EIDX, KNOWN_FACTS, ROOT, HERE, SEEDS
ALIASES={
 'sparrow':'bird','pigeon':'bird','parrot':'bird',
 'salmon':'fish','trout':'fish','tuna':'fish',
 'scalpel':'knife','machete':'knife','dagger':'knife',
 'sedan':'car','taxi':'car','minivan':'car',
 'roadbike':'bicycle','mountainbike':'bicycle',
 'whiskbroom':'broom','pushbroom':'broom',
 'ceilingfan':'fan','deskfan':'fan',
 'paintbrush':'brush','hairbrush':'brush',
 'python':'snake','cobra':'snake',
 'tortoise':'turtle',
 'porpoise':'dolphin',
 'mallard':'duck','goose':'duck',
 'bumblebee':'bee','honeybee':'bee',
}
ALIAS_LIST=tuple(ALIASES)
PARENTS=tuple(sorted(set(ALIASES.values())))
TARGETS=torch.tensor([PARENTS.index(ALIASES[a]) for a in ALIAS_LIST])

class TypeLinkLearner(nn.Module):
    def __init__(self):
        super().__init__();self.alias=nn.Embedding(len(ALIASES),24)
        self.to_parent=nn.Sequential(nn.Linear(24,48),nn.Tanh(),nn.Linear(48,len(PARENTS)))
    def forward(self,ids):return self.to_parent(self.alias(ids))


def evaluate(seed,steps=260):
    torch.set_num_threads(1);torch.manual_seed(seed+39019)
    ck=torch.load(HERE/'results'/f'seed_{seed}'/'relationship_memory.pt',weights_only=True,map_location='cpu')
    mem=RelationshipMemory();mem.load_state_dict(ck['state_dict']);mem.eval().requires_grad_(False)
    if fingerprint(mem)!=ck['fingerprint']:raise ValueError('Relationship memory tampered')
    before=fingerprint(mem)
    model=TypeLinkLearner();opt=torch.optim.AdamW(model.parameters(),lr=.035)
    ids=torch.arange(len(ALIAS_LIST))
    for _ in range(steps):
        ix=torch.randint(0,len(ALIAS_LIST),(32,))
        loss=F.cross_entropy(model(ids[ix]),TARGETS[ix]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    model.eval().requires_grad_(False)
    with torch.no_grad():pred=model(ids).argmax(-1).tolist()
    raw=[]
    for alias,idx in zip(ALIAS_LIST,pred):
        parent=PARENTS[idx]
        # Crucially only alias->parent was taught: never alias->part.
        prediction=retrieve(mem,[parent],'part')[0] if (parent,'part') in KNOWN_FACTS else None
        expected=FACT_MAP[(ALIASES[alias],'part')]
        raw.append(dict(alias=alias,learned_parent=parent,expected_parent=ALIASES[alias],
                        derived_part=prediction,expected_part=expected,
                        parent_correct=parent==ALIASES[alias],part_correct=prediction==expected))
    shuffled_correct=sum(
        retrieve(mem,[PARENTS[(PARENTS.index(ALIASES[a])+5)%len(PARENTS)]],'part')[0] == FACT_MAP[(ALIASES[a],'part')]
        for a in ALIAS_LIST
    )
    assert before==fingerprint(mem)
    path=HERE/'results'/f'seed_{seed}'
    torch.save(dict(seed=seed,scope='E119_NEURAL_TYPE_LINK_NOT_NEW_SEMANTIC_FACTS',state_dict=model.state_dict(),
                    fingerprint=fingerprint(model),aliases=ALIASES,data_sha256=fingerprint_data()),path/'type_links.pt')
    return dict(seed=seed,link_training=len(ALIASES),link_correct=sum(x['parent_correct'] for x in raw),
                zero_shot_derived_part_correct=sum(x['part_correct'] for x in raw),
                zero_shot_derived_part_total=len(raw),
                baseline_direct_e119_no_alias_support=0,baseline_explicit_symbolic_graph_correct=len(raw),
                shuffled_parent_control_correct=shuffled_correct,
                old_relationship_head_unchanged=True,alias_model_params=sum(p.numel() for p in model.parameters()),
                predictions=raw)


def run():
    out={str(seed):evaluate(seed) for seed in SEEDS}
    (HERE/'results'/'composition.json').write_text(json.dumps(out,indent=2))
    for key,v in out.items():print(key,'links',v['link_correct'],'derived part',v['zero_shot_derived_part_correct'],'/',v['zero_shot_derived_part_total'])
    return out

if __name__=='__main__':run()