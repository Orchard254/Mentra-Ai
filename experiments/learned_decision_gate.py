"""Experiment #89: learn REUSE, PENDING, LEARN from observation sequences.

Research-only bounded synthetic neural experiment. Foundation/JOIN weights never update
in the gate stage. REUSE/PENDING/LEARN *labels are supplied for supervised training*;
the gate receives no explicit decisions or supplied evidence-quality summaries at inference.
The input is observations (two source symbols, two outcome symbols), plus actual
predictions from the previously trained JOIN decoder.

No autonomous execution of LEARN, no open-ended composition, no accepted Mentra
F1/F2 checkpoint, and no sealed evaluation data.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

# Previous experiment's source is alongside this file when run locally or on the branch.
from compositional_retention_poc import (SYMBOLS, PrimitiveKnowledge, LearnedJoin,
    encode_pair, accuracy_for_pairs, fingerprint)

K = len(SYMBOLS)
SEED = 20261113
CLASSES = ("REUSE", "PENDING", "LEARN")
TRAIN_OPS = ("SWAP", "DUP_FIRST", "DUP_SECOND", "SHIFT_FIRST", "SHIFT_SECOND")
UNSEEN_OPS = ("SHIFT_BOTH", "SWAP_SHIFT", "CONST_FIRST", "CONST_LAST")
PRETRAIN_STEPS = 200
JOIN_STEPS = 500
EPOCHS = 32
TRAIN_EPISODES = 2400
VALIDATION_EPISODES = 360
TEST_EPISODES = 600

class Episode(NamedTuple):
    observations: tuple[tuple[str, str], ...]
    label: str
    provenance: str


def apply_op(op: str, pair: str) -> str:
    a,b = pair
    i,j = SYMBOLS.index(a),SYMBOLS.index(b)
    nxt = lambda q: SYMBOLS[(q+1)%K]
    if op == 'JOIN': return a+b
    if op == 'SWAP': return b+a
    if op == 'DUP_FIRST': return a+a
    if op == 'DUP_SECOND': return b+b
    if op == 'SHIFT_FIRST': return nxt(i)+b
    if op == 'SHIFT_SECOND': return a+nxt(j)
    if op == 'SHIFT_BOTH': return nxt(i)+nxt(j)
    if op == 'SWAP_SHIFT': return nxt(j)+nxt(i)
    if op == 'CONST_FIRST': return SYMBOLS[0]+b
    if op == 'CONST_LAST': return a+SYMBOLS[0]
    raise ValueError(op)


def fixed_splits(seed: int):
    rng = random.Random(seed+19)
    all_pairs = [a+b for a in SYMBOLS for b in SYMBOLS if a != b]
    rng.shuffle(all_pairs)
    return all_pairs[:60], all_pairs[60:75], all_pairs[75:90]


def pretrain_join(seed: int):
    """Learn foundation and JOIN, freeze. No old-label exposure during gate training."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    foundation = PrimitiveKnowledge()
    ids = torch.arange(K)
    optimizer = torch.optim.Adam(foundation.parameters(), lr=.025)
    for _ in range(PRETRAIN_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(foundation(ids), ids).backward()
        optimizer.step()
    with torch.no_grad():
        assert foundation(ids).argmax(-1).eq(ids).all()
    for p in foundation.parameters(): p.requires_grad_(False)
    foundation_sha = fingerprint(foundation)
    all_pairs = [a+b for a in SYMBOLS for b in SYMBOLS]
    rng.shuffle(all_pairs)
    holdout = all_pairs[:30]
    join_train = all_pairs[30:]
    join = LearnedJoin(foundation)
    opt = torch.optim.Adam(list(join.left_slot.parameters()) + list(join.right_slot.parameters()),lr=.025)
    x = torch.tensor([encode_pair(p) for p in join_train])
    for _ in range(JOIN_STEPS):
        opt.zero_grad()
        F.cross_entropy(join(x).flatten(0,1),x.flatten()).backward()
        opt.step()
    assert accuracy_for_pairs(join,holdout)==1.0
    for p in join.parameters(): p.requires_grad_(False)
    return foundation,join,foundation_sha,fingerprint(join),holdout


def draw_episode(rng: random.Random, pairs: list[str], kind: str, operators: tuple[str,...]):
    if kind=='REUSE':
        n=rng.randint(8,min(14,len(pairs)))
        chosen=rng.sample(pairs,n)
        return Episode(tuple((x,apply_op('JOIN',x)) for x in chosen),'REUSE','known_op')
    if kind=='LEARN':
        n=rng.randint(8,min(14,len(pairs)))
        chosen=rng.sample(pairs,n)
        op=rng.choice(operators)
        return Episode(tuple((x,apply_op(op,x)) for x in chosen),'LEARN',op)
    if kind=='PENDING':
        pattern=rng.choice(['too_few','random','conflicting'])
        if pattern=='too_few':
            chosen=rng.sample(pairs,rng.choice([1,2]))
            op=rng.choice(operators)
            return Episode(tuple((x,apply_op(op,x)) for x in chosen),'PENDING','one_or_two')
        n=rng.randint(8,min(14,len(pairs)))
        chosen=rng.sample(pairs,n)
        if pattern=='random':
            outputs=[]
            for x in chosen:
                y=rng.choice(SYMBOLS)+rng.choice(SYMBOLS)
                outputs.append((x,y))
            return Episode(tuple(outputs),'PENDING','random_outcomes')
        o1,o2=rng.sample(operators,2)
        return Episode(tuple((x,apply_op(o1 if i%2==0 else o2,x)) for i,x in enumerate(chosen)),
                       'PENDING','conflicting_ops')
    raise ValueError(kind)


def make_episodes(seed:int, pairs:list[str], ops:tuple[str,...], count:int) -> list[Episode]:
    rng=random.Random(seed)
    result=[]
    for i in range(count):
        result.append(draw_episode(rng,pairs,CLASSES[i%3],ops))
    rng.shuffle(result)
    return result


def encode_observation(x:str,y:str,join_predictions:dict[str,str]):
    ix=encode_pair(x)
    iy=encode_pair(y)
    # Observations, structural comparisons calculated from them, and an actual
    # pre-trained model's predictions: NOT supplied evidence summaries or labels.
    hot=F.one_hot(torch.tensor(ix+iy),num_classes=K).float().flatten()
    equiv=torch.tensor([float(iy[0]==ix[0]),float(iy[0]==ix[1]),
                        float(iy[1]==ix[0]),float(iy[1]==ix[1])])
    # Relative byte index differences supply a regularity cue. No candidate
    # operation names or direct concept symbols are passed to the gate.
    deltas=F.one_hot(torch.tensor([(iy[0]-ix[0])%K,(iy[1]-ix[1])%K]),K).float().flatten()
    prev=join_predictions[x]
    prev_match=torch.tensor([float(prev[0]==y[0]),float(prev[1]==y[1])])
    return torch.cat([hot,equiv,deltas,prev_match])


class LearnedDecisionGate(nn.Module):
    """Order-invariant set encoder: evidence pattern -> three learned decisions."""
    def __init__(self):
        super().__init__()
        self.example=nn.Sequential(nn.Linear(4*K+4+2*K+2,64),nn.ReLU(),
                                  nn.Linear(64,48),nn.ReLU())
        self.decision=nn.Sequential(nn.Linear(48*2+1,64),nn.ReLU(),
                                   nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))

    def forward(self, batch:torch.Tensor,mask:torch.Tensor):
        z=self.example(batch)
        n=mask.sum(1).clamp(min=1)
        avg=(z*mask[:,:,None]).sum(1)/n[:,None]
        variance=((z-avg[:,None,:]).square()*mask[:,:,None]).sum(1)/n[:,None]
        summary=torch.cat([avg,torch.sqrt(variance+1e-6),n[:,None]/14],dim=-1)
        return self.decision(summary)


def stack_episodes(episodes:list[Episode],lookup:dict[str,str]):
    mx=14
    width=4*K+4+2*K+2
    tensor=torch.zeros((len(episodes),mx,width))
    mask=torch.zeros((len(episodes),mx))
    labels=torch.tensor([CLASSES.index(e.label) for e in episodes],dtype=torch.long)
    for i,ep in enumerate(episodes):
        for j,(x,y) in enumerate(ep.observations):
            tensor[i,j]=encode_observation(x,y,lookup)
            mask[i,j]=1
    return tensor,mask,labels


def evaluate(gate,inputs,episodes):
    x,mask,y=inputs
    with torch.no_grad():
        logits=gate(x,mask)
        predictions=logits.argmax(-1)
        conf=logits.softmax(-1).gather(1,predictions[:,None]).mean().item()
    confusion={k:{j:0 for j in CLASSES}for k in CLASSES}
    per={}
    for truth,pred in zip(y.tolist(),predictions.tolist()):
        confusion[CLASSES[truth]][CLASSES[pred]]+=1
    for i,k in enumerate(CLASSES):
        s=(y==i)
        per[k]=float((predictions[s]==y[s]).float().mean())
    sources={}
    for p in sorted({e.provenance for e in episodes}):
        ids=[i for i,e in enumerate(episodes) if e.provenance==p]
        sources[p]=sum(predictions[i].item()==y[i].item() for i in ids)/len(ids)
    return {'accuracy':float((predictions==y).float().mean()), 'per_class':per,
            'per_source':sources,'mean_max_confidence':conf,'confusion':confusion}


def baseline_novelty(episodes:list[Episode]):
    # The baseline has never seen the *episode* and always recommends LEARN;
    # this is intentionally weak and disclosed.
    return sum(e.label=='LEARN' for e in episodes)/len(episodes)


def run(seed=SEED):
    torch.set_num_threads(1)
    foundation,join,foundation_sha,join_sha,join_holdout=pretrain_join(seed)
    train_pairs,dev_pairs,test_pairs=fixed_splits(seed)
    all_pairs=train_pairs+dev_pairs+test_pairs
    with torch.no_grad():
        inputs=torch.tensor([encode_pair(p) for p in all_pairs]);out=join(inputs).argmax(-1).tolist()
    lookup={p:''.join(SYMBOLS[i]for i in o) for p,o in zip(all_pairs,out)}
    assert all(lookup[p]==p for p in all_pairs)
    assert not(set(train_pairs)&set(dev_pairs) or set(train_pairs)&set(test_pairs)
               or set(dev_pairs)&set(test_pairs))
    train=make_episodes(seed+100,train_pairs,TRAIN_OPS,TRAIN_EPISODES)
    validation=make_episodes(seed+200,dev_pairs,TRAIN_OPS,VALIDATION_EPISODES)
    seen_test=make_episodes(seed+300,test_pairs,TRAIN_OPS,TEST_EPISODES)
    unseen_test=make_episodes(seed+400,test_pairs,UNSEEN_OPS,TEST_EPISODES)
    x,mask,y=stack_episodes(train,lookup)
    dev_inputs=stack_episodes(validation,lookup)
    seen_inputs=stack_episodes(seen_test,lookup)
    unseen_inputs=stack_episodes(unseen_test,lookup)
    torch.manual_seed(seed+5)
    gate=LearnedDecisionGate()
    opt=torch.optim.Adam(gate.parameters(),lr=.002)
    rng=random.Random(seed+909)
    selected=None
    best_dev=-1
    for epoch in range(EPOCHS):
        order=list(range(len(train)));rng.shuffle(order)
        for j in range(0,len(order),64):
            b=torch.tensor(order[j:j+64],dtype=torch.long)
            opt.zero_grad()
            F.cross_entropy(gate(x[b],mask[b]),y[b]).backward()
            opt.step()
        dev=evaluate(gate,dev_inputs,validation)
        if dev['accuracy']>best_dev:
            selected={name:t.detach().clone() for name,t in gate.state_dict().items()}
            best_dev=dev['accuracy']
    gate.load_state_dict(selected)
    assert fingerprint(foundation)==foundation_sha
    assert fingerprint(join)==join_sha
    return {
        'seed':seed,
        'training_supervision':'REUSE/PENDING/LEARN provided only for training episodes',
        'gate_inputs':'raw input and output pairs, pair-derived features, actual frozen JOIN predictions',
        'gate_actions_executed':False,
        'train_episodes':len(train),'validation_episodes':len(validation),
        'test_episodes_per_split':len(seen_test),
        'pair_counts':{'train':len(train_pairs),'validation':len(dev_pairs),'test':len(test_pairs)},
        'train_operator_families':TRAIN_OPS,'withheld_operator_families':UNSEEN_OPS,
        'epochs':EPOCHS,
        'validation':evaluate(gate,dev_inputs,validation),
        'test_seen_family_unseen_pairs':evaluate(gate,seen_inputs,seen_test),
        'test_unseen_family_unseen_pairs':evaluate(gate,unseen_inputs,unseen_test),
        'always_learn_baseline':baseline_novelty(unseen_test),
        'foundation_weights_unchanged':fingerprint(foundation)==foundation_sha,
        'join_weights_unchanged':fingerprint(join)==join_sha,
        'join_heldout_accuracy':accuracy_for_pairs(join,join_holdout),
        'limitations':[
            'Synthetic teacher supplies labels during training; no independent discovery of meaning.',
            'Features include hand-designed equality and symbol-shift comparisons.',
            'Unknown operators are synthetic deterministic maps; outside-domain performance unproven.',
            'Frozen old weights guarantee isolated retention; real shared-weight forgetting unsolved.',
            'No neural gate actions modify weights or automatically authorize learning.',
            'No accepted F1/F2 weights or sealed exams used.',
        ],
    }

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261114,20261115])
    ap.add_argument('--output',type=Path,default=None)
    args=ap.parse_args()
    results=[run(s) for s in args.seeds]
    output={'experiment':'E89-supervised-learned-knowledge-management','results':results}
    raw=json.dumps(output,indent=2,sort_keys=True)
    if args.output:
        args.output.write_text(raw+'\n',encoding='utf-8')
    print(raw)
