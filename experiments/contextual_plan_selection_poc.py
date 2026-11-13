"""E91: Can a trained neural router select *when* to use frozen operations?

New skill: a neural router trained on supervised instructions, with choices
JOIN, REVERSE, SHIFT_FIRST, REVERSE_THEN_SHIFT, SHIFT_THEN_REVERSE, PENDING.

Frozen base: separately trained symbol embeddings + neural JOIN/REVERSE/
SHIFT_FIRST experts. Accepted weights are not altered by router training.

The instruction/action labels are PROVIDED for supervised teaching. This is
NOT a model discovering semantics or a guarantee of correct abstention.
Held-out templates, unseen letter pairs, harder out-of-distribution probes,
order-insensitive neural comparator, per-class scoring, 3+ seeds.
"""
from __future__ import annotations
import argparse
import json
import random
import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from compositional_retention_poc import SYMBOLS, EMBED_DIM, LR, PrimitiveKnowledge, LearnedJoin, encode_pair, fingerprint
from contextual_routing_poc import LearnedReverse, all_pairs_and_splits

N = len(SYMBOLS)
PLANS = ("JOIN", "REVERSE", "SHIFT_FIRST", "REVERSE_THEN_SHIFT", "SHIFT_THEN_REVERSE", "PENDING")
STEPS = {"JOIN": ("JOIN",), "REVERSE": ("REVERSE",), "SHIFT_FIRST": ("SHIFT_FIRST",),
         "REVERSE_THEN_SHIFT": ("REVERSE", "SHIFT_FIRST"),
         "SHIFT_THEN_REVERSE": ("SHIFT_FIRST", "REVERSE"), "PENDING": ()}

# Exactly distinguished utterances; no hard-coded parser in model.
TRAIN = {
"JOIN": ["join letters", "join the symbols", "combine letters", "put letters together",
         "keep the original order", "leave the symbols in order", "join these two letters",
         "combine the two symbols", "make the pair in order", "please join letters",
         "join the pair now", "put symbols side by side"],
"REVERSE": ["reverse letters", "reverse the symbols", "flip the pair", "read letters backwards",
            "swap their positions", "turn the order around", "put symbols in reverse order",
            "please reverse letters", "flip the letter order", "reverse this pair",
            "swap first with second", "read symbols in reverse"],
"SHIFT_FIRST": ["shift first", "shift the first symbol", "advance first letter",
                "increment the first symbol", "change first to next", "move first forward",
                "make the first letter next", "please shift first", "shift first letter forward",
                "advance the first position", "increment first position", "use next symbol for first"],
"REVERSE_THEN_SHIFT": ["reverse then shift first", "first reverse then shift first",
                        "reverse the letters then shift first", "start with reverse then shift first",
                        "reverse followed by shift first", "perform reverse before shift first",
                        "reverse and then shift first", "please reverse then shift first",
                        "reverse the pair and then shift first", "reverse first shift first second",
                        "turn order around then shift first", "read backwards then advance first"],
"SHIFT_THEN_REVERSE": ["shift first then reverse", "first shift first then reverse",
                        "shift first and then reverse", "start with shift first then reverse",
                        "shift first followed by reverse", "perform shift first before reverse",
                        "please shift first then reverse", "shift first letter then reverse",
                        "shift the first symbol and then reverse", "advance first then reverse",
                        "change first to next then reverse", "increment first then read backwards"],
"PENDING": ["join or reverse", "reverse or join", "shift or reverse",
            "join and reverse", "reverse and shift", "shift and join",
            "what does am mean", "define mama", "translate cow", "explain the word am",
            "which operation should i use", "not enough instruction", "choose any operation",
            "please do something", "not sure join or reverse", "describe the meaning of mama",
            "reverse or shift first", "join and shift first", "which action is right", "what is the meaning"]
}
DEV = {
"JOIN": ["join symbols", "combine the letters", "keep letters in order"],
"REVERSE": ["flip these letters", "swap the order", "reverse the pair now"],
"SHIFT_FIRST": ["increment first letter", "advance the first symbol", "shift first now"],
"REVERSE_THEN_SHIFT": ["reverse before advancing first", "reverse then advance the first symbol", "turn order around then increment first"],
"SHIFT_THEN_REVERSE": ["shift first before reversing", "advance the first symbol then reverse", "increment first then turn order around"],
"PENDING": ["reverse or combine", "join and flip", "interpret the word am", "no clear operation"]
}
TEST = {
"JOIN": ["combine symbols", "put two letters together", "join the symbols now", "please keep letter order"],
"REVERSE": ["turn the letters around", "read the pair backwards", "swap positions now", "please flip symbols"],
"SHIFT_FIRST": ["move the first letter forward", "please increment first", "advance first position now", "shift the first letter"],
"REVERSE_THEN_SHIFT": ["reverse then increment first", "first reverse and then advance first", "reverse the symbols before shifting first", "flip pair then shift first"],
"SHIFT_THEN_REVERSE": ["first advance first then flip", "increment first before reverse", "shift first then turn the order around", "move first forward then reverse"],
"PENDING": ["combine or flip", "reverse and combine", "what is the meaning of am", "define the word cow"]
}
OOD = {
    "unsupported_meaning": ["read the meaning of am", "why is a cow brown", "explain mama to me", "what does cow mean"],
    "unseen_negation_join": ["do not reverse join instead", "never flip join please"],
    "unseen_negation_reverse": ["do not join reverse instead", "never combine reverse please"],
    "unseen_unknown": ["calculate square root", "play a melody", "understand the weather"],
    "unseen_composition": ["join then reverse", "reverse then join", "shift first then shift first"],
}

class ShiftFirst(nn.Module):
    def __init__(self, foundation: PrimitiveKnowledge):
        super().__init__()
        self.foundation = foundation
        self.left_slot = nn.Linear(2 * EMBED_DIM, N)
        self.right_slot = nn.Linear(2 * EMBED_DIM, N)
    def forward(self, pairs):
        z = self.foundation.embedding(pairs).flatten(1)
        return torch.stack((self.left_slot(z), self.right_slot(z)), dim=1)


def next_char(c):
    return SYMBOLS[(SYMBOLS.index(c) + 1) % N]


def symbolic_output(plan, pair):
    for action in STEPS[plan]:
        if action == "JOIN":
            pair = pair
        elif action == "REVERSE":
            pair = pair[::-1]
        elif action == "SHIFT_FIRST":
            pair = next_char(pair[0]) + pair[1]
        else:
            raise AssertionError(action)
    return pair if plan != "PENDING" else None


def frozen_experts(seed):
    torch.set_num_threads(1)
    teach, heldout, _, _ = all_pairs_and_splits(seed)
    torch.manual_seed(seed)
    foundation = PrimitiveKnowledge()
    x = torch.arange(N)
    opt = torch.optim.Adam(foundation.parameters(), lr=LR)
    for _ in range(200):
        opt.zero_grad()
        F.cross_entropy(foundation(x), x).backward()
        opt.step()
    assert foundation(x).argmax(-1).eq(x).all()
    for p in foundation.parameters(): p.requires_grad_(False)

    experts = {'JOIN': LearnedJoin(foundation), 'REVERSE': LearnedReverse(foundation),
               'SHIFT_FIRST': ShiftFirst(foundation)}
    tx = torch.tensor([encode_pair(p) for p in teach])
    targets = {
        'JOIN': tx,
        'REVERSE': tx.flip(-1),
        'SHIFT_FIRST': torch.tensor([encode_pair(next_char(p[0])+p[1]) for p in teach]),
    }
    for name, expert in experts.items():
        opt = torch.optim.Adam([p for p in expert.parameters() if p.requires_grad], lr=LR)
        for _ in range(500):
            opt.zero_grad()
            F.cross_entropy(expert(tx).flatten(0,1),targets[name].flatten()).backward()
            opt.step()
        for p in expert.parameters(): p.requires_grad_(False)

    test = torch.tensor([encode_pair(p) for p in heldout]); scores={}
    for name, expert in experts.items():
        expected = torch.tensor([encode_pair(symbolic_output(name,p)) for p in heldout])
        with torch.no_grad():
            scores[name] = float(expert(test).argmax(-1).eq(expected).all(1).float().mean())
    return foundation, experts, teach, heldout, scores


def make_vocab():
    words = sorted(set(word for arr in TRAIN.values() for phrase in arr for word in re.findall(r"[a-z]+", phrase.lower())))
    return {token: i+2 for i,token in enumerate(words)}


def tokenize(phrase, vocab, length=12):
    token_ids = [vocab.get(x,1) for x in re.findall(r"[a-z]+", phrase.lower())]
    return (token_ids[:length]+[0]*length)[:length]


class NeuralRouter(nn.Module):
    def __init__(self, vocab_size, sequential=True):
        super().__init__()
        self.sequential=sequential
        self.embedding = nn.Embedding(vocab_size,24,padding_idx=0)
        if sequential:
            self.rnn = nn.GRU(24,48,batch_first=True)
            self.head=nn.Sequential(nn.Linear(48,48), nn.ReLU(), nn.Linear(48,len(PLANS)))
        else:
            self.head=nn.Sequential(nn.Linear(24,48), nn.ReLU(), nn.Linear(48,len(PLANS)))
    def forward(self,x):
        z=self.embedding(x)
        if self.sequential:
            lens=(x!=0).sum(1).clamp(min=1)
            packed=nn.utils.rnn.pack_padded_sequence(z,lens.cpu(),batch_first=True,enforce_sorted=False)
            _,h=self.rnn(packed)
            return self.head(h[-1])
        mask=(x!=0).float()
        avg=(z*mask[:,:,None]).sum(1)/mask.sum(1)[:,None].clamp(min=1)
        return self.head(avg)


def examples(templates, pairs, full_cross=True):
    if full_cross:
        return [(p, phrase, PLANS.index(plan)) for plan, phrases in templates.items() for phrase in phrases for p in pairs]
    return [(pairs[i % len(pairs)], phrase, PLANS.index(plan))
            for plan, phrases in templates.items() for i, phrase in enumerate(phrases)]


def data_tensor(data,vocab):
    return (torch.tensor([tokenize(phrase,vocab) for _,phrase,_ in data]),
            torch.tensor([label for _,_,label in data]))


def learn_router(seed,train,dev,vocab,seq):
    torch.manual_seed(seed + (700 if seq else 800))
    net=NeuralRouter(len(vocab)+2,seq)
    opt=torch.optim.Adam(net.parameters(),lr=.008)
    x,y=data_tensor(train,vocab)
    vx,vy=data_tensor(dev,vocab)
    rng=random.Random(seed+123)
    best=float('inf');weights=None;chosen_epoch=0
    for epoch in range(160):
        order=list(range(len(train)));rng.shuffle(order)
        for j in range(0,len(order),64):
            b=torch.tensor(order[j:j+64]);opt.zero_grad()
            loss=F.cross_entropy(net(x[b]),y[b])
            loss.backward();opt.step()
        with torch.no_grad():
            validation_loss=float(F.cross_entropy(net(vx),vy))
        if validation_loss<best:
            best=validation_loss
            weights={k:v.detach().clone() for k,v in net.state_dict().items()}
            chosen_epoch=epoch+1
    net.load_state_dict(weights)
    return net,chosen_epoch


def model_plan(net, phrase, vocab):
    with torch.no_grad():
        logits=net(torch.tensor([tokenize(phrase,vocab)]))[0]
        probs=logits.softmax(-1)
    return PLANS[int(probs.argmax())],round(float(probs.max()),5)


def execute(experts, plan, pair):
    if plan=='PENDING':return None
    for op in STEPS[plan]:
        with torch.no_grad():
            inp=torch.tensor([encode_pair(pair)])
            out=experts[op](inp).argmax(-1)[0].tolist()
            pair=''.join(SYMBOLS[i] for i in out)
    return pair


def evaluate(net, data, vocab, experts, require_output=True):
    counts={plan:{'correct':0,'total':0,'output_correct':0} for plan in PLANS}
    wrong=[]
    for pair,phrase,label in data:
        truth=PLANS[label]
        predicted, conf=model_plan(net,phrase,vocab)
        correct=predicted==truth
        outcome=execute(experts,predicted,pair)
        expected=symbolic_output(truth,pair)
        outputs_correct=(outcome==expected)
        counts[truth]['total']+=1
        counts[truth]['correct']+=int(correct)
        counts[truth]['output_correct']+=int(outputs_correct)
        if not correct and len(wrong)<15:
            wrong.append({'pair':pair,'instruction':phrase,'expected_action':truth,
                          'predicted_action':predicted,'confidence':conf,
                          'expected_output':expected,'actual_output':outcome})
    return {'accuracy':sum(v['correct'] for v in counts.values())/len(data),
            'output_accuracy':sum(v['output_correct'] for v in counts.values())/len(data),
            'total':len(data),
            'by_action':{name:{**v,'accuracy':v['correct']/v['total'] if v['total'] else None} for name,v in counts.items()},
            'sample_errors':wrong}


def ood_tests(model,vocab,experts,pair='MA'):
    ans={}
    for key,phrases in OOD.items():
        ans[key]=[{'instruction':phrase, 'predicted':(result:=model_plan(model,phrase,vocab))[0],
                   'confidence':result[1], 'output':execute(experts,result[0],pair)}
                  for phrase in phrases]
    return ans


def run(seed=20261113):
    torch.set_num_threads(1)
    foundation,experts,teach,heldout,scores=frozen_experts(seed)
    before={name:fingerprint(expert) for name,expert in [('foundation',foundation)]+list(experts.items())}
    assert min(scores.values())==1, f'expert heldout error: {scores}'
    rng=random.Random(seed+991)
    possible=[p for p in teach if p[0]!=p[1]]
    rng.shuffle(possible)
    train_pairs=possible[:12]
    dev_pairs=possible[12:18]
    train=examples(TRAIN,train_pairs,full_cross=False)
    dev=examples(DEV,dev_pairs,full_cross=False)
    test=examples(TEST,heldout)
    assert not set(teach).intersection(heldout)
    assert not set(train_pairs).intersection(dev_pairs)
    assert not set(sum((a for a in TRAIN.values()),[])).intersection(sum((a for a in TEST.values()),[]))
    vocab=make_vocab()
    seq, seq_epoch=learn_router(seed,train,dev,vocab,True)
    bow, bow_epoch=learn_router(seed,train,dev,vocab,False)
    result_seq=evaluate(seq,test,vocab,experts)
    result_bow=evaluate(bow,test,vocab,experts)
    assert all(fingerprint(net)==before[name] for name,net in [('foundation',foundation)]+list(experts.items()))
    probes=ood_tests(seq,vocab,experts)
    context_examples={prompt:model_plan(seq,prompt,vocab)[0] for prompt in
                      ('reverse then shift first','shift first then reverse',
                       'join letters','reverse letters','what does am mean',
                       'join and reverse')}
    return {'seed':seed,'experiment':'E91_when_to_use_immutable_operations',
            'old_parameters_unchanged':True,'expert_heldout_scores':scores,
            'train_cases':len(train),'dev_cases':len(dev),'test_cases':len(test),
            'training_action_labels_supplied':True,
            'trained_model':'word embeddings + GRU + neural action classifier',
            'best_epoch_sequential':seq_epoch,'best_epoch_bag_of_words':bow_epoch,
            'sequential_router':result_seq,'bag_of_words_neural_baseline':result_bow,
            'ood_probes':probes,'example_choices':context_examples,
            'limits':{'foundation_steps':200,'expert_steps_each':500,'router_max_epochs':160,
                      'max_plan_length':2,'number_of_trainable_plan_classes':len(PLANS)},
            'limitations':['Synthetic manually labeled instruction templates; not self-discovered intent',
                           'All three experts use fixed two-symbol input/output',
                           'Unknown phrases can be confidently misrouted',
                           'Simple operation plans only; no recursive search or autonomous neuron creation',
                           'No official F1/F2 benchmarks or sealed independent evaluation']}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261114,20261115])
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    record={'experiment':'E91_when_to_use_immutable_operations','results':[run(seed) for seed in args.seeds]}
    raw=json.dumps(record,indent=2,sort_keys=True)
    if args.output:
        with open(args.output,'w',encoding='utf-8') as f:f.write(raw+'\n')
    print(raw)
