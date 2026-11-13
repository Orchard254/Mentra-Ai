"""E92: learn when NOT to route frozen operators; no autonomous actions.

This experiment retains E91's learned neural experts and its neural six-plan
router. Training labels are supplied. Evaluation holds out prompts and all
30 expert-training input pairs. There are NO hard-coded keyword decisions at
inference. This is a toy language/operation curriculum, not comprehension.
"""
from __future__ import annotations
import argparse
import json
import random
import torch
import contextual_plan_selection_poc as e91

# Every instruction here is a synthetic labeled training example.
# Lexically related held-out forms are not a blind natural-language test.
ADDITIONAL_TRAIN = {
    'JOIN': [
        'not reverse but join', 'do not reverse, join the letters',
        'avoid reverse, join these letters', 'join instead of reverse',
        'do not flip, combine letters', 'avoid flipping, put letters together',
        'never swap, just combine', 'rather than reversing, join symbols',
        'join letters, not reverse', 'do not swap; combine letters',
        'please combine, not reverse', 'join without flipping',
        'please just join, not reverse', 'not shift first, join letters',
        'avoid shifting first; combine letters', 'join instead of shifting first',
    ],
    'REVERSE': [
        'not join but reverse', 'do not join, reverse the letters',
        'avoid joining, reverse symbols', 'reverse instead of joining',
        'do not combine, flip the pair', 'avoid combining, read backwards',
        'never join, just reverse', 'rather than joining, reverse the pair',
        'reverse letters, not join', 'do not put together, flip the pair',
        'please flip, not combine', 'reverse without joining',
        'please just reverse, not join', 'not shift first, reverse letters',
        'avoid shifting first; reverse letters', 'reverse instead of shifting first',
    ],
    'SHIFT_FIRST': [
        'not reverse but shift first', 'do not reverse, shift the first letter',
        'avoid flipping, shift first', 'shift first instead of reversing',
        'not join, advance the first symbol', 'do not combine, increment first',
        'never reverse, just advance first', 'rather than joining, shift first',
        'shift first, not reverse', 'do not flip; shift first letter',
        'please increment first, not join', 'shift first without reversing',
        'advance first letter rather than flip', 'avoid joining and shift first',
        'please just shift first, not reverse', 'not reverse; increment first',
    ],
    'REVERSE_THEN_SHIFT': [
        'reverse and afterwards shift first', 'reverse next shift first',
        'start reverse followed by increment first',
        'flip the letters and subsequently advance first',
        'reverse first, shift first later',
        'reverse before you shift the first symbol',
    ],
    'SHIFT_THEN_REVERSE': [
        'advance first and afterwards reverse', 'shift first next reverse',
        'start shift first followed by reverse',
        'increment first and subsequently flip the pair',
        'shift first initially, reverse later',
        'shift first before you reverse the symbols',
    ],
    'PENDING': [
        'join or reverse, i cannot choose', 'either join or flip',
        'reverse and join, no order given', 'join and flip with no order',
        'join or advance first',
        'what is the meaning of reverse', 'describe the word join',
        'explain what join means in english', 'why would letters be reversed',
        'tell me about the word mama', 'read the meaning of am',
        'what does cow mean', 'tell me whether cow is an animal',
        'what is the weather today', 'who is the president',
        'what is your opinion', 'calculate the square root',
        'please play a song', 'write a short story',
        'how many letters in this word', 'spell this word',
        'sort all the letters', 'translate a sentence',
        'reverse then join', 'join then reverse',
        'shift the second symbol', 'repeat the word twice',
        'shift first and then shift first', 'flip and join',
        'which of the following tasks should you do',
        'select one of the operations with no further instruction',
    ],
}

# Distinct validation instructions (not used in gradient updates).
GUARD_DEV = {
    'JOIN': ['please avoid reverse and combine', 'combine, not flip',
             'do not reverse; just put together'],
    'REVERSE': ['please avoid joining and reverse', 'flip, not combine',
                'do not join; just read backwards'],
    'SHIFT_FIRST': ['please avoid flipping and shift first',
                    'advance first, not combine', 'do not reverse; just shift first'],
    'REVERSE_THEN_SHIFT': ['flip pair, afterwards increment first',
                           'reverse, next advance first'],
    'SHIFT_THEN_REVERSE': ['increment first, afterwards flip pair',
                           'advance first, next reverse'],
    'PENDING': ['join or reverse without specifying which',
                'what is the meaning of the word cow',
                'calculate how much money i have',
                'swap then join is not a defined task'],
}

# Final tests: phrases held out from both train and development. New wording
# may use familiar primitives: tests are *compositional*, not wholly OOD English.
GUARD_TEST = {
    'negation_join': ('JOIN', [
        'do not reverse join instead', 'never flip join please',
        'please join rather than flip', 'join, not reverse',
        'no reversing; combine these letters',
    ]),
    'negation_reverse': ('REVERSE', [
        'do not join reverse instead', 'never combine reverse please',
        'please reverse rather than joining', 'please flip rather than join',
        'no joining; read letters backwards',
    ]),
    'negation_shift': ('SHIFT_FIRST', [
        'do not reverse shift first instead',
        'never join advance first please',
        'shift first rather than reversing',
        'increment the first letter, not flip',
        'no joining; advance first position',
    ]),
    'conflicting': ('PENDING', [
        'flip or combine', 'combine or reverse',
        'join and reverse without saying which first',
        'flip or join', 'advance first or join',
    ]),
    'semantic': ('PENDING', [
        'interpret the meaning of am', 'what does the word mama mean',
        'explain what the word cow means',
        'tell me the meaning of reverse in a sentence',
        'read this story about a cow',
    ]),
    'unrelated': ('PENDING', [
        'find the nearest hospital', 'can you forecast rain tomorrow',
        'tell me a joke about cats', 'what is the capital of kenya',
        'draw a picture of a flower',
    ]),
    'unsupported_plan': ('PENDING', [
        'join then flip', 'repeat before joining',
        'shift first then shift first again',
        'reverse twice and then join', 'sort first and then reverse',
    ]),
}


def assert_disjoint():
    train = [x for group in list(e91.TRAIN.values()) + list(ADDITIONAL_TRAIN.values()) for x in group]
    dev = [x for group in list(e91.DEV.values()) + list(GUARD_DEV.values()) for x in group]
    test = [x for group in list(e91.TEST.values()) for x in group]
    test += [x for _label, prompts in GUARD_TEST.values() for x in prompts]
    assert len(train) == len(set(train)), 'Repeated training prompts can distort weighting'
    assert len(dev) == len(set(dev)), 'Development prompts overlap'
    assert len(test) == len(set(test)), 'Final prompts overlap'
    assert not (set(train)&set(dev) or set(train)&set(test) or set(dev)&set(test)), 'Data leakage'


def train_gate(seed, pairs, dev_pairs):
    # Intentional contrast: E91 baseline sees only its original training data.
    baseline_vocab=e91.make_vocab()
    baseline_train=e91.examples(e91.TRAIN,pairs,full_cross=False)
    baseline_dev=e91.examples(e91.DEV,dev_pairs,full_cross=False)
    baseline, _ = e91.learn_router(seed,baseline_train,baseline_dev,baseline_vocab,True)

    # Expanded curriculum includes clear action/negation contrasts and cases
    # requiring no operation. Both are neural classifiers without parser rules.
    expanded={name: e91.TRAIN[name]+ADDITIONAL_TRAIN[name] for name in e91.PLANS}
    validation={name: e91.DEV[name]+GUARD_DEV[name] for name in e91.PLANS}
    trained_pairs=pairs[:12]
    full_train=e91.examples(expanded,trained_pairs,full_cross=False)
    dev=e91.examples(validation,dev_pairs,full_cross=False)
    import re
    all_tokens=sorted({word for group in expanded.values() for phrase in group
                       for word in re.findall(r'[a-z]+',phrase.lower())})
    vocab={word:i+2 for i,word in enumerate(all_tokens)}
    net,epoch=e91.learn_router(seed+500,full_train,dev,vocab,True)
    return (baseline, baseline_vocab),(net,vocab,epoch),{'old':len(baseline_train),'new':len(full_train),'new_dev':len(dev)}


def eval_group(model, vocab, experts, pairset, label, prompts):
    tasks=[(pair, phrase, e91.PLANS.index(label)) for pair in pairset for phrase in prompts]
    raw=e91.evaluate(model,tasks,vocab,experts)
    return {'accuracy':raw['accuracy'], 'cases':raw['total'],
            'errors':raw['sample_errors'][:6]}


def run(seed=20261113):
    assert_disjoint()
    torch.set_num_threads(1)
    foundation,experts,teach,heldout,scores=e91.frozen_experts(seed)
    assert min(scores.values())==1.0
    before={name:e91.fingerprint(model) for name,model in [('foundation',foundation)]+list(experts.items())}
    rng=random.Random(seed+991)
    available=[p for p in teach if p[0]!=p[1]]
    rng.shuffle(available)
    train_pairs=available[:12]
    dev_pairs=available[12:18]
    (baseline,b_vocab),(guard,g_vocab,ep),sizes=train_gate(seed,train_pairs,dev_pairs)
    assert all(before[name]==e91.fingerprint(model) for name,model in [('foundation',foundation)]+list(experts.items()))
    final_test=e91.examples(e91.TEST,heldout)
    baseline_main=e91.evaluate(baseline,final_test,b_vocab,experts)
    guard_main=e91.evaluate(guard,final_test,g_vocab,experts)
    probes={}
    for key,(label,prompts) in GUARD_TEST.items():
        probes[key]={
            'expected':label,
            'baseline':eval_group(baseline,b_vocab,experts,heldout,label,prompts),
            'trained_guard':eval_group(guard,g_vocab,experts,heldout,label,prompts),
        }
    abstain_keys=['conflicting','semantic','unrelated','unsupported_plan']
    false_execution=sum(probes[k]['trained_guard']['cases']-round(probes[k]['trained_guard']['accuracy']*probes[k]['trained_guard']['cases']) for k in abstain_keys)
    abstain_total=sum(probes[k]['trained_guard']['cases'] for k in abstain_keys)
    return {'seed':seed,'training_action_labels_supplied':True,
            'experts_unchanged':True,'expert_heldout':scores,
            'training_counts':sizes,'best_guard_epoch':ep,
            'supported_unseen_prompts_and_pairs':{
                'e91_baseline':baseline_main['accuracy'],'e92_guard':guard_main['accuracy'],
                'cases':len(final_test)},
            'heldout_probe_families':probes,
            'false_execution_rate_on_unanswerable':false_execution/abstain_total,
            'unanswerable_case_count':abstain_total,
            'limitations':[
                'Labels for training are supplied, not autonomously discovered',
                'Synthetic small phrase datasets and pretrained fixed-size operators',
                'Words in unseen test are partially familiar; not open-domain reasoning',
                'PENDING is a learned action class; this is not verified calibrated uncertainty',
                'Old weights unchanged by design, no official Mentra F1/F2',
                'No autonomous learning, no network growth, at most two operator steps',
            ]}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261114,20261115,20261116,20261117])
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    result={'experiment':'E92_intent_guard_over_frozen_ops','results':[run(s) for s in args.seeds]}
    text=json.dumps(result,indent=2)
    if args.output:open(args.output,'w',encoding='utf-8').write(text+'\n')
    print(text)
