"""V0.26 CPU exploratory bridge test: is passive negation blocked by missing 'was not'?

Two arms differ ONLY in a negative auxiliary clause in 24 of 120 new-task
batches: 'X did not V.' vs 'X was not V.'. The target 'X was not V by Y.'
is never shown. Holdout lexical combinations and old-skill sentinels are audited;
this is NOT an independent final test or a candidate for model promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .copy_curriculum import make_splits
from .order_curriculum import build_dataset
from .position_probe_v023 import old_sentinels, SOURCE, SOURCE_SHA
from .qa_data import QAExample, examples as qa_examples
from .semantic_factors_v025 import (
    BATCH, FORMS, LR, ROLES, SEEDS as OLD_SEEDS, evaluate, pairs, replay_batch,
    rows, schedule as v025_schedule,
)
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .syntax_curriculum import batched_answers

VERSION = 'mentra-v0.26-lexical-bridge-diagnostic-v1'
SEEDS = (2601, 2602)
ARMS = ('did_not_control', 'was_not_bridge')
STEPS, BATCH_SIZE, RATE = 160, BATCH, LR
AUX_PER_BLOCK = 3
BRIDGE_TEMPLATES = {
    'did_not_control': '{name} did not {verb}.',
    'was_not_bridge': '{name} was not {verb}.',
}


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def auxiliary_batch(seed, block_index, arm):
    training, _ = pairs()
    rng = random.Random(seed * 1009 + block_index * 17)
    examples = []
    for _ in range(BATCH_SIZE):
        actor, patient, verb = training[rng.randrange(len(training))]
        # The omitted-agent auxiliary is NOT the target passive-negative form.
        sentence = BRIDGE_TEMPLATES[arm].format(name=patient, verb=verb)
        examples.append(QAExample(sentence + '\nNegated? ', 'yes', 'negated', sentence))
    return examples


def new_task_batches(seed, arm):
    # Take EXACT same 96 V0.25 source batches in both arms.
    shuffled = v025_schedule(seed, 'shuffled')
    assert len(shuffled) == 120
    out = []
    base_index = 0
    aux_index = 0
    for new_step in range(120):
        if new_step % 15 in (0, 5, 10):
            batch = auxiliary_batch(seed, aux_index, arm)
            aux_index += 1
        else:
            batch = shuffled[base_index]
            base_index += 1
        out.append(batch)
    assert base_index == 96 and aux_index == 24
    assert all(len(batch) == BATCH_SIZE for batch in out)
    return out


def data_integrity():
    train, heldout = pairs()
    assert len(train) == 16 and len(heldout) == 24
    for arm in ARMS:
        assert arm in BRIDGE_TEMPLATES
    for seed in SEEDS:
        d = new_task_batches(seed, ARMS[0])
        w = new_task_batches(seed, ARMS[1])
        # All other rows are exactly equal, with identical step positions.
        for idx, (left, right) in enumerate(zip(d, w)):
            if idx % 15 in (0, 5, 10):
                assert all(x.answer == y.answer == 'yes' for x, y in zip(left, right))
                assert all('was not' not in x.sentence and 'did not' not in y.sentence
                           for x, y in zip(left, right))
                assert all(x.sentence.replace('did not', 'was not') == y.sentence
                           for x, y in zip(left, right))
            else:
                assert [(x.prompt, x.answer) for x in left] == [(y.prompt, y.answer) for y in right]
            for ex in left + right:
                assert len((ex.prompt + ex.answer + '\n').encode()) <= 65
                assert ' by ' not in ex.sentence if idx % 15 in (0,5,10) else True
        assert len(d) == len(w) == 120
    # Explicitly no sentence from the heldout target format occurs in new-task data.
    for seed in SEEDS:
        for arm in ARMS:
            target = {rows(ev, 'passive_negative')[0].sentence for ev in heldout}
            assert not target.intersection({ex.sentence for batch in new_task_batches(seed,arm) for ex in batch})
    return True


def protocol():
    data_integrity()
    tr, heldout = pairs()
    obj = {
        'version': VERSION,
        'code_sha256': digest(__file__), 'source_checkpoint': SOURCE,
        'source_sha256': SOURCE_SHA,
        'seeds': list(SEEDS), 'arms': list(ARMS), 'steps_per_arm': STEPS,
        'new_task_steps': 120, 'replay_steps': 40,
        'batch_size': BATCH_SIZE, 'learning_rate': RATE, 'gradient_clip_norm': 1.0,
        'cpu_threads': 2, 'source_train_pairs': [list(x) for x in tr],
        'source_heldout_pairs': [list(x) for x in heldout],
        'training_forms': ['active_positive', 'passive_positive', 'active_negative'],
        'auxiliary_templates': BRIDGE_TEMPLATES,
        'schedule_hashes': {str(seed): {arm: canonical_sha([[e.prompt for e in b] for b in new_task_batches(seed, arm)])
                                        for arm in ARMS} for seed in SEEDS},
        'comparison': 'Within each seed, same weights, optimizer, 96 matched base QA batches and 40 identical old-skill replay batches. At 24 matched auxiliary positions only did/was differs; both arms ask Negated? answer yes.',
        'outcomes': 'At step 0 and fixed step 160, score all four roles and all-four correctness for each train/heldout structure; report passive negative polarity separately. No checkpoint selection.',
        'limitations': ['Auxiliary clauses differ in grammar and semantic agency, not just token identity.',
                        'Same V0.10 research source for both seeds, so not independent initialization replications.',
                        'Heldout semantics, construction and sentence factors are related to earlier V0.25 exposed exploratory evaluation.',
                        'Old-skill sentinel set is too small for full regression claims.'],
        'no_final_test': True, 'no_weights_saved': True, 'no_promotion': True,
    }
    obj['protocol_sha256'] = canonical_sha(obj)
    return obj


def verify(frozen):
    if canonical_sha(frozen) != canonical_sha(protocol()):
        raise ValueError('Frozen protocol, code or generated training schedule changed')
    if frozen['protocol_sha256'] != canonical_sha({k: v for k, v in frozen.items() if k != 'protocol_sha256'}):
        raise ValueError('Protocol self hash invalid')
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('Source checkpoint SHA changed')


def auxiliary_accuracy(model, tok, events):
    out = {}
    for arm in ARMS:
        prompts = []
        for a,p,v in events:
            sentence = BRIDGE_TEMPLATES[arm].format(name=p,verb=v)
            prompts.append(sentence+'\nNegated? ')
        guesses = batched_answers(model, prompts, tok, limit=9, batch_size=32)
        out[arm] = {'correct':sum(x == 'yes' for x in guesses),'total':len(guesses)}
    return out


def run(frozen, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refuse overwrite')
    verify(frozen)
    torch.set_num_threads(2)
    token = ByteTokenizer()
    qa = qa_examples(1327)
    cp = make_splits(202605)
    order, _ = build_dataset(910)
    pools = {'order': order['train'], 'order_val':order['val'], 'qa':qa['train'], 'qa_val':qa['val'],
             'copy':cp['train'], 'copy_val':cp['val']}
    source = load_model(SOURCE, 'cpu')
    tr,heldout = pairs()
    initial = {
        'trained_semantics':evaluate(source,token,tr),
        'heldout_semantics':evaluate(source,token,heldout),
        'auxiliary':auxiliary_accuracy(source,token,heldout),
        'old_sentinels':old_sentinels(source,token,pools),
    }
    results={}
    begin=time.monotonic()
    for seed in SEEDS:
        results[str(seed)]={}
        for arm in ARMS:
            random.seed(seed); torch.manual_seed(seed)
            model=load_model(SOURCE,'cpu')
            opt=torch.optim.AdamW(model.parameters(),lr=RATE)
            curriculum=iter(new_task_batches(seed,arm))
            for step in range(1,STEPS+1):
                if (step-1)%20<15:
                    x,y=qa_batch(next(curriculum),token,'cpu')
                else:
                    x,y=replay_batch(seed,step,pools,token)
                model.train()
                _,loss=model(x,y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
            post={
                'last_train_loss':float(loss.item()),
                'trained_semantics':evaluate(model,token,tr),
                'heldout_semantics':evaluate(model,token,heldout),
                'auxiliary':auxiliary_accuracy(model,token,heldout),
                'old_sentinels':old_sentinels(model,token,pools),
            }
            results[str(seed)][arm]=post
            h=post['heldout_semantics']['passive_negative']
            print('v026',seed,arm,'passive_negative',h['complete'],'/',h['total'],
                  'negated',h['roles']['negated'],'/',h['total'],flush=True)
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('Source weights changed during run')
    payload={
        'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],'source_sha256':SOURCE_SHA,
        'initial':initial,'results':results,
        'elapsed_seconds':round(time.monotonic()-begin,3),
        'independent_final_scored':False,'no_weights_saved':True,'no_promotion':True,
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',type=Path)
    group.add_argument('--protocol',type=Path)
    parser.add_argument('--output',type=Path, default=Path('benchmarks/v0.26_lexical_bridge.json'))
    args=parser.parse_args()
    if args.freeze:
        if args.freeze.exists():
            raise FileExistsError(args.freeze)
        p=protocol()
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(p,indent=2)+'\n',encoding='utf-8')
        print('FROZEN',p['protocol_sha256'])
    else:
        run(json.loads(args.protocol.read_text(encoding='utf-8')),args.output)

if __name__=='__main__':
    main()
