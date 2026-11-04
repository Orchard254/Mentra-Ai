"""V0.25: paired-versus-shuffled semantic-factor training (exploratory CPU study).

Train from a verified V0.10 checkpoint. The only new-task curriculum change
is grouping identical multiset of training QA rows into contrastive batches.
Measure actor/patient/action/polarity on known and heldout compositions.
Never train on heldout passive-negative combinations. No promotion or weights.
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
from .order_curriculum import NEW_SKILLS as OLD_ORDER, build_dataset
from .position_probe_v023 import old_sentinels, SOURCE, SOURCE_SHA
from .qa_data import QAExample, examples as qa_examples
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION = 'mentra-v0.25-semantic-factor-pairing-exploratory-v1'
SEEDS = (2501, 2502)
STEPS, BATCH, LR = 160, 16, 0.0001
ACTORS = ('nava', 'teli', 'bomo', 'sika', 'rupi', 'dase')
VERBS = ('hit', 'cut', 'hurt')  # identical surface in active past and passive participle
ROLES = ('agent', 'patient', 'action', 'negated')
QUESTIONS = {'agent': 'Agent? ', 'patient': 'Patient? ',
             'action': 'Action? ', 'negated': 'Negated? '}
FORMS = {
    'active_positive': '{a} {v} {p}.',
    'passive_positive': '{p} was {v} by {a}.',
    'active_negative': '{a} did not {v} {p}.',
    'passive_negative': '{p} was not {v} by {a}.',
}
TRAIN_FORMS = ('active_positive', 'passive_positive', 'active_negative')
ARM_NAMES = ('shuffled', 'paired')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pairs():
    universe = [(ACTORS[i], ACTORS[j], verb)
                for i in range(len(ACTORS)) for j in range(i + 1, len(ACTORS))
                for verb in VERBS]
    for attempt in range(100):
        rng = random.Random(250500 + attempt)
        rng.shuffle(universe)
        tr = universe[:8]
        if set(ACTORS) == {a for a, p, _ in tr} | {p for a, p, _ in tr} and set(VERBS) == {v for *_, v in tr}:
            test = universe[8:20]
            expanded = lambda items: tuple(e for a, p, v in items for e in ((a, p, v), (p, a, v)))
            return expanded(tr), expanded(test)
    raise AssertionError('Unbalanced training vocab')


def rows(event, form):
    a, p, verb = event
    if a == p:
        raise ValueError('Agent and patient must differ')
    sentence = FORMS[form].format(a=a, p=p, v=verb)
    expected = (a, p, verb, 'yes' if 'negative' in form else 'no')
    examples = []
    for role, answer in zip(ROLES, expected):
        ex = QAExample(sentence + '\n' + QUESTIONS[role], answer, role, sentence)
        if len((ex.prompt + ex.answer + '\n').encode('utf-8')) > 65:
            raise ValueError('Out of 64 token context: ' + ex.prompt)
        examples.append(ex)
    return examples


def schedule(seed, arm):
    """Matched sample counts for both arms; paired vs global-shuffled grouping."""
    train, _ = pairs()
    rng = random.Random(seed + 332)
    grouped = []
    for _ in range(10):
        order = list(range(len(train)))
        rng.shuffle(order)
        for k in range(0, 16, 2):
            batch = []
            for i in order[k:k+2]:
                for fmt in ('active_positive', 'passive_positive'):
                    batch.extend(rows(train[i], fmt))
            assert len(batch) == BATCH
            grouped.append(batch)
        rng.shuffle(order)
        for k in range(0, 16, 4):
            batch = []
            for i in order[k:k+4]:
                batch.extend(rows(train[i], 'active_negative'))
            assert len(batch) == BATCH
            grouped.append(batch)
    assert len(grouped) == 120
    rng.shuffle(grouped)
    if arm == 'paired':
        return grouped
    if arm == 'shuffled':
        flat = [row for b in grouped for row in b]
        rng.shuffle(flat)
        return [flat[i:i+BATCH] for i in range(0, len(flat), BATCH)]
    raise ValueError('Unknown arm')


def count_rows(batches):
    from collections import Counter
    return dict(Counter((row.prompt, row.answer, row.skill) for batch in batches for row in batch))


def replay_batch(seed, step, pools, token):
    rng = random.Random(seed * 104729 + step)
    slot = (step - 1) % 20
    if slot in (15, 16):
        training = pools['order']
        sample = [training[OLD_ORDER[rng.randrange(4)]][rng.randrange(12)] for _ in range(BATCH)]
    elif slot in (17, 18):
        training = pools['qa']
        skills = tuple(training)
        sample = [training[skills[rng.randrange(2)]][rng.randrange(48)] for _ in range(BATCH)]
    elif slot == 19:
        sample = [pools['copy'][rng.randrange(300)] for _ in range(BATCH)]
    else:
        raise ValueError('Not a replay step')
    return qa_batch(sample, token, 'cpu')


def evaluate(model, token, events):
    result = {}
    for form in FORMS:
        batch_rows = [row for event in events for row in rows(event, form)]
        actual = batched_answers(model, [e.prompt for e in batch_rows], token, limit=9, batch_size=32)
        per_role = {role: 0 for role in ROLES}
        all_correct = 0
        for i in range(0, len(batch_rows), 4):
            verdicts = [actual[i+j] == batch_rows[i+j].answer for j in range(4)]
            for role, correct in zip(ROLES, verdicts):
                per_role[role] += int(correct)
            all_correct += int(all(verdicts))
        result[form] = {'complete': all_correct, 'total': len(events), 'roles': per_role}
    return result


def validate_splits():
    tr, te = pairs()
    canonical = lambda s: frozenset((frozenset((a, p)), v) for a, p, v in s)
    assert len(tr) == 16 and len(te) == 24
    assert not canonical(tr) & canonical(te)
    assert all((p, a, v) in tr for a, p, v in tr)
    assert all((p, a, v) in te for a, p, v in te)
    tr_sentences = {row.sentence for event in tr for form in TRAIN_FORMS for row in rows(event, form)}
    test_sentences = {row.sentence for event in te for form in FORMS for row in rows(event, form)}
    assert tr_sentences.isdisjoint(test_sentences)
    assert len(tr_sentences) == 48 and len(test_sentences) == 96
    assert all(rows(event, 'passive_negative')[0].sentence not in tr_sentences for event in tr)
    for seed in SEEDS:
        p, q = schedule(seed, 'paired'), schedule(seed, 'shuffled')
        assert count_rows(p) == count_rows(q)
        assert len(p) == len(q) == 120
        assert all(len(b) == BATCH for b in p+q)
    return True


def protocol():
    train, heldout = pairs()
    p = dict(version=VERSION, source_checkpoint=SOURCE, source_sha256=SOURCE_SHA,
             code_sha256=file_hash(__file__), seeds=SEEDS, steps_per_arm=STEPS,
             batch_size=BATCH, lr=LR, cpu_threads=2, optimizer='AdamW',
             clip_norm=1.0, actors=ACTORS, verbs=VERBS,
             training_semantics=train, heldout_semantics=heldout,
             training_forms=TRAIN_FORMS, evaluation_forms=tuple(FORMS),
             target_roles=ROLES,
             source_semantic_independence='New synthetic actors/verbs; all test combinations disjoint including reversed events',
             teacher_difference='same training QA row multiset; paired counterfactual formats vs global shuffle',
             paired_schedule_sha256={str(s):canonical_hash([[e.prompt for e in b] for b in schedule(s,'paired')]) for s in SEEDS},
             shuffled_schedule_sha256={str(s):canonical_hash([[e.prompt for e in b] for b in schedule(s,'shuffled')]) for s in SEEDS},
             training_replay='15 new, 2 prior-order, 2 original QA, 1 copy per 20 updates; same replay samples at identical steps',
             eval_rule='At only step 0 and 160, score train and heldout semantics in 4 forms; complete all-four and per-role. Passive negative withheld from all new-task training.',
             interpretation='exploratory matched-exposure curriculum-order diagnostic, not full independent semantics or model release',
             no_checkpoint_selection=True, no_final_test=True, no_model_weights_saved=True, no_promotion=True,
             retention_limit='small old-order/QA/copy sentinels do not replace full previous-role gates')
    p['protocol_sha256'] = canonical_hash(p)
    return p


def verify(p):
    validate_splits()
    if canonical_hash(p) != canonical_hash(protocol()):
        raise ValueError('Frozen protocol, source code or schedule changed')
    if p['protocol_sha256'] != canonical_hash({k:v for k,v in p.items() if k != 'protocol_sha256'}):
        raise ValueError('Bad self hash')
    if file_hash(SOURCE) != SOURCE_SHA:
        raise ValueError('Source checkpoint SHA mismatch')


def run(frozen, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    verify(frozen)
    torch.set_num_threads(2)
    token = ByteTokenizer()
    qa = qa_examples(1327)
    cp = make_splits(202605)
    order, _ = build_dataset(910)
    pools = dict(order=order['train'], order_val=order['val'], qa=qa['train'], qa_val=qa['val'],
                 copy=cp['train'], copy_val=cp['val'])
    source = load_model(SOURCE, 'cpu')
    train, heldout = pairs()
    original = {'trained_semantics':evaluate(source, token, train),
                'heldout_semantics':evaluate(source, token, heldout),
                'old_sentinels': old_sentinels(source, token, pools)}
    results = {}
    t0 = time.monotonic()
    for seed in SEEDS:
        results[str(seed)] = {}
        for arm in ARM_NAMES:
            random.seed(seed);torch.manual_seed(seed)
            model = load_model(SOURCE, 'cpu')
            opt = torch.optim.AdamW(model.parameters(), lr=LR)
            batches = schedule(seed, arm)
            iteration = iter(batches)
            for step in range(1, STEPS+1):
                if (step-1) % 20 < 15:
                    x, y = qa_batch(next(iteration), token, 'cpu')
                else:
                    x, y = replay_batch(seed, step, pools, token)
                model.train()
                _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            results[str(seed)][arm] = {
                'loss_last_step':float(loss.item()),
                'trained_semantics':evaluate(model,token,train),
                'heldout_semantics':evaluate(model,token,heldout),
                'old_sentinels':old_sentinels(model,token,pools),
            }
            h = results[str(seed)][arm]['heldout_semantics']
            print('v025',seed,arm,'active',h['active_positive']['complete'],'/24',
                  'passive',h['passive_positive']['complete'],'/24',
                  'passive+neg',h['passive_negative']['complete'],'/24',flush=True)
    assert file_hash(SOURCE) == SOURCE_SHA
    report=dict(version=VERSION,protocol_sha256=frozen['protocol_sha256'],source_sha256=SOURCE_SHA,
                initial=original,results=results,elapsed_seconds=round(time.monotonic()-t0,3),
                no_model_weights_saved=True,no_promotion=True,independent_final_examined=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',type=Path)
    g.add_argument('--protocol',type=Path)
    ap.add_argument('--output',type=Path,default=Path('benchmarks/v0.25_semantic_factors.json'))
    args=ap.parse_args()
    if args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        validate_splits()
        p=protocol()
        args.freeze.write_text(json.dumps(p,indent=2)+'\n',encoding='utf-8')
        print('FROZEN',p['protocol_sha256'])
    else:
        run(json.loads(args.protocol.read_text(encoding='utf-8')),args.output)

if __name__=='__main__':main()
