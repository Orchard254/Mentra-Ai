"""Mentra V0.27: exploratory relation-record supervision vs direct question answers.

This is a *paired training-source diagnostic*, not genuine autonomous question
creation. Questions and semantic truths are constructed by a deterministic
synthetic data generator, not discovered by the student. Never save weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .copy_curriculum import make_splits
from .order_curriculum import build_dataset
from .position_probe_v023 import SOURCE, SOURCE_SHA, old_sentinels
from .qa_data import QAExample, examples as old_qa_examples
from .semantic_factors_v025 import replay_batch
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION = 'mentra-v0.27-relational-record-exploratory-v1'
NAMES = ('veka', 'moru', 'lapi', 'senu', 'doki', 'fesa')
OOD_NAMES = ('rano', 'buki')
VERBS = ('hit', 'cut', 'hurt')
ROLES = ('agent', 'patient', 'action', 'negated')
QUESTIONS = {'agent': 'Agent? ', 'patient': 'Patient? ',
             'action': 'Action? ', 'negated': 'Negated? '}
FORMS = {
    'active_positive': '{a} {v} {p}.',
    'passive_positive': '{p} was {v} by {a}.',
    'active_negative': '{a} did not {v} {p}.',
    'passive_negative': '{p} was not {v} by {a}.',
}
TRAIN_SEEDS = (2701, 2702)
ARMS = ('direct_qa', 'relation_record')
STEPS, BATCH, LR, NEW_PER_BLOCK = 160, 16, 0.0001, 15


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def split_events():
    universe = [(NAMES[i], NAMES[j], v) for i in range(len(NAMES))
                for j in range(i + 1, len(NAMES)) for v in VERBS]
    for attempt in range(100):
        rng = random.Random(270700 + attempt)
        rng.shuffle(universe)
        selected = universe[:12]
        if set(NAMES) == {x for a, b, v in selected for x in (a, b)} and set(VERBS) == {v for _, _, v in selected}:
            def orientations(items):
                return tuple(x for a, b, v in items for x in ((a, b, v), (b, a, v)))
            train = orientations(selected)
            heldout = orientations(universe[12:22])
            ood_base = tuple((a, b, VERBS[i % len(VERBS)])
                             for i, (a, b) in enumerate(((OOD_NAMES[0], NAMES[0]),
                                                         (NAMES[1], OOD_NAMES[1]),
                                                         (OOD_NAMES[1], NAMES[2]),
                                                         (NAMES[3], OOD_NAMES[0]))))
            return train, heldout, orientations(ood_base)
    raise RuntimeError('Unable to create lexically balanced training split')


def make_sentence(event, form: str, prefix: str = '') -> tuple[str, dict]:
    a, p, v = event
    sentence = prefix + FORMS[form].format(a=a, p=p, v=v)
    facts = {'agent': a, 'patient': p, 'action': v,
             'negated': 'yes' if 'negative' in form else 'no'}
    return sentence, facts


def encode_facts(facts: dict) -> str:
    return '|'.join((facts['agent'], facts['patient'], facts['action'],
                     '1' if facts['negated'] == 'yes' else '0'))


def decode_facts(raw: str) -> dict | None:
    parts = raw.strip().split('|')
    if len(parts) != 4 or any(not re.fullmatch('[a-z]{3,5}', s) for s in parts[:3]) or parts[3] not in ('0', '1'):
        return None
    return dict(zip(ROLES, (*parts[:3], 'yes' if parts[3] == '1' else 'no')))


def make_example(event, form: str, arm: str, role: str, prefix: str = '') -> QAExample:
    sentence, facts = make_sentence(event, form, prefix)
    if arm == 'direct_qa':
        prompt, answer = sentence + '\n' + QUESTIONS[role], facts[role]
    elif arm == 'relation_record':
        prompt, answer = sentence + '\nFacts? ', encode_facts(facts)
    else:
        raise ValueError(arm)
    item = QAExample(prompt, answer, role if arm == 'direct_qa' else 'facts', sentence)
    if len((prompt + answer + '\n').encode('utf-8')) > 65:
        raise ValueError('Training example exceeds 64-token context')
    return item


def question_catalog(facts: dict) -> list[dict]:
    """ORACLE catalogue, not the model's generated questions."""
    return [
        {'question': 'Who performed the action?', 'answer': facts['agent'], 'status': 'answerable'},
        {'question': 'Who received the action?', 'answer': facts['patient'], 'status': 'answerable'},
        {'question': 'Which action?', 'answer': facts['action'], 'status': 'answerable'},
        {'question': 'Was the event negated?', 'answer': facts['negated'], 'status': 'answerable'},
        {'question': 'Is ' + facts['agent'] + ' the agent?', 'answer': 'yes', 'status': 'answerable'},
        {'question': 'Is ' + facts['patient'] + ' the agent?', 'answer': 'no', 'status': 'answerable'},
        {'question': 'What color was the patient?', 'answer': 'not stated', 'status': 'unknown'},
    ]


def answer_catalog(pred: dict | None, truth: dict) -> dict:
    """Deterministic downstream resolver used for the record arm ONLY."""
    names = (truth['agent'], truth['patient'])
    if pred is None:
        return {'correct': 0, 'total': 7, 'coverage': 0}
    answers = [pred['agent'], pred['patient'], pred['action'], pred['negated'],
               'yes' if pred['agent'] == names[0] else 'no',
               'yes' if pred['agent'] == names[1] else 'no',
               'not stated']
    oracle = question_catalog(truth)
    return {'correct': sum(x == q['answer'] for x, q in zip(answers, oracle)), 'total': len(oracle), 'coverage': 1}


def matched_schedule(seed: int):
    """Same event, form, role, order and replay positions for both arms."""
    train, _, _ = split_events()
    rng = random.Random(seed * 1021 + 19)
    result = []
    for step in range(1, STEPS + 1):
        if (step - 1) % 20 < NEW_PER_BLOCK:
            rows = [(rng.randrange(len(train)), rng.randrange(len(FORMS)), (step + i) % len(ROLES))
                    for i in range(BATCH)]
            result.append({'type': 'new', 'samples': rows})
        else:
            result.append({'type': 'replay', 'step': step})
    return result


def validate_data():
    tr, heldout, ood = split_events()
    canonical = lambda e: (frozenset(e[:2]), e[2])
    assert len(tr) == 24 and len(heldout) == 20 and len(ood) == 8
    assert {canonical(x) for x in tr}.isdisjoint({canonical(x) for x in heldout})
    assert set(OOD_NAMES).isdisjoint(set(NAMES))
    assert all(any(y in OOD_NAMES for y in e[:2]) for e in ood)
    train_sent = {make_sentence(e, form)[0] for e in tr for form in FORMS}
    test_sent = {make_sentence(e, form)[0] for e in heldout for form in FORMS}
    assert not train_sent.intersection(test_sent)
    assert len(train_sent) == 96 and len(test_sent) == 80
    for e in (*tr, *heldout, *ood):
        for f in FORMS:
            s, facts = make_sentence(e, f)
            assert decode_facts(encode_facts(facts)) == facts
            assert len(question_catalog(facts)) == 7
            for arm in ARMS:
                for role in ROLES:
                    make_example(e, f, arm, role)
    assert all(len(matched_schedule(seed)) == STEPS for seed in TRAIN_SEEDS)
    return True


def protocol():
    validate_data()
    train, heldout, ood = split_events()
    p = {
        'version': VERSION, 'code_sha256': file_hash(__file__),
        'source_checkpoint': SOURCE, 'source_sha256': SOURCE_SHA,
        'names_train': list(NAMES), 'names_ood': list(OOD_NAMES), 'verbs': list(VERBS),
        'forms': FORMS, 'train_events': [list(x) for x in train],
        'heldout_events': [list(x) for x in heldout], 'new_name_events': [list(x) for x in ood],
        'seeds': list(TRAIN_SEEDS), 'arms': list(ARMS), 'steps': STEPS,
        'new_steps_per_arm': STEPS * NEW_PER_BLOCK // 20,
        'old_skill_replay_steps_per_arm': STEPS * (20 - NEW_PER_BLOCK) // 20,
        'batch_size': BATCH, 'optimizer': 'AdamW', 'learning_rate': LR,
        'clip_norm': 1.0, 'cpu_threads': 2,
        'matched_schedule_sha256': {str(s): sha_json(matched_schedule(s)) for s in TRAIN_SEEDS},
        'treatment': 'Same examples and steps; direct answer to one of four QA prompts vs compact four-field record target. Output supervision bytes are NOT equal and MUST be measured.',
        'record_schema': 'agent|patient|action|negated_bit (0=not negated;1=negated)',
        'oracle_questions': 'Seven queries from ground-truth slots, including a not-stated color query; templates are externally generated, not autonomous student questions.',
        'downstream_answerer': 'Deterministic resolver maps predicted record to answers; therefore record+resolver is a hybrid system, not autonomous language question answering.',
        'metrics': 'Step-0 and step-160 per-role exact, four-of-four, strict record parse coverage, resolver question accuracy; training bytes; earlier-order/QA/copy sentinels. Train/heldout/novel-name groups and Now-prefix stress.',
        'baseline': 'Rule-based oracle that already knows all four sentence templates; its strong performance is expected and measures synthetic-task simplicity.',
        'limitations': ['Same V0.10 source weights for two optimizer seeds, not independent initializations.',
                        'Four synthetic templates and known verbs; not natural language understanding.',
                        'Some grammatical families resemble previously exposed Mentra V0.25/V0.26 experiments.',
                        '4-field target gives more supervised answer bytes than one-field direct QA.',
                        'The learned record format itself and exact extraction objective could be harder than direct QA.',
                        'Only limited previous-task sentinels; not a full retention/promotion gate.'],
        'no_model_weights_saved': True, 'no_checkpoint_selection': True,
        'no_independent_final': True, 'no_promotion': True,
    }
    p['protocol_sha256'] = sha_json(p)
    return p


def verify(p):
    if sha_json(p) != sha_json(protocol()):
        raise ValueError('Protocol/code/schedule changed from freeze')
    if p['protocol_sha256'] != sha_json({k: v for k, v in p.items() if k != 'protocol_sha256'}):
        raise ValueError('Invalid protocol self hash')
    if file_hash(SOURCE) != SOURCE_SHA:
        raise ValueError('Source checkpoint hash mismatch')


def evaluate_arm(model, token, arm: str, events: tuple, prefix: str = ''):
    forms = tuple(FORMS)
    samples = [(e, f) for e in events for f in forms]
    counts = {f: {'complete': 0, 'total': len(events), 'roles': {r: 0 for r in ROLES},
                  'record_parse_valid': 0, 'derived_questions_correct': 0,
                  'derived_questions_total': 0} for f in forms}
    if arm == 'direct_qa':
        examples = [make_example(e, f, arm, role, prefix) for e, f in samples for role in ROLES]
        outputs = batched_answers(model, [x.prompt for x in examples], token, limit=12, batch_size=32)
        groups = [outputs[i:i+4] for i in range(0, len(outputs), 4)]
    else:
        examples = [make_example(e, f, arm, 'agent', prefix) for e, f in samples]
        outputs = batched_answers(model, [x.prompt for x in examples], token, limit=32, batch_size=32)
        groups = [[decode_facts(s)] for s in outputs]
    for (event, form), predictions in zip(samples, groups):
        true_facts = make_sentence(event, form, prefix)[1]
        if arm == 'direct_qa':
            guessed = dict(zip(ROLES, predictions))
        else:
            guessed = predictions[0]
        if guessed is not None:
            if arm == 'relation_record':
                counts[form]['record_parse_valid'] += 1
            for role in ROLES:
                counts[form]['roles'][role] += int(guessed[role] == true_facts[role])
            counts[form]['complete'] += int(all(guessed[r] == true_facts[r] for r in ROLES))
        if arm == 'relation_record':
            extra = answer_catalog(guessed, true_facts)
            counts[form]['derived_questions_correct'] += extra['correct']
            counts[form]['derived_questions_total'] += extra['total']
    return counts


def run(frozen, output: Path):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refuse to overwrite report')
    verify(frozen)
    torch.set_num_threads(2)
    tok = ByteTokenizer()
    train, heldout, ood = split_events()
    qa, cp, (order, _) = old_qa_examples(1327), make_splits(202605), build_dataset(910)
    pools = {'order': order['train'], 'order_val': order['val'], 'qa': qa['train'],
             'qa_val': qa['val'], 'copy': cp['train'], 'copy_val': cp['val']}
    source = load_model(SOURCE, 'cpu')
    baseline = {arm: {'heldout': evaluate_arm(source, tok, arm, heldout),
                      'old_sentinels': old_sentinels(source, tok, pools)} for arm in ARMS}
    results = {}
    start = time.monotonic()
    for seed in TRAIN_SEEDS:
        results[str(seed)] = {}
        schedule = matched_schedule(seed)
        for arm in ARMS:
            random.seed(seed)
            torch.manual_seed(seed)
            student = load_model(SOURCE, 'cpu')
            opt = torch.optim.AdamW(student.parameters(), lr=LR)
            supervised_answer_tokens = 0
            input_token_slots = 0
            for step, spec in enumerate(schedule, 1):
                if spec['type'] == 'new':
                    batch = [make_example(train[i], tuple(FORMS)[form_idx], arm, ROLES[role_idx])
                             for i, form_idx, role_idx in spec['samples']]
                    x, y = qa_batch(batch, tok, 'cpu')
                else:
                    x, y = replay_batch(seed, step, pools, tok)
                supervised_answer_tokens += int((y != -100).sum().item())
                input_token_slots += x.numel()
                student.train()
                _, loss = student(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
            results[str(seed)][arm] = {
                'last_training_loss': round(float(loss.item()), 8),
                'supervised_answer_bytes': supervised_answer_tokens,
                'padded_input_token_slots': input_token_slots,
                'training': evaluate_arm(student, tok, arm, train),
                'heldout': evaluate_arm(student, tok, arm, heldout),
                'new_names': evaluate_arm(student, tok, arm, ood),
                'heldout_now_prefix': evaluate_arm(student, tok, arm, heldout, 'Now '),
                'old_sentinels': old_sentinels(student, tok, pools),
            }
            h = results[str(seed)][arm]['heldout']
            print('V0.27', seed, arm,
                  'heldout all-four', sum(v['complete'] for v in h.values()),
                  '/', sum(v['total'] for v in h.values()),
                  'bytes', supervised_answer_tokens, flush=True)
    if file_hash(SOURCE) != SOURCE_SHA:
        raise RuntimeError('Original research checkpoint changed during experiment')
    report = {'version': VERSION, 'protocol_sha256': frozen['protocol_sha256'],
              'source_sha256': SOURCE_SHA, 'baseline': baseline, 'results': results,
              'elapsed_seconds': round(time.monotonic()-start, 3),
              'independent_final_examined': False, 'no_model_weights_saved': True,
              'no_model_promotion': True, 'oracle_questions_not_student_generated': True}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--freeze', type=Path)
    choice.add_argument('--protocol', type=Path)
    parser.add_argument('--output', type=Path, default=Path('benchmarks/v0.27_relational_records.json'))
    args = parser.parse_args()
    if args.freeze:
        if args.freeze.exists():
            raise FileExistsError(args.freeze)
        frozen = protocol()
        args.freeze.parent.mkdir(parents=True, exist_ok=True)
        args.freeze.write_text(json.dumps(frozen, indent=2) + '\n', encoding='utf-8')
        print('FROZEN', frozen['protocol_sha256'])
    else:
        run(json.loads(args.protocol.read_text(encoding='utf-8')), args.output)


if __name__ == '__main__':
    main()
