"""Pre-registered novel-label composition lesson (research/NOVEL_LABEL_COMPOSITION_LESSON_PLAN.md).

Research arm only: no ledger write, no promotion. Trains the accepted three-hop student on
three-fact chains whose labels are NOVEL, and gates on a DIFFERENT held-novel vocabulary with
held-out question phrasings. Full three-hop/category/two-hop rehearsal + 3000 abstain rows.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path

import torch
from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import select, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train
from consolidate_lessons import load_prior_records, read_jsonl, EARLY_TRAIN_SETS
from category_relation_lesson import (make_doc, detailed_exam, build_category_rows,
                                      TRAIN_FORMS as CAT_FORMS, TRAIN_NONCE, SEALED_NONCE, EXAM_SEED,
                                      make_patient_rows, make_twofact_items)
from three_hop_lesson import build_3hop_rows, build_3hop_broken, TRAIN_THIRD, HELD_THIRD
from two_hop_chaining_lesson import build_chain_rows as build_2hop_rows, TRAIN_CHAIN_FORMS as HOP2_FORMS
from context_facts import FORMS as CF, PURPOSES, fact_rows
from greetings_lesson import NAMES_TRAIN, greeting_rows
from semantic_roles import NOUNS as SN, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows
import role_generalization as rg, negative_facts as nf

LEDGER = Path('output/academy/ledger')
TOK = Path('runs/fresh-academy-v2/tokenizer.json')
QUESTION = 'Is {a} in the {q} group?'
TRAIN_THIRD_FORMS = [
    'The {c} is in the {s} group.',
    'The {c} belongs to the {s} group.',
    'The {c} is a member of the {s} group.',
]
HELD_THIRD_FORMS = [
    'The {c} is classified in the {s} group.',
    'The {c} is one of the {s} group.',
]
# Consistent (parent, category, superfamily) triples — disjoint vocabularies.
TRAIN_TRIPLES = [('wren','glide','aerial'), ('thorn','drift','damp'), ('vane','bloom','gloss'),
                 ('lint','shard','brine'), ('moss','pulse','ember'), ('fern','tide','hollow'),
                 ('quil','flare','solar'), ('rost','gale','brisk'), ('skep','mire','loamy'),
                 ('tram','frost','crisp'), ('nent','glint','sheen'), ('pork','dune','arid')]
HELD_TRIPLES = [('sorn','flim','zephy'), ('dake','grom','lume'), ('pel','pesh','doria'),
                ('vusk','tarrow','karn'), ('yent','vume','ossen'), ('mori','zil','vay')]
ENTITIES = ['blik', 'chom', 'durn', 'flet', 'grib', 'hulk', 'jond', 'klap', 'murn', 'nork',
            'polt', 'quirk', 'rosk', 'sken', 'tral', 'vimm', 'womp', 'yall', 'zorn', 'kael',
            'pike', 'dolt', 'fenk', 'gorm', 'hark', 'jute', 'kest', 'lorn', 'mazz', 'nuff']


def build_rows(triples, forms, split, seed, count, broken=False):
    """Balanced minimal pairs: identical passage, only the queried superfamily changes."""
    rng = random.Random(seed)
    anchors = [(a, t, fi) for fi in range(len(forms)) for a in ENTITIES for t in triples]
    rng.shuffle(anchors)
    rows, seen = [], set()
    for a, (b, c, s), fi in anchors[:count]:
        passage = f'{a} is a young {b}. The {b} is a {c}. {forms[fi].format(c=c, s=s)}'
        others = [t[2] for t in triples if t[2] != s]
        if not others:
            continue
        for want, q in (('yes', s), ('no', rng.choice(others))):
            text = f'{passage} {QUESTION.format(a=a, q=q)}\n{want}.'
            if text in seen:
                continue
            seen.add(text)
            rows.append(make_doc(f'nl-{split}-{len(rows):06d}', text, split,
                                 f'novel-label:{split}:v1'))
    return rows


def build_broken(triples, forms, split, seed, count):
    """Third fact about a DIFFERENT category; query its superfamily => no."""
    rng = random.Random(seed)
    rows, seen = [], set()
    anchors = [(a, t1, t2, fi) for fi in range(len(forms)) for a in ENTITIES
               for t1 in triples for t2 in triples if t1[2] != t2[2]]
    rng.shuffle(anchors)
    for a, (b, c, s), (_, c2, s2), fi in anchors[:count]:
        passage = f'{a} is a young {b}. The {b} is a {c}. {forms[fi].format(c=c2, s=s2)}'
        text = f'{passage} {QUESTION.format(a=a, q=s2)}\nno.'
        if text in seen:
            continue
        seen.add(text)
        rows.append(make_doc(f'nlbroken-{split}-{len(rows):06d}', text, split,
                             f'novel-broken:{split}:v1'))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=27182)
    ap.add_argument('--steps', type=int, default=2800)
    ap.add_argument('--out-base', required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    out = Path(args.out_base) / ('smoke' if args.smoke else f'seed-{args.seed}')
    out.mkdir(parents=True, exist_ok=True)
    steps = 100 if args.smoke else args.steps

    parent = accepted(LEDGER)
    pstate = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
    if pstate['weights_sha256'] != parent['weights_sha256']:
        raise SystemExit('parent is not the accepted student')

    # NEW SKILL (train-novel vocab) + held-novel exam with held-out phrasings
    train_new = build_rows(TRAIN_TRIPLES, TRAIN_THIRD_FORMS, 'train', args.seed, count=2400)
    sealed = build_rows(HELD_TRIPLES, TRAIN_THIRD_FORMS, 'sealed', EXAM_SEED, count=120)
    held = build_rows(HELD_TRIPLES, HELD_THIRD_FORMS, 'development', EXAM_SEED, count=80)
    held_same_form = build_rows(HELD_TRIPLES, TRAIN_THIRD_FORMS, 'development', EXAM_SEED, count=80)
    broken = build_broken(TRAIN_TRIPLES, TRAIN_THIRD_FORMS, 'train', args.seed, count=1200)
    broken_exam = build_broken(HELD_TRIPLES, TRAIN_THIRD_FORMS, 'development', EXAM_SEED, count=60)

    tok = ByteBPE.load(TOK)
    # retention exams: all prior accepted skills (coverage contract)
    hop2_exam = build_2hop_rows(SEALED_NONCE, HOP2_FORMS, 'development', EXAM_SEED, count=80)
    cat_exam = build_category_rows(SEALED_NONCE, CAT_FORMS, 'development', EXAM_SEED, count=80)
    all_pairs = [(a, b) for a in SN for b in SN if a != b]; random.Random(606).shuffle(all_pairs)
    patient_exam = make_patient_rows([random.Random(606).sample(SN, 2) for _ in range(60)], 'development')
    abstain_exam = rg.abstain_exam_rows(SN, 60, 'development', 'nl_ab', 707)
    twofact_exam = nf.build_mirrored(make_twofact_items(EXAM_SEED + 9, 60), 'development')
    agent_exam = role_rows(all_pairs[800:830], 'development', agent_only=True)
    fact_exam = fact_rows([(s, p, f) for s in sorted({w for ws in THEMES.values() for w in ws})
                           for p in PURPOSES for f in range(len(CF))][1800:1860], 'development')

    rng = random.Random(args.seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    cued = [r for p in PRIOR_EXAMS.values() for r in read_jsonl(p.parent / 'train.jsonl')]
    early = []
    for p in EARLY_TRAIN_SETS:
        s = read_jsonl(p); rng.shuffle(s); early.extend(s[:1500 // len(EARLY_TRAIN_SETS)])
    comb = [(a, b) for a in vocab for b in vocab if a != b]; rng.shuffle(comb)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]; rng.shuffle(triples)
    singles = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(CF))]; rng.shuffle(singles)
    abst = []
    arng = random.Random(args.seed + 11)
    while len(abst) < 3000:                       # proven 3000 anti-regression rows
        a, b, z = arng.sample(SN, 3); abst.append((a, b, z, 0, 0))
    rehearsal = (cued + cue_free_variant(cued, 'train') + early + greeting_rows(NAMES_TRAIN, 'train')
                 + role_rows(all_pairs[:300], 'train') + word_class_rows(all_pairs[:20], 'train')
                 + transform_rows(all_pairs[:200], 'train') + construction_rows(comb[:400], 'train')
                 + paragraph_rows(triples[:400], 'train') + fact_rows(singles[:500], 'train')
                 + nf.build_contrast(make_twofact_items(args.seed + 10, 2000), 'train')
                 + rg.abstain_contrast_rows(abst, 'train', 'nl_uac')
                 + build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', args.seed, count=1500)
                 + build_2hop_rows(TRAIN_NONCE, HOP2_FORMS, 'train', args.seed, count=3000)
                 + build_category_rows(TRAIN_NONCE, CAT_FORMS, 'train', args.seed, count=1200))

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate['sources']['receipts'] if s == 'development'}))
    records, seen_ids, seen_text = [], set(), set()
    for r in retention_rows + rehearsal + train_new + broken + cat_exam:
        key = ' '.join(r['text'].casefold().split())
        if r['id'] in seen_ids or key in seen_text:
            continue
        seen_ids.add(r['id']); seen_text.add(key); records.append(r)
    training_ids = tuple(r['id'] for r in rehearsal + train_new + broken if r['id'] in seen_ids)
    dev_ids = tuple(r['id'] for r in sealed + held + held_same_form if r['id'] in seen_ids)
    origin = {**pstate, 'replay_ids': (), 'retention_ids': tuple(i for i in retention_ids if i in seen_ids),
              'parent': {'sha256': parent['checkpoint_sha256'], 'weights_sha256': parent['weights_sha256'],
                         'lesson_id': parent['lesson_id'], 'path': parent['checkpoint']}}
    opts = LanguageOptions(total_steps=steps, sequence_length=64, batch_size=8,
                           learning_rate=1.5e-4, eval_every=max(250, steps // 5),
                           profile='foundation', stages=('letters', 'sentences'),
                           lesson_id='V2/comprehension/novel-label-composition',
                           training_ids=training_ids, development_ids=dev_ids,
                           answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
                           max_runtime_seconds=3600.0)
    t0 = time.time()
    report = train(records, tok, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)
    state = load(report['checkpoint'])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        'sealed_novel': detailed_exam(model, tokenizer, sealed),
        'held_novel': detailed_exam(model, tokenizer, held),
        'held_novel_sameform': detailed_exam(model, tokenizer, held_same_form),
        'broken_novel': detailed_exam(model, tokenizer, broken_exam),
        'twohop': detailed_exam(model, tokenizer, hop2_exam),
        'category': detailed_exam(model, tokenizer, cat_exam),
        'agent': detailed_exam(model, tokenizer, agent_exam),
        'patient': detailed_exam(model, tokenizer, patient_exam),
        'twofact': detailed_exam(model, tokenizer, twofact_exam),
        'abstain': detailed_exam(model, tokenizer, abstain_exam),
        'facts': detailed_exam(model, tokenizer, fact_exam),
    }
    prior_win = windows(retention_rows, tok, 64, split='development')
    before = next_token_metrics(restore_model(load(parent['checkpoint'])), prior_win)['loss']
    after = next_token_metrics(model, prior_win)['loss']
    checks = {
        'sealed>=0.95': scores['sealed_novel']['exact_accuracy'] >= 0.95,
        'sealed_yes>=0.95': scores['sealed_novel']['yes_recall'] >= 0.95,
        'sealed_no>=0.95': scores['sealed_novel']['no_recall'] >= 0.95,
        'held_novel>=0.90': scores['held_novel']['exact_accuracy'] >= 0.90,
        'held_novel_sameform>=0.90': scores['held_novel_sameform']['exact_accuracy'] >= 0.90,
        'broken>=0.90': scores['broken_novel']['exact_accuracy'] >= 0.90,
        'termination': all(v['termination_rate'] >= 1.0 for v in scores.values()),
        **{f'ret_{k}>=0.95': scores[k]['exact_accuracy'] >= 0.95
           for k in ['twohop', 'category', 'agent', 'patient', 'twofact', 'abstain', 'facts']},
        'letter<=0.40': (after - before) <= 0.40,
    }
    passed = all(checks.values())
    result = {'lesson_id': 'V2/comprehension/novel-label-composition', 'seed': args.seed,
              'steps': steps, 'wall_time_sec': wall, 'passed': passed,
              'failed_gates': [k for k, v in checks.items() if not v],
              'scores': {k: {'n': v['n'], 'acc': v['exact_accuracy'], 'yes_rec': v['yes_recall'],
                             'no_rec': v['no_recall'], 'term': v['termination_rate']}
                         for k, v in scores.items()},
              'letter_loss_before': before, 'letter_loss_after': after,
              'weights': state['weights_sha256'], 'checkpoint': str(report['checkpoint'])}
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Status: {'PASSED' if passed else 'FAILED'} | failed={result['failed_gates']} | "
          f"sealed={scores['sealed_novel']['exact_accuracy']} "
          f"held={scores['held_novel']['exact_accuracy']} "
          f"held_sameform={scores['held_novel_sameform']['exact_accuracy']} | "
          f"ret_twohop={scores['twohop']['exact_accuracy']} "
          f"ret_cat={scores['category']['exact_accuracy']}", flush=True)


if __name__ == '__main__':
    main()
