"""Arm B control prior for the matched-cost transfer test (research/TRANSFER_MATCHED_DESIGN_V3.md).

Train from 5093732c (category only) on an IRRELEVANT, format-matched yes/no lesson of IDENTICAL
cost (2800 steps, full rehearsal, same optimizer) — context-fact verification on random
subject/purpose pairs — NOT chains. The student already knows this format, so it is pure practice.
Then three-hop is trained from this control checkpoint to compare against Arm A (5921b1b0).
No promotion, no ledger write. Accepted student c91a3c2d untouched.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import select
from mentra.training.language import LanguageOptions, train
from mentra.tokenization.bpe import ByteBPE
from consolidate_lessons import load_prior_records, read_jsonl, EARLY_TRAIN_SETS
from context_facts import FORMS as CF, PURPOSES, fact_rows
from context_passages import passage_rows
from greetings_lesson import NAMES_TRAIN, greeting_rows
from semantic_roles import NOUNS as SN, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows
import role_generalization as rg, negative_facts as nf

LEDGER = Path('output/academy/ledger')
TOK = Path('runs/fresh-academy-v2/tokenizer.json')
PRIOR_CP = Path('output/category-relation-v3/seed-16180/step-00002800.pt')  # = 5093732c
ACCEPTED_WEIGHTS = '5093732c0d0783260f3385c3cd0cd43bce25626c3fa1a40c785b418705cab72e'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=27182)
    ap.add_argument('--steps', type=int, default=2800)
    ap.add_argument('--out-base', default='output/transfer-control')
    ap.add_argument('--portable-parent-file-sha', default=None,
                    help='research-only: trust parent by byte-level file SHA and recompute the '
                         'serializer-dependent weights digest in this environment (Colab).')
    args = ap.parse_args()
    out = Path(args.out_base) / f'seed-{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    try:
        ledger_parent = accepted(LEDGER)
    except FileNotFoundError:
        # Fresh Linux checkout: the ledger records a Windows-absolute path whose digest
        # covers it. Parent identity is still pinned by ACCEPTED_WEIGHTS below.
        ledger_parent = {}
    if args.portable_parent_file_sha:
        from portable_checkpoint import load_portable
        pstate = load_portable(PRIOR_CP, args.portable_parent_file_sha)
        # byte-level file SHA above replaces the digest identity check
    else:
        pstate = load(PRIOR_CP)
        if pstate['weights_sha256'] != ACCEPTED_WEIGHTS:
            raise SystemExit('control prior parent is not 5093732c')
    parent = dict(ledger_parent)
    parent.update({'weights_sha256': pstate['weights_sha256'], 'checkpoint': str(PRIOR_CP.resolve()),
                   'checkpoint_sha256': file_sha256(PRIOR_CP), 'lesson_id': pstate['lesson_id']})
    print(f'CONTROL PRIOR parent: {parent["lesson_id"]} | {parent["weights_sha256"][:16]}', flush=True)

    rng = random.Random(args.seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    pairs = [(a, b) for a in SN for b in SN if a != b]; rng.shuffle(pairs)
    comb = [(a, b) for a in vocab for b in vocab if a != b]; rng.shuffle(comb)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]; rng.shuffle(triples)
    singles = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(CF))]; rng.shuffle(singles)
    cued = [r for p in PRIOR_EXAMS.values() for r in read_jsonl(p.parent / 'train.jsonl')]
    early = []
    for p in EARLY_TRAIN_SETS:
        s = read_jsonl(p); rng.shuffle(s); early.extend(s[:1500 // len(EARLY_TRAIN_SETS)])
    abst = []
    ar = random.Random(args.seed + 11)
    while len(abst) < 1500:
        a, b, z = ar.sample(SN, 3); abst.append((a, b, z, 0, 0))
    # IRRELEVANT new skill: context-fact verification (format-matched yes/no, no chains)
    fact_train = fact_rows(singles[:2500], 'train')
    for r in fact_train:                       # unique IDs — avoid collision with rehearsal fact rows
        r['id'] = r['id'].replace('cf-train-', 'ctrl-train-')
    fact_dev = fact_rows(singles[3000:3060], 'development')
    for r in fact_dev:
        r['id'] = r['id'].replace('cf-development-', 'ctrl-development-')
    passage_items = []
    while len(passage_items) < 400:
        s1, s2 = rng.sample(vocab, 2)
        passage_items.append((s1, rng.choice(PURPOSES), rng.randrange(len(CF)),
                              s2, rng.choice(PURPOSES), rng.randrange(len(CF)), rng.choice((1, 2))))
    rehearsal = (cued + cue_free_variant(cued, 'train') + early + greeting_rows(NAMES_TRAIN, 'train')
                 + role_rows(pairs[:300], 'train') + word_class_rows(pairs[:20], 'train')
                 + transform_rows(pairs[:200], 'train') + construction_rows(comb[:400], 'train')
                 + paragraph_rows(triples[:400], 'train')
                 + fact_rows(singles[500:1200], 'train') + passage_rows(passage_items[:300], 'train')
                 + nf.build_contrast(__import__('two_hop_chaining_lesson').make_twofact_items(args.seed + 10, 2000), 'train')
                 + rg.abstain_contrast_rows(abst, 'train', 'ctrl_uac'))
    ret_rows = load_prior_records(pstate)
    ret_ids = tuple(sorted({i for i, h, s in pstate['sources']['receipts'] if s == 'development'}))
    records, seen, keys = [], set(), set()
    for r in ret_rows + rehearsal + fact_train + fact_dev:
        k = ' '.join(r['text'].casefold().split())
        if r['id'] in seen or k in keys: continue
        seen.add(r['id']); keys.add(k); records.append(r)
    train_ids = tuple(r['id'] for r in rehearsal + fact_train if r['id'] in seen)
    dev_ids = tuple(r['id'] for r in fact_dev if r['id'] in seen)
    origin = {**pstate, 'replay_ids': (), 'retention_ids': tuple(i for i in ret_ids if i in seen),
              'parent': {'sha256': parent['checkpoint_sha256'], 'weights_sha256': parent['weights_sha256'],
                         'lesson_id': parent['lesson_id'], 'path': parent['checkpoint']}}
    opts = LanguageOptions(total_steps=args.steps, sequence_length=64, batch_size=8,
                           learning_rate=1.5e-4, eval_every=max(250, args.steps // 5),
                           profile='foundation', stages=('letters', 'sentences'),
                           lesson_id='V2/transfer-control/irrelevant-prior', training_ids=train_ids,
                           development_ids=dev_ids, answer_masked=True,
                           allow_new_sources_with_frozen_tokenizer=True, max_runtime_seconds=3600.0)
    report = train(records, ByteBPE.load(TOK), out, opts, _continuation=origin)
    st = load(report['checkpoint'])
    print(f'CONTROL PRIOR done seed {args.seed}: step {report["step"]} weights {st["weights_sha256"][:16]}', flush=True)


if __name__ == '__main__':
    main()
