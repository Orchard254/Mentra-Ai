"""Pre-registered additive binding readout: train/evaluate a frozen-base opt-in adapter.

research/ADDITIVE_BINDING_READOUT_DESIGN.md. No base weights change, no promotion.
Small readout trained on frozen hidden states from the accepted student; fixed gates.
"""
from __future__ import annotations
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.inference.language import (BIND_CUE, BindingReadout, _BIND_ID, _select_span,
                                       bind_with_readout, safe_passage_ids)
from mentra.tokenization.bpe import SPECIALS
import novel_label_lesson as n

LEDGER = Path('output/academy/ledger/accepted.json')
TOK = Path('runs/fresh-academy-v2/tokenizer.json')
GATES = dict(binding=0.90, per_class=0.95, sanity=0.95, condition=0.90)


def make_prompt(row: dict) -> str:
    body, ans = row['text'].splitlines()
    passage, qpart = body.rsplit(' Is ', 1)
    return f'{BIND_CUE}Is {qpart} IN: {passage}'


def features(model, tokenizer, prompt: str):
    """Frozen hidden states: query at the subject, values at passage positions."""
    question, passage_text = prompt[len(BIND_CUE):].split(' IN: ', 1)
    words = question.split()
    subject_text = words[1]
    q_ids, p_ids = tokenizer.encode(question), safe_passage_ids(tokenizer, passage_text)
    sub_ids = tokenizer.encode(subject_text)
    sub_start, _ = _select_span(model, q_ids, sub_ids)
    subject_pos = sub_start + len(sub_ids) - 1
    sep = SPECIALS['DOCSEP']
    seq = torch.tensor([[SPECIALS['BOS'], _BIND_ID, *q_ids, sep, *p_ids, sep]], dtype=torch.long)
    x = model.embedding(seq)
    for block in model.blocks:
        x = block(x, seq != 0)
    x = model.norm(x)[0]
    q_start = 2 + subject_pos
    passage_states = x[2 + len(q_ids) + 1:2 + len(q_ids) + 1 + len(p_ids)]
    return x[q_start].detach(), passage_states.detach()


def build_sets(seed: int):
    exam_vocab = n.FreshVocab(n.EXAM_SEED)
    train_vocab = n.FreshVocab(seed, exclude=exam_vocab.all_strings)
    train = n.build_binding_rows(train_vocab, n.COMPLETE_TRAIN_FORMS, 'train',
                                 count=180, seed=seed)
    exam = n.build_binding_rows(exam_vocab, n.COMPLETE_TRAIN_FORMS, 'development',
                                count=60, seed=n.EXAM_SEED)
    sanity = n.build_fresh_rows(exam_vocab, n.COMPLETE_TRAIN_FORMS, 'development', count=20)
    return train, exam, sanity


def extract(model, tokenizer, rows):
    Xs, Xp, mask, y = [], [], [], []
    for r in rows:
        s, p = features(model, tokenizer, make_prompt(r))
        Xs.append(s); Xp.append(p)
        mask.append(torch.ones(p.shape[0], dtype=torch.bool))
        y.append(0 if r['text'].rstrip().endswith('yes.') else 1)
    width = max(p.shape[0] for p in Xp)
    padded, masks = [], []
    for p, m in zip(Xp, mask):
        pad = width - p.shape[0]
        padded.append(torch.cat([p, torch.zeros(pad, p.shape[1])], dim=0) if pad else p)
        masks.append(torch.cat([m, torch.zeros(pad, dtype=torch.bool)]))
    return torch.stack(Xs), torch.stack(padded), torch.stack(masks), torch.tensor(y)


def train_readout(Xs, Xp, mask, y, d_model, seed, epochs=200, lr=3e-3):
    torch.manual_seed(seed)
    readout = BindingReadout(d_model)
    opt = torch.optim.Adam(readout.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    readout.train()
    for _ in range(epochs):
        idx = torch.randperm(len(y))
        for start in range(0, len(y), 32):
            batch = idx[start:start + 32]
            opt.zero_grad()
            logits = readout.read(Xs[batch], Xp[batch], mask[batch])
            loss = loss_fn(logits, y[batch])
            loss.backward(); opt.step()
    readout.eval()
    return readout


def evaluate(model, tokenizer, readout, rows):
    correct, yes_ok, no_ok = 0, 0, 0
    conditions = defaultdict(lambda: [0, 0])
    for r in rows:
        out = bind_with_readout(model, tokenizer, make_prompt(r), readout)
        got = out['continuation'].strip().startswith('yes.')
        want = r['text'].rstrip().endswith('yes.')
        correct += got == want
        if want: yes_ok += got
        else: no_ok += not got
        parts = r['family'].split(':')
        if parts[0] == 'binding':
            for key in (f'arr:{parts[2]}', f'order:{parts[3]}', f'pos:{parts[4]}'):
                conditions[key][1] += 1; conditions[key][0] += got == want
    n_rows = len(rows)
    return dict(acc=correct / n_rows, yes_rec=yes_ok / max(1, sum(r['text'].rstrip().endswith('yes.') for r in rows)),
                no_rec=no_ok / max(1, sum(not r['text'].rstrip().endswith('yes.') for r in rows)),
                conditions={k: v[0] / v[1] for k, v in conditions.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=27182)
    ap.add_argument('--out-base', default='output/binding-readout')
    ap.add_argument('--epochs', type=int, default=200)
    args = ap.parse_args()
    a = json.load(open(LEDGER))
    state = load(a['checkpoint'], expected_sha256=a['checkpoint_sha256'])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    parent_sha = weights_digest(model)
    train, exam, sanity = build_sets(args.seed)
    print(f'rows train/exam/sanity: {len(train)}/{len(exam)}/{len(sanity)}', flush=True)
    Xs, Xp, mask, y = extract(model, tokenizer, train)
    readout = train_readout(Xs, Xp, mask, y, model.cfg.d_model, args.seed, args.epochs)
    readout.parent_weights_sha256 = parent_sha
    res = evaluate(model, tokenizer, readout, exam)
    san = evaluate(model, tokenizer, readout, sanity)
    checks = {
        'binding>=0.90': res['acc'] >= GATES['binding'],
        'binding_yes>=0.95': res['yes_rec'] >= GATES['per_class'],
        'binding_no>=0.95': res['no_rec'] >= GATES['per_class'],
        'sanity>=0.95': san['acc'] >= GATES['sanity'],
        **{f'{k}>=0.90': v >= GATES['condition'] for k, v in res['conditions'].items()},
    }
    out = Path(args.out_base) / f'seed-{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema='mentra-binding-v1', parent_weights_sha256=parent_sha,
                   tokenizer_sha256=tokenizer.sha256, seed=args.seed,
                   tensors={k: v.detach().clone() for k, v in readout.state_dict().items()})
    torch.save(payload, out / 'binding.pt')
    result = dict(lesson_id='V2/inference/binding-readout', seed=args.seed,
                  passed=all(checks.values()), failed=[k for k, v in checks.items() if not v],
                  score=res, sanity=san, base_changed=weights_digest(model) != parent_sha,
                  adapter=str((out / 'binding.pt').resolve()))
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('passed', result['passed'], 'failed', result['failed'],
          'acc', round(res['acc'], 4), 'yes', round(res['yes_rec'], 4),
          'no', round(res['no_rec'], 4), 'sanity', round(san['acc'], 4), flush=True)
    print('conditions', {k: round(v, 4) for k, v in res['conditions'].items()}, flush=True)


if __name__ == '__main__':
    main()
