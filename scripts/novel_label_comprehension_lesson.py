"""Preregistered one-hop novel-label comprehension lesson.

Research only: no architecture change, no promotion, accepted c91a3c2d… stays frozen.
Design: research/NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.data.documents import answer_windows, sample_row_indices
from mentra.evaluation.language import next_token_metrics
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import detailed_exam, make_doc
from three_hop_lesson import TRAIN_NONCE, build_3hop_broken
import auxiliary_binding_trainer as trainer
import evaluate_auxiliary_candidates as evaluator
import novel_label_lesson as n

SEEDS = (27182, 314159, 271831)
STEPS = 900
TRAIN_VOCAB_SEED = 99001
EXAM_VOCAB_SEED = 424242
OUT = ROOT / 'output/novel-label-comprehension-revised'
EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
GATES = {'held': 0.90, 'yes': 0.95, 'no': 0.95, 'retention': 0.95, 'letter': 0.40}
EXTRA_BROKEN_ROWS = 2000          # base recipe already has 2000 -> 4000 total
YES_WEIGHT, NO_WEIGHT = 2.0, 1.0  # fixed in preregistration, no post-result tuning


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exam_vocab():
    return n.FreshVocab(EXAM_VOCAB_SEED)


def novel_rows(vocab_seed: int, split: str, count: int, seed: int,
               random_labels: bool = False) -> list[dict]:
    """Balanced one-hop subject->category->group rows with novel label strings."""
    vocab = n.FreshVocab(vocab_seed)
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        category, _unused, superfamily = vocab.triple(split)
        wrong = vocab.other_s(split, superfamily)
        if random_labels and rng.random() < 0.5:
            superfamily, wrong = wrong, superfamily
        subject_pool = vocab.sub_train if split == 'train' else vocab.sub_held
        subject = subject_pool[index % len(subject_pool)]
        passage = (f'{subject} is a young {category}. '
                   f'The {category} is in the {superfamily} group.')
        for want, asked in (('yes', superfamily), ('no', wrong)):
            text = f'{passage} Is {subject} in the {asked} group?\n{want}.'
            rows.append(make_doc(f'nlc-{split}-{index:05d}-{want}', text, 'train',
                                 f'novel-comprehension:{split}:v1'))
    return rows


def build_records(parent_state: dict, seed: int, random_labels: bool = False) -> list[dict]:
    records = trainer.build_training_records(parent_state, seed)
    train_vocab = n.FreshVocab(TRAIN_VOCAB_SEED)
    held_vocab = exam_vocab()
    assert not train_vocab.all_strings & held_vocab.all_strings
    novel = novel_rows(TRAIN_VOCAB_SEED, 'train', 720, seed, random_labels)
    seen = {row['id'] for row in records}
    seen_text = {' '.join(row['text'].casefold().split()) for row in records}
    for row in novel:
        if row['id'] in seen:
            raise AssertionError('novel row id collision')
        seen.add(row['id'])
        seen_text.add(' '.join(row['text'].casefold().split()))
        records.append(row)
    added_broken = 0
    for offset in range(1, 6):
        for index, row in enumerate(build_3hop_broken(TRAIN_NONCE, 'train', seed + offset, 4000)):
            key = ' '.join(row['text'].casefold().split())
            if key in seen_text:
                continue
            seen_text.add(key)
            records.append(make_doc(f'nlc-broken-{seed}-{offset}-{index:04d}', row['text'],
                                    'train', 'novel-broken-rehearsal:train:v1'))
            added_broken += 1
            if added_broken >= EXTRA_BROKEN_ROWS:
                break
        if added_broken >= EXTRA_BROKEN_ROWS:
            break
    return records


def train_candidate(records, tokenizer, parent_state, out: Path, *, seed: int,
                    random_labels: bool) -> tuple[dict, int]:
    model = restore_model(parent_state)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(.9, .95), eps=1e-8,
                            weight_decay=.1)
    gen = torch.Generator().manual_seed(seed)
    train_records = [row for row in records if row['split'] == 'train']
    data = answer_windows(train_records, tokenizer, 128, split='train')
    row_weights = [YES_WEIGHT if row['text'].endswith('yes.') else NO_WEIGHT
                   for row in train_records]
    for _step in range(1, STEPS + 1):
        rows = sample_row_indices(data, 8, gen)
        x, y = data.inputs[rows], data.targets[rows]
        logits, _ = model(x, y)
        tokens = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=0,
                                 reduction='none').view(len(rows), -1)
        mask = (y != 0)
        per_row = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
        batch_weights = torch.tensor([row_weights[int(index)] for index in rows],
                                     dtype=per_row.dtype)
        loss = (per_row * batch_weights).sum() / batch_weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out.mkdir(parents=True, exist_ok=True)
    digest = weights_digest(model)
    provenance = {
        'schema': 'novel-comprehension-candidate-v1', 'seed': seed,
        'arm': 'control' if random_labels else 'correct',
        'parent_ledger_sha256': trainer.file_sha256(trainer.LEDGER),
        'training_records_sha256': trainer.records_sha256(records),
        'trainer_sha256': file_sha256(Path(__file__)),
        'tokenizer_sha256': tokenizer.sha256, 'steps': STEPS, 'lam': 0.0,
        'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0,
        'weights_sha256': digest, 'yes_weight': YES_WEIGHT, 'no_weight': NO_WEIGHT,
        'extra_broken_rows': EXTRA_BROKEN_ROWS,
    }
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'step': STEPS,
                'weights_sha256': digest, 'provenance': provenance}, out / 'state.pt')
    return provenance, len(data.inputs)


def audit(out: Path, seed: int, arm: str, fingerprint: dict) -> dict:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    parent = LanguageModel(LanguageConfig(**parent_state['config']))
    parent.load_state_dict(parent_state['model'], strict=True)
    checkpoint = torch.load(out / 'state.pt', map_location='cpu', weights_only=True)
    model = LanguageModel(LanguageConfig(**parent_state['config']))
    model.load_state_dict(checkpoint['model'], strict=True)
    evaluator.verify_checkpoint_provenance(checkpoint, model, fingerprint, seed, arm)
    exam = detailed_exam(model, tokenizer, novel_rows(EXAM_VOCAB_SEED, 'held', 180, seed))
    prior = {name: detailed_exam(model, tokenizer, rows)['exact_accuracy']
             for name, rows in evaluator.build_prior_exams().items()}
    parent_win = None
    from mentra.data.documents import windows
    prior_rows = trainer.load_prior_records(parent_state) if hasattr(trainer, 'load_prior_records') else []
    prior_rows = [row for row in prior_rows if row.get('split') == 'development']
    if prior_rows:
        parent_win = windows(prior_rows, tokenizer, 64, split='development')
    letter_delta = 0.0
    if parent_win is not None:
        letter_delta = round(next_token_metrics(model, parent_win)['loss'] -
                             next_token_metrics(parent, parent_win)['loss'], 4)
    passed = (exam['exact_accuracy'] >= GATES['held'] and
              exam['yes_recall'] >= GATES['yes'] and exam['no_recall'] >= GATES['no'] and
              min(prior.values()) >= GATES['retention'] and letter_delta <= GATES['letter'])
    return {'seed': seed, 'arm': arm, 'held': exam['exact_accuracy'],
            'yes_recall': exam['yes_recall'], 'no_recall': exam['no_recall'],
            'prior_scores': {k: round(v, 4) for k, v in sorted(prior.items())},
            'letter_delta': letter_delta, 'pass': passed}


def write_fingerprint(parent_state: dict, random_labels: bool) -> Path:
    by_seed = {}
    for seed in SEEDS:
        records = build_records(parent_state, seed, random_labels)
        by_seed[str(seed)] = {
            'sha256': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
            'count': len(records)}
    arm = 'control' if random_labels else 'correct'
    path = OUT / arm / 'training-fingerprint.json'
    if path.exists():
        raise FileExistsError(f'refusing to overwrite evidence: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema': 'novel-comprehension-fingerprint-v1', 'records_by_seed': by_seed,
        'seeds': list(SEEDS), 'steps': STEPS, 'lam': 0.0,
        'yes_weight': YES_WEIGHT, 'no_weight': NO_WEIGHT, 'extra_broken_rows': EXTRA_BROKEN_ROWS,
        'parent_checkpoint': 'output/academy/ledger/accepted.json',
        'parent_ledger_sha256': trainer.file_sha256(trainer.LEDGER),
        'trainer_sha256': file_sha256(Path(__file__)),
        'tokenizer_sha256': parent_state['tokenizer_sha256'],
        'optimizer': {'learning_rate': 1.5e-4, 'batch_size': 8, 'clip_norm': 1.0},
        'random_labels': random_labels}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    return path


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    parent_state = load(ledger['checkpoint'], expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(parent_state)
    trainer.verify_vocabulary_isolation()
    write_fingerprint(parent_state, False)
    write_fingerprint(parent_state, True)
    results = {}
    for random_labels, arm in ((False, 'correct'), (True, 'control')):
        fingerprint = json.loads((OUT / arm / 'training-fingerprint.json').read_text())
        results[arm] = []
        for seed in SEEDS:
            records = build_records(parent_state, seed, random_labels)
            out = OUT / arm / f'seed-{seed}'
            if (out / 'state.pt').exists():
                raise FileExistsError(f'refusing to overwrite candidate: {out}')
            _provenance, rows = train_candidate(records, tokenizer, parent_state, out,
                                                seed=seed, random_labels=random_labels)
            result = audit(out, seed, arm, fingerprint)
            results[arm].append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
            print(f'arm={arm} seed={seed} rows={rows}', flush=True)
    correct, control = results['correct'], results['control']
    control_by_seed = {r['seed']: r for r in control}
    wins = sum(r['held'] > control_by_seed[r['seed']]['held'] for r in correct)
    passes = sum(r['pass'] for r in correct)
    verdict = ('PASS' if passes == len(SEEDS) and wins >= 2 and
               sum(r['held'] for r in correct) > sum(r['held'] for r in control) else 'FAIL')
    print(f'correct_seed_passes={passes}/{len(SEEDS)} correct_beats_control={wins}/{len(SEEDS)}', flush=True)
    print(f'verdict={verdict} promotion=NOT_PERMITTED', flush=True)
    print('accepted_sha256=' + trainer.file_sha256(trainer.LEDGER), flush=True)


if __name__ == '__main__':
    main()
