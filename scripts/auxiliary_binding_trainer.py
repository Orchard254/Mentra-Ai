"""Opt-in research trainer: masked subject-to-chain sequence supervision.

The canonical next-token lesson is unchanged. For each binding row, an auxiliary
example is built from the passage plus a direct subject prompt; only the subject's
own superfamily sequence is supervised. This teaches retrieval of the
subject-to-chain relationship, not prediction of arbitrary question positions.
Research-only; no promotion.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from mentra.artifacts.language import restore_model, weights_digest
from mentra.data.documents import answer_windows, sample_row_indices
from mentra.tokenization.bpe import ByteBPE

from category_relation_lesson import (TRAIN_FORMS as CAT_FORMS, TRAIN_NONCE,
                                      make_twofact_items)
from consolidate_lessons import EARLY_TRAIN_SETS, load_prior_records, read_jsonl
from context_facts import FORMS as CF_FORMS, PURPOSES, fact_rows
from greetings_lesson import NAMES_TRAIN, greeting_rows
from negative_facts import build_contrast as build_twofact_contrast
from role_generalization import abstain_contrast_rows
from semantic_roles import NOUNS as SN, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from three_hop_lesson import TRAIN_THIRD, build_3hop_rows
from transformations import transform_rows
from two_hop_chaining_lesson import TRAIN_CHAIN_FORMS as HOP2_FORMS, build_chain_rows as build_2hop_rows
from word_classes import word_class_rows
import novel_label_lesson as n
import role_generalization as rg

TRAIN_SEEDS = (27182, 314159, 271831)
EXAM_VOCAB_SEEDS = (99001, 99991, 424242)
LEDGER = Path('output/academy/ledger/accepted.json')


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records_sha256(records) -> str:
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


QRE = re.compile(r'Is (\w+) in the (\w+) group\?')
SFRE = re.compile(
    r'The \w+ (?:is in|belongs to|is a member of|falls into|is listed in|'
    r'is placed in|is categorized in|is part of) the (\w+) group\.')


@dataclass(frozen=True)
class AuxTarget:
    subject: str
    superfamily: str
    subject_ids: tuple[int, ...]
    superfamily_ids: tuple[int, ...]
    question: str


def aux_target(row: dict, tokenizer: ByteBPE, random_labels: bool = False) -> AuxTarget | None:
    """Resolve the queried subject to its own chain's superfamily."""
    body = row['text'].splitlines()[0]
    match = QRE.search(body)
    if not match:
        return None
    subject, asked = match.groups()
    families = SFRE.findall(body)
    subjects = re.findall(r'(\w+) is a young \w+\.', body)
    if len(families) != 2 or len(subjects) != 2 or subject not in subjects:
        return None
    family = families[1 - subjects.index(subject)] if random_labels else families[subjects.index(subject)]
    return AuxTarget(
        subject=subject,
        superfamily=family,
        subject_ids=tuple(tokenizer.encode(subject)),
        superfamily_ids=tuple(tokenizer.encode(family)),
        question=f'Is {subject} in the {asked} group?',
    )


def build_train_vocab(seed: int):
    """Training vocabulary excludes every fixed exam vocabulary string."""
    excluded = set()
    for exam_seed in EXAM_VOCAB_SEEDS:
        excluded |= n.FreshVocab(exam_seed).all_strings
    return n.FreshVocab(seed, exclude=excluded)


def verify_vocabulary_isolation() -> None:
    """No training seed or training vocabulary may overlap an exam vocabulary."""
    assert not set(TRAIN_SEEDS) & set(EXAM_VOCAB_SEEDS)
    exam_strings = set()
    for exam_seed in EXAM_VOCAB_SEEDS:
        exam_strings |= n.FreshVocab(exam_seed).all_strings
    for seed in TRAIN_SEEDS:
        train_strings = build_train_vocab(seed).all_strings
        assert not train_strings & exam_strings, f'vocabulary overlap for training seed {seed}'


def build_training_records(parent_state: dict, seed: int) -> list[dict]:
    """Exact preregistered composition: binding + plain + broken + full rehearsal + 3000 abstain."""
    n.reset_fresh_id()
    verify_vocabulary_isolation()
    train_vocab = build_train_vocab(seed)
    plain_train = n.build_fresh_rows(train_vocab, n.COMPLETE_TRAIN_FORMS, 'train', 120)
    binding_train = n.build_binding_rows(train_vocab, n.COMPLETE_TRAIN_FORMS, 'train',
                                         180, seed)
    broken = n.build_fresh_broken_pairs(train_vocab, n.COMPLETE_TRAIN_FORMS, 'train', 100)
    cat_exam = __import__('category_relation_lesson').build_category_rows(
        n.SEALED_NONCE if hasattr(n, 'SEALED_NONCE') else TRAIN_NONCE,
        CAT_FORMS, 'development', n.EXAM_SEED, 80)

    rng = random.Random(seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    cued = [r for path in PRIOR_EXAMS.values() for r in read_jsonl(path.parent / 'train.jsonl')]
    early = []
    for path in EARLY_TRAIN_SETS:
        rows = read_jsonl(path)
        rng.shuffle(rows)
        early.extend(rows[:1500 // len(EARLY_TRAIN_SETS)])
    comb = [(a, b) for a in vocab for b in vocab if a != b]
    rng.shuffle(comb)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]
    rng.shuffle(triples)
    singles = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(CF_FORMS))]
    rng.shuffle(singles)
    all_pairs = [(a, b) for a in SN for b in SN if a != b]
    rng.shuffle(all_pairs)
    abst = []
    arng = random.Random(seed + 11)
    while len(abst) < 6000:
        a, b, z = arng.sample(SN, 3)
        abst.append((a, b, z, 0, 0))
    abst_rows, abst_ids, abst_text = [], set(), set()
    for row in abstain_contrast_rows(abst, 'train', 'aux_uac'):
        key = ' '.join(row['text'].casefold().split())
        if row['id'] in abst_ids or key in abst_text:
            continue
        abst_ids.add(row['id'])
        abst_text.add(key)
        abst_rows.append(row)
        if len(abst_rows) == 5000:
            break
    if len(abst_rows) < 3000:
        raise ValueError(f'only {len(abst_rows)} unique abstention rows generated')
    for row in abst_rows:
        row['family'] = 'aux-abstain:train:v1'
        row['template_family'] = 'aux-abstain:train:v1'

    rehearsal = (cued + cue_free_variant(cued, 'train') + early
                 + greeting_rows(NAMES_TRAIN, 'train') + role_rows(all_pairs[:300], 'train')
                 + word_class_rows(all_pairs[:20], 'train')
                 + transform_rows(all_pairs[:200], 'train')
                 + construction_rows(comb[:400], 'train')
                 + paragraph_rows(triples[:400], 'train')
                 + fact_rows(singles[:500], 'train')
                 + build_twofact_contrast(make_twofact_items(seed + 10, 2000), 'train')
                 + build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', seed, 1500)
                 + build_2hop_rows(TRAIN_NONCE, HOP2_FORMS, 'train', seed, 3000)
                 + __import__('category_relation_lesson').build_category_rows(
                     TRAIN_NONCE, CAT_FORMS, 'train', seed, 1200))

    retention_rows = load_prior_records(parent_state)
    records, seen_ids, seen_text = [], set(), set()
    for row in retention_rows + rehearsal + plain_train + binding_train + broken + cat_exam:
        key = ' '.join(row['text'].casefold().split())
        if row['id'] in seen_ids or key in seen_text:
            continue
        seen_ids.add(row['id'])
        seen_text.add(key)
        records.append(row)
    abstain_count = 0
    for row in abst_rows:
        if abstain_count >= 3000:
            break
        key = ' '.join(row['text'].casefold().split())
        if row['id'] in seen_ids or key in seen_text:
            continue
        seen_ids.add(row['id'])
        seen_text.add(key)
        records.append(row)
        abstain_count += 1
    if abstain_count != 3000:
        raise ValueError(f'only {abstain_count} unique abstention rows survived dedupe')
    return records


def make_auxiliary_records(records: list[dict], tokenizer: ByteBPE,
                           random_labels: bool = False) -> list[dict]:
    """Build masked retrieval examples: passage + subject cue -> superfamily."""
    aux_records = []
    for row in records:
        target = aux_target(row, tokenizer, random_labels)
        if target is None:
            continue
        body = row['text'].splitlines()[0]
        passage = body.rsplit('Is ', 1)[0]
        number = re.search(r'(\d+)$', row['id'])
        item = number.group(1) if number else '0'
        text = f'Example {item}: {passage}\nSubject: {target.subject}\nChain: {target.superfamily}'
        family = f"{row['family']}:aux-chain"
        aux_records.append({
            'id': f"{row['id']}-aux-chain",
            'text': text,
            'license': row.get('license', 'owner-authorized'),
            'consent': row.get('consent', 'Owner-authorized original deterministic exercises 2026-11-26.'),
            'provenance': 'auxiliary-subject-chain-objective-v1',
            'sha256': hashlib.sha256(text.encode()).hexdigest(),
            'language': 'en',
            'stage': 'sentences',
            'split': row['split'],
            'family': family,
            'template_family': family,
            'version': '1.0.0',
            'storage_location': 'output/auxiliary-binding-3seed/auxiliary.jsonl',
            'approved': True,
            'answer_prefix': 'Chain:',
        })
    return aux_records


def build_auxiliary_windows(records: list[dict], tokenizer: ByteBPE,
                            random_labels: bool = False):
    """Masked answer windows plus source-row -> target token IDs."""
    aux_records = make_auxiliary_records(records, tokenizer, random_labels)
    data = answer_windows(aux_records, tokenizer, 128, split='train', answer_prefix='Chain:')
    targets = {}
    for source, row_id in enumerate(data.document_ids):
        original = row_id.removesuffix('-aux-chain')
        row = next(r for r in records if r['id'] == original)
        target = aux_target(row, tokenizer, random_labels)
        if target is not None:
            targets[source] = target.superfamily_ids
    return data, targets


def auxiliary_loss(model, data, source_rows: torch.Tensor, targets: dict) -> torch.Tensor:
    """Ordinary masked next-token CE over the auxiliary superfamily answers."""
    x, y = data.inputs[source_rows], data.targets[source_rows]
    for i in range(y.shape[0]):
        source = int(source_rows[i])
        if source in targets:
            labels = [int(v) for v in y[i] if int(v) != 0]
            if labels[:-1] != list(targets[source]) or labels[-1] != 2:
                raise ValueError('auxiliary answer labels are not aligned with superfamily target')
    _, loss = model(x, y)
    return loss


def train_auxiliary(records, tokenizer: ByteBPE, parent_state: dict, out: Path, *,
                    seed: int, steps: int = 900, lam: float = 0.5,
                    random_labels: bool = False):
    model = restore_model(parent_state)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, betas=(.9, .95), eps=1e-8,
                            weight_decay=.1)
    gen = torch.Generator().manual_seed(seed)
    train_records = [r for r in records if r['split'] == 'train']
    main_data = answer_windows(train_records, tokenizer, 64, split='train')
    aux_data, aux_targets = build_auxiliary_windows(records, tokenizer, random_labels)
    if not aux_targets:
        raise ValueError('no masked auxiliary targets')
    for step in range(1, steps + 1):
        main_rows = sample_row_indices(main_data, 8, gen)
        aux_rows = sample_row_indices(aux_data, min(4, len(aux_data.inputs)), gen)
        opt.zero_grad(set_to_none=True)
        _, main_loss = model(main_data.inputs[main_rows], main_data.targets[main_rows])
        aux = auxiliary_loss(model, aux_data, aux_rows, aux_targets)
        loss = main_loss + lam * aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out.mkdir(parents=True, exist_ok=True)
    final_weights = weights_digest(model)
    provenance = {
        'schema': 'auxiliary-candidate-provenance-v1',
        'seed': seed,
        'arm': 'control' if random_labels else 'correct',
        'parent_ledger_sha256': file_sha256(LEDGER),
        'training_records_sha256': records_sha256(records),
        'trainer_sha256': file_sha256(Path(__file__)),
        'tokenizer_sha256': tokenizer.sha256,
        'steps': steps,
        'lam': lam,
        'learning_rate': 1.5e-4,
        'batch_size': 8,
        'clip_norm': 1.0,
        'weights_sha256': final_weights,
    }
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'step': steps, 'weights_sha256': final_weights,
                'provenance': provenance}, out / 'state.pt')
    return model, aux_targets
