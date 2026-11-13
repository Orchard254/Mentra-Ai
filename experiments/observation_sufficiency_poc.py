"""Mentra: bounded observation-only knowledge sufficiency experiment.

Observation streams contain (input pair, observed output pair) only. There are
NO REUSE/PENDING/LEARN teaching labels or hand-provided evidence summaries.
The *policy* is a bounded, explicitly hand-specified evaluation algorithm:
use an existing operation if it predicts observed outcomes; otherwise require
independent examples and evidence of generalization before integrating a new
operator. This experiment does not learn the decision policy itself.

Synthetic letter pairs and an externally determined answer key are used for
truth checking. No autonomous search, recursive expansion or official exams.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from compositional_retention_poc import (
    EMBED_DIM, LR, SYMBOLS, PrimitiveKnowledge, LearnedJoin,
    accuracy_for_pairs, encode_pair, fingerprint,
)

SYMBOL_COUNT = len(SYMBOLS)
FOUNDATION_STEPS = 200
JOIN_STEPS = 500
CANDIDATE_STEPS = 450
TRAIN_COUNT = 40
VALIDATION_COUNT = 15
TEST_COUNT = 15
MIN_EVIDENCE = 20
MIN_VALIDATION = 0.95
SEED = 20261113

Observation = tuple[str, str]


class CandidateOperator(nn.Module):
    """New trainable ordered two-slot head over *frozen* reusable embeddings."""

    def __init__(self, foundation: PrimitiveKnowledge) -> None:
        super().__init__()
        self.foundation = foundation
        self.left = nn.Linear(EMBED_DIM * 2, SYMBOL_COUNT)
        self.right = nn.Linear(EMBED_DIM * 2, SYMBOL_COUNT)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        z = self.foundation.embedding(pairs).flatten(1)
        return torch.stack((self.left(z), self.right(z)), dim=1)


def output_for(model: nn.Module, pair: str) -> str:
    inp = torch.tensor([encode_pair(pair)], dtype=torch.long)
    with torch.no_grad():
        answer = model(inp).argmax(-1).flatten().tolist()
    return ''.join(SYMBOLS[i] for i in answer)


def operation_accuracy(model: nn.Module, examples: list[Observation]) -> float:
    if not examples:
        return 0.0
    return sum(output_for(model, a) == b for a, b in examples) / len(examples)


def input_output_digest(examples: list[Observation]) -> str:
    return hashlib.sha256(json.dumps(examples, separators=(',', ':')).encode()).hexdigest()


def build_foundation_and_join(seed: int):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    primitive = PrimitiveKnowledge()
    ids = torch.arange(SYMBOL_COUNT)
    optimizer = torch.optim.Adam(primitive.parameters(), lr=LR)
    for _ in range(FOUNDATION_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(primitive(ids), ids).backward()
        optimizer.step()
    with torch.no_grad():
        primitive_score_before = float(primitive(ids).argmax(-1).eq(ids).float().mean())
    assert primitive_score_before == 1.0
    for param in primitive.parameters():
        param.requires_grad_(False)
    primitive_hash = fingerprint(primitive)

    all_pairs = [a + b for a in SYMBOLS for b in SYMBOLS]
    rng.shuffle(all_pairs)
    forced = ['MA', 'CO', 'OW', 'BR', 'RO', 'WN', 'NC', 'AM']
    heldout = forced + [p for p in all_pairs if p not in forced][:22]
    heldout = list(dict.fromkeys(heldout))
    teaching = [p for p in all_pairs if p not in set(heldout)]
    assert len(heldout) == 30 and len(teaching) == 70

    join = LearnedJoin(primitive)
    optimizer = torch.optim.Adam(list(join.left_slot.parameters()) + list(join.right_slot.parameters()), lr=LR)
    teaching_tensor = torch.tensor([encode_pair(x) for x in teaching], dtype=torch.long)
    for _ in range(JOIN_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(join(teaching_tensor).flatten(0, 1), teaching_tensor.flatten()).backward()
        optimizer.step()
    assert accuracy_for_pairs(join, heldout) == 1.0
    for param in join.parameters():
        param.requires_grad_(False)
    join_hash = fingerprint(join)
    return primitive, join, teaching, heldout, primitive_hash, join_hash, primitive_score_before


def generate_raw_streams(seed: int) -> dict:
    """Each stream consists only of input/output pairs, no action labels.

    The investigator knows the provenance of streams for scoring, but the
    algorithm receives ONLY their raw observations. The noise source assigns
    independent random outcomes and is not a coherent learnable transformation.
    """
    rng = random.Random(seed * 7 + 19)
    distinct = [a + b for a in SYMBOLS for b in SYMBOLS if a != b]
    rng.shuffle(distinct)
    used = distinct[:TRAIN_COUNT + VALIDATION_COUNT + TEST_COUNT]
    train_inputs = used[:TRAIN_COUNT]
    val_inputs = used[TRAIN_COUNT:TRAIN_COUNT + VALIDATION_COUNT]
    test_inputs = used[TRAIN_COUNT + VALIDATION_COUNT:]

    def reversed_answer(pair):
        return pair[::-1]

    all_output_candidates = [a + b for a in SYMBOLS for b in SYMBOLS]

    def noise_answer(pair):
        # Avoid cases accidentally explained by already known JOIN/reversal.
        options = [p for p in all_output_candidates if p != pair and p != pair[::-1]]
        return rng.choice(options)

    reverse = {
        'training': [(p, reversed_answer(p)) for p in train_inputs],
        'validation': [(p, reversed_answer(p)) for p in val_inputs],
        'test': [(p, reversed_answer(p)) for p in test_inputs],
    }
    random_mapping = {
        'training': [(p, noise_answer(p)) for p in train_inputs],
        'validation': [(p, noise_answer(p)) for p in val_inputs],
        'test': [(p, noise_answer(p)) for p in test_inputs],
    }
    single = {'training': [reverse['training'][0]], 'validation': [], 'test': []}
    return {'coherent_unfamiliar': reverse,
            'incoherent_unfamiliar': random_mapping,
            'single_anomaly': single}


def evaluate_stream(foundation: PrimitiveKnowledge, join: LearnedJoin,
                    stream: dict, seed: int) -> dict:
    """Bounded policy over actual observations; no teacher *decision* labels.

    The held-out TEST partition is untouched until the final report.
    Inputs with insufficient raw observations stay PENDING. An experiment
    candidate is accepted only after proving held-out VALIDATION generalization.
    """
    teaching = list(stream['training'])
    validation = list(stream['validation'])
    examination = list(stream['test'])
    assert len({a for a, _ in teaching}) == len(teaching)
    assert not ({a for a, _ in teaching} & {a for a, _ in validation})
    assert not ({a for a, _ in teaching + validation} & {a for a, _ in examination})

    observed_fit = operation_accuracy(join, teaching)
    if observed_fit == 1.0:
        return {'decision': 'REUSE', 'existing_fit': observed_fit,
                'candidate_trained': False, 'candidate_validation': None,
                'candidate_test': None, 'candidate_train': None,
                'train_count': len(teaching), 'validation_count': len(validation),
                'test_count': len(examination)}
    if len(teaching) < MIN_EVIDENCE or len(validation) < VALIDATION_COUNT:
        return {'decision': 'PENDING', 'existing_fit': observed_fit,
                'candidate_trained': False, 'candidate_validation': None,
                'candidate_test': None, 'candidate_train': None,
                'train_count': len(teaching), 'validation_count': len(validation),
                'test_count': len(examination)}

    torch.manual_seed(seed)
    candidate = CandidateOperator(foundation)
    optimizer = torch.optim.Adam(list(candidate.left.parameters()) + list(candidate.right.parameters()), lr=LR)
    x = torch.tensor([encode_pair(a) for a, _ in teaching], dtype=torch.long)
    y = torch.tensor([encode_pair(b) for _, b in teaching], dtype=torch.long)
    for _ in range(CANDIDATE_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(candidate(x).flatten(0, 1), y.flatten()).backward()
        optimizer.step()
    train_score = operation_accuracy(candidate, teaching)
    validation_score = operation_accuracy(candidate, validation)
    # Fail closed: no updated accepted knowledge merely because train loss fell.
    accepted = train_score >= MIN_VALIDATION and validation_score >= MIN_VALIDATION
    test_score = operation_accuracy(candidate, examination)  # reporting ONLY
    return {'decision': 'VALIDATED_NEW_OPERATOR' if accepted else 'PENDING',
            'existing_fit': observed_fit, 'candidate_trained': True,
            'candidate_validation': validation_score, 'candidate_test': test_score,
            'candidate_train': train_score, 'train_count': len(teaching),
            'validation_count': len(validation), 'test_count': len(examination)}


def run(seed: int = SEED) -> dict:
    foundation, join, teaching, join_heldout, foundation_hash, join_hash, old_score = (
        build_foundation_and_join(seed))
    streams = generate_raw_streams(seed)
    join_reuse = [(pair, pair) for pair in join_heldout]
    results = {'known_operation_unseen_pairs': {
        'decision': 'REUSE' if operation_accuracy(join, join_reuse) == 1.0 else 'PENDING',
        'accuracy_on_unseen_pairs': operation_accuracy(join, join_reuse),
        'seen_by_join_training': 0, 'test_pair_count': len(join_reuse)}}
    for ix, (label, stream) in enumerate(streams.items()):
        results[label] = evaluate_stream(foundation, join, stream, seed+100+ix)
        results[label]['observations_sha256'] = {
            split: input_output_digest(stream[split]) for split in ('training', 'validation', 'test')}

    with torch.no_grad():
        ids = torch.arange(SYMBOL_COUNT)
        old_after = float(foundation(ids).argmax(-1).eq(ids).float().mean())
    assert fingerprint(foundation) == foundation_hash
    assert fingerprint(join) == join_hash
    assert old_score == old_after == 1.0
    assert accuracy_for_pairs(join, join_heldout) == 1.0
    return {
        'experiment': 'observation-only-sufficiency-poc-88',
        'seed': seed, 'alphabet': SYMBOLS,
        'primitive_accuracy_before': old_score,
        'primitive_accuracy_after': old_after,
        'foundation_digest_unchanged': fingerprint(foundation) == foundation_hash,
        'join_digest_unchanged': fingerprint(join) == join_hash,
        'existing_join_heldout_accuracy': accuracy_for_pairs(join, join_heldout),
        'results': results,
        'budgets': {'primitive_steps': FOUNDATION_STEPS,
                    'join_steps': JOIN_STEPS, 'per_candidate_steps': CANDIDATE_STEPS,
                    'min_observation_count': MIN_EVIDENCE,
                    'validation_threshold': MIN_VALIDATION},
        'limitations': [
            'Raw outcomes still externally supplied as supervised input/output examples.',
            'REUSE/PENDING/VALIDATED_NEW_OPERATOR are hand-coded decisions, NOT learned gates.',
            'Candidate outputs have exactly two positions; not an open-ended composition rule.',
            'Synthetic reverse/noise tasks designed by the investigator, not discovered in the world.',
            'Frozen old weights guarantee isolated old-skill retention; no real F1/F2 evidence.',
            'No autonomous playground, recursive search, accepted checkpoint, or sealed exam.',
        ],
    }


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
