"""Bounded, synthetic Knowledge Sufficiency Evaluator (KSE) for Mentra.

An operational *proof of concept*, not proof of solved catastrophic forgetting.
The learned gate consumes evidence about retrieval and corroboration, not raw
words or a hard-coded operation policy at inference. Ground truth for *training*
is supplied by a synthetic external teacher -- a research limitation.

Stages: learn primitives -> freeze -> learn JOIN -> freeze -> train gate.
No new weight changes after the gate; no playground, recursion, sealed exam.

Run: python knowledge_sufficiency_poc.py
"""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from compositional_retention_poc import (
    SYMBOLS, PrimitiveKnowledge, LearnedJoin, fingerprint, encode_pair,
    accuracy_for_pairs,
)

SEED = 20261113
LR = 0.025
FOUNDATION_STEPS = 200
JOIN_STEPS = 500
GATE_STEPS = 350
TRAIN_OPERATIONS = ('SWAP', 'TWIST', 'UNFOLD')
TEST_OPERATIONS = ('MIRROR', 'ROTATE', 'SPLICE')
FORCED_HELD_OUT = ('MA', 'CO', 'OW', 'BR', 'RO', 'WN', 'NC', 'AM')
LABELS = ('REUSE', 'PENDING', 'LEARN')
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


@dataclass(frozen=True)
class Case:
    operation: str
    pair: str
    known_operation: int
    known_components: int
    join_confidence: float
    corroborated_examples: int
    independent_sources: int
    agreement: float
    pair_seen_in_join_training: int
    label: str

    def features(self) -> list[float]:
        return [
            float(self.known_operation), float(self.known_components),
            float(self.join_confidence), self.corroborated_examples / 8.0,
            self.independent_sources / 8.0, float(self.agreement),
        ]


class SufficiencyGate(nn.Module):
    """Learn an evidence policy without relying on pair novelty as a shortcut."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(6, 24), nn.Tanh(),
                                    nn.Linear(24, 24), nn.Tanh(),
                                    nn.Linear(24, len(LABELS)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def train_primitives_and_join(seed: int):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.set_num_threads(1)

    foundation = PrimitiveKnowledge()
    ids = torch.arange(len(SYMBOLS))
    optimizer = torch.optim.Adam(foundation.parameters(), lr=LR)
    for _ in range(FOUNDATION_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(foundation(ids), ids).backward()
        optimizer.step()
    with torch.no_grad():
        before_accuracy = float(foundation(ids).argmax(-1).eq(ids).float().mean())
    assert before_accuracy == 1.0
    before = fingerprint(foundation)
    for p in foundation.parameters():
        p.requires_grad_(False)

    all_pairs = [a + b for a in SYMBOLS for b in SYMBOLS]
    rng.shuffle(all_pairs)
    withheld = list(FORCED_HELD_OUT)
    withheld.extend(p for p in all_pairs if p not in withheld and len(withheld) < 30)
    seen = [p for p in all_pairs if p not in set(withheld)]
    assert len(seen) == 70 and len(withheld) == 30

    joiner = LearnedJoin(foundation)
    trainable = list(joiner.left_slot.parameters()) + list(joiner.right_slot.parameters())
    optimizer = torch.optim.Adam(trainable, lr=LR)
    x = torch.tensor([encode_pair(w) for w in seen], dtype=torch.long)
    for _ in range(JOIN_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(joiner(x).flatten(0, 1), x.flatten()).backward()
        optimizer.step()
    assert accuracy_for_pairs(joiner, seen) == 1.0
    assert accuracy_for_pairs(joiner, withheld) == 1.0, 'JOIN failed previously withheld pairs'
    for p in joiner.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        after_accuracy = float(foundation(ids).argmax(-1).eq(ids).float().mean())
    assert fingerprint(foundation) == before and after_accuracy == before_accuracy
    return foundation, joiner, seen, withheld, before


def join_score(joiner: LearnedJoin, pair: str) -> float:
    with torch.no_grad():
        x = torch.tensor([encode_pair(pair)], dtype=torch.long)
        logits = joiner(x)[0]
        probabilities = logits.softmax(-1)
        ids = torch.tensor(encode_pair(pair), dtype=torch.long)
        return float(probabilities.gather(1, ids[:, None]).prod())


def build_cases(joiner: LearnedJoin, pairs: list[str],
                seen: set[str], operations: tuple[str, ...], seed: int) -> list[Case]:
    """Synthetic teacher: 3 actions; enough reliable evidence makes LEARN eligible.

    Unknown operators are abstract names. The teacher does not establish their
    semantics, just whether an externally verified learning trial is justified.
    """
    rng = random.Random(seed)
    scores = {pair: join_score(joiner, pair) for pair in pairs}
    cases = []
    for pair in pairs:
        score = scores[pair]
        # Reuse familiar operator on a pair even if the exact pair was never taught.
        for evidence in (0, 2, 7):
            cases.append(Case('JOIN', pair, 1, 1, score, evidence,
                              min(evidence, 5), 1.0, int(pair in seen), 'REUSE'))
        # Controlled degradation: a nominally known operation whose executor
        # has low self-confidence must be deferred, not blindly reused.
        for low_confidence in (0.10, 0.50):
            cases.append(Case('JOIN', pair, 1, 1, low_confidence, 1,
                              1, 0.5, int(pair in seen), 'PENDING'))
        # An unfamiliar operator or insufficient/contradictory observations.
        for op in operations:
            for evidence, independent, agreement in ((0, 0, 0.0), (2, 2, 1.0),
                                                     (8, 2, 1.0), (8, 7, 0.35),
                                                     (5, 5, 1.0), (7, 5, 0.95)):
                label = ('LEARN' if evidence >= 4 and independent >= 4
                         and agreement >= 0.9 else 'PENDING')
                cases.append(Case(op, pair, 0, 1, 0.0, evidence, independent,
                                  agreement, int(pair in seen), label))
        # Known operation but an unknown component: cannot pretend to explain.
        unknown = rng.choice(('Z', 'X', 'Q'))
        new_pair = pair[0] + unknown
        cases.append(Case('JOIN', new_pair, 1, 0, 0.0, 0, 0, 0.0,
                          0, 'PENDING'))
    rng.shuffle(cases)
    return cases


def case_tensors(cases: list[Case]):
    return (torch.tensor([c.features() for c in cases], dtype=torch.float32),
            torch.tensor([LABEL_TO_ID[c.label] for c in cases], dtype=torch.long))


def predict(gate: SufficiencyGate, cases: list[Case]) -> list[int]:
    with torch.no_grad():
        return gate(case_tensors(cases)[0]).argmax(-1).tolist()


def accuracy(predictions: list[int], cases: list[Case]) -> float:
    return sum(p == LABEL_TO_ID[c.label] for p, c in zip(predictions, cases)) / len(cases)


def confusion(predictions: list[int], cases: list[Case]) -> dict:
    table = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    for pred, case in zip(predictions, cases):
        table[case.label][LABELS[pred]] += 1
    return table


def naive_novelty_baseline(cases: list[Case]) -> list[int]:
    """A flawed policy: previously unseen pair => LEARN, else REUSE."""
    return [LABEL_TO_ID['REUSE' if c.pair_seen_in_join_training else 'LEARN']
            for c in cases]


def run(seed: int = SEED) -> dict:
    torch.set_num_threads(1)
    foundation, joiner, train_pairs, heldout_pairs, original_digest = (
        train_primitives_and_join(seed))
    join_digest = fingerprint(joiner)
    training = build_cases(joiner, train_pairs, set(train_pairs),
                           TRAIN_OPERATIONS, seed+1000)
    development = build_cases(joiner, heldout_pairs[:15], set(train_pairs),
                              ("CHECK",), seed+1500)
    testing = build_cases(joiner, heldout_pairs[15:], set(train_pairs),
                          TEST_OPERATIONS, seed+2000)
    assert not set(train_pairs) & set(heldout_pairs)
    train_other_operations = {c.operation for c in training if c.operation != 'JOIN'}
    test_other_operations = {c.operation for c in testing if c.operation != 'JOIN'}
    assert not train_other_operations & test_other_operations
    assert {c.label for c in training} == set(LABELS)
    assert {c.label for c in testing} == set(LABELS)

    x, y = case_tensors(training)
    torch.manual_seed(seed+5)
    gate = SufficiencyGate()
    optimizer = torch.optim.Adam(gate.parameters(), lr=0.015)
    for _ in range(GATE_STEPS):
        optimizer.zero_grad()
        F.cross_entropy(gate(x), y).backward()
        optimizer.step()

    development_predictions = predict(gate, development)
    predictions = predict(gate, testing)
    baseline = naive_novelty_baseline(testing)
    gate_acc = accuracy(predictions, testing)
    baseline_acc = accuracy(baseline, testing)
    assert fingerprint(foundation) == original_digest, 'KSE altered primitive weights'
    assert fingerprint(joiner) == join_digest, 'KSE altered JOIN weights'

    cases_by_label = {label: [c for c in testing if c.label == label] for label in LABELS}
    per_label = {label: accuracy(predict(gate, group), group)
                 for label, group in cases_by_label.items()}
    feature_examples = {}
    selected = [
        next(c for c in testing if c.operation == 'JOIN'
             and c.known_components and c.join_confidence > 0.9),
        next(c for c in testing if c.operation != 'JOIN' and c.corroborated_examples == 0),
        next(c for c in testing if c.operation != 'JOIN'
             and c.corroborated_examples == 5 and c.agreement == 1.0),
        next(c for c in testing if c.operation != 'JOIN'
             and c.corroborated_examples == 8 and c.agreement == .35),
        next(c for c in testing if not c.known_components),
        next(c for c in testing if c.operation == 'JOIN'
             and c.known_components and c.join_confidence == 0.1),
    ]
    for i, c in enumerate(selected):
        feature_examples[f'case_{i+1}'] = {
            'operation': c.operation, 'pair': c.pair,
            'evidence': c.corroborated_examples,
            'independent': c.independent_sources,
            'agreement': c.agreement,
            'expected': c.label, 'gate_output': LABELS[predict(gate, [c])[0]],
        }

    return {
        'protocol': 'synthetic-bounded-knowledge-sufficiency-poc',
        'seed': seed,
        'development_accuracy': accuracy(development_predictions, development),
        'gate_accuracy_on_heldout_pairs_and_unseen_operation_names': gate_acc,
        'novelty_only_baseline_accuracy': baseline_acc,
        'class_accuracy': per_label,
        'confusion': confusion(predictions, testing),
        'train_pairs': len(train_pairs), 'heldout_pairs': len(heldout_pairs),
        'gate_train_cases': len(training),
        'gate_development_cases': len(development),
        'gate_test_cases': len(testing),
        'labels_in_test': dict(Counter(c.label for c in testing)),
        'gate_input_features': ['known_operation', 'known_components',
                                'join_confidence', 'corroborated_examples',
                                'independent_sources', 'agreement'],
        'existing_join_heldout_accuracy': accuracy_for_pairs(joiner, heldout_pairs),
        'old_foundation_unchanged': fingerprint(foundation) == original_digest,
        'prior_join_unchanged': fingerprint(joiner) == join_digest,
        'example_decisions': feature_examples,
        'bound_steps': dict(foundation=FOUNDATION_STEPS, join=JOIN_STEPS, gate=GATE_STEPS),
        'limitations': [
            'Teacher-generated synthetic gate labels; decision policy not independently discovered.',
            'New operation semantics are not learned; LEARN means eligible for future training.',
            'Gate receives handcrafted retrieval/evidence features, not raw observations.',
            'Only a fixed two-symbol JOIN model; no recursion, semantics, autonomous playground.',
            'No accepted F1/F2 checkpoint or sealed examination used.',
        ],
    }


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
