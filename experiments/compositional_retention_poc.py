"""Bounded neural composition/retention POC, separate from official N2.1.

A foundation first learns 10 primitive symbol identities. An independently
trainable two-slot JOIN decoder then learns from 70 pairs while the foundation
is frozen. 30 never-seen pairs test generalization and old-skill retention.
No recursion, autonomous exploration, official F1 checkpoint, or sealed exam.

Run: python experiments/compositional_retention_poc.py
"""
from __future__ import annotations

import hashlib
import json
import random
import torch
from torch import nn
from torch.nn import functional as F

SYMBOLS = "ABCDMNOPRW"
SYMBOL_TO_ID = {symbol: i for i, symbol in enumerate(SYMBOLS)}
SEED = 20261113
EMBED_DIM = 16
FOUNDATION_STEPS = 200
JOIN_STEPS = 500
LR = 0.025
FORCED_HELD_OUT = ("MA", "CO", "OW", "BR", "RO", "WN", "NC", "AM")


class PrimitiveKnowledge(nn.Module):
    """Learned symbol embeddings and identity prediction weights."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(SYMBOLS), EMBED_DIM)
        self.identity_head = nn.Linear(EMBED_DIM, len(SYMBOLS))

    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        return self.identity_head(self.embedding(symbols))


class LearnedJoin(nn.Module):
    """Learn two ordered output slots; no table of specific word pairs."""

    def __init__(self, foundation: PrimitiveKnowledge) -> None:
        super().__init__()
        self.foundation = foundation
        self.left_slot = nn.Linear(EMBED_DIM * 2, len(SYMBOLS))
        self.right_slot = nn.Linear(EMBED_DIM * 2, len(SYMBOLS))

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        representations = self.foundation.embedding(pairs).flatten(1)
        return torch.stack((self.left_slot(representations),
                            self.right_slot(representations)), dim=1)


def fingerprint(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def encode_pair(word: str) -> tuple[int, int]:
    assert len(word) == 2
    return SYMBOL_TO_ID[word[0]], SYMBOL_TO_ID[word[1]]


def accuracy_for_pairs(model: LearnedJoin, words: list[str]) -> float:
    pairs = torch.tensor([encode_pair(word) for word in words], dtype=torch.long)
    with torch.no_grad():
        return float(model(pairs).argmax(-1).eq(pairs).all(1).float().mean())


def run() -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    foundation = PrimitiveKnowledge()
    primitive_labels = torch.arange(len(SYMBOLS))
    foundation_optimizer = torch.optim.Adam(foundation.parameters(), lr=LR)
    for _ in range(FOUNDATION_STEPS):
        foundation_optimizer.zero_grad()
        loss = F.cross_entropy(foundation(primitive_labels), primitive_labels)
        loss.backward()
        foundation_optimizer.step()
    with torch.no_grad():
        base_acc = float(foundation(primitive_labels).argmax(-1).eq(primitive_labels).float().mean())
    if base_acc != 1.0:
        raise AssertionError(f"Foundation skill not learned: {base_acc}")

    before = fingerprint(foundation)
    for parameter in foundation.parameters():
        parameter.requires_grad_(False)

    pairs = [a + b for a in SYMBOLS for b in SYMBOLS]
    rng.shuffle(pairs)
    held_out = list(FORCED_HELD_OUT)
    held_out.extend(w for w in pairs if w not in held_out and len(held_out) < 30)
    held_out_set = set(held_out)
    teaching = [w for w in pairs if w not in held_out_set]
    assert len(teaching) == 70 and len(held_out) == 30
    assert not held_out_set.intersection(teaching)

    joiner = LearnedJoin(foundation)
    untrained_test_acc = accuracy_for_pairs(joiner, held_out)
    optimizer = torch.optim.Adam(
        list(joiner.left_slot.parameters()) + list(joiner.right_slot.parameters()),
        lr=LR,
    )
    train_pairs = torch.tensor([encode_pair(w) for w in teaching], dtype=torch.long)
    for _ in range(JOIN_STEPS):
        optimizer.zero_grad()
        logits = joiner(train_pairs)
        loss = F.cross_entropy(logits.flatten(0, 1), train_pairs.flatten())
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        after_acc = float(foundation(primitive_labels).argmax(-1).eq(primitive_labels).float().mean())
    after = fingerprint(foundation)
    assert before == after, "Foundational weights were changed"
    assert after_acc == base_acc, "Foundational accuracy regressed"

    examples = {}
    for word in ("MA", "CO", "OW", "BR", "RO", "WN", "AM"):
        inputs = torch.tensor([encode_pair(word)], dtype=torch.long)
        with torch.no_grad():
            prediction = joiner(inputs).argmax(-1).flatten().tolist()
        examples[word] = "".join(SYMBOLS[i] for i in prediction)

    return {
        "experiment": "bounded-frozen-foundation-join-poc",
        "seed": SEED,
        "alphabet": SYMBOLS,
        "foundational_accuracy_before": base_acc,
        "foundational_accuracy_after": after_acc,
        "foundation_parameters_unchanged": before == after,
        "foundation_digest_before": before,
        "foundation_digest_after": after,
        "join_train_pair_count": len(teaching),
        "join_heldout_pair_count": len(held_out),
        "join_untrained_heldout_accuracy": untrained_test_acc,
        "join_train_accuracy": accuracy_for_pairs(joiner, teaching),
        "join_unseen_heldout_accuracy": accuracy_for_pairs(joiner, held_out),
        "examples": examples,
        "held_out": sorted(held_out),
        "budgets": {"foundation_steps": FOUNDATION_STEPS, "join_steps": JOIN_STEPS},
        "limitations": [
            "Synthetic symbol classification, not officially accepted F1/CODE.",
            "JOIN predicts exactly two symbol slots; no recursion or meanings.",
            "Frozen foundation guarantees retention of its isolated identity head.",
            "Single seed in default run; does not establish lifelong learning.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
