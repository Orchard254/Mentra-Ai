"""E90: train a neural context router over separately learned frozen JOIN/REVERSE.

Router is supervised ONLY by desired two-symbol outputs, not the operation
selection. The training targets indirectly reveal the right operation.
No official F1/F2 experiment, no autonomous creation, no model growth.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from compositional_retention_poc import (
    SYMBOLS, EMBED_DIM, LR, PrimitiveKnowledge, LearnedJoin,
    encode_pair, fingerprint,
)

N = len(SYMBOLS)
FOUNDATION_STEPS = 200
EXPERT_STEPS = 500
ROUTER_EPOCHS = 100
BATCH_SIZE = 128
ABSTAIN_THRESHOLD = 0.85
TRAIN_JOIN = (
    "please join letters", "join symbols now", "combine letters now",
    "please combine symbols", "put letters together", "put symbols together",
    "make letters in order", "make symbols in order",
)
TRAIN_REVERSE = (
    "please reverse letters", "reverse symbols now", "flip letters now",
    "please flip symbols", "turn letters around", "turn symbols around",
    "read letters backwards", "read symbols backwards",
)
DEV_JOIN = (
    "please join symbols", "join letters now", "put letters together now",
    "make symbols in order now",
)
DEV_REVERSE = (
    "please reverse symbols", "reverse letters now", "flip symbols now",
    "read symbols backwards now",
)
TEST_JOIN = (
    "please combine letters now", "join symbols", "combine symbols now",
    "please put symbols together",
)
TEST_REVERSE = (
    "please reverse symbols now", "flip letters", "turn symbols around now",
    "please read symbols backwards",
)
UNKNOWN_PROMPTS = ("", "what does am mean", "interpret i am", "describe the word mama")
CONFLICT_PROMPTS = ("please join and reverse letters", "reverse and combine symbols")
FORCED_HELDOUT = ("MA", "AM", "CO", "OW", "BR", "RO", "WN", "NC")


class LearnedReverse(nn.Module):
    def __init__(self, foundation: PrimitiveKnowledge):
        super().__init__()
        self.foundation = foundation
        self.left_slot = nn.Linear(2 * EMBED_DIM, N)
        self.right_slot = nn.Linear(2 * EMBED_DIM, N)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        z = self.foundation.embedding(pairs).flatten(1)
        return torch.stack((self.left_slot(z), self.right_slot(z)), dim=1)


class ContextRouter(nn.Module):
    """Neural mixture-of-experts router with trainable word embeddings."""
    def __init__(self, n_words: int):
        super().__init__()
        self.words = nn.Embedding(n_words, 16, padding_idx=0)
        self.network = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, instructions: torch.Tensor) -> torch.Tensor:
        embedded = self.words(instructions)
        mask = (instructions != 0).float()
        average = (embedded * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.network(average)


def all_pairs_and_splits(seed: int):
    rng = random.Random(seed)
    others = [a+b for a in SYMBOLS for b in SYMBOLS if a != b and a+b not in FORCED_HELDOUT]
    rng.shuffle(others)
    heldout = list(FORCED_HELDOUT) + others[:22]
    assert len(heldout) == 30 and len(set(heldout)) == 30
    all_words = [a+b for a in SYMBOLS for b in SYMBOLS]
    teaching = [p for p in all_words if p not in set(heldout)]
    distinct_train = [p for p in teaching if p[0] != p[1]]
    rng.shuffle(distinct_train)
    router_train = distinct_train[:50]
    router_dev = distinct_train[50:]
    assert len(teaching) == 70 and len(distinct_train) == 60
    assert len(router_train) == 50 and len(router_dev) == 10
    return teaching, heldout, router_train, router_dev


def pretrain_frozen_experts(seed: int, teaching: list[str], heldout: list[str]):
    torch.manual_seed(seed)
    ids = torch.arange(N)
    foundation = PrimitiveKnowledge()
    opt = torch.optim.Adam(foundation.parameters(), lr=LR)
    for _ in range(FOUNDATION_STEPS):
        opt.zero_grad()
        F.cross_entropy(foundation(ids), ids).backward()
        opt.step()
    assert foundation(ids).argmax(-1).eq(ids).all()
    for param in foundation.parameters():
        param.requires_grad_(False)
    foundation_digest = fingerprint(foundation)

    join = LearnedJoin(foundation)
    reverse = LearnedReverse(foundation)
    train_x = torch.tensor([encode_pair(p) for p in teaching], dtype=torch.long)
    reversed_y = train_x.flip(-1)
    for expert, targets in ((join, train_x), (reverse, reversed_y)):
        params = [p for p in expert.parameters() if p.requires_grad]
        assert len(params) == 4
        opt = torch.optim.Adam(params, lr=LR)
        for _ in range(EXPERT_STEPS):
            opt.zero_grad()
            F.cross_entropy(expert(train_x).flatten(0, 1), targets.flatten()).backward()
            opt.step()
        for param in expert.parameters():
            param.requires_grad_(False)

    with torch.no_grad():
        test = torch.tensor([encode_pair(p) for p in heldout])
        acc_join = float(join(test).argmax(-1).eq(test).all(1).float().mean())
        acc_reverse = float(reverse(test).argmax(-1).eq(test.flip(-1)).all(1).float().mean())
    return foundation, join, reverse, {
        "foundation": foundation_digest,
        "join": fingerprint(join),
        "reverse": fingerprint(reverse),
        "join_test_accuracy": acc_join,
        "reverse_test_accuracy": acc_reverse,
    }


def tokenize(phrase: str, vocab: dict[str, int], length: int = 8):
    ids = [vocab.get(word, 0) for word in phrase.lower().split()]
    return (ids + [0] * length)[:length]


def vocab_for_train():
    vocabulary = sorted(set(" ".join(TRAIN_JOIN + TRAIN_REVERSE).split()))
    return {word: i + 1 for i, word in enumerate(vocabulary)}


@dataclass(frozen=True)
class Trial:
    pair: str
    instruction: str
    expected: str
    expert_id: int  # ONLY for independent evaluation audit, never used by the loss


def trials(pairs: list[str], prompts_join, prompts_reverse):
    return [Trial(pair, prompt, pair, 0) for pair in pairs for prompt in prompts_join] + [
        Trial(pair, prompt, pair[::-1], 1) for pair in pairs for prompt in prompts_reverse]


def batch_tensors(data: list[Trial], vocab: dict[str, int]):
    ctxt = torch.tensor([tokenize(t.instruction, vocab) for t in data], dtype=torch.long)
    inputs = torch.tensor([encode_pair(t.pair) for t in data], dtype=torch.long)
    expected = torch.tensor([encode_pair(t.expected) for t in data], dtype=torch.long)
    return ctxt, inputs, expected


def mixture_nll(router, ctx, input_pairs, target_pairs, join, reverse):
    with torch.no_grad():
        j = join(input_pairs).log_softmax(-1)
        r = reverse(input_pairs).log_softmax(-1)
        chosen = target_pairs.unsqueeze(-1)
        j_log = j.gather(-1, chosen).squeeze(-1).sum(1)
        r_log = r.gather(-1, chosen).squeeze(-1).sum(1)
    routing = router(ctx).log_softmax(-1)
    return -torch.logsumexp(routing + torch.stack((j_log, r_log), dim=1), dim=-1).mean()


def gate_accuracy(router, data: list[Trial], vocab, join, reverse):
    ctx, inputs, targets = batch_tensors(data, vocab)
    with torch.no_grad():
        probabilities = router(ctx).softmax(-1)
        choices = probabilities.argmax(-1)
        experts = torch.stack((join(inputs), reverse(inputs)), dim=1)
        chosen = experts[torch.arange(len(data)), choices].argmax(-1)
        acc = float(chosen.eq(targets).all(1).float().mean())
        routing_acc = float(choices.eq(torch.tensor([t.expert_id for t in data])).float().mean())
        abstained = int((probabilities.amax(-1) < ABSTAIN_THRESHOLD).sum())
    return {"output_accuracy": acc, "routing_accuracy": routing_acc,
            "abstained_at_threshold": abstained, "cases": len(data)}


def no_context(router, vocab):
    prompts = UNKNOWN_PROMPTS + CONFLICT_PROMPTS
    x = torch.tensor([tokenize(p, vocab) for p in prompts], dtype=torch.long)
    with torch.no_grad():
        probs = router(x).softmax(-1)
    return {phrase or "<empty>": {
        "join_probability": round(float(probs[i, 0]), 6),
        "reverse_probability": round(float(probs[i, 1]), 6),
        "decision": "PENDING" if float(probs[i].max()) < ABSTAIN_THRESHOLD
                    else ("JOIN" if int(probs[i].argmax()) == 0 else "REVERSE"),
    } for i, phrase in enumerate(prompts)}


def run(seed: int = 20261113):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    teach, heldout, router_train, router_dev = all_pairs_and_splits(seed)
    foundation, join, reverse, before = pretrain_frozen_experts(seed, teach, heldout)
    vocab = vocab_for_train()
    train_data = trials(router_train, TRAIN_JOIN, TRAIN_REVERSE)
    dev_data = trials(router_dev, DEV_JOIN, DEV_REVERSE)
    test_data = trials(heldout, TEST_JOIN, TEST_REVERSE)
    assert not set(router_train) & set(heldout)
    assert not set(teach) & set(heldout)
    assert not set(TRAIN_JOIN) & set(TEST_JOIN)
    assert not set(TRAIN_REVERSE) & set(TEST_REVERSE)
    assert not set(DEV_JOIN + DEV_REVERSE) & set(TRAIN_JOIN + TRAIN_REVERSE + TEST_JOIN + TEST_REVERSE)
    assert len(train_data) == 800 and len(test_data) == 240
    all_context, all_input, all_out = batch_tensors(train_data, vocab)

    torch.manual_seed(seed + 100)
    router = ContextRouter(len(vocab) + 1)
    opt = torch.optim.Adam(router.parameters(), lr=.01)
    rng = random.Random(seed + 18)
    # No expert-choice label on missing instruction; regularize entropy.
    missing = torch.zeros((1, 8), dtype=torch.long)
    for epoch in range(ROUTER_EPOCHS):
        indices = list(range(len(train_data)))
        rng.shuffle(indices)
        for i in range(0, len(indices), BATCH_SIZE):
            ix = torch.tensor(indices[i:i+BATCH_SIZE])
            opt.zero_grad()
            nll = mixture_nll(router, all_context[ix], all_input[ix], all_out[ix], join, reverse)
            logits = router(missing)
            blank_uniform = F.kl_div(logits.log_softmax(-1),
                                     torch.full((1, 2), .5), reduction='batchmean')
            (nll + .12 * blank_uniform).backward()
            opt.step()

    after = {name: fingerprint(model) for name, model in
             (("foundation", foundation), ("join", join), ("reverse", reverse))}
    assert all(after[k] == before[k] for k in after)
    known = gate_accuracy(router, train_data, vocab, join, reverse)
    dev = gate_accuracy(router, dev_data, vocab, join, reverse)
    held = gate_accuracy(router, test_data, vocab, join, reverse)
    unknown = no_context(router, vocab)
    examples = []
    for pair, phrase in (("MA", "join symbols"), ("MA", "flip letters"),
                         ("CO", "combine symbols now"), ("CO", "please reverse symbols now")):
        ctx = torch.tensor([tokenize(phrase, vocab)])
        with torch.no_grad():
            weights = router(ctx).softmax(-1)[0]
            op = int(weights.argmax())
        answer = pair if op == 0 else pair[::-1]
        examples.append({"input": pair, "context": phrase,
                         "selected": ("JOIN", "REVERSE")[op], "predicted": answer,
                         "router_confidence": round(float(weights[op]), 6)})
    return {
        "seed": seed, "experiment": "E90_frozen_expert_neural_context_router",
        "old_expert_before": {k: v for k, v in before.items() if k.endswith("accuracy")},
        "expert_tensors_unchanged": all(after[k] == before[k] for k in after),
        "train": known, "development_unseen_prompts": dev,
        "heldout_expert_and_router_pairs_unseen_prompts": held,
        "unknown_or_conflicting_prompts": unknown, "examples": examples,
        "train_pair_count": len(router_train), "expert_holdout_pair_count": len(heldout),
        "train_instruction_count": len(TRAIN_JOIN) + len(TRAIN_REVERSE),
        "test_instruction_count": len(TEST_JOIN) + len(TEST_REVERSE),
        "baselines": {"always_join_balanced_accuracy": .5,
                      "always_reverse_balanced_accuracy": .5},
        "router_training": "gold output sequences only; no expert-choice labels",
        "limits": {"foundation_steps": FOUNDATION_STEPS, "expert_steps_each": EXPERT_STEPS,
                   "router_epochs": ROUTER_EPOCHS,
                   "abstention_confidence_threshold": ABSTAIN_THRESHOLD},
        "limitations": [
            "Synthetic phrases contain operation cues; selection is easier than free-form language understanding.",
            "Known output targets indirectly identify the correct expert for unequal symbol pairs.",
            "Fixed two-symbol expert interface; MA+MA->MAMA and word semantics NOT learned.",
            "Uncertain or unsupported language may still route confidently; must be independently tested.",
            "Frozen weights guarantee old expert retention; no automatic creation of new experts.",
            "No accepted F1/CODE F2/COPY, no official checkpoint, no autonomous self-learning.",
        ],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+',
                    default=[20261113, 20261114, 20261115, 20261116, 20261117])
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    output = {'results': [run(seed) for seed in args.seeds]}
    body = json.dumps(output, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as fp:
            fp.write(body + '\n')
    print(body)
