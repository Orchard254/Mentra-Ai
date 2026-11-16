"""Isolated first-decision learning probe for native Mentra V2.

Uses the accepted 1-6 counting checkpoint as an immutable starting state,
copies it into memory, and optimizes ONLY the first S/D answer token on four
original micro-examples. Does not use any previously examined DEV/EXAM data,
does not save weights, does not modify the lineage, and cannot graduate a skill.

A successful training-set result establishes the gradient/inference path can
fit tiny balanced decisions; it is not evidence of general relation learning.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.progression import read_ledger
from mentra.inference.student import problem_prompt


TRAIN = (
    ("A compared with A", "SAME"),
    ("A compared with B", "DIFFERENT"),
    ("B compared with A", "DIFFERENT"),
    ("B compared with B", "SAME"),
)
UNSEEN = (
    ("C compared with C", "SAME"),
    ("C compared with D", "DIFFERENT"),
    ("D compared with C", "DIFFERENT"),
    ("D compared with D", "SAME"),
)


def encode_decisions(tokenizer, pairs, context: int):
    """Build full prompts with ONLY the first label token as the supervised target."""
    if not pairs:
        raise ValueError("at least one paired question is required")
    tokens, targets = [], []
    first = {label: tokenizer.encode(label)[0] for label in ("SAME", "DIFFERENT")}
    if first["SAME"] == first["DIFFERENT"]:
        raise ValueError("tokenizer does not distinguish the two label starts")
    for problem, expected in pairs:
        if expected not in first:
            raise ValueError("expected SAME or DIFFERENT")
        ids = [1, *tokenizer.encode(problem_prompt(problem))]
        if len(ids) > context:
            raise ValueError("example exceeds the frozen model context")
        tokens.append(torch.tensor(ids, dtype=torch.long))
        targets.append(first[expected])
    lengths = torch.tensor([len(t) for t in tokens], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=0)
    return padded, lengths, torch.tensor(targets, dtype=torch.long), first


def decision_logits(model, x, lengths):
    """Logits immediately after Answer:\\n, without seeing any answer letters."""
    logits, _ = model(x)
    return logits[torch.arange(x.shape[0], device=x.device), lengths - 1]


def decision_loss(model, x, lengths, targets):
    return F.cross_entropy(decision_logits(model, x, lengths), targets)


def evaluation(model, x, lengths, targets, label_ids):
    """All-vocabulary greedy decision, not a forced S-vs-D classifier."""
    model.eval()
    with torch.no_grad():
        logits = decision_logits(model, x, lengths).float()
        probabilities = F.softmax(logits, dim=-1)
        chosen = logits.argmax(dim=-1)
        loss = F.cross_entropy(logits, targets).item()
        rows = []
        names = {token: label for label, token in label_ids.items()}
        for i, idx in enumerate(chosen.tolist()):
            rows.append({
                "expected": names[int(targets[i])],
                "predicted": names.get(idx, f"OTHER_TOKEN_{idx}"),
                "p_S": round(float(probabilities[i, label_ids["SAME"]]), 4),
                "p_D": round(float(probabilities[i, label_ids["DIFFERENT"]]), 4),
            })
        return {
            "accuracy": float((chosen == targets).float().mean().item()),
            "first_token_loss": round(loss, 5),
            "predictions": rows,
        }


def run(ledger_path: Path, *, steps: int, lr: float) -> dict:
    """Train an in-memory COPY from a verified safe checkpoint; no persistent writes."""
    if not 1 <= steps <= 1500 or not math.isfinite(lr) or not 0 < lr <= .01:
        raise ValueError("invalid bounded training controls")
    ledger = read_ledger(ledger_path)
    needed = {"strategy-quantity-six-stratified"}
    if not needed <= set(ledger["competencies"]) or ledger.get("active"):
        raise ValueError("parent counting lineage is not accepted and inactive")
    ref = ledger["safe_checkpoint"]
    sha_before = file_sha256(ref["path"])
    if sha_before != ref["sha256"]:
        raise ValueError("source checkpoint no longer matches safe ledger")
    state = load(ref["path"], expected_sha256=ref["sha256"])
    model = restore_model(state).cpu()
    tokenizer = tokenizer_from_state(state)
    train = encode_decisions(tokenizer, TRAIN, model.cfg.context_size)
    unseen = encode_decisions(tokenizer, UNSEEN, model.cfg.context_size)
    x, lengths, y, labels = train
    xu, lu, yu, _ = unseen
    initial = {
        "train": evaluation(model, x, lengths, y, labels),
        "unseen": evaluation(model, xu, lu, yu, labels),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95),
                                  eps=1e-8, weight_decay=.1, foreach=False)
    losses = []
    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = decision_loss(model, x, lengths, y)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite first-decision loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not bool(torch.isfinite(grad)):
            raise RuntimeError("nonfinite first-decision gradient")
        optimizer.step()
        if step in (1, steps) or step % 50 == 0:
            losses.append({"step": step, "loss": round(float(loss), 5),
                           "gradient_norm": round(float(grad), 5)})
    final = {
        "train": evaluation(model, x, lengths, y, labels),
        "unseen": evaluation(model, xu, lu, yu, labels),
    }
    if file_sha256(ref["path"]) != sha_before:
        raise RuntimeError("immutable parent checkpoint changed")
    return {
        "purpose": "micro-learning check, not curriculum graduation",
        "source_checkpoint_sha256": sha_before,
        "source_checkpoint_unchanged": True,
        "objective": "cross-entropy on first answer token ONLY, over full frozen vocabulary",
        "steps": steps,
        "learning_rate": lr,
        "training_examples": len(TRAIN),
        "unseen_examples": len(UNSEEN),
        "label_token_ids": labels,
        "before": initial,
        "loss_samples": losses,
        "after": final,
        "limitations": [
            "Four synthetic comparisons are a tiny optimizer check, not semantic mastery.",
            "Unseen C/D questions test a transfer direction but are too few for statistical evidence.",
            "The accepted checkpoint and all rejected experiments remain unmodified.",
            "Results from an in-memory first-token objective are not comparable to the full-label curriculum loss.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counting-ledger", type=Path,
                        default=Path("runs/quantity-stratified-002/lineage/ledger.json"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=.001)
    args = parser.parse_args()
    print(json.dumps(run(args.counting_ledger, steps=args.steps, lr=args.lr), indent=2))


if __name__ == "__main__":
    main()
