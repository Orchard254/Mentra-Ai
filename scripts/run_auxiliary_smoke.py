"""Tiny execution smoke for the isolated masked auxiliary binding trainer.

This is not a training or learning result. It checks execution, answer masking,
gradient reach and that the accepted parent model is not changed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.data.documents import sample_row_indices
import novel_label_lesson as novel_labels
import auxiliary_binding_trainer as trainer


def _rows():
    return novel_labels.build_binding_rows(
        novel_labels.FreshVocab(novel_labels.EXAM_SEED),
        novel_labels.COMPLETE_TRAIN_FORMS, "train", count=4, seed=27182)


def _check_auxiliary_smoke() -> None:
    ledger = json.loads((ROOT / "output/academy/ledger/accepted.json").read_text())
    parent_state = load(ledger["checkpoint"], expected_sha256=ledger["checkpoint_sha256"])
    tokenizer = tokenizer_from_state(parent_state)
    data, targets = trainer.build_auxiliary_windows(_rows(), tokenizer)
    source_rows = sample_row_indices(data, 4, torch.Generator().manual_seed(0))
    model = restore_model(parent_state)
    for source in source_rows:
        labels = [int(v) for v in data.targets[int(source)] if int(v) != 0]
        assert labels[:-1] == list(targets[int(source)])
        assert labels[-1] == 2
    loss = trainer.auxiliary_loss(model, data, source_rows, targets)
    assert loss.ndim == 0 and float(loss.detach()) >= 0
    loss.backward()
    assert model.head.weight.grad is not None


def main() -> None:
    ledger = json.loads((ROOT / "output/academy/ledger/accepted.json").read_text())
    parent = load(ledger["checkpoint"], expected_sha256=ledger["checkpoint_sha256"])
    tokenizer = tokenizer_from_state(parent)
    parent_model = restore_model(parent)
    records = _rows()
    parent_weights = weights_digest(parent_model)
    accepted_sha = hashlib.sha256(Path(ledger["checkpoint"]).read_bytes()).hexdigest()
    _check_auxiliary_smoke()
    for label, seed, random_labels in (("correct", 27182, False), ("random", 314159, True)):
        model, targets = trainer.train_auxiliary(
            records, tokenizer, parent,
            Path(r"C:\Users\orcha\AppData\Local\Temp\opencode\aux_smoke"),
            seed=seed, steps=3, lam=0.5, random_labels=random_labels)
        finite = bool(torch.isfinite(model.state_dict()["embedding.weight"]).all())
        print(
            f"{label} training={model.training} aux_windows={len(targets)} "
            f"finite={finite} changed={weights_digest(model) != parent_weights}")
    current_sha = hashlib.sha256(Path(ledger["checkpoint"]).read_bytes()).hexdigest()
    print("accepted_sha", current_sha)
    print("expected_sha", accepted_sha)
    print("accepted_sha_unchanged", current_sha == ledger["checkpoint_sha256"])


if __name__ == "__main__":
    main()
