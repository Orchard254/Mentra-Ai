"""Tiny execution smoke for the isolated auxiliary binding trainer.

This is not a training or learning result. It checks execution, loss construction,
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
from mentra.data.documents import answer_windows, sample_row_indices
import novel_label_lesson as novel_labels
import auxiliary_binding_trainer as trainer


def _check_auxiliary_smoke() -> None:
    ledger = json.loads((ROOT / "output/academy/ledger/accepted.json").read_text())
    parent_state = load(ledger["checkpoint"], expected_sha256=ledger["checkpoint_sha256"])
    tokenizer = tokenizer_from_state(parent_state)
    records = novel_labels.build_binding_rows(
        novel_labels.FreshVocab(novel_labels.EXAM_SEED),
        novel_labels.COMPLETE_TRAIN_FORMS,
        "train",
        count=4,
        seed=27182,
    )
    data = answer_windows(records, tokenizer, 64, split="train")
    index = trainer.build_aux_index(records, data, tokenizer)
    source_rows = sample_row_indices(data, 4, torch.Generator().manual_seed(0))
    model = restore_model(parent_state)
    positions = {int(source): pos for source, (pos, _) in index.items()}
    for source_row in source_rows:
        position = positions[int(source_row)]
        _, family_ids = index[int(source_row)]
        assert len(family_ids) > 0
        assert 0 <= position < data.inputs.shape[1]
    loss = trainer.auxiliary_loss(model, data.inputs[source_rows], source_rows, index)
    assert loss.ndim == 0 and float(loss.detach()) >= 0
    loss.backward()
    assert model.head.weight.grad is not None


def main() -> None:
    ledger = json.loads((ROOT / "output/academy/ledger/accepted.json").read_text())
    parent = load(ledger["checkpoint"], expected_sha256=ledger["checkpoint_sha256"])
    tokenizer = tokenizer_from_state(parent)
    parent_model = restore_model(parent)
    records = novel_labels.build_binding_rows(
        novel_labels.FreshVocab(novel_labels.EXAM_SEED),
        novel_labels.COMPLETE_TRAIN_FORMS,
        "train",
        count=4,
        seed=27182,
    )
    parent_weights = weights_digest(parent_model)
    accepted_sha = hashlib.sha256(Path(ledger["checkpoint"]).read_bytes()).hexdigest()
    _check_auxiliary_smoke()
    for label, seed, random_labels in (("correct", 27182, False), ("random", 314159, True)):
        model, index = trainer.train_auxiliary(
            records,
            tokenizer,
            parent,
            Path(r"C:\Users\orcha\AppData\Local\Temp\opencode\aux_smoke"),
            seed=seed,
            steps=3,
            lam=0.5,
            random_labels=random_labels,
        )
        finite = bool(torch.isfinite(model.state_dict()["embedding.weight"]).all())
        print(
            f"{label} training={model.training} aux_windows={len(index)} "
            f"finite={finite} changed={weights_digest(model) != parent_weights}"
        )
    current_sha = hashlib.sha256(Path(ledger["checkpoint"]).read_bytes()).hexdigest()
    print("accepted_sha", current_sha)
    print("expected_sha", accepted_sha)
    print("accepted_sha_unchanged", current_sha == ledger["checkpoint_sha256"])


if __name__ == "__main__":
    main()
