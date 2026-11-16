"""Regression checks for V2's opt-in first-decision loss.

The four-token micro-probe proved that the native model can learn a
binary identity decision. These tests confirm the staged trainer now
emphasizes that decision without discarding full answer supervision.
"""
from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F

from mentra.data.lessons import Exercise, validate_manifest
from mentra.inference.student import Student
from mentra.tokenization.bpe import ByteBPE
from mentra.training.exercises import supervised, _batch
from mentra.training.session import first_label_weighted_loss
from test_student import small_options
from test_lesson_data import record
from mentra.data.exercise_fixtures import write_fixtures
from pathlib import Path
import json


def test_exact_first_label_weight_with_padding_and_full_answer_suffix():
    logits = torch.zeros((2, 6, 260), dtype=torch.float32, requires_grad=True)
    y = torch.tensor([
        [0, 87, 69, 81, 73, 2],  # SAME + EOS
        [0, 72, 77, 0, 0, 0],    # Partial DIFFERENT; padded suffix
    ], dtype=torch.long)
    loss, effective = first_label_weighted_loss(logits, y, 16.0)
    expected = (16 + 4) + (16 + 1)
    assert effective == expected
    nll = F.cross_entropy(logits.reshape(-1, 260), y.reshape(-1),
                          ignore_index=0, reduction="none").reshape_as(y)
    mask = (y != 0)
    first = mask & (mask.long().cumsum(dim=-1) == 1)
    weights = mask.float() + 15 * first.float()
    assert torch.allclose(loss, (nll * weights).sum() / expected, atol=1e-6)
    loss.backward()
    assert torch.allclose(logits.grad[0, 1, 87], 16 * logits.grad[0, 2, 69],
                          rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[1, 3:]) == 0
    assert torch.count_nonzero(logits.grad[0, 2:]) > 0  # suffix still supervised


def test_per_row_weight_keeps_replay_first_tokens_unweighted():
    logits = torch.zeros((2, 6, 260), dtype=torch.float32, requires_grad=True)
    y = torch.tensor([
        [0, 87, 69, 81, 73, 2],  # New SAME row
        [0, 72, 77, 0, 0, 0],    # Prior-skill replay row (partial target)
    ], dtype=torch.long)
    loss, effective = first_label_weighted_loss(
        logits, y, torch.tensor([16.0, 1.0])
    )
    assert effective == 22.0  # (16 + 4) + (1 + 1)
    loss.backward()
    assert torch.allclose(logits.grad[0, 1, 87], 16 * logits.grad[0, 2, 69],
                          rtol=1e-5, atol=1e-6)
    assert torch.allclose(logits.grad[1, 1, 72], logits.grad[1, 2, 77],
                          rtol=1e-5, atol=1e-6)


def test_per_row_weighted_native_update_logs_new_and_replay_rows_separately():
    torch.set_num_threads(1)
    tokenizer = ByteBPE((), (("fixture", "0" * 64),))
    student = Student(small_options(), tokenizer)
    same = record("same")
    same["answer"] = "SAME"
    same["problem"] = "A compared with A"
    replay = record("replay")
    replay["answer"] = "DIFFERENT"
    replay["problem"] = "A compared with B"
    rows = [
        supervised(Exercise.parse(same, "train"), tokenizer, 256),
        supervised(Exercise.parse(replay, "train"), tokenizer, 256),
    ]
    metric = student.session.update(
        _batch(rows, 2),
        first_label_weights=[torch.tensor([16.0, 1.0])],
    )
    assert metric["labels"] == 15
    assert metric["weighted_labels"] == 30.0  # (5 + 15) + 10
    assert metric["first_label_weight"] == 16.0
    assert metric["first_label_weighted_rows"] == 1
    assert metric["first_label_unweighted_rows"] == 1
    assert math.isfinite(metric["loss"])


def test_weighted_native_update_changes_parameters_without_changing_token_counts():
    torch.set_num_threads(1)
    tokenizer = ByteBPE((), (("fixture", "0" * 64),))
    student = Student(small_options(), tokenizer)
    a = record("same")
    a["answer"] = "SAME"
    a["problem"] = "A compared with A"
    b = record("different")
    b["answer"] = "DIFFERENT"
    b["problem"] = "A compared with B"
    rows = [
        supervised(Exercise.parse(a, "train"), tokenizer, 256),
        supervised(Exercise.parse(b, "train"), tokenizer, 256),
    ]
    before = student.model.embedding.weight.detach().clone()
    metric = student.session.update(_batch(rows, 2), first_label_weight=16.0)
    assert metric["labels"] == 5 + 10
    assert metric["weighted_labels"] == (5 + 15) + (10 + 15)
    assert metric["first_label_weight"] == 16.0
    assert math.isfinite(metric["loss"])
    assert not torch.equal(before, student.model.embedding.weight)
    assert student.session.global_step == 1
    assert student.session.tokens == 15


def test_unweighted_default_remains_available_and_invalid_weights_rejected():
    torch.set_num_threads(1)
    tok = ByteBPE((), (("fixture", "0" * 64),))
    ex = record("simple")
    ex["answer"] = "SAME"
    inputs = _batch([supervised(Exercise.parse(ex, "train"), tok, 256)], 1)
    student = Student(small_options(), tok)
    for wrong in (0, -1, 33, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="first-label weight"):
            student.session.update(inputs, first_label_weight=wrong)
    assert student.session.global_step == 0
    metric = student.session.update(inputs)
    assert metric["labels"] == 5
    assert metric["weighted_labels"] == 5
    assert metric["first_label_weight"] == 1.0


def test_invalid_per_row_weights_fail_before_any_optimizer_update():
    torch.set_num_threads(1)
    tok = ByteBPE((), (("fixture", "0" * 64),))
    ex = record("row-weight-validation")
    ex["answer"] = "SAME"
    batches = _batch([supervised(Exercise.parse(ex, "train"), tok, 256)], 1)
    student = Student(small_options(), tok)
    invalid = (
        torch.tensor([0.0]),
        torch.tensor([33.0]),
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([True]),
        torch.tensor([16.0, 1.0]),
    )
    for weights in invalid:
        with pytest.raises(ValueError, match="first-label row weights"):
            student.session.update(batches, first_label_weights=[weights])
    assert student.session.global_step == 0


def test_manifest_restricts_weight_to_engineering_same_different(tmp_path):
    manifest_path, _, _ = write_fixtures(tmp_path / "fixtures")
    base = json.loads(manifest_path.read_text(encoding="utf-8"))
    base["engineering_only"] = True
    base["skill"] = "primitive-same_different"
    base["stage"] = "same_different"
    base["training"]["decision_token_weight"] = 16.0
    validate_manifest(base)
    for wrong in (0, 1, 33, float("inf"), True):
        changed = copy.deepcopy(base)
        changed["training"]["decision_token_weight"] = wrong
        with pytest.raises(ValueError):
            validate_manifest(changed)
    changed = copy.deepcopy(base)
    changed["skill"] = "primitive-ordering"
    with pytest.raises(ValueError, match="restricted"):
        validate_manifest(changed)
    changed = copy.deepcopy(base)
    changed["engineering_only"] = False
    with pytest.raises(ValueError, match="restricted"):
        validate_manifest(changed)
