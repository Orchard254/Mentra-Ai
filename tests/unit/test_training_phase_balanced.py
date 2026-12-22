"""Unit tests for the single trainer's mixed ordinary/reasoning objective."""
import pytest
import torch
import torch.nn.functional as F

from mentra.training.objectives import lesson_batch_loss as _lesson_batch_loss


def _phase_fixture():
    torch.manual_seed(7)
    lengths = [1, 2, 3, 4, 5, 6]
    total = sum(lengths)
    logits = torch.randn(1, total, 11, requires_grad=True)
    targets = torch.tensor([[index + 1 for index, length in enumerate(lengths)
                             for _ in range(length)]])
    labels = torch.tensor([[index for index, length in enumerate(lengths)
                            for _ in range(length)]])
    return logits, targets, labels


def test_phase_balanced_loss_gives_each_phase_equal_weight():
    logits, targets, labels = _phase_fixture()
    actual = _lesson_batch_loss(logits, targets, labels)
    expected = torch.stack([
        F.cross_entropy(logits[0, labels[0] == phase], targets[0, labels[0] == phase])
        for phase in range(6)
    ]).mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_phase_loss_handles_ordinary_replay_rows_in_same_batch():
    phase_logits, phase_targets, phase_labels = _phase_fixture()
    ordinary_logits = torch.randn_like(phase_logits)
    ordinary_targets = torch.randint(1, 11, phase_targets.shape)
    logits = torch.cat((phase_logits, ordinary_logits), dim=0)
    targets = torch.cat((phase_targets, ordinary_targets), dim=0)
    labels = torch.cat((phase_labels, torch.full_like(phase_labels, -1)), dim=0)

    actual = _lesson_batch_loss(logits, targets, labels)
    phase_loss = _lesson_batch_loss(phase_logits, phase_targets, phase_labels)
    ordinary_loss = F.cross_entropy(ordinary_logits.flatten(0, 1), ordinary_targets.flatten())
    torch.testing.assert_close(actual, torch.stack((phase_loss, ordinary_loss)).mean())


def test_phase_balanced_loss_rejects_a_missing_phase():
    logits, targets, labels = _phase_fixture()
    labels[0, labels[0] == 5] = 4
    with pytest.raises(ValueError, match="no supervised targets for phase 5"):
        _lesson_batch_loss(logits, targets, labels)
