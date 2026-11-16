"""Safeguards for the in-memory first-S/D decision learning probe."""
from __future__ import annotations

import pytest
import torch

from mentra.inference.student import problem_prompt
from mentra.modeling.language import LanguageConfig, LanguageModel
from scripts.probe_first_decision_learning import (
    TRAIN, UNSEEN, decision_logits, decision_loss, encode_decisions, evaluation,
)


class ByteTokenizer:
    vocab_size = 260

    def encode(self, value):
        return [4 + item for item in value.encode("utf-8")]


def test_first_token_targets_preserve_prompt_and_never_include_correct_answer():
    tok = ByteTokenizer()
    x, lengths, y, labels = encode_decisions(tok, TRAIN, context=128)
    assert x.shape[0] == 4
    assert labels == {"SAME": ord("S") + 4, "DIFFERENT": ord("D") + 4}
    assert y.tolist() == [labels["SAME"], labels["DIFFERENT"],
                          labels["DIFFERENT"], labels["SAME"]]
    for i, (problem, answer) in enumerate(TRAIN):
        expected = [1, *tok.encode(problem_prompt(problem))]
        assert x[i, :lengths[i]].tolist() == expected
        assert len(expected) == lengths[i]
        assert tok.encode(answer) != [y[i].item()]  # never target the full answer


def test_full_vocabulary_first_token_loss_backpropagates():
    torch.manual_seed(0)
    tok = ByteTokenizer()
    cfg = LanguageConfig(profile="experiment", vocab_size=260, context_size=128,
                         n_layers=1, d_model=32, n_heads=2, intermediate=64)
    model = LanguageModel(cfg)
    x, lengths, y, label_ids = encode_decisions(tok, TRAIN, context=cfg.context_size)
    before = decision_logits(model, x, lengths)
    assert before.shape == (4, 260)
    loss = decision_loss(model, x, lengths, y)
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert model.embedding.weight.grad is not None
    assert bool(torch.isfinite(model.embedding.weight.grad).all())
    assert float(model.embedding.weight.grad.abs().sum()) > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    weights_before = model.embedding.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(model.embedding.weight, weights_before)
    report = evaluation(model, x, lengths, y, label_ids)
    assert 0 <= report["accuracy"] <= 1
    assert len(report["predictions"]) == 4


def test_novel_pairs_are_not_seen_in_tiny_training():
    train = {problem for problem, _ in TRAIN}
    novel = {problem for problem, _ in UNSEEN}
    assert len(train) == len(novel) == 4
    assert not train & novel
    assert [answer for _, answer in UNSEEN] == [
        "SAME", "DIFFERENT", "DIFFERENT", "SAME"
    ]


def test_refuse_context_truncation_or_invalid_label():
    tok = ByteTokenizer()
    with pytest.raises(ValueError, match="context"):
        encode_decisions(tok, TRAIN, context=4)
    with pytest.raises(ValueError, match="SAME or DIFFERENT"):
        encode_decisions(tok, [("A compared with A", "YES")], context=128)
    with pytest.raises(ValueError, match="at least one"):
        encode_decisions(tok, [], context=128)
