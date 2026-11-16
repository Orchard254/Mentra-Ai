"""Check first-label decision diagnostics without any real training or checkpoints."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from scripts.diagnose_reasoning_decision import grouped, probe_record
from mentra.inference.student import problem_prompt


class BytesOnly:
    vocab_size = 260

    def encode(self, value):
        return [byte + 4 for byte in value.encode("utf-8")]

    def decode(self, values, *, errors="strict"):
        return bytes(i - 4 for i in values if i >= 4).decode("utf-8", errors=errors)


class FirstTokenWrongModel(nn.Module):
    """Perfect at spelling the correct long label after choosing the wrong first letter."""

    def __init__(self, prompt: str, answer: str):
        super().__init__()
        self.stub = nn.Parameter(torch.zeros(1))
        self.cfg = SimpleNamespace(context_size=512)
        self.start = len([1, *BytesOnly().encode(problem_prompt(prompt))]) - 1
        self.answer = [*BytesOnly().encode(answer), 2]

    def forward(self, tokens):
        batch, length = tokens.shape
        scores = torch.full((batch, length, 260), -8.)
        scores[:, self.start, ord("S") + 4] = 12.
        for index, token in enumerate(self.answer[1:], start=self.start + 1):
            scores[:, index, token] = 12.
        return scores, None


def test_probe_detects_bad_first_decision_despite_perfect_spelling():
    problem = "A compared with B"
    model = FirstTokenWrongModel(problem, "DIFFERENT")
    result = probe_record(model, BytesOnly(), problem, "DIFFERENT")
    assert result["first_correct"] is False
    assert result["first_token_text"] == "S"
    assert result["same_first_probability"] > .99
    assert result["different_first_probability"] < .01
    assert result["first_nll"] > 10
    assert result["suffix_accuracy"] == 1.
    assert result["suffix_nll"] < .001
    assert result["supervised_token_count"] == 10


def test_label_grouping_preserves_per_family_first_token_metrics():
    bad = probe_record(FirstTokenWrongModel("A compared with B", "DIFFERENT"),
                       BytesOnly(), "A compared with B", "DIFFERENT")
    good = probe_record(FirstTokenWrongModel("A compared with A", "SAME"),
                        BytesOnly(), "A compared with A", "SAME")
    report = grouped([bad, good])
    assert report["DIFFERENT"]["first_token_accuracy"] == 0.
    assert report["SAME"]["first_token_accuracy"] == 1.
    assert report["DIFFERENT"]["teacher_forced_suffix_accuracy"] == 1.


def test_diagnostic_main_resolves_default_runs(monkeypatch, capsys, tmp_path):
    """Argparse type=Path does not convert string defaults; both must be Paths."""
    import sys
    from pathlib import Path
    from scripts import diagnose_reasoning_decision as diagnostic

    called = []

    def fake_inspect(root):
        assert isinstance(root, Path)
        assert root.is_absolute()
        called.append(root)
        return {
            "run": root.name,
            "candidate_sha256": "a" * 64,
            "token_ids": {"SAME": [87, 69, 81, 73], "DIFFERENT": [72]},
            "parts": {},
        }

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["diagnose_reasoning_decision.py"])
    monkeypatch.setattr(diagnostic, "inspect_run", fake_inspect)

    diagnostic.main()

    assert [p.name for p in called] == [
        "reasoning-primitives-001", "reasoning-primitives-002"
    ]
    assert all(p.parent == tmp_path.resolve() / "runs" for p in called)
    assert "Read-only diagnostic complete" in capsys.readouterr().out
