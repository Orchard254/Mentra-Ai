"""Unit gate: evaluation is read-only and returns measured coverage."""
import torch
import pytest
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.evaluation.metrics import evaluate


def test_independent_metrics_do_not_update_student_weights():
    model = MentraLM(ModelConfig(context_size=8, n_layers=1, n_heads=2, d_model=16))
    before = model.token_embedding.weight.detach().clone()
    observed = evaluate(model, torch.randint(0, 256, (32,)), windows=3)
    assert observed["evaluated_tokens"] >= 8
    assert observed["windows"] > 0
    assert torch.equal(before, model.token_embedding.weight.detach())
from types import SimpleNamespace

from mentra.data.corpus import Exercise
from mentra.evaluation import metrics


class LetterAnswerModel(torch.nn.Module):
    """Fake neural interface for testing deterministic byte-by-byte decoding."""
    def __init__(self, question: str, answer: str):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.cfg = SimpleNamespace(context_size=256)
        self.prefix_length = len(f"Exercise: {question}\nAnswer: ".encode("utf-8"))
        self.answer = (answer + "\n").encode("utf-8")

    def forward(self, tokens):
        step = tokens.shape[1] - self.prefix_length
        value = self.answer[min(step, len(self.answer) - 1)]
        logits = torch.full((1, tokens.shape[1], 256), -100.0, device=tokens.device)
        logits[:, -1, value] = 100.0
        return logits, None


def test_academy_native_answers_use_greedy_decoding_and_newline():
    question = "Which letter comes after p?"
    model = LetterAnswerModel(question, "q")
    model.train(True)
    assert metrics.answer_exercise(model, question) == "q"
    assert model.training


def test_academy_exam_scoring_is_exact_and_development_only(monkeypatch):
    def exercise(idx, answer):
        return Exercise(idx, "K0", "case_conversion", "validation",
                        "validation", idx, answer, None)

    exercises = (exercise("one", "b"), exercise("two", "A"))
    outputs = {"one": "b", "two": "a"}
    monkeypatch.setattr(metrics, "answer_exercise",
                        lambda model, question, max_answer_bytes: outputs[question])
    model = LetterAnswerModel("one", "b")
    score = metrics.evaluate_exercises(model, exercises)
    assert score["correct"] == 1
    assert score["total"] == 2
    assert score["accuracy"] == .5
    assert score["failed_ids"] == ["two"]
    assert "not_sealed" in score["status"]
    with pytest.raises(ValueError, match="only diagnostic or validation"):
        metrics.evaluate_exercises(model, (Exercise("id", "K0", "case_conversion",
                                                   "train", "worked", "one", "b", None),))


def test_academy_truncated_answer_is_not_silently_accepted():
    question = "Which letter comes after p?"
    model = LetterAnswerModel(question, "q")
    assert metrics.answer_exercise(model, question, max_answer_bytes=1) == ""
