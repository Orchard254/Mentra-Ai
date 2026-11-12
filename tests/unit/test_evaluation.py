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
def test_public_probe_shows_predictions_and_preserves_model_state():
    question = "Is the letter A uppercase or lowercase?"
    ex = Exercise("K0-1", "K0", "case_identification", "train", "worked",
                  question, "uppercase", None)
    model = LetterAnswerModel(question, "uppercase")
    model.train(True)
    probe = metrics.probe_public_exercises(model, (ex,))
    assert probe["status"] == "read_only_public_development_probe_not_sealed"
    assert probe["correct"] == 1
    assert probe["accuracy"] == 1.0
    assert probe["unique_responses"] == 1
    assert probe["response_counts"] == {"uppercase": 1}
    assert probe["records"][0]["actual"] == "uppercase"
    assert probe["records"][0]["terminated"] is True
    assert model.training


def test_public_probe_cannot_treat_unterminated_output_as_correct():
    question = "Is the letter A uppercase or lowercase?"
    ex = Exercise("K0-1", "K0", "case_identification", "validation", "validation",
                  question, "uppercase", None)
    model = LetterAnswerModel(question, "uppercase")
    probe = metrics.probe_public_exercises(model, (ex,), max_answer_bytes=1)
    assert probe["correct"] == 0
    assert probe["records"][0]["actual"] == "u"
    assert probe["records"][0]["terminated"] is False
    assert probe["response_counts"] == {"<unterminated>": 1}
    with pytest.raises(ValueError, match="public Academy"):
        metrics.probe_public_exercises(model, (Exercise("sealed", "K0", "case_identification",
                                                        "sealed", "exam", question, "uppercase", None),))
    with pytest.raises(ValueError, match="nonnegative"):
        metrics.probe_public_exercises(model, (ex,), limit=-1)
