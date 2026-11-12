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


def test_foundation_decoding_requires_exact_answer_and_stop():
    from mentra.data.foundations import Row
    from mentra.evaluation.operations import score_operations, qualifies
    class ResponseModel(torch.nn.Module):
        cfg = SimpleNamespace(context_size=32)
        def __init__(self, answer):
            super().__init__()
            self.answer = answer
        def forward(self, tokens):
            index = min(tokens.shape[1] - len('START='), len(self.answer) - 1)
            logits = torch.full((*tokens.shape, 256), -100.)
            logits[:, -1, self.answer[index]] = 100.
            return logits, None
    records = (Row('START=', 'A'),)
    assert score_operations(ResponseModel(b'A\n'), records)['accuracy'] == 1
    assert score_operations(ResponseModel(b'A'), records)['accuracy'] == 0
    assert score_operations(ResponseModel(b'a\n'), records)['accuracy'] == 0
    score = {'accuracy': .96, 'per_answer': {'0': {'correct': 100, 'total': 100},
                                          '1': {'correct': 92, 'total': 100}}}
    assert not qualifies('same', score)


def test_scaffold_binary_gate_rejects_hidden_minority_class_failure():
    from mentra.evaluation.operations import qualifies
    score={'accuracy':.96,'per_answer':{'1':{'correct':9,'total':10},'0':{'correct':87,'total':90}}}
    for stage in ('symbol','position1','position2','position3','combine','same'):
        assert not qualifies(stage,score)
