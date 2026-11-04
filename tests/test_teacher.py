"""Tests for lesson selection, language supervision, and teacher safety."""

from argparse import Namespace
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from mentra.model import MentraLM, ModelConfig
from mentra.qa_data import SKILLS, examples
from mentra.teach import qa_batch, greedy_answer, run
from mentra.teacher import ChatCompletionsTeacher, LocalDiagnosticTeacher
from mentra.tokenizer import ByteTokenizer


def test_training_and_test_sentences_never_overlap():
    splits = examples()
    assert len(splits["train"]["who"]) == 72
    assert len(splits["val"]["who"]) == 12
    assert len(splits["test"]["who"]) == 12
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert {e.sentence for e in splits[a]["who"]}.isdisjoint({e.sentence for e in splits[b]["who"]})


def test_diagnostic_teacher_selects_weakness_and_tie():
    t = LocalDiagnosticTeacher()
    assert t.plan({"who": 0.8, "action": 0.2}).skill == "action"
    assert t.plan({"who": 0.5, "action": 0.5}).skill == "who"
    with pytest.raises(ValueError):
        t.plan({"who": 0.3})
    with pytest.raises(ValueError):
        t.plan({"who": 1.1, "action": 0})


def test_qa_supervision_only_on_answer():
    example = examples()["train"]["who"][0]
    x, y = qa_batch([example], ByteTokenizer(), "cpu")
    prompt_len = len(example.prompt.encode("utf-8"))
    assert x.size(1) <= 64
    assert torch.all(y[0, :prompt_len-1] == -100)
    assert int(y[0, prompt_len-1]) == example.answer.encode("utf-8")[0]
    assert int(y[0, -1]) == 10  # newline


def test_qa_training_batch_runs():
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    items = examples()["train"]["action"][:3]
    x, y = qa_batch(items, ByteTokenizer(), "cpu")
    _, loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.head.weight.grad is not None


def test_remote_teacher_needs_key_and_https():
    with pytest.raises(ValueError, match="HTTPS"):
        ChatCompletionsTeacher("large", "http://example.com/chat/completions")
    with patch.dict("os.environ", {"MENTRA_TEACHER_API_KEY": ""}):
        t = ChatCompletionsTeacher("large", "https://example.com/chat/completions", api_key="")
        with pytest.raises(ValueError, match="API_KEY"):
            t.plan({"who": 0, "action": 0})


def test_remote_teacher_only_sends_aggregate_scores():
    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *unused):
            pass
        def read(self):
            return json.dumps({"choices": [{"message": {"content": json.dumps({"skill": "action", "rationale": "Lowest score"})}}]}).encode()

    t = ChatCompletionsTeacher("large", "https://example.com/chat/completions", api_key="test-key")
    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        assert payload["messages"][1]["content"] == json.dumps({"validation_exact_match": {"who": 0.9, "action": 0.2}})
        assert "test" not in payload["messages"][1]["content"]
        return FakeResponse()

    with patch("mentra.teacher.request.urlopen", side_effect=fake_urlopen):
        plan = t.plan({"who": 0.9, "action": 0.2})
    assert plan.skill == "action"


def test_remote_teacher_rejects_unexpected_skill():
    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *unused):
            pass
        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"skill":"unapproved","rationale":"bad"}'}}]}).encode()
    t = ChatCompletionsTeacher("large", "https://example.com/chat/completions", api_key="test-key")
    with patch("mentra.teacher.request.urlopen", return_value=FakeResponse()):
        with pytest.raises(ValueError, match="invalid skill"):
            t.plan({"who": 0.9, "action": 0.2})


def test_run_saves_reports_and_checkpoint(tmp_path):
    from mentra.language_data import write_splits
    data_dir = tmp_path / "language"
    write_splits(data_dir)
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    checkpoint = tmp_path / "init.pt"
    from dataclasses import asdict
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(), "tokenizer": "utf8-bytes-v1"}, checkpoint)
    args = Namespace(init_from=str(checkpoint), teacher="local", teacher_model="", teacher_endpoint="",
                     replay=str(data_dir / "train.txt"), retention_val=str(data_dir / "val.txt"),
                     output=str(tmp_path / "student.pt"), report=str(tmp_path / "report.json"),
                     cycles=1, steps_per_cycle=2, batch_size=2, lr=0.001,
                     max_retention_loss_increase=0.2, max_qa_regression=0.1,
                     mastery_threshold=0.85, seed=2, dataset_seed=1327, threads=1, device="cpu")
    outcome = run(args)
    assert (tmp_path / "student.pt").is_file()
    assert (tmp_path / "report.json").is_file()
    assert set(outcome["final_test"]) == set(SKILLS)
    assert outcome["log"][0]["plan"]["skill"] in SKILLS
    assert outcome["best_cycle"] in (0, 1)
    assert len(outcome["samples_from_test_after_selection"]) == 4
