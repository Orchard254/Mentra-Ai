"""Tests of the diagnostic audit, including explicit context exclusions."""

from dataclasses import asdict

import torch

from mentra.model import ModelConfig, MentraLM
from mentra.robustness_audit import cases, evaluate


def test_audit_cases_deterministic_and_unique():
    suite = cases()
    assert suite == cases()
    assert len(suite) == 96
    assert len({(x.group, x.skill, x.prompt) for x in suite}) == len(suite)
    assert {x.group for x in suite} == {
        "held_out_template", "unseen_actors", "unseen_actions", "changed_sentence_structure"}


def test_original_template_control_uses_untouched_questions():
    from mentra.qa_data import examples
    expected = {(x.prompt, x.answer) for group in examples()["test"].values() for x in group}
    actual = {(x.prompt, x.expected) for x in cases() if x.group == "held_out_template"}
    assert actual == expected


def test_novel_actor_action_corpus_not_present_in_training():
    from mentra.qa_data import ACTORS, ACTIONS
    suite = cases()
    for c in suite:
        if c.group == "unseen_actors":
            assert not any(c.sentence.startswith(a + " ") for a in ACTORS)
        if c.group == "unseen_actions":
            assert not any(c.sentence.endswith(" " + action + ".") for action in ACTIONS)


def test_audit_evaluates_and_reports_context_coverage(tmp_path):
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    path = tmp_path / "student.pt"
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "tokenizer": "utf8-bytes-v1"}, path)
    results = evaluate(str(path), cases())
    assert len(results) == 4
    for group in results.values():
        assert set(group) == {"who", "action"}
        for metric in group.values():
            assert metric["eligible"] + metric["excluded_by_context"] == 12
            assert 0 <= metric["correct"] <= metric["eligible"]
            assert metric["accuracy"] is None or 0 <= metric["accuracy"] <= 1
