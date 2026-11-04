"""Classification, conservation, and no-overwrite tests for post-hoc error audit."""
from collections import Counter
from dataclasses import asdict

import pytest
import torch

from mentra.error_audit import (CATEGORIES, classify_answer,
                                classify_family, summarize_family_scores, audit)
from mentra.model import MentraLM, ModelConfig
from mentra.order_curriculum import NEW_SKILLS
from mentra.structure_benchmark import build_cases, fresh_lexicons_11, protocol
from mentra.tokenizer import ByteTokenizer


def test_label_categories_exhaustive_and_mutually_exclusive():
    expected = {"first_who": "abc", "last_who": "bcd",
                "first_action": "cde", "last_action": "def"}
    cases = {
        "abc": "exact", "bcd": "other_event_same_role_type",
        "cde": "wrong_role_type", "def": "wrong_role_type",
        "": "empty", "xxxx": "other_text",
    }
    for candidate, category in cases.items():
        assert classify_answer("first_who", candidate, expected) == category
    assert classify_answer("last_action", "cde", expected) == "other_event_same_role_type"
    assert classify_answer("first_action", "abc", expected) == "wrong_role_type"
    with pytest.raises(ValueError):
        classify_answer("bad_skill", "abc", expected)
    with pytest.raises(ValueError):
        classify_answer("first_who", "abc", {"first_who": "abc"})


def test_audit_family_counts_and_context_window():
    torch.manual_seed(25)
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    data = fresh_lexicons_11(3)[1112]["val"]
    cases = build_cases(data, 1112, "val", 3)["labeled"]
    result = classify_family(model, cases, ByteTokenizer())
    assert result["sentences"] == 6
    assert result["question_total"] == 24
    assert result["max_prompt_bytes"] <= 64
    assert result["max_prompt_answer_newline_bytes"] <= 65
    assert all(sum(result["error_categories"][s].values()) == 6 for s in NEW_SKILLS)
    assert all(set(result["error_categories"][s]) == set(CATEGORIES) for s in NEW_SKILLS)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_summary_aggregates_families_without_double_counting():
    roles = {s: {c: 0 for c in CATEGORIES} for s in NEW_SKILLS}
    for s in NEW_SKILLS:
        roles[s]["exact"] = 1
        roles[s]["other_text"] = 1
    family = {"sentences": 2, "complete": 1, "question_total": 8,
              "max_prompt_bytes": 55, "max_prompt_answer_newline_bytes": 61,
              "error_categories": roles}
    result = summarize_family_scores({"a": family, "b": family})
    assert result["sentences"] == 4
    assert result["complete"] == 2
    assert result["question_total"] == 16
    assert all(result["roles"][s]["exact"] == 2 for s in NEW_SKILLS)


def test_refuses_mismatched_frozen_reference_and_existing_report(tmp_path):
    frozen = protocol(3)
    ref = {"protocol_sha256": "bad"}
    with pytest.raises(ValueError, match="Reference report"):
        audit(frozen, ref, {}, tmp_path / "fresh.json")
    dest = tmp_path / "existing.json"
    dest.write_text("original")
    with pytest.raises(FileExistsError):
        audit(frozen, ref, {}, dest)
    assert dest.read_text() == "original"
