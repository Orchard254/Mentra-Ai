"""Forensic TRAIN-only B0 copy contrast design; NEVER a heldout examination."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data/curricula/english/copy_conditioning_diagnostic_v0.1.0/prompts.jsonl"
OLD_TRAIN=ROOT/"research/blank-prerequisite/protocol/teaching.jsonl"
OLD_EXAM=ROOT/"research/blank-prerequisite/protocol/examination.jsonl"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_factorial_groups_and_training_hold():
    rows=read(DATA)
    assert len(rows)==72
    assert len({x["id"] for x in rows})==72
    assert len({x["prompt"] for x in rows})==72
    assert Counter(x["variant"] for x in rows)=={"V00":18,"V01":18,"V10":18,"V11":18}
    counts=Counter(x["content_kind"] for x in rows)
    assert counts=={
      "historical_train_anchor":24,
      "new_common_word_relative_to_175_task_bank":24,
      "new_synthetic_string_relative_to_175_task_bank":24}
    groups=defaultdict(list)
    for row in rows:
        groups[row["content_id"]].append(row)
        assert row["split"]=="train_diagnostic_only_NOT_HELDOUT"
        assert row["purpose"]=="read_only_factorial_diagnostic_not_neural_training"
        assert row["approved_for_training"] is False
        assert row["approved_for_final_assessment"] is False
        assert row["approved_for_model_selection"] is False
        assert row["observed_student_output"] is None
        assert row["prompt"].endswith(("Answer:","Result:"))
        assert row["expected_answer"] in row["prompt"]
    assert len(groups)==18
    for variants in groups.values():
        assert len(variants)==4
        assert {x["variant"] for x in variants}=={"V00","V01","V10","V11"}
        assert len({x["expected_answer"] for x in variants})==1


def test_exact_historical_sources_only_in_labeled_positive_controls():
    original=read(OLD_TRAIN)
    known={x["prompt"]:x for x in original}
    examination={x["prompt"] for x in read(OLD_EXAM)}
    rows=read(DATA)
    assert all(x["prompt"] not in examination for x in rows)
    exact=[x for x in rows if x["prompt"] in known]
    assert len(exact)==6
    assert all(x["variant"]=="V00" and
               x["source_historical_training_id"]==known[x["prompt"]]["id"] and
               x["historical_training_prompt_exact_match"] is True
               for x in exact)
    assert sum(x["historical_training_prompt_exact_match"] for x in rows)==6
